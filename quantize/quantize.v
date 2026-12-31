// Module quantize implements Product Quantization (QuantizedIndex) with explicit
// subspace geometry, deterministic seeded k-means++ training, encode_into/reconstruct_into,
// Asymmetric Distance Computation (ADC) top-k and Roaring-filtered search, memory budget
// enforcement, and CRC32C-framed SPQX persistence via storage.Store.
// Layer 1: imports search.vector only within search.*.
module quantize

import base.context as bctx
import base.errors
import base.resources
import codec
import collections.bitset
import collections.hash
import kernels
import kernels.numeric
import kernels.random
import math
import search.vector

// Fixed binary framing constants for SPQX snapshots.
pub const pq_magic = [u8(`S`), `P`, `Q`, `X`]!
pub const quantize_format_version = u16(1)

// Local stable error codes for module search.quantize (110400..110499).
pub const err_invalid_config = 110401
pub const err_uninitialized = 110402
pub const err_closed = 110403
pub const err_not_trained = 110404
pub const err_already_trained = 110405
pub const err_insufficient_samples = 110406
pub const err_invalid_id = 110407
pub const err_duplicate_id = 110408
pub const err_not_found = 110409
pub const err_dim_mismatch = 110410
pub const err_nan_or_inf = 110411
pub const err_zero_norm = 110412
pub const err_limit_exceeded = 110413
pub const err_invalid_options = 110414
pub const err_corrupt = 110415
pub const err_canceled = 110416
pub const err_deadline_exceeded = 110417
pub const err_invalid_context = 110418
pub const err_storage_failed = 110419

// PqConfig configures a Product Quantization QuantizedIndex. Zero value fails closed.
pub struct PqConfig {
pub:
	dim                    int
	subspaces              int
	centroids_per_subspace int
	kmeans_iters           int
	metric                 vector.MetricKind
	fp_mode                kernels.FpMode
	normalize              vector.NormalizeInputPolicy
	zero_norm              vector.ZeroNormPolicy
	tie_break              vector.TieBreakPolicy
	max_vectors            int
	max_containers         int
	memory_budget_bytes    u64
	seed                   random.Seed
	rng_algo               random.Algorithm
	checksum               codec.ChecksumPolicy
}

// validate checks divisibility (dim % subspaces == 0), centroid bounds (2..256),
// policies (including .crc32c checksum and explicit .l2_normalize for .cosine), and
// overflow-safe codebook/slab sizes without mutating state.
pub fn (c PqConfig) validate() ! {
	if c.metric == .unset || c.fp_mode == .unset || c.normalize == .unset
		|| c.zero_norm == .unset || c.tie_break == .unset || c.rng_algo == .unset
		|| c.checksum == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'pq policy enum is unset')
	}
	if c.checksum != .crc32c {
		return errors.new_literal(err_invalid_config, .invalid_input, 'pq index requires crc32c checksum policy')
	}
	if c.metric == .cosine && c.normalize != .l2_normalize {
		return errors.new_literal(err_invalid_config, .invalid_input, 'pq cosine metric requires explicit l2_normalize policy')
	}
	if c.zero_norm == .max_distance && c.metric != .cosine {
		return errors.new_literal(err_invalid_config, .invalid_input, 'zero_norm max_distance is valid only for cosine metric')
	}
	if c.dim < 1 || u64(c.dim) > u64(max_u32) || c.subspaces < 1 || c.dim % c.subspaces != 0
		|| c.centroids_per_subspace < 2 || c.centroids_per_subspace > 256
		|| c.kmeans_iters < 1 || c.max_vectors < 1 || c.max_containers < 1
		|| c.max_containers > 65536 || c.memory_budget_bytes == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'pq geometry or bounds out of range')
	}
	max_f64_elems := u64(max_int) / 8
	if u64(c.centroids_per_subspace) > max_f64_elems / u64(c.dim) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'pq codebook size overflows int')
	}
	if u64(c.max_vectors) > u64(max_int) / u64(c.subspaces) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'pq code slab size overflows int')
	}
}

// TrainReport summarizes completed PQ codebook training and reconstruction MSE.
pub struct TrainReport {
pub:
	samples_used           int
	subspaces              int
	centroids_per_subspace int
	iterations_run         int
	reconstruction_mse     f64
}

// PqStats reports training state, live vector count, code width, and memory usage.
pub struct PqStats {
pub:
	trained                bool
	live_count             int
	dim                    int
	subspaces              int
	centroids_per_subspace int
	bytes_per_code         int
	memory_used_bytes      u64
	memory_limit_bytes     u64
}

struct QuantizedState {
mut:
	cfg              PqConfig
	codebook         []f64
	codes            []u8
	slot_ids         []vector.VectorId
	slot_zero_norm   []u8
	slot_cap         int
	live_count       int
	id_to_slot       hash.HashMap[u64, int]
	live_bitmap      bitset.Bitmap
	live_containers  hash.HashMap[u64, int]
	budget           resources.Budget
	active_lease     resources.Lease
	has_active_lease bool
	used_bytes       u64
	trained          bool
	closed           bool
}

// QuantizedIndex is a single-owner Product Quantization vector index.
// Call train() before adding/querying, and destroy() idempotently under -gc none.
pub struct QuantizedIndex {
mut:
	state       &QuantizedState = unsafe { nil }
	initialized bool
}

fn pq_codebook_bytes(cfg PqConfig) u64 {
	return u64(cfg.centroids_per_subspace) * u64(cfg.dim) * u64(8)
}

fn pq_entry_bytes(subspaces int) u64 {
	return u64(subspaces) + u64(16)
}

fn next_pq_pow2_at_least_4(n int) int {
	cap_limit := u64(1073741824)
	target := if n <= 0 {
		u64(4)
	} else if u64(n) > cap_limit {
		cap_limit
	} else {
		u64(n)
	}
	mut p := u64(4)
	for p < target && p < cap_limit {
		p *= 2
	}
	return int(p)
}

fn next_pq_pow2_doubled(count int) int {
	cap_limit := u64(1073741824)
	target := if count <= 0 {
		u64(4)
	} else if u64(count) >= cap_limit / u64(2) {
		cap_limit
	} else {
		u64(count) * u64(2)
	}
	mut p := u64(4)
	for p < target && p < cap_limit {
		p *= 2
	}
	return int(p)
}

fn alloc_pq_budget(limit_bytes u64) !resources.Budget {
	return resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(limit_bytes)
			hard: resources.finite_limit(limit_bytes)
		}
		max_active_leases: 16
	}) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize pq memory budget')
	}
}

fn pq_new_container_map(max_containers int) !hash.HashMap[u64, int] {
	max_pow2 := next_pq_pow2_at_least_4(max_containers * 2)
	init_pow2 := if max_pow2 < 16 { max_pow2 } else { 16 }
	return hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  init_pow2
		max_cap:      max_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{
			k0: u64(0x6a09e667f3bcc908)
			k1: u64(0xbb67ae8584caa73b)
		}
	}, hash.hash_u64_key, hash.eq_u64)
}

fn pq_can_add_to_bitmap(bm &bitset.Bitmap, containers &hash.HashMap[u64, int], id u32, max_containers int) bool {
	if bm.contains(id) {
		return true
	}
	if bm.container_count() < max_containers {
		return true
	}
	return containers.contains(u64(id >> 16))
}

fn pq_record_bitmap_add(mut containers hash.HashMap[u64, int], id u32) ! {
	key := u64(id >> 16)
	cur := containers.get(key) or { 0 }
	containers.set(key, cur + 1) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq max_containers tracking capacity exceeded')
	}
}

fn pq_record_bitmap_remove(mut containers hash.HashMap[u64, int], id u32) {
	key := u64(id >> 16)
	if cur := containers.get(key) {
		if cur <= 1 {
			_ = containers.remove(key)
		} else {
			containers.set(key, cur - 1) or { errors.destroy_error(err) }
		}
	}
}

fn check_pq_ctx(ctx &bctx.Context) ! {
	if ctx == unsafe { nil } || !ctx.is_initialized() {
		return errors.new_literal(err_invalid_context, .invalid_input, 'invalid or uninitialized context')
	}
	ctx.check() or {
		code := errors.code_of(err)
		cat := errors.category_of(err)
		errors.destroy_error(err)
		if code == bctx.err_canceled || cat == .canceled {
			return errors.new_literal(err_canceled, .canceled, 'operation canceled by context')
		}
		if code == bctx.err_deadline_exceeded || cat == .timeout {
			return errors.new_literal(err_deadline_exceeded, .timeout, 'operation deadline exceeded')
		}
		return errors.new_literal(err_invalid_context, .invalid_input, 'invalid context state')
	}
}

fn map_pq_vec_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == vector.err_zero_norm {
		return errors.new_literal(err_zero_norm, .invalid_input, 'zero-norm vector rejected')
	}
	if code == vector.err_nan_or_inf {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector element')
	}
	if code == vector.err_dim_mismatch {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'vector dimension mismatch')
	}
	if code == vector.err_invalid_options {
		return errors.new_literal(err_invalid_options, .invalid_input, 'invalid search options')
	}
	if code == vector.err_invalid_id {
		return errors.new_literal(err_invalid_id, .invalid_input, 'invalid vector id')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'invalid vector operation')
}

fn validate_pq_vec(vec []f64, dim int) ! {
	if vec.len == 0 || vec.len != dim {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'vector dimension mismatch')
	}
	for v in vec {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector coordinate')
		}
	}
}

fn prepare_pq_vec_into(src []f64, mut dst []f64, dim int, norm_pol vector.NormalizeInputPolicy, zero_norm vector.ZeroNormPolicy) !int {
	validate_pq_vec(src, dim)!
	if norm_pol == .l2_normalize {
		norm := vector.normalize_into(src, mut dst, zero_norm) or { return map_pq_vec_err(err) }
		return if norm == 0.0 { 1 } else { 0 }
	}
	for i in 0 .. dim {
		dst[i] = src[i]
	}
	return 0
}

fn new_quantized_state(cfg PqConfig) !&QuantizedState {
	cfg.validate()!
	max_pow2 := next_pq_pow2_doubled(cfg.max_vectors)
	init_pow2 := if max_pow2 < 16 { max_pow2 } else { 16 }
	mut id_to_slot := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  init_pow2
		max_cap:      max_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{
			k0: u64(0x517cc1b727220a95)
			k1: u64(0x9e3779b97f4a7c15)
		}
	}, hash.hash_u64_key, hash.eq_u64) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize pq id map')
	}
	mut live_bitmap := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: cfg.max_containers
	}) or {
		id_to_slot.destroy()
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize pq bitmap')
	}
	mut live_containers := pq_new_container_map(cfg.max_containers) or {
		live_bitmap.destroy()
		id_to_slot.destroy()
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize pq container map')
	}
	budget := alloc_pq_budget(cfg.memory_budget_bytes) or {
		live_containers.destroy()
		live_bitmap.destroy()
		id_to_slot.destroy()
		return err
	}
	return &QuantizedState{
		cfg:             cfg
		codebook:        []f64{}
		codes:           []u8{}
		slot_ids:        []vector.VectorId{}
		slot_zero_norm:  []u8{}
		id_to_slot:      id_to_slot
		live_bitmap:     live_bitmap
		live_containers: live_containers
		budget:          budget
	}
}

fn free_quantized_state(mut st QuantizedState) {
	if st.has_active_lease {
		st.active_lease.close()
		st.has_active_lease = false
	}
	unsafe {
		if st.codebook.cap > 0 {
			st.codebook.free()
		}
		if st.codes.cap > 0 {
			st.codes.free()
		}
		if st.slot_ids.cap > 0 {
			st.slot_ids.free()
		}
		if st.slot_zero_norm.cap > 0 {
			st.slot_zero_norm.free()
		}
	}
	st.id_to_slot.destroy()
	st.live_bitmap.destroy()
	st.live_containers.destroy()
	st.budget.destroy()
	unsafe {
		free(st)
	}
}

fn (mut st QuantizedState) update_aggregate_lease(new_used u64) ! {
	if new_used == st.used_bytes {
		return
	}
	if new_used > st.used_bytes {
		delta := new_used - st.used_bytes
		mut probe := st.budget.acquire(delta) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq memory_budget_bytes exceeded')
		}
		probe.close()
	}
	if st.has_active_lease {
		st.active_lease.close()
		st.has_active_lease = false
	}
	if new_used > 0 {
		st.active_lease = st.budget.acquire(new_used) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq memory_budget_bytes exceeded')
		}
		st.has_active_lease = true
	}
	st.used_bytes = new_used
}

// new_quantized_index validates cfg and constructs an untrained QuantizedIndex.
pub fn new_quantized_index(cfg PqConfig) !QuantizedIndex {
	st := new_quantized_state(cfg)!
	return QuantizedIndex{
		state:       st
		initialized: true
	}
}

// is_valid reports whether q is initialized and not destroyed.
pub fn (q &QuantizedIndex) is_valid() bool {
	return q.initialized && q.state != unsafe { nil }
}

// is_trained reports whether PQ codebooks have been trained.
pub fn (q &QuantizedIndex) is_trained() bool {
	return q.initialized && q.state != unsafe { nil } && q.state.trained
}

// len returns the count of indexed quantized vectors.
pub fn (q &QuantizedIndex) len() int {
	if !q.initialized || q.state == unsafe { nil } {
		return 0
	}
	return q.state.live_count
}

// dim returns the fixed vector dimension.
pub fn (q &QuantizedIndex) dim() int {
	if !q.initialized || q.state == unsafe { nil } {
		return 0
	}
	return q.state.cfg.dim
}

// subspaces returns the number of PQ subspaces (bytes per encoded vector).
pub fn (q &QuantizedIndex) subspaces() int {
	if !q.initialized || q.state == unsafe { nil } {
		return 0
	}
	return q.state.cfg.subspaces
}

// contains reports whether id is currently indexed.
pub fn (q &QuantizedIndex) contains(id vector.VectorId) bool {
	if !q.initialized || q.state == unsafe { nil } || q.state.closed || id == 0 {
		return false
	}
	return q.state.id_to_slot.contains(u64(id))
}

// stats returns descriptive training, count, and memory budget statistics.
pub fn (q &QuantizedIndex) stats() PqStats {
	if !q.initialized || q.state == unsafe { nil } {
		return PqStats{}
	}
	st := q.state
	return PqStats{
		trained:                st.trained
		live_count:             st.live_count
		dim:                    st.cfg.dim
		subspaces:              st.cfg.subspaces
		centroids_per_subspace: st.cfg.centroids_per_subspace
		bytes_per_code:         st.cfg.subspaces
		memory_used_bytes:      st.budget.used()
		memory_limit_bytes:     st.cfg.memory_budget_bytes
	}
}

struct ScaledDist {
	scale f64
	ssq   f64
}

struct PqInput {
	values    []f64
	normalize bool
	divisor   f64
	scale_up  f64
}

fn plan_pq_input(src []f64, cfg PqConfig) !PqInput {
	validate_pq_vec(src, cfg.dim)!
	if cfg.normalize != .l2_normalize {
		return PqInput{ values: src }
	}
	norm := numeric.norm_l2(src, .reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector coordinate')
	}
	if norm == 0.0 && cfg.zero_norm == .reject {
		return errors.new_literal(err_zero_norm, .invalid_input, 'zero-norm vector rejected')
	}
	if norm > 0.0 && norm < 1e-290 {
		// Match vector.normalize_into's exact power-of-two rescaling.
		pow2_512 := math.f64_from_bits(u64(1023 + 512) << 52)
		mut scale := 0.0
		mut ssq := 1.0
		for x in src {
			v := math.abs((x * pow2_512) * pow2_512)
			if v != 0.0 {
				if scale < v {
					r := scale / v
					ssq = 1.0 + ssq * r * r
					scale = v
				} else {
					r := v / scale
					ssq += r * r
				}
			}
		}
		divisor := scale * math.sqrt(ssq)
		if !math.is_finite(divisor) || divisor == 0.0 {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector coordinate')
		}
		return PqInput{
			values:    src
			normalize: true
			divisor:   divisor
			scale_up:  pow2_512
		}
	}
	return PqInput{
		values:    src
		normalize: true
		divisor:   norm
	}
}

fn (input PqInput) coord(i int) f64 {
	if !input.normalize {
		return input.values[i]
	}
	if input.divisor == 0.0 {
		return 0.0
	}
	x := input.values[i]
	return if input.scale_up != 0.0 {
		((x * input.scale_up) * input.scale_up) / input.divisor
	} else {
		x / input.divisor
	}
}

fn sub_l2_scaled_dist(a []f64, a_off int, b []f64, b_off int, sub_dim int) ScaledDist {
	return pq_input_dist(PqInput{ values: a }, a_off, b, b_off, sub_dim)
}

fn pq_input_dist(a PqInput, a_off int, b []f64, b_off int, sub_dim int) ScaledDist {
	mut scale := 0.0
	mut ssq := 1.0
	for j in 0 .. sub_dim {
		// Halving before subtracting prevents +Inf when a and b are near +-max_f64.
		h := 0.5 * a.coord(a_off + j) - 0.5 * b[b_off + j]
		abs_h := math.abs(h)
		if abs_h != 0.0 {
			if scale < abs_h {
				r := scale / abs_h
				ssq = 1.0 + ssq * r * r
				scale = abs_h
			} else {
				r := abs_h / scale
				ssq += r * r
			}
		}
	}
	return ScaledDist{
		scale: scale
		ssq:   ssq
	}
}

fn scaled_dist_less(d1 ScaledDist, d2 ScaledDist) bool {
	if d1.scale == 0.0 {
		return d2.scale > 0.0
	}
	if d2.scale == 0.0 {
		return false
	}
	if d1.scale <= d2.scale {
		r := d1.scale / d2.scale
		return (r * r) * d1.ssq < d2.ssq
	}
	r := d2.scale / d1.scale
	return d1.ssq < (r * r) * d2.ssq
}

fn sub_l2_sq(a []f64, a_off int, b []f64, b_off int, sub_dim int) f64 {
	mut acc := 0.0
	for j in 0 .. sub_dim {
		d := a[a_off + j] - b[b_off + j]
		acc += d * d
	}
	return acc
}

// train fits per-subspace k-means++ codebooks on a flat contiguous samples buffer
// (len == sample_count * dim, sample_count >= centroids_per_subspace; error-atomic on failure).
pub fn (mut q QuantizedIndex) train(ctx &bctx.Context, samples []f64) !TrainReport {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	mut st := q.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'quantized index is closed')
	}
	check_pq_ctx(ctx)!
	if st.trained {
		return errors.new_literal(err_already_trained, .conflict, 'quantized index is already trained')
	}
	dim := st.cfg.dim
	if samples.len == 0 || samples.len % dim != 0 {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'samples length must be a non-zero multiple of dim')
	}
	n := samples.len / dim
	k_sub := st.cfg.centroids_per_subspace
	if n < k_sub {
		return errors.new_literal(err_insufficient_samples, .invalid_input, 'sample count must be >= centroids_per_subspace')
	}
	for v in samples {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite training sample coordinate')
		}
	}

	mut work := []f64{len: samples.len, cap: samples.len}
	defer {
		unsafe { work.free() }
	}
	if st.cfg.normalize == .l2_normalize {
		mut scratch := []f64{len: dim, cap: dim}
		defer {
			unsafe { scratch.free() }
		}
		for i in 0 .. n {
			base := i * dim
			src := unsafe { samples[base..base + dim] }
			_ = vector.normalize_into(src, mut scratch, st.cfg.zero_norm) or {
				return map_pq_vec_err(err)
			}
			for d in 0 .. dim {
				work[base + d] = scratch[d]
			}
		}
	} else {
		for i in 0 .. samples.len {
			work[i] = samples[i]
		}
	}

	cb_bytes := pq_codebook_bytes(st.cfg)
	mut cb_probe := st.budget.acquire(cb_bytes) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq codebook exceeds memory_budget_bytes')
	}
	mut committed := false
	defer {
		if !committed {
			cb_probe.close()
		}
	}

	subspaces := st.cfg.subspaces
	sub_dim := dim / subspaces
	cb_len := subspaces * k_sub * sub_dim
	mut cb := []f64{len: cb_len, cap: cb_len}
	defer {
		if !committed {
			unsafe { cb.free() }
		}
	}

	mut min_sq_dist := []f64{len: n, cap: n}
	mut chosen := []u8{len: n, cap: n}
	mut assign := []int{len: n, cap: n}
	mut sample_err := []ScaledDist{len: n, cap: n}
	mut counts := []int{len: k_sub, cap: k_sub}
	mut means := []f64{len: k_sub * sub_dim, cap: k_sub * sub_dim}
	defer {
		unsafe {
			min_sq_dist.free()
			chosen.free()
			assign.free()
			sample_err.free()
			counts.free()
			means.free()
		}
	}

	mut rng := random.seeded(st.cfg.seed, st.cfg.rng_algo) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize pq rng')
	}

	for s in 0 .. subspaces {
		check_pq_ctx(ctx)!
		sub_off := s * sub_dim
		cb_s_off := s * k_sub * sub_dim

		// Deterministic k-means++ seeding.
		for i in 0 .. n {
			chosen[i] = 0
		}
		idx0_u64 := rng.next_u64_bounded(u64(n)) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_config, .invalid_input, 'rng failure during pq training')
		}
		idx0 := int(idx0_u64)
		chosen[idx0] = 1
		for j in 0 .. sub_dim {
			cb[cb_s_off + j] = work[idx0 * dim + sub_off + j]
		}
		for i in 0 .. n {
			min_sq_dist[i] = sub_l2_sq(work, i * dim + sub_off, cb, cb_s_off, sub_dim)
		}

		for c in 1 .. k_sub {
			mut total := 0.0
			for i in 0 .. n {
				total += min_sq_dist[i]
			}
			mut pick := -1
			if total <= 0.0 || !math.is_finite(total) {
				for i in 0 .. n {
					if chosen[i] == 0 {
						pick = i
						break
					}
				}
				if pick < 0 {
					pick = c % n
				}
			} else {
				u := rng.next_f64_unit() or {
					errors.destroy_error(err)
					return errors.new_literal(err_invalid_config, .invalid_input, 'rng failure during pq training')
				}
				target := u * total
				mut acc := 0.0
				for i in 0 .. n {
					acc += min_sq_dist[i]
					if acc >= target && chosen[i] == 0 {
						pick = i
						break
					}
				}
				if pick < 0 {
					for i in 0 .. n {
						if chosen[i] == 0 && min_sq_dist[i] > 0.0 {
							pick = i
						}
					}
				}
				if pick < 0 {
					for i in 0 .. n {
						if chosen[i] == 0 {
							pick = i
							break
						}
					}
				}
			}
			chosen[pick] = 1
			c_off := cb_s_off + c * sub_dim
			for j in 0 .. sub_dim {
				cb[c_off + j] = work[pick * dim + sub_off + j]
			}
			if c + 1 < k_sub {
				for i in 0 .. n {
					d := sub_l2_sq(work, i * dim + sub_off, cb, c_off, sub_dim)
					if d < min_sq_dist[i] {
						min_sq_dist[i] = d
					}
				}
			}
		}

		// Lloyd iterations with overflow-safe Welford mean updates and empty-cluster rescue.
		for _ in 0 .. st.cfg.kmeans_iters {
			check_pq_ctx(ctx)!
			for c in 0 .. k_sub {
				counts[c] = 0
			}
			for i in 0 .. means.len {
				means[i] = 0.0
			}
			for i in 0 .. n {
				w_off := i * dim + sub_off
				mut best_c := 0
				mut best_d := sub_l2_scaled_dist(work, w_off, cb, cb_s_off, sub_dim)
				for c in 1 .. k_sub {
					d := sub_l2_scaled_dist(work, w_off, cb, cb_s_off + c * sub_dim, sub_dim)
					if scaled_dist_less(d, best_d) {
						best_d = d
						best_c = c
					}
				}
				assign[i] = best_c
				sample_err[i] = best_d
				counts[best_c]++
				cnt_f := f64(counts[best_c])
				m_off := best_c * sub_dim
				for j in 0 .. sub_dim {
					x := work[w_off + j]
					means[m_off + j] += (x / cnt_f) - (means[m_off + j] / cnt_f)
				}
			}
			for c in 0 .. k_sub {
				if counts[c] == 0 {
					mut best_i := -1
					mut max_err := ScaledDist{}
					for i in 0 .. n {
						if counts[assign[i]] > 1 && (best_i < 0 || scaled_dist_less(max_err, sample_err[i])) {
							max_err = sample_err[i]
							best_i = i
						}
					}
					if best_i < 0 {
						best_i = c % n
					}
					old_c := assign[best_i]
					w_off := best_i * dim + sub_off
					old_off := old_c * sub_dim
					new_off := c * sub_dim
					counts[old_c]--
					counts[c]++
					assign[best_i] = c
					sample_err[best_i] = ScaledDist{}
					for j in 0 .. sub_dim {
						means[new_off + j] = work[w_off + j]
						means[old_off + j] = 0.0
					}
					mut old_seen := 0
					for i in 0 .. n {
						if assign[i] == old_c {
							old_seen++
							cnt_f := f64(old_seen)
							wi_off := i * dim + sub_off
							for j in 0 .. sub_dim {
								x := work[wi_off + j]
								means[old_off + j] += (x / cnt_f) - (means[old_off + j] / cnt_f)
							}
						}
					}
				}
			}
			for c in 0 .. k_sub {
				c_off := cb_s_off + c * sub_dim
				m_off := c * sub_dim
				for j in 0 .. sub_dim {
					cb[c_off + j] = means[m_off + j]
				}
			}
		}
	}

	mut total_sq_err := 0.0
	for i in 0 .. n {
		w_base := i * dim
		for s in 0 .. subspaces {
			sub_off := s * sub_dim
			cb_s_off := s * k_sub * sub_dim
			mut best_d := sub_l2_sq(work, w_base + sub_off, cb, cb_s_off, sub_dim)
			for c in 1 .. k_sub {
				d := sub_l2_sq(work, w_base + sub_off, cb, cb_s_off + c * sub_dim, sub_dim)
				if d < best_d {
					best_d = d
				}
			}
			total_sq_err += best_d
		}
	}
	mse := total_sq_err / (f64(n) * f64(dim))
	for v in cb {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite trained pq centroid')
		}
	}
	if !math.is_finite(mse) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite pq reconstruction mse')
	}

	cb_probe.close()
	st.update_aggregate_lease(cb_bytes)!
	st.codebook = cb
	st.trained = true
	committed = true
	return TrainReport{
		samples_used:           n
		subspaces:              subspaces
		centroids_per_subspace: k_sub
		iterations_run:         st.cfg.kmeans_iters
		reconstruction_mse:     mse
	}
}

fn (st &QuantizedState) encode_prepared_into(work []f64, mut dst []u8) {
	sub_dim := st.cfg.dim / st.cfg.subspaces
	input := PqInput{ values: work }
	for s in 0 .. st.cfg.subspaces {
		dst[s] = st.best_pq_code(input, s, sub_dim)
	}
}

fn (st &QuantizedState) best_pq_code(input PqInput, s int, sub_dim int) u8 {
	k_sub := st.cfg.centroids_per_subspace
	sub_off := s * sub_dim
	cb_s_off := s * k_sub * sub_dim
	mut best_c := 0
	mut best_d := pq_input_dist(input, sub_off, st.codebook, cb_s_off, sub_dim)
	for c in 1 .. k_sub {
		d := pq_input_dist(input, sub_off, st.codebook, cb_s_off + c * sub_dim, sub_dim)
		if scaled_dist_less(d, best_d) {
			best_d = d
			best_c = c
		}
	}
	return u8(best_c)
}

// encode_into quantizes vec into dst (len == subspaces) without mutating dst on error.
pub fn (q &QuantizedIndex) encode_into(vec []f64, mut dst []u8) ! {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	st := q.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'quantized index is closed')
	}
	if !st.trained {
		return errors.new_literal(err_not_trained, .conflict, 'quantized index is not trained')
	}
	if vec.len != st.cfg.dim || dst.len != st.cfg.subspaces {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'encode_into dimension mismatch')
	}
	input := plan_pq_input(vec, st.cfg)!
	sub_dim := st.cfg.dim / st.cfg.subspaces
	src := uint(vec.data)
	out := uint(dst.data)
	mut cut := -1
	if out > src && out - src < uint(vec.len) * sizeof(f64) {
		width := uint(sub_dim) * sizeof(f64)
		candidate := (out - src) / (width - 1)
		cut = if candidate < uint(dst.len) { int(candidate) } else { dst.len - 1 }
	}
	// For aliased slices, write the prefix backward from the last code whose
	// address is at or after its subspace start. Write the remaining suffix forward.
	for s := cut; s >= 0; s-- {
		dst[s] = st.best_pq_code(input, s, sub_dim)
	}
	for s in cut + 1 .. dst.len {
		dst[s] = st.best_pq_code(input, s, sub_dim)
	}
}

// reconstruct_into decodes PQ codes into dst (len == dim) without mutating dst on error.
pub fn (q &QuantizedIndex) reconstruct_into(codes []u8, mut dst []f64) ! {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	st := q.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'quantized index is closed')
	}
	if !st.trained {
		return errors.new_literal(err_not_trained, .conflict, 'quantized index is not trained')
	}
	subspaces := st.cfg.subspaces
	if codes.len != subspaces || dst.len != st.cfg.dim {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'reconstruct_into dimension mismatch')
	}
	k_sub := st.cfg.centroids_per_subspace
	for s in 0 .. subspaces {
		if int(codes[s]) >= k_sub {
			return errors.new_literal(err_invalid_options, .invalid_input, 'centroid code out of range')
		}
	}
	sub_dim := st.cfg.dim / subspaces
	for s in 0 .. subspaces {
		c := int(codes[s])
		cb_off := (s * k_sub + c) * sub_dim
		dst_off := s * sub_dim
		for j in 0 .. sub_dim {
			dst[dst_off + j] = st.codebook[cb_off + j]
		}
	}
}

fn (mut st QuantizedState) ensure_slot_cap(needed int) ! {
	if needed <= st.slot_cap {
		return
	}
	mut new_cap := if st.slot_cap == 0 { 16 } else { st.slot_cap * 2 }
	if new_cap < needed {
		new_cap = needed
	}
	if new_cap > st.cfg.max_vectors {
		new_cap = st.cfg.max_vectors
	}
	if new_cap < needed {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq max_vectors exceeded')
	}
	subspaces := st.cfg.subspaces
	mut new_codes := []u8{len: new_cap * subspaces, cap: new_cap * subspaces}
	mut new_ids := []vector.VectorId{len: new_cap, cap: new_cap}
	mut new_zn := []u8{len: new_cap, cap: new_cap}
	if st.live_count > 0 {
		code_bytes := st.live_count * subspaces
		for i in 0 .. code_bytes {
			new_codes[i] = st.codes[i]
		}
		for i in 0 .. st.live_count {
			new_ids[i] = st.slot_ids[i]
			new_zn[i] = st.slot_zero_norm[i]
		}
	}
	unsafe {
		if st.codes.cap > 0 {
			st.codes.free()
		}
		if st.slot_ids.cap > 0 {
			st.slot_ids.free()
		}
		if st.slot_zero_norm.cap > 0 {
			st.slot_zero_norm.free()
		}
	}
	st.codes = new_codes
	st.slot_ids = new_ids
	st.slot_zero_norm = new_zn
	st.slot_cap = new_cap
}

fn (mut st QuantizedState) insert_or_upsert(id vector.VectorId, vec []f64, is_upsert bool) ! {
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'quantized index is closed')
	}
	if !st.trained {
		return errors.new_literal(err_not_trained, .conflict, 'quantized index is not trained')
	}
	existing_slot := st.id_to_slot.get(u64(id)) or { -1 }
	if !is_upsert && existing_slot >= 0 {
		return errors.new_literal(err_duplicate_id, .conflict, 'duplicate vector id in quantized index')
	}
	is_new := existing_slot < 0
	if is_new && st.live_count >= st.cfg.max_vectors {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq max_vectors exceeded')
	}
	if is_new
		&& !pq_can_add_to_bitmap(&st.live_bitmap, &st.live_containers, u32(id), st.cfg.max_containers) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq max_containers exceeded')
	}
	mut work := []f64{len: st.cfg.dim, cap: st.cfg.dim}
	defer {
		unsafe { work.free() }
	}
	is_zero := prepare_pq_vec_into(vec, mut work, st.cfg.dim, st.cfg.normalize, st.cfg.zero_norm)!
	subspaces := st.cfg.subspaces
	mut tmp_codes := []u8{len: subspaces, cap: subspaces}
	defer {
		unsafe { tmp_codes.free() }
	}
	st.encode_prepared_into(work, mut tmp_codes)
	zn_flag := if is_zero != 0 { u8(1) } else { u8(0) }

	if !is_new {
		base := existing_slot * subspaces
		for s in 0 .. subspaces {
			st.codes[base + s] = tmp_codes[s]
		}
		st.slot_zero_norm[existing_slot] = zn_flag
		return
	}

	entry_bytes := pq_entry_bytes(subspaces)
	mut probe := st.budget.acquire(entry_bytes) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq memory_budget_bytes exceeded')
	}
	mut committed := false
	defer {
		if !committed {
			probe.close()
		}
	}
	slot := st.live_count
	st.ensure_slot_cap(slot + 1)!
	added_bm := st.live_bitmap.add(u32(id)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq max_containers exceeded')
	}
	if added_bm {
		pq_record_bitmap_add(mut st.live_containers, u32(id)) or {
			if _ := st.live_bitmap.remove(u32(id)) {
			} else {
				errors.destroy_error(err)
			}
			return err
		}
	}
	st.id_to_slot.set(u64(id), slot) or {
		if added_bm {
			if _ := st.live_bitmap.remove(u32(id)) {
			} else {
				errors.destroy_error(err)
			}
			pq_record_bitmap_remove(mut st.live_containers, u32(id))
		}
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'pq id map capacity exceeded')
	}
	base := slot * subspaces
	for s in 0 .. subspaces {
		st.codes[base + s] = tmp_codes[s]
	}
	st.slot_ids[slot] = id
	st.slot_zero_norm[slot] = zn_flag
	st.live_count++
	probe.close()
	new_used := st.used_bytes + entry_bytes
	st.update_aggregate_lease(new_used)!
	committed = true
}

// add strictly inserts quantized vec under id, failing if untrained or duplicate.
pub fn (mut q QuantizedIndex) add(id vector.VectorId, vec []f64) ! {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := q.state
	st.insert_or_upsert(id, vec, false)!
}

// upsert inserts or atomically replaces quantized codes for id.
pub fn (mut q QuantizedIndex) upsert(id vector.VectorId, vec []f64) ! {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := q.state
	st.insert_or_upsert(id, vec, true)!
}

// remove deletes id if present, returning vector.RemoveResult{ removed: true } when deleted.
pub fn (mut q QuantizedIndex) remove(id vector.VectorId) !vector.RemoveResult {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	mut st := q.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'quantized index is closed')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	slot := st.id_to_slot.get(u64(id)) or {
		return vector.RemoveResult{
			removed: false
		}
	}
	last := st.live_count - 1
	if slot != last {
		subspaces := st.cfg.subspaces
		dst_base := slot * subspaces
		src_base := last * subspaces
		for s in 0 .. subspaces {
			st.codes[dst_base + s] = st.codes[src_base + s]
		}
		moved_id := st.slot_ids[last]
		st.slot_ids[slot] = moved_id
		st.slot_zero_norm[slot] = st.slot_zero_norm[last]
		st.id_to_slot.set(u64(moved_id), slot) or { errors.destroy_error(err) }
	}
	_ = st.id_to_slot.remove(u64(id))
	if removed_bm := st.live_bitmap.remove(u32(id)) {
		if removed_bm {
			pq_record_bitmap_remove(mut st.live_containers, u32(id))
		}
	} else {
		errors.destroy_error(err)
	}
	st.live_count--
	new_used := st.used_bytes - pq_entry_bytes(st.cfg.subspaces)
	st.update_aggregate_lease(new_used) or { errors.destroy_error(err) }
	return vector.RemoveResult{
		removed: true
	}
}

// get_codes_into copies the stored PQ u8 codes for id into dst without reallocating.
pub fn (q &QuantizedIndex) get_codes_into(id vector.VectorId, mut dst []u8) ! {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	st := q.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'quantized index is closed')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	if dst.len != st.cfg.subspaces {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'dst code length mismatch')
	}
	slot := st.id_to_slot.get(u64(id)) or {
		return errors.new_literal(err_not_found, .not_found, 'vector id not found in quantized index')
	}
	base := slot * st.cfg.subspaces
	for s in 0 .. st.cfg.subspaces {
		dst[s] = st.codes[base + s]
	}
}

fn pq_heap_sift_up(mut h []vector.Neighbor, idx_in int, tie vector.TieBreakPolicy) {
	mut idx := idx_in
	for idx > 0 {
		parent := (idx - 1) / 2
		c := vector.compare_neighbors(h[idx], h[parent], tie) or {
			errors.destroy_error(err)
			0
		}
		if -c >= 0 {
			break
		}
		tmp := h[idx]
		h[idx] = h[parent]
		h[parent] = tmp
		idx = parent
	}
}

fn pq_heap_sift_down(mut h []vector.Neighbor, idx_in int, tie vector.TieBreakPolicy) {
	mut idx := idx_in
	n := h.len
	for {
		left := idx * 2 + 1
		if left >= n {
			break
		}
		right := left + 1
		mut best := left
		if right < n {
			cr := vector.compare_neighbors(h[right], h[left], tie) or {
				errors.destroy_error(err)
				0
			}
			if -cr < 0 {
				best = right
			}
		}
		cb := vector.compare_neighbors(h[best], h[idx], tie) or {
			errors.destroy_error(err)
			0
		}
		if -cb >= 0 {
			break
		}
		tmp := h[idx]
		h[idx] = h[best]
		h[best] = tmp
		idx = best
	}
}

fn pq_heap_push(mut h []vector.Neighbor, item vector.Neighbor, tie vector.TieBreakPolicy) {
	h << item
	pq_heap_sift_up(mut h, h.len - 1, tie)
}

fn pq_heap_replace_top(mut h []vector.Neighbor, item vector.Neighbor, tie vector.TieBreakPolicy) {
	h[0] = item
	pq_heap_sift_down(mut h, 0, tie)
}

fn pq_heap_pop(mut h []vector.Neighbor, tie vector.TieBreakPolicy) vector.Neighbor {
	top := h[0]
	last := h.len - 1
	h[0] = h[last]
	h.trim(last)
	if h.len > 0 {
		pq_heap_sift_down(mut h, 0, tie)
	}
	return top
}

fn (q &QuantizedIndex) search_adc(ctx &bctx.Context, query []f64, k int, use_filter bool, allow_ids &bitset.Bitmap) !vector.SearchResult {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	st := q.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'quantized index is closed')
	}
	if !st.trained {
		return errors.new_literal(err_not_trained, .conflict, 'quantized index is not trained')
	}
	check_pq_ctx(ctx)!
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	if use_filter && (allow_ids == unsafe { nil } || !allow_ids.is_valid()) {
		return errors.new_literal(err_uninitialized, .invalid_input, 'filter bitmap is uninitialized')
	}
	mut q_norm := []f64{len: st.cfg.dim, cap: st.cfg.dim}
	defer {
		unsafe { q_norm.free() }
	}
	query_is_zero := prepare_pq_vec_into(query, mut q_norm, st.cfg.dim, st.cfg.normalize,
		st.cfg.zero_norm)! != 0

	if st.live_count == 0 || (use_filter && allow_ids.cardinality() == 0) {
		empty := []vector.Neighbor{}
		return vector.new_search_result_with_plan(empty, 0, .quantized_approx) or {
			return map_pq_vec_err(err)
		}
	}

	subspaces := st.cfg.subspaces
	k_sub := st.cfg.centroids_per_subspace
	sub_dim := st.cfg.dim / subspaces
	mut lut := []f64{len: subspaces * k_sub, cap: subspaces * k_sub}
	defer {
		unsafe { lut.free() }
	}
	use_ip := st.cfg.metric == .cosine || st.cfg.metric == .dot_product
	for s in 0 .. subspaces {
		q_off := s * sub_dim
		cb_s_off := s * k_sub * sub_dim
		lut_s_off := s * k_sub
		for c in 0 .. k_sub {
			c_off := cb_s_off + c * sub_dim
			mut acc := 0.0
			if use_ip {
				for j in 0 .. sub_dim {
					acc += q_norm[q_off + j] * st.codebook[c_off + j]
				}
			} else {
				for j in 0 .. sub_dim {
					d := q_norm[q_off + j] - st.codebook[c_off + j]
					acc += d * d
				}
			}
			if !math.is_finite(acc) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite pq adc lookup entry')
			}
			lut[lut_s_off + c] = acc
		}
	}

	cap_k := if k < st.live_count { k } else { st.live_count }
	mut heap := []vector.Neighbor{cap: cap_k}
	unsafe {
		heap.flags.set(.noslices)
	}
	defer {
		unsafe { heap.free() }
	}

	mut visited := 0
	for slot in 0 .. st.live_count {
		if (slot & 1023) == 1023 {
			check_pq_ctx(ctx)!
		}
		vid := st.slot_ids[slot]
		if use_filter && !allow_ids.contains(u32(vid)) {
			continue
		}
		visited++
		mut dist := 0.0
		if st.cfg.metric == .cosine && st.cfg.zero_norm == .max_distance
			&& (query_is_zero || st.slot_zero_norm[slot] == 1) {
			dist = 2.0
		} else {
			base := slot * subspaces
			mut acc := 0.0
			for s in 0 .. subspaces {
				acc += lut[s * k_sub + int(st.codes[base + s])]
			}
			if !math.is_finite(acc) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite pq adc distance')
			}
			match st.cfg.metric {
				.l2_squared {
					dist = if acc < 0.0 { 0.0 } else { acc }
				}
				.l2 {
					dist = if acc <= 0.0 { 0.0 } else { math.sqrt(acc) }
				}
				.cosine {
					cos_sim := if acc > 1.0 {
						1.0
					} else if acc < -1.0 {
						-1.0
					} else {
						acc
					}
					d := 1.0 - cos_sim
					dist = if d < 0.0 {
						0.0
					} else if d > 2.0 {
						2.0
					} else {
						d
					}
				}
				.dot_product {
					dist = -acc
				}
				.unset {
					dist = 0.0
				}
			}
		}
		nb := vector.Neighbor{
			id:       vid
			distance: dist
		}
		if heap.len < cap_k {
			pq_heap_push(mut heap, nb, st.cfg.tie_break)
		} else {
			c := vector.compare_neighbors(nb, heap[0], st.cfg.tie_break) or {
				return map_pq_vec_err(err)
			}
			if c < 0 {
				pq_heap_replace_top(mut heap, nb, st.cfg.tie_break)
			}
		}
	}

	out_len := heap.len
	mut out := []vector.Neighbor{len: out_len, cap: out_len}
	defer {
		unsafe { out.free() }
	}
	for i := out_len - 1; i >= 0; i-- {
		out[i] = pq_heap_pop(mut heap, st.cfg.tie_break)
	}
	return vector.new_search_result_with_plan(out, visited, .quantized_approx) or {
		return map_pq_vec_err(err)
	}
}

// nearest performs Asymmetric Distance Computation (ADC) top-k retrieval.
pub fn (q &QuantizedIndex) nearest(ctx &bctx.Context, query []f64, k int) !vector.SearchResult {
	return q.search_adc(ctx, query, k, false, unsafe { nil })
}

// nearest_filtered performs ADC top-k retrieval strictly restricted to allow_ids.
pub fn (q &QuantizedIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap) !vector.SearchResult {
	return q.search_adc(ctx, query, k, true, allow_ids)
}

// close marks q closed; repeated calls are idempotent.
pub fn (mut q QuantizedIndex) close() ! {
	if !q.initialized || q.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quantized index is uninitialized')
	}
	q.state.closed = true
}

// destroy releases all resources owned by q. Strictly idempotent under -gc none.
pub fn (mut q QuantizedIndex) destroy() {
	if !q.initialized || q.state == unsafe { nil } {
		q.initialized = false
		return
	}
	mut st := q.state
	free_quantized_state(mut st)
	q.state = unsafe { nil }
	q.initialized = false
}
