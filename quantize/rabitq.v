// RaBitQ randomized binary vector quantization with 3-round seeded Rademacher-FWHT
// orthogonal projection, 4-bit asymmetric bit-plane POPCNT distance estimation, and
// optional exact top-M candidate reranking. Zero linalg dependency (strict Phase-06 DAG).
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

// Fixed binary framing constants for SRBQ snapshots.
pub const rabitq_magic = [u8(`S`), `R`, `B`, `Q`]!
pub const rabitq_format_version = u16(1)

const rabitq_fwht_rounds = 3

// RerankPolicy selects pure 1-bit RaBitQ estimation vs storing prepared raw vectors for
// exact top-M candidate reranking. Zero value .unset fails closed.
pub enum RerankPolicy {
	unset
	none_rerank
	exact_rerank
}

// RabitqConfig configures a RaBitQ quantized vector index. Zero value fails closed.
pub struct RabitqConfig {
pub:
	dim                 int
	metric              vector.MetricKind
	fp_mode             kernels.FpMode
	normalize           vector.NormalizeInputPolicy
	zero_norm           vector.ZeroNormPolicy
	tie_break           vector.TieBreakPolicy
	rerank              RerankPolicy
	max_vectors         int
	max_containers      int
	memory_budget_bytes u64
	seed                random.Seed
	rng_algo            random.Algorithm
	checksum            codec.ChecksumPolicy
}

fn rabitq_padded_dim(dim int) !int {
	if dim < 1 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq dim must be >= 1')
	}
	mut p := u64(16)
	for p < u64(dim) {
		if p > u64(max_int) / u64(2) {
			return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq padded dim overflows int')
		}
		p <<= 1
	}
	if p > u64(max_int) / u64(8) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq padded dim exceeds limit')
	}
	return int(p)
}

// validate checks every policy enum, checksum (.crc32c), rerank policy, and overflow-safe bounds.
pub fn (c RabitqConfig) validate() ! {
	if c.metric == .unset || c.fp_mode == .unset || c.normalize == .unset
		|| c.zero_norm == .unset || c.tie_break == .unset || c.rerank == .unset
		|| c.rng_algo == .unset || c.checksum == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq policy enum is unset')
	}
	if c.checksum != .crc32c {
		return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq index requires crc32c checksum policy')
	}
	if c.metric == .cosine && c.normalize != .l2_normalize {
		return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq cosine metric requires explicit l2_normalize policy')
	}
	if c.zero_norm == .max_distance && c.metric != .cosine {
		return errors.new_literal(err_invalid_config, .invalid_input, 'zero_norm max_distance is valid only for cosine metric')
	}
	if c.dim < 1 || u64(c.dim) > u64(max_u32) || c.max_vectors < 1
		|| u64(c.max_vectors) > u64(max_u32) || c.max_containers < 1 || c.max_containers > 65536
		|| c.memory_budget_bytes == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq bounds out of range')
	}
	d_pad := rabitq_padded_dim(c.dim)!
	n_words := (d_pad + 63) / 64
	if u64(c.max_vectors) > u64(max_int) / u64(n_words) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq code slab overflows int')
	}
	if c.rerank == .exact_rerank && u64(c.max_vectors) > (u64(max_int) / u64(8)) / u64(c.dim) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq exact rerank slab overflows int')
	}
	signs_bytes := u64(rabitq_fwht_rounds) * u64(d_pad)
	if signs_bytes > c.memory_budget_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'rabitq rotation metadata exceeds memory_budget_bytes')
	}
}

// RabitqSearchOptions configures exact candidate shortlist size for RabitqIndex search.
// When cfg.rerank == .exact_rerank, rerank_k must be >= k; when .none_rerank, rerank_k must be 0.
pub struct RabitqSearchOptions {
pub:
	rerank_k int
}

// RabitqTrainReport summarizes completed RaBitQ centroid training and average alignment <o, o_bar>.
pub struct RabitqTrainReport {
pub:
	samples_used   int
	dim            int
	padded_dim     int
	mean_alignment f64
}

// RabitqStats reports training state, compression geometry, rerank mode, and memory usage.
pub struct RabitqStats {
pub:
	trained            bool
	live_count         int
	dim                int
	padded_dim         int
	code_words         int
	bytes_per_code     int
	rerank             RerankPolicy
	memory_used_bytes  u64
	memory_limit_bytes u64
}

struct RabitqState {
mut:
	cfg              RabitqConfig
	d_pad            int
	n_words          int
	inv_sqrt_d       f64
	metric           vector.Metric
	signs            []i8
	centroid         []f64
	codes            []u64
	slot_r2          []f64
	slot_scale       []f64
	slot_signed_pop  []f64
	slot_ids         []vector.VectorId
	slot_zero_norm   []u8
	raw_vectors      []f64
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

// RabitqIndex is a single-owner approximate nearest-neighbor index backed by randomized
// binary quantization (RaBitQ) with optional exact top-M candidate reranking.
// Call train() before add()/nearest(), and destroy() idempotently under -gc none.
pub struct RabitqIndex {
mut:
	state       &RabitqState = unsafe { nil }
	initialized bool
}

fn rabitq_metadata_bytes(dim int, d_pad int) u64 {
	return u64(dim) * u64(8) + u64(rabitq_fwht_rounds) * u64(d_pad)
}

fn rabitq_entry_bytes(cfg RabitqConfig, n_words int) u64 {
	// Per-vector: codes (n_words * 8) + r2/scale/signed_pop (24) + id/zero_norm (8)
	// plus raw f64 vector (dim * 8) when exact_rerank is enabled.
	base := u64(n_words) * u64(8) + u64(32)
	if cfg.rerank == .exact_rerank {
		return base + u64(cfg.dim) * u64(8)
	}
	return base
}

fn rabitq_generate_signs(seed random.Seed, algo random.Algorithm, d_pad int) ![]i8 {
	mut rng := random.seeded(seed, algo) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid rabitq rng config')
	}
	total := rabitq_fwht_rounds * d_pad
	mut signs := []i8{len: total, cap: total}
	mut word := u64(0)
	mut bits_left := 0
	for i in 0 .. total {
		if bits_left == 0 {
			word = rng.next_u64() or {
				unsafe { signs.free() }
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_config, .invalid_input, 'rabitq rng generation failed')
			}
			bits_left = 64
		}
		signs[i] = if (word & u64(1)) == 0 { i8(1) } else { i8(-1) }
		word >>= 1
		bits_left--
	}
	return signs
}

// fwht_rotate_into applies the 3-round seeded Rademacher-FWHT orthogonal transform to src[0..dim],
// zero-padding to d_pad and writing the orthogonally rotated vector into work[0..d_pad].
fn fwht_rotate_into(src []f64, dim int, d_pad int, inv_sqrt_d f64, signs []i8, mut work []f64) {
	for i in 0 .. dim {
		work[i] = src[i]
	}
	for i in dim .. d_pad {
		work[i] = 0.0
	}
	for round in 0 .. rabitq_fwht_rounds {
		s_off := round * d_pad
		for i in 0 .. d_pad {
			if signs[s_off + i] < 0 {
				work[i] = -work[i]
			}
		}
		mut h := 1
		for h < d_pad {
			step := h * 2
			for i := 0; i < d_pad; i += step {
				for j in i .. i + h {
					x := work[j]
					y := work[j + h]
					work[j] = x + y
					work[j + h] = x - y
				}
			}
			h = step
		}
		for i in 0 .. d_pad {
			work[i] *= inv_sqrt_d
		}
	}
}

fn new_rabitq_state(cfg RabitqConfig) !&RabitqState {
	cfg.validate()!
	d_pad := rabitq_padded_dim(cfg.dim)!
	n_words := (d_pad + 63) / 64
	metric := vector.Metric{
		kind:      cfg.metric
		fp_mode:   cfg.fp_mode
		zero_norm: cfg.zero_norm
	}
	metric.validate() or { return map_pq_vec_err(err) }

	mut signs := rabitq_generate_signs(cfg.seed, cfg.rng_algo, d_pad)!
	max_pow2 := next_pq_pow2_doubled(cfg.max_vectors)
	init_pow2 := if max_pow2 < 16 { max_pow2 } else { 16 }
	mut id_to_slot := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  init_pow2
		max_cap:      max_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{
			k0: u64(0x3c6ef372fe94f82b)
			k1: u64(0xa54ff53a5f1d36f1)
		}
	}, hash.hash_u64_key, hash.eq_u64) or {
		unsafe { signs.free() }
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize rabitq id map')
	}
	mut live_bitmap := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: cfg.max_containers
	}) or {
		id_to_slot.destroy()
		unsafe { signs.free() }
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize rabitq bitmap')
	}
	mut live_containers := pq_new_container_map(cfg.max_containers) or {
		live_bitmap.destroy()
		id_to_slot.destroy()
		unsafe { signs.free() }
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize rabitq container map')
	}
	budget := alloc_pq_budget(cfg.memory_budget_bytes) or {
		live_containers.destroy()
		live_bitmap.destroy()
		id_to_slot.destroy()
		unsafe { signs.free() }
		return err
	}
	mut st := &RabitqState{
		cfg:             cfg
		d_pad:           d_pad
		n_words:         n_words
		inv_sqrt_d:      1.0 / math.sqrt(f64(d_pad))
		metric:          metric
		signs:           signs
		centroid:        []f64{}
		codes:           []u64{}
		slot_r2:         []f64{}
		slot_scale:      []f64{}
		slot_signed_pop: []f64{}
		slot_ids:        []vector.VectorId{}
		slot_zero_norm:  []u8{}
		raw_vectors:     []f64{}
		id_to_slot:      id_to_slot
		live_bitmap:     live_bitmap
		live_containers: live_containers
		budget:          budget
	}
	signs_bytes := u64(rabitq_fwht_rounds) * u64(d_pad)
	st.update_aggregate_lease(signs_bytes) or {
		free_rabitq_state(mut st)
		return err
	}
	return st
}

fn free_rabitq_state(mut st RabitqState) {
	if st.has_active_lease {
		st.active_lease.close()
		st.has_active_lease = false
	}
	unsafe {
		if st.signs.cap > 0 {
			st.signs.free()
		}
		if st.centroid.cap > 0 {
			st.centroid.free()
		}
		if st.codes.cap > 0 {
			st.codes.free()
		}
		if st.slot_r2.cap > 0 {
			st.slot_r2.free()
		}
		if st.slot_scale.cap > 0 {
			st.slot_scale.free()
		}
		if st.slot_signed_pop.cap > 0 {
			st.slot_signed_pop.free()
		}
		if st.slot_ids.cap > 0 {
			st.slot_ids.free()
		}
		if st.slot_zero_norm.cap > 0 {
			st.slot_zero_norm.free()
		}
		if st.raw_vectors.cap > 0 {
			st.raw_vectors.free()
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

fn (mut st RabitqState) update_aggregate_lease(new_used u64) ! {
	if new_used == 0 {
		if st.has_active_lease {
			st.active_lease.close()
			st.has_active_lease = false
		}
		st.used_bytes = 0
		return
	}
	if st.has_active_lease && st.active_lease.amount() == new_used {
		st.used_bytes = new_used
		return
	}
	if st.has_active_lease {
		st.active_lease.close()
		st.has_active_lease = false
	}
	lease := st.budget.acquire(new_used) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'rabitq memory_budget_bytes exceeded')
	}
	st.active_lease = lease
	st.has_active_lease = true
	st.used_bytes = new_used
}

fn (mut st RabitqState) ensure_slot_cap(min_cap int) ! {
	if min_cap <= st.slot_cap {
		return
	}
	mut new_cap := if st.slot_cap == 0 { 16 } else { st.slot_cap * 2 }
	for new_cap < min_cap {
		if new_cap > max_int / 2 {
			new_cap = min_cap
			break
		}
		new_cap *= 2
	}
	if new_cap > st.cfg.max_vectors {
		new_cap = st.cfg.max_vectors
	}
	// Cap retained slab growth to fit strictly within memory_budget_bytes (never over-allocating beyond budget).
	meta_b := rabitq_metadata_bytes(st.cfg.dim, st.d_pad)
	entry_b := rabitq_entry_bytes(st.cfg, st.n_words)
	if st.cfg.memory_budget_bytes > meta_b && entry_b > 0 {
		budget_slots := (st.cfg.memory_budget_bytes - meta_b) / entry_b
		if budget_slots < u64(new_cap) {
			capped := int(budget_slots)
			new_cap = if capped < min_cap { min_cap } else { capped }
		}
	}
	nw := st.n_words
	dim := st.cfg.dim
	mut next_codes := []u64{len: new_cap * nw, cap: new_cap * nw}
	mut next_r2 := []f64{len: new_cap, cap: new_cap}
	mut next_scale := []f64{len: new_cap, cap: new_cap}
	mut next_spop := []f64{len: new_cap, cap: new_cap}
	mut next_ids := []vector.VectorId{len: new_cap, cap: new_cap}
	mut next_zn := []u8{len: new_cap, cap: new_cap}
	mut next_raw := []f64{}
	if st.cfg.rerank == .exact_rerank {
		next_raw = []f64{len: new_cap * dim, cap: new_cap * dim}
	}
	for i in 0 .. st.live_count * nw {
		next_codes[i] = st.codes[i]
	}
	for i in 0 .. st.live_count {
		next_r2[i] = st.slot_r2[i]
		next_scale[i] = st.slot_scale[i]
		next_spop[i] = st.slot_signed_pop[i]
		next_ids[i] = st.slot_ids[i]
		next_zn[i] = st.slot_zero_norm[i]
	}
	if st.cfg.rerank == .exact_rerank {
		for i in 0 .. st.live_count * dim {
			next_raw[i] = st.raw_vectors[i]
		}
	}
	unsafe {
		if st.codes.cap > 0 {
			st.codes.free()
		}
		if st.slot_r2.cap > 0 {
			st.slot_r2.free()
		}
		if st.slot_scale.cap > 0 {
			st.slot_scale.free()
		}
		if st.slot_signed_pop.cap > 0 {
			st.slot_signed_pop.free()
		}
		if st.slot_ids.cap > 0 {
			st.slot_ids.free()
		}
		if st.slot_zero_norm.cap > 0 {
			st.slot_zero_norm.free()
		}
		if st.raw_vectors.cap > 0 {
			st.raw_vectors.free()
		}
	}
	st.codes = next_codes
	st.slot_r2 = next_r2
	st.slot_scale = next_scale
	st.slot_signed_pop = next_spop
	st.slot_ids = next_ids
	st.slot_zero_norm = next_zn
	st.raw_vectors = next_raw
	st.slot_cap = new_cap
}

// new_rabitq_index validates cfg and constructs an untrained RabitqIndex.
pub fn new_rabitq_index(cfg RabitqConfig) !RabitqIndex {
	st := new_rabitq_state(cfg)!
	return RabitqIndex{
		state:       st
		initialized: true
	}
}

// is_valid reports whether r was constructed via new_rabitq_index and not destroyed.
pub fn (r &RabitqIndex) is_valid() bool {
	return r.initialized && r.state != unsafe { nil }
}

// is_trained reports whether r.train() has completed.
pub fn (r &RabitqIndex) is_trained() bool {
	if !r.initialized || r.state == unsafe { nil } {
		return false
	}
	return r.state.trained
}

// len returns the count of live indexed vectors.
pub fn (r &RabitqIndex) len() int {
	if !r.initialized || r.state == unsafe { nil } {
		return 0
	}
	return r.state.live_count
}

// dim returns the configured vector dimension.
pub fn (r &RabitqIndex) dim() int {
	if !r.initialized || r.state == unsafe { nil } {
		return 0
	}
	return r.state.cfg.dim
}

// contains reports whether id is currently indexed.
pub fn (r &RabitqIndex) contains(id vector.VectorId) bool {
	if !r.initialized || r.state == unsafe { nil } || r.state.closed || id == 0 {
		return false
	}
	return r.state.id_to_slot.contains(u64(id))
}

// stats returns descriptive training state, compression geometry, and memory usage.
pub fn (r &RabitqIndex) stats() RabitqStats {
	if !r.initialized || r.state == unsafe { nil } {
		return RabitqStats{}
	}
	st := r.state
	return RabitqStats{
		trained:            st.trained
		live_count:         st.live_count
		dim:                st.cfg.dim
		padded_dim:         st.d_pad
		code_words:         st.n_words
		bytes_per_code:     st.n_words * 8
		rerank:             st.cfg.rerank
		memory_used_bytes:  st.budget.used()
		memory_limit_bytes: st.cfg.memory_budget_bytes
	}
}

fn (st &RabitqState) quantize_prepared_into(x_prep []f64, mut res_buf []f64, mut rot_buf []f64, mut out_words []u64) !(f64, f64, f64, f64) {
	dim := st.cfg.dim
	d_pad := st.d_pad
	nw := st.n_words
	for i in 0 .. dim {
		diff := x_prep[i] - st.centroid[i]
		if !math.is_finite(diff) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq residual coordinate')
		}
		res_buf[i] = diff
	}
	for w in 0 .. nw {
		out_words[w] = 0
	}
	r_x := numeric.norm_l2(res_buf, .reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq residual norm')
	}
	if !math.is_finite(r_x) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq residual norm')
	}
	if r_x == 0.0 {
		return 0.0, 0.0, f64(-d_pad), 1.0
	}
	r2 := r_x * r_x
	if !math.is_finite(r2) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'rabitq residual squared norm overflows finite f64')
	}
	// Normalize to a unit vector BEFORE FWHT (overlap- and subnormal-safe via vector.normalize_into)
	// so extreme finite magnitudes (1e-200, 5e-324) preserve directional codes for dot_product.
	_ = vector.normalize_into(res_buf, mut res_buf, .reject) or { return map_pq_vec_err(err) }
	fwht_rotate_into(res_buf, dim, d_pad, st.inv_sqrt_d, st.signs, mut rot_buf)
	mut sum_abs := 0.0
	mut pop_b := 0
	for j in 0 .. d_pad {
		v := rot_buf[j]
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rotated rabitq coordinate')
		}
		if v >= 0.0 {
			out_words[j >> 6] |= u64(1) << u64(j & 63)
			pop_b++
			sum_abs += v
		} else {
			sum_abs -= v
		}
	}
	align := sum_abs * st.inv_sqrt_d
	safe_align := if align < st.inv_sqrt_d { st.inv_sqrt_d } else { align }
	scale := (r_x / safe_align) * st.inv_sqrt_d
	if !math.is_finite(scale) || scale < 0.0 {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq scale factor')
	}
	if scale == 0.0 {
		for w in 0 .. nw {
			out_words[w] = 0
		}
		return 0.0, 0.0, f64(-d_pad), 1.0
	}
	signed_pop := f64(2 * pop_b - d_pad)
	return r2, scale, signed_pop, safe_align
}

// train computes the dataset centroid and verifies alignment over flat contiguous samples
// (samples.len == sample_count * dim). Fails closed if already trained or on invalid inputs.
pub fn (mut r RabitqIndex) train(ctx &bctx.Context, samples []f64) !RabitqTrainReport {
	if !r.initialized || r.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'rabitq index is uninitialized')
	}
	mut st := r.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'rabitq index is closed')
	}
	if st.trained {
		return errors.new_literal(err_already_trained, .conflict, 'rabitq index is already trained')
	}
	check_pq_ctx(ctx)!
	dim := st.cfg.dim
	if samples.len == 0 || samples.len % dim != 0 {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'training samples length must be a positive multiple of dim')
	}
	n_samples := samples.len / dim
	meta_bytes := rabitq_metadata_bytes(dim, st.d_pad)
	if meta_bytes > st.cfg.memory_budget_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'rabitq metadata exceeds memory_budget_bytes')
	}

	mut centroid := []f64{len: dim, cap: dim}
	mut work := []f64{len: dim, cap: dim}
	mut res_buf := []f64{len: dim, cap: dim}
	mut rot_buf := []f64{len: st.d_pad, cap: st.d_pad}
	mut tmp_words := []u64{len: st.n_words, cap: st.n_words}
	mut ok := false
	defer {
		unsafe {
			work.free()
			res_buf.free()
			rot_buf.free()
			tmp_words.free()
			if !ok {
				centroid.free()
			}
		}
	}

	// Pass 1: validate all samples and compute online mean centroid (overflow-safe).
	for s in 0 .. n_samples {
		if (s & 63) == 63 {
			check_pq_ctx(ctx)!
		}
		off := s * dim
		src := unsafe { samples[off..off + dim] }
		_ = prepare_pq_vec_into(src, mut work, dim, st.cfg.normalize, st.cfg.zero_norm)!
		inv_cnt := 1.0 / f64(s + 1)
		for j in 0 .. dim {
			centroid[j] += (work[j] - centroid[j]) * inv_cnt
		}
	}
	for j in 0 .. dim {
		if !math.is_finite(centroid[j]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq centroid')
		}
	}

	// Pass 2: measure empirical mean alignment <o, o_bar> on training samples (scaled overflow-safe).
	mut align_sum := 0.0
	for s in 0 .. n_samples {
		if (s & 63) == 63 {
			check_pq_ctx(ctx)!
		}
		off := s * dim
		src := unsafe { samples[off..off + dim] }
		_ = prepare_pq_vec_into(src, mut work, dim, st.cfg.normalize, st.cfg.zero_norm)!
		for j in 0 .. dim {
			diff := work[j] - centroid[j]
			if !math.is_finite(diff) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite training residual')
			}
			res_buf[j] = diff
		}
		r_x := numeric.norm_l2(res_buf, .reject) or {
			errors.destroy_error(err)
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite training residual norm')
		}
		if r_x == 0.0 {
			align_sum += 1.0
		} else {
			if !math.is_finite(r_x * r_x) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'training residual squared norm overflows f64')
			}
			for j in 0 .. dim {
				res_buf[j] /= r_x
			}
			fwht_rotate_into(res_buf, dim, st.d_pad, st.inv_sqrt_d, st.signs, mut rot_buf)
			mut sum_abs := 0.0
			for j in 0 .. st.d_pad {
				sum_abs += math.abs(rot_buf[j])
			}
			align_sum += sum_abs * st.inv_sqrt_d
		}
	}

	st.update_aggregate_lease(meta_bytes)!
	st.centroid = centroid
	st.trained = true
	ok = true
	return RabitqTrainReport{
		samples_used:   n_samples
		dim:            dim
		padded_dim:     st.d_pad
		mean_alignment: align_sum / f64(n_samples)
	}
}

fn (mut st RabitqState) insert_or_upsert(id vector.VectorId, vec []f64, is_upsert bool) ! {
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'rabitq index is closed')
	}
	if !st.trained {
		return errors.new_literal(err_not_trained, .conflict, 'rabitq index is not trained')
	}
	existing_slot := st.id_to_slot.get(u64(id)) or { -1 }
	is_new := existing_slot < 0
	if !is_new && !is_upsert {
		return errors.new_literal(err_duplicate_id, .conflict, 'duplicate vector id in rabitq index')
	}
	if is_new && st.live_count >= st.cfg.max_vectors {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'rabitq max_vectors exceeded')
	}
	if is_new
		&& !pq_can_add_to_bitmap(&st.live_bitmap, &st.live_containers, u32(id), st.cfg.max_containers) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'rabitq max_containers exceeded')
	}

	dim := st.cfg.dim
	nw := st.n_words
	mut work := []f64{len: dim, cap: dim}
	mut res_buf := []f64{len: dim, cap: dim}
	mut rot_buf := []f64{len: st.d_pad, cap: st.d_pad}
	mut tmp_words := []u64{len: nw, cap: nw}
	defer {
		unsafe {
			work.free()
			res_buf.free()
			rot_buf.free()
			tmp_words.free()
		}
	}
	is_zero := prepare_pq_vec_into(vec, mut work, dim, st.cfg.normalize, st.cfg.zero_norm)!
	r2, scale, signed_pop, _ := st.quantize_prepared_into(work, mut res_buf, mut rot_buf,
		mut tmp_words)!
	zn_flag := if is_zero != 0 { u8(1) } else { u8(0) }

	if !is_new {
		w_base := existing_slot * nw
		for w in 0 .. nw {
			st.codes[w_base + w] = tmp_words[w]
		}
		st.slot_r2[existing_slot] = r2
		st.slot_scale[existing_slot] = scale
		st.slot_signed_pop[existing_slot] = signed_pop
		st.slot_zero_norm[existing_slot] = zn_flag
		if st.cfg.rerank == .exact_rerank {
			r_base := existing_slot * dim
			for j in 0 .. dim {
				st.raw_vectors[r_base + j] = work[j]
			}
		}
		return
	}

	entry_bytes := rabitq_entry_bytes(st.cfg, nw)
	mut probe := st.budget.acquire(entry_bytes) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'rabitq memory_budget_bytes exceeded')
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
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'rabitq max_containers exceeded')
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
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'rabitq id map capacity exceeded')
	}
	w_base := slot * nw
	for w in 0 .. nw {
		st.codes[w_base + w] = tmp_words[w]
	}
	st.slot_r2[slot] = r2
	st.slot_scale[slot] = scale
	st.slot_signed_pop[slot] = signed_pop
	st.slot_ids[slot] = id
	st.slot_zero_norm[slot] = zn_flag
	if st.cfg.rerank == .exact_rerank {
		r_base := slot * dim
		for j in 0 .. dim {
			st.raw_vectors[r_base + j] = work[j]
		}
	}
	st.live_count++
	probe.close()
	st.update_aggregate_lease(st.used_bytes + entry_bytes)!
	committed = true
}

// add strictly inserts vec under id, failing atomically if untrained or duplicate.
pub fn (mut r RabitqIndex) add(id vector.VectorId, vec []f64) ! {
	if !r.initialized || r.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'rabitq index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := r.state
	st.insert_or_upsert(id, vec, false)!
}

// upsert inserts or atomically replaces vec under id.
pub fn (mut r RabitqIndex) upsert(id vector.VectorId, vec []f64) ! {
	if !r.initialized || r.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'rabitq index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := r.state
	st.insert_or_upsert(id, vec, true)!
}

// remove deletes id if present, returning vector.RemoveResult{ removed: true } when deleted.
pub fn (mut r RabitqIndex) remove(id vector.VectorId) !vector.RemoveResult {
	if !r.initialized || r.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'rabitq index is uninitialized')
	}
	mut st := r.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'rabitq index is closed')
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
		nw := st.n_words
		dst_w := slot * nw
		src_w := last * nw
		for w in 0 .. nw {
			st.codes[dst_w + w] = st.codes[src_w + w]
		}
		st.slot_r2[slot] = st.slot_r2[last]
		st.slot_scale[slot] = st.slot_scale[last]
		st.slot_signed_pop[slot] = st.slot_signed_pop[last]
		moved_id := st.slot_ids[last]
		st.slot_ids[slot] = moved_id
		st.slot_zero_norm[slot] = st.slot_zero_norm[last]
		if st.cfg.rerank == .exact_rerank {
			dim := st.cfg.dim
			dst_r := slot * dim
			src_r := last * dim
			for j in 0 .. dim {
				st.raw_vectors[dst_r + j] = st.raw_vectors[src_r + j]
			}
		}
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
	entry_bytes := rabitq_entry_bytes(st.cfg, st.n_words)
	new_used := if st.used_bytes >= entry_bytes { st.used_bytes - entry_bytes } else { u64(0) }
	st.update_aggregate_lease(new_used) or { errors.destroy_error(err) }
	return vector.RemoveResult{
		removed: true
	}
}

struct RabitqSlotCand {
	slot int
	id   vector.VectorId
	dist f64
}

@[inline]
fn rabitq_cand_worse(a RabitqSlotCand, b RabitqSlotCand, tie vector.TieBreakPolicy) bool {
	if a.dist != b.dist {
		return a.dist > b.dist
	}
	return if tie == .id_asc { a.id > b.id } else { a.id < b.id }
}

fn rabitq_heap_sift_up(mut h []RabitqSlotCand, idx_in int, tie vector.TieBreakPolicy) {
	mut idx := idx_in
	for idx > 0 {
		parent := (idx - 1) / 2
		if !rabitq_cand_worse(h[idx], h[parent], tie) {
			break
		}
		tmp := h[idx]
		h[idx] = h[parent]
		h[parent] = tmp
		idx = parent
	}
}

fn rabitq_heap_sift_down(mut h []RabitqSlotCand, idx_in int, n int, tie vector.TieBreakPolicy) {
	mut idx := idx_in
	for {
		left := idx * 2 + 1
		if left >= n {
			break
		}
		right := left + 1
		mut worst := left
		if right < n && rabitq_cand_worse(h[right], h[left], tie) {
			worst = right
		}
		if !rabitq_cand_worse(h[worst], h[idx], tie) {
			break
		}
		tmp := h[idx]
		h[idx] = h[worst]
		h[worst] = tmp
		idx = worst
	}
}

@[inline]
fn rabitq_popcnt64(x_in u64) int {
	mut x := x_in
	x = x - ((x >> u64(1)) & u64(0x5555555555555555))
	x = (x & u64(0x3333333333333333)) + ((x >> u64(2)) & u64(0x3333333333333333))
	return int((((x + (x >> u64(4))) & u64(0x0f0f0f0f0f0f0f0f)) * u64(0x0101010101010101)) >> u64(56))
}

fn (r &RabitqIndex) search_impl(ctx &bctx.Context, query []f64, k int, opts RabitqSearchOptions, use_filter bool, allow_ids &bitset.Bitmap) !vector.SearchResult {
	if !r.initialized || r.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'rabitq index is uninitialized')
	}
	st := r.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'rabitq index is closed')
	}
	if !st.trained {
		return errors.new_literal(err_not_trained, .conflict, 'rabitq index is not trained')
	}
	check_pq_ctx(ctx)!
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	if st.cfg.rerank == .exact_rerank {
		if opts.rerank_k < k {
			return errors.new_literal(err_invalid_options, .invalid_input, 'exact_rerank requires rerank_k >= k')
		}
	} else {
		if opts.rerank_k != 0 {
			return errors.new_literal(err_invalid_options, .invalid_input, 'none_rerank requires rerank_k == 0')
		}
	}
	if use_filter && (allow_ids == unsafe { nil } || !allow_ids.is_valid()) {
		return errors.new_literal(err_uninitialized, .invalid_input, 'filter bitmap is uninitialized')
	}

	dim := st.cfg.dim
	d_pad := st.d_pad
	nw := st.n_words
	mut q_prep := []f64{len: dim, cap: dim}
	mut q_in := []f64{len: dim, cap: dim}
	mut q_rot := []f64{len: d_pad, cap: d_pad}
	mut qp0 := []u64{len: nw, cap: nw}
	mut qp1 := []u64{len: nw, cap: nw}
	mut qp2 := []u64{len: nw, cap: nw}
	mut qp3 := []u64{len: nw, cap: nw}
	defer {
		unsafe {
			q_prep.free()
			q_in.free()
			q_rot.free()
			qp0.free()
			qp1.free()
			qp2.free()
			qp3.free()
		}
	}
	query_is_zero := prepare_pq_vec_into(query, mut q_prep, dim, st.cfg.normalize, st.cfg.zero_norm)! != 0

	plan_kind := if st.cfg.rerank == .exact_rerank {
		vector.SearchPlanKind.quantized_reranked
	} else {
		vector.SearchPlanKind.quantized_approx
	}
	if st.live_count == 0 || (use_filter && allow_ids.cardinality() == 0) {
		return vector.new_search_result_with_plan([]vector.Neighbor{}, 0, plan_kind) or {
			return map_pq_vec_err(err)
		}
	}

	mut r_q2 := 0.0
	mut c_dot_q := 0.0
	if st.cfg.metric == .dot_product {
		for j in 0 .. dim {
			q_in[j] = q_prep[j]
			c_dot_q += st.centroid[j] * q_prep[j]
		}
		if !math.is_finite(c_dot_q) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq query dot product')
		}
	} else {
		for j in 0 .. dim {
			diff := q_prep[j] - st.centroid[j]
			if !math.is_finite(diff) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq query residual')
			}
			q_in[j] = diff
		}
		r_q := numeric.norm_l2(q_in, .reject) or {
			errors.destroy_error(err)
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq query norm')
		}
		r_q2 = r_q * r_q
		if !math.is_finite(r_q2) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq query squared norm')
		}
	}
	fwht_rotate_into(q_in, dim, d_pad, st.inv_sqrt_d, st.signs, mut q_rot)

	// 4-bit scalar quantization of rotated query into 4 bit-planes (0..15).
	mut q_min := q_rot[0]
	mut q_max := q_rot[0]
	if !math.is_finite(q_min) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rotated rabitq query')
	}
	for j in 1 .. d_pad {
		v := q_rot[j]
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rotated rabitq query')
		}
		if v < q_min {
			q_min = v
		}
		if v > q_max {
			q_max = v
		}
	}
	span := q_max - q_min
	if !math.is_finite(span) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq query span')
	}
	delta := if span > 0.0 { span / 15.0 } else { 0.0 }
	inv_delta := if span > 0.0 { 15.0 / span } else { 0.0 }
	mut sum_q_int := 0
	if span > 0.0 {
		for j in 0 .. d_pad {
			scaled := (q_rot[j] - q_min) * inv_delta + 0.5
			mut qi := 0
			if math.is_nan(scaled) || math.is_inf(scaled, 0) || scaled <= 0.0 {
				qi = 0
			} else if scaled >= 15.0 {
				qi = 15
			} else {
				qi = int(scaled)
			}
			sum_q_int += qi
			w := j >> 6
			bit := u64(1) << u64(j & 63)
			if (qi & 1) != 0 {
				qp0[w] |= bit
			}
			if (qi & 2) != 0 {
				qp1[w] |= bit
			}
			if (qi & 4) != 0 {
				qp2[w] |= bit
			}
			if (qi & 8) != 0 {
				qp3[w] |= bit
			}
		}
	}

	shortlist_k := if st.cfg.rerank == .exact_rerank { opts.rerank_k } else { k }
	cap_m := if shortlist_k < st.live_count { shortlist_k } else { st.live_count }
	mut heap := []RabitqSlotCand{cap: cap_m}
	unsafe { heap.flags.set(.noslices) }
	defer {
		unsafe { heap.free() }
	}

	mut visited := 0
	is_dot := st.cfg.metric == .dot_product
	is_cos := st.cfg.metric == .cosine
	is_l2 := st.cfg.metric == .l2
	max_d_zero := is_cos && st.cfg.zero_norm == .max_distance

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
		if max_d_zero && (query_is_zero || st.slot_zero_norm[slot] == 1) {
			dist = 2.0
		} else {
			base_w := slot * nw
			mut p0 := 0
			mut p1 := 0
			mut p2 := 0
			mut p3 := 0
			for w in 0 .. nw {
				cw := st.codes[base_w + w]
				p0 += rabitq_popcnt64(cw & qp0[w])
				p1 += rabitq_popcnt64(cw & qp1[w])
				p2 += rabitq_popcnt64(cw & qp2[w])
				p3 += rabitq_popcnt64(cw & qp3[w])
			}
			ip_int := p0 + p1 * 2 + p2 * 4 + p3 * 8
			est_dot := st.slot_scale[slot] * (q_min * st.slot_signed_pop[slot] +
				delta * f64(2 * ip_int - sum_q_int))
			if is_dot {
				dist = -(est_dot + c_dot_q)
			} else {
				mut est_l2sq := st.slot_r2[slot] + r_q2 - 2.0 * est_dot
				if est_l2sq < 0.0 {
					est_l2sq = 0.0
				}
				if is_cos {
					cd := 0.5 * est_l2sq
					dist = if cd > 2.0 { 2.0 } else { cd }
				} else if is_l2 {
					dist = math.sqrt(est_l2sq)
				} else {
					dist = est_l2sq
				}
			}
			if !math.is_finite(dist) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite estimated rabitq distance')
			}
		}

		if heap.len < cap_m {
			heap << RabitqSlotCand{
				slot: slot
				id:   vid
				dist: dist
			}
			rabitq_heap_sift_up(mut heap, heap.len - 1, st.cfg.tie_break)
		} else if dist <= heap[0].dist {
			cand := RabitqSlotCand{
				slot: slot
				id:   vid
				dist: dist
			}
			if rabitq_cand_worse(heap[0], cand, st.cfg.tie_break) {
				heap[0] = cand
				rabitq_heap_sift_down(mut heap, 0, cap_m, st.cfg.tie_break)
			}
		}
	}

	if st.cfg.rerank == .none_rerank {
		out_n := heap.len
		mut out := []vector.Neighbor{len: out_n, cap: out_n}
		defer {
			unsafe { out.free() }
		}
		mut rem := out_n
		for rem > 0 {
			out[rem - 1] = vector.Neighbor{
				id:       heap[0].id
				distance: heap[0].dist
			}
			rem--
			if rem > 0 {
				heap[0] = heap[rem]
				rabitq_heap_sift_down(mut heap, 0, rem, st.cfg.tie_break)
			}
		}
		return vector.new_search_result_with_plan(out, visited, .quantized_approx) or {
			return map_pq_vec_err(err)
		}
	}

	// Stage 2: Exact reranking over the <= M shortlist candidates using stored prepared vectors.
	m_cands := heap.len
	mut reranked := []vector.Neighbor{len: m_cands, cap: m_cands}
	defer {
		unsafe { reranked.free() }
	}
	for i in 0 .. m_cands {
		sl := heap[i].slot
		vid := heap[i].id
		mut exact_d := 0.0
		if max_d_zero && (query_is_zero || st.slot_zero_norm[sl] == 1) {
			exact_d = 2.0
		} else {
			r_base := sl * dim
			db_slice := unsafe { st.raw_vectors[r_base..r_base + dim] }
			exact_d = st.metric.distance(q_prep, db_slice) or { return map_pq_vec_err(err) }
		}
		reranked[i] = vector.Neighbor{
			id:       vid
			distance: exact_d
		}
	}
	// Insertion sort reranked candidates by exact (distance, tie_break) ascending.
	for i := 1; i < m_cands; i++ {
		key := reranked[i]
		mut j := i - 1
		for j >= 0 {
			c := vector.compare_neighbors(reranked[j], key, st.cfg.tie_break) or {
				return map_pq_vec_err(err)
			}
			if c <= 0 {
				break
			}
			reranked[j + 1] = reranked[j]
			j--
		}
		reranked[j + 1] = key
	}
	out_n := if k < m_cands { k } else { m_cands }
	view := unsafe { reranked[0..out_n] }
	return vector.new_search_result_with_plan(view, visited, .quantized_reranked) or {
		return map_pq_vec_err(err)
	}
}

// estimate_distance_for_id computes the raw RaBitQ asymmetric distance estimate for a stored
// vector id (without reranking), enabling direct bias/variance measurement against FlatIndex.
pub fn (r &RabitqIndex) estimate_distance_for_id(query []f64, id vector.VectorId) !f64 {
	if !r.initialized || r.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'rabitq index is uninitialized')
	}
	st := r.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'rabitq index is closed')
	}
	if !st.trained {
		return errors.new_literal(err_not_trained, .conflict, 'rabitq index is not trained')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	slot := st.id_to_slot.get(u64(id)) or {
		return errors.new_literal(err_not_found, .not_found, 'vector id not found in rabitq index')
	}
	dim := st.cfg.dim
	d_pad := st.d_pad
	mut q_prep := []f64{len: dim, cap: dim}
	mut q_in := []f64{len: dim, cap: dim}
	mut q_rot := []f64{len: d_pad, cap: d_pad}
	defer {
		unsafe {
			q_prep.free()
			q_in.free()
			q_rot.free()
		}
	}
	q_zero := prepare_pq_vec_into(query, mut q_prep, dim, st.cfg.normalize, st.cfg.zero_norm)! != 0
	if st.cfg.metric == .cosine && st.cfg.zero_norm == .max_distance
		&& (q_zero || st.slot_zero_norm[slot] == 1) {
		return 2.0
	}
	mut r_q2 := 0.0
	mut c_dot_q := 0.0
	if st.cfg.metric == .dot_product {
		for j in 0 .. dim {
			q_in[j] = q_prep[j]
			c_dot_q += st.centroid[j] * q_prep[j]
		}
		if !math.is_finite(c_dot_q) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq query dot product')
		}
	} else {
		for j in 0 .. dim {
			diff := q_prep[j] - st.centroid[j]
			if !math.is_finite(diff) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq query residual')
			}
			q_in[j] = diff
		}
		r_q := numeric.norm_l2(q_in, .reject) or {
			errors.destroy_error(err)
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq query norm')
		}
		r_q2 = r_q * r_q
		if !math.is_finite(r_q2) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rabitq query squared norm')
		}
	}
	fwht_rotate_into(q_in, dim, d_pad, st.inv_sqrt_d, st.signs, mut q_rot)

	// Full-precision asymmetric <o_bar, q_rot> estimator.
	base_w := slot * st.n_words
	mut signed_sum := 0.0
	for j in 0 .. d_pad {
		qv := q_rot[j]
		if !math.is_finite(qv) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite rotated rabitq query')
		}
		bit := (st.codes[base_w + (j >> 6)] >> u64(j & 63)) & u64(1)
		if bit == 1 {
			signed_sum += qv
		} else {
			signed_sum -= qv
		}
	}
	est_dot := st.slot_scale[slot] * signed_sum
	if !math.is_finite(est_dot) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite estimated rabitq dot product')
	}
	mut dist := 0.0
	match st.cfg.metric {
		.dot_product {
			dist = -(est_dot + c_dot_q)
		}
		.l2_squared {
			d2 := st.slot_r2[slot] + r_q2 - 2.0 * est_dot
			dist = if d2 < 0.0 { 0.0 } else { d2 }
		}
		.l2 {
			d2 := st.slot_r2[slot] + r_q2 - 2.0 * est_dot
			dist = if d2 <= 0.0 { 0.0 } else { math.sqrt(d2) }
		}
		.cosine {
			d2 := st.slot_r2[slot] + r_q2 - 2.0 * est_dot
			cd := if d2 <= 0.0 { 0.0 } else { 0.5 * d2 }
			dist = if cd > 2.0 { 2.0 } else { cd }
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'unset metric')
		}
	}
	if !math.is_finite(dist) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite estimated rabitq distance')
	}
	return dist
}

// nearest performs RaBitQ 4-bit POPCNT approximate top-k search (with exact top-M reranking
// when cfg.rerank == .exact_rerank).
pub fn (r &RabitqIndex) nearest(ctx &bctx.Context, query []f64, k int, opts RabitqSearchOptions) !vector.SearchResult {
	return r.search_impl(ctx, query, k, opts, false, unsafe { nil })
}

// nearest_filtered performs RaBitQ approximate top-k search restricted to allow_ids.
pub fn (r &RabitqIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap, opts RabitqSearchOptions) !vector.SearchResult {
	return r.search_impl(ctx, query, k, opts, true, allow_ids)
}

// close marks r closed; repeated calls are idempotent.
pub fn (mut r RabitqIndex) close() ! {
	if !r.initialized || r.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'rabitq index is uninitialized')
	}
	r.state.closed = true
}

// destroy releases all resources owned by r. Strictly idempotent under -gc none.
pub fn (mut r RabitqIndex) destroy() {
	if !r.initialized || r.state == unsafe { nil } {
		r.initialized = false
		return
	}
	mut st := r.state
	free_rabitq_state(mut st)
	r.state = unsafe { nil }
	r.initialized = false
}

fn rabitq_signs_fingerprint(signs []i8) u64 {
	mut h := u64(0xcbf29ce484222325)
	for s in signs {
		b := if s < 0 { u64(1) } else { u64(2) }
		h ^= b
		h *= u64(0x100000001b3)
	}
	return h
}
