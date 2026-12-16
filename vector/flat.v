module vector

import base.context as bctx
import base.errors
import base.resources
import collections.bitset
import collections.hash
import kernels
import kernels.numeric
import math

fn flat_entry_bytes(dim int) u64 {
	return u64(dim) * u64(8) + u64(16)
}

fn new_flat_state(cfg FlatConfig) !&FlatState {
	cfg.validate()!
	metric := Metric{
		kind:      cfg.metric
		fp_mode:   cfg.fp_mode
		zero_norm: cfg.zero_norm
	}
	metric.validate()!
	max_pow2 := next_pow2_doubled(cfg.max_vectors)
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
	}, hash.hash_u64_key, hash.eq_u64)!
	mut live_bitmap := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: cfg.max_containers
	}) or {
		id_to_slot.destroy()
		return err
	}
	mut live_containers := new_container_map(cfg.max_containers) or {
		live_bitmap.destroy()
		id_to_slot.destroy()
		return err
	}
	mut budget := alloc_budget(cfg.memory_budget_bytes) or {
		live_containers.destroy()
		live_bitmap.destroy()
		id_to_slot.destroy()
		return err
	}
	return &FlatState{
		cfg:              cfg
		metric:           metric
		index_id:         next_vector_index_id()
		rev:              1
		vectors:          []f64{}
		slot_ids:         []VectorId{}
		slot_cap:         0
		live_count:       0
		id_to_slot:       id_to_slot
		live_bitmap:      live_bitmap
		live_containers:  live_containers
		budget:           budget
		has_active_lease: false
		used_bytes:       0
		closed:           false
	}
}

fn free_flat_state(mut st FlatState) {
	if st.has_active_lease {
		st.active_lease.close()
		st.has_active_lease = false
	}
	unsafe {
		if st.vectors.cap > 0 {
			st.vectors.free()
		}
		if st.slot_ids.cap > 0 {
			st.slot_ids.free()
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

// new_flat_index validates cfg and constructs an empty exact FlatIndex.
pub fn new_flat_index(cfg FlatConfig) !FlatIndex {
	st := new_flat_state(cfg)!
	return FlatIndex{
		state:       st
		initialized: true
	}
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &FlatIndex) is_valid() bool {
	return idx.initialized && idx.state != unsafe { nil }
}

fn (mut st FlatState) ensure_slot_cap(needed int) ! {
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
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'flat index max_vectors exceeded')
	}
	dim := st.cfg.dim
	mut new_vecs := []f64{len: new_cap * dim, cap: new_cap * dim}
	mut new_ids := []VectorId{len: new_cap, cap: new_cap}
	if st.live_count > 0 {
		vec_elems := st.live_count * dim
		for i in 0 .. vec_elems {
			new_vecs[i] = st.vectors[i]
		}
		for i in 0 .. st.live_count {
			new_ids[i] = st.slot_ids[i]
		}
	}
	unsafe {
		if st.vectors.cap > 0 {
			st.vectors.free()
		}
		if st.slot_ids.cap > 0 {
			st.slot_ids.free()
		}
	}
	st.vectors = new_vecs
	st.slot_ids = new_ids
	st.slot_cap = new_cap
}

fn (mut st FlatState) update_aggregate_lease(new_used u64) ! {
	if new_used == st.used_bytes {
		return
	}
	if st.has_active_lease {
		st.active_lease.close()
		st.has_active_lease = false
	}
	if new_used > 0 {
		st.active_lease = st.budget.acquire(new_used) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'flat index memory_budget_bytes exceeded')
		}
		st.has_active_lease = true
	}
	st.used_bytes = new_used
}

fn prepare_flat_impl(mut st FlatState, id VectorId, vec []f64, is_upsert bool) !PreparedVector {
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	exists := st.id_to_slot.contains(u64(id))
	if !is_upsert && exists {
		return errors.new_literal(err_duplicate_id, .conflict, 'duplicate vector id in flat index')
	}
	is_new := !exists
	if is_new && st.live_count >= st.cfg.max_vectors {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'flat index max_vectors exceeded')
	}
	if is_new && !can_add_to_bitmap(&st.live_bitmap, &st.live_containers, u32(id), st.cfg.max_containers) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'flat index max_containers exceeded')
	}
	mut pvec := []f64{len: st.cfg.dim, cap: st.cfg.dim}
	prepare_vec_into(vec, mut pvec, st.cfg.dim, st.cfg.metric, st.cfg.normalize, st.cfg.zero_norm) or {
		unsafe { pvec.free() }
		return err
	}
	mut lease := resources.Lease{}
	mut has_lease := false
	if is_new {
		lease = st.budget.acquire(flat_entry_bytes(st.cfg.dim)) or {
			errors.destroy_error(err)
			unsafe { pvec.free() }
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'flat index memory_budget_bytes exceeded')
		}
		has_lease = true
	}
	return PreparedVector{
		id:          id
		vec:         pvec
		lease:       lease
		has_lease:   has_lease
		is_upsert:   is_upsert
		index_id:    st.index_id
		expected_rv: st.rev
		initialized: true
	}
}

// prepare_add validates id/vec, capacity, and reserves memory budget without mutating live state.
pub fn (mut idx FlatIndex) prepare_add(id VectorId, vec []f64) !PreparedVector {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := idx.state
	return prepare_flat_impl(mut st, id, vec, false)
}

// prepare_upsert validates id/vec and reserves any delta memory budget without mutating live state.
pub fn (mut idx FlatIndex) prepare_upsert(id VectorId, vec []f64) !PreparedVector {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := idx.state
	return prepare_flat_impl(mut st, id, vec, true)
}

// commit_prepared publishes a matching PreparedVector staged on this FlatIndex.
pub fn (mut idx FlatIndex) commit_prepared(mut p PreparedVector) ! {
	if !idx.initialized || idx.state == unsafe { nil } || !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index or prepared write is uninitialized')
	}
	mut st := idx.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	if p.index_id != st.index_id || p.expected_rv != st.rev {
		return errors.new_literal(err_invalid_options, .conflict, 'prepared write does not match current flat index revision')
	}
	dim := st.cfg.dim
	if existing_slot := st.id_to_slot.get(u64(p.id)) {
		if !p.is_upsert {
			return errors.new_literal(err_duplicate_id, .conflict, 'duplicate vector id in flat index')
		}
		base := existing_slot * dim
		for i in 0 .. dim {
			st.vectors[base + i] = p.vec[i]
		}
		if p.has_lease {
			p.lease.close()
			p.has_lease = false
		}
	} else {
		if st.live_count >= st.cfg.max_vectors {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'flat index max_vectors exceeded')
		}
		slot := st.live_count
		st.ensure_slot_cap(slot + 1)!
		added_bm := st.live_bitmap.add(u32(p.id)) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'flat index max_containers exceeded')
		}
		if added_bm {
			record_bitmap_add(mut st.live_containers, u32(p.id)) or {
				if _ := st.live_bitmap.remove(u32(p.id)) {
				} else {
					errors.destroy_error(err)
				}
				return err
			}
		}
		st.id_to_slot.set(u64(p.id), slot) or {
			if added_bm {
				if _ := st.live_bitmap.remove(u32(p.id)) {
				} else {
					errors.destroy_error(err)
				}
				record_bitmap_remove(mut st.live_containers, u32(p.id))
			}
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'flat index id map capacity exceeded')
		}
		base := slot * dim
		for i in 0 .. dim {
			st.vectors[base + i] = p.vec[i]
		}
		st.slot_ids[slot] = p.id
		st.live_count++
		new_used := st.used_bytes + flat_entry_bytes(dim)
		if p.has_lease {
			p.lease.close()
			p.has_lease = false
		}
		st.update_aggregate_lease(new_used)!
	}
	st.rev++
	p.destroy()
}

// abort_prepared discards an uncommitted PreparedVector and releases its budget reservation.
pub fn (mut idx FlatIndex) abort_prepared(mut p PreparedVector) {
	p.destroy()
}

// add strictly inserts a new vector under id, rejecting duplicates atomically.
pub fn (mut idx FlatIndex) add(id VectorId, vec []f64) ! {
	mut p := idx.prepare_add(id, vec)!
	defer {
		p.destroy()
	}
	idx.commit_prepared(mut p)!
}

// upsert inserts or atomically replaces the vector stored under id.
pub fn (mut idx FlatIndex) upsert(id VectorId, vec []f64) ! {
	mut p := idx.prepare_upsert(id, vec)!
	defer {
		p.destroy()
	}
	idx.commit_prepared(mut p)!
}

// remove deletes id if present, returning RemoveResult{ removed: true } when deleted.
pub fn (mut idx FlatIndex) remove(id VectorId) !RemoveResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	mut st := idx.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	slot := st.id_to_slot.get(u64(id)) or {
		return RemoveResult{
			removed: false
		}
	}
	last := st.live_count - 1
	if slot != last {
		dim := st.cfg.dim
		dst_base := slot * dim
		src_base := last * dim
		for i in 0 .. dim {
			st.vectors[dst_base + i] = st.vectors[src_base + i]
		}
		moved_id := st.slot_ids[last]
		st.slot_ids[slot] = moved_id
		st.id_to_slot.set(u64(moved_id), slot) or {
			errors.destroy_error(err)
		}
	}
	_ = st.id_to_slot.remove(u64(id))
	removed_bm := st.live_bitmap.remove(u32(id)) or {
		errors.destroy_error(err)
		false
	}
	if removed_bm {
		record_bitmap_remove(mut st.live_containers, u32(id))
	}
	st.live_count--
	new_used := if st.used_bytes >= flat_entry_bytes(st.cfg.dim) {
		st.used_bytes - flat_entry_bytes(st.cfg.dim)
	} else {
		u64(0)
	}
	st.update_aggregate_lease(new_used) or {
		errors.destroy_error(err)
	}
	st.rev++
	return RemoveResult{
		removed: true
	}
}

// contains reports whether id is currently indexed.
pub fn (idx &FlatIndex) contains(id VectorId) bool {
	if !idx.initialized || idx.state == unsafe { nil } || idx.state.closed || id == 0 {
		return false
	}
	return idx.state.id_to_slot.contains(u64(id))
}

// get_vector_into copies the stored vector for id into dst without reallocating.
pub fn (idx &FlatIndex) get_vector_into(id VectorId, mut dst []f64) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	st := idx.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	if dst.len != st.cfg.dim {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'dst dimension mismatch')
	}
	slot := st.id_to_slot.get(u64(id)) or {
		return errors.new_literal(err_not_found, .not_found, 'vector id not found in flat index')
	}
	base := slot * st.cfg.dim
	for i in 0 .. st.cfg.dim {
		dst[i] = st.vectors[base + i]
	}
}

// len returns the number of live vectors (0 if uninitialized).
pub fn (idx &FlatIndex) len() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.live_count
}

// dim returns the fixed vector dimension (0 if uninitialized).
pub fn (idx &FlatIndex) dim() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.cfg.dim
}

// stats returns descriptive counters and memory budget usage.
pub fn (idx &FlatIndex) stats() FlatStats {
	if !idx.initialized || idx.state == unsafe { nil } {
		return FlatStats{}
	}
	st := idx.state
	return FlatStats{
		live_count:         st.live_count
		dim:                st.cfg.dim
		memory_used_bytes:  st.budget.used()
		memory_limit_bytes: st.cfg.memory_budget_bytes
	}
}

fn neighbor_max_heap_sift_up(mut h []Neighbor, idx_in int, tie TieBreakPolicy) {
	mut idx := idx_in
	for idx > 0 {
		parent := (idx - 1) / 2
		c := compare_neighbors(h[idx], h[parent], tie) or {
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

fn neighbor_max_heap_sift_down(mut h []Neighbor, idx_in int, tie TieBreakPolicy) {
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
			cr := compare_neighbors(h[right], h[left], tie) or {
				errors.destroy_error(err)
				0
			}
			if -cr < 0 {
				best = right
			}
		}
		cb := compare_neighbors(h[best], h[idx], tie) or {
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

fn neighbor_max_heap_push(mut h []Neighbor, item Neighbor, tie TieBreakPolicy) {
	h << item
	neighbor_max_heap_sift_up(mut h, h.len - 1, tie)
}

fn neighbor_max_heap_replace_top(mut h []Neighbor, item Neighbor, tie TieBreakPolicy) {
	h[0] = item
	neighbor_max_heap_sift_down(mut h, 0, tie)
}

fn neighbor_max_heap_pop(mut h []Neighbor, tie TieBreakPolicy) Neighbor {
	top := h[0]
	last := h.len - 1
	h[0] = h[last]
	h.trim(last)
	if h.len > 0 {
		neighbor_max_heap_sift_down(mut h, 0, tie)
	}
	return top
}

fn (idx &FlatIndex) nearest_impl(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap, check_filter bool) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	st := idx.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	check_ctx(ctx)!
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	if check_filter && (allow_ids == unsafe { nil } || !allow_ids.is_valid()) {
		return errors.new_literal(err_uninitialized, .invalid_input, 'filter bitmap is uninitialized')
	}
	dim := st.cfg.dim
	mut qbuf := []f64{len: dim, cap: dim}
	defer {
		unsafe { qbuf.free() }
	}
	prepare_vec_into(query, mut qbuf, dim, st.cfg.metric, st.cfg.normalize, st.cfg.zero_norm)!
	if st.cfg.metric == .cosine && st.cfg.zero_norm == .reject {
		na := numeric.norm_l2(qbuf, .reject) or { return map_numeric_err(err) }
		if na == 0.0 {
			return errors.new_literal(err_zero_norm, .invalid_input, 'zero-norm query vector in cosine metric')
		}
	}
	if st.live_count == 0 || (check_filter && allow_ids.cardinality() == 0) {
		return new_search_result([]Neighbor{}, 0)
	}
	cap_k := if k < st.live_count { k } else { st.live_count }
	mut heap := []Neighbor{cap: cap_k}
	unsafe {
		heap.flags.set(.noslices)
	}
	mut visited := 0
	for slot in 0 .. st.live_count {
		if (slot & 63) == 63 {
			check_ctx(ctx) or {
				unsafe { heap.free() }
				return err
			}
		}
		vid := st.slot_ids[slot]
		if check_filter && !allow_ids.contains(u32(vid)) {
			continue
		}
		visited++
		base := slot * dim
		dist := st.metric.distance(qbuf, unsafe { st.vectors[base..base + dim] }) or {
			unsafe { heap.free() }
			return err
		}
		cand := Neighbor{
			id:       vid
			distance: dist
		}
		if heap.len < cap_k {
			neighbor_max_heap_push(mut heap, cand, st.cfg.tie_break)
		} else {
			c := compare_neighbors(cand, heap[0], st.cfg.tie_break) or {
				unsafe { heap.free() }
				return err
			}
			if c < 0 {
				neighbor_max_heap_replace_top(mut heap, cand, st.cfg.tie_break)
			}
		}
	}
	n := heap.len
	mut out := []Neighbor{len: n, cap: n}
	for i := n - 1; i >= 0; i-- {
		out[i] = neighbor_max_heap_pop(mut heap, st.cfg.tie_break)
	}
	unsafe { heap.free() }
	sort_neighbors_asc(mut out, st.cfg.tie_break)
	sr := new_search_result(out, visited) or {
		unsafe { out.free() }
		return err
	}
	unsafe { out.free() }
	return sr
}

// nearest returns the exact top-k nearest neighbors to query.
pub fn (idx &FlatIndex) nearest(ctx &bctx.Context, query []f64, k int) !SearchResult {
	return idx.nearest_impl(ctx, query, k, unsafe { nil }, false)
}

// nearest_filtered returns the exact top-k nearest neighbors whose IDs belong to allow_ids.
pub fn (idx &FlatIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap) !SearchResult {
	return idx.nearest_impl(ctx, query, k, allow_ids, true)
}

fn flat_heap_sift_up_off(mut heaps []Neighbor, off int, idx_in int, tie TieBreakPolicy) {
	mut idx := idx_in
	for idx > 0 {
		parent := (idx - 1) / 2
		c := compare_neighbors(heaps[off + idx], heaps[off + parent], tie) or {
			errors.destroy_error(err)
			0
		}
		if -c >= 0 {
			break
		}
		tmp := heaps[off + idx]
		heaps[off + idx] = heaps[off + parent]
		heaps[off + parent] = tmp
		idx = parent
	}
}

fn flat_heap_sift_down_off(mut heaps []Neighbor, off int, n int, idx_in int, tie TieBreakPolicy) {
	mut idx := idx_in
	for {
		left := idx * 2 + 1
		if left >= n {
			break
		}
		right := left + 1
		mut best := left
		if right < n {
			cr := compare_neighbors(heaps[off + right], heaps[off + left], tie) or {
				errors.destroy_error(err)
				0
			}
			if -cr < 0 {
				best = right
			}
		}
		cb := compare_neighbors(heaps[off + best], heaps[off + idx], tie) or {
			errors.destroy_error(err)
			0
		}
		if -cb >= 0 {
			break
		}
		tmp := heaps[off + idx]
		heaps[off + idx] = heaps[off + best]
		heaps[off + best] = tmp
		idx = best
	}
}

@[inline]
fn flat_batch_heap_consider(mut heaps []Neighbor, mut heap_lens []int, q int, cap_k int, cand Neighbor, tie TieBreakPolicy) ! {
	off := q * cap_k
	cur_len := heap_lens[q]
	if cur_len < cap_k {
		heaps[off + cur_len] = cand
		heap_lens[q] = cur_len + 1
		flat_heap_sift_up_off(mut heaps, off, cur_len, tie)
		return
	}
	worst := heaps[off]
	if cand.distance > worst.distance {
		return
	}
	if cand.distance < worst.distance
		|| (tie == .id_asc && cand.id < worst.id)
		|| (tie == .id_desc && cand.id > worst.id) {
		heaps[off] = cand
		flat_heap_sift_down_off(mut heaps, off, cap_k, 0, tie)
	}
}

// batch_l2sq_approx_4q computes exact bit-for-bit Metric.distance(.l2_squared, .approx)
// for 4 queries against 1 shared database vector simultaneously, preserving each query's
// independent 4-way (s0+s1)+(s2+s3) accumulation order while sharing db loads in registers.
@[inline]
fn batch_l2sq_approx_4q(qbuf []f64, q0_off int, q1_off int, q2_off int, q3_off int, db []f64, dim int) !(f64, f64, f64, f64) {
	mut a0 := 0.0
	mut a1 := 0.0
	mut a2 := 0.0
	mut a3 := 0.0
	mut b0 := 0.0
	mut b1 := 0.0
	mut b2 := 0.0
	mut b3 := 0.0
	mut c0 := 0.0
	mut c1 := 0.0
	mut c2 := 0.0
	mut c3 := 0.0
	mut e0 := 0.0
	mut e1 := 0.0
	mut e2 := 0.0
	mut e3 := 0.0
	mut i := 0
	for dim - i >= 4 {
		v0 := db[i]
		v1 := db[i + 1]
		v2 := db[i + 2]
		v3 := db[i + 3]

		mut d0 := qbuf[q0_off + i] - v0
		mut d1 := qbuf[q0_off + i + 1] - v1
		mut d2 := qbuf[q0_off + i + 2] - v2
		mut d3 := qbuf[q0_off + i + 3] - v3
		a0 += d0 * d0
		a1 += d1 * d1
		a2 += d2 * d2
		a3 += d3 * d3

		d0 = qbuf[q1_off + i] - v0
		d1 = qbuf[q1_off + i + 1] - v1
		d2 = qbuf[q1_off + i + 2] - v2
		d3 = qbuf[q1_off + i + 3] - v3
		b0 += d0 * d0
		b1 += d1 * d1
		b2 += d2 * d2
		b3 += d3 * d3

		d0 = qbuf[q2_off + i] - v0
		d1 = qbuf[q2_off + i + 1] - v1
		d2 = qbuf[q2_off + i + 2] - v2
		d3 = qbuf[q2_off + i + 3] - v3
		c0 += d0 * d0
		c1 += d1 * d1
		c2 += d2 * d2
		c3 += d3 * d3

		d0 = qbuf[q3_off + i] - v0
		d1 = qbuf[q3_off + i + 1] - v1
		d2 = qbuf[q3_off + i + 2] - v2
		d3 = qbuf[q3_off + i + 3] - v3
		e0 += d0 * d0
		e1 += d1 * d1
		e2 += d2 * d2
		e3 += d3 * d3

		i += 4
	}
	for i < dim {
		v := db[i]
		mut d := qbuf[q0_off + i] - v
		a0 += d * d
		d = qbuf[q1_off + i] - v
		b0 += d * d
		d = qbuf[q2_off + i] - v
		c0 += d * d
		d = qbuf[q3_off + i] - v
		e0 += d * d
		i++
	}
	r0 := (a0 + a1) + (a2 + a3)
	r1 := (b0 + b1) + (b2 + b3)
	r2 := (c0 + c1) + (c2 + c3)
	r3 := (e0 + e1) + (e2 + e3)
	if !math.is_finite(r0) || !math.is_finite(r1) || !math.is_finite(r2) || !math.is_finite(r3) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite l2_squared distance')
	}
	return r0, r1, r2, r3
}

// batch_cosine_from_norms computes exact bit-for-bit cosine distance reusing precomputed
// numeric.norm_l2 norms for q_slice and db_slice.
@[inline]
fn batch_cosine_from_norms(q_slice []f64, db_slice []f64, na f64, nb f64, fp_mode kernels.FpMode, zero_norm ZeroNormPolicy) !f64 {
	if na == 0.0 || nb == 0.0 {
		if zero_norm == .reject {
			return errors.new_literal(err_zero_norm, .invalid_input, 'zero-norm vector in cosine metric')
		}
		return 2.0
	}
	dot := if fp_mode == .strict {
		numeric.dot_compensated(q_slice, db_slice, .reject) or { return map_numeric_err(err) }
	} else {
		kernels.dot_f64(q_slice, db_slice, .approx, .reject) or { return map_kernels_err(err) }
	}
	mut cos_sim := (dot / na) / nb
	if !math.is_finite(cos_sim) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite cosine similarity')
	}
	if cos_sim > 1.0 {
		cos_sim = 1.0
	} else if cos_sim < -1.0 {
		cos_sim = -1.0
	}
	mut dist := 1.0 - cos_sim
	if dist < 0.0 {
		dist = 0.0
	} else if dist > 2.0 {
		dist = 2.0
	}
	return dist
}

fn (idx &FlatIndex) nearest_batch_impl(ctx &bctx.Context, queries []f64, query_count int, k int, allow_ids &bitset.Bitmap, check_filter bool) !BatchSearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	st := idx.state
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	check_ctx(ctx)!
	if query_count < 1 || k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'query_count and k must be >= 1')
	}
	if check_filter && (allow_ids == unsafe { nil } || !allow_ids.is_valid()) {
		return errors.new_literal(err_uninitialized, .invalid_input, 'filter bitmap is uninitialized')
	}
	dim := st.cfg.dim
	if u64(query_count) > u64(max_int) / u64(dim) || queries.len != query_count * dim {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'batch queries length must equal query_count * dim')
	}

	// Pre-validate & normalize ALL query_count queries BEFORE short-circuiting on empty index
	// or empty filter so invalid inputs (NaN/Inf, zero-norm) fail identically to single nearest().
	total_q_elems := query_count * dim
	mut qbuf := []f64{len: total_q_elems, cap: total_q_elems}
	mut q_norms := []f64{}
	if st.cfg.metric == .cosine {
		q_norms = []f64{len: query_count, cap: query_count}
	}
	defer {
		unsafe {
			qbuf.free()
			if q_norms.cap > 0 {
				q_norms.free()
			}
		}
	}
	for q in 0 .. query_count {
		q_off := q * dim
		src_q := unsafe { queries[q_off..q_off + dim] }
		mut dst_q := unsafe { qbuf[q_off..q_off + dim] }
		prepare_vec_into(src_q, mut dst_q, dim, st.cfg.metric, st.cfg.normalize, st.cfg.zero_norm)!
		if st.cfg.metric == .cosine {
			na := numeric.norm_l2(dst_q, .reject) or { return map_numeric_err(err) }
			if na == 0.0 && st.cfg.zero_norm == .reject {
				return errors.new_literal(err_zero_norm, .invalid_input, 'zero-norm query vector in cosine metric')
			}
			q_norms[q] = na
		}
	}

	if st.live_count == 0 || (check_filter && allow_ids.cardinality() == 0) {
		mut offs := []int{len: query_count, cap: query_count}
		mut cnts := []int{len: query_count, cap: query_count}
		return BatchSearchResult{
			neighbors:   []Neighbor{}
			offsets:     offs
			counts:      cnts
			q_count:     query_count
			visited:     0
			initialized: true
		}
	}

	// Pre-filter live slots once across the entire query batch when check_filter is active.
	mut active_slots := []int{}
	mut n_slots := st.live_count
	if check_filter {
		est := allow_ids.cardinality()
		init_cap := if est < u64(st.live_count) { int(est) } else { st.live_count }
		active_slots = []int{cap: if init_cap > 0 { init_cap } else { 1 }}
		unsafe { active_slots.flags.set(.noslices) }
		for slot in 0 .. st.live_count {
			if allow_ids.contains(u32(st.slot_ids[slot])) {
				active_slots << slot
			}
		}
		n_slots = active_slots.len
	}
	defer {
		unsafe {
			if active_slots.cap > 0 {
				active_slots.free()
			}
		}
	}
	if n_slots == 0 {
		mut offs := []int{len: query_count, cap: query_count}
		mut cnts := []int{len: query_count, cap: query_count}
		return BatchSearchResult{
			neighbors:   []Neighbor{}
			offsets:     offs
			counts:      cnts
			q_count:     query_count
			visited:     0
			initialized: true
		}
	}

	cap_k := if k < n_slots { k } else { n_slots }
	if u64(query_count) > u64(max_int) / u64(cap_k) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'batch result size overflows int')
	}
	total_heap := query_count * cap_k
	mut heaps := []Neighbor{len: total_heap, cap: total_heap}
	mut heap_lens := []int{len: query_count, cap: query_count}
	defer {
		unsafe {
			heaps.free()
			heap_lens.free()
		}
	}

	tile_n := 64
	tile_q := 8
	mut db_norms := []f64{}
	if st.cfg.metric == .cosine {
		db_norms = []f64{len: tile_n, cap: tile_n}
	}
	defer {
		unsafe {
			if db_norms.cap > 0 {
				db_norms.free()
			}
		}
	}

	mut visited := u64(0)
	for s_start := 0; s_start < n_slots; s_start += tile_n {
		check_ctx(ctx)!
		s_end := if s_start + tile_n < n_slots { s_start + tile_n } else { n_slots }
		t_len := s_end - s_start

		if st.cfg.metric == .cosine {
			for ti in 0 .. t_len {
				slot := if check_filter { active_slots[s_start + ti] } else { s_start + ti }
				base := slot * dim
				db_slice := unsafe { st.vectors[base..base + dim] }
				nb := numeric.norm_l2(db_slice, .reject) or { return map_numeric_err(err) }
				if nb == 0.0 && st.cfg.zero_norm == .reject {
					return errors.new_literal(err_zero_norm, .invalid_input, 'zero-norm vector in cosine metric')
				}
				db_norms[ti] = nb
			}
		}

		for q_start := 0; q_start < query_count; q_start += tile_q {
			q_end := if q_start + tile_q < query_count { q_start + tile_q } else { query_count }
			if st.cfg.metric == .l2_squared && st.cfg.fp_mode == .approx {
				for ti in 0 .. t_len {
					slot := if check_filter { active_slots[s_start + ti] } else { s_start + ti }
					vid := st.slot_ids[slot]
					base := slot * dim
					db_slice := unsafe { st.vectors[base..base + dim] }
					mut q := q_start
					for q_end - q >= 4 {
						d0, d1, d2, d3 := batch_l2sq_approx_4q(qbuf, q * dim, (q + 1) * dim,
							(q + 2) * dim, (q + 3) * dim, db_slice, dim)!
						visited += 4
						flat_batch_heap_consider(mut heaps, mut heap_lens, q, cap_k,
							Neighbor{ id: vid, distance: d0 }, st.cfg.tie_break)!
						flat_batch_heap_consider(mut heaps, mut heap_lens, q + 1, cap_k,
							Neighbor{ id: vid, distance: d1 }, st.cfg.tie_break)!
						flat_batch_heap_consider(mut heaps, mut heap_lens, q + 2, cap_k,
							Neighbor{ id: vid, distance: d2 }, st.cfg.tie_break)!
						flat_batch_heap_consider(mut heaps, mut heap_lens, q + 3, cap_k,
							Neighbor{ id: vid, distance: d3 }, st.cfg.tie_break)!
						q += 4
					}
					for q < q_end {
						q_slice := unsafe { qbuf[q * dim..(q + 1) * dim] }
						dist := st.metric.distance(q_slice, db_slice)!
						visited++
						flat_batch_heap_consider(mut heaps, mut heap_lens, q, cap_k,
							Neighbor{ id: vid, distance: dist }, st.cfg.tie_break)!
						q++
					}
				}
			} else if st.cfg.metric == .cosine {
				for ti in 0 .. t_len {
					slot := if check_filter { active_slots[s_start + ti] } else { s_start + ti }
					vid := st.slot_ids[slot]
					base := slot * dim
					db_slice := unsafe { st.vectors[base..base + dim] }
					nb := db_norms[ti]
					for q in q_start .. q_end {
						q_slice := unsafe { qbuf[q * dim..(q + 1) * dim] }
						dist := batch_cosine_from_norms(q_slice, db_slice, q_norms[q],
							nb, st.cfg.fp_mode, st.cfg.zero_norm)!
						visited++
						flat_batch_heap_consider(mut heaps, mut heap_lens, q, cap_k,
							Neighbor{ id: vid, distance: dist }, st.cfg.tie_break)!
					}
				}
			} else {
				for ti in 0 .. t_len {
					slot := if check_filter { active_slots[s_start + ti] } else { s_start + ti }
					vid := st.slot_ids[slot]
					base := slot * dim
					db_slice := unsafe { st.vectors[base..base + dim] }
					for q in q_start .. q_end {
						q_slice := unsafe { qbuf[q * dim..(q + 1) * dim] }
						dist := st.metric.distance(q_slice, db_slice)!
						visited++
						flat_batch_heap_consider(mut heaps, mut heap_lens, q, cap_k,
							Neighbor{ id: vid, distance: dist }, st.cfg.tie_break)!
					}
				}
			}
		}
	}

	mut total_out := 0
	for q in 0 .. query_count {
		total_out += heap_lens[q]
	}
	mut out_neighbors := []Neighbor{len: total_out, cap: total_out}
	mut out_offsets := []int{len: query_count, cap: query_count}
	mut out_counts := []int{len: query_count, cap: query_count}
	mut cursor := 0
	for q in 0 .. query_count {
		cnt := heap_lens[q]
		out_offsets[q] = cursor
		out_counts[q] = cnt
		if cnt > 0 {
			h_off := q * cap_k
			for i in 0 .. cnt {
				out_neighbors[cursor + i] = heaps[h_off + i]
			}
			mut view := unsafe { out_neighbors[cursor..cursor + cnt] }
			sort_neighbors_asc(mut view, st.cfg.tie_break)
			cursor += cnt
		}
	}
	visited_int := if visited > u64(max_int) { max_int } else { int(visited) }
	return BatchSearchResult{
		neighbors:   out_neighbors
		offsets:     out_offsets
		counts:      out_counts
		q_count:     query_count
		visited:     visited_int
		initialized: true
	}
}

// nearest_batch computes exact top-k nearest neighbors for query_count contiguous queries
// (queries.len == query_count * dim) using cache-tiled Q x N evaluation with bit-exact parity
// against repeated single-query FlatIndex.nearest calls.
pub fn (idx &FlatIndex) nearest_batch(ctx &bctx.Context, queries []f64, query_count int, k int) !BatchSearchResult {
	return idx.nearest_batch_impl(ctx, queries, query_count, k, unsafe { nil }, false)
}

// nearest_batch_filtered computes exact filtered top-k nearest neighbors for query_count
// contiguous queries restricted to allow_ids with bit-exact parity against nearest_filtered.
pub fn (idx &FlatIndex) nearest_batch_filtered(ctx &bctx.Context, queries []f64, query_count int, k int, allow_ids &bitset.Bitmap) !BatchSearchResult {
	return idx.nearest_batch_impl(ctx, queries, query_count, k, allow_ids, true)
}

// nearest_into writes up to dst.len exact nearest neighbors into dst and returns count written.
pub fn (idx &FlatIndex) nearest_into(ctx &bctx.Context, query []f64, mut dst []Neighbor) !int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	if idx.state.closed {
		return errors.new_literal(err_closed, .closed, 'flat index is closed')
	}
	check_ctx(ctx)!
	if dst.len < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'dst length must be >= 1')
	}
	mut res := idx.nearest(ctx, query, dst.len)!
	defer {
		res.destroy()
	}
	view := res.neighbors_view()
	n := if view.len < dst.len { view.len } else { dst.len }
	for i in 0 .. n {
		dst[i] = view[i]
	}
	return n
}

// close marks idx closed; repeated calls are idempotent.
pub fn (mut idx FlatIndex) close() ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'flat index is uninitialized')
	}
	idx.state.closed = true
}

// destroy releases all resources owned by idx. Strictly idempotent under -gc none.
pub fn (mut idx FlatIndex) destroy() {
	if !idx.initialized || idx.state == unsafe { nil } {
		return
	}
	mut st := idx.state
	idx.initialized = false
	idx.state = unsafe { nil }
	free_flat_state(mut st)
}
