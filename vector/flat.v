module vector

import base.context as bctx
import base.errors
import base.resources
import collections.bitset
import collections.hash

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
	max_pow2 := next_pow2_at_least_4(cfg.max_vectors * 2)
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
	prepare_vec_into(vec, mut pvec, st.cfg.dim, st.cfg.normalize, st.cfg.zero_norm) or {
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
	prepare_vec_into(query, mut qbuf, dim, st.cfg.normalize, st.cfg.zero_norm)!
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
