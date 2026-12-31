module vector

import base.context as bctx
import base.errors
import base.resources
import collections.bitset
import collections.hash
import collections.tree
import kernels.numeric
import kernels.random
import math
import sync
import sync.stdatomic

struct SlotCand {
	slot int
	dist f64
	id   VectorId
}

fn cmp_slot_min_asc(a SlotCand, b SlotCand) int {
	if a.dist < b.dist {
		return -1
	}
	if a.dist > b.dist {
		return 1
	}
	if a.id == b.id {
		return 0
	}
	return if a.id < b.id { -1 } else { 1 }
}

fn cmp_slot_min_desc(a SlotCand, b SlotCand) int {
	if a.dist < b.dist {
		return -1
	}
	if a.dist > b.dist {
		return 1
	}
	if a.id == b.id {
		return 0
	}
	return if a.id > b.id { -1 } else { 1 }
}

fn cmp_slot_max_asc(a SlotCand, b SlotCand) int {
	return -cmp_slot_min_asc(a, b)
}

fn cmp_slot_max_desc(a SlotCand, b SlotCand) int {
	return -cmp_slot_min_desc(a, b)
}

fn sort_slot_cands_asc(mut arr []SlotCand, tie_break TieBreakPolicy) {
	n := arr.len
	if n <= 1 {
		return
	}
	for i := 1; i < n; i++ {
		key := arr[i]
		mut j := i - 1
		for j >= 0 {
			c := if tie_break == .id_asc {
				cmp_slot_min_asc(arr[j], key)
			} else {
				cmp_slot_min_desc(arr[j], key)
			}
			if c <= 0 {
				break
			}
			arr[j + 1] = arr[j]
			j--
		}
		arr[j + 1] = key
	}
}

fn hnsw_entry_bytes(cfg HnswConfig) u64 {
	norm_bytes := if cfg.metric == .cosine { u64(sizeof(f64)) } else { u64(0) }
	return u64(cfg.dim) * u64(8) + u64(cfg.m) * u64(16) + u64(32) + norm_bytes
}

const hnsw_visited_pool_cap = 4

struct HnswVisited {
mut:
	marks []u64
	gen   u64
}

// The graph lock pins slot capacity during checkout. The pool lock is never held during traversal.
fn (mut st HnswState) take_visited() HnswVisited {
	mut scratch := HnswVisited{}
	st.visited_mtx.lock()
	if st.visited_pool.len > 0 {
		last := st.visited_pool.len - 1
		scratch = st.visited_pool[last]
		st.visited_pool[last] = HnswVisited{}
		st.visited_pool.trim(last)
	}
	st.visited_mtx.unlock()
	if scratch.marks.len < st.slot_cap {
		scratch.destroy()
		scratch.marks = []u64{len: st.slot_cap}
	}
	return scratch
}

fn (mut st HnswState) put_visited(scratch HnswVisited) {
	st.visited_mtx.lock()
	if st.visited_pool.len < hnsw_visited_pool_cap {
		st.visited_pool << scratch
		st.visited_mtx.unlock()
		return
	}
	st.visited_mtx.unlock()
	mut discarded := scratch
	discarded.destroy()
}

fn (mut scratch HnswVisited) destroy() {
	if scratch.marks.cap > 0 {
		unsafe { scratch.marks.free() }
	}
	scratch.marks = []u64{}
	scratch.gen = 0
}

fn (mut st HnswState) clear_visited_pool() {
	for i in 0 .. st.visited_pool.len {
		st.visited_pool[i].destroy()
	}
	st.visited_pool.clear()
}

fn alloc_hnsw_links_for_slot(lvl int, m int) [][]int {
	mut layers := [][]int{len: lvl + 1, cap: lvl + 1}
	unsafe {
		layers.flags.set(.noslices)
	}
	for l in 0 .. lvl + 1 {
		m_max := if l == 0 { m * 2 } else { m }
		cap_l := m_max + 2
		mut adj := []int{cap: cap_l}
		unsafe {
			adj.flags.set(.noslices)
		}
		layers[l] = adj
	}
	return layers
}

fn free_hnsw_links_range(mut links [][][]int, count int) {
	for s in 0 .. count {
		for l in 0 .. links[s].len {
			unsafe {
				if links[s][l].cap > 0 {
					links[s][l].free()
				}
			}
		}
		unsafe {
			if links[s].cap > 0 {
				links[s].free()
			}
		}
	}
	unsafe {
		if links.cap > 0 {
			links.free()
		}
	}
}

fn new_hnsw_state(cfg HnswConfig) !&HnswState {
	cfg.validate()!
	metric := Metric{
		kind:      cfg.metric
		fp_mode:   cfg.fp_mode
		zero_norm: cfg.zero_norm
	}
	metric.validate()!
	rng := random.seeded(cfg.seed, cfg.rng_algo) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid hnsw rng config')
	}
	max_pow2 := next_pow2_doubled(cfg.max_vectors)
	init_pow2 := if max_pow2 < 16 { max_pow2 } else { 16 }
	mut id_to_slot := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  init_pow2
		max_cap:      max_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{
			k0: u64(0x243f6a8885a308d3)
			k1: u64(0x13198a2e03707344)
		}
	}, hash.hash_u64_key, hash.eq_u64)!
	mut live_ids := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: cfg.max_containers
	}) or {
		id_to_slot.destroy()
		return err
	}
	mut live_containers := new_container_map(cfg.max_containers) or {
		live_ids.destroy()
		id_to_slot.destroy()
		return err
	}
	mut slot_tombstones := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: cfg.max_containers
	}) or {
		live_containers.destroy()
		live_ids.destroy()
		id_to_slot.destroy()
		return err
	}
	mut tomb_containers := new_container_map(cfg.max_containers) or {
		slot_tombstones.destroy()
		live_containers.destroy()
		live_ids.destroy()
		id_to_slot.destroy()
		return err
	}
	mut budget := alloc_budget(cfg.memory_budget_bytes) or {
		tomb_containers.destroy()
		slot_tombstones.destroy()
		live_containers.destroy()
		live_ids.destroy()
		id_to_slot.destroy()
		return err
	}
	mut visited_pool := []HnswVisited{cap: hnsw_visited_pool_cap}
	unsafe { visited_pool.flags.set(.noslices) }
	return &HnswState{
		mtx:              sync.new_rwmutex()
		visited_mtx:      sync.new_mutex()
		visited_pool:     visited_pool
		refs:             1
		closed:           false
		cfg:              cfg
		metric:           metric
		index_id:         next_vector_index_id()
		rev:              1
		rng:              rng
		budget:           budget
		has_active_lease: false
		used_bytes:       0
		vectors:          []f64{}
		slot_norms:       []f64{}
		slot_ids:         []VectorId{}
		slot_levels:      []int{}
		links:            [][][]int{}
		slot_cap:         0
		total_slots:      0
		live_count:       0
		tombstone_count:  0
		entry_slot:       -1
		max_level:        -1
		id_to_slot:       id_to_slot
		live_ids:         live_ids
		live_containers:  live_containers
		slot_tombstones:  slot_tombstones
		tomb_containers:  tomb_containers
	}
}

fn free_hnsw_state(mut st HnswState) {
	if st.has_active_lease {
		st.active_lease.close()
		st.has_active_lease = false
	}
	free_hnsw_links_range(mut st.links, st.total_slots)
	st.clear_visited_pool()
	unsafe {
		st.visited_pool.free()
		if st.vectors.cap > 0 {
			st.vectors.free()
		}
		if st.slot_norms.cap > 0 {
			st.slot_norms.free()
		}
		if st.slot_ids.cap > 0 {
			st.slot_ids.free()
		}
		if st.slot_levels.cap > 0 {
			st.slot_levels.free()
		}
	}
	st.id_to_slot.destroy()
	st.live_ids.destroy()
	st.live_containers.destroy()
	st.slot_tombstones.destroy()
	st.tomb_containers.destroy()
	st.budget.destroy()
	st.visited_mtx.destroy()
	st.mtx.destroy()
	unsafe {
		free(st.visited_mtx)
		free(st.mtx)
		free(st)
	}
}

// new_hnsw_index validates cfg and constructs an empty HnswIndex.
pub fn new_hnsw_index(cfg HnswConfig) !HnswIndex {
	st := new_hnsw_state(cfg)!
	return HnswIndex{
		state:       st
		initialized: true
	}
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (idx &HnswIndex) clone_handle() !HnswIndex {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	mut st := idx.state
	st.mtx.rlock()
	if st.closed {
		st.mtx.runlock()
		return errors.new_literal(err_closed, .closed, 'hnsw index is closed')
	}
	_ = stdatomic.add_i64(&st.refs, 1)
	st.mtx.runlock()
	return HnswIndex{
		state:       st
		initialized: true
	}
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &HnswIndex) is_valid() bool {
	return idx.initialized && idx.state != unsafe { nil }
}

fn (mut st HnswState) ensure_slot_cap(needed int) ! {
	if needed <= st.slot_cap {
		return
	}
	mut new_cap := if st.slot_cap == 0 { 16 } else { st.slot_cap * 2 }
	if new_cap < needed {
		new_cap = needed
	}
	if new_cap > st.cfg.max_slots {
		new_cap = st.cfg.max_slots
	}
	if new_cap < needed {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw max_slots exceeded')
	}
	dim := st.cfg.dim
	mut new_vecs := []f64{len: new_cap * dim, cap: new_cap * dim}
	mut new_ids := []VectorId{len: new_cap, cap: new_cap}
	mut new_lvls := []int{len: new_cap, cap: new_cap}
	mut new_links := [][][]int{len: new_cap, cap: new_cap}
	mut new_norms := if st.cfg.metric == .cosine { []f64{len: new_cap} } else { []f64{} }
	unsafe {
		new_links.flags.set(.noslices)
	}
	if st.total_slots > 0 {
		vec_elems := st.total_slots * dim
		for i in 0 .. vec_elems {
			new_vecs[i] = st.vectors[i]
		}
		for i in 0 .. st.total_slots {
			new_ids[i] = st.slot_ids[i]
			new_lvls[i] = st.slot_levels[i]
			new_links[i] = st.links[i]
			if st.cfg.metric == .cosine {
				new_norms[i] = st.slot_norms[i]
			}
		}
	}
	unsafe {
		if st.vectors.cap > 0 {
			st.vectors.free()
		}
		if st.slot_ids.cap > 0 {
			st.slot_ids.free()
		}
		if st.slot_levels.cap > 0 {
			st.slot_levels.free()
		}
		if st.links.cap > 0 {
			st.links.free()
		}
		if st.slot_norms.cap > 0 {
			st.slot_norms.free()
		}
	}
	st.vectors = new_vecs
	st.slot_ids = new_ids
	st.slot_levels = new_lvls
	st.links = new_links
	st.slot_norms = new_norms
	st.slot_cap = new_cap
}

fn (mut st HnswState) update_aggregate_lease(new_used u64) ! {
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
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw memory_budget_bytes exceeded')
		}
		st.has_active_lease = true
	}
	st.used_bytes = new_used
}

fn (mut scratch HnswVisited) next_gen() u64 {
	if scratch.gen == max_u64 {
		for i in 0 .. scratch.marks.len {
			scratch.marks[i] = 0
		}
		scratch.gen = 0
	}
	scratch.gen++
	return scratch.gen
}

fn hnsw_cosine_norm(vec []f64) !f64 {
	// For validated raw vectors, cache overflow as +Inf and reject it only when
	// the old distance path would have computed a norm (raw .max_distance).
	return numeric.norm_l2(vec, .propagate) or { return map_numeric_err(err) }
}

fn prepare_hnsw_vec(cfg HnswConfig, vec []f64, mut dst []f64) !f64 {
	validate_vec(vec, cfg.dim)!
	if cfg.normalize == .l2_normalize {
		_ = normalize_into(vec, mut dst, cfg.zero_norm)!
	} else {
		copy(mut dst, vec)
	}
	if cfg.metric != .cosine {
		return 0.0
	}
	norm := hnsw_cosine_norm(dst)!
	if cfg.normalize == .raw && cfg.zero_norm == .reject {
		if !math.is_finite(norm) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector element')
		}
		if norm == 0.0 {
			return errors.new_literal(err_zero_norm, .invalid_input, 'zero-norm vector in cosine metric')
		}
	}
	return norm
}

// The graph lock pins the slab for a valid slot. V slicing would write to the shared buffer header.
@[inline]
fn (st &HnswState) slot_view(slot int) []f64 {
	dim := st.cfg.dim
	return unsafe {
		[]f64(array{
			data:         &f64(st.vectors.data) + slot * dim
			len:          dim
			cap:          dim
			element_size: sizeof(f64)
			flags:        .nogrow | .nofree
		})
	}
}

fn (st &HnswState) slot_dist_q(qvec []f64, q_norm f64, slot int) !f64 {
	vec := st.slot_view(slot)
	if st.cfg.metric == .cosine {
		norm := st.slot_norms[slot]
		if !math.is_finite(q_norm) || !math.is_finite(norm) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector element')
		}
		return cosine_from_norms(qvec, vec, q_norm, norm, st.cfg.fp_mode, st.cfg.zero_norm)
	}
	if st.cfg.metric == .l2_squared && st.cfg.fp_mode == .approx {
		return l2_squared_approx_validated(qvec, vec)
	}
	return st.metric.distance(qvec, vec)
}

fn (st &HnswState) pair_dist(s1 int, s2 int) !f64 {
	norm := if st.cfg.metric == .cosine { st.slot_norms[s1] } else { 0.0 }
	return st.slot_dist_q(st.slot_view(s1), norm, s2)
}

fn sample_level_from_rng(mut rng random.Rng, m int, max_levels int) int {
	if max_levels <= 1 {
		return 0
	}
	u := rng.next_f64_unit() or {
		errors.destroy_error(err)
		return 0
	}
	clamped := if u < 1e-15 { 1e-15 } else { u }
	m_l := 1.0 / math.log(f64(m))
	mut lvl := int(math.floor(-math.log(clamped) * m_l))
	if lvl < 0 {
		lvl = 0
	} else if lvl >= max_levels {
		lvl = max_levels - 1
	}
	return lvl
}

fn (mut st HnswState) sample_level() !int {
	return sample_level_from_rng(mut st.rng, st.cfg.m, st.cfg.max_levels)
}

fn (st &HnswState) greedy_search_layer(qvec []f64, q_norm f64, ep int, layer int) !int {
	mut cur := ep
	mut cur_dist := st.slot_dist_q(qvec, q_norm, cur)!
	for {
		mut improved := false
		adj := st.links[cur][layer]
		for nb in adj {
			d := st.slot_dist_q(qvec, q_norm, nb)!
			if d < cur_dist {
				cur = nb
				cur_dist = d
				improved = true
			}
		}
		if !improved {
			break
		}
	}
	return cur
}

fn slot_max_heap_sift_up(mut h []SlotCand, idx_in int, tie TieBreakPolicy) {
	mut idx := idx_in
	for idx > 0 {
		parent := (idx - 1) / 2
		c := if tie == .id_asc {
			cmp_slot_max_asc(h[idx], h[parent])
		} else {
			cmp_slot_max_desc(h[idx], h[parent])
		}
		if c >= 0 {
			break
		}
		tmp := h[idx]
		h[idx] = h[parent]
		h[parent] = tmp
		idx = parent
	}
}

fn slot_max_heap_sift_down(mut h []SlotCand, idx_in int, tie TieBreakPolicy) {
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
			cr := if tie == .id_asc {
				cmp_slot_max_asc(h[right], h[left])
			} else {
				cmp_slot_max_desc(h[right], h[left])
			}
			if cr < 0 {
				best = right
			}
		}
		cb := if tie == .id_asc {
			cmp_slot_max_asc(h[best], h[idx])
		} else {
			cmp_slot_max_desc(h[best], h[idx])
		}
		if cb >= 0 {
			break
		}
		tmp := h[idx]
		h[idx] = h[best]
		h[best] = tmp
		idx = best
	}
}

fn slot_max_heap_push(mut h []SlotCand, item SlotCand, tie TieBreakPolicy) {
	h << item
	slot_max_heap_sift_up(mut h, h.len - 1, tie)
}

fn slot_max_heap_replace_top(mut h []SlotCand, item SlotCand, tie TieBreakPolicy) {
	h[0] = item
	slot_max_heap_sift_down(mut h, 0, tie)
}

fn slot_max_heap_pop(mut h []SlotCand, tie TieBreakPolicy) SlotCand {
	top := h[0]
	last := h.len - 1
	h[0] = h[last]
	h.trim(last)
	if h.len > 0 {
		slot_max_heap_sift_down(mut h, 0, tie)
	}
	return top
}

fn (st &HnswState) search_layer(qvec []f64, q_norm f64, ep int, ef int, layer int, for_query bool, check_filter bool, allow_ids &bitset.Bitmap, exclude_slot int, mut scratch HnswVisited, mut out []SlotCand) !int {
	out.clear()
	vgen := scratch.next_gen()
	scratch.marks[ep] = vgen
	ep_dist := st.slot_dist_q(qvec, q_norm, ep)!
	mut visited_count := 1

	eff_ef := if ef < st.total_slots { ef } else { st.total_slots }
	cap_h := if eff_ef + 16 > 64 { eff_ef + 16 } else { 64 }
	max_h := if st.total_slots > cap_h { st.total_slots } else { cap_h }
	min_cmp := if st.cfg.tie_break == .id_asc { cmp_slot_min_asc } else { cmp_slot_min_desc }

	mut cands := tree.new_heap[SlotCand](tree.HeapConfig{
		initial_cap: cap_h
		max_cap:     max_h
	}, min_cmp)!
	defer {
		cands.destroy()
	}
	mut res := []SlotCand{cap: if eff_ef > 0 { eff_ef } else { 1 }}
	unsafe {
		res.flags.set(.noslices)
	}
	defer {
		unsafe { res.free() }
	}

	ep_cand := SlotCand{
		slot: ep
		dist: ep_dist
		id:   st.slot_ids[ep]
	}
	cands.push(ep_cand)!
	ep_live := ep != exclude_slot && !st.slot_tombstones.contains(u32(ep))
	ep_accept := ep_live && (!check_filter || allow_ids.contains(u32(ep_cand.id)))
	if !for_query || ep_accept {
		if ep_live {
			slot_max_heap_push(mut res, ep_cand, st.cfg.tie_break)
		}
	}

	for !cands.is_empty() {
		c := cands.pop() or { break }
		if res.len >= ef && c.dist > res[0].dist {
			break
		}
		adj := st.links[c.slot][layer]
		for nb in adj {
			if scratch.marks[nb] == vgen {
				continue
			}
			scratch.marks[nb] = vgen
			d := st.slot_dist_q(qvec, q_norm, nb)!
			visited_count++
			nb_cand := SlotCand{
				slot: nb
				dist: d
				id:   st.slot_ids[nb]
			}
			worst_dist := if res.len >= ef { res[0].dist } else { math.inf(1) }
			if res.len < ef || d <= worst_dist {
				cands.push(nb_cand)!
				nb_live := nb != exclude_slot && !st.slot_tombstones.contains(u32(nb))
				nb_accept := nb_live && (!for_query || !check_filter
					|| allow_ids.contains(u32(nb_cand.id)))
				if nb_accept {
					if res.len < ef {
						slot_max_heap_push(mut res, nb_cand, st.cfg.tie_break)
					} else {
						cmp_v := if st.cfg.tie_break == .id_asc {
							cmp_slot_min_asc(nb_cand, res[0])
						} else {
							cmp_slot_min_desc(nb_cand, res[0])
						}
						if cmp_v < 0 {
							slot_max_heap_replace_top(mut res, nb_cand, st.cfg.tie_break)
						}
					}
				}
			}
		}
	}

	n := res.len
	mut tmp := []SlotCand{len: n, cap: n}
	defer {
		unsafe { tmp.free() }
	}
	for i := n - 1; i >= 0; i-- {
		tmp[i] = slot_max_heap_pop(mut res, st.cfg.tie_break)
	}
	sort_slot_cands_asc(mut tmp, st.cfg.tie_break)
	for i in 0 .. n {
		out << tmp[i]
	}
	return visited_count
}

fn (st &HnswState) select_neighbors(cands []SlotCand, m_max int) ![]int {
	if cands.len <= m_max || st.cfg.neighbor_select == .simple {
		n := if cands.len < m_max { cands.len } else { m_max }
		mut sel := []int{len: n, cap: n}
		for i in 0 .. n {
			sel[i] = cands[i].slot
		}
		return sel
	}
	mut selected := []int{cap: m_max}
	mut discarded := []int{cap: cands.len}
	unsafe {
		selected.flags.set(.noslices)
		discarded.flags.set(.noslices)
	}
	defer {
		unsafe { discarded.free() }
	}
	for c in cands {
		if selected.len >= m_max {
			break
		}
		mut good := true
		for r in selected {
			d_er := st.pair_dist(c.slot, r) or {
				unsafe { selected.free() }
				return err
			}
			if d_er < c.dist {
				good = false
				break
			}
		}
		if good {
			selected << c.slot
		} else {
			discarded << c.slot
		}
	}
	for d_slot in discarded {
		if selected.len >= m_max {
			break
		}
		selected << d_slot
	}
	return selected
}

struct StagedPrune {
mut:
	nb_slot int
	layer   int
	new_adj []int
}

fn alloc_staged_prunes(cap_p int) []StagedPrune {
	mut prunes := []StagedPrune{cap: if cap_p > 0 { cap_p } else { 1 }}
	unsafe {
		prunes.flags.set(.noslices)
	}
	return prunes
}

fn free_staged_prunes(mut prunes []StagedPrune) {
	for i in 0 .. prunes.len {
		unsafe {
			if prunes[i].new_adj.cap > 0 {
				prunes[i].new_adj.free()
			}
		}
	}
	unsafe {
		if prunes.cap > 0 {
			prunes.free()
		}
	}
}

fn (st &HnswState) cand_pair_dist(s1 int, s2 int, new_slot int, new_vec []f64, new_norm f64) !f64 {
	if s1 == new_slot {
		return st.slot_dist_q(new_vec, new_norm, s2)
	}
	if s2 == new_slot {
		return st.slot_dist_q(new_vec, new_norm, s1)
	}
	return st.pair_dist(s1, s2)
}

fn (st &HnswState) select_neighbors_with_new(cands []SlotCand, m_max int, new_slot int, new_vec []f64, new_norm f64) ![]int {
	if cands.len <= m_max || st.cfg.neighbor_select == .simple {
		n := if cands.len < m_max { cands.len } else { m_max }
		mut sel := []int{len: n, cap: n}
		for i in 0 .. n {
			sel[i] = cands[i].slot
		}
		return sel
	}
	mut selected := []int{cap: m_max}
	mut discarded := []int{cap: cands.len}
	unsafe {
		selected.flags.set(.noslices)
		discarded.flags.set(.noslices)
	}
	defer {
		unsafe { discarded.free() }
	}
	for c in cands {
		if selected.len >= m_max {
			break
		}
		mut good := true
		for r in selected {
			d_er := st.cand_pair_dist(c.slot, r, new_slot, new_vec, new_norm) or {
				unsafe { selected.free() }
				return err
			}
			if d_er < c.dist {
				good = false
				break
			}
		}
		if good {
			selected << c.slot
		} else {
			discarded << c.slot
		}
	}
	for d_slot in discarded {
		if selected.len >= m_max {
			break
		}
		selected << d_slot
	}
	return selected
}

fn (st &HnswState) stage_reciprocal_prunes(new_slot int, new_id VectorId, new_vec []f64, new_norm f64, exclude_slot int, per_layer [][]int, mut prunes []StagedPrune) ! {
	for l := per_layer.len - 1; l >= 0; l-- {
		m_max := if l == 0 { st.cfg.m * 2 } else { st.cfg.m }
		for nb in per_layer[l] {
			adj := st.links[nb][l]
			if adj.len + 1 <= m_max {
				continue
			}
			total := adj.len + 1
			mut live_cands := []SlotCand{cap: total}
			mut tomb_cands := []SlotCand{cap: total}
			unsafe {
				live_cands.flags.set(.noslices)
				tomb_cands.flags.set(.noslices)
			}
			for i in 0 .. adj.len {
				e := adj[i]
				d := st.pair_dist(nb, e) or {
					unsafe {
						live_cands.free()
						tomb_cands.free()
					}
					return err
				}
				sc := SlotCand{
					slot: e
					dist: d
					id:   st.slot_ids[e]
				}
				if e == exclude_slot || st.slot_tombstones.contains(u32(e)) {
					tomb_cands << sc
				} else {
					live_cands << sc
				}
			}
			d_new := st.slot_dist_q(new_vec, new_norm, nb) or {
				unsafe {
					live_cands.free()
					tomb_cands.free()
				}
				return err
			}
			live_cands << SlotCand{
				slot: new_slot
				dist: d_new
				id:   new_id
			}
			sort_slot_cands_asc(mut live_cands, st.cfg.tie_break)
			selected := st.select_neighbors_with_new(live_cands, m_max, new_slot, new_vec, new_norm) or {
				unsafe {
					live_cands.free()
					tomb_cands.free()
				}
				return err
			}
			mut final_adj := []int{cap: m_max}
			unsafe { final_adj.flags.set(.noslices) }
			for s in selected {
				final_adj << s
			}
			unsafe { selected.free() }
			if final_adj.len < m_max && tomb_cands.len > 0 {
				sort_slot_cands_asc(mut tomb_cands, st.cfg.tie_break)
				need := m_max - final_adj.len
				take := if tomb_cands.len < need { tomb_cands.len } else { need }
				for ti in 0 .. take {
					final_adj << tomb_cands[ti].slot
				}
			}
			unsafe {
				live_cands.free()
				tomb_cands.free()
			}
			prunes << StagedPrune{
				nb_slot: nb
				layer:   l
				new_adj: final_adj
			}
		}
	}
}

fn alloc_planned_links(cap_l int) [][]int {
	mut planned := [][]int{cap: if cap_l > 0 { cap_l } else { 1 }}
	unsafe {
		planned.flags.set(.noslices)
	}
	return planned
}

fn clear_planned_links(mut per_layer [][]int) {
	for i in 0 .. per_layer.len {
		unsafe {
			if per_layer[i].cap > 0 {
				per_layer[i].free()
			}
		}
	}
	per_layer.clear()
}

fn free_planned_links(mut per_layer [][]int) {
	for i in 0 .. per_layer.len {
		unsafe {
			if per_layer[i].cap > 0 {
				per_layer[i].free()
			}
		}
	}
	unsafe {
		if per_layer.cap > 0 {
			per_layer.free()
		}
	}
}

fn (mut st HnswState) plan_links_from_entry(qvec []f64, q_norm f64, lvl int, ep int, ep_lvl int, exclude_slot int, mut per_layer [][]int) ! {
	mut cur_ep := ep
	for l := ep_lvl; l > lvl; l-- {
		cur_ep = st.greedy_search_layer(qvec, q_norm, cur_ep, l)!
	}
	start_l := if lvl < ep_lvl { lvl } else { ep_lvl }
	cands_cap := if st.cfg.ef_construction < st.total_slots {
		st.cfg.ef_construction
	} else {
		st.total_slots
	}
	mut cands := []SlotCand{cap: if cands_cap > 0 { cands_cap } else { 1 }}
	unsafe {
		cands.flags.set(.noslices)
	}
	defer {
		unsafe { cands.free() }
	}
	for _ in 0 .. start_l + 1 {
		per_layer << []int{}
	}
	mut scratch := st.take_visited()
	defer {
		st.put_visited(scratch)
	}
	for l := start_l; l >= 0; l-- {
		_ = st.search_layer(qvec, q_norm, cur_ep, st.cfg.ef_construction, l, false, false,
			unsafe { nil }, exclude_slot, mut scratch, mut cands)!
		m_max := if l == 0 { st.cfg.m * 2 } else { st.cfg.m }
		per_layer[l] = st.select_neighbors(cands, m_max)!
		if cands.len > 0 {
			cur_ep = cands[0].slot
		}
	}
}

fn (mut st HnswState) plan_links_for_vec(qvec []f64, q_norm f64, lvl int, exclude_slot int, mut per_layer [][]int) !(int, int) {
	if st.live_count == 0 || st.entry_slot < 0 || (exclude_slot >= 0 && st.live_count == 1) {
		return -1, -1
	}
	st.plan_links_from_entry(qvec, q_norm, lvl, st.entry_slot, st.max_level, exclude_slot, mut per_layer)!
	if per_layer.len > 0 && per_layer[0].len == 0
		&& (st.slot_tombstones.contains(u32(st.entry_slot)) || st.entry_slot == exclude_slot) {
		// Tombstoned/replaced entry reached no live layer-0 nodes; promote the highest-level
		// remaining live slot and replan from it so the new node stays connected to live graph.
		mut best_slot := -1
		mut best_lvl := -1
		for s in 0 .. st.total_slots {
			if s == exclude_slot || st.slot_tombstones.contains(u32(s)) {
				continue
			}
			if st.slot_levels[s] > best_lvl {
				best_lvl = st.slot_levels[s]
				best_slot = s
			}
		}
		clear_planned_links(mut per_layer)
		if best_slot < 0 {
			return -1, -1
		}
		st.plan_links_from_entry(qvec, q_norm, lvl, best_slot, best_lvl, exclude_slot, mut per_layer)!
		return best_slot, best_lvl
	}
	return -1, -1
}

fn (mut st HnswState) apply_planned_links(new_slot int, lvl int, promote_slot int, promote_lvl int, per_layer [][]int, prunes []StagedPrune) {
	if per_layer.len == 0 {
		st.entry_slot = new_slot
		st.max_level = lvl
		return
	}
	for l := per_layer.len - 1; l >= 0; l-- {
		for nb in per_layer[l] {
			st.links[new_slot][l] << nb
			mut pi := -1
			for idx, pr in prunes {
				if pr.nb_slot == nb && pr.layer == l {
					pi = idx
					break
				}
			}
			if pi >= 0 {
				st.links[nb][l].clear()
				for s in prunes[pi].new_adj {
					st.links[nb][l] << s
				}
			} else {
				st.links[nb][l] << new_slot
			}
		}
	}
	if promote_slot >= 0 {
		if lvl > promote_lvl {
			st.entry_slot = new_slot
			st.max_level = lvl
		} else {
			st.entry_slot = promote_slot
			st.max_level = promote_lvl
		}
	} else if lvl > st.max_level {
		st.entry_slot = new_slot
		st.max_level = lvl
	}
}

fn (mut st HnswState) link_new_slot(new_slot int, lvl int) ! {
	qvec := st.slot_view(new_slot)
	q_norm := if st.cfg.metric == .cosine { st.slot_norms[new_slot] } else { 0.0 }
	cap_l := if lvl < st.max_level { lvl + 1 } else { st.max_level + 1 }
	mut planned := alloc_planned_links(cap_l)
	mut prunes := alloc_staged_prunes(st.cfg.m * 2)
	defer {
		free_staged_prunes(mut prunes)
		free_planned_links(mut planned)
	}
	promote_slot, promote_lvl := st.plan_links_for_vec(qvec, q_norm, lvl, -1, mut planned)!
	st.stage_reciprocal_prunes(new_slot, st.slot_ids[new_slot], qvec, q_norm, -1, planned, mut prunes)!
	st.apply_planned_links(new_slot, lvl, promote_slot, promote_lvl, planned, prunes)
}

fn prepare_hnsw_locked(mut st HnswState, id VectorId, vec []f64, is_upsert bool) !PreparedVector {
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'hnsw index is closed')
	}
	exists := st.id_to_slot.contains(u64(id))
	if !is_upsert && exists {
		return errors.new_literal(err_duplicate_id, .conflict, 'duplicate vector id in hnsw index')
	}
	is_new_live := !exists
	if is_new_live && st.live_count >= st.cfg.max_vectors {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw max_vectors exceeded')
	}
	if st.total_slots >= st.cfg.max_slots {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw max_slots exceeded')
	}
	if is_new_live {
		if !can_add_to_bitmap(&st.live_ids, &st.live_containers, u32(id), st.cfg.max_containers) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw max_containers exceeded')
		}
	} else {
		old_slot := st.id_to_slot.get(u64(id)) or { -1 }
		if old_slot >= 0
			&& !can_add_to_bitmap(&st.slot_tombstones, &st.tomb_containers, u32(old_slot), st.cfg.max_containers) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw tombstone max_containers exceeded')
		}
	}
	mut pvec := []f64{len: st.cfg.dim, cap: st.cfg.dim}
	mut ok := false
	defer {
		if !ok {
			unsafe { pvec.free() }
		}
	}
	norm := prepare_hnsw_vec(st.cfg, vec, mut pvec)!
	lease := st.budget.acquire(hnsw_entry_bytes(st.cfg)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw memory_budget_bytes exceeded')
	}
	ok = true
	return PreparedVector{
		id:          id
		vec:         pvec
		hnsw_norm:   norm
		lease:       lease
		has_lease:   true
		is_upsert:   is_upsert
		index_id:    st.index_id
		expected_rv: st.rev
		initialized: true
	}
}

fn commit_hnsw_locked(mut st HnswState, mut p PreparedVector) ! {
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'hnsw index is closed')
	}
	if p.index_id != st.index_id || p.expected_rv != st.rev {
		return errors.new_literal(err_invalid_options, .conflict, 'prepared write does not match current hnsw revision')
	}
	mut old_slot := -1
	if existing_slot := st.id_to_slot.get(u64(p.id)) {
		if !p.is_upsert {
			return errors.new_literal(err_duplicate_id, .conflict, 'duplicate vector id in hnsw index')
		}
		old_slot = existing_slot
	} else if st.live_count >= st.cfg.max_vectors {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw max_vectors exceeded')
	}
	if st.total_slots >= st.cfg.max_slots {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw max_slots exceeded')
	}
	if old_slot < 0 {
		if !can_add_to_bitmap(&st.live_ids, &st.live_containers, u32(p.id), st.cfg.max_containers) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw max_containers exceeded')
		}
	} else {
		if !can_add_to_bitmap(&st.slot_tombstones, &st.tomb_containers, u32(old_slot), st.cfg.max_containers) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw tombstone max_containers exceeded')
		}
	}
	new_slot := st.total_slots
	// Sample level using a temporary RNG copy and stage ALL link planning + reciprocal pruning
	// BEFORE mutating st.rng, st.total_slots, st.vectors, st.links, or any live index state.
	mut next_rng := st.rng
	lvl := sample_level_from_rng(mut next_rng, st.cfg.m, st.cfg.max_levels)

	cap_l := if lvl < st.max_level { lvl + 1 } else { st.max_level + 1 }
	mut planned := alloc_planned_links(cap_l)
	mut prunes := alloc_staged_prunes(st.cfg.m * 2)
	defer {
		free_staged_prunes(mut prunes)
		free_planned_links(mut planned)
	}
	promote_slot, promote_lvl := st.plan_links_for_vec(p.vec, p.hnsw_norm, lvl, old_slot, mut planned)!
	st.stage_reciprocal_prunes(new_slot, p.id, p.vec, p.hnsw_norm, old_slot, planned, mut prunes)!

	st.ensure_slot_cap(new_slot + 1)!
	st.links[new_slot] = alloc_hnsw_links_for_slot(lvl, st.cfg.m)
	dim := st.cfg.dim
	base := new_slot * dim
	for i in 0 .. dim {
		st.vectors[base + i] = p.vec[i]
	}
	if st.cfg.metric == .cosine {
		st.slot_norms[new_slot] = p.hnsw_norm
	}
	st.slot_ids[new_slot] = p.id
	st.slot_levels[new_slot] = lvl
	st.total_slots++

	st.apply_planned_links(new_slot, lvl, promote_slot, promote_lvl, planned, prunes)
	st.rng = next_rng

	if old_slot >= 0 {
		added_tomb := st.slot_tombstones.add(u32(old_slot)) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tombstone bitmap container limit exceeded')
		}
		if added_tomb {
			record_bitmap_add(mut st.tomb_containers, u32(old_slot))!
		}
		st.tombstone_count++
	} else {
		added_live := st.live_ids.add(u32(p.id)) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'live_ids bitmap container limit exceeded')
		}
		if added_live {
			record_bitmap_add(mut st.live_containers, u32(p.id))!
		}
		st.live_count++
	}
	st.id_to_slot.set(u64(p.id), new_slot) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'hnsw id map capacity exceeded')
	}
	new_used := st.used_bytes + hnsw_entry_bytes(st.cfg)
	if p.has_lease {
		p.lease.close()
		p.has_lease = false
	}
	st.update_aggregate_lease(new_used)!
	st.rev++
	p.destroy()
}

fn (mut idx HnswIndex) prepare_impl(id VectorId, vec []f64, is_upsert bool) !PreparedVector {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	return prepare_hnsw_locked(mut st, id, vec, is_upsert)
}

// prepare_add validates id/vec, capacity, physical slots, and reserves memory budget without mutating state.
pub fn (mut idx HnswIndex) prepare_add(id VectorId, vec []f64) !PreparedVector {
	return idx.prepare_impl(id, vec, false)
}

// prepare_upsert validates id/vec, slot capacity, and reserves delta budget without mutating state.
pub fn (mut idx HnswIndex) prepare_upsert(id VectorId, vec []f64) !PreparedVector {
	return idx.prepare_impl(id, vec, true)
}

// commit_prepared publishes a matching PreparedVector staged on this HnswIndex.
pub fn (mut idx HnswIndex) commit_prepared(mut p PreparedVector) ! {
	if !idx.initialized || idx.state == unsafe { nil } || !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index or prepared write is uninitialized')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	commit_hnsw_locked(mut st, mut p)!
}

// abort_prepared discards an uncommitted PreparedVector and releases its budget reservation.
pub fn (mut idx HnswIndex) abort_prepared(mut p PreparedVector) {
	p.destroy()
}

// add strictly inserts a new live vector under id, rejecting duplicate live IDs atomically.
pub fn (mut idx HnswIndex) add(id VectorId, vec []f64) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	mut p := prepare_hnsw_locked(mut st, id, vec, false)!
	defer {
		p.destroy()
	}
	commit_hnsw_locked(mut st, mut p)!
}

// upsert inserts or atomically replaces id (tombstoning the old physical slot on replacement).
pub fn (mut idx HnswIndex) upsert(id VectorId, vec []f64) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	mut p := prepare_hnsw_locked(mut st, id, vec, true)!
	defer {
		p.destroy()
	}
	commit_hnsw_locked(mut st, mut p)!
}

// remove tombstones id's physical slot while preserving routing bridges, returning RemoveResult.
pub fn (mut idx HnswIndex) remove(id VectorId) !RemoveResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'hnsw index is closed')
	}
	slot := st.id_to_slot.get(u64(id)) or {
		return RemoveResult{
			removed: false
		}
	}
	added_tomb := st.slot_tombstones.add(u32(slot)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tombstone bitmap container limit exceeded')
	}
	if added_tomb {
		record_bitmap_add(mut st.tomb_containers, u32(slot))!
	}
	_ = st.id_to_slot.remove(u64(id))
	removed_live := st.live_ids.remove(u32(id)) or {
		errors.destroy_error(err)
		false
	}
	if removed_live {
		record_bitmap_remove(mut st.live_containers, u32(id))
	}
	st.live_count--
	st.tombstone_count++
	st.rev++
	return RemoveResult{
		removed: true
	}
}

// compact rebuilds the HNSW graph over live vectors only, reclaiming tombstoned slots and memory
// budget leases, and returns the count of tombstones reclaimed.
pub fn (mut idx HnswIndex) compact(ctx &bctx.Context) !int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	check_ctx(ctx)!
	mut st := idx.state
	st.mtx.lock()
	defer {
		st.mtx.unlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'hnsw index is closed')
	}
	if st.tombstone_count == 0 {
		return 0
	}
	reclaimed := st.tombstone_count
	if st.live_count == 0 {
		st.update_aggregate_lease(0) or {
			errors.destroy_error(err)
		}
		free_hnsw_links_range(mut st.links, st.total_slots)
		st.links = [][][]int{}
		st.clear_visited_pool()
		unsafe {
			if st.vectors.cap > 0 {
				st.vectors.free()
			}
			if st.slot_ids.cap > 0 {
				st.slot_ids.free()
			}
			if st.slot_levels.cap > 0 {
				st.slot_levels.free()
			}
			if st.slot_norms.cap > 0 {
				st.slot_norms.free()
			}
		}
		st.vectors = []f64{}
		st.slot_ids = []VectorId{}
		st.slot_levels = []int{}
		st.slot_norms = []f64{}
		st.slot_cap = 0
		st.total_slots = 0
		st.tombstone_count = 0
		st.entry_slot = -1
		st.max_level = -1
		st.slot_tombstones.clear()
		st.tomb_containers.destroy()
		st.tomb_containers = new_container_map(st.cfg.max_containers)!
		st.rev++
		return reclaimed
	}

	// Build compacted state in a temporary HnswState without mutating st until complete.
	mut tst := new_hnsw_state(st.cfg)!
	dim := st.cfg.dim
	tst.ensure_slot_cap(st.live_count) or {
		free_hnsw_state(mut tst)
		return err
	}
	for s in 0 .. st.total_slots {
		if (s & 31) == 31 {
			check_ctx(ctx) or {
				free_hnsw_state(mut tst)
				return err
			}
		}
		if st.slot_tombstones.contains(u32(s)) {
			continue
		}
		ns := tst.total_slots
		lvl := tst.sample_level() or {
			free_hnsw_state(mut tst)
			return err
		}
		src_b := s * dim
		dst_b := ns * dim
		for i in 0 .. dim {
			tst.vectors[dst_b + i] = st.vectors[src_b + i]
		}
		if st.cfg.metric == .cosine {
			tst.slot_norms[ns] = hnsw_cosine_norm(tst.vectors[dst_b..dst_b + dim]) or {
				free_hnsw_state(mut tst)
				return err
			}
		}
		tst.links[ns] = alloc_hnsw_links_for_slot(lvl, st.cfg.m)
		vid := st.slot_ids[s]
		tst.slot_ids[ns] = vid
		tst.slot_levels[ns] = lvl
		tst.total_slots++
		tst.live_count++
		tst.id_to_slot.set(u64(vid), ns) or {
			free_hnsw_state(mut tst)
			return err
		}
		added_live := tst.live_ids.add(u32(vid)) or {
			free_hnsw_state(mut tst)
			return err
		}
		if added_live {
			record_bitmap_add(mut tst.live_containers, u32(vid)) or {
				free_hnsw_state(mut tst)
				return err
			}
		}
		tst.link_new_slot(ns, lvl) or {
			free_hnsw_state(mut tst)
			return err
		}
	}
	check_ctx(ctx) or {
		free_hnsw_state(mut tst)
		return err
	}
	tst.update_aggregate_lease(u64(tst.live_count) * hnsw_entry_bytes(st.cfg)) or {
		free_hnsw_state(mut tst)
		return err
	}

	// Close old aggregate lease and swap compacted budget + buffers into st.
	if st.has_active_lease {
		st.active_lease.close()
		st.has_active_lease = false
	}
	free_hnsw_links_range(mut st.links, st.total_slots)
	st.clear_visited_pool()
	unsafe {
		if st.vectors.cap > 0 {
			st.vectors.free()
		}
		if st.slot_ids.cap > 0 {
			st.slot_ids.free()
		}
		if st.slot_levels.cap > 0 {
			st.slot_levels.free()
		}
		if st.slot_norms.cap > 0 {
			st.slot_norms.free()
		}
	}
	st.id_to_slot.destroy()
	st.live_ids.destroy()
	st.live_containers.destroy()
	st.slot_tombstones.destroy()
	st.tomb_containers.destroy()

	old_budget := st.budget
	st.budget = tst.budget
	st.active_lease = tst.active_lease
	st.has_active_lease = tst.has_active_lease
	st.used_bytes = tst.used_bytes

	st.vectors = tst.vectors
	st.slot_norms = tst.slot_norms
	st.slot_ids = tst.slot_ids
	st.slot_levels = tst.slot_levels
	st.links = tst.links
	st.slot_cap = tst.slot_cap
	st.total_slots = tst.total_slots
	st.live_count = tst.live_count
	st.tombstone_count = 0
	st.entry_slot = tst.entry_slot
	st.max_level = tst.max_level
	st.id_to_slot = tst.id_to_slot
	st.live_ids = tst.live_ids
	st.live_containers = tst.live_containers
	st.slot_tombstones = tst.slot_tombstones
	st.tomb_containers = tst.tomb_containers
	st.rng = tst.rng
	st.rev++

	// Transfer empty old_budget to tst and clear tst ownership before freeing tst.
	tst.budget = old_budget
	tst.active_lease = resources.Lease{}
	tst.has_active_lease = false
	tst.used_bytes = 0
	tst.vectors = []f64{}
	tst.slot_norms = []f64{}
	tst.slot_ids = []VectorId{}
	tst.slot_levels = []int{}
	tst.links = [][][]int{}
	tst.slot_cap = 0
	tst.total_slots = 0
	tst.live_count = 0
	tst.id_to_slot = hash.HashMap[u64, int]{}
	tst.live_ids = bitset.Bitmap{}
	tst.live_containers = hash.HashMap[u64, int]{}
	tst.slot_tombstones = bitset.Bitmap{}
	tst.tomb_containers = hash.HashMap[u64, int]{}
	free_hnsw_state(mut tst)
	return reclaimed
}

// contains reports whether id is currently live (not absent or tombstoned).
pub fn (idx &HnswIndex) contains(id VectorId) bool {
	if !idx.initialized || idx.state == unsafe { nil } || id == 0 {
		return false
	}
	mut st := idx.state
	st.mtx.rlock()
	defer {
		st.mtx.runlock()
	}
	if st.closed {
		return false
	}
	return st.id_to_slot.contains(u64(id))
}

// get_vector_into copies the stored vector for live id into dst without reallocating.
pub fn (idx &HnswIndex) get_vector_into(id VectorId, mut dst []f64) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	if id == 0 {
		return errors.new_literal(err_invalid_id, .invalid_input, 'vector id must be non-zero')
	}
	mut st := idx.state
	st.mtx.rlock()
	defer {
		st.mtx.runlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'hnsw index is closed')
	}
	if dst.len != st.cfg.dim {
		return errors.new_literal(err_dim_mismatch, .invalid_input, 'dst dimension mismatch')
	}
	slot := st.id_to_slot.get(u64(id)) or {
		return errors.new_literal(err_not_found, .not_found, 'vector id not found in hnsw index')
	}
	base := slot * st.cfg.dim
	for i in 0 .. st.cfg.dim {
		dst[i] = st.vectors[base + i]
	}
}

// len returns the count of live (non-tombstoned) vectors.
pub fn (idx &HnswIndex) len() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	mut st := idx.state
	st.mtx.rlock()
	defer {
		st.mtx.runlock()
	}
	return st.live_count
}

// tombstone_count returns the count of currently tombstoned slots pending compact().
pub fn (idx &HnswIndex) tombstone_count() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	mut st := idx.state
	st.mtx.rlock()
	defer {
		st.mtx.runlock()
	}
	return st.tombstone_count
}

// dim returns the fixed vector dimension.
pub fn (idx &HnswIndex) dim() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.cfg.dim
}

// stats returns descriptive HNSW graph and budget counters.
pub fn (idx &HnswIndex) stats() HnswStats {
	if !idx.initialized || idx.state == unsafe { nil } {
		return HnswStats{}
	}
	mut st := idx.state
	st.mtx.rlock()
	defer {
		st.mtx.runlock()
	}
	return HnswStats{
		live_count:         st.live_count
		tombstone_count:    st.tombstone_count
		total_slots:        st.total_slots
		max_level:          st.max_level
		dim:                st.cfg.dim
		memory_used_bytes:  st.budget.used()
		memory_limit_bytes: st.cfg.memory_budget_bytes
	}
}

// adaptive_exact_cutoff computes the exact-scan candidate threshold for adaptive filtered
// HNSW search without allocating any intersection bitmap. Strictly bounded by HNSW graph
// work O(ef_search * m) (never scaling linearly with huge live_n) so large graphs stay bounded.
fn adaptive_exact_cutoff(live_n u64, ef_search int, m int) u64 {
	m_u64 := u64(if m > 2 { m } else { 2 })
	ef_u64 := u64(ef_search)
	graph_work := if ef_u64 > max_u64 / m_u64 { max_u64 } else { ef_u64 * m_u64 }
	mut cut := if graph_work > u64(128) { graph_work } else { u64(128) }
	if live_n < cut {
		cut = live_n
	}
	return cut
}

fn (st &HnswState) exact_filtered_scan_locked(ctx &bctx.Context, qbuf []f64, q_norm f64, k int, allow_ids &bitset.Bitmap) !SearchResult {
	cap_k := if k < st.live_count { k } else { st.live_count }
	max_cmp := if st.cfg.tie_break == .id_asc { cmp_slot_max_asc } else { cmp_slot_max_desc }
	mut heap := tree.new_heap[SlotCand](tree.HeapConfig{
		initial_cap: cap_k
		max_cap:     cap_k
	}, max_cmp)!
	defer {
		heap.destroy()
	}
	allow_card := allow_ids.cardinality()
	live_n := u64(st.live_count)
	mut visited := 0
	mut checked := 0

	if allow_card <= live_n {
		// Sparse filter: iterate allow_ids directly in O(|allow_ids|), zero bitmap allocation.
		mut it := allow_ids.iter()
		for {
			aid := it.next() or { break }
			checked++
			if (checked & 255) == 0 {
				check_ctx(ctx)!
			}
			if aid == 0 {
				continue
			}
			if slot := st.id_to_slot.get(u64(aid)) {
				if st.slot_tombstones.contains(u32(slot)) {
					continue
				}
				d := st.slot_dist_q(qbuf, q_norm, slot)!
				visited++
				sc := SlotCand{
					slot: slot
					dist: d
					id:   VectorId(aid)
				}
				if heap.len() < cap_k {
					heap.push(sc)!
				} else if w := heap.peek() {
					cmp_v := if st.cfg.tie_break == .id_asc {
						cmp_slot_min_asc(sc, w)
					} else {
						cmp_slot_min_desc(sc, w)
					}
					if cmp_v < 0 {
						_ = heap.replace_top(sc)!
					}
				}
			}
		}
	} else {
		// Large allow_ids bitmap over smaller live index: iterate live slots directly.
		for slot in 0 .. st.total_slots {
			if (slot & 255) == 255 {
				check_ctx(ctx)!
			}
			if st.slot_tombstones.contains(u32(slot)) {
				continue
			}
			vid := st.slot_ids[slot]
			if !allow_ids.contains(u32(vid)) {
				continue
			}
			d := st.slot_dist_q(qbuf, q_norm, slot)!
			visited++
			sc := SlotCand{
				slot: slot
				dist: d
				id:   vid
			}
			if heap.len() < cap_k {
				heap.push(sc)!
			} else if w := heap.peek() {
				cmp_v := if st.cfg.tie_break == .id_asc {
					cmp_slot_min_asc(sc, w)
				} else {
					cmp_slot_min_desc(sc, w)
				}
				if cmp_v < 0 {
					_ = heap.replace_top(sc)!
				}
			}
		}
	}

	n := heap.len()
	mut out := []Neighbor{len: n, cap: n}
	defer {
		unsafe { out.free() }
	}
	for i := n - 1; i >= 0; i-- {
		if popped := heap.pop() {
			out[i] = Neighbor{
				id:       popped.id
				distance: popped.dist
			}
		}
	}
	sort_neighbors_asc(mut out, st.cfg.tie_break)
	return new_search_result_with_plan(out, visited, .exact_flat)
}

fn (idx &HnswIndex) nearest_impl(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap, check_filter bool, opts HnswSearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	check_ctx(ctx)!
	opts.validate()!
	if k < 1 || opts.ef_search < k {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1 and ef_search >= k')
	}
	if check_filter && (allow_ids == unsafe { nil } || !allow_ids.is_valid()) {
		return errors.new_literal(err_uninitialized, .invalid_input, 'filter bitmap is uninitialized')
	}
	mut st := idx.state
	st.mtx.rlock()
	defer {
		st.mtx.runlock()
	}
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'hnsw index is closed')
	}
	dim := st.cfg.dim
	mut qbuf := []f64{len: dim, cap: dim}
	defer {
		unsafe { qbuf.free() }
	}
	q_norm := prepare_hnsw_vec(st.cfg, query, mut qbuf)!
	if st.live_count == 0 || st.entry_slot < 0 || (check_filter && allow_ids.cardinality() == 0) {
		return new_search_result_with_plan([]Neighbor{}, 0, .exact_flat)
	}
	if check_filter {
		mut use_exact := false
		if opts.filter_plan == .force_exact {
			use_exact = true
		} else if opts.filter_plan == .adaptive {
			allow_card := allow_ids.cardinality()
			live_n := u64(st.live_count)
			est_allowed := if allow_card < live_n { allow_card } else { live_n }
			cutoff := if opts.exact_filter_threshold > 0 {
				u64(opts.exact_filter_threshold)
			} else {
				adaptive_exact_cutoff(live_n, opts.ef_search, st.cfg.m)
			}
			if est_allowed <= cutoff {
				use_exact = true
			}
		}
		if use_exact {
			return st.exact_filtered_scan_locked(ctx, qbuf, q_norm, k, allow_ids)
		}
	}
	mut cur_ep := st.entry_slot
	for l := st.max_level; l >= 1; l-- {
		cur_ep = st.greedy_search_layer(qbuf, q_norm, cur_ep, l)!
	}
	check_ctx(ctx)!
	cands_cap := if opts.ef_search < st.live_count { opts.ef_search } else { st.live_count }
	mut cands := []SlotCand{cap: if cands_cap > 0 { cands_cap } else { 1 }}
	unsafe {
		cands.flags.set(.noslices)
	}
	defer {
		unsafe { cands.free() }
	}
	mut scratch := st.take_visited()
	defer {
		st.put_visited(scratch)
	}
	mut visited := st.search_layer(qbuf, q_norm, cur_ep, opts.ef_search, 0, true, check_filter,
		allow_ids, -1, mut scratch, mut cands)!
	// If selective filter yielded fewer than k allowed live hits, scan unvisited allowed IDs.
	if check_filter && cands.len < k {
		fb_k := if k < st.live_count { k } else { st.live_count }
		max_cmp := if st.cfg.tie_break == .id_asc { cmp_slot_max_asc } else { cmp_slot_max_desc }
		mut fallback_heap := tree.new_heap[SlotCand](tree.HeapConfig{
			initial_cap: fb_k
			max_cap:     fb_k
		}, max_cmp)!
		defer {
			fallback_heap.destroy()
		}
		for c in cands {
			if fallback_heap.len() < fb_k {
				fallback_heap.push(c)!
			}
		}
		vgen := scratch.gen
		mut checked := 0
		if allow_ids.cardinality() <= u64(st.total_slots) {
			mut it := allow_ids.iter()
			for {
				aid := it.next() or { break }
				checked++
				if (checked & 255) == 0 {
					check_ctx(ctx)!
				}
				if aid == 0 {
					continue
				}
				if slot := st.id_to_slot.get(u64(aid)) {
					if scratch.marks[slot] == vgen || st.slot_tombstones.contains(u32(slot)) {
						continue
					}
					scratch.marks[slot] = vgen
					d := st.slot_dist_q(qbuf, q_norm, slot)!
					visited++
					sc := SlotCand{
						slot: slot
						dist: d
						id:   VectorId(aid)
					}
					if fallback_heap.len() < fb_k {
						fallback_heap.push(sc)!
					} else if w := fallback_heap.peek() {
						cmp_v := if st.cfg.tie_break == .id_asc {
							cmp_slot_min_asc(sc, w)
						} else {
							cmp_slot_min_desc(sc, w)
						}
						if cmp_v < 0 {
							_ = fallback_heap.replace_top(sc)!
						}
					}
				}
			}
		} else {
			for slot in 0 .. st.total_slots {
				if (slot & 255) == 255 {
					check_ctx(ctx)!
				}
				if scratch.marks[slot] == vgen || st.slot_tombstones.contains(u32(slot)) {
					continue
				}
				vid := st.slot_ids[slot]
				if !allow_ids.contains(u32(vid)) {
					continue
				}
				scratch.marks[slot] = vgen
				d := st.slot_dist_q(qbuf, q_norm, slot)!
				visited++
				sc := SlotCand{
					slot: slot
					dist: d
					id:   vid
				}
				if fallback_heap.len() < fb_k {
					fallback_heap.push(sc)!
				} else if w := fallback_heap.peek() {
					cmp_v := if st.cfg.tie_break == .id_asc {
						cmp_slot_min_asc(sc, w)
					} else {
						cmp_slot_min_desc(sc, w)
					}
					if cmp_v < 0 {
						_ = fallback_heap.replace_top(sc)!
					}
				}
			}
		}
		fn_n := fallback_heap.len()
		mut out := []Neighbor{len: fn_n, cap: fn_n}
		defer {
			unsafe { out.free() }
		}
		for i := fn_n - 1; i >= 0; i-- {
			if popped := fallback_heap.pop() {
				out[i] = Neighbor{
					id:       popped.id
					distance: popped.dist
				}
			}
		}
		sort_neighbors_asc(mut out, st.cfg.tie_break)
		return new_search_result_with_plan(out, visited, .hnsw_with_fallback)
	}

	out_n := if cands.len < k { cands.len } else { k }
	mut out := []Neighbor{len: out_n, cap: out_n}
	defer {
		unsafe { out.free() }
	}
	for i in 0 .. out_n {
		out[i] = Neighbor{
			id:       cands[i].id
			distance: cands[i].dist
		}
	}
	return new_search_result_with_plan(out, visited, .hnsw_graph)
}

// nearest performs approximate top-k HNSW search requiring opts.ef_search >= k.
pub fn (idx &HnswIndex) nearest(ctx &bctx.Context, query []f64, k int, opts HnswSearchOptions) !SearchResult {
	return idx.nearest_impl(ctx, query, k, unsafe { nil }, false, opts)
}

// nearest_filtered performs filtered approximate top-k HNSW search strictly restricted to allow_ids.
pub fn (idx &HnswIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap, opts HnswSearchOptions) !SearchResult {
	return idx.nearest_impl(ctx, query, k, allow_ids, true, opts)
}

// close marks the shared HNSW index state closed across all cloned handles; idempotent.
pub fn (mut idx HnswIndex) close() ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'hnsw index is uninitialized')
	}
	mut st := idx.state
	st.mtx.lock()
	st.closed = true
	st.mtx.unlock()
}

// destroy releases this handle's reference and underlying state on final release.
pub fn (mut idx HnswIndex) destroy() {
	if !idx.initialized || idx.state == unsafe { nil } {
		return
	}
	mut st := idx.state
	idx.initialized = false
	idx.state = unsafe { nil }
	rem := stdatomic.sub_i64(&st.refs, 1)
	if rem != 0 {
		return
	}
	free_hnsw_state(mut st)
}
