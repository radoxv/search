// Metric-space BK-Tree index strictly requiring a true metric satisfying the triangle
// inequality (.levenshtein). Non-metric distances such as Optimal String Alignment
// (.damerau_osa) are rejected fail-closed with err_unsupported_metric.
module fuzzy

import base.context as bctx
import base.errors
import codec.text as ctext
import kernels.edit
import sync
import sync.stdatomic

// DistanceMetric declares the edit metric for metric-space indexes such as BkTreeIndex.
// Zero value .unset and non-metric .damerau_osa fail closed.
pub enum DistanceMetric {
	unset
	levenshtein
	damerau_osa
}

// BkTreeConfig configures a fuzzy.BkTreeIndex. Zero value and non-metric distances fail closed.
pub struct BkTreeConfig {
pub:
	base   IndexConfig
	metric DistanceMetric
}

// validate checks base IndexConfig and enforces a true metric satisfying triangle inequality.
// Rejects .unset with err_invalid_config and .damerau_osa with err_unsupported_metric.
pub fn (c BkTreeConfig) validate() ! {
	c.base.validate()!
	if c.metric == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'bk-tree distance metric is unset')
	}
	if c.metric == .damerau_osa {
		return errors.new_literal(err_unsupported_metric, .unsupported, 'damerau_osa violates triangle inequality and is rejected by bk-tree')
	}
}

struct BkNode {
mut:
	slot_idx     int
	dup_head     int
	first_child  int
	next_sibling int
	edge_dist    int
	min_sub_len  int
	max_sub_len  int
	live         bool
}

struct BkTreeData {
mut:
	metric        DistanceMetric
	nodes         []BkNode
	slot_node     []int
	dup_next      []int
	root          int
	dead_nodes    int
	cluster_epoch u64
}

struct BkTreeState {
mut:
	base FuzzyState
	bk   BkTreeData
}

fn init_bktree_data(metric DistanceMetric) BkTreeData {
	mut nodes := []BkNode{cap: 16}
	mut slot_node := []int{}
	mut dup_next := []int{}
	unsafe {
		nodes.flags.set(.noslices)
		slot_node.flags.set(.noslices)
		dup_next.flags.set(.noslices)
	}
	return BkTreeData{
		metric:        metric
		nodes:         nodes
		slot_node:     slot_node
		dup_next:      dup_next
		root:          -1
		dead_nodes:    0
		cluster_epoch: 0
	}
}

fn free_bktree_data(mut bk BkTreeData) {
	unsafe {
		if bk.nodes.cap > 0 {
			bk.nodes.free()
		}
		if bk.slot_node.cap > 0 {
			bk.slot_node.free()
		}
		if bk.dup_next.cap > 0 {
			bk.dup_next.free()
		}
	}
	bk.nodes = []BkNode{}
	bk.slot_node = []int{}
	bk.dup_next = []int{}
	bk.root = -1
}

fn (bk &BkTreeData) footprint_bytes() u64 {
	return u64(bk.nodes.len) * u64(64)
}

fn (mut bk BkTreeData) ensure_slot_arrays(slot_idx int) {
	for bk.slot_node.len <= slot_idx {
		bk.slot_node << -1
		bk.dup_next << -1
	}
}

fn exact_slot_pair_distance(d &FuzzyData, slot_a int, slot_b int, mut scratch []int) !int {
	sa := d.slots[slot_a]
	sb := d.slots[slot_b]
	if d.unit == .bytes {
		a := borrowed_u8_view(d.term_buf, sa.byte_off, sa.byte_len)
		b := borrowed_u8_view(d.term_buf, sb.byte_off, sb.byte_len)
		if a.len <= edit.myers_max_pattern_len {
			return edit.myers_distance_u8(a, b) or { return map_edit_err(err) }
		}
		if b.len <= edit.myers_max_pattern_len {
			return edit.myers_distance_u8(b, a) or { return map_edit_err(err) }
		}
		need := edit.distance_scratch_len(a.len, b.len) or { return map_edit_err(err) }
		if scratch.len < need {
			unsafe {
				if scratch.cap > 0 {
					scratch.free()
				}
			}
			scratch = []int{len: need, cap: need}
		}
		return edit.distance_u8_into(mut scratch, a, b) or { return map_edit_err(err) }
	}
	a32 := borrowed_u32_view(d.sym_buf, sa.sym_off, sa.unit_len)
	b32 := borrowed_u32_view(d.sym_buf, sb.sym_off, sb.unit_len)
	if a32.len <= edit.myers_max_pattern_len {
		return edit.myers_distance_u32(a32, b32) or { return map_edit_err(err) }
	}
	if b32.len <= edit.myers_max_pattern_len {
		return edit.myers_distance_u32(b32, a32) or { return map_edit_err(err) }
	}
	need := edit.distance_scratch_len(a32.len, b32.len) or { return map_edit_err(err) }
	if scratch.len < need {
		unsafe {
			if scratch.cap > 0 {
				scratch.free()
			}
		}
		scratch = []int{len: need, cap: need}
	}
	return edit.distance_u32_into(mut scratch, a32, b32) or { return map_edit_err(err) }
}

fn (mut bk BkTreeData) insert_slot_locked(d &FuzzyData, slot_idx int, mut scratch []int) ! {
	bk.ensure_slot_arrays(slot_idx)
	ulen := d.slots[slot_idx].unit_len
	if bk.root < 0 {
		n_idx := bk.nodes.len
		bk.nodes << BkNode{
			slot_idx:     slot_idx
			dup_head:     slot_idx
			first_child:  -1
			next_sibling: -1
			edge_dist:    0
			min_sub_len:  ulen
			max_sub_len:  ulen
			live:         true
		}
		bk.root = n_idx
		bk.slot_node[slot_idx] = n_idx
		bk.dup_next[slot_idx] = -1
		return
	}
	mut cur := bk.root
	for {
		if ulen < bk.nodes[cur].min_sub_len {
			bk.nodes[cur].min_sub_len = ulen
		}
		if ulen > bk.nodes[cur].max_sub_len {
			bk.nodes[cur].max_sub_len = ulen
		}
		rep_slot := bk.nodes[cur].slot_idx
		dist := exact_slot_pair_distance(d, slot_idx, rep_slot, mut scratch)!
		if dist == 0 {
			// Exact same symbol sequence: attach to dup chain of cur.
			bk.dup_next[slot_idx] = bk.nodes[cur].dup_head
			bk.nodes[cur].dup_head = slot_idx
			bk.slot_node[slot_idx] = cur
			if !bk.nodes[cur].live {
				bk.nodes[cur].live = true
				bk.nodes[cur].slot_idx = slot_idx
				if bk.dead_nodes > 0 {
					bk.dead_nodes--
				}
			}
			return
		}
		mut child := bk.nodes[cur].first_child
		mut found := -1
		for child >= 0 {
			if bk.nodes[child].edge_dist == dist {
				found = child
				break
			}
			child = bk.nodes[child].next_sibling
		}
		if found >= 0 {
			cur = found
			continue
		}
		n_idx := bk.nodes.len
		bk.nodes << BkNode{
			slot_idx:     slot_idx
			dup_head:     slot_idx
			first_child:  -1
			next_sibling: bk.nodes[cur].first_child
			edge_dist:    dist
			min_sub_len:  ulen
			max_sub_len:  ulen
			live:         true
		}
		bk.nodes[cur].first_child = n_idx
		bk.slot_node[slot_idx] = n_idx
		bk.dup_next[slot_idx] = -1
		return
	}
}

fn (mut bk BkTreeData) remove_slot_locked(slot_idx int) {
	if slot_idx < 0 || slot_idx >= bk.slot_node.len {
		return
	}
	n_idx := bk.slot_node[slot_idx]
	if n_idx < 0 {
		return
	}
	// Unlink slot_idx from node's dup_head chain.
	mut prev := -1
	mut cur := bk.nodes[n_idx].dup_head
	for cur >= 0 {
		if cur == slot_idx {
			if prev < 0 {
				bk.nodes[n_idx].dup_head = bk.dup_next[cur]
			} else {
				bk.dup_next[prev] = bk.dup_next[cur]
			}
			break
		}
		prev = cur
		cur = bk.dup_next[cur]
	}
	bk.slot_node[slot_idx] = -1
	bk.dup_next[slot_idx] = -1
	if bk.nodes[n_idx].dup_head < 0 {
		if bk.nodes[n_idx].live {
			bk.nodes[n_idx].live = false
			bk.dead_nodes++
		}
	} else if bk.nodes[n_idx].slot_idx == slot_idx {
		// Promote next live duplicate as node representative (same exact symbols!).
		bk.nodes[n_idx].slot_idx = bk.nodes[n_idx].dup_head
	}
}

fn (mut bk BkTreeData) rebuild_from_data(d &FuzzyData) ! {
	bk.nodes.clear()
	for i in 0 .. bk.slot_node.len {
		bk.slot_node[i] = -1
		bk.dup_next[i] = -1
	}
	bk.root = -1
	bk.dead_nodes = 0
	mut scratch := []int{}
	defer {
		unsafe {
			if scratch.cap > 0 {
				scratch.free()
			}
		}
	}
	for slot_idx, sl in d.slots {
		if !sl.live {
			continue
		}
		bk.insert_slot_locked(d, slot_idx, mut scratch)!
	}
	bk.cluster_epoch = d.cluster_epoch
}

fn search_bktree_locked(d &FuzzyData, bk &BkTreeData, ctx &bctx.Context, q_bytes []u8, q_syms []u32, opts SearchOptions, rev u64) !SearchResult {
	if d.live_term_count == 0 || bk.root < 0 {
		return SearchResult{
			hits:        []SearchHit{}
			spans:       []HitSpan{}
			term_buf:    []u8{}
			scanned:     0
			evaluated:   0
			final_thr:   opts.max_distance
			rev:         rev
			initialized: true
		}
	}
	q_len := q_syms.len
	use_myers := q_len <= edit.myers_max_pattern_len
	mut myers_u8 := edit.MyersPatternU8{}
	mut myers_u32 := edit.MyersPatternU32{}
	mut scratch := []int{}
	if d.unit == .bytes {
		if use_myers {
			myers_u8 = edit.compile_myers_u8(q_bytes) or { return map_edit_err(err) }
		}
	} else {
		if use_myers {
			myers_u32 = edit.compile_myers_u32(q_syms) or { return map_edit_err(err) }
		}
	}
	defer {
		unsafe {
			if scratch.cap > 0 {
				scratch.free()
			}
		}
	}

	heap_cap := if opts.top_k < d.live_term_count { opts.top_k } else { d.live_term_count }
	mut heap := []HeapEntry{cap: heap_cap}
	mut stack := []int{cap: 128}
	unsafe {
		heap.flags.set(.noslices)
		stack.flags.set(.noslices)
	}
	defer {
		unsafe {
			if heap.cap > 0 {
				heap.free()
			}
			if stack.cap > 0 {
				stack.free()
			}
		}
	}

	stack << bk.root
	max_possible := if q_len > d.max_term_units { q_len } else { d.max_term_units }
	mut thresh := if opts.max_distance > max_possible { max_possible } else { opts.max_distance }
	mut visited := 0
	mut evaluated := 0
	// Fallback to contiguous linear Myers64/Ukkonen scan when BK-tree visit ratio degenerates
	// (especially for k >= 2 on natural-language lexicons where [d-k..d+k] spans most children).
	fallback_limit := if d.live_term_count >= 1024 {
		d.live_term_count / 12
	} else {
		d.live_term_count + 1
	}

	for stack.len > 0 {
		if visited >= fallback_limit
			|| (d.live_term_count >= 2048 && thresh >= 2 && visited >= 192) {
			if d.unit == .bytes {
				return scan_bytes_locked(d, ctx, q_bytes, opts, rev)
			}
			return scan_u32_locked(d, ctx, q_syms, opts, rev)
		}
		n_idx := stack[stack.len - 1]
		_ = stack.pop()
		visited++
		if (visited & 255) == 0 {
			check_ctx(ctx)!
		}
		node := bk.nodes[n_idx]
		if !node.live {
			continue
		}
		// Subtree length lower bound (overflow-safe i64): prune if no term in subtree fits [q_len-thresh, q_len+thresh].
		if i64(q_len) + i64(thresh) < i64(node.min_sub_len)
			|| i64(q_len) - i64(thresh) > i64(node.max_sub_len) {
			continue
		}
		sl := d.slots[node.slot_idx]
		evaluated++
		mut dist := 0
		if d.unit == .bytes {
			cand := borrowed_u8_view(d.term_buf, sl.byte_off, sl.byte_len)
			if use_myers {
				dist = myers_u8.distance(cand) or { return map_edit_err(err) }
			} else {
				need := edit.distance_scratch_len(q_bytes.len, cand.len) or {
					return map_edit_err(err)
				}
				if scratch.len < need {
					unsafe {
						if scratch.cap > 0 {
							scratch.free()
						}
					}
					scratch = []int{len: need, cap: need}
				}
				dist = edit.distance_u8_into(mut scratch, q_bytes, cand) or {
					return map_edit_err(err)
				}
			}
		} else {
			cand := borrowed_u32_view(d.sym_buf, sl.sym_off, sl.unit_len)
			if use_myers {
				dist = myers_u32.distance(cand) or { return map_edit_err(err) }
			} else {
				need := edit.distance_scratch_len(q_syms.len, cand.len) or {
					return map_edit_err(err)
				}
				if scratch.len < need {
					unsafe {
						if scratch.cap > 0 {
							scratch.free()
						}
					}
					scratch = []int{len: need, cap: need}
				}
				dist = edit.distance_u32_into(mut scratch, q_syms, cand) or {
					return map_edit_err(err)
				}
			}
		}

		if dist <= thresh {
			mut cur_sl := node.dup_head
			for cur_sl >= 0 {
				dsl := d.slots[cur_sl]
				if dsl.live {
					if heap.len < opts.top_k {
						heap_insert_topk(mut heap, opts.top_k, HeapEntry{
							term_id:  dsl.id
							distance: dist
							slot_idx: cur_sl
						}, d.tie_break)
						if heap.len == opts.top_k {
							thresh = heap[0].distance
						}
					} else {
						worst := heap[0]
						if dist < worst.distance || (dist == worst.distance
							&& id_beats(dsl.id, worst.term_id, d.tie_break)) {
							heap_insert_topk(mut heap, opts.top_k, HeapEntry{
								term_id:  dsl.id
								distance: dist
								slot_idx: cur_sl
							}, d.tie_break)
							thresh = heap[0].distance
						}
					}
				}
				cur_sl = bk.dup_next[cur_sl]
			}
		}

		// Triangle inequality pruning (overflow-safe i64): descend edges with edge_dist in [dist - thresh, dist + thresh].
		lo := i64(dist) - i64(thresh)
		hi := i64(dist) + i64(thresh)
		mut child := node.first_child
		for child >= 0 {
			ed := i64(bk.nodes[child].edge_dist)
			if ed >= lo && ed <= hi {
				stack << child
			}
			child = bk.nodes[child].next_sibling
		}
	}

	return build_search_result(d, mut heap, visited, evaluated, thresh, rev)
}

// BkTreeIndex is a thread-safe, ref-counted metric-space BK-Tree index supporting true
// metrics (.levenshtein) and rejecting non-metric distances (.damerau_osa) fail-closed.
pub struct BkTreeIndex {
mut:
	state       &BkTreeState = unsafe { nil }
	initialized bool
}

// new_bktree_index validates cfg (rejecting .damerau_osa with err_unsupported_metric)
// and constructs an empty fuzzy.BkTreeIndex.
pub fn new_bktree_index(cfg BkTreeConfig) !BkTreeIndex {
	cfg.validate()!
	data := init_fuzzy_data(cfg.base)!
	az_fp := data.az.fingerprint()
	mtx := sync.new_mutex()
	st := &BkTreeState{
		base: FuzzyState{
			mtx:    mtx
			refs:   1
			closed: false
			rev:    1
			az_fp:  az_fp
			data:   data
		}
		bk:   init_bktree_data(cfg.metric)
	}
	return BkTreeIndex{
		state:       st
		initialized: true
	}
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (idx &BkTreeIndex) clone_handle() !BkTreeIndex {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'bk-tree index is uninitialized')
	}
	mut st := idx.state
	st.base.mtx.lock()
	if st.base.closed {
		st.base.mtx.unlock()
		return errors.new_literal(err_closed, .closed, 'bk-tree index is closed')
	}
	_ = stdatomic.add_i64(&st.base.refs, 1)
	st.base.mtx.unlock()
	return BkTreeIndex{
		state:       st
		initialized: true
	}
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &BkTreeIndex) is_valid() bool {
	return idx.initialized && idx.state != unsafe { nil }
}

// metric returns the configured DistanceMetric (.unset if uninitialized).
pub fn (idx &BkTreeIndex) metric() DistanceMetric {
	if !idx.initialized || idx.state == unsafe { nil } {
		return .unset
	}
	return idx.state.bk.metric
}

fn (mut st BkTreeState) add_or_upsert_locked(term_id TermId, raw_term string, is_upsert bool) ! {
	est_extra := u64(64)
	existed := st.base.data.id_map.contains(u64(term_id))
	old_slot := if existed { st.base.data.id_map.get(u64(term_id)) or { -1 } } else { -1 }

	slot_idx := add_or_upsert_slot_locked(mut st.base, term_id, raw_term, is_upsert, est_extra) or {
		if st.bk.cluster_epoch != st.base.data.cluster_epoch {
			st.bk.rebuild_from_data(&st.base.data) or { errors.destroy_error(err) }
			sync_aux_bytes_locked(mut st.base.data, st.bk.footprint_bytes()) or {
				errors.destroy_error(err)
			}
		}
		return err
	}

	if st.bk.cluster_epoch != st.base.data.cluster_epoch || old_slot >= 0 {
		// On upsert or cluster epoch change, rebuild to preserve exact BK-tree routing invariants.
		st.bk.rebuild_from_data(&st.base.data)!
	} else {
		mut scratch := []int{}
		defer {
			unsafe {
				if scratch.cap > 0 {
					scratch.free()
				}
			}
		}
		st.bk.insert_slot_locked(&st.base.data, slot_idx, mut scratch)!
	}
	sync_aux_bytes_locked(mut st.base.data, st.bk.footprint_bytes())!
}

// add strictly inserts (term_id, raw_term), failing atomically on duplicate term_id.
pub fn (mut idx BkTreeIndex) add(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'bk-tree index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	st.add_or_upsert_locked(term_id, raw_term, false)!
}

// upsert inserts or atomically replaces term_id, preserving previous state on error.
pub fn (mut idx BkTreeIndex) upsert(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'bk-tree index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	st.add_or_upsert_locked(term_id, raw_term, true)!
}

// remove deletes term_id from the BK-tree, returning RemoveResult{ removed: true } if present.
pub fn (mut idx BkTreeIndex) remove(term_id TermId) !RemoveResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'bk-tree index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	removed_slot := remove_slot_locked(mut st.base, term_id)!
	if removed_slot < 0 {
		return RemoveResult{
			removed: false
		}
	}
	st.bk.remove_slot_locked(removed_slot)
	if st.base.data.live_term_count == 0 || st.bk.dead_nodes > 0
		|| st.bk.cluster_epoch != st.base.data.cluster_epoch {
		st.bk.rebuild_from_data(&st.base.data)!
	}
	sync_aux_bytes_locked(mut st.base.data, st.bk.footprint_bytes())!
	return RemoveResult{
		removed: true
	}
}

// contains reports whether term_id is currently indexed.
pub fn (idx &BkTreeIndex) contains(term_id TermId) bool {
	if !idx.initialized || idx.state == unsafe { nil } || term_id == 0 {
		return false
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	return st.base.data.id_map.contains(u64(term_id))
}

// term_count returns the number of live indexed terms.
pub fn (idx &BkTreeIndex) term_count() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	return st.base.data.live_term_count
}

// stats returns descriptive index counts, unit kind, revision, and memory usage.
pub fn (idx &BkTreeIndex) stats() IndexStats {
	if !idx.initialized || idx.state == unsafe { nil } {
		return IndexStats{}
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	d := &st.base.data
	return IndexStats{
		term_count:         d.live_term_count
		unit_kind:          d.unit
		unicode_profile:    d.profile
		revision:           st.base.rev
		memory_used_bytes:  d.budget.used()
		memory_limit_bytes: d.memory_budget_bytes
	}
}

// search executes exact top-k fuzzy retrieval via triangle-inequality BK-Tree traversal.
pub fn (idx &BkTreeIndex) search(ctx &bctx.Context, raw_query string, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'bk-tree index is uninitialized')
	}
	opts.validate()!
	check_ctx(ctx)!
	_ = ctext.view(raw_query) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 in fuzzy query')
	}
	if raw_query == '' {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy query must not be empty')
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	if st.base.closed {
		return errors.new_literal(err_closed, .closed, 'bk-tree index is closed')
	}
	d := &st.base.data
	mut ts := d.az.analyze(raw_query) or { return map_analyzer_err(err) }
	defer {
		ts.destroy()
	}
	if ts.len() == 0 {
		return SearchResult{
			hits:        []SearchHit{}
			spans:       []HitSpan{}
			term_buf:    []u8{}
			scanned:     0
			evaluated:   0
			final_thr:   opts.max_distance
			rev:         st.base.rev
			initialized: true
		}
	}
	if ts.len() > 1 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy query must analyze to a single token')
	}
	q_bytes := ts.term_bytes(0) or { return map_analyzer_err(err) }
	if q_bytes.len == 0 {
		return SearchResult{
			hits:        []SearchHit{}
			spans:       []HitSpan{}
			term_buf:    []u8{}
			scanned:     0
			evaluated:   0
			final_thr:   opts.max_distance
			rev:         st.base.rev
			initialized: true
		}
	}
	mut q_syms := []u32{cap: q_bytes.len}
	unsafe { q_syms.flags.set(.noslices) }
	defer {
		unsafe { q_syms.free() }
	}
	match d.unit {
		.bytes {
			for b in q_bytes {
				q_syms << u32(b)
			}
		}
		.codepoints {
			encode_query_codepoints(q_bytes, mut q_syms)!
		}
		.graphemes {
			encode_query_graphemes(d, q_bytes, mut q_syms)!
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'fuzzy unit kind is unset')
		}
	}
	return search_bktree_locked(d, &st.bk, ctx, q_bytes, q_syms, opts, st.base.rev)
}

// close marks the shared index state closed across all cloned handles; idempotent.
pub fn (mut idx BkTreeIndex) close() ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'bk-tree index is uninitialized')
	}
	mut st := idx.state
	st.base.mtx.lock()
	st.base.closed = true
	st.base.mtx.unlock()
}

// destroy releases this handle's reference and underlying state on final release.
pub fn (mut idx BkTreeIndex) destroy() {
	if !idx.initialized || idx.state == unsafe { nil } {
		return
	}
	mut st := idx.state
	idx.state = unsafe { nil }
	idx.initialized = false
	rem := stdatomic.sub_i64(&st.base.refs, 1)
	if rem != 0 {
		return
	}
	free_bktree_data(mut st.bk)
	free_fuzzy_data(mut st.base.data)
	st.base.mtx.destroy()
	unsafe {
		free(st.base.mtx)
		free(st)
	}
}
