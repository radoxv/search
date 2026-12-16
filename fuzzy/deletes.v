// SymSpell prefix-bounded deletion-hash index with exact kernels.edit verification.
// Materializes only 0..max_edit_distance deletion hashes of the prefix [0..min(len, prefix_length)]
// (strictly bounded RAM, zero stored deletion strings) while preserving 100% recall vs brute-force DP.
module fuzzy

import base.context as bctx
import base.errors
import codec.text as ctext
import collections.hash
import kernels.edit
import sync
import sync.stdatomic

// Valid edit-distance and prefix-length bounds for DeleteIndex (SymSpell).
pub const delete_max_edit_distance = 2
pub const delete_max_prefix_length = 16

// DeleteConfig configures a fuzzy.DeleteIndex (SymSpell). Zero value fails closed.
pub struct DeleteConfig {
pub:
	base              IndexConfig
	max_edit_distance int
	prefix_length     int
}

// validate checks base IndexConfig, 1 <= max_edit_distance <= 2, and 1 <= prefix_length <= 16.
pub fn (c DeleteConfig) validate() ! {
	c.base.validate()!
	if c.max_edit_distance < 1 || c.max_edit_distance > delete_max_edit_distance {
		return errors.new_literal(err_invalid_config, .invalid_input, 'delete index max_edit_distance must be in 1..2')
	}
	if c.prefix_length < 1 || c.prefix_length > delete_max_prefix_length {
		return errors.new_literal(err_invalid_config, .invalid_input, 'delete index prefix_length must be in 1..16')
	}
}

struct DeleteList {
mut:
	slots []int
}

struct DeleteData {
mut:
	max_edit_distance int
	prefix_length     int
	del_map           hash.HashMap[u64, int]
	del_max_cap       int
	lists             []DeleteList
	free_lists        []int
	live_lists        u64
	cand_marks        []u32
	cand_gen          u32
	total_posts       u64
	cluster_epoch     u64
}

struct DeleteState {
mut:
	base FuzzyState
	del  DeleteData
}

fn max_deletes_per_term(prefix_len int, max_d int) int {
	mut total := 1 + prefix_len
	if max_d >= 2 && prefix_len >= 2 {
		total += (prefix_len * (prefix_len - 1)) / 2
	}
	return total
}

fn init_delete_data(cfg DeleteConfig) !DeleteData {
	per_term := u64(max_deletes_per_term(cfg.prefix_length, cfg.max_edit_distance))
	cap_limit := u64(8388608)
	need_keys := if u64(cfg.base.max_terms) > cap_limit / per_term {
		cap_limit
	} else {
		prod := u64(cfg.base.max_terms) * per_term
		if prod > cap_limit / u64(2) { cap_limit } else { prod * u64(2) }
	}
	max_pow2 := next_pow2_at_least_4_u64(need_keys, cap_limit)
	init_pow2 := if max_pow2 < 64 { max_pow2 } else { 64 }
	mut del_map := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  init_pow2
		max_cap:      max_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         cfg.base.hash_seed
	}, hash.hash_u64_key, hash.eq_u64) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize delete map')
	}
	mut lists := []DeleteList{cap: 16}
	mut free_lists := []int{}
	mut cand_marks := []u32{}
	unsafe {
		lists.flags.set(.noslices)
		free_lists.flags.set(.noslices)
		cand_marks.flags.set(.noslices)
	}
	return DeleteData{
		max_edit_distance: cfg.max_edit_distance
		prefix_length:     cfg.prefix_length
		del_map:           del_map
		del_max_cap:       max_pow2
		lists:             lists
		free_lists:        free_lists
		live_lists:        0
		cand_marks:        cand_marks
		cand_gen:          1
		total_posts:       0
		cluster_epoch:     0
	}
}

fn free_delete_data(mut dd DeleteData) {
	for i in 0 .. dd.lists.len {
		unsafe {
			if dd.lists[i].slots.cap > 0 {
				dd.lists[i].slots.free()
			}
		}
	}
	unsafe {
		if dd.lists.cap > 0 {
			dd.lists.free()
		}
		if dd.free_lists.cap > 0 {
			dd.free_lists.free()
		}
		if dd.cand_marks.cap > 0 {
			dd.cand_marks.free()
		}
	}
	dd.del_map.destroy()
	dd.lists = []DeleteList{}
	dd.free_lists = []int{}
	dd.cand_marks = []u32{}
}

fn (dd &DeleteData) footprint_bytes() u64 {
	return dd.total_posts * u64(8) + dd.live_lists * u64(32)
}

fn hash_u32_subseq(hb hash.HashBuilder, syms []u32, plen int, skip1 int, skip2 int) u64 {
	mut buf := [64]u8{}
	mut out_len := 0
	for i in 0 .. plen {
		if i == skip1 || i == skip2 {
			continue
		}
		v := syms[i]
		buf[out_len] = u8(v)
		buf[out_len + 1] = u8(v >> 8)
		buf[out_len + 2] = u8(v >> 16)
		buf[out_len + 3] = u8(v >> 24)
		out_len += 4
	}
	if out_len == 0 {
		// Distinct zero-alloc hash for empty deletion sequence.
		buf[0] = u8(0xff)
		return hb.hash_bytes(unsafe { (&u8(&buf[0])).vbytes(1) })
	}
	view := unsafe { (&u8(&buf[0])).vbytes(out_len) }
	return hb.hash_bytes(view)
}

fn append_unique_u64(mut out []u64, h u64) {
	for existing in out {
		if existing == h {
			return
		}
	}
	out << h
}

// collect_delete_hashes_into fills out with unique 64-bit hashes for all 0..max_d deletions
// of syms[0..min(syms.len, prefix_len)].
fn collect_delete_hashes_into(hb hash.HashBuilder, syms []u32, prefix_len int, max_d int, mut out []u64) {
	out.clear()
	plen := if syms.len < prefix_len { syms.len } else { prefix_len }
	// 0 deletions:
	append_unique_u64(mut out, hash_u32_subseq(hb, syms, plen, -1, -1))
	if max_d >= 1 && plen >= 1 {
		for i in 0 .. plen {
			append_unique_u64(mut out, hash_u32_subseq(hb, syms, plen, i, -1))
		}
	}
	if max_d >= 2 && plen >= 2 {
		for i in 0 .. plen {
			for j := i + 1; j < plen; j++ {
				append_unique_u64(mut out, hash_u32_subseq(hb, syms, plen, i, j))
			}
		}
	}
}

fn (mut dd DeleteData) insert_slot_locked(hb hash.HashBuilder, slot_idx int, syms []u32) ! {
	cap_h := max_deletes_per_term(dd.prefix_length, dd.max_edit_distance)
	mut hashes := []u64{cap: cap_h}
	unsafe { hashes.flags.set(.noslices) }
	defer {
		unsafe { hashes.free() }
	}
	collect_delete_hashes_into(hb, syms, dd.prefix_length, dd.max_edit_distance, mut hashes)
	for h in hashes {
		if l_idx := dd.del_map.get(h) {
			unsafe { dd.lists[l_idx].slots.flags.set(.noslices) }
			dd.lists[l_idx].slots << slot_idx
			dd.total_posts++
		} else {
			mut l_idx := dd.lists.len
			mut reused := false
			if dd.free_lists.len > 0 {
				l_idx = dd.free_lists[dd.free_lists.len - 1]
				reused = true
			}
			dd.del_map.set(h, l_idx) or {
				errors.destroy_error(err)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'delete map capacity exceeded')
			}
			mut slist := []int{cap: 2}
			unsafe { slist.flags.set(.noslices) }
			slist << slot_idx
			if reused {
				_ = dd.free_lists.pop()
				dd.lists[l_idx] = DeleteList{
					slots: slist
				}
			} else {
				dd.lists << DeleteList{
					slots: slist
				}
			}
			dd.live_lists++
			dd.total_posts++
		}
	}
}

fn (mut dd DeleteData) remove_slot_locked(hb hash.HashBuilder, slot_idx int, syms []u32) {
	cap_h := max_deletes_per_term(dd.prefix_length, dd.max_edit_distance)
	mut hashes := []u64{cap: cap_h}
	unsafe { hashes.flags.set(.noslices) }
	defer {
		unsafe { hashes.free() }
	}
	collect_delete_hashes_into(hb, syms, dd.prefix_length, dd.max_edit_distance, mut hashes)
	for h in hashes {
		if l_idx := dd.del_map.get(h) {
			slen := dd.lists[l_idx].slots.len
			for i in 0 .. slen {
				if dd.lists[l_idx].slots[i] == slot_idx {
					last := slen - 1
					if i != last {
						dd.lists[l_idx].slots[i] = dd.lists[l_idx].slots[last]
					}
					_ = dd.lists[l_idx].slots.pop()
					dd.total_posts--
					if dd.lists[l_idx].slots.len == 0 {
						_ = dd.del_map.remove(h)
						unsafe {
							if dd.lists[l_idx].slots.cap > 0 {
								dd.lists[l_idx].slots.free()
							}
						}
						dd.lists[l_idx].slots = []int{}
						dd.free_lists << l_idx
						if dd.live_lists > 0 {
							dd.live_lists--
						}
					}
					break
				}
			}
		}
	}
}

fn (mut dd DeleteData) rebuild_from_data(d &FuzzyData) ! {
	for i in 0 .. dd.lists.len {
		unsafe {
			if dd.lists[i].slots.cap > 0 {
				dd.lists[i].slots.free()
			}
		}
	}
	dd.lists.clear()
	dd.free_lists.clear()
	dd.live_lists = 0
	init_pow2 := if dd.del_max_cap < 64 { dd.del_max_cap } else { 64 }
	fresh := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  init_pow2
		max_cap:      dd.del_max_cap
		max_load_num: 3
		max_load_den: 4
		seed:         d.hash_seed
	}, hash.hash_u64_key, hash.eq_u64) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'failed to rebuild delete map')
	}
	dd.del_map.destroy()
	dd.del_map = fresh
	dd.total_posts = 0

	mut tmp := []u32{cap: 32}
	unsafe { tmp.flags.set(.noslices) }
	defer {
		unsafe { tmp.free() }
	}
	for slot_idx, sl in d.slots {
		if !sl.live {
			continue
		}
		extract_slot_syms_into(d, slot_idx, mut tmp)
		dd.insert_slot_locked(d.hb, slot_idx, tmp)!
	}
	dd.cluster_epoch = d.cluster_epoch
}

fn (mut dd DeleteData) next_gen(slot_len int) u32 {
	if dd.cand_marks.len < slot_len {
		need := slot_len - dd.cand_marks.len
		for _ in 0 .. need {
			dd.cand_marks << u32(0)
		}
	}
	if dd.cand_gen == max_u32 {
		for i in 0 .. dd.cand_marks.len {
			dd.cand_marks[i] = 0
		}
		dd.cand_gen = 1
	} else {
		dd.cand_gen++
	}
	return dd.cand_gen
}

fn search_delete_locked(d &FuzzyData, mut dd DeleteData, ctx &bctx.Context, q_bytes []u8, q_syms []u32, opts SearchOptions, rev u64) !SearchResult {
	if opts.max_distance > dd.max_edit_distance {
		return errors.new_literal(err_invalid_query, .invalid_input, 'query max_distance exceeds delete index max_edit_distance')
	}
	if d.live_term_count == 0 {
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
	k := opts.max_distance
	use_myers := q_len <= edit.myers_max_pattern_len
	mut myers_u8 := edit.MyersPatternU8{}
	mut myers_u32 := edit.MyersPatternU32{}
	mut scratch := []int{}
	if d.unit == .bytes {
		if use_myers {
			myers_u8 = edit.compile_myers_u8(q_bytes) or { return map_edit_err(err) }
		} else if k > 0 {
			s_len := edit.within_scratch_len(q_len, q_len, k) or { return map_edit_err(err) }
			if s_len > 0 {
				scratch = []int{len: s_len, cap: s_len}
			}
		}
	} else {
		if use_myers {
			myers_u32 = edit.compile_myers_u32(q_syms) or { return map_edit_err(err) }
		} else if k > 0 {
			s_len := edit.within_scratch_len(q_len, q_len, k) or { return map_edit_err(err) }
			if s_len > 0 {
				scratch = []int{len: s_len, cap: s_len}
			}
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
	cap_h := max_deletes_per_term(dd.prefix_length, k)
	mut q_hashes := []u64{cap: cap_h}
	unsafe {
		heap.flags.set(.noslices)
		q_hashes.flags.set(.noslices)
	}
	defer {
		unsafe {
			if heap.cap > 0 {
				heap.free()
			}
			if q_hashes.cap > 0 {
				q_hashes.free()
			}
		}
	}

	collect_delete_hashes_into(d.hb, q_syms, dd.prefix_length, k, mut q_hashes)
	gen := dd.next_gen(d.slots.len)

	mut thresh := k
	mut scanned := 0
	mut evaluated := 0
	for h in q_hashes {
		l_idx := dd.del_map.get(h) or { continue }
		slots := dd.lists[l_idx].slots
		for s_idx in slots {
			if dd.cand_marks[s_idx] == gen {
				continue
			}
			dd.cand_marks[s_idx] = gen
			sl := d.slots[s_idx]
			if !sl.live {
				continue
			}
			scanned++
			if (scanned & 255) == 0 {
				check_ctx(ctx)!
			}
			mut cand_thresh := thresh
			if heap.len == opts.top_k {
				worst := heap[0]
				thresh = worst.distance
				if id_beats(sl.id, worst.term_id, d.tie_break) {
					cand_thresh = thresh
				} else {
					cand_thresh = thresh - 1
					if cand_thresh < 0 {
						continue
					}
				}
			}
			if abs_diff_int(q_len, sl.unit_len) > cand_thresh {
				continue
			}
			evaluated++
			out := if d.unit == .bytes {
				eval_slot_exact_bytes(d, q_bytes, use_myers, &myers_u8, mut scratch,
					s_idx, cand_thresh)!
			} else {
				eval_slot_exact_u32(d, q_syms, use_myers, &myers_u32, mut scratch, s_idx,
					cand_thresh)!
			}
			if out.within {
				heap_insert_topk(mut heap, opts.top_k, HeapEntry{
					term_id:  sl.id
					distance: out.distance
					slot_idx: s_idx
				}, d.tie_break)
				if heap.len == opts.top_k {
					thresh = heap[0].distance
				}
			}
		}
	}

	return build_search_result(d, mut heap, scanned, evaluated, thresh, rev)
}

// DeleteIndex is a thread-safe, ref-counted prefix-bounded SymSpell deletion-hash index.
pub struct DeleteIndex {
mut:
	state       &DeleteState = unsafe { nil }
	initialized bool
}

// new_delete_index validates cfg and constructs an empty fuzzy.DeleteIndex.
pub fn new_delete_index(cfg DeleteConfig) !DeleteIndex {
	cfg.validate()!
	mut data := init_fuzzy_data(cfg.base)!
	dd := init_delete_data(cfg) or {
		free_fuzzy_data(mut data)
		return err
	}
	az_fp := data.az.fingerprint()
	mtx := sync.new_mutex()
	st := &DeleteState{
		base: FuzzyState{
			mtx:    mtx
			refs:   1
			closed: false
			rev:    1
			az_fp:  az_fp
			data:   data
		}
		del:  dd
	}
	return DeleteIndex{
		state:       st
		initialized: true
	}
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (idx &DeleteIndex) clone_handle() !DeleteIndex {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'delete index is uninitialized')
	}
	mut st := idx.state
	st.base.mtx.lock()
	if st.base.closed {
		st.base.mtx.unlock()
		return errors.new_literal(err_closed, .closed, 'delete index is closed')
	}
	_ = stdatomic.add_i64(&st.base.refs, 1)
	st.base.mtx.unlock()
	return DeleteIndex{
		state:       st
		initialized: true
	}
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &DeleteIndex) is_valid() bool {
	return idx.initialized && idx.state != unsafe { nil }
}

// max_edit_distance returns the configured SymSpell deletion radius (0 if uninitialized).
pub fn (idx &DeleteIndex) max_edit_distance() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.del.max_edit_distance
}

// prefix_length returns the configured SymSpell prefix length (0 if uninitialized).
pub fn (idx &DeleteIndex) prefix_length() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.del.prefix_length
}

fn (dd &DeleteData) count_reclaimable_keys(hb hash.HashBuilder, syms []u32) (int, int) {
	if syms.len == 0 {
		return 0, 0
	}
	cap_h := max_deletes_per_term(dd.prefix_length, dd.max_edit_distance)
	mut hashes := []u64{cap: cap_h}
	unsafe { hashes.flags.set(.noslices) }
	defer {
		unsafe { hashes.free() }
	}
	collect_delete_hashes_into(hb, syms, dd.prefix_length, dd.max_edit_distance, mut hashes)
	mut reclaim := 0
	for h in hashes {
		if l_idx := dd.del_map.get(h) {
			if dd.lists[l_idx].slots.len == 1 {
				reclaim++
			}
		}
	}
	return reclaim, hashes.len
}

fn (mut st DeleteState) add_or_upsert_locked(term_id TermId, raw_term string, is_upsert bool) ! {
	if st.base.closed {
		return errors.new_literal(err_closed, .closed, 'delete index is closed')
	}
	existed := st.base.data.id_map.contains(u64(term_id))
	if !is_upsert && existed {
		return errors.new_literal(err_duplicate_term, .conflict, 'duplicate term_id in fuzzy index')
	}
	ulen := preview_analyzed_unit_len(&st.base.data, raw_term)!
	eff_p := if ulen < st.del.prefix_length { ulen } else { st.del.prefix_length }
	est_dels := max_deletes_per_term(eff_p, st.del.max_edit_distance)

	old_slot := if existed { st.base.data.id_map.get(u64(term_id)) or { -1 } } else { -1 }
	mut old_syms := []u32{}
	unsafe { old_syms.flags.set(.noslices) }
	defer {
		unsafe {
			if old_syms.cap > 0 {
				old_syms.free()
			}
		}
	}
	mut reclaim_keys := 0
	mut old_posts := 0
	if old_slot >= 0 && st.base.data.slots[old_slot].live {
		extract_slot_syms_into(&st.base.data, old_slot, mut old_syms)
		reclaim_keys, old_posts = st.del.count_reclaimable_keys(st.base.data.hb, old_syms)
	}
	max_entries := (st.del.del_max_cap * 3) / 4
	net_keys := st.del.del_map.len() - reclaim_keys + est_dels
	if net_keys > max_entries {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'delete map capacity exceeded')
	}
	add_aux := u64(est_dels) * u64(40)
	reclaim_aux := u64(reclaim_keys) * u64(32) + u64(old_posts) * u64(8)
	est_extra := if add_aux > reclaim_aux { add_aux - reclaim_aux } else { u64(0) }

	slot_idx := add_or_upsert_slot_locked(mut st.base, term_id, raw_term, is_upsert, est_extra) or {
		if st.del.cluster_epoch != st.base.data.cluster_epoch {
			st.del.rebuild_from_data(&st.base.data) or { errors.destroy_error(err) }
			sync_aux_bytes_locked(mut st.base.data, st.del.footprint_bytes()) or {
				errors.destroy_error(err)
			}
		}
		return err
	}

	if st.del.cluster_epoch != st.base.data.cluster_epoch {
		st.del.rebuild_from_data(&st.base.data)!
	} else {
		if old_slot >= 0 && old_syms.len > 0 {
			st.del.remove_slot_locked(st.base.data.hb, old_slot, old_syms)
		}
		mut new_syms := []u32{cap: st.base.data.slots[slot_idx].unit_len}
		unsafe { new_syms.flags.set(.noslices) }
		extract_slot_syms_into(&st.base.data, slot_idx, mut new_syms)
		st.del.insert_slot_locked(st.base.data.hb, slot_idx, new_syms) or {
			unsafe { new_syms.free() }
			return err
		}
		unsafe { new_syms.free() }
	}
	sync_aux_bytes_locked(mut st.base.data, st.del.footprint_bytes())!
}

// add strictly inserts (term_id, raw_term), failing atomically on duplicate term_id.
pub fn (mut idx DeleteIndex) add(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'delete index is uninitialized')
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
pub fn (mut idx DeleteIndex) upsert(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'delete index is uninitialized')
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

// remove deletes term_id from the deletion index, returning RemoveResult{ removed: true } if present.
pub fn (mut idx DeleteIndex) remove(term_id TermId) !RemoveResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'delete index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	if st.base.closed {
		return errors.new_literal(err_closed, .closed, 'delete index is closed')
	}
	old_slot := st.base.data.id_map.get(u64(term_id)) or {
		return RemoveResult{
			removed: false
		}
	}
	mut old_syms := []u32{}
	unsafe { old_syms.flags.set(.noslices) }
	defer {
		unsafe {
			if old_syms.cap > 0 {
				old_syms.free()
			}
		}
	}
	if st.base.data.slots[old_slot].live {
		extract_slot_syms_into(&st.base.data, old_slot, mut old_syms)
	}
	removed_slot := remove_slot_locked(mut st.base, term_id)!
	if removed_slot < 0 {
		return RemoveResult{
			removed: false
		}
	}
	if st.base.data.live_term_count == 0 || st.del.cluster_epoch != st.base.data.cluster_epoch {
		st.del.rebuild_from_data(&st.base.data) or { errors.destroy_error(err) }
	} else if old_syms.len > 0 {
		st.del.remove_slot_locked(st.base.data.hb, removed_slot, old_syms)
	}
	sync_aux_bytes_locked(mut st.base.data, st.del.footprint_bytes()) or {
		errors.destroy_error(err)
	}
	return RemoveResult{
		removed: true
	}
}

// contains reports whether term_id is currently indexed.
pub fn (idx &DeleteIndex) contains(term_id TermId) bool {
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
pub fn (idx &DeleteIndex) term_count() int {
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
pub fn (idx &DeleteIndex) stats() IndexStats {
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

// search executes exact top-k fuzzy retrieval via SymSpell deletion-hash lookup + exact verification.
pub fn (idx &DeleteIndex) search(ctx &bctx.Context, raw_query string, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'delete index is uninitialized')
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
		return errors.new_literal(err_closed, .closed, 'delete index is closed')
	}
	if opts.max_distance > st.del.max_edit_distance {
		return errors.new_literal(err_invalid_query, .invalid_input, 'query max_distance exceeds delete index max_edit_distance')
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
	return search_delete_locked(d, mut st.del, ctx, q_bytes, q_syms, opts, st.base.rev)
}

// close marks the shared index state closed across all cloned handles; idempotent.
pub fn (mut idx DeleteIndex) close() ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'delete index is uninitialized')
	}
	mut st := idx.state
	st.base.mtx.lock()
	st.base.closed = true
	st.base.mtx.unlock()
}

// destroy releases this handle's reference and underlying state on final release.
pub fn (mut idx DeleteIndex) destroy() {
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
	free_delete_data(mut st.del)
	free_fuzzy_data(mut st.base.data)
	st.base.mtx.destroy()
	unsafe {
		free(st.base.mtx)
		free(st)
	}
}
