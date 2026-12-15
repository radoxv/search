// Dynamic-threshold top-k fuzzy scan over FuzzyData backed by kernels.edit
// (Myers 64-bit bit-vectors for patterns <= 64 units; Ukkonen banded DP fallback > 64).
module fuzzy

import base.context as bctx
import base.errors
import codec.text as ctext
import kernels.edit

struct HeapEntry {
	term_id  TermId
	distance int
	slot_idx int
}

@[inline]
fn abs_diff_int(a int, b int) int {
	return if a >= b { a - b } else { b - a }
}

@[inline]
fn id_beats(cand TermId, worst TermId, tie TieBreakPolicy) bool {
	return if tie == .term_id_asc { cand < worst } else { cand > worst }
}

// heap_entry_worse returns true iff a ranks strictly worse than b (max-heap puts worst at [0]).
@[inline]
fn heap_entry_worse(a HeapEntry, b HeapEntry, tie TieBreakPolicy) bool {
	if a.distance != b.distance {
		return a.distance > b.distance
	}
	if tie == .term_id_asc {
		return a.term_id > b.term_id
	}
	return a.term_id < b.term_id
}

fn heap_sift_up(mut heap []HeapEntry, start_idx int, tie TieBreakPolicy) {
	mut idx := start_idx
	for idx > 0 {
		parent := (idx - 1) / 2
		if heap_entry_worse(heap[idx], heap[parent], tie) {
			tmp := heap[idx]
			heap[idx] = heap[parent]
			heap[parent] = tmp
			idx = parent
		} else {
			break
		}
	}
}

fn heap_sift_down(mut heap []HeapEntry, start_idx int, n int, tie TieBreakPolicy) {
	mut idx := start_idx
	for {
		left := idx * 2 + 1
		if left >= n {
			break
		}
		mut worst_child := left
		right := left + 1
		if right < n && heap_entry_worse(heap[right], heap[left], tie) {
			worst_child = right
		}
		if heap_entry_worse(heap[worst_child], heap[idx], tie) {
			tmp := heap[idx]
			heap[idx] = heap[worst_child]
			heap[worst_child] = tmp
			idx = worst_child
		} else {
			break
		}
	}
}

fn heap_insert_topk(mut heap []HeapEntry, top_k int, entry HeapEntry, tie TieBreakPolicy) {
	if heap.len < top_k {
		heap << entry
		heap_sift_up(mut heap, heap.len - 1, tie)
	} else {
		heap[0] = entry
		heap_sift_down(mut heap, 0, heap.len, tie)
	}
}

@[inline]
fn borrowed_u8_view(buf []u8, off int, n int) []u8 {
	if n <= 0 {
		return []u8{}
	}
	return unsafe { (&u8(buf.data) + off).vbytes(n) }
}

@[inline]
fn borrowed_u32_view(buf []u32, off int, n int) []u32 {
	if n <= 0 {
		return []u32{}
	}
	return unsafe {
		array{
			data:         voidptr(&u32(buf.data) + off)
			len:          n
			cap:          n
			element_size: int(sizeof(u32))
		}
	}
}

fn encode_query_codepoints(q_bytes []u8, mut q_syms []u32) ! {
	tv := ctext.view_bytes(q_bytes) or { return map_text_err(err) }
	mut it := tv.codepoints()
	for {
		sp := it.next() or { break }
		q_syms << sp.cp
	}
}

fn encode_query_graphemes(d &FuzzyData, q_bytes []u8, mut q_syms []u32) ! {
	tv := ctext.view_bytes(q_bytes) or { return map_text_err(err) }
	mut it := tv.graphemes_with_profile(d.profile) or { return map_text_err(err) }
	mut unseen := []SpanPair{cap: 16}
	unsafe { unseen.flags.set(.noslices) }
	for {
		g := it.next() or { break }
		g_slice := borrowed_u8_view(q_bytes, g.start, g.end - g.start)
		cid := d.find_cluster_id(g_slice)
		if cid != 0 {
			q_syms << cid
		} else {
			mut found_u := -1
			for ui, sp in unseen {
				if bytes_equal_u8(borrowed_u8_view(q_bytes, sp.start, sp.end - sp.start),
					g_slice)
				{
					found_u = ui
					break
				}
			}
			if found_u >= 0 {
				q_syms << (u32(0x80000000) | u32(found_u))
			} else {
				ui := unseen.len
				unseen << SpanPair{
					start: g.start
					end:   g.end
				}
				q_syms << (u32(0x80000000) | u32(ui))
			}
		}
	}
	unsafe { unseen.free() }
}

fn map_edit_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == edit.err_overflow {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'edit distance buffer overflow')
	}
	return errors.new_literal(err_invalid_query, .invalid_input, 'edit distance evaluation error')
}

fn build_search_result(d &FuzzyData, mut heap []HeapEntry, scanned int, evaluated int, final_thr int, rev u64) SearchResult {
	k := heap.len
	if k == 0 {
		return SearchResult{
			hits:        []SearchHit{}
			spans:       []HitSpan{}
			term_buf:    []u8{}
			scanned:     scanned
			evaluated:   evaluated
			final_thr:   final_thr
			rev:         rev
			initialized: true
		}
	}
	// Extract sorted best-first by popping worst elements into slots k-1..0.
	mut ordered := []HeapEntry{len: k, cap: k}
	defer {
		unsafe { ordered.free() }
	}
	mut rem := k
	for rem > 0 {
		ordered[rem - 1] = heap[0]
		rem--
		if rem > 0 {
			heap[0] = heap[rem]
			heap_sift_down(mut heap, 0, rem, d.tie_break)
		}
	}
	mut total_term_bytes := 0
	for e in ordered {
		total_term_bytes += d.slots[e.slot_idx].byte_len + 1
	}
	mut hits := []SearchHit{cap: k}
	mut spans := []HitSpan{cap: k}
	mut term_buf := []u8{cap: total_term_bytes}
	unsafe {
		hits.flags.set(.noslices)
		spans.flags.set(.noslices)
		term_buf.flags.set(.noslices)
	}
	for e in ordered {
		sl := d.slots[e.slot_idx]
		off := term_buf.len
		for i in 0 .. sl.byte_len {
			term_buf << d.term_buf[sl.byte_off + i]
		}
		term_buf << u8(0)
		hits << SearchHit{
			term_id:  e.term_id
			distance: e.distance
			unit_len: sl.unit_len
		}
		spans << HitSpan{
			off: off
			len: sl.byte_len
		}
	}
	return SearchResult{
		hits:        hits
		spans:       spans
		term_buf:    term_buf
		scanned:     scanned
		evaluated:   evaluated
		final_thr:   final_thr
		rev:         rev
		initialized: true
	}
}

fn scan_bytes_locked(d &FuzzyData, ctx &bctx.Context, q_bytes []u8, opts SearchOptions, rev u64) !SearchResult {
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
	q_len := q_bytes.len
	use_myers := q_len <= edit.myers_max_pattern_len
	mut myers := edit.MyersPatternU8{}
	mut scratch := []int{}
	if use_myers {
		myers = edit.compile_myers_u8(q_bytes) or { return map_edit_err(err) }
	} else if opts.max_distance > 0 {
		s_len := edit.within_scratch_len(q_len, q_len, opts.max_distance) or {
			return map_edit_err(err)
		}
		if s_len > 0 {
			scratch = []int{len: s_len, cap: s_len}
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
	unsafe { heap.flags.set(.noslices) }
	defer {
		unsafe {
			if heap.cap > 0 {
				heap.free()
			}
		}
	}

	mut thresh := opts.max_distance
	mut scanned := 0
	mut evaluated := 0
	for slot_idx, slot in d.slots {
		if !slot.live {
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
			if id_beats(slot.id, worst.term_id, d.tie_break) {
				cand_thresh = thresh
			} else {
				cand_thresh = thresh - 1
				if cand_thresh < 0 {
					continue
				}
			}
		}
		if abs_diff_int(q_len, slot.unit_len) > cand_thresh {
			continue
		}
		evaluated++
		cand := borrowed_u8_view(d.term_buf, slot.byte_off, slot.byte_len)
		mut out := edit.WithinOutcome{}
		if cand_thresh == 0 {
			if bytes_equal_u8(q_bytes, cand) {
				out = edit.WithinOutcome{
					within:   true
					distance: 0
				}
			}
		} else if use_myers {
			out = myers.within(cand, cand_thresh) or { return map_edit_err(err) }
		} else {
			out = edit.within_u8_into(mut scratch, q_bytes, cand, cand_thresh) or {
				return map_edit_err(err)
			}
		}
		if out.within {
			heap_insert_topk(mut heap, opts.top_k, HeapEntry{
				term_id:  slot.id
				distance: out.distance
				slot_idx: slot_idx
			}, d.tie_break)
			if heap.len == opts.top_k {
				thresh = heap[0].distance
			}
		}
	}
	return build_search_result(d, mut heap, scanned, evaluated, thresh, rev)
}

fn scan_u32_locked(d &FuzzyData, ctx &bctx.Context, q_syms []u32, opts SearchOptions, rev u64) !SearchResult {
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
	use_myers := q_len <= edit.myers_max_pattern_len
	mut myers := edit.MyersPatternU32{}
	mut scratch := []int{}
	if use_myers {
		myers = edit.compile_myers_u32(q_syms) or { return map_edit_err(err) }
	} else if opts.max_distance > 0 {
		s_len := edit.within_scratch_len(q_len, q_len, opts.max_distance) or {
			return map_edit_err(err)
		}
		if s_len > 0 {
			scratch = []int{len: s_len, cap: s_len}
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
	unsafe { heap.flags.set(.noslices) }
	defer {
		unsafe {
			if heap.cap > 0 {
				heap.free()
			}
		}
	}

	mut thresh := opts.max_distance
	mut scanned := 0
	mut evaluated := 0
	for slot_idx, slot in d.slots {
		if !slot.live {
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
			if id_beats(slot.id, worst.term_id, d.tie_break) {
				cand_thresh = thresh
			} else {
				cand_thresh = thresh - 1
				if cand_thresh < 0 {
					continue
				}
			}
		}
		if abs_diff_int(q_len, slot.unit_len) > cand_thresh {
			continue
		}
		evaluated++
		cand := borrowed_u32_view(d.sym_buf, slot.sym_off, slot.unit_len)
		mut out := edit.WithinOutcome{}
		if cand_thresh == 0 {
			if slice_equal_u32(q_syms, cand) {
				out = edit.WithinOutcome{
					within:   true
					distance: 0
				}
			}
		} else if use_myers {
			out = myers.within(cand, cand_thresh) or { return map_edit_err(err) }
		} else {
			out = edit.within_u32_into(mut scratch, q_syms, cand, cand_thresh) or {
				return map_edit_err(err)
			}
		}
		if out.within {
			heap_insert_topk(mut heap, opts.top_k, HeapEntry{
				term_id:  slot.id
				distance: out.distance
				slot_idx: slot_idx
			}, d.tie_break)
			if heap.len == opts.top_k {
				thresh = heap[0].distance
			}
		}
	}
	return build_search_result(d, mut heap, scanned, evaluated, thresh, rev)
}

fn search_locked(d &FuzzyData, ctx &bctx.Context, raw_query string, opts SearchOptions, rev u64) !SearchResult {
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
			rev:         rev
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
			rev:         rev
			initialized: true
		}
	}
	match d.unit {
		.bytes {
			return scan_bytes_locked(d, ctx, q_bytes, opts, rev)
		}
		.codepoints {
			mut q_syms := []u32{cap: q_bytes.len}
			unsafe { q_syms.flags.set(.noslices) }
			defer {
				unsafe { q_syms.free() }
			}
			encode_query_codepoints(q_bytes, mut q_syms)!
			return scan_u32_locked(d, ctx, q_syms, opts, rev)
		}
		.graphemes {
			mut q_syms := []u32{cap: q_bytes.len}
			unsafe { q_syms.flags.set(.noslices) }
			defer {
				unsafe { q_syms.free() }
			}
			encode_query_graphemes(d, q_bytes, mut q_syms)!
			return scan_u32_locked(d, ctx, q_syms, opts, rev)
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'fuzzy unit kind is unset')
		}
	}
}
