// Padded multiplicity-aware q-gram inverted index with exact kernels.edit verification
// and guaranteed 100% recall (0 FN) via automatic length-bucket fallback when the
// q-gram overlap lower bound max(|q|, |t|) + q - 1 - k*q <= 0.
module fuzzy

import base.context as bctx
import base.errors
import codec.text as ctext
import collections.hash
import kernels.edit
import sync
import sync.stdatomic

// Valid q-gram window bounds.
pub const qgram_min_q = 2
pub const qgram_max_q = 6

const qgram_sentinel_start = u64(0xffff_ffff_0000_0001)
const qgram_sentinel_end = u64(0xffff_ffff_0000_0002)

// QGramConfig configures a fuzzy.QGramIndex. Zero value fails closed.
pub struct QGramConfig {
pub:
	base IndexConfig
	q    int
}

// validate checks base IndexConfig and q in [2, 6].
pub fn (c QGramConfig) validate() ! {
	c.base.validate()!
	if c.q < qgram_min_q || c.q > qgram_max_q {
		return errors.new_literal(err_invalid_config, .invalid_input, 'qgram q must be in 2..6')
	}
}

struct QGramPosting {
mut:
	slot_idx int
	mult     u32
}

struct QGramList {
mut:
	postings []QGramPosting
}

struct QGramCount {
mut:
	hash u64
	mult u32
}

struct QGramData {
mut:
	q             int
	gram_map      hash.HashMap[u64, int]
	gram_max_cap  int
	lists         []QGramList
	free_lists    []int
	live_lists    u64
	len_buckets   [][]int
	cand_marks    []u32
	cand_overlaps []u32
	cand_touched  []int
	cand_gen      u32
	total_posts   u64
	cluster_epoch u64
}

struct QGramState {
mut:
	base  FuzzyState
	qgram QGramData
}

fn init_qgram_data(cfg QGramConfig) !QGramData {
	per_term := u64(cfg.base.max_term_units) + u64(cfg.q)
	cap_limit := u64(4194304)
	max_keys_u64 := if u64(cfg.base.max_terms) > cap_limit / per_term {
		cap_limit
	} else {
		u64(cfg.base.max_terms) * per_term
	}
	need := if max_keys_u64 > cap_limit / u64(2) { cap_limit } else { max_keys_u64 * u64(2) }
	max_pow2 := next_pow2_at_least_4_u64(need, cap_limit)
	init_pow2 := if max_pow2 < 64 { max_pow2 } else { 64 }
	mut gram_map := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  init_pow2
		max_cap:      max_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         cfg.base.hash_seed
	}, hash.hash_u64_key, hash.eq_u64) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize qgram map')
	}
	mut lists := []QGramList{cap: 16}
	mut free_lists := []int{}
	mut len_buckets := [][]int{}
	mut cand_marks := []u32{}
	mut cand_overlaps := []u32{}
	mut cand_touched := []int{cap: 64}
	unsafe {
		lists.flags.set(.noslices)
		free_lists.flags.set(.noslices)
		len_buckets.flags.set(.noslices)
		cand_marks.flags.set(.noslices)
		cand_overlaps.flags.set(.noslices)
		cand_touched.flags.set(.noslices)
	}
	return QGramData{
		q:             cfg.q
		gram_map:      gram_map
		gram_max_cap:  max_pow2
		lists:         lists
		free_lists:    free_lists
		live_lists:    0
		len_buckets:   len_buckets
		cand_marks:    cand_marks
		cand_overlaps: cand_overlaps
		cand_touched:  cand_touched
		cand_gen:      1
		total_posts:   0
		cluster_epoch: 0
	}
}

fn free_qgram_data(mut qg QGramData) {
	for i in 0 .. qg.lists.len {
		unsafe {
			if qg.lists[i].postings.cap > 0 {
				qg.lists[i].postings.free()
			}
		}
	}
	for i in 0 .. qg.len_buckets.len {
		unsafe {
			if qg.len_buckets[i].cap > 0 {
				qg.len_buckets[i].free()
			}
		}
	}
	unsafe {
		if qg.lists.cap > 0 {
			qg.lists.free()
		}
		if qg.free_lists.cap > 0 {
			qg.free_lists.free()
		}
		if qg.len_buckets.cap > 0 {
			qg.len_buckets.free()
		}
		if qg.cand_marks.cap > 0 {
			qg.cand_marks.free()
		}
		if qg.cand_overlaps.cap > 0 {
			qg.cand_overlaps.free()
		}
		if qg.cand_touched.cap > 0 {
			qg.cand_touched.free()
		}
	}
	qg.gram_map.destroy()
	qg.lists = []QGramList{}
	qg.free_lists = []int{}
	qg.len_buckets = [][]int{}
	qg.cand_marks = []u32{}
	qg.cand_overlaps = []u32{}
	qg.cand_touched = []int{}
}

fn (qg &QGramData) footprint_bytes() u64 {
	return qg.total_posts * u64(16) + qg.live_lists * u64(32)
}

@[inline]
fn padded_sym_at(syms []u32, idx int, q int) u64 {
	pad := q - 1
	if idx < pad {
		return qgram_sentinel_start
	}
	si := idx - pad
	if si < syms.len {
		return u64(syms[si])
	}
	return qgram_sentinel_end
}

fn extract_qgram_counts_into(hb hash.HashBuilder, syms []u32, q int, mut out []QGramCount) {
	out.clear()
	n_grams := syms.len + q - 1
	if n_grams <= 0 {
		return
	}
	mut buf := [48]u8{}
	nbytes := q * 8
	for i in 0 .. n_grams {
		for j in 0 .. q {
			v := padded_sym_at(syms, i + j, q)
			off := j * 8
			buf[off] = u8(v)
			buf[off + 1] = u8(v >> 8)
			buf[off + 2] = u8(v >> 16)
			buf[off + 3] = u8(v >> 24)
			buf[off + 4] = u8(v >> 32)
			buf[off + 5] = u8(v >> 40)
			buf[off + 6] = u8(v >> 48)
			buf[off + 7] = u8(v >> 56)
		}
		view := unsafe { (&u8(&buf[0])).vbytes(nbytes) }
		gh := hb.hash_bytes(view)
		mut found := false
		for k in 0 .. out.len {
			if out[k].hash == gh {
				if out[k].mult < max_u32 {
					out[k].mult++
				}
				found = true
				break
			}
		}
		if !found {
			out << QGramCount{
				hash: gh
				mult: u32(1)
			}
		}
	}
}

fn (mut qg QGramData) insert_slot_locked(hb hash.HashBuilder, slot_idx int, syms []u32) ! {
	mut grams := []QGramCount{cap: syms.len + qg.q}
	unsafe { grams.flags.set(.noslices) }
	defer {
		unsafe { grams.free() }
	}
	extract_qgram_counts_into(hb, syms, qg.q, mut grams)
	for g in grams {
		if l_idx := qg.gram_map.get(g.hash) {
			unsafe { qg.lists[l_idx].postings.flags.set(.noslices) }
			qg.lists[l_idx].postings << QGramPosting{
				slot_idx: slot_idx
				mult:     g.mult
			}
			qg.total_posts++
		} else {
			mut l_idx := qg.lists.len
			mut reused := false
			if qg.free_lists.len > 0 {
				l_idx = qg.free_lists[qg.free_lists.len - 1]
				reused = true
			}
			qg.gram_map.set(g.hash, l_idx) or {
				errors.destroy_error(err)
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'qgram table capacity exceeded')
			}
			mut plist := []QGramPosting{cap: 4}
			unsafe { plist.flags.set(.noslices) }
			plist << QGramPosting{
				slot_idx: slot_idx
				mult:     g.mult
			}
			if reused {
				_ = qg.free_lists.pop()
				qg.lists[l_idx] = QGramList{
					postings: plist
				}
			} else {
				qg.lists << QGramList{
					postings: plist
				}
			}
			qg.live_lists++
			qg.total_posts++
		}
	}
	ulen := syms.len
	if ulen >= 0 {
		for qg.len_buckets.len <= ulen {
			qg.len_buckets << []int{}
		}
		unsafe { qg.len_buckets[ulen].flags.set(.noslices) }
		qg.len_buckets[ulen] << slot_idx
	}
}

fn (mut qg QGramData) remove_slot_locked(hb hash.HashBuilder, slot_idx int, syms []u32) {
	mut grams := []QGramCount{cap: syms.len + qg.q}
	unsafe { grams.flags.set(.noslices) }
	defer {
		unsafe { grams.free() }
	}
	extract_qgram_counts_into(hb, syms, qg.q, mut grams)
	for g in grams {
		if l_idx := qg.gram_map.get(g.hash) {
			plen := qg.lists[l_idx].postings.len
			for i in 0 .. plen {
				if qg.lists[l_idx].postings[i].slot_idx == slot_idx {
					last := plen - 1
					if i != last {
						qg.lists[l_idx].postings[i] = qg.lists[l_idx].postings[last]
					}
					_ = qg.lists[l_idx].postings.pop()
					qg.total_posts--
					if qg.lists[l_idx].postings.len == 0 {
						_ = qg.gram_map.remove(g.hash)
						unsafe {
							if qg.lists[l_idx].postings.cap > 0 {
								qg.lists[l_idx].postings.free()
							}
						}
						qg.lists[l_idx].postings = []QGramPosting{}
						qg.free_lists << l_idx
						if qg.live_lists > 0 {
							qg.live_lists--
						}
					}
					break
				}
			}
		}
	}
	ulen := syms.len
	if ulen >= 0 && ulen < qg.len_buckets.len {
		blen := qg.len_buckets[ulen].len
		for i in 0 .. blen {
			if qg.len_buckets[ulen][i] == slot_idx {
				last := blen - 1
				if i != last {
					qg.len_buckets[ulen][i] = qg.len_buckets[ulen][last]
				}
				_ = qg.len_buckets[ulen].pop()
				break
			}
		}
	}
}

fn (mut qg QGramData) rebuild_from_data(d &FuzzyData) ! {
	for i in 0 .. qg.lists.len {
		unsafe {
			if qg.lists[i].postings.cap > 0 {
				qg.lists[i].postings.free()
			}
		}
	}
	qg.lists.clear()
	qg.free_lists.clear()
	qg.live_lists = 0
	for i in 0 .. qg.len_buckets.len {
		qg.len_buckets[i].clear()
	}
	init_pow2 := if qg.gram_max_cap < 64 { qg.gram_max_cap } else { 64 }
	fresh := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  init_pow2
		max_cap:      qg.gram_max_cap
		max_load_num: 3
		max_load_den: 4
		seed:         d.hash_seed
	}, hash.hash_u64_key, hash.eq_u64) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'failed to rebuild qgram map')
	}
	qg.gram_map.destroy()
	qg.gram_map = fresh
	qg.total_posts = 0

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
		qg.insert_slot_locked(d.hb, slot_idx, tmp)!
	}
	qg.cluster_epoch = d.cluster_epoch
}

fn (mut qg QGramData) next_gen(slot_len int) u32 {
	if qg.cand_marks.len < slot_len {
		need := slot_len - qg.cand_marks.len
		for _ in 0 .. need {
			qg.cand_marks << u32(0)
			qg.cand_overlaps << u32(0)
		}
	}
	if qg.cand_gen == max_u32 {
		for i in 0 .. qg.cand_marks.len {
			qg.cand_marks[i] = 0
		}
		qg.cand_gen = 1
	} else {
		qg.cand_gen++
	}
	return qg.cand_gen
}

fn eval_slot_exact_bytes(d &FuzzyData, q_bytes []u8, use_myers bool, myers &edit.MyersPatternU8, mut scratch []int, slot_idx int, cand_thresh int) !edit.WithinOutcome {
	sl := d.slots[slot_idx]
	cand := borrowed_u8_view(d.term_buf, sl.byte_off, sl.byte_len)
	if cand_thresh == 0 {
		if bytes_equal_u8(q_bytes, cand) {
			return edit.WithinOutcome{
				within:   true
				distance: 0
			}
		}
		return edit.WithinOutcome{}
	}
	if use_myers {
		return myers.within(cand, cand_thresh) or { return map_edit_err(err) }
	}
	return edit.within_u8_into(mut scratch, q_bytes, cand, cand_thresh) or {
		return map_edit_err(err)
	}
}

fn eval_slot_exact_u32(d &FuzzyData, q_syms []u32, use_myers bool, myers &edit.MyersPatternU32, mut scratch []int, slot_idx int, cand_thresh int) !edit.WithinOutcome {
	sl := d.slots[slot_idx]
	cand := borrowed_u32_view(d.sym_buf, sl.sym_off, sl.unit_len)
	if cand_thresh == 0 {
		if slice_equal_u32(q_syms, cand) {
			return edit.WithinOutcome{
				within:   true
				distance: 0
			}
		}
		return edit.WithinOutcome{}
	}
	if use_myers {
		return myers.within(cand, cand_thresh) or { return map_edit_err(err) }
	}
	return edit.within_u32_into(mut scratch, q_syms, cand, cand_thresh) or {
		return map_edit_err(err)
	}
}

fn search_qgram_locked(d &FuzzyData, mut qg QGramData, ctx &bctx.Context, q_bytes []u8, q_syms []u32, opts SearchOptions, rev u64) !SearchResult {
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
	max_possible := if q_len > d.max_term_units { q_len } else { d.max_term_units }
	k := if opts.max_distance > max_possible { max_possible } else { opts.max_distance }
	q := qg.q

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
	unsafe { heap.flags.set(.noslices) }
	defer {
		unsafe {
			if heap.cap > 0 {
				heap.free()
			}
		}
	}

	mut thresh := k
	mut scanned := 0
	mut evaluated := 0

	lo_len := if q_len > k { q_len - k } else { 1 }
	hi_cand := i64(q_len) + i64(k)
	max_b := i64(qg.len_buckets.len - 1)
	hi_len := if max_b < 1 {
		0
	} else if hi_cand < max_b {
		int(hi_cand)
	} else {
		int(max_b)
	}

	// Step 1: Any candidate length L_t where padded lower bound max(q_len, L_t) + q - 1 - k*q <= 0
	// MUST be checked exhaustively from len_buckets[L_t] so 0 false negatives can ever occur!
	mut need_qgram_pass := false
	for l_t := lo_len; l_t <= hi_len; l_t++ {
		max_l := if q_len >= l_t { i64(q_len) } else { i64(l_t) }
		min_ov := max_l + i64(q) - i64(1) - i64(k) * i64(q)
		if min_ov > 0 {
			need_qgram_pass = true
			continue
		}
		bucket := qg.len_buckets[l_t]
		for slot_idx in bucket {
			sl := d.slots[slot_idx]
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
					slot_idx, cand_thresh)!
			} else {
				eval_slot_exact_u32(d, q_syms, use_myers, &myers_u32, mut scratch, slot_idx,
					cand_thresh)!
			}
			if out.within {
				heap_insert_topk(mut heap, opts.top_k, HeapEntry{
					term_id:  sl.id
					distance: out.distance
					slot_idx: slot_idx
				}, d.tie_break)
				if heap.len == opts.top_k {
					thresh = heap[0].distance
				}
			}
		}
	}

	// Step 2: For all candidate lengths L_t with positive overlap lower bound, accumulate
	// multiset q-gram overlaps and verify only surviving candidates!
	if need_qgram_pass {
		gen := qg.next_gen(d.slots.len)
		qg.cand_touched.clear()
		mut q_grams := []QGramCount{cap: q_len + q}
		unsafe { q_grams.flags.set(.noslices) }
		defer {
			unsafe { q_grams.free() }
		}
		extract_qgram_counts_into(d.hb, q_syms, q, mut q_grams)

		for g in q_grams {
			l_idx := qg.gram_map.get(g.hash) or { continue }
			posts := qg.lists[l_idx].postings
			for p in posts {
				s_idx := p.slot_idx
				sl := d.slots[s_idx]
				if !sl.live {
					continue
				}
				if abs_diff_int(q_len, sl.unit_len) > thresh {
					continue
				}
				max_l := if q_len >= sl.unit_len { i64(q_len) } else { i64(sl.unit_len) }
				if max_l + i64(q) - i64(1) - i64(k) * i64(q) <= 0 {
					// Already exhaustively verified in Step 1.
					continue
				}
				contrib := if g.mult < p.mult { g.mult } else { p.mult }
				if qg.cand_marks[s_idx] != gen {
					qg.cand_marks[s_idx] = gen
					qg.cand_overlaps[s_idx] = contrib
					qg.cand_touched << s_idx
				} else {
					prev := qg.cand_overlaps[s_idx]
					qg.cand_overlaps[s_idx] = if prev > max_u32 - contrib {
						max_u32
					} else {
						prev + contrib
					}
				}
			}
		}

		for s_idx in qg.cand_touched {
			sl := d.slots[s_idx]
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
			max_l := if q_len >= sl.unit_len { i64(q_len) } else { i64(sl.unit_len) }
			need_ov := max_l + i64(q) - i64(1) - i64(cand_thresh) * i64(q)
			if need_ov > 0 && need_ov <= i64(max_u32) && u64(qg.cand_overlaps[s_idx]) < u64(need_ov) {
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

// QGramIndex is a thread-safe, ref-counted padded q-gram inverted index with exact
// kernels.edit verification and guaranteed 100% recall across all term lengths and repetitions.
pub struct QGramIndex {
mut:
	state       &QGramState = unsafe { nil }
	initialized bool
}

// new_qgram_index validates cfg and constructs an empty fuzzy.QGramIndex.
pub fn new_qgram_index(cfg QGramConfig) !QGramIndex {
	cfg.validate()!
	mut data := init_fuzzy_data(cfg.base)!
	qg := init_qgram_data(cfg) or {
		free_fuzzy_data(mut data)
		return err
	}
	az_fp := data.az.fingerprint()
	mtx := sync.new_mutex()
	st := &QGramState{
		base:  FuzzyState{
			mtx:    mtx
			refs:   1
			closed: false
			rev:    1
			az_fp:  az_fp
			data:   data
		}
		qgram: qg
	}
	return QGramIndex{
		state:       st
		initialized: true
	}
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (idx &QGramIndex) clone_handle() !QGramIndex {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'qgram index is uninitialized')
	}
	mut st := idx.state
	st.base.mtx.lock()
	if st.base.closed {
		st.base.mtx.unlock()
		return errors.new_literal(err_closed, .closed, 'qgram index is closed')
	}
	_ = stdatomic.add_i64(&st.base.refs, 1)
	st.base.mtx.unlock()
	return QGramIndex{
		state:       st
		initialized: true
	}
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &QGramIndex) is_valid() bool {
	return idx.initialized && idx.state != unsafe { nil }
}

// q returns the configured q-gram window size (0 if uninitialized).
pub fn (idx &QGramIndex) q() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.qgram.q
}

// unit_kind returns the fixed edit-distance UnitKind (.unset if uninitialized).
pub fn (idx &QGramIndex) unit_kind() UnitKind {
	if !idx.initialized || idx.state == unsafe { nil } {
		return .unset
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	return st.base.data.unit
}

// unicode_profile returns the pinned UnicodeProfile (.unset if uninitialized).
pub fn (idx &QGramIndex) unicode_profile() ctext.UnicodeProfile {
	if !idx.initialized || idx.state == unsafe { nil } {
		return .unset
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	return st.base.data.profile
}

// analyzer_fingerprint returns the canonical u64 fingerprint of the index's Analyzer.
pub fn (idx &QGramIndex) analyzer_fingerprint() u64 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.base.az_fp
}

fn (qg &QGramData) count_reclaimable_keys(hb hash.HashBuilder, syms []u32) (int, int) {
	if syms.len == 0 {
		return 0, 0
	}
	mut grams := []QGramCount{cap: syms.len + qg.q}
	unsafe { grams.flags.set(.noslices) }
	defer {
		unsafe { grams.free() }
	}
	extract_qgram_counts_into(hb, syms, qg.q, mut grams)
	mut reclaim := 0
	for g in grams {
		if l_idx := qg.gram_map.get(g.hash) {
			if qg.lists[l_idx].postings.len == 1 {
				reclaim++
			}
		}
	}
	return reclaim, grams.len
}

fn (mut st QGramState) add_or_upsert_locked(term_id TermId, raw_term string, is_upsert bool) ! {
	if st.base.closed {
		return errors.new_literal(err_closed, .closed, 'qgram index is closed')
	}
	existed := st.base.data.id_map.contains(u64(term_id))
	if !is_upsert && existed {
		return errors.new_literal(err_duplicate_term, .conflict, 'duplicate term_id in fuzzy index')
	}
	ulen := preview_analyzed_unit_len(&st.base.data, raw_term)!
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
		reclaim_keys, old_posts = st.qgram.count_reclaimable_keys(st.base.data.hb, old_syms)
	}
	new_grams_u64 := u64(ulen) + u64(st.qgram.q) - u64(1)
	max_entries := (u64(st.qgram.gram_max_cap) * u64(3)) / u64(4)
	base_keys := if st.qgram.gram_map.len() > reclaim_keys {
		u64(st.qgram.gram_map.len() - reclaim_keys)
	} else {
		u64(0)
	}
	if new_grams_u64 > max_entries || base_keys > max_entries - new_grams_u64 {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'qgram table capacity exceeded')
	}
	add_aux := if new_grams_u64 > max_u64 / u64(48) { max_u64 } else { new_grams_u64 * u64(48) }
	reclaim_aux := u64(reclaim_keys) * u64(32) + u64(old_posts) * u64(16)
	est_extra := if add_aux > reclaim_aux { add_aux - reclaim_aux } else { u64(0) }

	slot_idx := add_or_upsert_slot_locked(mut st.base, term_id, raw_term, is_upsert, est_extra) or {
		if st.qgram.cluster_epoch != st.base.data.cluster_epoch {
			st.qgram.rebuild_from_data(&st.base.data) or { errors.destroy_error(err) }
			sync_aux_bytes_locked(mut st.base.data, st.qgram.footprint_bytes()) or {
				errors.destroy_error(err)
			}
		}
		return err
	}

	if st.qgram.cluster_epoch != st.base.data.cluster_epoch {
		st.qgram.rebuild_from_data(&st.base.data)!
	} else {
		if old_slot >= 0 && old_syms.len > 0 {
			st.qgram.remove_slot_locked(st.base.data.hb, old_slot, old_syms)
		}
		mut new_syms := []u32{cap: st.base.data.slots[slot_idx].unit_len}
		unsafe { new_syms.flags.set(.noslices) }
		extract_slot_syms_into(&st.base.data, slot_idx, mut new_syms)
		st.qgram.insert_slot_locked(st.base.data.hb, slot_idx, new_syms) or {
			unsafe { new_syms.free() }
			return err
		}
		unsafe { new_syms.free() }
	}
	sync_aux_bytes_locked(mut st.base.data, st.qgram.footprint_bytes())!
}

// add strictly inserts (term_id, raw_term), failing atomically on duplicate term_id.
pub fn (mut idx QGramIndex) add(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'qgram index is uninitialized')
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
pub fn (mut idx QGramIndex) upsert(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'qgram index is uninitialized')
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

// remove deletes term_id from the q-gram vocabulary, returning RemoveResult{ removed: true } if present.
pub fn (mut idx QGramIndex) remove(term_id TermId) !RemoveResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'qgram index is uninitialized')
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
		return errors.new_literal(err_closed, .closed, 'qgram index is closed')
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
	if st.base.data.live_term_count == 0 || st.qgram.cluster_epoch != st.base.data.cluster_epoch {
		st.qgram.rebuild_from_data(&st.base.data) or { errors.destroy_error(err) }
	} else if old_syms.len > 0 {
		st.qgram.remove_slot_locked(st.base.data.hb, removed_slot, old_syms)
	}
	sync_aux_bytes_locked(mut st.base.data, st.qgram.footprint_bytes()) or {
		errors.destroy_error(err)
	}
	return RemoveResult{
		removed: true
	}
}

// contains reports whether term_id is currently indexed.
pub fn (idx &QGramIndex) contains(term_id TermId) bool {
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
pub fn (idx &QGramIndex) term_count() int {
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
pub fn (idx &QGramIndex) stats() IndexStats {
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

// search executes exact top-k fuzzy retrieval via padded q-gram filtering + exact verification,
// guaranteeing 100% recall (0 false negatives) on short terms and repeated q-grams.
pub fn (idx &QGramIndex) search(ctx &bctx.Context, raw_query string, opts SearchOptions) !SearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'qgram index is uninitialized')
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
		return errors.new_literal(err_closed, .closed, 'qgram index is closed')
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
	return search_qgram_locked(d, mut st.qgram, ctx, q_bytes, q_syms, opts, st.base.rev)
}

// close marks the shared index state closed across all cloned handles; idempotent.
pub fn (mut idx QGramIndex) close() ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'qgram index is uninitialized')
	}
	mut st := idx.state
	st.base.mtx.lock()
	st.base.closed = true
	st.base.mtx.unlock()
}

// destroy releases this handle's reference and underlying state on final release.
pub fn (mut idx QGramIndex) destroy() {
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
	free_qgram_data(mut st.qgram)
	free_fuzzy_data(mut st.base.data)
	st.base.mtx.destroy()
	unsafe {
		free(st.base.mtx)
		free(st)
	}
}
