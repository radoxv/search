module fulltext

import base.context as bctx
import base.errors
import codec.text as ctext
import collections.bitset
import collections.tree
import math

fn validate_utf8_str(s string) ! {
	_ = ctext.view(s) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 text')
	}
}

fn validate_utf8_bytes(b []u8) ! {
	_ = ctext.view_bytes(b) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 bytes')
	}
}

fn make_leaf_query(kind QueryKind, raw string, limits QueryLimits) !Query {
	limits.validate()!
	validate_utf8_str(raw)!
	if raw == '' {
		return errors.new_literal(err_invalid_query, .invalid_input, 'query text must not be empty')
	}
	if raw.len > limits.max_text_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'query text exceeds max_text_bytes')
	}
	mut text_buf := []u8{len: raw.len, cap: raw.len}
	for i in 0 .. raw.len {
		text_buf[i] = raw[i]
	}
	mut nodes := []QueryNode{len: 1, cap: 1}
	nodes[0] = QueryNode{
		kind:     kind
		left:     -1
		right:    -1
		text_off: 0
		text_len: raw.len
		depth:    1
	}
	return Query{
		nodes:       nodes
		text_buf:    text_buf
		root:        0
		initialized: true
	}
}

fn combine_queries(q &Query, other &Query, kind QueryKind, limits QueryLimits) !Query {
	limits.validate()!
	if !q.initialized || !other.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'query is uninitialized')
	}
	l_nodes := q.nodes.len
	r_nodes := other.nodes.len
	if l_nodes <= 0 || r_nodes <= 0 {
		return errors.new_literal(err_uninitialized, .invalid_input, 'query has no AST nodes')
	}
	max_n := u64(limits.max_nodes)
	if u64(l_nodes) >= max_n || u64(r_nodes) > max_n - u64(l_nodes) - u64(1) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'query node count exceeds max_nodes')
	}
	new_nodes_cnt := l_nodes + r_nodes + 1
	ld := q.depth()
	rd := other.depth()
	max_d := if ld > rd { ld } else { rd }
	if max_d >= limits.max_depth {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'query depth exceeds max_depth')
	}
	new_depth := max_d + 1
	l_text := q.text_buf.len
	r_text := other.text_buf.len
	max_t := u64(limits.max_text_bytes)
	if u64(l_text) > max_t || u64(r_text) > max_t - u64(l_text) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'query text exceeds max_text_bytes')
	}
	new_text_len := l_text + r_text
	mut nodes := []QueryNode{len: new_nodes_cnt, cap: new_nodes_cnt}
	mut text_buf := []u8{len: new_text_len, cap: new_text_len}
	for i in 0 .. l_text {
		text_buf[i] = q.text_buf[i]
	}
	for i in 0 .. r_text {
		text_buf[l_text + i] = other.text_buf[i]
	}
	for i in 0 .. l_nodes {
		nodes[i] = q.nodes[i]
	}
	for i in 0 .. r_nodes {
		rn := other.nodes[i]
		nodes[l_nodes + i] = QueryNode{
			kind:     rn.kind
			left:     if rn.left >= 0 { l_nodes + rn.left } else { -1 }
			right:    if rn.right >= 0 { l_nodes + rn.right } else { -1 }
			text_off: l_text + rn.text_off
			text_len: rn.text_len
			depth:    rn.depth
		}
	}
	nodes[l_nodes + r_nodes] = QueryNode{
		kind:     kind
		left:     q.root
		right:    l_nodes + other.root
		text_off: 0
		text_len: 0
		depth:    new_depth
	}
	return Query{
		nodes:       nodes
		text_buf:    text_buf
		root:        l_nodes + r_nodes
		initialized: true
	}
}

struct EvalResult {
mut:
	bitmap  bitset.Bitmap
	doc_ids []DocId
	scores  []f64
	mterms  []int
	has_lex bool
}

fn (mut er EvalResult) destroy() {
	er.bitmap.destroy()
	unsafe {
		if er.doc_ids.cap > 0 {
			er.doc_ids.free()
		}
		if er.scores.cap > 0 {
			er.scores.free()
		}
		if er.mterms.cap > 0 {
			er.mterms.free()
		}
	}
	er.doc_ids = []DocId{}
	er.scores = []f64{}
	er.mterms = []int{}
	er.has_lex = false
}

fn empty_eval_result(max_containers int, has_lex bool) !EvalResult {
	bm := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: max_containers
	})!
	return EvalResult{
		bitmap:  bm
		doc_ids: []DocId{}
		scores:  []f64{}
		mterms:  []int{}
		has_lex: has_lex
	}
}

struct Bm25PostingCursor {
	postings []PostingEntry
	idf      f64
mut:
	pos int
}

// Candidate IDs are ascending. Adjacent matches are cheap, while large gaps skip
// exponentially before a lower-bound search in the last bracket.
@[inline]
fn (mut cur Bm25PostingCursor) advance(target DocId) {
	postings := cur.postings
	n := postings.len
	if cur.pos >= n || postings[cur.pos].doc_id >= target {
		return
	}
	mut lo := cur.pos + 1
	mut hi := lo
	mut step := 1
	for hi < n && postings[hi].doc_id < target {
		lo = hi + 1
		if step >= n - hi {
			hi = n
			break
		}
		hi += step
		step = if step <= (n - hi) / 2 { step * 2 } else { n - hi }
	}
	for lo < hi {
		mid := lo + (hi - lo) / 2
		if postings[mid].doc_id < target {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	cur.pos = lo
}

struct Bm25Scorer {
	avgdl f64
	k1    f64
	b     f64
mut:
	terms []Bm25PostingCursor
}

fn (d &FullTextData) new_bm25_scorer(term_indices []int) !Bm25Scorer {
	n := d.live_doc_count
	mut terms := []Bm25PostingCursor{len: term_indices.len}
	for i, ti in term_indices {
		t := &d.terms[ti]
		df := int(t.doc_bitmap.cardinality())
		idf := d.ranker.idf(df, n) or {
			unsafe { terms.free() }
			return err
		}
		terms[i] = Bm25PostingCursor{
			postings: t.postings
			idf:      idf
		}
	}
	return Bm25Scorer{
		terms: terms
		avgdl: f64(d.total_tokens) / f64(n)
		k1:    d.ranker.params.k1
		b:     d.ranker.params.b
	}
}

struct Bm25DocScore {
	score   f64
	matched int
}

fn (mut scorer Bm25Scorer) score_doc(did DocId) !Bm25DocScore {
	mut score := 0.0
	mut matched := 0
	// Cursors are in original analyzed term order, not posting frequency order.
	for mut cur in scorer.terms {
		cur.advance(did)
		if cur.pos >= cur.postings.len || cur.postings[cur.pos].doc_id != did {
			continue
		}
		matched++
		pe := &cur.postings[cur.pos]
		if pe.tf == 0 {
			continue
		}
		contribution := bm25_score_with_idf(cur.idf, pe.tf, pe.doc_len, scorer.avgdl, scorer.k1,
			scorer.b)
		if !math.is_finite(contribution) {
			return errors.new_literal(err_invalid_query, .invalid_input, 'non-finite bm25 score')
		}
		score += contribution
	}
	return Bm25DocScore{
		score:   score
		matched: matched
	}
}

fn contains_int(arr []int, val int) bool {
	for x in arr {
		if x == val {
			return true
		}
	}
	return false
}

// advance_gallop returns the smallest index i in [start, positions.len] such that
// i == positions.len or positions[i] >= target using exponential search + binary search.
fn advance_gallop(positions []int, start int, target int) int {
	n := positions.len
	if start >= n {
		return n
	}
	if positions[start] >= target {
		return start
	}
	mut step := 1
	mut lo := start
	mut hi := start + 1
	for hi < n && positions[hi] < target {
		lo = hi
		if step > (n - hi) / 2 {
			hi = n
			break
		}
		step <<= 1
		hi += step
	}
	if hi > n {
		hi = n
	}
	mut l := lo + 1
	mut r := hi
	for l < r {
		mid := l + (r - l) / 2
		if positions[mid] < target {
			l = mid + 1
		} else {
			r = mid
		}
	}
	return l
}

fn (d &FullTextData) find_term_index_bytes(term_bytes []u8) int {
	h := d.hb.hash_bytes(term_bytes)
	mut idx := d.term_buckets.get(h) or { return -1 }
	for idx >= 0 {
		t := d.terms[idx]
		if t.live && bytes_equal(t.text, term_bytes) {
			return idx
		}
		idx = t.next_bucket
	}
	return -1
}

fn (d &FullTextData) find_tag_index_bytes(tag_bytes []u8) int {
	h := d.hb.hash_bytes(tag_bytes)
	mut idx := d.tag_buckets.get(h) or { return -1 }
	for idx >= 0 {
		tg := d.tags[idx]
		if tg.live && bytes_equal(tg.text, tag_bytes) {
			return idx
		}
		idx = tg.next_bucket
	}
	return -1
}

fn collect_bitmap_ids(mut it bitset.BitmapIter, mut out []DocId) ! {
	for {
		raw_id := it.next() or { break }
		out << DocId(raw_id)
	}
}

fn (d &FullTextData) intersect_rest(mut bm bitset.Bitmap, term_indices []int) ! {
	for i := 1; i < term_indices.len; i++ {
		next_bm := bm.intersection(&d.terms[term_indices[i]].doc_bitmap)!
		bm.destroy()
		bm = next_bm
	}
}

fn (d &FullTextData) intersect_term_bitmaps(term_indices []int) !bitset.Bitmap {
	if term_indices.len == 1 {
		return clone_bitmap(&d.terms[term_indices[0]].doc_bitmap, d.max_containers)
	}
	mut bm := clone_bitmap(&d.terms[term_indices[0]].doc_bitmap, d.max_containers)!
	d.intersect_rest(mut bm, term_indices) or {
		mut err_bm := bm
		err_bm.destroy()
		return err
	}
	return bm
}

fn (d &FullTextData) eval_term_tokens(ctx &bctx.Context, term_indices []int, has_lex bool) !EvalResult {
	if term_indices.len == 0 {
		return empty_eval_result(d.max_containers, has_lex)
	}
	bm := d.intersect_term_bitmaps(term_indices)!
	cnt := int(bm.cardinality())
	if cnt == 0 {
		mut empty_bm := bm
		empty_bm.destroy()
		return empty_eval_result(d.max_containers, has_lex)
	}
	mut scorer := d.new_bm25_scorer(term_indices) or {
		mut err_bm := bm
		err_bm.destroy()
		return err
	}
	defer {
		unsafe { scorer.terms.free() }
	}
	mut doc_ids := []DocId{cap: cnt}
	mut scores := []f64{cap: cnt}
	mut mterms := []int{cap: cnt}
	unsafe {
		doc_ids.flags.set(.noslices)
		scores.flags.set(.noslices)
		mterms.flags.set(.noslices)
	}
	mut it := bm.iter()
	collect_bitmap_ids(mut it, mut doc_ids) or {
		mut err_bm := bm
		err_bm.destroy()
		unsafe {
			doc_ids.free()
			scores.free()
			mterms.free()
		}
		return err
	}
	for idx, did in doc_ids {
		if (idx & 63) == 0 {
			check_ctx(ctx) or {
				mut err_bm := bm
				err_bm.destroy()
				unsafe {
					doc_ids.free()
					scores.free()
					mterms.free()
				}
				return err
			}
		}
		scored := scorer.score_doc(did) or {
			mut err_bm := bm
			err_bm.destroy()
			unsafe {
				doc_ids.free()
				scores.free()
				mterms.free()
			}
			return err
		}
		scores << scored.score
		mterms << term_indices.len
	}
	return EvalResult{
		bitmap:  bm
		doc_ids: doc_ids
		scores:  scores
		mterms:  mterms
		has_lex: has_lex
	}
}

fn (d &FullTextData) eval_term_node(ctx &bctx.Context, raw_bytes []u8) !EvalResult {
	mut ts := d.az.analyze_bytes(raw_bytes) or { return map_analyzer_err(err) }
	defer {
		ts.destroy()
	}
	if ts.len() == 0 {
		return empty_eval_result(d.max_containers, true)
	}
	mut unique_tids := []int{cap: ts.len()}
	unsafe {
		unique_tids.flags.set(.noslices)
	}
	defer {
		unsafe { unique_tids.free() }
	}
	for i in 0 .. ts.len() {
		tb := ts.term_bytes(i)!
		t_idx := d.find_term_index_bytes(tb)
		if t_idx < 0 {
			return empty_eval_result(d.max_containers, true)
		}
		if !contains_int(unique_tids, t_idx) {
			unique_tids << t_idx
		}
	}
	return d.eval_term_tokens(ctx, unique_tids, true)
}

fn doc_matches_phrase(did DocId, phrase_terms []int, deltas []int, terms []Bm25PostingCursor, mut pos_lists [][]int, mut cursors []int) bool {
	m := phrase_terms.len
	if m == 0 {
		return false
	}
	if m == 1 {
		return true
	}
	// Select the shortest position list as the driver (r = argmin len).
	mut rare_idx := 0
	mut rare_len := max_int
	for i in 0 .. m {
		t := &terms[phrase_terms[i]]
		if t.pos >= t.postings.len || t.postings[t.pos].doc_id != did
			|| t.postings[t.pos].positions.len == 0 {
			return false
		}
		pl := t.postings[t.pos].positions
		pos_lists[i] = pl
		cursors[i] = 0
		if pl.len < rare_len {
			rare_len = pl.len
			rare_idx = i
		}
	}
	p_rare := pos_lists[rare_idx]
	dr := i64(deltas[rare_idx])
	mut r_idx := 0
	for r_idx < p_rare.len {
		pr := i64(p_rare[r_idx])
		// Base position (pr - dr) must be >= 1; skip directly to >= 1 + dr.
		if pr - dr < 1 {
			min_pr := i64(1) + dr
			if min_pr > i64(max_int) {
				return false
			}
			r_idx = advance_gallop(p_rare, r_idx + 1, int(min_pr))
			continue
		}
		mut matched := true
		for i in 0 .. m {
			if i == rare_idx {
				continue
			}
			// Signed relative delta (may be negative when i < rare_idx).
			rel := i64(deltas[i]) - dr
			target := pr + rel
			if target < 1 || target > i64(max_int) {
				matched = false
				r_idx++
				break
			}
			ci := advance_gallop(pos_lists[i], cursors[i], int(target))
			cursors[i] = ci
			if ci >= pos_lists[i].len {
				return false
			}
			found := pos_lists[i][ci]
			if found != int(target) {
				// Leapfrog driver list directly to the earliest position compatible with found.
				next_pr := i64(found) - rel
				if next_pr > i64(max_int) {
					return false
				}
				r_idx = advance_gallop(p_rare, r_idx + 1, int(next_pr))
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

fn (d &FullTextData) eval_phrase_node(ctx &bctx.Context, raw_bytes []u8) !EvalResult {
	if d.positions != .with_positions {
		return errors.new_literal(err_unsupported, .unsupported, 'phrase_query requires PositionsPolicy.with_positions')
	}
	mut ts := d.az.analyze_bytes(raw_bytes) or { return map_analyzer_err(err) }
	defer {
		ts.destroy()
	}
	if ts.len() == 0 {
		return empty_eval_result(d.max_containers, true)
	}
	mut phrase_terms := []int{cap: ts.len()}
	mut deltas := []int{cap: ts.len()}
	mut unique_tids := []int{cap: ts.len()}
	unsafe {
		phrase_terms.flags.set(.noslices)
		deltas.flags.set(.noslices)
		unique_tids.flags.set(.noslices)
	}
	defer {
		unsafe {
			phrase_terms.free()
			deltas.free()
			unique_tids.free()
		}
	}
	pos0 := ts.position(0)!
	for i in 0 .. ts.len() {
		tb := ts.term_bytes(i)!
		t_idx := d.find_term_index_bytes(tb)
		if t_idx < 0 {
			return empty_eval_result(d.max_containers, true)
		}
		deltas << (ts.position(i)! - pos0)
		mut cursor_idx := unique_tids.index(t_idx)
		if cursor_idx < 0 {
			cursor_idx = unique_tids.len
			unique_tids << t_idx
		}
		phrase_terms << cursor_idx
	}
	cand_bm := d.intersect_term_bitmaps(unique_tids) or { return err }
	cand_cnt := int(cand_bm.cardinality())
	if cand_cnt == 0 {
		mut empty_cand := cand_bm
		empty_cand.destroy()
		return empty_eval_result(d.max_containers, true)
	}
	mut scorer := d.new_bm25_scorer(unique_tids) or {
		mut err_cand := cand_bm
		err_cand.destroy()
		return err
	}
	defer {
		unsafe { scorer.terms.free() }
	}
	mut cand_ids := []DocId{cap: cand_cnt}
	unsafe {
		cand_ids.flags.set(.noslices)
	}
	mut it := cand_bm.iter()
	collect_bitmap_ids(mut it, mut cand_ids) or {
		mut err_cand := cand_bm
		err_cand.destroy()
		unsafe { cand_ids.free() }
		return err
	}
	mut done_cand := cand_bm
	done_cand.destroy()

	mut out_bm := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: d.max_containers
	}) or {
		unsafe { cand_ids.free() }
		return err
	}
	mut doc_ids := []DocId{cap: cand_cnt}
	mut scores := []f64{cap: cand_cnt}
	mut mterms := []int{cap: cand_cnt}
	mut pos_lists := [][]int{len: phrase_terms.len}
	mut cursors := []int{len: phrase_terms.len}
	unsafe {
		doc_ids.flags.set(.noslices)
		scores.flags.set(.noslices)
		mterms.flags.set(.noslices)
	}
	defer {
		unsafe {
			pos_lists.free()
			cursors.free()
		}
	}
	for idx, did in cand_ids {
		if (idx & 63) == 0 {
			check_ctx(ctx) or {
				bitmap_destroy_mut(mut out_bm)
				unsafe {
					cand_ids.free()
					doc_ids.free()
					scores.free()
					mterms.free()
				}
				return err
			}
		}
		for mut term in scorer.terms {
			term.advance(did)
		}
		if doc_matches_phrase(did, phrase_terms, deltas, scorer.terms, mut pos_lists, mut cursors) {
			bitmap_add_u32(mut out_bm, u32(did)) or {
				bitmap_destroy_mut(mut out_bm)
				unsafe {
					cand_ids.free()
					doc_ids.free()
					scores.free()
					mterms.free()
				}
				return err
			}
			scored := scorer.score_doc(did) or {
				bitmap_destroy_mut(mut out_bm)
				unsafe {
					cand_ids.free()
					doc_ids.free()
					scores.free()
					mterms.free()
				}
				return err
			}
			doc_ids << did
			scores << scored.score
			mterms << unique_tids.len
		}
	}
	unsafe { cand_ids.free() }
	return EvalResult{
		bitmap:  out_bm
		doc_ids: doc_ids
		scores:  scores
		mterms:  mterms
		has_lex: true
	}
}

fn (d &FullTextData) eval_tag_node(tag_bytes []u8) !EvalResult {
	t_idx := d.find_tag_index_bytes(tag_bytes)
	if t_idx < 0 {
		return empty_eval_result(d.max_containers, false)
	}
	mut bm := clone_bitmap(&d.tags[t_idx].doc_bitmap, d.max_containers)!
	cnt := int(bm.cardinality())
	if cnt == 0 {
		bm.destroy()
		return empty_eval_result(d.max_containers, false)
	}
	mut doc_ids := []DocId{cap: cnt}
	mut scores := []f64{cap: cnt}
	mut mterms := []int{cap: cnt}
	unsafe {
		doc_ids.flags.set(.noslices)
		scores.flags.set(.noslices)
		mterms.flags.set(.noslices)
	}
	mut it := bm.iter()
	collect_bitmap_ids(mut it, mut doc_ids) or {
		bm.destroy()
		unsafe {
			doc_ids.free()
			scores.free()
			mterms.free()
		}
		return err
	}
	for _ in 0 .. doc_ids.len {
		scores << 0.0
		mterms << 0
	}
	return EvalResult{
		bitmap:  bm
		doc_ids: doc_ids
		scores:  scores
		mterms:  mterms
		has_lex: false
	}
}

fn combine_and(mut lhs EvalResult, mut rhs EvalResult) !EvalResult {
	mut bm := lhs.bitmap.intersection(&rhs.bitmap)!
	cnt := int(bm.cardinality())
	if cnt == 0 {
		return EvalResult{
			bitmap:  bm
			doc_ids: []DocId{}
			scores:  []f64{}
			mterms:  []int{}
			has_lex: lhs.has_lex || rhs.has_lex
		}
	}
	mut doc_ids := []DocId{cap: cnt}
	mut scores := []f64{cap: cnt}
	mut mterms := []int{cap: cnt}
	unsafe {
		doc_ids.flags.set(.noslices)
		scores.flags.set(.noslices)
		mterms.flags.set(.noslices)
	}
	mut i := 0
	mut j := 0
	for i < lhs.doc_ids.len && j < rhs.doc_ids.len {
		lid := lhs.doc_ids[i]
		rid := rhs.doc_ids[j]
		if lid == rid {
			doc_ids << lid
			scores << (lhs.scores[i] + rhs.scores[j])
			mterms << (lhs.mterms[i] + rhs.mterms[j])
			i++
			j++
		} else if lid < rid {
			i++
		} else {
			j++
		}
	}
	return EvalResult{
		bitmap:  bm
		doc_ids: doc_ids
		scores:  scores
		mterms:  mterms
		has_lex: lhs.has_lex || rhs.has_lex
	}
}

fn combine_or(mut lhs EvalResult, mut rhs EvalResult) !EvalResult {
	mut bm := lhs.bitmap.union_with(&rhs.bitmap)!
	cnt := int(bm.cardinality())
	if cnt == 0 {
		return EvalResult{
			bitmap:  bm
			doc_ids: []DocId{}
			scores:  []f64{}
			mterms:  []int{}
			has_lex: lhs.has_lex || rhs.has_lex
		}
	}
	mut doc_ids := []DocId{cap: cnt}
	mut scores := []f64{cap: cnt}
	mut mterms := []int{cap: cnt}
	unsafe {
		doc_ids.flags.set(.noslices)
		scores.flags.set(.noslices)
		mterms.flags.set(.noslices)
	}
	mut i := 0
	mut j := 0
	for i < lhs.doc_ids.len && j < rhs.doc_ids.len {
		lid := lhs.doc_ids[i]
		rid := rhs.doc_ids[j]
		if lid == rid {
			doc_ids << lid
			scores << (lhs.scores[i] + rhs.scores[j])
			mterms << (lhs.mterms[i] + rhs.mterms[j])
			i++
			j++
		} else if lid < rid {
			doc_ids << lid
			scores << lhs.scores[i]
			mterms << lhs.mterms[i]
			i++
		} else {
			doc_ids << rid
			scores << rhs.scores[j]
			mterms << rhs.mterms[j]
			j++
		}
	}
	for i < lhs.doc_ids.len {
		doc_ids << lhs.doc_ids[i]
		scores << lhs.scores[i]
		mterms << lhs.mterms[i]
		i++
	}
	for j < rhs.doc_ids.len {
		doc_ids << rhs.doc_ids[j]
		scores << rhs.scores[j]
		mterms << rhs.mterms[j]
		j++
	}
	return EvalResult{
		bitmap:  bm
		doc_ids: doc_ids
		scores:  scores
		mterms:  mterms
		has_lex: lhs.has_lex || rhs.has_lex
	}
}

fn combine_not(mut lhs EvalResult, mut rhs EvalResult) !EvalResult {
	mut bm := lhs.bitmap.difference(&rhs.bitmap)!
	cnt := int(bm.cardinality())
	if cnt == 0 {
		return EvalResult{
			bitmap:  bm
			doc_ids: []DocId{}
			scores:  []f64{}
			mterms:  []int{}
			has_lex: lhs.has_lex
		}
	}
	mut doc_ids := []DocId{cap: cnt}
	mut scores := []f64{cap: cnt}
	mut mterms := []int{cap: cnt}
	unsafe {
		doc_ids.flags.set(.noslices)
		scores.flags.set(.noslices)
		mterms.flags.set(.noslices)
	}
	for i in 0 .. lhs.doc_ids.len {
		did := lhs.doc_ids[i]
		if bm.contains(u32(did)) {
			doc_ids << did
			scores << lhs.scores[i]
			mterms << lhs.mterms[i]
		}
	}
	return EvalResult{
		bitmap:  bm
		doc_ids: doc_ids
		scores:  scores
		mterms:  mterms
		has_lex: lhs.has_lex
	}
}

fn (d &FullTextData) eval_node(ctx &bctx.Context, q &Query, idx int) !EvalResult {
	node := q.nodes[idx]
	match node.kind {
		.term_q {
			slice := q.text_buf[node.text_off..node.text_off + node.text_len]
			return d.eval_term_node(ctx, slice)
		}
		.phrase_q {
			slice := q.text_buf[node.text_off..node.text_off + node.text_len]
			return d.eval_phrase_node(ctx, slice)
		}
		.tag_q {
			slice := q.text_buf[node.text_off..node.text_off + node.text_len]
			return d.eval_tag_node(slice)
		}
		.and_q {
			mut lhs := d.eval_node(ctx, q, node.left)!
			defer {
				lhs.destroy()
			}
			mut rhs := d.eval_node(ctx, q, node.right)!
			defer {
				rhs.destroy()
			}
			return combine_and(mut lhs, mut rhs)
		}
		.or_q {
			mut lhs := d.eval_node(ctx, q, node.left)!
			defer {
				lhs.destroy()
			}
			mut rhs := d.eval_node(ctx, q, node.right)!
			defer {
				rhs.destroy()
			}
			return combine_or(mut lhs, mut rhs)
		}
		.not_q {
			mut lhs := d.eval_node(ctx, q, node.left)!
			defer {
				lhs.destroy()
			}
			mut rhs := d.eval_node(ctx, q, node.right)!
			defer {
				rhs.destroy()
			}
			return combine_not(mut lhs, mut rhs)
		}
		.unset {
			return errors.new_literal(err_invalid_query, .invalid_input, 'unset query node')
		}
	}
}

fn worst_first_asc(a SearchHit, b SearchHit) int {
	// Inverted order: lower score first, then higher doc_id first.
	if a.score < b.score {
		return -1
	}
	if a.score > b.score {
		return 1
	}
	if a.doc_id == b.doc_id {
		return 0
	}
	return if a.doc_id > b.doc_id { -1 } else { 1 }
}

fn worst_first_desc(a SearchHit, b SearchHit) int {
	// Inverted order: lower score first, then lower doc_id first.
	if a.score < b.score {
		return -1
	}
	if a.score > b.score {
		return 1
	}
	if a.doc_id == b.doc_id {
		return 0
	}
	return if a.doc_id < b.doc_id { -1 } else { 1 }
}

fn (d &FullTextData) finalize_eval_result(ctx &bctx.Context, mut er EvalResult, opts SearchOptions, rev u64) !SearchResult {
	n := er.doc_ids.len
	if n == 0 {
		return SearchResult{
			hits:        []SearchHit{}
			matched:     0
			evaluated:   0
			exact_count: true
			rev:         rev
			initialized: true
		}
	}
	cap_k := if opts.top_k < n { opts.top_k } else { n }
	cmp_fn := if d.ranker.tie_break == .doc_id_asc { worst_first_asc } else { worst_first_desc }
	mut heap := tree.new_heap[SearchHit](tree.HeapConfig{
		initial_cap: cap_k
		max_cap:     cap_k
	}, cmp_fn)!
	defer {
		heap.destroy()
	}
	mut total_matched := 0
	for i in 0 .. n {
		if (i & 63) == 0 {
			check_ctx(ctx)!
		}
		score := if er.has_lex { er.scores[i] } else { 1.0 }
		if !math.is_finite(score) {
			return errors.new_literal(err_invalid_query, .invalid_input, 'non-finite search score')
		}
		if opts.threshold == .min_score && score < opts.min_score {
			continue
		}
		total_matched++
		hit := SearchHit{
			doc_id:        er.doc_ids[i]
			score:         score
			matched_terms: er.mterms[i]
		}
		if heap.len() < cap_k {
			heap.push(hit)!
		} else {
			top := heap.peek() or { break }
			c := d.ranker.compare_hits(hit, top)!
			if c < 0 {
				_ = heap.pop() or { break }
				heap.push(hit)!
			}
		}
	}
	k := heap.len()
	mut hits := []SearchHit{len: k, cap: k}
	for i := k - 1; i >= 0; i-- {
		hits[i] = heap.pop() or {
			unsafe { hits.free() }
			return errors.new_literal(err_corrupt, .corrupt, 'unexpected empty heap')
		}
	}
	return SearchResult{
		hits:        hits
		matched:     total_matched
		evaluated:   n
		exact_count: true
		rev:         rev
		initialized: true
	}
}

fn (d &FullTextData) search_query_data(ctx &bctx.Context, q &Query, opts SearchOptions, rev u64) !SearchResult {
	check_ctx(ctx)!
	opts.validate()!
	if !q.initialized || q.nodes.len == 0 {
		return errors.new_literal(err_uninitialized, .invalid_input, 'query is uninitialized')
	}
	if q.nodes.len > d.query_limits.max_nodes || q.depth() > d.query_limits.max_depth
		|| q.text_buf.len > d.query_limits.max_text_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'query exceeds index query_limits')
	}
	if opts.count_mode == .top_k_upper_bound && d.ranker.params.idf_mode == .lucene_non_negative {
		mut or_tids := []int{cap: q.nodes.len}
		unsafe { or_tids.flags.set(.noslices) }
		is_pure_or := d.try_extract_pure_or_terms(q, q.root, mut or_tids) or {
			unsafe { or_tids.free() }
			return err
		}
		if is_pure_or != 0 {
			res := d.search_bmw_disjunctive(ctx, or_tids, unsafe { nil }, false, opts,
				rev) or {
				unsafe { or_tids.free() }
				return err
			}
			unsafe { or_tids.free() }
			return res
		}
		unsafe { or_tids.free() }
	}
	mut er := d.eval_node(ctx, q, q.root)!
	defer {
		er.destroy()
	}
	return d.finalize_eval_result(ctx, mut er, opts, rev)
}

fn (d &FullTextData) search_text_impl(ctx &bctx.Context, raw_query string, mode MultiTermMode, allow_ids &bitset.Bitmap, use_filter bool, opts SearchOptions, rev u64) !SearchResult {
	check_ctx(ctx)!
	if mode == .unset {
		return errors.new_literal(err_invalid_query, .invalid_input, 'multi_term mode is unset')
	}
	opts.validate()!
	if raw_query.len > d.query_limits.max_text_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'query text exceeds index query_limits')
	}
	validate_utf8_str(raw_query)!
	if use_filter && (allow_ids == unsafe { nil } || !allow_ids.is_valid()) {
		return errors.new_literal(err_uninitialized, .invalid_input, 'allow_ids bitmap is uninitialized')
	}
	mut ts := d.az.analyze(raw_query) or { return map_analyzer_err(err) }
	defer {
		ts.destroy()
	}
	if ts.len() == 0 {
		return SearchResult{
			hits:        []SearchHit{}
			matched:     0
			evaluated:   0
			exact_count: true
			rev:         rev
			initialized: true
		}
	}
	mut unique_tids := []int{cap: ts.len()}
	unsafe {
		unique_tids.flags.set(.noslices)
	}
	defer {
		unsafe { unique_tids.free() }
	}
	for i in 0 .. ts.len() {
		tb := ts.term_bytes(i)!
		t_idx := d.find_term_index_bytes(tb)
		if t_idx < 0 {
			if mode == .all_terms {
				return SearchResult{
					hits:        []SearchHit{}
					matched:     0
					evaluated:   0
					exact_count: true
					rev:         rev
					initialized: true
				}
			}
			continue
		}
		if !contains_int(unique_tids, t_idx) {
			unique_tids << t_idx
		}
	}
	if unique_tids.len == 0 {
		return SearchResult{
			hits:        []SearchHit{}
			matched:     0
			evaluated:   0
			exact_count: true
			rev:         rev
			initialized: true
		}
	}

	if mode == .any_term && opts.count_mode == .top_k_upper_bound
		&& d.ranker.params.idf_mode == .lucene_non_negative
		&& unique_tids.len <= bmw_max_query_terms {
		return d.search_bmw_disjunctive(ctx, unique_tids, allow_ids, use_filter, opts,
			rev)
	}

	mut cand_bm := bitset.Bitmap{}
	if mode == .all_terms {
		cand_bm = d.intersect_term_bitmaps(unique_tids)!
	} else {
		cand_bm = clone_bitmap(&d.terms[unique_tids[0]].doc_bitmap, d.max_containers)!
		for i := 1; i < unique_tids.len; i++ {
			bitmap_union_mut(mut cand_bm, &d.terms[unique_tids[i]].doc_bitmap) or {
				bitmap_destroy_mut(mut cand_bm)
				return err
			}
		}
	}
	if use_filter {
		bitmap_intersect_mut(mut cand_bm, allow_ids) or {
			bitmap_destroy_mut(mut cand_bm)
			return err
		}
	}
	cnt := int(cand_bm.cardinality())
	if cnt == 0 {
		cand_bm.destroy()
		return SearchResult{
			hits:        []SearchHit{}
			matched:     0
			evaluated:   0
			exact_count: true
			rev:         rev
			initialized: true
		}
	}
	mut scorer := d.new_bm25_scorer(unique_tids) or {
		cand_bm.destroy()
		return err
	}
	defer {
		unsafe { scorer.terms.free() }
	}
	mut doc_ids := []DocId{cap: cnt}
	mut scores := []f64{cap: cnt}
	mut mterms := []int{cap: cnt}
	unsafe {
		doc_ids.flags.set(.noslices)
		scores.flags.set(.noslices)
		mterms.flags.set(.noslices)
	}
	mut it := cand_bm.iter()
	collect_bitmap_ids(mut it, mut doc_ids) or {
		cand_bm.destroy()
		unsafe {
			doc_ids.free()
			scores.free()
			mterms.free()
		}
		return err
	}
	for idx, did in doc_ids {
		if (idx & 63) == 0 {
			check_ctx(ctx) or {
				cand_bm.destroy()
				unsafe {
					doc_ids.free()
					scores.free()
					mterms.free()
				}
				return err
			}
		}
		scored := scorer.score_doc(did) or {
			cand_bm.destroy()
			unsafe {
				doc_ids.free()
				scores.free()
				mterms.free()
			}
			return err
		}
		scores << scored.score
		mterms << scored.matched
	}
	mut er := EvalResult{
		bitmap:  cand_bm
		doc_ids: doc_ids
		scores:  scores
		mterms:  mterms
		has_lex: true
	}
	defer {
		er.destroy()
	}
	return d.finalize_eval_result(ctx, mut er, opts, rev)
}

fn (d &FullTextData) search_text_data(ctx &bctx.Context, raw_query string, mode MultiTermMode, opts SearchOptions, rev u64) !SearchResult {
	return d.search_text_impl(ctx, raw_query, mode, unsafe { nil }, false, opts, rev)
}

fn (d &FullTextData) search_text_filtered_data(ctx &bctx.Context, raw_query string, mode MultiTermMode, allow_ids &bitset.Bitmap, opts SearchOptions, rev u64) !SearchResult {
	return d.search_text_impl(ctx, raw_query, mode, allow_ids, true, opts, rev)
}
