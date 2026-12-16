// Block-Max WAND (Ding & Suel 2011) top-k disjunctive BM25 retrieval for .lucene_non_negative
// under explicit opt-in CountMode.top_k_upper_bound.
// Preserves bit-exact BM25 scores, original term summation order, and deterministic tie-breaking
// against finalize_eval_result while skipping blocks provably unable to enter the top-k heap.
module fulltext

import base.context as bctx
import base.errors
import collections.bitset
import collections.tree
import math

// bmw_score_term_fast matches Ranker.score_term bit-for-bit using a precomputed idf_val.
@[inline]
fn bmw_score_term_fast(idf_val f64, term_freq int, doc_len int, avg_doc_len f64, k1 f64, b f64) f64 {
	tf := f64(term_freq)
	dl := f64(doc_len)
	dl_norm := 1.0 - b + b * dl / avg_doc_len
	if k1 > 1.0 {
		return idf_val * (tf * (1.0 + 1.0 / k1)) / (tf / k1 + dl_norm)
	}
	return idf_val * (tf * (k1 + 1.0)) / (tf + k1 * dl_norm)
}

const bmw_max_query_terms = 1024

// bmw_safe_upper_bound computes a provably conservative FP upper bound for a non-negative
// BM25 term contribution over a block with maximum term frequency max_tf and minimum
// document-length-to-tf ratio (min_dl_num / min_dl_den) across a query with num_terms terms.
// Uses the scaled 1/k1 formula for k1 > 1.0 (avoiding overflow on large k1 such as 1e308),
// applies a term-count-dependent Higham FP margin for num_terms <= bmw_max_query_terms,
// and returns +Inf (disabling pruning) if any intermediate becomes non-finite.
@[inline]
fn bmw_safe_upper_bound(idf_val f64, max_tf int, min_dl_num int, min_dl_den int, avg_doc_len f64, k1 f64, b f64, num_terms int) f64 {
	if idf_val <= 0.0 || max_tf <= 0 || min_dl_den <= 0 {
		return 0.0
	}
	mut raw := idf_val
	if k1 > 1.0 {
		ratio := f64(min_dl_num) / f64(min_dl_den)
		denom := 1.0 / k1 + (1.0 - b) / f64(max_tf) + (b / avg_doc_len) * ratio
		if !math.is_finite(denom) || denom <= 0.0 {
			return math.inf(1)
		}
		raw = idf_val * (1.0 + 1.0 / k1) / denom
	} else if k1 > 0.0 {
		ratio := f64(min_dl_num) / f64(min_dl_den)
		denom := 1.0 + (k1 * (1.0 - b)) / f64(max_tf) + (k1 * b / avg_doc_len) * ratio
		if !math.is_finite(denom) || denom <= 0.0 {
			return math.inf(1)
		}
		raw = idf_val * (k1 + 1.0) / denom
	}
	if !math.is_finite(raw) || raw < 0.0 {
		return math.inf(1)
	}
	margin := 1.0 + 1e-11 + f64(num_terms) * 1e-13
	res := raw * margin + 1e-300
	if !math.is_finite(res) {
		return math.inf(1)
	}
	return res
}

struct BmwCursor {
mut:
	t_idx       int
	orig_idx    int
	pos         int
	n           int
	blk         int
	n_blocks    int
	cur_doc     DocId
	idf_val     f64
	term_ub     f64
	cached_blk  int
	cached_ub   f64
	cached_bmax DocId
}

@[inline]
fn bmw_advance_block_to(blocks []PostingBlock, start_blk int, target DocId) int {
	nb := blocks.len
	mut b := start_blk
	if b >= nb {
		return nb
	}
	if blocks[b].max_doc_id >= target {
		return b
	}
	// Galloping block skip followed by binary search on blocks[].max_doc_id.
	mut step := 1
	mut lo := b
	mut hi := b + 1
	for hi < nb && blocks[hi].max_doc_id < target {
		lo = hi
		if step > (nb - hi) / 2 {
			hi = nb
			break
		}
		step *= 2
		hi += step
	}
	if hi > nb {
		hi = nb
	}
	mut l := lo + 1
	mut r := hi
	for l < r {
		mid := l + (r - l) / 2
		if blocks[mid].max_doc_id < target {
			l = mid + 1
		} else {
			r = mid
		}
	}
	return l
}

fn bmw_advance_cursor_to(d &FullTextData, mut cur BmwCursor, target DocId) {
	if cur.pos >= cur.n || cur.cur_doc >= target {
		return
	}
	t := &d.terms[cur.t_idx]
	b := bmw_advance_block_to(t.blocks, cur.blk, target)
	if b >= cur.n_blocks {
		cur.pos = cur.n
		cur.blk = cur.n_blocks
		cur.cur_doc = max_u32
		return
	}
	cur.blk = b
	blk_lo := b * bmw_block_size
	blk_hi := if blk_lo + bmw_block_size < cur.n { blk_lo + bmw_block_size } else { cur.n }
	mut l := if cur.pos > blk_lo { cur.pos } else { blk_lo }
	mut r := blk_hi
	for l < r {
		mid := l + (r - l) / 2
		if t.postings[mid].doc_id < target {
			l = mid + 1
		} else {
			r = mid
		}
	}
	cur.pos = l
	if cur.pos >= cur.n {
		cur.blk = cur.n_blocks
		cur.cur_doc = max_u32
	} else {
		cur.blk = cur.pos / bmw_block_size
		cur.cur_doc = t.postings[cur.pos].doc_id
	}
}

fn bmw_step_cursor_one(d &FullTextData, mut cur BmwCursor) {
	cur.pos++
	if cur.pos >= cur.n {
		cur.blk = cur.n_blocks
		cur.cur_doc = max_u32
	} else {
		cur.blk = cur.pos / bmw_block_size
		cur.cur_doc = d.terms[cur.t_idx].postings[cur.pos].doc_id
	}
}

fn sort_cursor_order(cursors []BmwCursor, mut order []int, active int) {
	for i := 1; i < active; i++ {
		key := order[i]
		key_doc := cursors[key].cur_doc
		mut j := i - 1
		for j >= 0 && cursors[order[j]].cur_doc > key_doc {
			order[j + 1] = order[j]
			j--
		}
		order[j + 1] = key
	}
}

// search_bmw_disjunctive executes exact bit-for-bit top-k BM25 disjunctive retrieval over
// unique_tids using Block-Max WAND. Caller guarantees idf_mode == .lucene_non_negative and
// opts.count_mode == .top_k_upper_bound.
fn (d &FullTextData) search_bmw_disjunctive(ctx &bctx.Context, unique_tids []int, allow_ids &bitset.Bitmap, use_filter bool, opts SearchOptions, rev u64) !SearchResult {
	m := unique_tids.len
	n_docs := d.live_doc_count
	if m == 0 || n_docs == 0 || d.total_tokens == 0 {
		return SearchResult{
			hits:        []SearchHit{}
			matched:     0
			evaluated:   0
			exact_count: true
			rev:         rev
			initialized: true
		}
	}
	if use_filter && allow_ids.cardinality() == 0 {
		return SearchResult{
			hits:        []SearchHit{}
			matched:     0
			evaluated:   0
			exact_count: true
			rev:         rev
			initialized: true
		}
	}

	avgdl := f64(d.total_tokens) / f64(n_docs)
	k1 := d.ranker.params.k1
	b := d.ranker.params.b

	mut cursors := []BmwCursor{cap: m}
	mut order := []int{cap: m}
	mut eval_orig := []int{cap: m}
	unsafe {
		cursors.flags.set(.noslices)
		order.flags.set(.noslices)
		eval_orig.flags.set(.noslices)
	}
	defer {
		unsafe {
			if cursors.cap > 0 {
				cursors.free()
			}
			if order.cap > 0 {
				order.free()
			}
			if eval_orig.cap > 0 {
				eval_orig.free()
			}
		}
	}

	mut sum_df := u64(0)
	for orig_idx, t_idx in unique_tids {
		t := &d.terms[t_idx]
		plen := t.postings.len
		if plen == 0 || t.blocks.len == 0 {
			continue
		}
		df := int(t.doc_bitmap.cardinality())
		if df <= 0 {
			continue
		}
		sum_df += u64(df)
		idf_val := d.ranker.idf(df, n_docs)!
		mut term_ub := 0.0
		for blk in t.blocks {
			ub := bmw_safe_upper_bound(idf_val, blk.max_tf, blk.min_dl_num, blk.min_dl_den,
				avgdl, k1, b, m)
			if math.is_nan(ub) || ub > term_ub {
				term_ub = if math.is_nan(ub) { math.inf(1) } else { ub }
			}
		}
		c_idx := cursors.len
		cursors << BmwCursor{
			t_idx:       t_idx
			orig_idx:    orig_idx
			pos:         0
			n:           plen
			blk:         0
			n_blocks:    t.blocks.len
			cur_doc:     t.postings[0].doc_id
			idf_val:     idf_val
			term_ub:     term_ub
			cached_blk:  -1
			cached_ub:   0.0
			cached_bmax: 0
		}
		order << c_idx
	}

	mut active := cursors.len
	if active == 0 {
		return SearchResult{
			hits:        []SearchHit{}
			matched:     0
			evaluated:   0
			exact_count: true
			rev:         rev
			initialized: true
		}
	}

	// Guaranteed upper bound on post-threshold matched docs:
	// exact_total_matched <= min(live_doc_count, sum_df, allow_ids.cardinality()).
	mut ub_matched := if sum_df < u64(n_docs) { sum_df } else { u64(n_docs) }
	if use_filter {
		ac := allow_ids.cardinality()
		if ac < ub_matched {
			ub_matched = ac
		}
	}

	ub_cap := if ub_matched > u64(max_int) { max_int } else { int(ub_matched) }
	cap_k := if opts.top_k < ub_cap { opts.top_k } else { ub_cap }
	cmp_fn := if d.ranker.tie_break == .doc_id_asc { worst_first_asc } else { worst_first_desc }
	mut heap := tree.new_heap[SearchHit](tree.HeapConfig{
		initial_cap: cap_k
		max_cap:     cap_k
	}, cmp_fn)!
	defer {
		heap.destroy()
	}

	mut thr := if opts.threshold == .min_score { opts.min_score } else { -1.0 }
	mut iter_steps := 0
	mut docs_eval := 0

	for active > 0 {
		iter_steps++
		if (iter_steps & 255) == 0 {
			check_ctx(ctx)!
		}
		sort_cursor_order(cursors, mut order, active)

		// Step 1: WAND pivot selection — stop as soon as ub_sum >= thr (strictly preserve ties!).
		mut ub_sum := 0.0
		mut p := -1
		for i in 0 .. active {
			ub_sum += cursors[order[i]].term_ub
			if ub_sum >= thr {
				p = i
				break
			}
		}
		if p < 0 {
			break
		}
		pivot_doc := cursors[order[p]].cur_doc
		for p + 1 < active && cursors[order[p + 1]].cur_doc == pivot_doc {
			p++
		}

		// Step 2: Block-Max upper bound check at pivot_doc across cursors[0..p].
		mut bm_sum := 0.0
		mut min_bmax := max_u32
		for i in 0 .. p + 1 {
			c_idx := order[i]
			t := &d.terms[cursors[c_idx].t_idx]
			b_idx := bmw_advance_block_to(t.blocks, cursors[c_idx].blk, pivot_doc)
			if b_idx < cursors[c_idx].n_blocks {
				if cursors[c_idx].cached_blk != b_idx {
					blk := t.blocks[b_idx]
					cursors[c_idx].cached_blk = b_idx
					cursors[c_idx].cached_ub = bmw_safe_upper_bound(cursors[c_idx].idf_val,
						blk.max_tf, blk.min_dl_num, blk.min_dl_den, avgdl, k1, b, m)
					cursors[c_idx].cached_bmax = blk.max_doc_id
				}
				bm_sum += cursors[c_idx].cached_ub
				if cursors[c_idx].cached_bmax < min_bmax {
					min_bmax = cursors[c_idx].cached_bmax
				}
			}
		}

		if bm_sum < thr {
			// Safe shallow block skip: neither any doc < pivot_doc nor any doc in
			// [pivot_doc .. next_doc - 1] can achieve score >= thr!
			mut next_doc := max_u32
			if min_bmax < max_u32 {
				next_doc = min_bmax + 1
			}
			if p + 1 < active && cursors[order[p + 1]].cur_doc < next_doc {
				next_doc = cursors[order[p + 1]].cur_doc
			}
			if next_doc <= pivot_doc {
				if pivot_doc == max_u32 {
					break
				}
				next_doc = pivot_doc + 1
			}
			for i in 0 .. p + 1 {
				c_idx := order[i]
				bmw_advance_cursor_to(d, mut cursors[c_idx], next_doc)
			}
		} else if cursors[order[0]].cur_doc < pivot_doc {
			// Align earlier cursors in 0..p up to pivot_doc before scoring.
			for i in 0 .. p + 1 {
				c_idx := order[i]
				if cursors[c_idx].cur_doc < pivot_doc {
					bmw_advance_cursor_to(d, mut cursors[c_idx], pivot_doc)
				}
			}
		} else {
			// All cursors in 0..p sit on pivot_doc. Evaluate exact BM25 in original term order!
			if !use_filter || allow_ids.contains(u32(pivot_doc)) {
				docs_eval++
				eval_orig.clear()
				for i in 0 .. p + 1 {
					eval_orig << order[i]
				}
				// Insertion sort matching cursors by orig_idx ascending for bit-exact FP sum order.
				for i := 1; i < eval_orig.len; i++ {
					key := eval_orig[i]
					key_o := cursors[key].orig_idx
					mut j := i - 1
					for j >= 0 && cursors[eval_orig[j]].orig_idx > key_o {
						eval_orig[j + 1] = eval_orig[j]
						j--
					}
					eval_orig[j + 1] = key
				}
				mut s := 0.0
				for c_idx in eval_orig {
					cur := cursors[c_idx]
					pe := d.terms[cur.t_idx].postings[cur.pos]
					term_score := bmw_score_term_fast(cur.idf_val, pe.tf, pe.doc_len,
						avgdl, k1, b)
					if !math.is_finite(term_score) {
						return errors.new_literal(err_invalid_query, .invalid_input, 'non-finite search score')
					}
					s += term_score
				}
				if !math.is_finite(s) {
					return errors.new_literal(err_invalid_query, .invalid_input, 'non-finite search score')
				}
				if !(opts.threshold == .min_score && s < opts.min_score) {
					hit := SearchHit{
						doc_id:        pivot_doc
						score:         s
						matched_terms: p + 1
					}
					if heap.len() < cap_k {
						heap.push(hit)!
						if heap.len() == cap_k {
							if top := heap.peek() {
								thr = if opts.threshold == .min_score && opts.min_score > top.score {
									opts.min_score
								} else {
									top.score
								}
							}
						}
					} else if top := heap.peek() {
						c := d.ranker.compare_hits(hit, top)!
						if c < 0 {
							_ = heap.pop() or { break }
							heap.push(hit)!
							if new_top := heap.peek() {
								thr = if opts.threshold == .min_score
									&& opts.min_score > new_top.score {
									opts.min_score
								} else {
									new_top.score
								}
							}
						}
					}
				}
			}
			for i in 0 .. p + 1 {
				c_idx := order[i]
				bmw_step_cursor_one(d, mut cursors[c_idx])
			}
		}

		// Compact exhausted cursors out of order[0..active].
		mut write_i := 0
		for i in 0 .. active {
			c_idx := order[i]
			if cursors[c_idx].pos < cursors[c_idx].n {
				order[write_i] = c_idx
				write_i++
			}
		}
		active = write_i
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
		matched:     int(ub_matched)
		evaluated:   docs_eval
		exact_count: false
		rev:         rev
		initialized: true
	}
}

// try_extract_pure_or_terms returns 1 and fills out_tids with strictly unique live term
// indices (in left-to-right AST order) iff q is a left-deep pure disjunctive OR tree of
// single-token term_q leaves with no duplicate terms and <= bmw_max_query_terms terms.
// Restricting to left-deep OR trees preserves exact combine_or FP parenthesization ((t0+t1)+t2)...
// Returns !int (0 or 1) rather than !bool to avoid V 0.5.3 -gc none memdup (vlang/v#33658).
fn (d &FullTextData) try_extract_pure_or_terms(q &Query, idx int, mut out_tids []int) !int {
	node := q.nodes[idx]
	match node.kind {
		.or_q {
			// Decline right-nested OR trees (e.g. a OR (b OR c)) so FP addition parenthesization
			// matches eval_node bit-for-bit without changing rounding order.
			if q.nodes[node.right].kind != .term_q {
				return 0
			}
			l_ok := d.try_extract_pure_or_terms(q, node.left, mut out_tids)!
			if l_ok == 0 {
				return 0
			}
			return d.try_extract_pure_or_terms(q, node.right, mut out_tids)
		}
		.term_q {
			slice := q.text_buf[node.text_off..node.text_off + node.text_len]
			mut ts := d.az.analyze_bytes(slice) or { return map_analyzer_err(err) }
			defer {
				ts.destroy()
			}
			if ts.len() == 0 {
				return 1
			}
			if ts.len() > 1 {
				return 0
			}
			tb := ts.term_bytes(0)!
			t_idx := d.find_term_index_bytes(tb)
			if t_idx < 0 {
				return 1
			}
			if contains_int(out_tids, t_idx) || out_tids.len >= bmw_max_query_terms {
				return 0
			}
			out_tids << t_idx
			return 1
		}
		else {
			return 0
		}
	}
}

// verify_all_block_bounds checks every posting block's conservative upper bound against
// the true maximum BM25 score inside that block. Returns 1 if all pass, 0 otherwise.
fn (d &FullTextData) verify_all_block_bounds() !int {
	n_docs := d.live_doc_count
	if n_docs == 0 || d.total_tokens == 0 || d.ranker.params.idf_mode != .lucene_non_negative {
		return 1
	}
	avgdl := f64(d.total_tokens) / f64(n_docs)
	k1 := d.ranker.params.k1
	b := d.ranker.params.b
	for t in d.terms {
		if !t.live || t.postings.len == 0 {
			continue
		}
		df := int(t.doc_bitmap.cardinality())
		idf_val := d.ranker.idf(df, n_docs)!
		expected_blocks := (t.postings.len + bmw_block_size - 1) / bmw_block_size
		if t.blocks.len != expected_blocks {
			return 0
		}
		for bi, blk in t.blocks {
			lo := bi * bmw_block_size
			hi := if lo + bmw_block_size < t.postings.len {
				lo + bmw_block_size
			} else {
				t.postings.len
			}
			if t.postings[hi - 1].doc_id != blk.max_doc_id {
				return 0
			}
			ub := bmw_safe_upper_bound(idf_val, blk.max_tf, blk.min_dl_num, blk.min_dl_den,
				avgdl, k1, b, 1)
			for pi in lo .. hi {
				pe := t.postings[pi]
				exact := d.ranker.score_term(pe.tf, pe.doc_len, avgdl, df, n_docs)!
				if exact > ub {
					return 0
				}
			}
		}
	}
	return 1
}
