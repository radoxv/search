module search

import base.errors
import collections.hash
import math
import search.fulltext
import search.vector

struct FusionCandidate {
mut:
	id            u32
	lexical_rank  int
	lexical_score f64
	vector_rank   int
	vector_dist   f64
	fused_score   f64
}

fn next_pow2_at_least_4(n int) int {
	mut p := 4
	for p < n && p < 1073741824 {
		p *= 2
	}
	return p
}

fn compare_fusion_candidates(a FusionCandidate, b FusionCandidate, tie_break TieBreakPolicy) int {
	if a.fused_score > b.fused_score {
		return -1
	}
	if a.fused_score < b.fused_score {
		return 1
	}
	if a.id == b.id {
		return 0
	}
	return match tie_break {
		.id_asc {
			if a.id < b.id { -1 } else { 1 }
		}
		.id_desc {
			if a.id > b.id { -1 } else { 1 }
		}
		.unset {
			0
		}
	}
}

fn sort_fusion_candidates(mut arr []FusionCandidate, tie_break TieBreakPolicy) {
	n := arr.len
	if n <= 1 {
		return
	}
	// In-place heapsort: O(n log n) worst-case with zero allocations.
	for start := (n - 2) / 2; start >= 0; start-- {
		sift_down_candidates(mut arr, start, n - 1, tie_break)
	}
	for end := n - 1; end > 0; end-- {
		tmp := arr[0]
		arr[0] = arr[end]
		arr[end] = tmp
		sift_down_candidates(mut arr, 0, end - 1, tie_break)
	}
}

fn sift_down_candidates(mut arr []FusionCandidate, start int, end int, tie_break TieBreakPolicy) {
	mut root := start
	for root * 2 + 1 <= end {
		child := root * 2 + 1
		mut swap_idx := root
		if compare_fusion_candidates(arr[swap_idx], arr[child], tie_break) < 0 {
			swap_idx = child
		}
		if child + 1 <= end && compare_fusion_candidates(arr[swap_idx], arr[child + 1], tie_break) < 0 {
			swap_idx = child + 1
		}
		if swap_idx == root {
			return
		}
		tmp := arr[root]
		arr[root] = arr[swap_idx]
		arr[swap_idx] = tmp
		root = swap_idx
	}
}

fn evaluate_at_k_impl(retrieved_ids []u32, relevant_ids []u32, k int) !EvalReport {
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	limit := if retrieved_ids.len < k { retrieved_ids.len } else { k }
	rel_pow2 := next_pow2_at_least_4(relevant_ids.len * 2)
	mut rel_set := hash.new_hash_map[u64, u8](hash.HashMapConfig{
		initial_cap:  rel_pow2
		max_cap:      rel_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{
			k0: u64(0x243f6a8885a308d3)
			k1: u64(0x13198a2e03707344)
		}
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		rel_set.destroy()
	}
	for id in relevant_ids {
		if id == 0 {
			return errors.new_literal(err_invalid_id, .invalid_input, 'relevant id must be non-zero')
		}
		if rel_set.contains(u64(id)) {
			return errors.new_literal(err_duplicate_id, .conflict, 'duplicate id in relevant_ids')
		}
		rel_set.set(u64(id), u8(1))!
	}

	ret_pow2 := next_pow2_at_least_4(limit * 2)
	mut ret_set := hash.new_hash_map[u64, u8](hash.HashMapConfig{
		initial_cap:  ret_pow2
		max_cap:      ret_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{
			k0: u64(0xa4093822299f31d0)
			k1: u64(0x082efa98ec4e6c89)
		}
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		ret_set.destroy()
	}
	mut hit_count := 0
	for i in 0 .. limit {
		id := retrieved_ids[i]
		if id == 0 {
			return errors.new_literal(err_invalid_id, .invalid_input, 'retrieved id must be non-zero')
		}
		if ret_set.contains(u64(id)) {
			return errors.new_literal(err_duplicate_id, .conflict, 'duplicate id in retrieved_ids')
		}
		ret_set.set(u64(id), u8(1))!
		if rel_set.contains(u64(id)) {
			hit_count++
		}
	}
	recall := if relevant_ids.len == 0 {
		if retrieved_ids.len == 0 { 1.0 } else { 0.0 }
	} else {
		f64(hit_count) / f64(relevant_ids.len)
	}
	precision := f64(hit_count) / f64(k)
	return EvalReport{
		recall_at_k:    recall
		precision_at_k: precision
		hit_count:      hit_count
		k:              k
		relevant_count: relevant_ids.len
	}
}

fn fuse_impl(lexical []fulltext.SearchHit, dense []vector.Neighbor, k int, cfg FusionConfig) !HybridResult {
	cfg.validate()!
	if k < 1 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'k must be >= 1')
	}
	total_in := lexical.len + dense.len
	if total_in == 0 {
		return HybridResult{
			hits:        []HybridHit{}
			initialized: true
		}
	}
	pow2 := next_pow2_at_least_4(total_in * 2)
	mut id_to_idx := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  pow2
		max_cap:      pow2
		max_load_num: 3
		max_load_den: 4
		seed:         hash.HashSeed{
			k0: u64(0x517cc1b727220a95)
			k1: u64(0x9e3779b97f4a7c15)
		}
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		id_to_idx.destroy()
	}

	mut cands := []FusionCandidate{cap: total_in}
	cands.flags.set(.noslices)
	defer {
		unsafe {
			cands.free()
		}
	}

	mut min_l := 0.0
	mut max_l := 0.0
	for i in 0 .. lexical.len {
		h := lexical[i]
		if h.doc_id == 0 {
			return errors.new_literal(err_invalid_id, .invalid_input, 'lexical hit doc_id must be non-zero')
		}
		if math.is_nan(h.score) || math.is_inf(h.score, 0) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'lexical hit score must be finite')
		}
		did := u64(h.doc_id)
		if id_to_idx.contains(did) {
			return errors.new_literal(err_duplicate_id, .conflict, 'duplicate doc_id in lexical hits')
		}
		if i == 0 || h.score < min_l {
			min_l = h.score
		}
		if i == 0 || h.score > max_l {
			max_l = h.score
		}
		idx := cands.len
		cands << FusionCandidate{
			id:            u32(h.doc_id)
			lexical_rank:  i + 1
			lexical_score: h.score
		}
		id_to_idx.set(did, idx)!
	}

	mut min_d := 0.0
	mut max_d := 0.0
	for i in 0 .. dense.len {
		n := dense[i]
		if n.id == 0 {
			return errors.new_literal(err_invalid_id, .invalid_input, 'vector neighbor id must be non-zero')
		}
		if math.is_nan(n.distance) || math.is_inf(n.distance, 0) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'vector neighbor distance must be finite')
		}
		if i == 0 || n.distance < min_d {
			min_d = n.distance
		}
		if i == 0 || n.distance > max_d {
			max_d = n.distance
		}
		vid := u64(n.id)
		if existing := id_to_idx.get(vid) {
			if cands[existing].vector_rank != 0 {
				return errors.new_literal(err_duplicate_id, .conflict, 'duplicate id in vector neighbors')
			}
			cands[existing].vector_rank = i + 1
			cands[existing].vector_dist = n.distance
		} else {
			idx := cands.len
			cands << FusionCandidate{
				id:          u32(n.id)
				vector_rank: i + 1
				vector_dist: n.distance
			}
			id_to_idx.set(vid, idx)!
		}
	}

	span_l := max_l - min_l
	span_d := max_d - min_d
	half_span_l := max_l * 0.5 - min_l * 0.5
	half_span_d := max_d * 0.5 - min_d * 0.5
	for i in 0 .. cands.len {
		c := cands[i]
		mut score := 0.0
		match cfg.mode {
			.rrf {
				lex_part := if c.lexical_rank > 0 {
					cfg.lexical_weight / (cfg.rrf_k + f64(c.lexical_rank))
				} else {
					0.0
				}
				vec_part := if c.vector_rank > 0 {
					cfg.vector_weight / (cfg.rrf_k + f64(c.vector_rank))
				} else {
					0.0
				}
				score = lex_part + vec_part
			}
			.weighted_linear {
				if cfg.score_norm == .none_norm {
					lex_part := if c.lexical_rank > 0 {
						cfg.lexical_weight * c.lexical_score
					} else {
						0.0
					}
					vec_part := if c.vector_rank > 0 {
						cfg.vector_weight * (-c.vector_dist)
					} else {
						0.0
					}
					score = lex_part + vec_part
				} else {
					lex_norm := if c.lexical_rank > 0 {
						if !math.is_inf(span_l, 0) {
							if span_l == 0.0 {
								1.0
							} else {
								(c.lexical_score - min_l) / span_l
							}
						} else if half_span_l == 0.0 {
							1.0
						} else {
							(c.lexical_score * 0.5 - min_l * 0.5) / half_span_l
						}
					} else {
						0.0
					}
					vec_norm := if c.vector_rank > 0 {
						if !math.is_inf(span_d, 0) {
							if span_d == 0.0 {
								1.0
							} else {
								(max_d - c.vector_dist) / span_d
							}
						} else if half_span_d == 0.0 {
							1.0
						} else {
							(max_d * 0.5 - c.vector_dist * 0.5) / half_span_d
						}
					} else {
						0.0
					}
					score = cfg.lexical_weight * lex_norm + cfg.vector_weight * vec_norm
				}
			}
			.unset {
				return errors.new_literal(err_invalid_config, .invalid_input, 'fusion mode is unset')
			}
		}
		if math.is_nan(score) || math.is_inf(score, 0) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'fused score overflowed to non-finite value')
		}
		cands[i].fused_score = score
	}

	sort_fusion_candidates(mut cands, cfg.tie_break)
	out_n := if cands.len < k { cands.len } else { k }
	mut hits := []HybridHit{len: out_n, cap: out_n}
	for i in 0 .. out_n {
		c := cands[i]
		hits[i] = HybridHit{
			id:           c.id
			score:        c.fused_score
			lexical_rank: c.lexical_rank
			vector_rank:  c.vector_rank
		}
	}
	return HybridResult{
		hits:        hits
		initialized: true
	}
}
