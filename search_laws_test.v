module search

import base.context as bctx
import base.errors
import codec
import collections.hash
import kernels
import kernels.random
import math
import search.analyzer
import search.fulltext
import search.vector
import storage

fn law_ft_cfg() fulltext.IndexConfig {
	return fulltext.IndexConfig{
		analyzer:            analyzer.AnalyzerConfig{
			version:            .v1
			tokenizer:          .unicode_word
			normalize:          .nfc
			case_fold:          .ascii_lower
			min_token_bytes:    1
			max_token_bytes:    64
			max_tokens_per_doc: 128
			max_input_bytes:    4096
			max_output_bytes:   8192
			max_combining_run:  16
			max_stopwords:      8
			stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
		}
		positions:           .with_positions
		bm25:                fulltext.Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .lucene_non_negative
		}
		tie_break:           .doc_id_asc
		max_docs:            128
		max_terms:           512
		max_tags:            64
		query_limits:        fulltext.QueryLimits{
			max_nodes:      32
			max_depth:      8
			max_text_bytes: 1024
		}
		max_containers:      16
		memory_budget_bytes: 1048576
		hash_seed:           hash.HashSeed{ k0: 3, k1: 4 }
		checksum:            codec.ChecksumPolicy.crc32c
	}
}

fn law_flat_cfg(dim int) vector.FlatConfig {
	return vector.FlatConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             kernels.FpMode.strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         128
		max_containers:      16
		memory_budget_bytes: 262144
		checksum:            codec.ChecksumPolicy.crc32c
	}
}

fn oracle_contains_u32(arr []u32, target u32) bool {
	for v in arr {
		if v == target {
			return true
		}
	}
	return false
}

fn run_eval_law_trial(mut rng random.Rng) ! {
	ret_len := int(rng.next_u64()! % 12) + 1
	rel_len := int(rng.next_u64()! % 10)
	k := int(rng.next_u64()! % 10) + 1

	mut ret := []u32{cap: ret_len}
	ret.flags.set(.noslices)
	defer {
		unsafe { ret.free() }
	}
	for ret.len < ret_len {
		cand := u32(rng.next_u64()! % 30) + 1
		if !oracle_contains_u32(ret, cand) {
			ret << cand
		}
	}
	mut rel := []u32{cap: rel_len}
	rel.flags.set(.noslices)
	defer {
		unsafe { rel.free() }
	}
	for rel.len < rel_len {
		cand := u32(rng.next_u64()! % 30) + 1
		if !oracle_contains_u32(rel, cand) {
			rel << cand
		}
	}

	// Independent plain set oracle
	lim := if ret.len < k { ret.len } else { k }
	mut hits := 0
	for i in 0 .. lim {
		if oracle_contains_u32(rel, ret[i]) {
			hits++
		}
	}
	exp_recall := if rel.len == 0 { 0.0 } else { f64(hits) / f64(rel.len) }
	exp_prec := f64(hits) / f64(k)

	rep := evaluate_at_k(ret, rel, k)!
	assert rep.hit_count == hits
	assert math.abs(rep.recall_at_k - exp_recall) < 1e-12
	assert math.abs(rep.precision_at_k - exp_prec) < 1e-12
}

fn test_law_evaluate_at_k_exact_set_oracle() ! {
	mut rng := random.seeded(random.seed_from_u64(1337), .pcg32_v1)!
	for _ in 0 .. 20 {
		run_eval_law_trial(mut rng)!
	}
}

fn run_rrf_symmetry_trial(mut rng random.Rng, cfg FusionConfig) ! {
	n_lex := int(rng.next_u64()! % 8) + 1
	n_vec := int(rng.next_u64()! % 8) + 1
	mut lex_ids := []u32{cap: n_lex}
	lex_ids.flags.set(.noslices)
	defer {
		unsafe { lex_ids.free() }
	}
	for lex_ids.len < n_lex {
		id := u32(rng.next_u64()! % 20) + 1
		if !oracle_contains_u32(lex_ids, id) {
			lex_ids << id
		}
	}
	mut vec_ids := []u32{cap: n_vec}
	vec_ids.flags.set(.noslices)
	defer {
		unsafe { vec_ids.free() }
	}
	for vec_ids.len < n_vec {
		id := u32(rng.next_u64()! % 20) + 1
		if !oracle_contains_u32(vec_ids, id) {
			vec_ids << id
		}
	}

	mut lex := []fulltext.SearchHit{len: n_lex, cap: n_lex}
	mut lex_swap := []fulltext.SearchHit{len: n_vec, cap: n_vec}
	mut vec := []vector.Neighbor{len: n_vec, cap: n_vec}
	mut vec_swap := []vector.Neighbor{len: n_lex, cap: n_lex}
	defer {
		unsafe {
			lex.free()
			lex_swap.free()
			vec.free()
			vec_swap.free()
		}
	}
	for i in 0 .. n_lex {
		lex[i] = fulltext.SearchHit{ doc_id: fulltext.DocId(lex_ids[i]), score: f64(n_lex - i) }
		vec_swap[i] = vector.Neighbor{ id: vector.VectorId(lex_ids[i]), distance: f64(i) * 0.1 }
	}
	for i in 0 .. n_vec {
		vec[i] = vector.Neighbor{ id: vector.VectorId(vec_ids[i]), distance: f64(i) * 0.1 }
		lex_swap[i] = fulltext.SearchHit{ doc_id: fulltext.DocId(vec_ids[i]), score: f64(n_vec - i) }
	}

	mut r1 := fuse(lex, vec, 20, cfg)!
	defer {
		r1.destroy()
	}
	mut r2 := fuse(lex_swap, vec_swap, 20, cfg)!
	defer {
		r2.destroy()
	}
	assert r1.len() == r2.len()
	for i in 0 .. r1.len() {
		assert r1.at(i)!.id == r2.at(i)!.id
		assert math.abs(r1.at(i)!.score - r2.at(i)!.score) < 1e-12
	}
}

fn test_law_rrf_symmetry_and_monotonicity() ! {
	mut rng := random.seeded(random.seed_from_u64(2025), .pcg32_v1)!
	cfg := FusionConfig{
		mode:           .rrf
		rrf_k:          60.0
		lexical_weight: 1.0
		vector_weight:  1.0
		score_norm:     .none_norm
		tie_break:      .id_asc
	}
	for _ in 0 .. 15 {
		run_rrf_symmetry_trial(mut rng, cfg)!
	}

	// Monotonicity: promoting a doc from rank 3 to rank 1 strictly increases RRF score
	l_lo := [
		fulltext.SearchHit{ doc_id: 1, score: 3.0 },
		fulltext.SearchHit{ doc_id: 2, score: 2.0 },
		fulltext.SearchHit{ doc_id: 3, score: 1.0 },
	]
	l_hi := [
		fulltext.SearchHit{ doc_id: 3, score: 3.0 },
		fulltext.SearchHit{ doc_id: 1, score: 2.0 },
		fulltext.SearchHit{ doc_id: 2, score: 1.0 },
	]
	defer {
		unsafe {
			l_lo.free()
			l_hi.free()
		}
	}
	mut r_lo := fuse(l_lo, []vector.Neighbor{}, 3, cfg)!
	defer {
		r_lo.destroy()
	}
	mut r_hi := fuse(l_hi, []vector.Neighbor{}, 3, cfg)!
	defer {
		r_hi.destroy()
	}
	assert r_hi.at(0)!.id == 3 && r_lo.at(2)!.id == 3
	assert r_hi.at(0)!.score > r_lo.at(2)!.score
}

fn run_weighted_linear_trial(mut rng random.Rng, wl_mm FusionConfig) ! {
	n := 5
	mut lex := []fulltext.SearchHit{len: n, cap: n}
	mut vec := []vector.Neighbor{len: n, cap: n}
	defer {
		unsafe {
			lex.free()
			vec.free()
		}
	}
	mut min_l := 0.0
	mut max_l := 0.0
	mut min_d := 0.0
	mut max_d := 0.0
	for i in 0 .. n {
		s := f64(rng.next_u64()! % 1000) * 0.1
		d := f64(rng.next_u64()! % 500) * 0.05
		lex[i] = fulltext.SearchHit{ doc_id: fulltext.DocId(i + 1), score: s }
		vec[i] = vector.Neighbor{ id: vector.VectorId(i + 1), distance: d }
		if i == 0 || s < min_l {
			min_l = s
		}
		if i == 0 || s > max_l {
			max_l = s
		}
		if i == 0 || d < min_d {
			min_d = d
		}
		if i == 0 || d > max_d {
			max_d = d
		}
	}
	mut res := fuse(lex, vec, n, wl_mm)!
	defer {
		res.destroy()
	}
	for i in 0 .. res.len() {
		h := res.at(i)!
		id_idx := int(h.id) - 1
		s := lex[id_idx].score
		d := vec[id_idx].distance
		ln := if max_l == min_l { 1.0 } else { (s - min_l) / (max_l - min_l) }
		vn := if max_d == min_d { 1.0 } else { (max_d - d) / (max_d - min_d) }
		expected := 0.65 * ln + 0.35 * vn
		assert math.abs(h.score - expected) < 1e-11
	}
}

fn test_law_weighted_linear_oracle() ! {
	mut rng := random.seeded(random.seed_from_u64(9001), .pcg32_v1)!
	wl_mm := FusionConfig{
		mode:           .weighted_linear
		rrf_k:          0.0
		lexical_weight: 0.65
		vector_weight:  0.35
		score_norm:     .min_max
		tie_break:      .id_asc
	}
	for _ in 0 .. 12 {
		run_weighted_linear_trial(mut rng, wl_mm)!
	}
}

fn test_law_hybrid_atomicity_and_shyb_refinement() ! {
	ctx := bctx.background()
	cfg := HybridConfig{
		fulltext:       law_ft_cfg()
		vector_backend: .flat_exact
		flat:           law_flat_cfg(2)
		fusion:         FusionConfig{
			mode:           .rrf
			rrf_k:          60.0
			lexical_weight: 1.0
			vector_weight:  1.0
			score_norm:     .none_norm
			tie_break:      .id_asc
		}
	}
	mut h := new_hybrid_index(cfg)!
	defer {
		h.destroy()
	}
	mut oracle_live := []bool{len: 16, cap: 16}
	defer {
		unsafe { oracle_live.free() }
	}
	mut oracle_rev := u64(1)
	mut rng := random.seeded(random.seed_from_u64(777), .pcg32_v1)!
	mut emb := []f64{len: 2, cap: 2}
	bad_emb := [1.0, 2.0, 3.0]
	defer {
		unsafe {
			emb.free()
			bad_emb.free()
		}
	}

	for step in 0 .. 25 {
		id := u32(rng.next_u64()! % 10) + 1
		emb[0] = f64(id)
		emb[1] = f64(step + 1)
		op := rng.next_u64()! % 4
		if op == 0 {
			if oracle_live[id] {
				if _ := h.add(HybridDocument{ id: id, body: 'sensor heat', embedding: emb }) {
					assert false
				} else {
					errors.destroy_error(err)
				}
			} else {
				h.add(HybridDocument{ id: id, body: 'sensor heat', embedding: emb })!
				oracle_live[id] = true
				oracle_rev++
			}
		} else if op == 1 {
			h.upsert(HybridDocument{ id: id, body: 'sensor pressure', embedding: emb })!
			oracle_live[id] = true
			oracle_rev++
		} else if op == 2 {
			// Failed wrong-dim add must never mutate oracle_live or revision
			if _ := h.add(HybridDocument{ id: id, body: 'bad', embedding: bad_emb }) {
				assert false
			} else {
				errors.destroy_error(err)
			}
		} else {
			rem := h.remove(id)!
			assert rem.removed == oracle_live[id]
			if oracle_live[id] {
				oracle_live[id] = false
				oracle_rev++
			}
		}
		assert h.stats().revision == oracle_rev
		for check_id in u32(1) .. u32(11) {
			assert h.contains(check_id) == oracle_live[check_id]
		}
	}

	// SHYB store roundtrip preserves exact state & search output
	mut st := storage.open_memory(storage.StoreConfig{
		page_size:             4096
		max_pages:             64
		max_wal_record_bytes:  65536
		max_wal_bytes:         262144
		max_keys:              32
		max_versions_per_key:  8
		max_active_snapshots:  8
		max_active_txs:        8
		max_savepoints_per_tx: 4
		max_key_bytes:         64
		max_value_bytes:       65536
		max_scan_rows:         32
		durability:            .memory_only
		checksum:              .crc32c
		recovery:              .strict_fail
		conflict_policy:       .first_committer_wins
		zero_on_free:          true
	})!
	defer {
		st.destroy()
	}
	key := [u8(`l`), `a`, `w`]
	defer {
		unsafe { key.free() }
	}
	_ = h.save_to_store(&ctx, mut st, key, .memory_only)!
	mut h2 := load_from_store(&ctx, mut st, key, cfg)!
	defer {
		h2.destroy()
	}
	assert h2.len() == h.len()
	assert h2.stats().revision == h.stats().revision
	q := [1.0, 1.0]
	defer {
		unsafe { q.free() }
	}
	mut r1 := h.search(&ctx, 'sensor', q, HybridSearchOptions{
		top_k:              5
		lexical_candidates: 10
		vector_candidates:  10
		multi_term:         .all_terms
		hnsw_ef_search:     0
		tag_filter:         .none_filter
	})!
	mut r2 := h2.search(&ctx, 'sensor', q, HybridSearchOptions{
		top_k:              5
		lexical_candidates: 10
		vector_candidates:  10
		multi_term:         .all_terms
		hnsw_ef_search:     0
		tag_filter:         .none_filter
	})!
	assert r1.len() == r2.len()
	for i in 0 .. r1.len() {
		assert r1.at(i)!.id == r2.at(i)!.id
		assert math.abs(r1.at(i)!.score - r2.at(i)!.score) < 1e-12
	}
	r1.destroy()
	r2.destroy()
}
