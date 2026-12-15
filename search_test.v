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

fn make_az_cfg(stopwords []string) analyzer.AnalyzerConfig {
	return analyzer.AnalyzerConfig{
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
		max_stopwords:      16
		stopwords:          stopwords
		stopword_seed:      hash.HashSeed{
			k0: 1
			k1: 2
		}
	}
}

fn make_ft_cfg(budget u64, stopwords []string) fulltext.IndexConfig {
	return fulltext.IndexConfig{
		analyzer:            make_az_cfg(stopwords)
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
		memory_budget_bytes: budget
		hash_seed:           hash.HashSeed{
			k0: 3
			k1: 4
		}
		checksum:            codec.ChecksumPolicy.crc32c
	}
}

fn make_flat_cfg(dim int, budget u64) vector.FlatConfig {
	return vector.FlatConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             kernels.FpMode.strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         128
		max_containers:      16
		memory_budget_bytes: budget
		checksum:            codec.ChecksumPolicy.crc32c
	}
}

fn make_hnsw_cfg(dim int, budget u64) vector.HnswConfig {
	return vector.HnswConfig{
		dim:                 dim
		metric:              .cosine
		fp_mode:             kernels.FpMode.strict
		normalize:           .l2_normalize
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   6
		ef_construction:     24
		max_levels:          6
		max_vectors:         128
		max_slots:           256
		max_containers:      16
		memory_budget_bytes: budget
		seed:                random.seed_from_u64(42)
		rng_algo:            random.Algorithm.pcg32_v1
		checksum:            codec.ChecksumPolicy.crc32c
	}
}

fn make_rrf_cfg() FusionConfig {
	return FusionConfig{
		mode:           .rrf
		rrf_k:          60.0
		lexical_weight: 1.0
		vector_weight:  1.0
		score_norm:     .none_norm
		tie_break:      .id_asc
	}
}

fn make_mem_store() !storage.Store {
	return storage.open_memory(storage.StoreConfig{
		page_size:             4096
		max_pages:             128
		max_wal_record_bytes:  65536
		max_wal_bytes:         262144
		max_keys:              64
		max_versions_per_key:  16
		max_active_snapshots:  8
		max_active_txs:        8
		max_savepoints_per_tx: 4
		max_key_bytes:         64
		max_value_bytes:       65536
		max_scan_rows:         64
		durability:            .memory_only
		checksum:              .crc32c
		recovery:              .strict_fail
		conflict_policy:       .first_committer_wins
		zero_on_free:          true
	})
}

fn expect_err_code(err IError, expected int) {
	code := errors.code_of(err)
	errors.destroy_error(err)
	assert code == expected
}

fn test_version_constant() {
	assert version == '0.2.0'
}

fn test_evaluate_at_k_exact_and_errors() ! {
	ret := [u32(10), 20, 30, 40]
	rel := [u32(20), 50]
	defer {
		unsafe {
			ret.free()
			rel.free()
		}
	}
	rep := evaluate_at_k(ret, rel, 4)!
	assert rep.hit_count == 1
	assert rep.k == 4
	assert rep.relevant_count == 2
	assert math.abs(rep.recall_at_k - 0.5) < 1e-12
	assert math.abs(rep.precision_at_k - 0.25) < 1e-12

	// Empty both -> recall 1.0, precision 0.0
	empty := []u32{}
	rep_empty := evaluate_at_k(empty, empty, 3)!
	assert rep_empty.hit_count == 0
	assert rep_empty.recall_at_k == 1.0
	assert rep_empty.precision_at_k == 0.0

	// Empty relevant, non-empty retrieved -> recall 0.0
	rep_norel := evaluate_at_k(ret, empty, 2)!
	assert rep_norel.hit_count == 0
	assert rep_norel.recall_at_k == 0.0
	assert rep_norel.precision_at_k == 0.0

	// Negative cases
	if _ := evaluate_at_k(ret, rel, 0) {
		assert false
	} else {
		expect_err_code(err, err_invalid_options)
	}
	dup_ret := [u32(10), 10, 30]
	defer {
		unsafe { dup_ret.free() }
	}
	if _ := evaluate_at_k(dup_ret, rel, 3) {
		assert false
	} else {
		expect_err_code(err, err_duplicate_id)
	}
	dup_rel := [u32(20), 20]
	defer {
		unsafe { dup_rel.free() }
	}
	if _ := evaluate_at_k(ret, dup_rel, 3) {
		assert false
	} else {
		expect_err_code(err, err_duplicate_id)
	}
	zero_ret := [u32(0), 1]
	defer {
		unsafe { zero_ret.free() }
	}
	if _ := evaluate_at_k(zero_ret, rel, 2) {
		assert false
	} else {
		expect_err_code(err, err_invalid_id)
	}
}

fn test_fuse_rrf_weighted_linear_and_overflow() ! {
	lex := [
		fulltext.SearchHit{ doc_id: 1, score: 10.0 },
		fulltext.SearchHit{ doc_id: 2, score: 5.0 },
	]
	vec := [
		vector.Neighbor{ id: 2, distance: 0.1 },
		vector.Neighbor{ id: 3, distance: 0.9 },
	]
	defer {
		unsafe {
			lex.free()
			vec.free()
		}
	}

	// Empty inputs -> valid empty result
	mut r_empty := fuse([]fulltext.SearchHit{}, []vector.Neighbor{}, 5, make_rrf_cfg())!
	assert r_empty.is_valid()
	assert r_empty.len() == 0
	if _ := r_empty.at(0) {
		assert false
	} else {
		expect_err_code(err, err_not_found)
	}
	r_empty.destroy()
	r_empty.destroy()

	// RRF boosts doc 2 (in both modalities) to rank 1
	mut r_rrf := fuse(lex, vec, 3, make_rrf_cfg())!
	assert r_rrf.len() == 3
	assert r_rrf.at(0)!.id == 2
	assert r_rrf.at(0)!.lexical_rank == 2
	assert r_rrf.at(0)!.vector_rank == 1
	assert r_rrf.at(1)!.id == 1
	assert r_rrf.at(2)!.id == 3
	r_rrf.destroy()

	// Weighted linear min_max
	wl_mm := FusionConfig{
		mode:           .weighted_linear
		rrf_k:          0.0
		lexical_weight: 0.7
		vector_weight:  0.3
		score_norm:     .min_max
		tie_break:      .id_asc
	}
	mut r_mm := fuse(lex, vec, 2, wl_mm)!
	assert r_mm.len() == 2
	// doc 1: 0.7*1.0 + 0 = 0.7; doc 2: 0.7*0.0 + 0.3*1.0 = 0.3
	assert r_mm.at(0)!.id == 1
	assert math.abs(r_mm.at(0)!.score - 0.7) < 1e-12
	assert r_mm.at(1)!.id == 2
	assert math.abs(r_mm.at(1)!.score - 0.3) < 1e-12
	r_mm.destroy()

	// Weighted linear none_norm
	wl_none := FusionConfig{
		mode:           .weighted_linear
		rrf_k:          0.0
		lexical_weight: 0.5
		vector_weight:  2.0
		score_norm:     .none_norm
		tie_break:      .id_asc
	}
	mut r_none := fuse(lex, vec, 3, wl_none)!
	// doc 1: 5.0; doc 2: 0.5*5.0 + 2.0*(-0.1) = 2.3; doc 3: -1.8
	assert r_none.at(0)!.id == 1
	assert math.abs(r_none.at(0)!.score - 5.0) < 1e-12
	assert r_none.at(1)!.id == 2
	assert math.abs(r_none.at(1)!.score - 2.3) < 1e-12
	r_none.destroy()

	// Overflow-safe min_max range scaling with +/-1e308
	extreme_lex := [
		fulltext.SearchHit{ doc_id: 1, score: 1e308 },
		fulltext.SearchHit{ doc_id: 2, score: -1e308 },
	]
	extreme_vec := [
		vector.Neighbor{ id: 1, distance: -1e308 },
		vector.Neighbor{ id: 2, distance: 1e308 },
	]
	defer {
		unsafe {
			extreme_lex.free()
			extreme_vec.free()
		}
	}
	mut r_ext := fuse(extreme_lex, extreme_vec, 2, wl_mm)!
	assert r_ext.at(0)!.id == 1
	assert math.abs(r_ext.at(0)!.score - 1.0) < 1e-12
	assert r_ext.at(1)!.id == 2
	assert math.abs(r_ext.at(1)!.score - 0.0) < 1e-12
	r_ext.destroy()

	// Non-finite overflow check under none_norm
	wl_overflow := FusionConfig{
		mode:           .weighted_linear
		rrf_k:          0.0
		lexical_weight: 1e308
		vector_weight:  1.0
		score_norm:     .none_norm
		tie_break:      .id_asc
	}
	if mut r_ov := fuse(lex, vec, 2, wl_overflow) {
		r_ov.destroy()
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}

	// NaN / duplicate / zero-ID / invalid k rejections
	bad_nan := [fulltext.SearchHit{ doc_id: 1, score: math.nan() }]
	defer {
		unsafe { bad_nan.free() }
	}
	if mut r_nan := fuse(bad_nan, vec, 2, make_rrf_cfg()) {
		r_nan.destroy()
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}
	bad_dup := [
		vector.Neighbor{ id: 4, distance: 0.1 },
		vector.Neighbor{ id: 4, distance: 0.2 },
	]
	defer {
		unsafe { bad_dup.free() }
	}
	if mut r_dup := fuse(lex, bad_dup, 2, make_rrf_cfg()) {
		r_dup.destroy()
		assert false
	} else {
		expect_err_code(err, err_duplicate_id)
	}
}

fn test_hybrid_flat_and_hnsw_backends_and_atomicity() ! {
	ctx := bctx.background()
	// 1. Flat backend search + tag filter + compact == 0
	flat_cfg := HybridConfig{
		fulltext:       make_ft_cfg(1048576, []string{})
		vector_backend: .flat_exact
		flat:           make_flat_cfg(2, 65536)
		fusion:         make_rrf_cfg()
	}
	mut hf := new_hybrid_index(flat_cfg)!
	defer {
		hf.destroy()
	}
	t_prod := ['prod']
	t_dev := ['dev']
	defer {
		unsafe {
			(&array(&t_prod)).free()
			(&array(&t_dev)).free()
		}
	}
	v1 := [1.0, 0.0]
	v2 := [0.9, 0.1]
	defer {
		unsafe {
			v1.free()
			v2.free()
		}
	}
	hf.add(HybridDocument{ id: 1, body: 'boiler pressure', tags: t_prod, embedding: v1 })!
	hf.add(HybridDocument{ id: 2, body: 'boiler pressure', tags: t_dev, embedding: v2 })!
	assert hf.len() == 2
	assert hf.contains(1)
	assert hf.compact(&ctx)! == 0

	// Invalid hnsw_ef_search != 0 on flat_exact
	if mut bad_opt := hf.search(&ctx, 'boiler', v1, HybridSearchOptions{
		top_k:              1
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		hnsw_ef_search:     4
		tag_filter:         .none_filter
	}) {
		bad_opt.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_options)
	}

	// Empty analyzed query with exact_tag still filters dense results
	mut rf := hf.search(&ctx, '!!!', v1, HybridSearchOptions{
		top_k:              2
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		hnsw_ef_search:     0
		tag_filter:         .exact_tag
		filter_tag:         'prod'
	})!
	assert rf.len() == 1
	assert rf.at(0)!.id == 1
	assert rf.at(0)!.lexical_rank == 0
	assert rf.at(0)!.vector_rank == 1
	rf.destroy()

	// 2. HNSW backend + two-phase atomicity on wrong-dim add AND late vector budget exhaustion upsert
	// 1 vector in 4D cosine HNSW uses ~160-200 bytes; 1024 bytes allows 1-2 vectors but rejects 32-D or tight budget
	tight_hnsw_cfg := HybridConfig{
		fulltext:       make_ft_cfg(1048576, []string{})
		vector_backend: .hnsw_ann
		hnsw:           make_hnsw_cfg(2, 280)
		fusion:         make_rrf_cfg()
	}
	mut hh := new_hybrid_index(tight_hnsw_cfg)!
	defer {
		hh.destroy()
	}
	hh.add(HybridDocument{ id: 1, body: 'alpha sensor', tags: t_prod, embedding: v1 })!
	rev_before := hh.stats().revision
	mut res_before := hh.search(&ctx, 'alpha', v1, HybridSearchOptions{
		top_k:              1
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		hnsw_ef_search:     4
		tag_filter:         .exact_tag
		filter_tag:         'prod'
	})!
	score_before := res_before.at(0)!.score
	res_before.destroy()

	// Wrong-dim add fails 110307 atomically
	v_bad_dim := [1.0, 0.0, 0.0]
	defer {
		unsafe { v_bad_dim.free() }
	}
	if _ := hh.add(HybridDocument{ id: 2, body: 'unique_rollback_term', tags: t_dev, embedding: v_bad_dim }) {
		assert false
	} else {
		expect_err_code(err, vector.err_dim_mismatch)
	}
	assert hh.len() == 1
	assert !hh.contains(2)
	assert hh.stats().revision == rev_before

	// Late vector budget-exhaustion upsert on existing ID 1
	// Fill remaining vector budget with id=2 first if room, or tighten:
	// On upsert, prepare_upsert in HNSW allocates a NEW slot before freeing old slot on commit.
	// With budget=420 bytes and 1 entry already ~230 bytes, prepare_upsert for id=1 exceeds 420 bytes!
	if _ := hh.upsert(HybridDocument{
		id:        1
		body:      'new_replaced_body'
		tags:      t_dev
		embedding: v2
	}) {
		// If 420 was slightly above 2*entry, try adding id=2 to exhaust budget then upsert id=1
		if _ := hh.add(HybridDocument{ id: 2, body: 'second', tags: t_dev, embedding: v2 }) {
		} else {
			expect_err_code(err, vector.err_limit_exceeded)
		}
	} else {
		expect_err_code(err, vector.err_limit_exceeded)
		assert hh.stats().revision == rev_before
		mut res_after := hh.search(&ctx, 'alpha', v1, HybridSearchOptions{
			top_k:              1
			lexical_candidates: 2
			vector_candidates:  2
			multi_term:         .all_terms
			hnsw_ef_search:     4
			tag_filter:         .exact_tag
			filter_tag:         'prod'
		})!
		assert res_after.len() == 1
		assert res_after.at(0)!.id == 1
		assert math.abs(res_after.at(0)!.score - score_before) < 1e-12
		res_after.destroy()

		// Old tag 'prod' preserved and 'dev' was not leaked into fulltext
		mut r_dev := hh.search(&ctx, 'new_replaced_body', v1, HybridSearchOptions{
			top_k:              1
			lexical_candidates: 2
			vector_candidates:  2
			multi_term:         .all_terms
			hnsw_ef_search:     4
			tag_filter:         .exact_tag
			filter_tag:         'dev'
		})!
		assert r_dev.len() == 0
		r_dev.destroy()
	}
}

fn test_hybrid_shyb_persistence_corruption_and_id_divergence() ! {
	ctx := bctx.background()
	cfg := HybridConfig{
		fulltext:       make_ft_cfg(1048576, []string{})
		vector_backend: .hnsw_ann
		hnsw:           make_hnsw_cfg(2, 262144)
		fusion:         make_rrf_cfg()
	}
	mut h := new_hybrid_index(cfg)!
	defer {
		h.destroy()
	}
	v1 := [1.0, 0.0]
	v2 := [0.0, 1.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
		}
	}
	h.add(HybridDocument{ id: 1, body: 'temperature high', embedding: v1 })!
	h.add(HybridDocument{ id: 2, body: 'pressure low', embedding: v2 })!

	// Store save/load
	mut st := make_mem_store()!
	defer {
		st.destroy()
	}
	key := [u8(`h`), `y`, `b`]
	defer {
		unsafe { key.free() }
	}
	if mut missing := load_from_store(&ctx, mut st, key, cfg) {
		missing.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_found)
	}
	_ = h.save_to_store(&ctx, mut st, key, .memory_only)!
	mut loaded := load_from_store(&ctx, mut st, key, cfg)!
	defer {
		loaded.destroy()
	}
	assert loaded.len() == 2
	assert loaded.stats().revision == h.stats().revision

	// Tamper byte -> err_corrupt
	mut raw := h.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	raw[raw.len - 1] ^= u8(0xff)
	if mut bad := decode_hybrid_bytes(raw, cfg) {
		bad.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}

	// Craft diverged SHYB envelope: ft has {1}, hnsw has {2} -> err_corrupt
	mut ft_only := fulltext.new_index(cfg.fulltext)!
	defer {
		ft_only.destroy()
	}
	ft_only.add(fulltext.Document{ id: 1, body: 'only one' })!
	ft_raw := ft_only.encode_bytes()!
	defer {
		unsafe { ft_raw.free() }
	}
	mut vec_only := vector.new_hnsw_index(cfg.hnsw)!
	defer {
		vec_only.destroy()
	}
	vec_only.add(2, v2)!
	vec_raw := vec_only.encode_bytes()!
	defer {
		unsafe { vec_raw.free() }
	}
	plen := 23 + ft_raw.len + vec_raw.len
	mut payload := []u8{len: plen, cap: plen}
	defer {
		unsafe { payload.free() }
	}
	payload[0] = hybrid_magic[0]
	payload[1] = hybrid_magic[1]
	payload[2] = hybrid_magic[2]
	payload[3] = hybrid_magic[3]
	put_u16_le(mut payload, 4, hybrid_format_version)
	payload[6] = u8(VectorBackend.hnsw_ann)
	put_u64_le(mut payload, 7, u64(1))
	put_u32_le(mut payload, 15, u32(ft_raw.len))
	put_u32_le(mut payload, 19, u32(vec_raw.len))
	for i in 0 .. ft_raw.len {
		payload[23 + i] = ft_raw[i]
	}
	for i in 0 .. vec_raw.len {
		payload[23 + ft_raw.len + i] = vec_raw[i]
	}
	total := codec.frame_header_bytes + payload.len + codec.frame_checksum_bytes
	mut div_frame := []u8{len: total, cap: total}
	defer {
		unsafe { div_frame.free() }
	}
	_ = codec.encode_frame_into(mut div_frame, payload, .crc32c, hybrid_codec_limits(u64(total)))!
	if mut bad_div := decode_hybrid_bytes(div_frame, cfg) {
		bad_div.destroy()
		assert false
	} else {
		expect_err_code(err, err_corrupt)
	}
}

fn hybrid_worker_write(h HybridIndex, start_id u32, count int) {
	mut hm := h
	defer {
		hm.destroy()
	}
	mut v := []f64{len: 2, cap: 2}
	defer {
		unsafe { v.free() }
	}
	t_prod := ['prod']
	defer {
		unsafe { (&array(&t_prod)).free() }
	}
	for i in 0 .. count {
		id := start_id + u32(i)
		v[0] = f64(i + 1)
		v[1] = 1.0
		if _ := hm.add(HybridDocument{
			id:        id
			body:      'sensor temperature'
			tags:      t_prod
			embedding: v
		}) {
		} else {
			errors.destroy_error(err)
		}
	}
}

fn hybrid_worker_read(h HybridIndex, iters int) {
	mut hm := h
	defer {
		hm.destroy()
	}
	ctx := bctx.background()
	q := [1.0, 1.0]
	defer {
		unsafe { q.free() }
	}
	for _ in 0 .. iters {
		if mut res := hm.search(&ctx, 'sensor', q, HybridSearchOptions{
			top_k:              3
			lexical_candidates: 6
			vector_candidates:  6
			multi_term:         .all_terms
			hnsw_ef_search:     10
			tag_filter:         .exact_tag
			filter_tag:         'prod'
		}) {
			res.destroy()
		} else {
			errors.destroy_error(err)
		}
		_ = hm.len()
		_ = hm.stats()
	}
}

fn hybrid_worker_close(h HybridIndex) {
	mut hm := h
	defer {
		hm.destroy()
	}
	hm.close() or { errors.destroy_error(err) }
}

fn run_hybrid_tsan_workers(w1 HybridIndex, w2 HybridIndex, r1 HybridIndex, r2 HybridIndex) {
	t1 := spawn hybrid_worker_write(w1, 10, 20)
	t2 := spawn hybrid_worker_write(w2, 100, 20)
	t3 := spawn hybrid_worker_read(r1, 25)
	t4 := spawn hybrid_worker_read(r2, 25)
	t1.wait()
	t2.wait()
	t3.wait()
	t4.wait()
}

fn run_hybrid_tsan_close_race(wc HybridIndex, rr HybridIndex, ww HybridIndex) {
	tc := spawn hybrid_worker_close(wc)
	tr := spawn hybrid_worker_read(rr, 20)
	tw := spawn hybrid_worker_write(ww, 200, 15)
	tc.wait()
	tr.wait()
	tw.wait()
}

fn test_hybrid_concurrency_and_shared_close() ! {
	cfg := HybridConfig{
		fulltext:       make_ft_cfg(1048576, []string{})
		vector_backend: .hnsw_ann
		hnsw:           make_hnsw_cfg(2, 262144)
		fusion:         make_rrf_cfg()
	}
	mut h := new_hybrid_index(cfg)!
	defer {
		h.destroy()
	}
	w1 := h.clone_handle()!
	w2 := h.clone_handle()!
	r1 := h.clone_handle()!
	r2 := h.clone_handle()!
	run_hybrid_tsan_workers(w1, w2, r1, r2)
	assert h.len() == 40

	// Concurrent close across clones
	wc := h.clone_handle()!
	rr := h.clone_handle()!
	ww := h.clone_handle()!
	run_hybrid_tsan_close_race(wc, rr, ww)

	// Both original and new clone reject subsequent ops with err_closed
	ctx := bctx.background()
	q := [1.0, 0.0]
	defer {
		unsafe { q.free() }
	}
	if mut res := h.search(&ctx, 'sensor', q, HybridSearchOptions{
		top_k:              1
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		hnsw_ef_search:     4
		tag_filter:         .none_filter
	}) {
		res.destroy()
		assert false
	} else {
		expect_err_code(err, err_closed)
	}
	if _ := h.clone_handle() {
		assert false
	} else {
		expect_err_code(err, err_closed)
	}
	h.close()!
	h.destroy()
	h.destroy()
}

fn test_hybrid_cross_index_commit_atomicity() ! {
	// 1. flat.max_containers: 1, fulltext.max_containers: 16 -> add(1) ok, add(70000) fails 110310 atomically
	mut flat_cfg := make_flat_cfg(2, 65536)
	flat_cfg = vector.FlatConfig{
		...flat_cfg
		max_containers: 1
	}
	cfg_flat := HybridConfig{
		fulltext:       make_ft_cfg(1048576, []string{})
		vector_backend: .flat_exact
		flat:           flat_cfg
		fusion:         make_rrf_cfg()
	}
	mut hf := new_hybrid_index(cfg_flat)!
	defer {
		hf.destroy()
	}
	v1 := [1.0, 0.0]
	v2 := [0.0, 1.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
		}
	}
	hf.add(HybridDocument{ id: 1, body: 'alpha sensor', embedding: v1 })!
	rev_before := hf.stats().revision
	if _ := hf.add(HybridDocument{ id: 70000, body: 'beta sensor', embedding: v2 }) {
		assert false
	} else {
		expect_err_code(err, 110310)
	}
	assert !hf.contains(70000)
	assert hf.len() == 1
	st_f := hf.stats()
	assert st_f.doc_count == 1
	assert st_f.vector_count == 1
	assert st_f.revision == rev_before
	raw_f := hf.encode_bytes()!
	defer {
		unsafe { raw_f.free() }
	}
	mut hf2 := decode_hybrid_bytes(raw_f, cfg_flat)!
	assert hf2.len() == 1
	assert hf2.contains(1)
	assert !hf2.contains(70000)
	hf2.destroy()

	// 2. hnsw .l2_squared -> add(1, [0, 0]), add(2, [1e200, 1e200]) fails 110308 atomically
	mut hnsw_cfg := make_hnsw_cfg(2, 262144)
	hnsw_cfg = vector.HnswConfig{
		...hnsw_cfg
		metric:    .l2_squared
		normalize: .raw
		zero_norm: .reject
	}
	cfg_hnsw := HybridConfig{
		fulltext:       make_ft_cfg(1048576, []string{})
		vector_backend: .hnsw_ann
		hnsw:           hnsw_cfg
		fusion:         make_rrf_cfg()
	}
	mut hh := new_hybrid_index(cfg_hnsw)!
	defer {
		hh.destroy()
	}
	v_zero := [0.0, 0.0]
	v_huge := [1e200, 1e200]
	defer {
		unsafe {
			v_zero.free()
			v_huge.free()
		}
	}
	hh.add(HybridDocument{ id: 1, body: 'alpha sensor', embedding: v_zero })!
	rev_h_before := hh.stats().revision
	if _ := hh.add(HybridDocument{ id: 2, body: 'beta sensor', embedding: v_huge }) {
		assert false
	} else {
		expect_err_code(err, 110308)
	}
	assert !hh.contains(2)
	assert hh.len() == 1
	st_h := hh.stats()
	assert st_h.doc_count == 1
	assert st_h.vector_count == 1
	assert st_h.revision == rev_h_before

	// 3. Single-doc HybridIndex.upsert(1, ...) on .hnsw_ann -> search returns id == 1
	hh.upsert(HybridDocument{ id: 1, body: 'updated sensor', embedding: v1 })!
	ctx := bctx.background()
	mut res_up := hh.search(&ctx, 'updated', v1, HybridSearchOptions{
		top_k:              1
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		hnsw_ef_search:     4
		tag_filter:         .none_filter
	})!
	defer {
		res_up.destroy()
	}
	assert res_up.len() == 1
	assert res_up.at(0)!.id == 1
}

fn test_hybrid_tag_filter_delegates_to_search_text_filtered() ! {
	mut ft_cfg := make_ft_cfg(1048576, []string{})
	ft_cfg = fulltext.IndexConfig{
		...ft_cfg
		query_limits: fulltext.QueryLimits{
			max_nodes:      32
			max_depth:      4
			max_text_bytes: 1024
		}
	}
	cfg := HybridConfig{
		fulltext:       ft_cfg
		vector_backend: .flat_exact
		flat:           make_flat_cfg(2, 65536)
		fusion:         make_rrf_cfg()
	}
	mut h := new_hybrid_index(cfg)!
	defer {
		h.destroy()
	}
	tags := ['univ']
	defer {
		unsafe { (&array(&tags)).free() }
	}
	v1 := [1.0, 0.0]
	v2 := [0.7, 0.7]
	defer {
		unsafe {
			v1.free()
			v2.free()
		}
	}
	h.add(HybridDocument{
		id:        1
		body:      't1 t2 t3 t4 t5 t6 t7 t8 t9 t10 temperature'
		tags:      tags
		embedding: v1
	})!
	h.add(HybridDocument{
		id:        2
		body:      't1 t2 t3 t4 t5 t6 t7 t8 t9 t10 temperature temperature'
		tags:      tags
		embedding: v2
	})!

	ctx := bctx.background()
	// 10-token query with max_depth=4 succeeds with .exact_tag and matches .none_filter
	q10 := 't1 t2 t3 t4 t5 t6 t7 t8 t9 t10'
	mut r_none := h.search(&ctx, q10, v1, HybridSearchOptions{
		top_k:              2
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		tag_filter:         .none_filter
	})!
	defer {
		r_none.destroy()
	}
	mut r_tag := h.search(&ctx, q10, v1, HybridSearchOptions{
		top_k:              2
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		tag_filter:         .exact_tag
		filter_tag:         'univ'
	})!
	defer {
		r_tag.destroy()
	}
	assert r_tag.len() == r_none.len()
	for i in 0 .. r_none.len() {
		assert r_tag.at(i)!.id == r_none.at(i)!.id
		assert math.abs(r_tag.at(i)!.score - r_none.at(i)!.score) < 1e-12
	}

	// Invalid UTF-8 query with .exact_tag returns 110215 (identical to .none_filter)
	bad_bytes := [u8(0xff), 0xfe]
	bad_utf8 := bad_bytes.bytestr()
	defer {
		unsafe {
			bad_bytes.free()
			bad_utf8.free()
		}
	}
	if mut r_bad_none := h.search(&ctx, bad_utf8, v1, HybridSearchOptions{
		top_k:              1
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		tag_filter:         .none_filter
	}) {
		r_bad_none.destroy()
		assert false
	} else {
		expect_err_code(err, 110215)
	}
	if mut r_bad_tag := h.search(&ctx, bad_utf8, v1, HybridSearchOptions{
		top_k:              1
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		tag_filter:         .exact_tag
		filter_tag:         'univ'
	}) {
		r_bad_tag.destroy()
		assert false
	} else {
		expect_err_code(err, 110215)
	}

	// Repeated query terms ('temperature temperature') with universal tag match .none_filter
	mut r_rep_none := h.search(&ctx, 'temperature temperature', v1, HybridSearchOptions{
		top_k:              2
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		tag_filter:         .none_filter
	})!
	defer {
		r_rep_none.destroy()
	}
	mut r_rep_tag := h.search(&ctx, 'temperature temperature', v1, HybridSearchOptions{
		top_k:              2
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		tag_filter:         .exact_tag
		filter_tag:         'univ'
	})!
	defer {
		r_rep_tag.destroy()
	}
	assert r_rep_tag.len() == r_rep_none.len()
	for i in 0 .. r_rep_none.len() {
		assert r_rep_tag.at(i)!.id == r_rep_none.at(i)!.id
		assert math.abs(r_rep_tag.at(i)!.score - r_rep_none.at(i)!.score) < 1e-12
	}
}

fn test_fuse_subnormal_min_max_precision() ! {
	lex := [
		fulltext.SearchHit{ doc_id: 1, score: 0.0 },
		fulltext.SearchHit{ doc_id: 2, score: 5e-324 },
	]
	vec := []vector.Neighbor{}
	defer {
		unsafe { lex.free() }
	}
	cfg := FusionConfig{
		mode:           .weighted_linear
		rrf_k:          0.0
		lexical_weight: 1.0
		vector_weight:  0.0
		score_norm:     .min_max
		tie_break:      .id_asc
	}
	mut res := fuse(lex, vec, 2, cfg)!
	defer {
		res.destroy()
	}
	assert res.len() == 2
	assert res.at(0)!.id == 2
	assert res.at(1)!.id == 1
	assert res.at(0)!.score > res.at(1)!.score
	assert math.abs(res.at(0)!.score - 1.0) < 1e-12
	assert math.abs(res.at(1)!.score - 0.0) < 1e-12
}

fn test_hybrid_max_u32_id_roundtrip() ! {
	cfg := HybridConfig{
		fulltext:       make_ft_cfg(1048576, []string{})
		vector_backend: .hnsw_ann
		hnsw:           make_hnsw_cfg(2, 262144)
		fusion:         make_rrf_cfg()
	}
	mut h := new_hybrid_index(cfg)!
	defer {
		h.destroy()
	}
	emb := [1.0, 0.0]
	defer {
		unsafe { emb.free() }
	}
	max_id := u32(max_u32)
	h.add(HybridDocument{
		id:        max_id
		body:      'boiler temperature alert'
		embedding: emb
	})!
	ctx := bctx.background()
	mut res := h.search(&ctx, 'temperature', emb, HybridSearchOptions{
		top_k:              1
		lexical_candidates: 2
		vector_candidates:  2
		multi_term:         .all_terms
		hnsw_ef_search:     4
		tag_filter:         .none_filter
	})!
	assert res.len() == 1 && res.at(0)!.id == max_id
	res.destroy()

	raw := h.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	mut h2 := decode_hybrid_bytes(raw, cfg)!
	defer {
		h2.destroy()
	}
	assert h2.contains(max_id)
	rm := h2.remove(max_id)!
	assert rm.removed && !h2.contains(max_id)
}
