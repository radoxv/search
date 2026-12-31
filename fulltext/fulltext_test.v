module fulltext

import base.context as bctx
import base.errors
import codec
import codec.text as ctext
import collections.bitset
import collections.hash
import math
import search.analyzer
import storage
import sync.stdatomic
import time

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
		stopword_seed:      hash.HashSeed{ k0: 11, k1: 22 }
	}
}

fn make_ft_cfg(pos PositionsPolicy, tie TieBreakPolicy, budget u64, stopwords []string) IndexConfig {
	return IndexConfig{
		analyzer:            make_az_cfg(stopwords)
		positions:           pos
		bm25:                Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .lucene_non_negative
		}
		tie_break:           tie
		max_docs:            128
		max_terms:           512
		max_tags:            64
		query_limits:        QueryLimits{
			max_nodes:      32
			max_depth:      8
			max_text_bytes: 1024
		}
		max_containers:      16
		memory_budget_bytes: budget
		hash_seed:           hash.HashSeed{ k0: 33, k1: 44 }
		checksum:            .crc32c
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
		recovery:              .truncate_corrupt_tail
		conflict_policy:       .first_committer_wins
		zero_on_free:          true
	})
}

fn test_config_and_zero_value_fail_closed() ! {
	if _ := (IndexConfig{}).validate() {
		assert false, 'zero IndexConfig must fail'
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if _ := (Bm25Params{}).validate() {
		assert false, 'zero Bm25Params must fail'
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if _ := (QueryLimits{}).validate() {
		assert false, 'zero QueryLimits must fail'
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if _ := (SearchOptions{}).validate() {
		assert false, 'zero SearchOptions must fail'
	} else {
		assert errors.code_of(err) == err_invalid_query
		errors.destroy_error(err)
	}
	mut zero_idx := Index{}
	assert !zero_idx.is_valid()
	assert zero_idx.doc_count() == 0
	assert zero_idx.term_count() == 0
	assert !zero_idx.contains(1)
	bg := bctx.background()
	if _ := zero_idx.search_text(&bg, 'x', .all_terms, SearchOptions{
		top_k:     1
		threshold: .none_threshold
	}) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if _ := zero_idx.add(Document{ id: 1, body: 'hi' }) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	zero_idx.destroy()
	mut zero_snap := Snapshot{}
	assert !zero_snap.is_valid()
	zero_snap.destroy()
	mut zero_q := Query{}
	assert !zero_q.is_valid()
	zero_q.destroy()
	mut zero_r := SearchResult{}
	assert !zero_r.is_valid()
	zero_r.destroy()
}

fn test_bm25_ranker_exact_k1_zero_and_robertson_negative() ! {
	r := new_ranker(Bm25Params{
		k1:       1.2
		b:        0.75
		idf_mode: .lucene_non_negative
	}, .doc_id_asc)!
	assert r.is_valid()

	avgdl := 8.0 / 3.0
	s1 := r.score_term(2, 2, avgdl, 2, 3)!
	s2 := r.score_term(1, 4, avgdl, 2, 3)!
	assert math.abs(s1 - 0.6951314) < 1e-6
	assert math.abs(s2 - 0.3901916) < 1e-6
	assert r.score_term(0, 2, avgdl, 2, 3)! == 0.0
	assert r.score_term(1, 2, avgdl, 0, 3)! == 0.0

	// k1 = 0 -> score_term == idf regardless of tf > 0 or doc_len.
	r_k0 := new_ranker(Bm25Params{
		k1:       0.0
		b:        0.75
		idf_mode: .lucene_non_negative
	}, .doc_id_asc)!
	idf0 := r_k0.idf(2, 5)!
	assert math.abs(r_k0.score_term(1, 10, 5.0, 2, 5)! - idf0) < 1e-12
	assert math.abs(r_k0.score_term(7, 2, 5.0, 2, 5)! - idf0) < 1e-12

	// Negative Robertson IDF when df > N / 2.
	r_rob := new_ranker(Bm25Params{
		k1:       1.2
		b:        0.75
		idf_mode: .robertson_classic
	}, .doc_id_asc)!
	neg_idf := r_rob.idf(2, 3)!
	assert neg_idf < 0.0

	mut cfg := make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
	cfg = IndexConfig{
		...cfg
		bm25: Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .robertson_classic
		}
	}
	mut idx := new_index(cfg)!
	defer {
		idx.destroy()
	}
	idx.add(Document{ id: 1, body: 'common alpha' })!
	idx.add(Document{ id: 2, body: 'common beta' })!
	idx.add(Document{ id: 3, body: 'gamma' })!
	bg := bctx.background()
	mut res_all := idx.search_text(&bg, 'common', .all_terms, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	assert res_all.len() == 2
	assert res_all.at(0)!.score < 0.0
	res_all.destroy()

	mut res_thr := idx.search_text(&bg, 'common', .all_terms, SearchOptions{
		top_k:     5
		threshold: .min_score
		min_score: 0.0
	})!
	assert res_thr.len() == 0
	assert res_thr.total_matched() == 0
	res_thr.destroy()

	// Tie-breaking with -0.0 == +0.0.
	c_tie := r.compare_hits(SearchHit{ doc_id: 2, score: -0.0 }, SearchHit{ doc_id: 5, score: 0.0 })!
	assert c_tie == -1
	if _ := r.compare_hits(SearchHit{ doc_id: 1, score: math.nan() }, SearchHit{ doc_id: 2, score: 1.0 }) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_query
		errors.destroy_error(err)
	}
}

fn test_query_ast_limits_and_boolean_phrase_tag_eval() ! {
	sws := ['the']
	defer {
		unsafe { (&array(&sws)).free() }
	}
	mut idx := new_index(make_ft_cfg(.with_positions, .doc_id_asc, 1048576, sws))!
	defer {
		idx.destroy()
	}
	t_1 := ['prod', 'eu']
	t_2 := ['prod']
	t_3 := ['staging']
	defer {
		unsafe {
			(&array(&t_1)).free()
			(&array(&t_2)).free()
			(&array(&t_3)).free()
		}
	}
	idx.add(Document{ id: 1, body: 'high pressure valve', tags: t_1 })!
	idx.add(Document{ id: 2, body: 'high the pressure sensor', tags: t_2 })!
	idx.add(Document{ id: 3, body: 'pressure high sensor', tags: t_3 })!

	lim := QueryLimits{
		max_nodes:      16
		max_depth:      4
		max_text_bytes: 64
	}
	mut q_high := term_query('high', lim)!
	mut q_press := term_query('pressure', lim)!
	mut q_sens := term_query('sensor', lim)!
	mut q_prod := tag_query('prod', lim)!
	mut q_phrase := phrase_query('high pressure', lim)!
	defer {
		q_high.destroy()
		q_press.destroy()
		q_sens.destroy()
		q_prod.destroy()
		q_phrase.destroy()
	}

	bg := bctx.background()
	// Phrase respects stopword gap: only doc 1 matches "high pressure".
	mut rp := idx.search(&bg, &q_phrase, SearchOptions{ top_k: 5, threshold: .none_threshold })!
	assert rp.len() == 1
	assert rp.at(0)!.doc_id == 1
	rp.destroy()

	// Boolean: (high AND pressure) AND NOT sensor -> doc 1.
	mut q_and := q_high.and_query(&q_press, lim)!
	mut q_not := q_and.not_query(&q_sens, lim)!
	defer {
		q_and.destroy()
		q_not.destroy()
	}
	mut rb := idx.search(&bg, &q_not, SearchOptions{ top_k: 5, threshold: .none_threshold })!
	assert rb.len() == 1
	assert rb.at(0)!.doc_id == 1
	rb.destroy()

	// Pure tag query scores 1.0.
	mut rt := idx.search(&bg, &q_prod, SearchOptions{ top_k: 5, threshold: .none_threshold })!
	assert rt.len() == 2
	assert rt.at(0)!.doc_id == 1
	assert rt.at(0)!.score == 1.0
	rt.destroy()

	// Query depth limit exceeded fails closed without mutating operands.
	tight := QueryLimits{
		max_nodes:      16
		max_depth:      2
		max_text_bytes: 64
	}
	if _ := q_and.and_query(&q_sens, tight) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert q_and.depth() == 2

	// Phrase rejected on .term_freq_only.
	mut idx_tf := new_index(make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, sws))!
	defer {
		idx_tf.destroy()
	}
	idx_tf.add(Document{ id: 1, body: 'high pressure' })!
	if _ := idx_tf.search(&bg, &q_phrase, SearchOptions{ top_k: 5, threshold: .none_threshold }) {
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported
		errors.destroy_error(err)
	}
}

fn test_two_phase_prepare_commit_abort_upsert_remove_and_snapshot() ! {
	mut idx := new_index(make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
	t_dup := ['t1', 't1']
	t_1 := ['t1']
	t_2 := ['t2']
	defer {
		unsafe {
			(&array(&t_dup)).free()
			(&array(&t_1)).free()
			(&array(&t_2)).free()
		}
	}
	mut p1 := idx.prepare_add(Document{ id: 1, body: 'alpha beta', tags: t_dup })!
	assert p1.is_valid()
	assert idx.doc_count() == 0
	rev0 := idx.revision()
	idx.abort_prepared(mut p1)
	assert !p1.is_valid()
	assert idx.doc_count() == 0
	assert idx.revision() == rev0

	mut p2 := idx.prepare_add(Document{ id: 1, body: 'alpha beta', tags: t_1 })!
	idx.commit_prepared(mut p2)!
	assert !p2.is_valid()
	assert idx.doc_count() == 1
	assert idx.term_count() == 2

	// Duplicate add fails atomically.
	if _ := idx.add(Document{ id: 1, body: 'gamma' }) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_doc
		errors.destroy_error(err)
	}
	assert idx.doc_count() == 1
	assert idx.term_count() == 2

	mut snap := idx.snapshot()!
	defer {
		snap.destroy()
	}
	assert snap.doc_count() == 1

	// Upsert replaces old terms and reclaims orphan terms/tags.
	idx.upsert(Document{ id: 1, body: 'gamma', tags: t_2 })!
	assert idx.doc_count() == 1
	assert idx.term_count() == 1
	assert idx.stats().tag_count == 1

	rem := idx.remove(1)!
	assert rem.removed
	assert idx.doc_count() == 0
	assert idx.term_count() == 0
	assert idx.stats().tag_count == 0
	assert idx.stats().memory_used_bytes == 0

	// Snapshot survives index close & destroy.
	idx.close()!
	idx.destroy()
	bg := bctx.background()
	mut rs := snap.search_text(&bg, 'alpha', .all_terms, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	assert rs.len() == 1
	assert rs.at(0)!.doc_id == 1
	rs.destroy()
}

fn test_codec_corruption_mismatch_and_store_roundtrip() ! {
	cfg := make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{})
	mut idx := new_index(cfg)!
	t_v1 := ['v1']
	t_v2 := ['v2']
	defer {
		unsafe {
			(&array(&t_v1)).free()
			(&array(&t_v2)).free()
		}
	}
	idx.add(Document{ id: 1, body: 'alpha beta', tags: t_v1 })!
	idx.add(Document{ id: 2, body: 'beta gamma', tags: t_v2 })!

	mut raw := idx.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	mut idx2 := decode_bytes(raw, cfg)!
	assert idx2.doc_count() == 2
	assert idx2.term_count() == 3
	idx2.destroy()

	// Bit flip corruption -> err_corrupt.
	mut bad := []u8{len: raw.len, cap: raw.len}
	for i in 0 .. raw.len {
		bad[i] = raw[i]
	}
	bad[bad.len - 1] ^= u8(0xff)
	if _ := decode_bytes(bad, cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}
	unsafe { bad.free() }

	// Analyzer / positions mismatch -> err_analyzer_mismatch.
	cfg_mismatch := make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
	if _ := decode_bytes(raw, cfg_mismatch) {
		assert false
	} else {
		assert errors.code_of(err) == err_analyzer_mismatch
		errors.destroy_error(err)
	}

	// Store roundtrip.
	mut st := make_mem_store()!
	defer {
		st.close() or { errors.destroy_error(err) }
		st.destroy()
	}
	bg := bctx.background()
	key := [u8(`f`), `t`, `1`]
	missing := [u8(`m`), `i`, `s`]
	defer {
		unsafe {
			key.free()
			missing.free()
		}
	}
	_ = idx.save_to_store(&bg, mut st, key, .memory_only)!
	mut idx3 := load_from_store(&bg, mut st, key, cfg)!
	assert idx3.doc_count() == 2
	idx3.destroy()
	idx.destroy()

	// Missing key -> err_not_found.
	if _ := load_from_store(&bg, mut st, missing, cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_found
		errors.destroy_error(err)
	}
}

fn ft_worker_write(idx Index, start_id u32, count int, err_cnt &i64, record_err bool) {
	mut h := idx
	tags := ['live']
	defer {
		unsafe { (&array(&tags)).free() }
		h.destroy()
	}
	for i in 0 .. count {
		did := DocId(start_id + u32(i))
		h.upsert(Document{
			id:   did
			body: 'concurrent fulltext sensor pressure'
			tags: tags
		}) or {
			if record_err {
				_ = stdatomic.add_i64(err_cnt, 1)
			}
			errors.destroy_error(err)
			return
		}
	}
}

fn ft_worker_read(idx Index, iters int) {
	mut h := idx
	defer {
		h.destroy()
	}
	bg := bctx.background()
	for _ in 0 .. iters {
		mut res := h.search_text(&bg, 'sensor', .all_terms, SearchOptions{
			top_k:     5
			threshold: .none_threshold
		}) or {
			errors.destroy_error(err)
			return
		}
		res.destroy()
		mut snap := h.snapshot() or {
			errors.destroy_error(err)
			return
		}
		snap.destroy()
	}
}

fn ft_worker_close(idx Index) {
	mut h := idx
	defer {
		h.destroy()
	}
	time.sleep(2 * time.millisecond)
	h.close() or { errors.destroy_error(err) }
}

fn run_ft_tsan_workers(w1 Index, w2 Index, r1 Index, r2 Index, err_cnt &i64) {
	t1 := spawn ft_worker_write(w1, 10, 25, err_cnt, true)
	t2 := spawn ft_worker_write(w2, 100, 25, err_cnt, true)
	t3 := spawn ft_worker_read(r1, 30)
	t4 := spawn ft_worker_read(r2, 30)
	t1.wait()
	t2.wait()
	t3.wait()
	t4.wait()
}

fn run_ft_tsan_close_race(wc Index, rr Index, ww Index, err_cnt &i64) {
	tc := spawn ft_worker_close(wc)
	tr := spawn ft_worker_read(rr, 25)
	tw := spawn ft_worker_write(ww, 200, 20, err_cnt, false)
	tc.wait()
	tr.wait()
	tw.wait()
}

fn test_multithreaded_tsan_concurrency_and_close_race() ! {
	mut idx := new_index(make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
	t_live := ['live']
	defer {
		unsafe { (&array(&t_live)).free() }
	}
	idx.add(Document{ id: 1, body: 'initial sensor pressure', tags: t_live })!
	w1 := idx.clone_handle()!
	w2 := idx.clone_handle()!
	r1 := idx.clone_handle()!
	r2 := idx.clone_handle()!
	mut err_cnt := i64(0)
	run_ft_tsan_workers(w1, w2, r1, r2, &err_cnt)
	assert stdatomic.load_i64(&err_cnt) == 0
	assert idx.doc_count() == 51

	wc := idx.clone_handle()!
	rr := idx.clone_handle()!
	ww := idx.clone_handle()!
	run_ft_tsan_close_race(wc, rr, ww, &err_cnt)
	idx.destroy()
}

fn test_memory_charge_grow_shrink_and_sfts_parity() ! {
	cfg := make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{})
	mut idx := new_index(cfg)!
	defer {
		idx.destroy()
	}
	t_base := ['env']
	t_grown := ['env', 'critical_alert']
	defer {
		unsafe {
			(&array(&t_base)).free()
			(&array(&t_grown)).free()
		}
	}
	idx.add(Document{ id: 1, body: 'alpha', tags: t_base })!
	base_mem := idx.stats().memory_used_bytes
	assert base_mem > 0

	for _ in 0 .. 4 {
		idx.upsert(Document{ id: 1, body: 'alpha beta gamma delta', tags: t_grown })!
		assert idx.stats().memory_used_bytes > base_mem
		idx.upsert(Document{ id: 1, body: 'alpha', tags: t_base })!
		assert idx.stats().memory_used_bytes == base_mem
	}

	raw := idx.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	mut idx2 := decode_bytes(raw, cfg)!
	defer {
		idx2.destroy()
	}
	assert idx2.stats().memory_used_bytes == base_mem
}

fn test_container_limit_atomicity_add_and_upsert() ! {
	mut cfg := make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{})
	cfg = IndexConfig{
		...cfg
		max_containers: 1
	}
	mut idx := new_index(cfg)!
	defer {
		idx.destroy()
	}
	t1 := ['t1']
	t2 := ['t1', 't2']
	defer {
		unsafe {
			(&array(&t1)).free()
			(&array(&t2)).free()
		}
	}
	idx.add(Document{ id: 1, body: 'alpha beta', tags: t1 })!
	mem_before := idx.stats().memory_used_bytes
	rev_before := idx.revision()

	if _ := idx.add(Document{ id: 70000, body: 'gamma alpha', tags: t1 }) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert idx.term_count() == 2
	assert idx.stats().memory_used_bytes == mem_before
	assert !idx.contains(70000)
	bg := bctx.background()
	mut r_gamma := idx.search_text(&bg, 'gamma', .all_terms, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	assert r_gamma.len() == 0
	r_gamma.destroy()

	// Upsert failing budget limit leaves old doc 1 intact.
	mut bcfg := make_ft_cfg(.with_positions, .doc_id_asc, 160, []string{})
	mut bidx := new_index(bcfg)!
	defer {
		bidx.destroy()
	}
	bidx.add(Document{ id: 1, body: 'alpha', tags: t1 })!
	brev := bidx.revision()
	bmem := bidx.stats().memory_used_bytes
	if _ := bidx.upsert(Document{
		id:   1
		body: 'one two three four five six seven'
		tags: t2
	})
	{
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert bidx.revision() == brev
	assert bidx.stats().memory_used_bytes == bmem
	assert bidx.stats().total_tokens == 1
	mut bm_alpha := bidx.posting_bitmap('alpha')!
	assert bm_alpha.contains(1)
	bm_alpha.destroy()
	mut bm_tag := bidx.tag_bitmap('t1')!
	assert bm_tag.contains(1)
	bm_tag.destroy()
}

fn test_combine_and_empty_or_succeeds() ! {
	mut idx := new_index(make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
	defer {
		idx.destroy()
	}
	idx.add(Document{ id: 1, body: 'alpha' })!
	idx.add(Document{ id: 2, body: 'beta' })!
	lim := QueryLimits{
		max_nodes:      16
		max_depth:      8
		max_text_bytes: 256
	}
	mut q_miss := term_query('nonexistent', lim)!
	mut q_alpha := term_query('alpha', lim)!
	mut q_beta := term_query('beta', lim)!
	mut q_and := q_miss.and_query(&q_alpha, lim)!
	mut q_or := q_and.or_query(&q_beta, lim)!
	defer {
		q_or.destroy()
		q_and.destroy()
		q_beta.destroy()
		q_alpha.destroy()
		q_miss.destroy()
	}
	bg := bctx.background()
	mut res := idx.search(&bg, &q_or, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	defer {
		res.destroy()
	}
	assert res.len() == 1
	assert res.at(0)!.doc_id == 2
}

fn test_bm25_large_k1_no_overflow_and_sorted_postings() ! {
	r := new_ranker(Bm25Params{
		k1:       1e308
		b:        0.0
		idf_mode: .lucene_non_negative
	}, .doc_id_asc)!
	idf_v := r.idf(1, 3)!
	sc := r.score_term(2, 10, 5.0, 1, 3)!
	assert math.is_finite(sc)
	assert math.abs(sc - 2.0 * idf_v) < 1e-9

	mut idx := new_index(make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
	defer {
		idx.destroy()
	}
	idx.add(Document{ id: 10, body: 'high pressure valve' })!
	idx.add(Document{ id: 2, body: 'high pressure gauge' })!
	idx.add(Document{ id: 7, body: 'pressure high' })!
	idx.add(Document{ id: 1, body: 'high pressure' })!
	_ = idx.remove(2)!
	bg := bctx.background()
	lim := QueryLimits{
		max_nodes:      8
		max_depth:      4
		max_text_bytes: 128
	}
	mut qp := phrase_query('high pressure', lim)!
	defer {
		qp.destroy()
	}
	mut res := idx.search(&bg, &qp, SearchOptions{
		top_k:     10
		threshold: .none_threshold
	})!
	defer {
		res.destroy()
	}
	assert res.len() == 2
	assert res.at(0)!.doc_id == 1
	assert res.at(1)!.doc_id == 10
}

struct FilteredTestEnv {
mut:
	idx       Index
	bg        bctx.Context
	uninit_bm bitset.Bitmap
	all_bm    bitset.Bitmap
	sub_bm    bitset.Bitmap
}

fn test_search_text_filtered_validation() ! {
	mut env := &FilteredTestEnv{
		idx:       new_index(make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
		bg:        bctx.background()
		uninit_bm: bitset.Bitmap{}
		all_bm:    bitset.new_bitmap(bitset.BitmapConfig{
			max_containers: 16
		})!
	}
	defer {
		env.all_bm.destroy()
		env.idx.destroy()
		unsafe { free(env) }
	}
	env.idx.add(Document{ id: 1, body: 'alpha beta' })!
	opts := SearchOptions{
		top_k:     10
		threshold: .none_threshold
	}
	if mut bad := env.idx.search_text_filtered(&env.bg, 'alpha', .all_terms, &env.uninit_bm,
		opts)
	{
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	_ = env.all_bm.add(1)!
	bad_utf8 := '\xff\xfe'
	if mut bad := env.idx.search_text_filtered(&env.bg, bad_utf8, .all_terms, &env.all_bm,
		opts)
	{
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_utf8
		errors.destroy_error(err)
	}
}

fn test_search_text_filtered_parity_and_validation() ! {
	mut az_cfg := make_az_cfg([]string{})
	az_cfg = analyzer.AnalyzerConfig{
		...az_cfg
		tokenizer: .ascii_alnum
		case_fold: .turkic_lower
		locale:    'tr-TR'
	}
	mut cfg := make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{})
	cfg = IndexConfig{
		...cfg
		analyzer:     az_cfg
		query_limits: QueryLimits{
			max_nodes:      8
			max_depth:      8
			max_text_bytes: 1024
		}
	}
	mut env := &FilteredTestEnv{
		idx:    new_index(cfg)!
		bg:     bctx.background()
		all_bm: bitset.new_bitmap(bitset.BitmapConfig{
			max_containers: 16
		})!
		sub_bm: bitset.new_bitmap(bitset.BitmapConfig{
			max_containers: 16
		})!
	}
	defer {
		env.all_bm.destroy()
		env.sub_bm.destroy()
		env.idx.destroy()
		unsafe { free(env) }
	}
	env.idx.add(Document{ id: 1, body: 'I t1 t2 t3 t4 t5 t6 t7 t8 t9' })!
	env.idx.add(Document{ id: 2, body: 'I t1 t2 t3 t4 t5 t6 t7 t8 t9 t1' })!
	env.idx.add(Document{ id: 3, body: 'other t1 t2' })!

	opts := SearchOptions{
		top_k:     10
		threshold: .none_threshold
	}
	_ = env.all_bm.add(1)!
	_ = env.all_bm.add(2)!
	_ = env.all_bm.add(3)!

	// 10-token query with repeated terms + Turkic 'I' (> max_depth 8).
	q10 := 'I I t1 t2 t3 t4 t5 t6 t7 t8 t9'
	mut r_base_all := env.idx.search_text(&env.bg, q10, .all_terms, opts)!
	mut r_filt_all := env.idx.search_text_filtered(&env.bg, q10, .all_terms, &env.all_bm,
		opts)!
	assert r_filt_all.len() == r_base_all.len()
	assert r_filt_all.total_matched() == r_base_all.total_matched()
	for i in 0 .. r_base_all.len() {
		assert r_filt_all.at(i)!.doc_id == r_base_all.at(i)!.doc_id
		assert r_filt_all.at(i)!.matched_terms == r_base_all.at(i)!.matched_terms
		assert math.abs(r_filt_all.at(i)!.score - r_base_all.at(i)!.score) < 1e-12
	}
	r_base_all.destroy()
	r_filt_all.destroy()

	mut r_base_any := env.idx.search_text(&env.bg, q10, .any_term, opts)!
	mut r_filt_any := env.idx.search_text_filtered(&env.bg, q10, .any_term, &env.all_bm,
		opts)!
	assert r_filt_any.len() == r_base_any.len()
	assert r_filt_any.total_matched() == r_base_any.total_matched()
	for i in 0 .. r_base_any.len() {
		assert r_filt_any.at(i)!.doc_id == r_base_any.at(i)!.doc_id
		assert r_filt_any.at(i)!.matched_terms == r_base_any.at(i)!.matched_terms
		assert math.abs(r_filt_any.at(i)!.score - r_base_any.at(i)!.score) < 1e-12
	}
	r_base_any.destroy()
	r_filt_any.destroy()

	mut snap := env.idx.snapshot()!
	defer {
		snap.destroy()
	}
	_ = env.sub_bm.add(1)!
	mut r_sub := snap.search_text_filtered(&env.bg, 'I t1', .all_terms, &env.sub_bm, opts)!
	assert r_sub.len() == 1
	assert r_sub.at(0)!.doc_id == 1
	r_sub.destroy()
}

fn test_sfts_decode_hardened_and_utf8_errors() ! {
	cfg := make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
	mut idx := new_index(cfg)!
	defer {
		idx.destroy()
	}
	tags := ['oktag']
	defer {
		unsafe { (&array(&tags)).free() }
	}
	idx.add(Document{ id: 1, body: 'aa', tags: tags })!
	raw := idx.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	limits := fulltext_codec_limits(u64(raw.len))
	frame, _ := codec.decode_frame(raw, .crc32c, limits)!

	// 1. Inconsistent doc_len != sum(tf): change doc_len from 1 to 2 and total_tokens from 1 to 2.
	mut p_bad_tf := clone_bytes(frame.payload)
	defer {
		unsafe { p_bad_tf.free() }
	}
	put_u64_le(mut p_bad_tf, 23, u64(2)) // total_tokens = 2
	put_u32_le(mut p_bad_tf, 47, u32(2)) // doc[0].doc_len = 2 (while posting tf = 1)
	f_bad_tf := wrap_sfts_frame(p_bad_tf)!
	defer {
		unsafe { f_bad_tf.free() }
	}
	if mut bad := decode_bytes(f_bad_tf, cfg) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}

	// 2. Invalid UTF-8 term text (at offset 43 + 8 + 4 = 55).
	mut p_bad_term := clone_bytes(frame.payload)
	defer {
		unsafe { p_bad_term.free() }
	}
	p_bad_term[55] = u8(0xff)
	f_bad_term := wrap_sfts_frame(p_bad_term)!
	defer {
		unsafe { f_bad_term.free() }
	}
	if mut bad := decode_bytes(f_bad_term, cfg) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}

	// 3. Invalid UTF-8 tag text (term 'aa' + 1 posting: 43 + 8 + 4 + 2 + 4 + 8 = 69, +4 tag len = 73).
	mut p_bad_tag := clone_bytes(frame.payload)
	defer {
		unsafe { p_bad_tag.free() }
	}
	p_bad_tag[73] = u8(0xff)
	f_bad_tag := wrap_sfts_frame(p_bad_tag)!
	defer {
		unsafe { f_bad_tag.free() }
	}
	if mut bad := decode_bytes(f_bad_tag, cfg) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}
}

fn test_closed_clone_handle_max_u32_and_robertson_negative_threshold() ! {
	bg := bctx.background()
	mut cfg := make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
	cfg = IndexConfig{
		...cfg
		bm25: Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .robertson_classic
		}
	}
	mut idx := new_index(cfg)!
	defer {
		idx.destroy()
	}
	max_id := DocId(max_u32)
	idx.add(Document{ id: 1, body: 'common term' })!
	idx.add(Document{ id: 2, body: 'common term' })!
	idx.add(Document{ id: max_id, body: 'common term' })!
	assert idx.contains(max_id)

	// Robertson classic IDF is strictly negative when df == N == 3.
	mut r_none := idx.search_text(&bg, 'common', .all_terms, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	assert r_none.len() == 3 && r_none.total_matched() == 3
	neg_score := r_none.at(0)!.score
	assert neg_score < 0.0
	assert r_none.at(2)!.doc_id == max_id
	r_none.destroy()

	// min_score = 0.0 filters out all negative Robertson matches and total_matched == 0.
	mut r_zero := idx.search_text(&bg, 'common', .all_terms, SearchOptions{
		top_k:     5
		threshold: .min_score
		min_score: 0.0
	})!
	assert r_zero.len() == 0 && r_zero.total_matched() == 0
	r_zero.destroy()

	// min_score = exact negative score retains all 3 matches.
	mut r_exact := idx.search_text(&bg, 'common', .all_terms, SearchOptions{
		top_k:     2
		threshold: .min_score
		min_score: neg_score
	})!
	assert r_exact.len() == 2 && r_exact.total_matched() == 3
	r_exact.destroy()

	// SFTS encode/decode + remove with max_u32 DocId.
	raw := idx.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	mut idx2 := decode_bytes(raw, cfg)!
	defer {
		idx2.destroy()
	}
	assert idx2.contains(max_id)
	rm := idx2.remove(max_id)!
	assert rm.removed && !idx2.contains(max_id)

	// Closing Index must reject subsequent clone_handle() with err_closed.
	idx.close()!
	if mut cl := idx.clone_handle() {
		cl.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		errors.destroy_error(err)
	}
}

fn decode_hex_bytes(hex string) []u8 {
	n := hex.len / 2
	mut out := []u8{len: n, cap: n}
	for i in 0 .. n {
		hi := hex[i * 2]
		lo := hex[i * 2 + 1]
		hv := if hi >= `0` && hi <= `9` { hi - `0` } else { hi - `a` + 10 }
		lv := if lo >= `0` && lo <= `9` { lo - `0` } else { lo - `a` + 10 }
		out[i] = (hv << 4) | lv
	}
	return out
}

fn test_sfts_v010_legacy_compat_u18_v2_and_profile_guards() ! {
	// Frozen CRC32C-verified v0.1.0 SFTS v1 snapshot captured at HEAD dde692a.
	frozen_hex := '4344434601010000fc000000534654530100928ff027360b8ac4020300000000000000060000000000000002000000050000000200000001000000030000000200000003000000040000006869676801000000010000000100000001000000020000000800000070726573737572650200000001000000010000000100000003000000020000000100000001000000020000000500000076616c7665010000000100000001000000010000000400000006000000626f696c65720100000002000000010000000100000001000000030000006c6f6701000000020000000100000001000000030000000400000070726f64010000000100000003000000646576010000000200000095072560'
	mut legacy_blob := decode_hex_bytes(frozen_hex)
	defer {
		unsafe { legacy_blob.free() }
	}
	meta_v1 := inspect_sfts_header(legacy_blob)!
	assert meta_v1.format_version == fulltext_format_version
	assert meta_v1.unicode_profile == .u16_0
	assert meta_v1.analyzer_fingerprint == u64(0xc48a0b3627f08f92)
	assert meta_v1.doc_count == 2 && meta_v1.term_count == 5 && meta_v1.tag_count == 2

	mut sw := ['the']
	defer {
		unsafe { (&array(&sw)).free() }
	}
	legacy_az := analyzer.AnalyzerConfig{
		version:            .v1
		tokenizer:          .unicode_word
		normalize:          .nfc
		case_fold:          .ascii_lower
		min_token_bytes:    1
		max_token_bytes:    64
		max_tokens_per_doc: 64
		max_input_bytes:    4096
		max_output_bytes:   8192
		max_combining_run:  16
		max_stopwords:      8
		stopwords:          sw
		stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
	}
	legacy_cfg := IndexConfig{
		analyzer:            legacy_az
		positions:           .with_positions
		bm25:                Bm25Params{ k1: 1.2, b: 0.75, idf_mode: .lucene_non_negative }
		tie_break:           .doc_id_asc
		max_docs:            16
		max_terms:           64
		max_tags:            16
		query_limits:        QueryLimits{ max_nodes: 32, max_depth: 8, max_text_bytes: 1024 }
		max_containers:      16
		memory_budget_bytes: 1048576
		hash_seed:           hash.HashSeed{ k0: 3, k1: 4 }
		checksum:            codec.ChecksumPolicy.crc32c
	}

	// Opening v0.1.0 blob under .u16_0 succeeds and preserves exact query behavior.
	mut idx16 := decode_bytes(legacy_blob, legacy_cfg)!
	defer {
		idx16.destroy()
	}
	assert idx16.unicode_profile() == .u16_0
	assert idx16.analyzer_fingerprint() == u64(0xc48a0b3627f08f92)
	bg := bctx.background()
	mut r_p := idx16.search_text_with_profile(&bg, 'pressure', .all_terms, .u16_0, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	assert r_p.len() == 2
	r_p.destroy()

	// Re-encoding a .u16_0 index reproduces the frozen v0.1.0 SFTS v1 blob bit-for-bit.
	reenc := idx16.encode_bytes()!
	defer {
		unsafe { reenc.free() }
	}
	assert reenc == legacy_blob
	remeta := inspect_sfts_header(reenc)!
	assert remeta.format_version == fulltext_format_version
	assert remeta.unicode_profile == .u16_0

	// Opening v0.1.0 SFTS v1 blob under .u18_0 fails closed with err_analyzer_mismatch (110211).
	if mut bad := decode_bytes_with_profile(legacy_blob, legacy_cfg, .u18_0) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_analyzer_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}

	// Query-time profile guard fails closed with 110211 on divergence and 110201 on .unset.
	if mut badq := idx16.search_text_with_profile(&bg, 'pressure', .all_terms, .u18_0,
		SearchOptions{
			top_k:     5
			threshold: .none_threshold
		})
	{
		badq.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_analyzer_mismatch
		errors.destroy_error(err)
	}
	if mut badq2 := idx16.search_text_with_profile(&bg, 'pressure', .all_terms, .unset,
		SearchOptions{
			top_k:     5
			threshold: .none_threshold
		})
	{
		badq2.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	idx16.verify_analyzer(legacy_az, .u16_0)!
	if _ := idx16.verify_analyzer(legacy_az, .u18_0) {
		assert false
	} else {
		assert errors.code_of(err) == err_analyzer_mismatch
		errors.destroy_error(err)
	}

	// Build a .u18_0 index with NFKC, verify U+A7F1 -> 's', SFTS v2 round-trip, and Snapshot profile parity.
	nfkc_cfg := IndexConfig{
		...legacy_cfg
		analyzer: analyzer.AnalyzerConfig{
			...legacy_az
			normalize: .nfkc
		}
	}
	mut idx18 := new_index_with_profile(nfkc_cfg, .u18_0)!
	defer {
		idx18.destroy()
	}
	assert idx18.unicode_profile() == .u18_0
	body_u18 := 'ga\xea\x9f\xb1'
	idx18.add(Document{ id: 1, body: body_u18 })!
	mut r18 := idx18.search_text_with_profile(&bg, 'gas', .all_terms, .u18_0, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	assert r18.len() == 1 && r18.at(0)!.doc_id == 1
	r18.destroy()

	// Snapshot preserves .u18_0 profile and rejects .u16_0 query guard.
	mut snap18 := idx18.snapshot()!
	defer {
		snap18.destroy()
	}
	assert snap18.unicode_profile() == .u18_0
	snap18.verify_analyzer(nfkc_cfg.analyzer, .u18_0)!
	if mut bads := snap18.search_text_with_profile(&bg, 'gas', .all_terms, .u16_0, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})
	{
		bads.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_analyzer_mismatch
		errors.destroy_error(err)
	}

	// SFTS v2 encode/decode + store round-trip + table_hash tamper rejection (110211).
	raw18 := idx18.encode_bytes()!
	defer {
		unsafe { raw18.free() }
	}
	meta18 := inspect_sfts_header(raw18)!
	assert meta18.format_version == fulltext_format_version_v2
	assert meta18.unicode_profile == .u18_0
	expected_h18 := ctext.UnicodeProfile.u18_0.table_hash()!
	assert hashes_equal_32(meta18.unicode_table_hash, expected_h18)

	mut reloaded18 := decode_bytes_with_profile(raw18, nfkc_cfg, .u18_0)!
	defer {
		reloaded18.destroy()
	}
	mut rr18 := reloaded18.search_text_with_profile(&bg, 'gas', .all_terms, .u18_0, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	assert rr18.len() == 1 && rr18.at(0)!.doc_id == 1
	rr18.destroy()

	// Opening SFTS v2 (.u18_0) with .u16_0 fails closed with 110211.
	if mut bad16 := decode_bytes(raw18, nfkc_cfg) {
		bad16.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_analyzer_mismatch
		errors.destroy_error(err)
	}

	// Re-framed SFTS v2 blob with tampered table_hash byte fails closed with 110211.
	limits := fulltext_codec_limits(u64(raw18.len))
	frame18, _ := codec.decode_frame(raw18, .crc32c, limits)!
	mut tampered_payload := clone_bytes(frame18.payload)
	defer {
		unsafe { tampered_payload.free() }
	}
	tampered_payload[16] ^= u8(0x01)
	tampered_frame := wrap_sfts_frame(tampered_payload)!
	defer {
		unsafe { tampered_frame.free() }
	}
	if mut badh := decode_bytes_with_profile(tampered_frame, nfkc_cfg, .u18_0) {
		badh.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_analyzer_mismatch
		errors.destroy_error(err)
	}

	// Non-canonical SFTS v2 declaring .u16_0 is rejected as err_corrupt.
	mut noncanon_payload := clone_bytes(frame18.payload)
	defer {
		unsafe { noncanon_payload.free() }
	}
	noncanon_payload[15] = u8(ctext.UnicodeProfile.u16_0)
	noncanon_frame := wrap_sfts_frame(noncanon_payload)!
	defer {
		unsafe { noncanon_frame.free() }
	}
	if mut badnc := decode_bytes_with_profile(noncanon_frame, nfkc_cfg, .u16_0) {
		badnc.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}

	// Filtered profile-guarded search on Index and Snapshot.
	mut allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 16 })!
	defer {
		allow.destroy()
	}
	bitmap_add_u32(mut allow, 1)!
	mut rf_ok := idx18.search_text_filtered_with_profile(&bg, 'gas', .all_terms, &allow,
		.u18_0, SearchOptions{
			top_k:     5
			threshold: .none_threshold
		})!
	assert rf_ok.len() == 1 && rf_ok.at(0)!.doc_id == 1
	rf_ok.destroy()
	if mut rf_bad := idx18.search_text_filtered_with_profile(&bg, 'gas', .all_terms, &allow,
		.u16_0, SearchOptions{
			top_k:     5
			threshold: .none_threshold
		})
	{
		rf_bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_analyzer_mismatch
		errors.destroy_error(err)
	}
	mut srf_ok := snap18.search_text_filtered_with_profile(&bg, 'gas', .all_terms, &allow,
		.u18_0, SearchOptions{
			top_k:     5
			threshold: .none_threshold
		})!
	assert srf_ok.len() == 1
	srf_ok.destroy()
	if mut srf_bad := snap18.search_text_filtered_with_profile(&bg, 'gas', .all_terms,
		&allow, .u16_0, SearchOptions{
			top_k:     5
			threshold: .none_threshold
		})
	{
		srf_bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_analyzer_mismatch
		errors.destroy_error(err)
	}

	// SFTS v2 snapshot at rev == max_u64 rejects mutations without wraparound.
	mut maxrev_payload := clone_bytes(frame18.payload)
	defer {
		unsafe { maxrev_payload.free() }
	}
	put_u64_le(mut maxrev_payload, 48, max_u64)
	maxrev_frame := wrap_sfts_frame(maxrev_payload)!
	defer {
		unsafe { maxrev_frame.free() }
	}
	mut idx_maxrev := decode_bytes_with_profile(maxrev_frame, nfkc_cfg, .u18_0)!
	defer {
		idx_maxrev.destroy()
	}
	assert idx_maxrev.revision() == max_u64
	if _ := idx_maxrev.add(Document{ id: 9, body: 'overflow' }) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	if _ := idx_maxrev.remove(1) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert idx_maxrev.revision() == max_u64 && idx_maxrev.doc_count() == 1
}

fn test_shadow_migration_contract_quota_catchup_and_cutover() ! {
	src_az := analyzer.AnalyzerConfig{
		...make_az_cfg([]string{})
		normalize: .nfkc
	}
	dst_cfg := IndexConfig{
		...make_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{})
		analyzer: src_az
	}
	// 1. Quota failure before starting shadow rebuild (including SFTS v2 framing overhead).
	tiny_target_cfg := IndexConfig{
		...dst_cfg
		memory_budget_bytes: 64
	}
	tight_mig := ShadowMigrationConfig{
		source_analyzer:         src_az
		source_profile:          .u16_0
		target_config:           tiny_target_cfg
		target_profile:          .u18_0
		watermark_seq:           10
		max_catchup_entries:     8
		source_index_bytes:      59
		available_storage_bytes: 123
	}
	if _ := plan_shadow_migration(tight_mig) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// 2. Identical source and target (profile + fingerprint) fails closed.
	same_mig := ShadowMigrationConfig{
		source_analyzer:         src_az
		source_profile:          .u16_0
		target_config:           dst_cfg
		target_profile:          .u16_0
		watermark_seq:           10
		max_catchup_entries:     8
		source_index_bytes:      4096
		available_storage_bytes: 4194304
	}
	if _ := plan_shadow_migration(same_mig) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// 3. Valid plan honestly declares C4/D7 consumer prerequisites.
	mig_cfg := ShadowMigrationConfig{
		source_analyzer:         src_az
		source_profile:          .u16_0
		target_config:           dst_cfg
		target_profile:          .u18_0
		watermark_seq:           10
		max_catchup_entries:     4
		source_index_bytes:      4096
		available_storage_bytes: 4194304
	}
	plan := plan_shadow_migration(mig_cfg)!
	assert !plan.sfts_contains_raw_documents
	assert plan.requires_raw_document_source
	assert plan.requires_mutation_journal
	assert plan.source_profile == .u16_0 && plan.target_profile == .u18_0
	assert plan.source_fingerprint != plan.target_fingerprint
	assert !hashes_equal_32(plan.source_table_hash, plan.target_table_hash)

	// 4. Full lifecycle: backfill raw docs -> catch-up journal -> unquiesced reject -> atomic switch.
	mut live_u16 := new_index_with_profile(dst_cfg, .u16_0)!
	defer {
		live_u16.destroy()
	}
	raw_u18_doc := 'ga\xea\x9f\xb1'
	live_u16.add(Document{ id: 1, body: raw_u18_doc })!
	live_u16.add(Document{ id: 2, body: 'pressure sensor' })!

	mut sb := new_shadow_builder(mig_cfg)!
	defer {
		sb.destroy()
	}
	assert sb.phase() == .backfilling
	sb.backfill_doc(Document{ id: 1, body: raw_u18_doc })!
	sb.backfill_doc(Document{ id: 2, body: 'pressure sensor' })!
	assert sb.backfilled_count() == 2

	sb.begin_catchup()!
	assert sb.phase() == .catching_up
	// Pre-watermark entry ignored without advancing applied_seq or catchup count.
	sb.apply_journal_entry(JournalEntry{
		seq: 9
		op:  .remove
		doc: Document{ id: 1 }
	})!
	assert sb.applied_seq() == 10 && sb.catchup_applied() == 0

	// Post-watermark journal entries: upsert doc 3, remove doc 2.
	sb.apply_journal_entry(JournalEntry{
		seq: 11
		op:  .upsert
		doc: Document{ id: 3, body: 'boiler alert' }
	})!
	sb.apply_journal_entry(JournalEntry{
		seq: 12
		op:  .remove
		doc: Document{ id: 2 }
	})!
	assert sb.applied_seq() == 12 && sb.catchup_applied() == 2

	// Non-monotonic sequence fails closed.
	if _ := sb.apply_journal_entry(JournalEntry{
		seq: 12
		op:  .upsert
		doc: Document{ id: 4, body: 'dup' }
	})
	{
		assert false
	} else {
		assert errors.code_of(err) == err_migration_conflict
		errors.destroy_error(err)
	}

	// Unquiesced writer sequence (new write at seq 13 not yet replayed) fails closed, keeping sb usable.
	if mut bad_sw := sb.finalize_for_switch(13) {
		bad_sw.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_migration_conflict
		errors.destroy_error(err)
	}
	sb.apply_journal_entry(JournalEntry{
		seq: 13
		op:  .upsert
		doc: Document{ id: 4, body: 'late write preserved' }
	})!
	mut switched := sb.finalize_for_switch(13)!
	defer {
		switched.destroy()
	}
	assert sb.phase() == .switched
	assert switched.unicode_profile() == .u18_0
	assert switched.doc_count() == 3
	assert !switched.contains(2) && switched.contains(4)

	bg := bctx.background()
	mut res_gas := switched.search_text_with_profile(&bg, 'gas', .all_terms, .u18_0, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	})!
	assert res_gas.len() == 1 && res_gas.at(0)!.doc_id == 1
	res_gas.destroy()

	// 5. Abort mid-rebuild leaves live source completely untouched and leaks zero memory.
	mut sb_abort := new_shadow_builder(mig_cfg)!
	sb_abort.backfill_doc(Document{ id: 1, body: raw_u18_doc })!
	sb_abort.abort()
	assert sb_abort.phase() == .aborted
	sb_abort.destroy()
	sb_abort.destroy()
	assert live_u16.doc_count() == 2
}

fn test_exact_bm25_text_term_and_repeated_phrase_match_ranker_bits() ! {
	ctx := bctx.background()
	params := [
		Bm25Params{ k1: 1.2, b: 0.75, idf_mode: .lucene_non_negative },
		Bm25Params{ k1: 0.8, b: 0.75, idf_mode: .robertson_classic },
	]!
	for bm25 in params {
		cfg := IndexConfig{
			...make_ft_cfg(.with_positions, .doc_id_asc, 8388608, []string{})
			bm25:     bm25
			max_docs: 256
		}
		mut idx := new_index(cfg)!
		defer {
			idx.destroy()
		}
		idx.add(Document{ id: 250, body: 'alpha alpha gamma beta delta delta delta' })!
		for id in 10 .. 202 {
			idx.add(Document{ id: DocId(id), body: 'alpha alpha delta' })!
		}
		idx.add(Document{ id: 2, body: 'gamma alpha beta gamma gamma' })!
		idx.upsert(Document{ id: 2, body: 'gamma alpha beta gamma delta delta' })!
		idx.add(Document{ id: 300, body: 'beta beta delta delta' })!
		idx.add(Document{ id: 301, body: 'gamma gamma alpha' })!
		_ = idx.remove(301)!

		mut filter := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 4 })!
		defer {
			filter.destroy()
		}
		filter_ids := [u32(2), 250, 300, 301]!
		for id in filter_ids {
			bitmap_add_u32(mut filter, id)!
		}
		ranker := new_ranker(bm25, cfg.tie_break)!
		avgdl := 593.0 / 195.0
		score_2 := ranker.score_term(2, 6, avgdl, 2, 195)! +
			ranker.score_term(1, 6, avgdl, 194, 195)! +
			ranker.score_term(1, 6, avgdl, 3, 195)!
		score_250 := ranker.score_term(1, 7, avgdl, 2, 195)! +
			ranker.score_term(2, 7, avgdl, 194, 195)! +
			ranker.score_term(1, 7, avgdl, 3, 195)!
		score_300 := ranker.score_term(2, 4, avgdl, 3, 195)!
		opts := SearchOptions{ top_k: 8, threshold: .none_threshold }
		query := 'gamma alpha beta gamma'
		mut filtered := idx.search_text_filtered(&ctx, query, .any_term, &filter, opts)!
		mut text_all := idx.search_text(&ctx, query, .all_terms, opts)!
		mut term := term_query(query, cfg.query_limits)!
		mut phrase := phrase_query(query, cfg.query_limits)!
		mut term_hits := idx.search(&ctx, &term, opts)!
		mut phrase_hits := idx.search(&ctx, &phrase, opts)!
		defer {
			phrase_hits.destroy()
			term_hits.destroy()
			phrase.destroy()
			term.destroy()
			text_all.destroy()
			filtered.destroy()
		}
		assert filtered.len() == 3 && filtered.total_matched() == 3
		for hit in filtered.hits_view() {
			expected := match hit.doc_id {
				2 { score_2 }
				250 { score_250 }
				300 { score_300 }
				else { math.nan() }
			}
			assert math.f64_bits(hit.score) == math.f64_bits(expected)
			assert hit.matched_terms == if hit.doc_id == 300 { 1 } else { 3 }
		}
		assert text_all.len() == 2 && term_hits.len() == 2
		for i, hit in term_hits.hits_view() {
			other := text_all.at(i)!
			assert hit.doc_id == other.doc_id && hit.matched_terms == 3
			assert math.f64_bits(hit.score) == math.f64_bits(other.score)
			expected := if hit.doc_id == 2 { score_2 } else { score_250 }
			assert math.f64_bits(hit.score) == math.f64_bits(expected)
		}
		assert phrase_hits.len() == 1
		hit := phrase_hits.at(0)!
		assert hit.doc_id == 2 && hit.matched_terms == 3
		assert math.f64_bits(hit.score) == math.f64_bits(score_2)
	}
}

fn test_bmw_count_mode_bit_exact_and_robertson_fallback() ! {
	bg := bctx.background()
	mut cfg := make_ft_cfg(.term_freq_only, .doc_id_asc, 8388608, []string{})
	cfg = IndexConfig{
		...cfg
		max_docs:  1024
		max_terms: 1024
	}
	mut idx := new_index(cfg)!
	for d := 1; d <= 320; d++ {
		body := if d == 150 || d == 290 {
			'alpha alpha alpha alpha beta beta beta gamma'
		} else if d % 3 == 0 {
			'alpha gamma delta epsilon zeta eta theta'
		} else if d % 2 == 0 {
			'beta delta epsilon zeta eta theta iota'
		} else {
			'alpha beta delta epsilon zeta eta theta iota kappa'
		}
		idx.add(Document{ id: DocId(d), body: body })!
	}
	idx.upsert(Document{ id: 50, body: 'alpha alpha beta gamma' })!
	_ = idx.remove(150)!
	idx.add(Document{ id: 150, body: 'alpha alpha alpha alpha beta beta beta gamma' })!

	opts_ex := SearchOptions{
		top_k:     5
		threshold: .none_threshold
	}
	opts_bm := SearchOptions{
		top_k:      5
		threshold:  .none_threshold
		count_mode: .top_k_upper_bound
	}
	mut r_ex := idx.search_text(&bg, 'alpha beta gamma', .any_term, opts_ex)!
	mut r_bm := idx.search_text(&bg, 'alpha beta gamma', .any_term, opts_bm)!
	assert r_ex.is_total_matched_exact()
	assert !r_bm.is_total_matched_exact()
	assert r_bm.total_matched() >= r_ex.total_matched()
	assert r_bm.docs_evaluated() < r_ex.docs_evaluated()
	assert r_ex.len() == r_bm.len() && r_ex.len() == 5
	for i in 0 .. r_ex.len() {
		he := r_ex.at(i)!
		hb := r_bm.at(i)!
		assert he.doc_id == hb.doc_id
		assert he.matched_terms == hb.matched_terms
		assert math.f64_bits(he.score) == math.f64_bits(hb.score)
	}
	r_ex.destroy()
	r_bm.destroy()

	mut allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
	for d := 1; d <= 320; d += 2 {
		bitmap_add_u32(mut allow, u32(d))!
	}
	bitmap_add_u32(mut allow, 150)!
	opts_min_ex := SearchOptions{
		top_k:      5
		threshold:  .min_score
		min_score:  0.5
		count_mode: .exact_total
	}
	opts_min_bm := SearchOptions{
		top_k:      5
		threshold:  .min_score
		min_score:  0.5
		count_mode: .top_k_upper_bound
	}
	mut rf_ex := idx.search_text_filtered(&bg, 'alpha beta gamma', .any_term, &allow,
		opts_min_ex)!
	mut rf_bm := idx.search_text_filtered(&bg, 'alpha beta gamma', .any_term, &allow,
		opts_min_bm)!
	assert rf_bm.total_matched() >= rf_ex.total_matched()
	assert rf_ex.len() == rf_bm.len()
	for i in 0 .. rf_ex.len() {
		he := rf_ex.at(i)!
		hb := rf_bm.at(i)!
		assert he.doc_id == hb.doc_id && math.f64_bits(he.score) == math.f64_bits(hb.score)
	}
	rf_ex.destroy()
	rf_bm.destroy()
	allow.destroy()

	lim := QueryLimits{
		max_nodes:      16
		max_depth:      8
		max_text_bytes: 256
	}
	mut qa := term_query('alpha', lim)!
	mut qb := term_query('beta', lim)!
	mut qor := qa.or_query(&qb, lim)!
	raw := idx.encode_bytes()!
	mut dec := decode_bytes(raw, cfg)!
	unsafe { raw.free() }
	mut q_ex := dec.search(&bg, &qor, opts_ex)!
	mut q_bm := dec.search(&bg, &qor, opts_bm)!
	assert q_ex.len() == q_bm.len()
	for i in 0 .. q_ex.len() {
		assert q_ex.at(i)!.doc_id == q_bm.at(i)!.doc_id
		assert math.f64_bits(q_ex.at(i)!.score) == math.f64_bits(q_bm.at(i)!.score)
	}
	q_ex.destroy()
	q_bm.destroy()
	dec.destroy()
	qor.destroy()
	qb.destroy()
	qa.destroy()
	idx.destroy()

	rob_cfg := IndexConfig{
		...cfg
		bm25: Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .robertson_classic
		}
	}
	mut rob := new_index(rob_cfg)!
	for d := 1; d <= 20; d++ {
		body := if d <= 4 {
			'common r0'
		} else if d <= 8 {
			'common r1'
		} else if d <= 12 {
			'common r2'
		} else if d <= 16 {
			'common r3'
		} else {
			'unique'
		}
		rob.add(Document{ id: DocId(d), body: body })!
	}
	mut rr_ex := rob.search_text(&bg, 'common r0', .any_term, opts_ex)!
	mut rr_bm := rob.search_text(&bg, 'common r0', .any_term, opts_bm)!
	assert rr_bm.is_total_matched_exact()
	assert rr_ex.len() == rr_bm.len()
	for i in 0 .. rr_ex.len() {
		assert rr_ex.at(i)!.doc_id == rr_bm.at(i)!.doc_id
		assert math.f64_bits(rr_ex.at(i)!.score) == math.f64_bits(rr_bm.at(i)!.score)
	}
	rr_ex.destroy()
	rr_bm.destroy()
	rob.destroy()
}

fn test_bmw_right_nested_or_bit_exact_and_large_k1() ! {
	bg := bctx.background()
	// B4 regression: large k1 = 1.7e308 must not overflow BMW denominator or falsely skip docs!
	big_k1_cfg := IndexConfig{
		...make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
		bm25: Bm25Params{
			k1:       1.7e308
			b:        1.0
			idf_mode: .lucene_non_negative
		}
	}
	mut idx_k1 := new_index(big_k1_cfg)!
	idx_k1.add(Document{ id: 1, body: 'a b c' })!
	idx_k1.add(Document{ id: 2, body: 'z' })!
	mut rk_ex := idx_k1.search_text(&bg, 'a', .any_term, SearchOptions{
		top_k:      5
		threshold:  .min_score
		min_score:  0.1
		count_mode: .exact_total
	})!
	mut rk_bm := idx_k1.search_text(&bg, 'a', .any_term, SearchOptions{
		top_k:      5
		threshold:  .min_score
		min_score:  0.1
		count_mode: .top_k_upper_bound
	})!
	assert rk_ex.len() == 1 && rk_bm.len() == 1
	assert rk_ex.at(0)!.doc_id == rk_bm.at(0)!.doc_id
	assert math.f64_bits(rk_ex.at(0)!.score) == math.f64_bits(rk_bm.at(0)!.score)
	rk_ex.destroy()
	rk_bm.destroy()
	idx_k1.destroy()

	// B6 / Rev M3 regression: right-nested OR tree `a OR (b OR c)` must stay bit-exact!
	rn_cfg := IndexConfig{
		...make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
		bm25: Bm25Params{
			k1:       0.0
			b:        0.0
			idf_mode: .lucene_non_negative
		}
	}
	mut idx_rn := new_index(rn_cfg)!
	idx_rn.add(Document{ id: 1, body: 'a b c' })!
	idx_rn.add(Document{ id: 2, body: 'b c' })!
	idx_rn.add(Document{ id: 3, body: 'c' })!
	lim := QueryLimits{
		max_nodes:      16
		max_depth:      8
		max_text_bytes: 128
	}
	mut qa := term_query('a', lim)!
	mut qb := term_query('b', lim)!
	mut qc := term_query('c', lim)!
	mut qbc := qb.or_query(&qc, lim)!
	mut q_right := qa.or_query(&qbc, lim)!
	mut rr_ex := idx_rn.search(&bg, &q_right, SearchOptions{
		top_k:      5
		threshold:  .none_threshold
		count_mode: .exact_total
	})!
	mut rr_bm := idx_rn.search(&bg, &q_right, SearchOptions{
		top_k:      5
		threshold:  .none_threshold
		count_mode: .top_k_upper_bound
	})!
	assert rr_ex.len() == rr_bm.len() && rr_ex.len() == 3
	for i in 0 .. 3 {
		assert rr_ex.at(i)!.doc_id == rr_bm.at(i)!.doc_id
		assert math.f64_bits(rr_ex.at(i)!.score) == math.f64_bits(rr_bm.at(i)!.score)
	}
	rr_ex.destroy()
	rr_bm.destroy()
	q_right.destroy()
	qbc.destroy()
	qc.destroy()
	qb.destroy()
	qa.destroy()
	idx_rn.destroy()
}

struct DeepQueryPair {
mut:
	acc  Query
	leaf Query
}

fn test_hardening_query_limits_on_search_text_huge_topk_and_max_int_bounds() ! {
	bg := bctx.background()
	// 1. search_text and search_text_filtered must enforce index query_limits.max_text_bytes,
	//    and structured Query AST must enforce index max_nodes / max_depth / max_text_bytes
	//    even when built with wider QueryLimits!
	tight_q_cfg := IndexConfig{
		...make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
		query_limits: QueryLimits{
			max_nodes:      3
			max_depth:      2
			max_text_bytes: 20
		}
	}
	mut idx_q := new_index(tight_q_cfg)!
	defer {
		idx_q.destroy()
	}
	idx_q.add(Document{ id: 1, body: 'a b c d e f alpha beta gamma delta' })!
	if mut r := idx_q.search_text(&bg, 'aaaaaaaaaaaaaaaaaaaaaaaaa', .any_term, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	}) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	mut allow_bm := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 4 })!
	defer {
		allow_bm.destroy()
	}
	bitmap_add_u32(mut allow_bm, 1)!
	if mut r := idx_q.search_text_filtered(&bg, 'aaaaaaaaaaaaaaaaaaaaaaaaa', .all_terms, &allow_bm,
		SearchOptions{
			top_k:     5
			threshold: .none_threshold
		}) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	// Deep boolean nesting built under wide limits fails closed against tight index query_limits.
	wide_lim := QueryLimits{
		max_nodes:      128
		max_depth:      64
		max_text_bytes: 1024
	}
	mut q_pair := &DeepQueryPair{
		acc:  term_query('a', wide_lim)!
		leaf: term_query('b', wide_lim)!
	}
	defer {
		q_pair.acc.destroy()
		q_pair.leaf.destroy()
		unsafe { free(q_pair) }
	}
	for _ in 0 .. 16 {
		next_q := q_pair.acc.or_query(&q_pair.leaf, wide_lim)!
		q_pair.acc.destroy()
		q_pair.acc = next_q
	}
	assert q_pair.acc.depth() == 17 && q_pair.acc.node_count() == 33
	if mut r_deep := idx_q.search(&bg, &q_pair.acc, SearchOptions{
		top_k:     5
		threshold: .none_threshold
	}) {
		r_deep.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// 2. Huge top_k = max_int must cap heap allocation to matched candidates (exact and BMW paths).
	mut r_ex_big := idx_q.search_text(&bg, 'a b', .any_term, SearchOptions{
		top_k:      max_int
		threshold:  .none_threshold
		count_mode: .exact_total
	})!
	assert r_ex_big.len() == 1 && r_ex_big.at(0)!.doc_id == 1
	r_ex_big.destroy()
	mut r_bm_big := idx_q.search_text(&bg, 'a b', .any_term, SearchOptions{
		top_k:      max_int
		threshold:  .none_threshold
		count_mode: .top_k_upper_bound
	})!
	assert r_bm_big.len() == 1 && r_bm_big.at(0)!.doc_id == 1
	r_bm_big.destroy()

	// 3. max_docs = 1 << 32 (low 32 bits == 0) and max_int must not narrow/overflow sizing or SFTS decode!
	pow32 := int(u64(1) << 32)
	pow32_cfg := IndexConfig{
		...make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
		max_docs:  pow32
		max_terms: pow32
		max_tags:  pow32
	}
	mut idx_p32 := new_index(pow32_cfg)!
	defer {
		idx_p32.destroy()
	}
	p32_tags := ['t1', 't2']
	defer {
		unsafe { (&array(&p32_tags)).free() }
	}
	for d := 1; d <= 10; d++ {
		idx_p32.add(Document{ id: DocId(d), body: 'term_one term_two', tags: p32_tags })!
	}
	assert idx_p32.doc_count() == 10
	mut snap_p32 := idx_p32.snapshot()!
	assert snap_p32.doc_count() == 10
	snap_p32.destroy()
	raw_p32 := idx_p32.encode_bytes()!
	defer {
		unsafe { raw_p32.free() }
	}
	mut dec_p32 := decode_bytes(raw_p32, pow32_cfg)!
	assert dec_p32.doc_count() == 10
	dec_p32.destroy()

	huge_cap_cfg := IndexConfig{
		...make_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
		max_docs:  max_int
		max_terms: max_int
		max_tags:  max_int
	}
	mut idx_big := new_index(huge_cap_cfg)!
	defer {
		idx_big.destroy()
	}
	for d := 1; d <= 10; d++ {
		idx_big.add(Document{ id: DocId(d), body: 'term_one term_two' })!
	}
	assert idx_big.doc_count() == 10
	raw_big := idx_big.encode_bytes()!
	defer {
		unsafe { raw_big.free() }
	}
	mut dec_big := decode_bytes(raw_big, huge_cap_cfg)!
	assert dec_big.doc_count() == 10
	dec_big.destroy()
}
