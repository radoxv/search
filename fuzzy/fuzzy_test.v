module fuzzy

import base.context as bctx
import base.errors
import codec.text as ctext
import collections.hash
import search.analyzer
import sync.stdatomic
import time

fn make_fuzzy_az_cfg(tok analyzer.TokenizerMode) analyzer.AnalyzerConfig {
	return analyzer.AnalyzerConfig{
		version:            .v1
		tokenizer:          tok
		normalize:          .nfc
		case_fold:          .ascii_lower
		min_token_bytes:    1
		max_token_bytes:    256
		max_tokens_per_doc: 16
		max_input_bytes:    512
		max_output_bytes:   1024
		max_combining_run:  16
		max_stopwords:      8
		stopword_seed:      hash.HashSeed{
			k0: 7
			k1: 13
		}
	}
}

fn make_fuzzy_cfg(unit UnitKind, tie TieBreakPolicy, prof ctext.UnicodeProfile, budget u64) IndexConfig {
	return IndexConfig{
		analyzer:            make_fuzzy_az_cfg(.whitespace)
		unicode_profile:     prof
		unit:                unit
		tie_break:           tie
		max_terms:           128
		max_term_units:      128
		memory_budget_bytes: budget
		hash_seed:           hash.HashSeed{
			k0: 19
			k1: 23
		}
	}
}

fn test_zero_value_and_unset_policies_fail_closed() ! {
	zero_cfg := IndexConfig{}
	if _ := zero_cfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if mut bad := new_index(IndexConfig{
		...make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536)
		unit: .unset
	}) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if mut bad := new_index(IndexConfig{
		...make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536)
		unicode_profile: .unset
	}) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if mut bad := new_index(IndexConfig{
		...make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536)
		tie_break: .unset
	}) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	bg := bctx.background()
	mut z := Index{}
	assert !z.is_valid()
	assert z.unit_kind() == .unset
	assert z.unicode_profile() == .unset
	if _ := z.add(1, 'hello') {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if mut r := z.search(&bg, 'hello', SearchOptions{ top_k: 5, max_distance: 2 }) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	z.destroy()

	mut zr := SearchResult{}
	assert !zr.is_valid()
	if _ := zr.at(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	zr.destroy()
}

fn test_bytes_codepoints_and_graphemes_unit_semantics() ! {
	bg := bctx.background()
	// 1. Compare .bytes vs .codepoints on multibyte UTF-8: "café" (5 bytes, 4 cp) vs "cafe" (4 bytes, 4 cp).
	// Byte distance("caf\xc3\xa9", "cafe") == 2; codepoint distance("café", "cafe") == 1.
	mut idx_b := new_index(make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536))!
	mut idx_cp := new_index(make_fuzzy_cfg(.codepoints, .term_id_asc, .u18_0, 65536))!
	defer {
		idx_b.destroy()
		idx_cp.destroy()
	}
	idx_b.add(1, 'Café')!
	idx_cp.add(1, 'Café')!

	mut rb1 := idx_b.search(&bg, 'cafe', SearchOptions{ top_k: 5, max_distance: 1 })!
	assert rb1.len() == 0
	rb1.destroy()
	mut rb2 := idx_b.search(&bg, 'cafe', SearchOptions{ top_k: 5, max_distance: 2 })!
	assert rb2.len() == 1 && rb2.at(0)!.distance == 2 && rb2.term_str(0)! == 'café'
	rb2.destroy()

	mut rcp1 := idx_cp.search(&bg, 'cafe', SearchOptions{ top_k: 5, max_distance: 1 })!
	assert rcp1.len() == 1 && rcp1.at(0)!.distance == 1 && rcp1.at(0)!.unit_len == 4
	rcp1.destroy()

	// 2. .graphemes with NFD base+combining & ZWJ emoji cluster:
	// Use .none_norm so 'e' + U+0301 stays 2 codepoints but 1 extended grapheme cluster!
	mut g_cfg := make_fuzzy_cfg(.graphemes, .term_id_asc, .u18_0, 65536)
	g_cfg = IndexConfig{
		...g_cfg
		analyzer: analyzer.AnalyzerConfig{
			...make_fuzzy_az_cfg(.whitespace)
			normalize: .none_norm
		}
	}
	mut idx_g := new_index(g_cfg)!
	defer {
		idx_g.destroy()
	}
	idx_g.add(10, 'cafe\u0301')! // 4 graphemes: c, a, f, e+U+0301
	idx_g.add(20, 'a👨‍👩‍👧‍👦b')! // 3 graphemes: a, ZWJ-family, b
	mut rg1 := idx_g.search(&bg, 'cafe', SearchOptions{ top_k: 5, max_distance: 1 })!
	assert rg1.len() == 1
	assert rg1.at(0)!.term_id == 10
	assert rg1.at(0)!.distance == 1
	assert rg1.at(0)!.unit_len == 4
	rg1.destroy()

	// Query with an unseen grapheme cluster ('x' vs ZWJ-family -> distance 1!).
	mut rg2 := idx_g.search(&bg, 'axb', SearchOptions{ top_k: 5, max_distance: 1 })!
	assert rg2.len() == 1
	assert rg2.at(0)!.term_id == 20
	assert rg2.at(0)!.distance == 1
	assert rg2.at(0)!.unit_len == 3
	rg2.destroy()
}

fn test_dynamic_threshold_tie_breaking_and_long_ukkonen_pattern() ! {
	bg := bctx.background()
	mut idx_asc := new_index(make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 262144))!
	mut idx_desc := new_index(make_fuzzy_cfg(.bytes, .term_id_desc, .u18_0, 262144))!
	defer {
		idx_asc.destroy()
		idx_desc.destroy()
	}
	// Insert worse-ID ties FIRST so dynamic threshold hits dist=1 with higher IDs,
	// then insert better-ID ties AFTER to prove dynamic threshold NEVER drops ties!
	pairs := [
		TermId(50),
		TermId(40),
		TermId(30),
		TermId(20),
		TermId(10),
	]
	words := ['cat', 'bat', 'rat', 'mat', 'hat']
	defer {
		unsafe {
			(&array(&pairs)).free()
			(&array(&words)).free()
		}
	}
	for i in 0 .. pairs.len {
		idx_asc.add(pairs[i], words[i])!
		idx_desc.add(pairs[i], words[i])!
	}
	// Query "zat": all 5 words have distance == 1.
	mut r_asc := idx_asc.search(&bg, 'zat', SearchOptions{ top_k: 2, max_distance: 3 })!
	defer {
		r_asc.destroy()
	}
	assert r_asc.len() == 2
	assert r_asc.at(0)!.term_id == 10 && r_asc.at(0)!.distance == 1
	assert r_asc.at(1)!.term_id == 20 && r_asc.at(1)!.distance == 1
	assert r_asc.final_threshold() == 1

	mut r_desc := idx_desc.search(&bg, 'zat', SearchOptions{ top_k: 2, max_distance: 3 })!
	defer {
		r_desc.destroy()
	}
	assert r_desc.len() == 2
	assert r_desc.at(0)!.term_id == 50 && r_desc.at(0)!.distance == 1
	assert r_desc.at(1)!.term_id == 40 && r_desc.at(1)!.distance == 1
	assert r_desc.final_threshold() == 1

	// Long pattern (> 64 units) exercises kernels.edit Ukkonen banded DP fallback.
	long_base := 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' // 68 bytes
	long_d1 := 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' // 1 subst
	long_d3 := 'baaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab' // 3 subst
	idx_asc.add(101, long_d1)!
	idx_asc.add(102, long_d3)!
	mut r_long := idx_asc.search(&bg, long_base, SearchOptions{ top_k: 2, max_distance: 3 })!
	defer {
		r_long.destroy()
	}
	assert r_long.len() == 2
	assert r_long.at(0)!.term_id == 101 && r_long.at(0)!.distance == 1
	assert r_long.at(1)!.term_id == 102 && r_long.at(1)!.distance == 3
}

fn test_mutations_budget_atomicity_validation_and_close() ! {
	bg := bctx.background()
	mut idx := new_index(make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 256))!
	defer {
		idx.destroy()
	}

	// TermId == 0 rejected.
	if _ := idx.add(0, 'alpha') {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_term_id
		errors.destroy_error(err)
	}
	// Invalid UTF-8 rejected.
	if _ := idx.add(1, '\xff\xfe') {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_utf8
		errors.destroy_error(err)
	}
	// Empty or multi-token rejected.
	if _ := idx.add(1, '') {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_query
		errors.destroy_error(err)
	}
	if _ := idx.add(1, 'two words') {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_query
		errors.destroy_error(err)
	}

	idx.add(1, 'boiler')!
	// Duplicate add fails atomically.
	if _ := idx.add(1, 'sensor') {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_term
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert idx.term_count() == 1

	// Upsert replaces term.
	idx.upsert(1, 'sensor')!
	mut rs := idx.search(&bg, 'sensor', SearchOptions{ top_k: 2, max_distance: 0 })!
	assert rs.len() == 1 && rs.at(0)!.term_id == 1 && rs.term_str(0)! == 'sensor'
	rs.destroy()

	// Memory budget exhaustion is strictly atomic.
	before_cnt := idx.term_count()
	before_mem := idx.stats().memory_used_bytes
	mut hit_budget := false
	for i := 2; i < 40; i++ {
		idx.add(TermId(i), 'longvocabularytermvalue') or {
			assert errors.code_of(err) == err_limit_exceeded
			assert errors.category_of(err) == .limit_exceeded
			errors.destroy_error(err)
			hit_budget = true
			break
		}
	}
	assert hit_budget
	assert idx.term_count() >= before_cnt
	assert idx.stats().memory_used_bytes >= before_mem

	// Remove existing & absent.
	rm1 := idx.remove(1)!
	assert rm1.removed && !idx.contains(1)
	rm_miss := idx.remove(999)!
	assert !rm_miss.removed

	// Canceled context fails closed.
	mut bg_mut := bctx.background()
	mut cctx, mut cancel := bctx.with_cancel(mut bg_mut, bctx.ContextOptions{
		max_callbacks: 4
		max_children:  4
	})!
	defer {
		cancel.close()
		cctx.destroy()
	}
	cancel.cancel()
	if mut rc := idx.search(&cctx, 'sensor', SearchOptions{ top_k: 2, max_distance: 1 }) {
		rc.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}

	// Close rejects subsequent operations across cloned handles.
	mut cl := idx.clone_handle()!
	defer {
		cl.destroy()
	}
	idx.close()!
	idx.close()!
	if _ := cl.add(500, 'valve') {
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		errors.destroy_error(err)
	}
}

fn fuzzy_worker_write(idx Index, start_id u32, count int, err_cnt &i64) {
	mut h := idx
	defer {
		h.destroy()
	}
	for i in 0 .. count {
		h.upsert(TermId(start_id + u32(i)), 'temperature') or {
			_ = stdatomic.add_i64(err_cnt, 1)
			errors.destroy_error(err)
			return
		}
	}
}

fn fuzzy_worker_read(idx Index, iters int, err_cnt &i64) {
	mut h := idx
	defer {
		h.destroy()
	}
	bg := bctx.background()
	for _ in 0 .. iters {
		mut res := h.search(&bg, 'temperatur', SearchOptions{
			top_k:        5
			max_distance: 2
		}) or {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code != err_closed {
				_ = stdatomic.add_i64(err_cnt, 1)
			}
			return
		}
		res.destroy()
	}
}

fn fuzzy_worker_close(idx Index) {
	mut h := idx
	defer {
		h.destroy()
	}
	time.sleep(2 * time.millisecond)
	h.close() or { errors.destroy_error(err) }
}

fn run_fuzzy_tsan_workers(w1 Index, w2 Index, r1 Index, r2 Index, err_cnt &i64) {
	t1 := spawn fuzzy_worker_write(w1, 10, 20, err_cnt)
	t2 := spawn fuzzy_worker_write(w2, 50, 20, err_cnt)
	t3 := spawn fuzzy_worker_read(r1, 25, err_cnt)
	t4 := spawn fuzzy_worker_read(r2, 25, err_cnt)
	t1.wait()
	t2.wait()
	t3.wait()
	t4.wait()
}

fn run_fuzzy_tsan_close_race(wc Index, rr Index, err_cnt &i64) {
	tc := spawn fuzzy_worker_close(wc)
	tr := spawn fuzzy_worker_read(rr, 20, err_cnt)
	tc.wait()
	tr.wait()
}

fn test_fuzzy_multithreaded_tsan_concurrency() ! {
	mut idx := new_index(make_fuzzy_cfg(.codepoints, .term_id_asc, .u18_0, 1048576))!
	idx.add(1, 'temperature')!
	w1 := idx.clone_handle()!
	w2 := idx.clone_handle()!
	r1 := idx.clone_handle()!
	r2 := idx.clone_handle()!
	mut err_cnt := i64(0)
	run_fuzzy_tsan_workers(w1, w2, r1, r2, &err_cnt)
	assert stdatomic.load_i64(&err_cnt) == 0
	assert idx.term_count() == 41

	wc := idx.clone_handle()!
	rr := idx.clone_handle()!
	run_fuzzy_tsan_close_race(wc, rr, &err_cnt)
	assert stdatomic.load_i64(&err_cnt) == 0
	idx.destroy()
}

fn test_grapheme_small_max_terms_churn_reclamation_and_bounds() ! {
	bg := bctx.background()
	// 1. max_terms: 1 with max_term_units: 64 must accept multi-cluster grapheme terms.
	small_cfg := IndexConfig{
		...make_fuzzy_cfg(.graphemes, .term_id_asc, .u18_0, 1048576)
		max_terms:      1
		max_term_units: 64
	}
	mut idx1 := new_index(small_cfg)!
	defer {
		idx1.destroy()
	}
	idx1.add(1, 'abcdefghijkl')!
	// Unbounded top_k (max_int) must NOT panic/OOM.
	mut r_bigk := idx1.search(&bg, 'abcdefghijkl', SearchOptions{
		top_k:        max_int
		max_distance: 2
	})!
	assert r_bigk.len() == 1 && r_bigk.at(0)!.term_id == 1 && r_bigk.at(0)!.distance == 0
	r_bigk.destroy()

	// 2. Sustained grapheme churn on small max_terms reclaims dead clusters without exhaustion.
	churn_cfg := IndexConfig{
		...make_fuzzy_cfg(.graphemes, .term_id_asc, .u18_0, 1048576)
		max_terms:      8
		max_term_units: 8
	}
	mut idx_ch := new_index(churn_cfg)!
	defer {
		idx_ch.destroy()
	}
	idx_ch.add(99, 'anchor')!
	for i in 0 .. 200 {
		// Distinct 2-byte UTF-8 letters U+0100 + i to generate 200 unique grapheme clusters.
		cp := u32(0x0100) + u32(i)
		mut b := [u8(0xc0 | (cp >> 6)), u8(0x80 | (cp & 0x3f))]
		defer {
			unsafe { b.free() }
		}
		s := b.bytestr()
		defer {
			unsafe { s.free() }
		}
		idx_ch.upsert(1, s)!
	}
	assert idx_ch.term_count() == 2 && idx_ch.contains(99)

	// 3. Removing all grapheme terms reclaims 100% of cluster budget; tight budget stays atomic.
	tight_cfg := IndexConfig{
		...make_fuzzy_cfg(.graphemes, .term_id_asc, .u18_0, 63)
		max_terms:      4
		max_term_units: 8
	}
	mut idx_t := new_index(tight_cfg)!
	defer {
		idx_t.destroy()
	}
	idx_t.add(1, 'a')! // slot(32+1+1+4=38) + cluster(24+1=25) = 63 bytes exact
	st_before := idx_t.stats()
	// Rejected add must leave stats completely unchanged (strict error atomicity).
	if _ := idx_t.add(2, 'bcde') {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	st_after := idx_t.stats()
	assert st_after.term_count == st_before.term_count
	assert st_after.memory_used_bytes == st_before.memory_used_bytes
	assert st_after.revision == st_before.revision

	// Removing term 1 drops memory_used_bytes to 0 so 'b' fits inside the 63-byte budget.
	_ = idx_t.remove(1)!
	assert idx_t.stats().memory_used_bytes == 0
	idx_t.add(2, 'b')!
	assert idx_t.term_count() == 1 && idx_t.contains(2)

	// 4. Excessive max_terms fails closed before hash-map capacity overflow.
	if mut bad_big := new_index(IndexConfig{
		...make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536)
		max_terms: 1073741824
	})
	{
		bad_big.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
}

fn test_trie_automaton_exact_truncated_and_errors() ! {
	bg := bctx.background()
	cfg := make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 262144)
	mut tr := new_trie_index(cfg)!
	defer {
		tr.destroy()
	}
	assert tr.is_valid() && tr.unit_kind() == .bytes && tr.unicode_profile() == .u18_0
	assert tr.analyzer_fingerprint() != 0

	// Duplicate analyzed term strings under distinct TermIds must both be returned cleanly.
	tr.add(10, 'temperature')!
	tr.add(20, 'Temperature')!
	tr.add(30, 'temperatur')!
	tr.add(40, 'tempering')!
	tr.add(50, 'tempo')!
	tr.add(60, 'temporar')!
	assert tr.term_count() == 6 && tr.contains(20)

	// Exact top-k with ample max_states: truncated == false.
	mut r1 := tr.search(&bg, 'temperatur', AutomatonSearchOptions{
		top_k:        4
		max_distance: 2
		max_states:   4096
	})!
	defer {
		r1.destroy()
	}
	assert r1.is_valid() && !r1.is_truncated()
	assert r1.len() == 3
	assert r1.at(0)!.term_id == 30 && r1.at(0)!.distance == 0
	assert r1.at(1)!.term_id == 10 && r1.at(1)!.distance == 1
	assert r1.at(2)!.term_id == 20 && r1.at(2)!.distance == 1
	assert r1.term_str(0)! == 'temperatur'

	// Tight max_states triggers explicit truncated == true without crashing or leaking.
	mut r_trunc := tr.search(&bg, 'temperatur', AutomatonSearchOptions{
		top_k:        4
		max_distance: 2
		max_states:   1
	})!
	defer {
		r_trunc.destroy()
	}
	assert r_trunc.is_truncated() && r_trunc.states_visited() == 1

	// Upsert + remove update trie cleanly.
	tr.upsert(50, 'temperatures')!
	rm := tr.remove(20)!
	assert rm.removed && !tr.contains(20) && tr.term_count() == 5
	mut r2 := tr.search(&bg, 'temperatures', AutomatonSearchOptions{
		top_k:        3
		max_distance: 1
		max_states:   4096
	})!
	defer {
		r2.destroy()
	}
	assert !r2.is_truncated() && r2.len() == 2
	assert r2.at(0)!.term_id == 50 && r2.at(0)!.distance == 0
	assert r2.at(1)!.term_id == 10 && r2.at(1)!.distance == 1

	// Fail-closed options: max_distance > 2, max_states < 1, zero-value, closed.
	if mut bad_k := tr.search(&bg, 'tempo', AutomatonSearchOptions{
		top_k:        2
		max_distance: 3
		max_states:   100
	})
	{
		bad_k.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_query
		errors.destroy_error(err)
	}
	if mut bad_st := tr.search(&bg, 'tempo', AutomatonSearchOptions{
		top_k:        2
		max_distance: 1
		max_states:   0
	})
	{
		bad_st.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_query
		errors.destroy_error(err)
	}
	mut zt := TrieIndex{}
	if mut rz := zt.search(&bg, 'x', AutomatonSearchOptions{
		top_k:        1
		max_distance: 1
		max_states:   10
	})
	{
		rz.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	tr.close()!
	if _ := tr.add(99, 'late') {
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		errors.destroy_error(err)
	}
}

fn test_qgram_short_terms_repeated_grams_and_errors() ! {
	bg := bctx.background()
	base_cfg := make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 262144)
	// Invalid q rejected fail-closed.
	if mut bad1 := new_qgram_index(QGramConfig{ base: base_cfg, q: 1 }) {
		bad1.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if mut bad7 := new_qgram_index(QGramConfig{ base: base_cfg, q: 7 }) {
		bad7.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	mut qg := new_qgram_index(QGramConfig{ base: base_cfg, q: 3 })!
	defer {
		qg.destroy()
	}
	assert qg.is_valid() && qg.q() == 3
	// Short terms (< q), repeated-gram terms, and longer terms.
	qg.add(1, 'a')!
	qg.add(2, 'ab')!
	qg.add(3, 'abc')!
	qg.add(4, 'aaaaa')!
	qg.add(5, 'aabaa')!
	qg.add(6, 'banana')!
	qg.add(7, 'bandana')!
	qg.add(8, 'cabana')!

	// Short query 'a' with k=1 must find 'a' (d=0) and 'ab' (d=1) via fallback (0 FN).
	mut rs := qg.search(&bg, 'a', SearchOptions{ top_k: 5, max_distance: 1 })!
	defer {
		rs.destroy()
	}
	assert rs.len() == 2 && rs.at(0)!.term_id == 1 && rs.at(1)!.term_id == 2

	// Repeated q-gram query 'aaaaa' with k=1 MUST find 'aabaa' (d=1) — tests multiplicity!
	mut rr := qg.search(&bg, 'aaaaa', SearchOptions{ top_k: 5, max_distance: 1 })!
	defer {
		rr.destroy()
	}
	assert rr.len() == 2 && rr.at(0)!.term_id == 4 && rr.at(1)!.term_id == 5

	// k=2 on 'banana' finds 'banana'(0), 'bandana'(1), 'cabana'(2).
	mut rb := qg.search(&bg, 'banana', SearchOptions{ top_k: 5, max_distance: 2 })!
	defer {
		rb.destroy()
	}
	assert rb.len() == 3
	assert rb.at(0)!.term_id == 6 && rb.at(0)!.distance == 0
	assert rb.at(1)!.term_id == 7 && rb.at(1)!.distance == 1
	assert rb.at(2)!.term_id == 8 && rb.at(2)!.distance == 2

	// Upsert + remove update postings and length buckets cleanly.
	qg.upsert(8, 'bananas')!
	_ = qg.remove(2)!
	assert !qg.contains(2) && qg.term_count() == 7
	mut rb2 := qg.search(&bg, 'banana', SearchOptions{ top_k: 5, max_distance: 1 })!
	defer {
		rb2.destroy()
	}
	assert rb2.len() == 3
	assert rb2.at(0)!.term_id == 6 && rb2.at(1)!.term_id == 7 && rb2.at(2)!.term_id == 8
}

fn test_symspell_deletes_and_bktree_osa_fail_closed() ! {
	bg := bctx.background()
	base_cfg := make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 524288)

	// AC-60: SymSpell DeleteIndex
	if mut bd := new_delete_index(DeleteConfig{
		base:              base_cfg
		max_edit_distance: 3
		prefix_length:     7
	})
	{
		bd.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	mut di := new_delete_index(DeleteConfig{
		base:              base_cfg
		max_edit_distance: 2
		prefix_length:     6
	})!
	defer {
		di.destroy()
	}
	assert di.is_valid() && di.max_edit_distance() == 2 && di.prefix_length() == 6
	di.add(1, 'instrumentation')!
	di.add(2, 'instrumented')!
	di.add(3, 'instrument')!
	di.add(4, 'cat')!
	di.add(5, 'car')!
	di.add(6, 'a')!

	// Query exceeding prefix_length still finds exact k=2 matches!
	mut r_long := di.search(&bg, 'instrumentatxon', SearchOptions{ top_k: 3, max_distance: 2 })!
	defer {
		r_long.destroy()
	}
	assert r_long.len() == 1 && r_long.at(0)!.term_id == 1 && r_long.at(0)!.distance == 1

	// Query exceeding configured max_edit_distance fails closed.
	if mut r_bad := di.search(&bg, 'cat', SearchOptions{ top_k: 3, max_distance: 3 }) {
		r_bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_query
		errors.destroy_error(err)
	}

	// AC-61: BK-Tree strictly rejects .damerau_osa (violates triangle inequality) and .unset!
	if mut bk_unset := new_bktree_index(BkTreeConfig{
		base:   base_cfg
		metric: .unset
	})
	{
		bk_unset.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	if mut bk_osa := new_bktree_index(BkTreeConfig{
		base:   base_cfg
		metric: .damerau_osa
	})
	{
		bk_osa.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_metric
		assert errors.category_of(err) == .unsupported
		errors.destroy_error(err)
	}

	mut bk := new_bktree_index(BkTreeConfig{
		base:   base_cfg
		metric: .levenshtein
	})!
	defer {
		bk.destroy()
	}
	assert bk.is_valid() && bk.metric() == .levenshtein
	bk.add(1, 'book')!
	bk.add(2, 'books')!
	bk.add(3, 'cake')!
	bk.add(4, 'boo')!
	bk.add(5, 'book')! // duplicate string under distinct TermId
	mut rbk := bk.search(&bg, 'book', SearchOptions{ top_k: 4, max_distance: 1 })!
	defer {
		rbk.destroy()
	}
	assert rbk.len() == 4
	assert rbk.at(0)!.term_id == 1 && rbk.at(0)!.distance == 0
	assert rbk.at(1)!.term_id == 5 && rbk.at(1)!.distance == 0
	assert rbk.at(2)!.term_id == 2 && rbk.at(2)!.distance == 1
	assert rbk.at(3)!.term_id == 4 && rbk.at(3)!.distance == 1
	_ = bk.remove(1)!
	assert !bk.contains(1) && bk.contains(5) && bk.term_count() == 4
}

struct FuzzyMultiWorkerArgs {
	trie   TrieIndex
	qgram  QGramIndex
	del    DeleteIndex
	bk     BkTreeIndex
	errors &i64
}

fn fuzzy_multi_worker(args FuzzyMultiWorkerArgs) {
	mut tr := args.trie
	mut qg := args.qgram
	mut di := args.del
	mut bk := args.bk
	defer {
		tr.destroy()
		qg.destroy()
		di.destroy()
		bk.destroy()
	}
	bg := bctx.background()
	for _ in 0 .. 20 {
		mut rt := tr.search(&bg, 'temperatur', AutomatonSearchOptions{
			top_k:        3
			max_distance: 2
			max_states:   4096
		}) or {
			errors.destroy_error(err)
			_ = stdatomic.add_i64(args.errors, 1)
			continue
		}
		if rt.len() < 1 {
			_ = stdatomic.add_i64(args.errors, 1)
		}
		rt.destroy()

		mut rq := qg.search(&bg, 'temperatur', SearchOptions{ top_k: 3, max_distance: 2 }) or {
			errors.destroy_error(err)
			_ = stdatomic.add_i64(args.errors, 1)
			continue
		}
		if rq.len() < 1 {
			_ = stdatomic.add_i64(args.errors, 1)
		}
		rq.destroy()

		mut rd := di.search(&bg, 'temperatur', SearchOptions{ top_k: 3, max_distance: 2 }) or {
			errors.destroy_error(err)
			_ = stdatomic.add_i64(args.errors, 1)
			continue
		}
		if rd.len() < 1 {
			_ = stdatomic.add_i64(args.errors, 1)
		}
		rd.destroy()

		mut rb := bk.search(&bg, 'temperatur', SearchOptions{ top_k: 3, max_distance: 2 }) or {
			errors.destroy_error(err)
			_ = stdatomic.add_i64(args.errors, 1)
			continue
		}
		if rb.len() < 1 {
			_ = stdatomic.add_i64(args.errors, 1)
		}
		rb.destroy()
	}
}

struct FuzzyTsanBox {
mut:
	errors i64
}

fn run_additive_fuzzy_workers(a1 FuzzyMultiWorkerArgs, a2 FuzzyMultiWorkerArgs, a3 FuzzyMultiWorkerArgs, a4 FuzzyMultiWorkerArgs) {
	t1 := spawn fuzzy_multi_worker(a1)
	t2 := spawn fuzzy_multi_worker(a2)
	t3 := spawn fuzzy_multi_worker(a3)
	t4 := spawn fuzzy_multi_worker(a4)
	t1.wait()
	t2.wait()
	t3.wait()
	t4.wait()
}

fn test_concurrent_additive_fuzzy_indices_tsan() ! {
	cfg := make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 524288)
	mut tr := new_trie_index(cfg)!
	mut qg := new_qgram_index(QGramConfig{ base: cfg, q: 3 })!
	mut di := new_delete_index(DeleteConfig{ base: cfg, max_edit_distance: 2, prefix_length: 7 })!
	mut bk := new_bktree_index(BkTreeConfig{ base: cfg, metric: .levenshtein })!
	words := ['temperature', 'temperatur', 'tempering', 'pressure', 'sensor', 'turbine']
	defer {
		unsafe { (&array(&words)).free() }
	}
	for i, w in words {
		id := TermId(i + 1)
		tr.add(id, w)!
		qg.add(id, w)!
		di.add(id, w)!
		bk.add(id, w)!
	}

	mut box := &FuzzyTsanBox{}
	a1 := FuzzyMultiWorkerArgs{
		trie:   tr.clone_handle()!
		qgram:  qg.clone_handle()!
		del:    di.clone_handle()!
		bk:     bk.clone_handle()!
		errors: &box.errors
	}
	a2 := FuzzyMultiWorkerArgs{
		trie:   tr.clone_handle()!
		qgram:  qg.clone_handle()!
		del:    di.clone_handle()!
		bk:     bk.clone_handle()!
		errors: &box.errors
	}
	a3 := FuzzyMultiWorkerArgs{
		trie:   tr.clone_handle()!
		qgram:  qg.clone_handle()!
		del:    di.clone_handle()!
		bk:     bk.clone_handle()!
		errors: &box.errors
	}
	a4 := FuzzyMultiWorkerArgs{
		trie:   tr.clone_handle()!
		qgram:  qg.clone_handle()!
		del:    di.clone_handle()!
		bk:     bk.clone_handle()!
		errors: &box.errors
	}
	run_additive_fuzzy_workers(a1, a2, a3, a4)
	errs := stdatomic.load_i64(&box.errors)
	unsafe { free(box) }
	tr.destroy()
	qg.destroy()
	di.destroy()
	bk.destroy()
	assert errs == 0
}

fn test_fuzzy_grapheme_rejected_add_nfd_expansion_churn_and_max_int_k() ! {
	bg := bctx.background()
	// 1. B1 regression: rejected over-budget add in .graphemes mode after remove triggers cluster
	// compaction; TrieIndex, QGramIndex, and DeleteIndex must resync and still find 'def' at k=0!
	g_cfg := IndexConfig{
		...make_fuzzy_cfg(.graphemes, .term_id_asc, .u18_0, 520)
		max_terms:      4
		max_term_units: 32
	}
	mut g_tr := new_trie_index(g_cfg)!
	g_tr.add(1, 'abc')!
	g_tr.add(2, 'def')!
	_ = g_tr.remove(1)!
	if _ := g_tr.add(3, 'abcdefghijklmnopqrstuvwxyz') {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	mut r_gtr := g_tr.search(&bg, 'def', AutomatonSearchOptions{
		top_k:        3
		max_distance: 0
		max_states:   1024
	})!
	assert r_gtr.len() == 1 && r_gtr.at(0)!.term_id == 2 && r_gtr.at(0)!.distance == 0
	r_gtr.destroy()
	g_tr.destroy()

	g_qcfg := QGramConfig{
		base: IndexConfig{
			...make_fuzzy_cfg(.graphemes, .term_id_asc, .u18_0, 760)
			max_terms:      4
			max_term_units: 32
		}
		q:    2
	}
	mut g_qg := new_qgram_index(g_qcfg)!
	g_qg.add(1, 'abc')!
	g_qg.add(2, 'def')!
	_ = g_qg.remove(1)!
	if _ := g_qg.add(3, 'abcdefghijklmnopqrstuvwxyz') {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	mut r_gqg := g_qg.search(&bg, 'def', SearchOptions{ top_k: 3, max_distance: 0 })!
	assert r_gqg.len() == 1 && r_gqg.at(0)!.term_id == 2 && r_gqg.at(0)!.distance == 0
	r_gqg.destroy()
	g_qg.destroy()

	g_dcfg := DeleteConfig{
		base:              IndexConfig{
			...make_fuzzy_cfg(.graphemes, .term_id_asc, .u18_0, 760)
			max_terms:      4
			max_term_units: 32
		}
		max_edit_distance: 1
		prefix_length:     4
	}
	mut g_di := new_delete_index(g_dcfg)!
	g_di.add(1, 'abc')!
	g_di.add(2, 'def')!
	_ = g_di.remove(1)!
	if _ := g_di.add(3, 'abcdefghijklmnopqrstuvwxyz') {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	mut r_gdi := g_di.search(&bg, 'def', SearchOptions{ top_k: 3, max_distance: 0 })!
	assert r_gdi.len() == 1 && r_gdi.at(0)!.term_id == 2 && r_gdi.at(0)!.distance == 0
	r_gdi.destroy()
	g_di.destroy()

	// 2. B2 regression: Unicode NFD expansion ('각' 3B raw -> 9B NFD) must be preflighted accurately!
	nfd_az := analyzer.AnalyzerConfig{
		version:            .v1
		tokenizer:          .whitespace
		normalize:          .nfd
		case_fold:          .none_fold
		min_token_bytes:    1
		max_token_bytes:    64
		max_tokens_per_doc: 8
		max_input_bytes:    256
		max_output_bytes:   256
		max_combining_run:  16
		max_stopwords:      0
		stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
	}
	nfd_qcfg := QGramConfig{
		base: IndexConfig{
			analyzer:            nfd_az
			unicode_profile:     .u18_0
			unit:                .bytes
			tie_break:           .term_id_asc
			max_terms:           2
			max_term_units:      16
			memory_budget_bytes: 300
			hash_seed:           hash.HashSeed{ k0: 3, k1: 4 }
		}
		q:    2
	}
	mut nfd_qg := new_qgram_index(nfd_qcfg)!
	if _ := nfd_qg.add(1, '각') {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert nfd_qg.term_count() == 0 && !nfd_qg.contains(1)
	nfd_qg.destroy()

	// 3. M1/M2 churn regression: max_terms=1 identical upsert + 40 fresh unique upserts never leak keys!
	one_qcfg := QGramConfig{
		base: IndexConfig{
			...make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536)
			max_terms:      1
			max_term_units: 8
		}
		q:    2
	}
	mut q_churn := new_qgram_index(one_qcfg)!
	q_churn.add(1, 'ab')!
	q_churn.upsert(1, 'ab')!
	churn_words := ['aa', 'bb', 'cc', 'dd', 'ee', 'ff', 'gg', 'hh', 'ii', 'jj', 'kk', 'll', 'mm',
		'nn', 'oo', 'pp', 'qq', 'rr', 'ss', 'tt']
	defer {
		unsafe { (&array(&churn_words)).free() }
	}
	for w in churn_words {
		q_churn.upsert(1, w)!
	}
	assert q_churn.term_count() == 1
	// Overflow-safe max_distance = max_int must return exact match without signed overflow!
	mut r_max_q := q_churn.search(&bg, 'tt', SearchOptions{ top_k: 3, max_distance: max_int })!
	assert r_max_q.len() == 1 && r_max_q.at(0)!.term_id == 1 && r_max_q.at(0)!.distance == 0
	r_max_q.destroy()
	q_churn.destroy()

	one_dcfg := DeleteConfig{
		base:              IndexConfig{
			...make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536)
			max_terms:      1
			max_term_units: 8
		}
		max_edit_distance: 1
		prefix_length:     1
	}
	mut d_churn := new_delete_index(one_dcfg)!
	d_churn.add(1, 'a')!
	d_churn.upsert(1, 'a')!
	for w in churn_words {
		d_churn.upsert(1, w)!
	}
	assert d_churn.term_count() == 1
	d_churn.destroy()

	mut bk_max := new_bktree_index(BkTreeConfig{
		base:   make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536)
		metric: .levenshtein
	})!
	bk_max.add(1, 'tt')!
	mut r_max_bk := bk_max.search(&bg, 'tt', SearchOptions{ top_k: 3, max_distance: max_int })!
	assert r_max_bk.len() == 1 && r_max_bk.at(0)!.term_id == 1 && r_max_bk.at(0)!.distance == 0
	r_max_bk.destroy()
	bk_max.destroy()
}

fn test_hardening_qgram_upsert_atomicity_repeated_grams_and_dup_priority() ! {
	bg := bctx.background()
	// 1. QGramIndex.upsert replacing a repeated-gram term ('aaaaaaaaaa': 5 unique q-grams, 240B aux)
	//    with a distinct-gram term ('abcdefghijklmnop': 18 unique q-grams, 864B aux) under tight budget
	//    must fail atomically without mutating term 1 or desyncing memory accounting!
	//    Old total = 43 + 240 = 283B. Add preflight = 43 + 12*48 = 619B <= 850B.
	//    New actual total = 49 + 864 = 913B > 850B.
	//    Buggy preflight estimates old_posts = 12 -> reclaim_aux = 352 -> est_extra = 512 -> 49+240+512 = 801 <= 850!
	qcfg := QGramConfig{
		base: IndexConfig{
			...make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 850)
			max_terms:      4
			max_term_units: 16
		}
		q:    3
	}
	mut qg := new_qgram_index(qcfg)!
	defer {
		qg.destroy()
	}
	qg.add(1, 'aaaaaaaaaa')!
	used_before := qg.stats().memory_used_bytes
	if _ := qg.upsert(1, 'abcdefghijklmnop') {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert qg.term_count() == 1
	assert qg.stats().memory_used_bytes == used_before
	mut r_old := qg.search(&bg, 'aaaaaaaaaa', SearchOptions{ top_k: 2, max_distance: 0 })!
	assert r_old.len() == 1 && r_old.at(0)!.term_id == 1 && r_old.term_str(0)! == 'aaaaaaaaaa'
	r_old.destroy()
	mut r_new := qg.search(&bg, 'abcdefghijklmnop', SearchOptions{ top_k: 2, max_distance: 0 })!
	assert r_new.len() == 0
	r_new.destroy()

	// 2. Duplicate add() on QGramIndex and DeleteIndex at tight map capacity must return
	//    err_duplicate_term (not err_limit_exceeded).
	dup_qcfg := QGramConfig{
		base: IndexConfig{
			...make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536)
			max_terms:      1
			max_term_units: 1
		}
		q:    2
	}
	mut q_dup := new_qgram_index(dup_qcfg)!
	defer {
		q_dup.destroy()
	}
	q_dup.add(1, 'a')!
	// Passing 'ab' (> max_term_units=1) or '' on existing ID must still report err_duplicate_term first.
	if _ := q_dup.add(1, 'ab') {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_term
		errors.destroy_error(err)
	}
	if _ := q_dup.add(1, '') {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_term
		errors.destroy_error(err)
	}

	dup_dcfg := DeleteConfig{
		base:              IndexConfig{
			...make_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536)
			max_terms:      1
			max_term_units: 1
		}
		max_edit_distance: 1
		prefix_length:     1
	}
	mut d_dup := new_delete_index(dup_dcfg)!
	defer {
		d_dup.destroy()
	}
	d_dup.add(1, 'a')!
	if _ := d_dup.add(1, 'ab') {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_term
		errors.destroy_error(err)
	}
	if _ := d_dup.add(1, '') {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_term
		errors.destroy_error(err)
	}
}

fn test_hardening_all_fuzzy_indices_churn_eviction_and_oracle_parity() ! {
	bg := bctx.background()
	words := [
		'a',
		'aa',
		'aaa',
		'aaaaa',
		'cat',
		'car',
		'cart',
		'care',
		'café',
		'cafe',
		'naïve',
		'naive',
		'instrument',
		'instrumentation',
		'temperature',
		'temperatur',
		'zeta',
		'alpha',
		'beta',
		'gamma',
		'delta',
		'epsilon',
		'hello',
		'hallo',
	]
	queries := ['a', 'aaaa', 'cat', 'cafe', 'instrumentatxon', 'temperatur', 'alpa', 'helo']
	units := [UnitKind.bytes, .codepoints, .graphemes]
	defer {
		unsafe {
			(&array(&words)).free()
			(&array(&queries)).free()
			(&array(&units)).free()
		}
	}
	for u in units {
		cfg := IndexConfig{
			...make_fuzzy_cfg(u, .term_id_asc, .u18_0, 262144)
			max_terms:      32
			max_term_units: 64
		}
		mut oracle := new_index(cfg)!
		mut tr := new_trie_index(cfg)!
		mut qg := new_qgram_index(QGramConfig{ base: cfg, q: 3 })!
		mut dl := new_delete_index(DeleteConfig{ base: cfg, max_edit_distance: 2, prefix_length: 7 })!
		mut bk := new_bktree_index(BkTreeConfig{ base: cfg, metric: .levenshtein })!

		mut rng := u64(0x9e3779b97f4a7c15) ^ u64(int(u) + 1)
		for step in 0 .. 200 {
			rng ^= rng << 13
			rng ^= rng >> 7
			rng ^= rng << 17
			tid := TermId(1 + int(rng % u64(24)))
			w := words[int((rng >> 8) % u64(words.len))]
			op := int((rng >> 16) % u64(3))
			if op == 0 {
				// remove (eviction / slot reuse / dead-byte churn)
				r0 := oracle.remove(tid)!
				r1 := tr.remove(tid)!
				r2 := qg.remove(tid)!
				r3 := dl.remove(tid)!
				r4 := bk.remove(tid)!
				assert r0.removed == r1.removed && r0.removed == r2.removed
					&& r0.removed == r3.removed && r0.removed == r4.removed
			} else if op == 1 || oracle.contains(tid) {
				// upsert
				oracle.upsert(tid, w)!
				tr.upsert(tid, w)!
				qg.upsert(tid, w)!
				dl.upsert(tid, w)!
				bk.upsert(tid, w)!
			} else {
				// add
				oracle.add(tid, w)!
				tr.add(tid, w)!
				qg.add(tid, w)!
				dl.add(tid, w)!
				bk.add(tid, w)!
			}
			if (step + 1) % 50 == 0 {
				cnt := oracle.term_count()
				assert tr.term_count() == cnt && qg.term_count() == cnt
					&& dl.term_count() == cnt && bk.term_count() == cnt
				for q in queries {
					mut ro := oracle.search(&bg, q, SearchOptions{ top_k: 5, max_distance: 2 })!
					mut rt := tr.search(&bg, q, AutomatonSearchOptions{
						top_k:        5
						max_distance: 2
						max_states:   65536
					})!
					mut rq := qg.search(&bg, q, SearchOptions{ top_k: 5, max_distance: 2 })!
					mut rd := dl.search(&bg, q, SearchOptions{ top_k: 5, max_distance: 2 })!
					mut rb := bk.search(&bg, q, SearchOptions{ top_k: 5, max_distance: 2 })!
					assert !rt.is_truncated()
					assert rt.len() == ro.len() && rq.len() == ro.len()
						&& rd.len() == ro.len() && rb.len() == ro.len()
					for hi in 0 .. ro.len() {
						ho := ro.at(hi)!
						assert rt.at(hi)!.term_id == ho.term_id && rt.at(hi)!.distance == ho.distance
						assert rq.at(hi)!.term_id == ho.term_id && rq.at(hi)!.distance == ho.distance
						assert rd.at(hi)!.term_id == ho.term_id && rd.at(hi)!.distance == ho.distance
						assert rb.at(hi)!.term_id == ho.term_id && rb.at(hi)!.distance == ho.distance
					}
					ro.destroy()
					rt.destroy()
					rq.destroy()
					rd.destroy()
					rb.destroy()
				}
			}
		}
		// Evict everything and verify memory accounting returns cleanly to 0 across all 5 indices.
		for id in 1 .. 25 {
			_ = oracle.remove(TermId(id))!
			_ = tr.remove(TermId(id))!
			_ = qg.remove(TermId(id))!
			_ = dl.remove(TermId(id))!
			_ = bk.remove(TermId(id))!
		}
		assert oracle.stats().memory_used_bytes == 0
		assert tr.stats().memory_used_bytes == 0
		assert qg.stats().memory_used_bytes == 0
		assert dl.stats().memory_used_bytes == 0
		assert bk.stats().memory_used_bytes == 0

		oracle.destroy()
		tr.destroy()
		qg.destroy()
		dl.destroy()
		bk.destroy()
	}
}
