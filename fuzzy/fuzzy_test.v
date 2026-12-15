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
