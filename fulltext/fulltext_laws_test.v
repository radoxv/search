module fulltext

import base.context as bctx
import collections.hash
import kernels.random
import math
import search.analyzer

struct OracleDoc {
	id     DocId
	tokens []string
	tags   []string
}

fn law_cfg() IndexConfig {
	return IndexConfig{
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
			stopwords:          []string{}
			stopword_seed:      hash.HashSeed{ k0: 5, k1: 6 }
		}
		positions:           .with_positions
		bm25:                Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .lucene_non_negative
		}
		tie_break:           .doc_id_asc
		max_docs:            256
		max_terms:           1024
		max_tags:            128
		query_limits:        QueryLimits{
			max_nodes:      64
			max_depth:      16
			max_text_bytes: 2048
		}
		max_containers:      16
		memory_budget_bytes: 2097152
		hash_seed:           hash.HashSeed{ k0: 7, k1: 8 }
		checksum:            .crc32c
	}
}

fn oracle_has_token(toks []string, target string) bool {
	for t in toks {
		if t == target {
			return true
		}
	}
	return false
}

fn oracle_count_token(toks []string, target string) int {
	mut c := 0
	for t in toks {
		if t == target {
			c++
		}
	}
	return c
}

fn oracle_bm25_term(docs []OracleDoc, target string, k1 f64, b f64, doc_idx int) f64 {
	n := docs.len
	if n == 0 {
		return 0.0
	}
	mut total_len := 0
	mut df := 0
	for d in docs {
		total_len += d.tokens.len
		if oracle_has_token(d.tokens, target) {
			df++
		}
	}
	if df == 0 {
		return 0.0
	}
	tf := oracle_count_token(docs[doc_idx].tokens, target)
	if tf == 0 {
		return 0.0
	}
	avgdl := f64(total_len) / f64(n)
	dl := f64(docs[doc_idx].tokens.len)
	idf := math.log(1.0 + (f64(n) - f64(df) + 0.5) / (f64(df) + 0.5))
	return idf * (f64(tf) * (k1 + 1.0)) / (f64(tf) + k1 * (1.0 - b + b * dl / avgdl))
}

fn test_law_boolean_set_algebra_and_bm25_oracle_parity() ! {
	vocab := ['alpha', 'beta', 'gamma', 'delta', 'epsilon']
	tag_vocab := ['prod', 'eu', 'us']
	defer {
		unsafe {
			(&array(&vocab)).free()
			(&array(&tag_vocab)).free()
		}
	}
	mut rng := random.seeded(random.Seed{ lo: 2026, hi: 1337 }, .pcg32_v1)!
	mut idx := new_index(law_cfg())!
	defer {
		idx.destroy()
	}

	mut oracle := []OracleDoc{cap: 30}
	unsafe {
		oracle.flags.set(.noslices)
	}
	defer {
		for mut od in oracle {
			unsafe {
				od.tokens.free()
				od.tags.free()
			}
		}
		unsafe { oracle.free() }
	}

	for i := 1; i <= 30; i++ {
		n_tok := int(rng.next_u64_bounded(6)!) + 2
		mut toks := []string{cap: n_tok}
		unsafe {
			toks.flags.set(.noslices)
		}
		mut body_buf := []u8{cap: 64}
		unsafe {
			body_buf.flags.set(.noslices)
		}
		mut row_ok := false
		defer {
			if !row_ok {
				unsafe {
					(&array(&toks)).free()
					body_buf.free()
				}
			}
		}
		for j in 0 .. n_tok {
			idx_w := int(rng.next_u64_bounded(u64(vocab.len))!)
			w := vocab[idx_w]
			toks << w
			if j > 0 {
				body_buf << u8(` `)
			}
			for ch in 0 .. w.len {
				body_buf << w[ch]
			}
		}
		body := body_buf.bytestr()
		unsafe { body_buf.free() }
		idx_tg := int(rng.next_u64_bounded(u64(tag_vocab.len))!)
		tg := tag_vocab[idx_tg]
		mut tgs := []string{len: 1, cap: 1}
		tgs[0] = tg
		idx.add(Document{ id: DocId(i), body: body, tags: tgs }) or {
			unsafe {
				body.free()
				(&array(&tgs)).free()
			}
			return err
		}
		unsafe { body.free() }
		oracle << OracleDoc{
			id:     DocId(i)
			tokens: toks
			tags:   tgs
		}
		row_ok = true
	}

	bg := bctx.background()
	lim := QueryLimits{
		max_nodes:      32
		max_depth:      8
		max_text_bytes: 256
	}
	mut qa := term_query('alpha', lim)!
	mut qb := term_query('beta', lim)!
	mut qg := term_query('gamma', lim)!
	mut q_prod := tag_query('prod', lim)!
	mut q_and := qa.and_query(&qb, lim)!
	mut q_or := qa.or_query(&qg, lim)!
	mut q_not := q_or.not_query(&q_prod, lim)!
	defer {
		qa.destroy()
		qb.destroy()
		qg.destroy()
		q_prod.destroy()
		q_and.destroy()
		q_or.destroy()
		q_not.destroy()
	}

	// Verify (alpha AND beta) exact BM25 parity within 1e-12.
	mut r_and := idx.search(&bg, &q_and, SearchOptions{ top_k: 50, threshold: .none_threshold })!
	defer {
		r_and.destroy()
	}
	mut expected_and := 0
	for di in 0 .. oracle.len {
		if oracle_has_token(oracle[di].tokens, 'alpha')
			&& oracle_has_token(oracle[di].tokens, 'beta') {
			expected_and++
			exp_score := oracle_bm25_term(oracle, 'alpha', 1.2, 0.75, di) +
				oracle_bm25_term(oracle, 'beta', 1.2, 0.75, di)
			mut found := false
			for h in r_and.hits_view() {
				if h.doc_id == oracle[di].id {
					assert math.abs(h.score - exp_score) < 1e-12
					found = true
					break
				}
			}
			assert found
		}
	}
	assert r_and.len() == expected_and

	// Verify ((alpha OR gamma) AND NOT tag(prod)) exact set & score parity.
	mut r_not := idx.search(&bg, &q_not, SearchOptions{ top_k: 50, threshold: .none_threshold })!
	defer {
		r_not.destroy()
	}
	mut expected_not := 0
	for di in 0 .. oracle.len {
		in_lhs := oracle_has_token(oracle[di].tokens, 'alpha')
			|| oracle_has_token(oracle[di].tokens, 'gamma')
		in_rhs := oracle_has_token(oracle[di].tags, 'prod')
		if in_lhs && !in_rhs {
			expected_not++
			exp_score := oracle_bm25_term(oracle, 'alpha', 1.2, 0.75, di) +
				oracle_bm25_term(oracle, 'gamma', 1.2, 0.75, di)
			mut found := false
			for h in r_not.hits_view() {
				if h.doc_id == oracle[di].id {
					assert math.abs(h.score - exp_score) < 1e-12
					found = true
					break
				}
			}
			assert found
		}
	}
	assert r_not.len() == expected_not
}

fn test_law_tf_monotonicity_and_churn_roundtrip() ! {
	r := new_ranker(Bm25Params{
		k1:       1.2
		b:        0.75
		idf_mode: .lucene_non_negative
	}, .doc_id_asc)!
	// Strict TF monotonicity for k1 > 0 && idf > 0 (equal doc_len).
	mut prev := 0.0
	for tf := 1; tf <= 10; tf++ {
		s := r.score_term(tf, 20, 15.0, 2, 10)!
		assert s > prev
		prev = s
	}

	// Upsert/remove churn + snapshot isolation + SFTS round-trip.
	cfg := law_cfg()
	mut idx := new_index(cfg)!
	defer {
		idx.destroy()
	}
	t_v1 := ['v1']
	t_v2 := ['v2']
	defer {
		unsafe {
			(&array(&t_v1)).free()
			(&array(&t_v2)).free()
		}
	}
	for i := 1; i <= 10; i++ {
		idx.add(Document{ id: DocId(i), body: 'sensor alpha', tags: t_v1 })!
	}
	mut snap := idx.snapshot()!
	defer {
		snap.destroy()
	}
	for i := 1; i <= 5; i++ {
		_ = idx.remove(DocId(i))!
	}
	for i := 6; i <= 10; i++ {
		idx.upsert(Document{ id: DocId(i), body: 'actuator beta', tags: t_v2 })!
	}
	assert idx.doc_count() == 5
	assert snap.doc_count() == 10

	raw := idx.encode_bytes()!
	defer {
		unsafe { raw.free() }
	}
	mut idx2 := decode_bytes(raw, cfg)!
	defer {
		idx2.destroy()
	}
	assert idx2.doc_count() == 5
	assert idx2.term_count() == 2
	bg := bctx.background()
	mut res1 := idx.search_text(&bg, 'beta', .all_terms, SearchOptions{
		top_k:     10
		threshold: .none_threshold
	})!
	mut res2 := idx2.search_text(&bg, 'beta', .all_terms, SearchOptions{
		top_k:     10
		threshold: .none_threshold
	})!
	defer {
		res1.destroy()
		res2.destroy()
	}
	assert res1.len() == 5 && res2.len() == 5
	for i in 0 .. 5 {
		assert res1.at(i)!.doc_id == res2.at(i)!.doc_id
		assert math.abs(res1.at(i)!.score - res2.at(i)!.score) < 1e-12
	}
}

// Independent brute-force linear positional intersection oracle (no galloping, no shortest-list
// driver, no leapfrog) verifying AC-63 bit-exact match and BM25 score parity across imbalanced
// position lists, repeated phrase tokens, stopword gaps, and edge deltas.
fn oracle_phrase_matches(doc_tokens []string, ts &analyzer.TokenStream, p0 int) bool {
	m := ts.len()
	if m == 0 {
		return false
	}
	first := ts.term_str(0) or { return false }
	for start := 0; start < doc_tokens.len; start++ {
		if doc_tokens[start] != first {
			continue
		}
		mut ok := true
		for i := 1; i < m; i++ {
			tm := ts.meta(i) or { return false }
			tok := ts.term_str(i) or { return false }
			target := start + (tm.position - p0)
			if target < 0 || target >= doc_tokens.len || doc_tokens[target] != tok {
				ok = false
				break
			}
		}
		if ok {
			return true
		}
	}
	return false
}

fn oracle_phrase_bm25(doc_raw_tokens [][]string, ts &analyzer.TokenStream, doc_idx int) f64 {
	// Sum exact BM25 score across unique phrase terms (matching fulltext.eval_phrase_node).
	m := ts.len()
	n := doc_raw_tokens.len
	if m == 0 || n == 0 {
		return 0.0
	}
	mut total_len := 0
	for dt in doc_raw_tokens {
		for w in dt {
			if w != 'the' {
				total_len++
			}
		}
	}
	mut dl := 0
	for w in doc_raw_tokens[doc_idx] {
		if w != 'the' {
			dl++
		}
	}
	avgdl := f64(total_len) / f64(n)
	mut sum := 0.0
	for i in 0 .. m {
		tok := ts.term_str(i) or { continue }
		// Deduplicate phrase terms.
		mut seen := false
		for prev in 0 .. i {
			pt := ts.term_str(prev) or { continue }
			if pt == tok {
				seen = true
				break
			}
		}
		if seen {
			continue
		}
		mut df := 0
		for dt in doc_raw_tokens {
			for w in dt {
				if w == tok {
					df++
					break
				}
			}
		}
		mut tf := 0
		for w in doc_raw_tokens[doc_idx] {
			if w == tok {
				tf++
			}
		}
		if df == 0 || tf == 0 {
			continue
		}
		idf := math.log(1.0 + (f64(n) - f64(df) + 0.5) / (f64(df) + 0.5))
		k1 := 1.2
		b := 0.75
		dl_norm := 1.0 - b + b * f64(dl) / avgdl
		sum += idf * (f64(tf) * (1.0 + 1.0 / k1)) / (f64(tf) / k1 + dl_norm)
	}
	return sum
}

fn check_ac63_phrase_against_oracle(idx &Index, az &analyzer.Analyzer, bg &bctx.Context, doc_raw_tokens [][]string, phrase string) ! {
	mut ts := az.analyze(phrase)!
	defer {
		ts.destroy()
	}
	m0 := ts.meta(0)!
	lim := QueryLimits{ max_nodes: 16, max_depth: 4, max_text_bytes: 128 }
	mut q := phrase_query(phrase, lim)!
	defer {
		q.destroy()
	}
	mut res := idx.search(bg, &q, SearchOptions{
		top_k:     64
		threshold: .none_threshold
	})!
	defer {
		res.destroy()
	}

	mut expected_count := 0
	for di in 0 .. doc_raw_tokens.len {
		did := DocId(di + 1)
		want := oracle_phrase_matches(doc_raw_tokens[di], &ts, m0.position)
		mut got := false
		mut got_score := 0.0
		for h in res.hits_view() {
			if h.doc_id == did {
				got = true
				got_score = h.score
				break
			}
		}
		assert got == want
		if want {
			exp_score := oracle_phrase_bm25(doc_raw_tokens, &ts, di)
			assert math.abs(got_score - exp_score) < 1e-12
			expected_count++
		}
	}
	assert res.len() == expected_count
}

fn test_law_ac63_positional_skip_intersection_matches_linear_oracle() ! {
	mut sw := ['the']
	defer {
		unsafe { (&array(&sw)).free() }
	}
	az_cfg := analyzer.AnalyzerConfig{
		version:            .v1
		tokenizer:          .ascii_alnum
		normalize:          .none_norm
		case_fold:          .ascii_lower
		min_token_bytes:    1
		max_token_bytes:    32
		max_tokens_per_doc: 1024
		max_input_bytes:    16384
		max_output_bytes:   16384
		max_combining_run:  8
		max_stopwords:      8
		stopwords:          sw
		stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
	}
	cfg := IndexConfig{
		analyzer:            az_cfg
		positions:           .with_positions
		bm25:                Bm25Params{ k1: 1.2, b: 0.75, idf_mode: .lucene_non_negative }
		tie_break:           .doc_id_asc
		max_docs:            64
		max_terms:           64
		max_tags:            16
		query_limits:        QueryLimits{ max_nodes: 32, max_depth: 8, max_text_bytes: 512 }
		max_containers:      16
		memory_budget_bytes: 4194304
		hash_seed:           hash.HashSeed{ k0: 5, k1: 6 }
		checksum:            .crc32c
	}
	mut idx := new_index(cfg)!
	defer {
		idx.destroy()
	}

	// Build deterministic corpus with heavily skewed frequencies, repeated tokens, and stopword gaps.
	vocab := ['a', 'a', 'a', 'a', 'a', 'b', 'b', 'c', 'the', 'rare']
	defer {
		unsafe { (&array(&vocab)).free() }
	}
	mut rng := random.seeded(random.seed_from_u64(0xac63_0001), .pcg32_v1)!
	mut doc_raw_tokens := [][]string{cap: 30}
	unsafe { doc_raw_tokens.flags.set(.noslices) }
	defer {
		for i in 0 .. doc_raw_tokens.len {
			unsafe { (&array(&doc_raw_tokens[i])).free() }
		}
		unsafe { doc_raw_tokens.free() }
	}
	for d := 1; d <= 30; d++ {
		len := 12 + int(rng.next_u64_bounded(120)!)
		mut toks := []string{cap: len}
		mut body_buf := []u8{cap: len * 6}
		unsafe {
			toks.flags.set(.noslices)
			body_buf.flags.set(.noslices)
		}
		mut pushed := false
		defer {
			unsafe {
				if body_buf.cap > 0 {
					body_buf.free()
				}
				if !pushed {
					(&array(&toks)).free()
				}
			}
		}
		for j in 0 .. len {
			w := if j == 0 && d % 5 == 0 {
				'rare'
			} else if j == len - 1 && d % 3 == 0 {
				'rare'
			} else {
				vocab[int(rng.next_u64_bounded(u64(vocab.len))!)]
			}
			toks << w
			if j > 0 {
				body_buf << u8(` `)
			}
			for ch in 0 .. w.len {
				body_buf << w[ch]
			}
		}
		body := body_buf.bytestr()
		defer {
			unsafe { body.free() }
		}
		idx.add(Document{ id: DocId(d), body: body })!
		doc_raw_tokens << toks
		pushed = true
	}

	// Test diverse phrases: rare-last, rare-middle, rare-first, repeated tokens, stopword gap, near-miss.
	phrases := [
		'a rare',
		'rare a',
		'a rare a',
		'a a rare',
		'a the rare',
		'a a a',
		'b a b',
		'a b c',
		'rare the b',
	]
	defer {
		unsafe { (&array(&phrases)).free() }
	}
	bg := bctx.background()
	mut az := analyzer.new_analyzer(az_cfg)!
	defer {
		az.destroy()
	}
	for phrase in phrases {
		check_ac63_phrase_against_oracle(&idx, &az, &bg, doc_raw_tokens, phrase)!
	}
}

// Direct block-bound oracle + randomized bit-exact BMW differential test across BM25 parameter
// corners (k1 in {0.0, 0.8, 1.2, 2.0}, b in {0.0, 0.75, 1.0}) and both tie-break policies.
fn test_law_bmw_block_bounds_and_bit_exact_topk_parity() ! {
	bg := bctx.background()
	k1s := [0.0, 0.8, 1.2, 2.0]
	bs := [0.0, 0.75, 1.0]
	ties := [TieBreakPolicy.doc_id_asc, .doc_id_desc]
	vocab := ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
	defer {
		unsafe {
			(&array(&k1s)).free()
			(&array(&bs)).free()
			(&array(&ties)).free()
			(&array(&vocab)).free()
		}
	}
	for k1 in k1s {
		for b in bs {
			for tie in ties {
				mut cfg := law_cfg()
				cfg = IndexConfig{
					...cfg
					bm25:      Bm25Params{
						k1:       k1
						b:        b
						idf_mode: .lucene_non_negative
					}
					tie_break: tie
					max_docs:  512
					max_terms: 256
				}
				mut idx := new_index(cfg)!
				mut rng := random.seeded(random.seed_from_u64(0xac62_1001), .pcg32_v1)!
				for d := 1; d <= 260; d++ {
					n_tok := 1 + int(rng.next_u64_bounded(16)!)
					mut buf := []u8{cap: 64}
					unsafe { buf.flags.set(.noslices) }
					for ti in 0 .. n_tok {
						w := vocab[int(rng.next_u64_bounded(u64(vocab.len)) or {
							unsafe { buf.free() }
							return err
						})]
						if ti > 0 {
							buf << u8(` `)
						}
						for ch in 0 .. w.len {
							buf << w[ch]
						}
					}
					body := buf.bytestr()
					unsafe { buf.free() }
					idx.add(Document{ id: DocId(d), body: body }) or {
						unsafe { body.free() }
						return err
					}
					unsafe { body.free() }
				}
				// Apply middle upsert & delete to verify block rebuild invariants.
				idx.upsert(Document{ id: 129, body: 'a a a b b' })!
				_ = idx.remove(65)!
				// Verify EVERY single posting block's conservative upper bound >= true max BM25!
				idx.state.mtx.lock()
				bounds_ok := idx.state.data.verify_all_block_bounds()!
				idx.state.mtx.unlock()
				assert bounds_ok == 1

				mut snap := idx.snapshot()!
				queries := ['a b', 'a b c d', 'c d e f g']
				for q in queries {
					mut r_ex := snap.search_text(&bg, q, .any_term, SearchOptions{
						top_k:      8
						threshold:  .none_threshold
						count_mode: .exact_total
					}) or {
						unsafe { (&array(&queries)).free() }
						snap.destroy()
						idx.destroy()
						return err
					}
					mut r_bm := snap.search_text(&bg, q, .any_term, SearchOptions{
						top_k:      8
						threshold:  .none_threshold
						count_mode: .top_k_upper_bound
					}) or {
						r_ex.destroy()
						unsafe { (&array(&queries)).free() }
						snap.destroy()
						idx.destroy()
						return err
					}
					assert r_bm.total_matched() >= r_ex.total_matched()
					assert r_ex.len() == r_bm.len()
					for i in 0 .. r_ex.len() {
						he := r_ex.at(i) or {
							r_bm.destroy()
							r_ex.destroy()
							unsafe { (&array(&queries)).free() }
							snap.destroy()
							idx.destroy()
							return err
						}
						hb := r_bm.at(i) or {
							r_bm.destroy()
							r_ex.destroy()
							unsafe { (&array(&queries)).free() }
							snap.destroy()
							idx.destroy()
							return err
						}
						assert he.doc_id == hb.doc_id
						assert he.matched_terms == hb.matched_terms
						assert math.f64_bits(he.score) == math.f64_bits(hb.score)
					}
					r_bm.destroy()
					r_ex.destroy()
				}
				unsafe { (&array(&queries)).free() }
				snap.destroy()
				idx.destroy()
			}
		}
	}
}

// Extreme-parameter BMW soundness & bit-exact parity: tests k1 across true subnormal min_f64
// to max_f64, b at boundaries {0.0, 1e-12, 0.999999999999, 1.0}, >200 docs with true avgdl < 1.0
// (sparse empty docs), high TF (80 repeats), ubiquitous IDF (df == N), and DocId(max_u32).
fn test_law_bmw_extreme_parameters_skew_and_max_u32_soundness() ! {
	bg := bctx.background()
	min_subnormal := math.f64_from_bits(u64(1))
	max_finite_f64 := math.f64_from_bits(u64(0x7fefffffffffffff))
	extreme_k1s := [0.0, min_subnormal, 1e-9, 1.0, 1.0000000000000002, 1e6, 1e300, max_finite_f64]
	extreme_bs := [0.0, 1e-12, 0.999999999999, 1.0]
	defer {
		unsafe {
			(&array(&extreme_k1s)).free()
			(&array(&extreme_bs)).free()
		}
	}
	// Build a high-TF body (80 repeats of 'hot' + 'rare').
	mut hot_buf := []u8{cap: 400}
	unsafe { hot_buf.flags.set(.noslices) }
	for i in 0 .. 80 {
		if i > 0 {
			hot_buf << u8(` `)
		}
		hot_buf << u8(`h`)
		hot_buf << u8(`o`)
		hot_buf << u8(`t`)
	}
	hot_buf << u8(` `)
	hot_buf << u8(`r`)
	hot_buf << u8(`a`)
	hot_buf << u8(`r`)
	hot_buf << u8(`e`)
	hot_body := hot_buf.bytestr()
	unsafe { hot_buf.free() }
	defer {
		unsafe { hot_body.free() }
	}

	for k1 in extreme_k1s {
		for b in extreme_bs {
			mut cfg := law_cfg()
			cfg = IndexConfig{
				...cfg
				bm25:           Bm25Params{
					k1:       k1
					b:        b
					idf_mode: .lucene_non_negative
				}
				tie_break:      .doc_id_desc
				max_docs:       512
				max_terms:      256
				max_containers: 64
			}
			mut idx := new_index(cfg)!
			// 240 docs with ~85% empty docs -> true avgdl < 1.0, plus high-TF doc and max_u32 doc.
			for d := 1; d <= 240; d++ {
				if d == 131 {
					idx.add(Document{ id: DocId(d), body: hot_body })!
				} else if d % 10 == 1 {
					idx.add(Document{ id: DocId(d), body: 'all hot' })!
				} else if d % 10 == 2 {
					idx.add(Document{ id: DocId(d), body: 'all' })!
				} else {
					idx.add(Document{ id: DocId(d), body: '' })!
				}
			}
			idx.add(Document{ id: DocId(max_u32), body: 'all hot hot hot' })!
			idx.upsert(Document{ id: 61, body: 'all hot hot' })!
			_ = idx.remove(71)!
			assert idx.stats().avg_doc_len < 1.0

			idx.state.mtx.lock()
			bounds_ok := idx.state.data.verify_all_block_bounds()!
			idx.state.mtx.unlock()
			assert bounds_ok == 1

			mut r_ex := idx.search_text(&bg, 'all hot rare', .any_term, SearchOptions{
				top_k:      5
				threshold:  .none_threshold
				count_mode: .exact_total
			})!
			mut r_bm := idx.search_text(&bg, 'all hot rare', .any_term, SearchOptions{
				top_k:      5
				threshold:  .none_threshold
				count_mode: .top_k_upper_bound
			})!
			assert !r_bm.is_total_matched_exact()
			assert r_bm.total_matched() >= r_ex.total_matched()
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
			idx.destroy()
		}
	}

	// Ubiquitous-term corpus (df == N across 140 docs -> multiple BMW blocks at min positive IDF).
	ubiq_cfg := IndexConfig{
		...law_cfg()
		bm25:      Bm25Params{
			k1:       max_finite_f64
			b:        1.0
			idf_mode: .lucene_non_negative
		}
		max_docs:  256
		max_terms: 64
	}
	mut idx_u := new_index(ubiq_cfg)!
	for d := 1; d <= 140; d++ {
		body := if d == 135 { 'common common common rare' } else { 'common pad' }
		idx_u.add(Document{ id: DocId(d), body: body })!
	}
	idx_u.state.mtx.lock()
	ubiq_ok := idx_u.state.data.verify_all_block_bounds()!
	idx_u.state.mtx.unlock()
	assert ubiq_ok == 1
	mut ru_ex := idx_u.search_text(&bg, 'common rare', .any_term, SearchOptions{
		top_k:      5
		threshold:  .none_threshold
		count_mode: .exact_total
	})!
	mut ru_bm := idx_u.search_text(&bg, 'common rare', .any_term, SearchOptions{
		top_k:      5
		threshold:  .none_threshold
		count_mode: .top_k_upper_bound
	})!
	assert !ru_bm.is_total_matched_exact()
	assert ru_ex.len() == ru_bm.len() && ru_ex.len() == 5
	for i in 0 .. ru_ex.len() {
		assert ru_ex.at(i)!.doc_id == ru_bm.at(i)!.doc_id
		assert math.f64_bits(ru_ex.at(i)!.score) == math.f64_bits(ru_bm.at(i)!.score)
	}
	ru_ex.destroy()
	ru_bm.destroy()
	idx_u.destroy()
}
