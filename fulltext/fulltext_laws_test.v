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
