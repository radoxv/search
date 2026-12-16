module fuzzy

import base.context as bctx
import codec.text as ctext
import collections.hash
import kernels.random
import search.analyzer

// Independent exhaustive Wagner-Fischer DP brute-force oracle WITHOUT affix trimming,
// WITHOUT length filtering, and WITHOUT dynamic threshold pruning (prevents shared bugs!).
fn oracle_wf_u8(a []u8, b []u8) int {
	m := a.len
	n := b.len
	mut dp := []int{len: n + 1, cap: n + 1}
	defer {
		unsafe { dp.free() }
	}
	for j := 0; j <= n; j++ {
		dp[j] = j
	}
	for i := 1; i <= m; i++ {
		mut prev := dp[0]
		dp[0] = i
		for j := 1; j <= n; j++ {
			saved := dp[j]
			mut best := if a[i - 1] == b[j - 1] { prev } else { prev + 1 }
			if saved + 1 < best {
				best = saved + 1
			}
			if dp[j - 1] + 1 < best {
				best = dp[j - 1] + 1
			}
			dp[j] = best
			prev = saved
		}
	}
	return dp[n]
}

fn oracle_wf_u32(a []u32, b []u32) int {
	m := a.len
	n := b.len
	mut dp := []int{len: n + 1, cap: n + 1}
	defer {
		unsafe { dp.free() }
	}
	for j := 0; j <= n; j++ {
		dp[j] = j
	}
	for i := 1; i <= m; i++ {
		mut prev := dp[0]
		dp[0] = i
		for j := 1; j <= n; j++ {
			saved := dp[j]
			mut best := if a[i - 1] == b[j - 1] { prev } else { prev + 1 }
			if saved + 1 < best {
				best = saved + 1
			}
			if dp[j - 1] + 1 < best {
				best = dp[j - 1] + 1
			}
			dp[j] = best
			prev = saved
		}
	}
	return dp[n]
}

struct OracleHit {
	id   TermId
	dist int
}

fn oracle_sort_hits(mut hits []OracleHit, tie TieBreakPolicy) {
	for i := 1; i < hits.len; i++ {
		key := hits[i]
		mut j := i - 1
		for j >= 0 {
			worse := if hits[j].dist != key.dist {
				hits[j].dist > key.dist
			} else if tie == .term_id_asc {
				hits[j].id > key.id
			} else {
				hits[j].id < key.id
			}
			if !worse {
				break
			}
			hits[j + 1] = hits[j]
			j--
		}
		hits[j + 1] = key
	}
}

fn test_law_ac57_exhaustive_dp_oracle_bytes_and_ties() ! {
	mut rng := random.seeded(random.seed_from_u64(0xac57_0001), .pcg32_v1)!
	alphabet := [u8(`a`), `b`, `c`, `d`, `e`]
	defer {
		unsafe { alphabet.free() }
	}

	ties := [TieBreakPolicy.term_id_asc, TieBreakPolicy.term_id_desc]!
	max_ds := [0, 1, 2, 3]!
	top_ks := [1, 5, 12]!
	for tie in ties {
		cfg := IndexConfig{
			analyzer:            analyzer.AnalyzerConfig{
				version:            .v1
				tokenizer:          .whitespace
				normalize:          .none_norm
				case_fold:          .none_fold
				min_token_bytes:    1
				max_token_bytes:    128
				max_tokens_per_doc: 8
				max_input_bytes:    256
				max_output_bytes:   256
				max_combining_run:  16
				max_stopwords:      0
				stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
			}
			unicode_profile:     .u18_0
			unit:                .bytes
			tie_break:           tie
			max_terms:           256
			max_term_units:      128
			memory_budget_bytes: 1048576
			hash_seed:           hash.HashSeed{ k0: 3, k1: 4 }
		}
		mut idx := new_index(cfg)!
		defer {
			idx.destroy()
		}

		n_terms := 180
		mut oracle_ids := []TermId{cap: n_terms}
		mut oracle_terms := [][]u8{cap: n_terms}
		unsafe {
			oracle_ids.flags.set(.noslices)
			oracle_terms.flags.set(.noslices)
		}
		defer {
			for i in 0 .. oracle_terms.len {
				unsafe { oracle_terms[i].free() }
			}
			unsafe {
				oracle_terms.clear()
				oracle_terms.free()
				oracle_ids.free()
			}
		}

		// Non-monotonic TermIds intentionally stress dynamic tie-breaking!
		for i in 0 .. n_terms {
			tid := TermId(((i * 73 + 17) % 500) + 1)
			tlen := 2 + int(rng.next_u64_bounded(7)!)
			mut tb := []u8{len: tlen, cap: tlen}
			mut moved_tb := false
			defer {
				if !moved_tb {
					unsafe { tb.free() }
				}
			}
			for j in 0 .. tlen {
				tb[j] = alphabet[int(rng.next_u64_bounded(u64(alphabet.len))!)]
			}
			s := tb.bytestr()
			defer {
				unsafe { s.free() }
			}
			idx.add(tid, s)!
			oracle_ids << tid
			oracle_terms << tb
			moved_tb = true
		}

		bg := bctx.background()
		for _ in 0 .. 25 {
			qlen := 2 + int(rng.next_u64_bounded(7)!)
			mut qb := []u8{len: qlen, cap: qlen}
			defer {
				unsafe { qb.free() }
			}
			for j in 0 .. qlen {
				qb[j] = alphabet[int(rng.next_u64_bounded(u64(alphabet.len))!)]
			}
			qs := qb.bytestr()
			defer {
				unsafe { qs.free() }
			}
			for max_d in max_ds {
				for top_k in top_ks {
					mut res := idx.search(&bg, qs, SearchOptions{
						top_k:        top_k
						max_distance: max_d
					})!
					defer {
						res.destroy()
					}
					mut want := []OracleHit{cap: n_terms}
					unsafe { want.flags.set(.noslices) }
					defer {
						unsafe { want.free() }
					}
					for ti in 0 .. n_terms {
						d := oracle_wf_u8(qb, oracle_terms[ti])
						if d <= max_d {
							want << OracleHit{
								id:   oracle_ids[ti]
								dist: d
							}
						}
					}
					oracle_sort_hits(mut want, tie)
					exp_n := if want.len < top_k { want.len } else { top_k }
					assert res.len() == exp_n
					for hi in 0 .. exp_n {
						h := res.at(hi)!
						assert h.term_id == want[hi].id
						assert h.distance == want[hi].dist
					}
				}
			}
		}
	}
}

fn test_law_ac57_exhaustive_dp_oracle_codepoints_graphemes_and_compaction() ! {
	// Verify exact parity against independent full DP for UTF-8 multibyte codepoints
	// AND for graphemes across churn + arena compaction.
	words := ['café', 'cafe', 'caffé', 'naïve', 'naive', 'über', 'uber', 'résumé', 'resume',
		'straße']
	defer {
		unsafe { (&array(&words)).free() }
	}
	cfg := IndexConfig{
		analyzer:            analyzer.AnalyzerConfig{
			version:            .v1
			tokenizer:          .whitespace
			normalize:          .nfc
			case_fold:          .ascii_lower
			min_token_bytes:    1
			max_token_bytes:    128
			max_tokens_per_doc: 8
			max_input_bytes:    256
			max_output_bytes:   256
			max_combining_run:  16
			max_stopwords:      0
			stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
		}
		unicode_profile:     .u18_0
		unit:                .codepoints
		tie_break:           .term_id_asc
		max_terms:           64
		max_term_units:      64
		memory_budget_bytes: 262144
		hash_seed:           hash.HashSeed{ k0: 5, k1: 9 }
	}
	mut idx := new_index(cfg)!
	defer {
		idx.destroy()
	}

	// Churn heavy upserts/removes first to exercise arena compaction under -gc none.
	for round in 0 .. 20 {
		for wi, w in words {
			idx.upsert(TermId(wi + 1), w)!
		}
		if round < 19 {
			for wi in 0 .. words.len {
				_ = idx.remove(TermId(wi + 1))!
			}
		}
	}
	assert idx.term_count() == words.len

	mut oracle_cps := [][]u32{cap: words.len}
	unsafe { oracle_cps.flags.set(.noslices) }
	defer {
		for i in 0 .. oracle_cps.len {
			unsafe { oracle_cps[i].free() }
		}
		unsafe {
			oracle_cps.clear()
			oracle_cps.free()
		}
	}
	for w in words {
		tv := ctext.view(w)!
		mut cps := []u32{cap: w.len}
		unsafe { cps.flags.set(.noslices) }
		mut it := tv.codepoints()
		for {
			sp := it.next() or { break }
			cps << sp.cp
		}
		oracle_cps << cps
	}

	bg := bctx.background()
	queries := ['cafe', 'café', 'naive', 'uber', 'resumé']
	defer {
		unsafe { (&array(&queries)).free() }
	}
	for q in queries {
		tv := ctext.view(q)!
		mut qcps := []u32{cap: q.len}
		unsafe { qcps.flags.set(.noslices) }
		defer {
			unsafe { qcps.free() }
		}
		mut it := tv.codepoints()
		for {
			sp := it.next() or { break }
			qcps << sp.cp
		}
		mut res := idx.search(&bg, q, SearchOptions{ top_k: 4, max_distance: 2 })!
		defer {
			res.destroy()
		}
		mut want := []OracleHit{cap: words.len}
		unsafe { want.flags.set(.noslices) }
		defer {
			unsafe { want.free() }
		}
		for wi in 0 .. words.len {
			d := oracle_wf_u32(qcps, oracle_cps[wi])
			if d <= 2 {
				want << OracleHit{
					id:   TermId(wi + 1)
					dist: d
				}
			}
		}
		oracle_sort_hits(mut want, .term_id_asc)
		exp_n := if want.len < 4 { want.len } else { 4 }
		assert res.len() == exp_n
		for hi in 0 .. exp_n {
			assert res.at(hi)!.term_id == want[hi].id
			assert res.at(hi)!.distance == want[hi].dist
		}
	}

	// Exercise non-empty live-arena compaction (>= 4096 dead term/sym bytes with anchor term live)
	// and verify exact grapheme DP parity afterwards.
	g_cfg := IndexConfig{
		analyzer:            analyzer.AnalyzerConfig{
			version:            .v1
			tokenizer:          .whitespace
			normalize:          .none_norm
			case_fold:          .ascii_lower
			min_token_bytes:    1
			max_token_bytes:    128
			max_tokens_per_doc: 8
			max_input_bytes:    256
			max_output_bytes:   256
			max_combining_run:  16
			max_stopwords:      0
			stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
		}
		unicode_profile:     .u18_0
		unit:                .graphemes
		tie_break:           .term_id_asc
		max_terms:           32
		max_term_units:      64
		memory_budget_bytes: 262144
		hash_seed:           hash.HashSeed{ k0: 7, k1: 11 }
	}
	mut g_idx := new_index(g_cfg)!
	defer {
		g_idx.destroy()
	}
	g_idx.add(1, 'cafe\u0301')!
	g_idx.add(2, 'a👨‍👩‍👧‍👦b')!
	// Repeatedly upsert id=3 with a 60-byte word (> 4096 dead bytes across 120 rounds) while 1 & 2 stay live.
	long_a := 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
	long_b := 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
	for r in 0 .. 120 {
		g_idx.upsert(3, if r % 2 == 0 { long_a } else { long_b })!
	}
	mut rg_cafe := g_idx.search(&bg, 'cafe', SearchOptions{ top_k: 3, max_distance: 1 })!
	defer {
		rg_cafe.destroy()
	}
	assert rg_cafe.len() == 1 && rg_cafe.at(0)!.term_id == 1 && rg_cafe.at(0)!.distance == 1
	mut rg_zwj := g_idx.search(&bg, 'axb', SearchOptions{ top_k: 3, max_distance: 1 })!
	defer {
		rg_zwj.destroy()
	}
	assert rg_zwj.len() == 1 && rg_zwj.at(0)!.term_id == 2 && rg_zwj.at(0)!.distance == 1
}

// Differential oracle across all 4 additive fuzzy structures (AC-58 TrieIndex, AC-59 QGramIndex,
// AC-60 DeleteIndex, AC-61 BkTreeIndex) against independent brute-force Wagner-Fischer DP across
// .bytes, .codepoints, and .graphemes with short terms, repeated grams, and both tie-breaks.
fn test_law_all_fuzzy_indices_match_independent_wf_dp_oracle() ! {
	bg := bctx.background()
	words := [
		'a',
		'ab',
		'abc',
		'aaaaa',
		'aabaa',
		'banana',
		'bandana',
		'cabana',
		'cat',
		'bat',
		'rat',
		'hat',
		'temperature',
		'temperatur',
		'tempering',
		'café',
		'cafe',
		'naïve',
		'naive',
		'résumé',
		'resume',
		'über',
		'uber',
		'a👨‍👩‍👧‍👦b',
		'cafe\u0301',
	]
	queries := [
		'a',
		'ab',
		'aaaaa',
		'banana',
		'zat',
		'temperatur',
		'cafe',
		'naive',
		'resume',
		'axb',
	]
	defer {
		unsafe {
			(&array(&words)).free()
			(&array(&queries)).free()
		}
	}
	units := [UnitKind.bytes, .codepoints, .graphemes]
	ties := [TieBreakPolicy.term_id_asc, .term_id_desc]
	defer {
		unsafe {
			(&array(&units)).free()
			(&array(&ties)).free()
		}
	}
	for unit in units {
		for tie in ties {
			cfg := IndexConfig{
				analyzer:            analyzer.AnalyzerConfig{
					version:            .v1
					tokenizer:          .whitespace
					normalize:          .none_norm
					case_fold:          .ascii_lower
					min_token_bytes:    1
					max_token_bytes:    128
					max_tokens_per_doc: 8
					max_input_bytes:    256
					max_output_bytes:   256
					max_combining_run:  16
					max_stopwords:      0
					stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
				}
				unicode_profile:     .u18_0
				unit:                unit
				tie_break:           tie
				max_terms:           64
				max_term_units:      64
				memory_budget_bytes: 524288
				hash_seed:           hash.HashSeed{ k0: 13, k1: 17 }
			}
			mut scan := new_index(cfg)!
			mut tr := new_trie_index(cfg)!
			mut qg2 := new_qgram_index(QGramConfig{ base: cfg, q: 2 })!
			mut qg3 := new_qgram_index(QGramConfig{ base: cfg, q: 3 })!
			mut di := new_delete_index(DeleteConfig{
				base:              cfg
				max_edit_distance: 2
				prefix_length:     5
			})!
			mut bk := new_bktree_index(BkTreeConfig{
				base:   cfg
				metric: .levenshtein
			})!
			for wi, w in words {
				id := TermId(wi + 1)
				scan.add(id, w)!
				tr.add(id, w)!
				qg2.add(id, w)!
				qg3.add(id, w)!
				di.add(id, w)!
				bk.add(id, w)!
			}
			for q in queries {
				for max_d in 0 .. 3 {
					opts := SearchOptions{
						top_k:        5
						max_distance: max_d
					}
					mut r_scan := scan.search(&bg, q, opts)!
					mut r_tr := tr.search(&bg, q, AutomatonSearchOptions{
						top_k:        5
						max_distance: max_d
						max_states:   65536
					})!
					mut r_qg2 := qg2.search(&bg, q, opts)!
					mut r_qg3 := qg3.search(&bg, q, opts)!
					mut r_di := di.search(&bg, q, opts)!
					mut r_bk := bk.search(&bg, q, opts)!
					assert !r_tr.is_truncated()
					sv := r_scan.hits_view()
					assert r_tr.len() == sv.len && r_qg2.len() == sv.len && r_qg3.len() == sv.len
						&& r_di.len() == sv.len && r_bk.len() == sv.len
					for i in 0 .. sv.len {
						assert r_tr.at(i)!.term_id == sv[i].term_id
							&& r_tr.at(i)!.distance == sv[i].distance
						assert r_qg2.at(i)!.term_id == sv[i].term_id
							&& r_qg2.at(i)!.distance == sv[i].distance
						assert r_qg3.at(i)!.term_id == sv[i].term_id
							&& r_qg3.at(i)!.distance == sv[i].distance
						assert r_di.at(i)!.term_id == sv[i].term_id
							&& r_di.at(i)!.distance == sv[i].distance
						assert r_bk.at(i)!.term_id == sv[i].term_id
							&& r_bk.at(i)!.distance == sv[i].distance
					}
					r_bk.destroy()
					r_di.destroy()
					r_qg3.destroy()
					r_qg2.destroy()
					r_tr.destroy()
					r_scan.destroy()
				}
				// Also verify k=3 parity on QGramIndex & BkTreeIndex vs exact scan!
				opts3 := SearchOptions{
					top_k:        5
					max_distance: 3
				}
				mut rs3 := scan.search(&bg, q, opts3)!
				mut rq23 := qg2.search(&bg, q, opts3)!
				mut rq33 := qg3.search(&bg, q, opts3)!
				mut rbk3 := bk.search(&bg, q, opts3)!
				sv3 := rs3.hits_view()
				assert rq23.len() == sv3.len && rq33.len() == sv3.len && rbk3.len() == sv3.len
				for i in 0 .. sv3.len {
					assert rq23.at(i)!.term_id == sv3[i].term_id
						&& rq23.at(i)!.distance == sv3[i].distance
					assert rq33.at(i)!.term_id == sv3[i].term_id
						&& rq33.at(i)!.distance == sv3[i].distance
					assert rbk3.at(i)!.term_id == sv3[i].term_id
						&& rbk3.at(i)!.distance == sv3[i].distance
				}
				rbk3.destroy()
				rq33.destroy()
				rq23.destroy()
				rs3.destroy()
			}
			bk.destroy()
			di.destroy()
			qg3.destroy()
			qg2.destroy()
			tr.destroy()
			scan.destroy()
		}
	}

	// Independent Wagner-Fischer DP oracle directly (zero shared FuzzyData/kernels.edit code!)
	// on .bytes mode + 2048-term BkTreeIndex degeneration scan fallback verification.
	bytes_cfg := IndexConfig{
		analyzer:            analyzer.AnalyzerConfig{
			version:            .v1
			tokenizer:          .whitespace
			normalize:          .none_norm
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
		unicode_profile:     .u18_0
		unit:                .bytes
		tie_break:           .term_id_asc
		max_terms:           64
		max_term_units:      64
		memory_budget_bytes: 524288
		hash_seed:           hash.HashSeed{ k0: 5, k1: 9 }
	}
	mut tr_dp := new_trie_index(bytes_cfg)!
	mut qg_dp := new_qgram_index(QGramConfig{ base: bytes_cfg, q: 3 })!
	mut di_dp := new_delete_index(DeleteConfig{
		base:              bytes_cfg
		max_edit_distance: 2
		prefix_length:     5
	})!
	mut bk_dp := new_bktree_index(BkTreeConfig{ base: bytes_cfg, metric: .levenshtein })!
	dp_words := ['a', 'ab', 'abc', 'aaaaa', 'aabaa', 'banana', 'bandana', 'cabana', 'cat', 'bat',
		'rat', 'temperature', 'temperatur', 'tempering']
	dp_queries := ['a', 'aaaaa', 'banana', 'zat', 'temperatur']
	defer {
		unsafe {
			(&array(&dp_words)).free()
			(&array(&dp_queries)).free()
		}
	}
	for wi, w in dp_words {
		id := TermId(wi + 1)
		tr_dp.add(id, w)!
		qg_dp.add(id, w)!
		di_dp.add(id, w)!
		bk_dp.add(id, w)!
	}
	for q in dp_queries {
		q_b := q.bytes()
		mut want := []OracleHit{cap: dp_words.len}
		unsafe { want.flags.set(.noslices) }
		for wi, w in dp_words {
			wb := w.bytes()
			d := oracle_wf_u8(q_b, wb)
			unsafe { wb.free() }
			if d <= 2 {
				want << OracleHit{
					id:   TermId(wi + 1)
					dist: d
				}
			}
		}
		unsafe { q_b.free() }
		oracle_sort_hits(mut want, .term_id_asc)
		exp_n := if want.len < 5 { want.len } else { 5 }
		mut rt := tr_dp.search(&bg, q, AutomatonSearchOptions{
			top_k:        5
			max_distance: 2
			max_states:   65536
		}) or {
			unsafe { want.free() }
			return err
		}
		mut rq := qg_dp.search(&bg, q, SearchOptions{ top_k: 5, max_distance: 2 }) or {
			rt.destroy()
			unsafe { want.free() }
			return err
		}
		mut rd := di_dp.search(&bg, q, SearchOptions{ top_k: 5, max_distance: 2 }) or {
			rq.destroy()
			rt.destroy()
			unsafe { want.free() }
			return err
		}
		mut rb := bk_dp.search(&bg, q, SearchOptions{ top_k: 5, max_distance: 2 }) or {
			rd.destroy()
			rq.destroy()
			rt.destroy()
			unsafe { want.free() }
			return err
		}
		assert !rt.is_truncated() && rt.len() == exp_n && rq.len() == exp_n && rd.len() == exp_n
			&& rb.len() == exp_n
		for i in 0 .. exp_n {
			assert rt.hits_view()[i].term_id == want[i].id
				&& rt.hits_view()[i].distance == want[i].dist
			assert rq.hits_view()[i].term_id == want[i].id
				&& rq.hits_view()[i].distance == want[i].dist
			assert rd.hits_view()[i].term_id == want[i].id
				&& rd.hits_view()[i].distance == want[i].dist
			assert rb.hits_view()[i].term_id == want[i].id
				&& rb.hits_view()[i].distance == want[i].dist
		}
		rb.destroy()
		rd.destroy()
		rq.destroy()
		rt.destroy()
		unsafe { want.free() }
	}
	bk_dp.destroy()
	di_dp.destroy()
	qg_dp.destroy()
	tr_dp.destroy()

	// Exercise BK-Tree degeneration scan fallback (>= 2048 terms, k=2).
	big_cfg := IndexConfig{
		...bytes_cfg
		max_terms:           2200
		memory_budget_bytes: 4194304
	}
	mut bk_big := new_bktree_index(BkTreeConfig{ base: big_cfg, metric: .levenshtein })!
	mut rng_bk := random.seeded(random.seed_from_u64(0xac61_2048), .pcg32_v1)!
	for i := 1; i <= 2060; i++ {
		mut buf := []u8{len: 8, cap: 8}
		for j in 0 .. 8 {
			buf[j] = u8(`a`) + u8(rng_bk.next_u64_bounded(12) or { 0 })
		}
		w := buf.bytestr()
		unsafe { buf.free() }
		bk_big.add(TermId(i), w) or {
			unsafe { w.free() }
			return err
		}
		unsafe { w.free() }
	}
	bk_big.upsert(1, 'abcdefgh')!
	mut r_big := bk_big.search(&bg, 'abcdefgx', SearchOptions{ top_k: 5, max_distance: 2 })!
	assert r_big.len() >= 1 && r_big.at(0)!.term_id == 1 && r_big.at(0)!.distance == 1
	r_big.destroy()
	bk_big.destroy()
}
