module main

import base.context as bctx
import base.errors
import codec.text as ctext
import collections.hash
import drift_v
import search.analyzer
import search.fuzzy
import x.json2

fn drift_fuzzy_az_cfg(norm analyzer.NormalizeMode) analyzer.AnalyzerConfig {
	return analyzer.AnalyzerConfig{
		version:            .v1
		tokenizer:          .whitespace
		normalize:          norm
		case_fold:          .ascii_lower
		min_token_bytes:    1
		max_token_bytes:    256
		max_tokens_per_doc: 16
		max_input_bytes:    512
		max_output_bytes:   1024
		max_combining_run:  16
		max_stopwords:      8
		stopword_seed:      hash.HashSeed{ k0: 7, k1: 13 }
	}
}

fn drift_fuzzy_cfg(unit fuzzy.UnitKind, tie fuzzy.TieBreakPolicy, prof ctext.UnicodeProfile, budget u64, max_terms int) fuzzy.IndexConfig {
	return fuzzy.IndexConfig{
		analyzer:            drift_fuzzy_az_cfg(.nfc)
		unicode_profile:     prof
		unit:                unit
		tie_break:           tie
		max_terms:           max_terms
		max_term_units:      128
		memory_budget_bytes: budget
		hash_seed:           hash.HashSeed{ k0: 19, k1: 23 }
	}
}

fn run_fuzzy_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	bg := bctx.background()
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut int_tert := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	mut items_out := []json2.Any{}

	match op {
		'fuzzy_bytes_dynamic_topk' {
			q := ctx.when_str(case_id, 'text_arg')!
			top_k := int(ctx.when_int(case_id, 'int_limit')!)
			max_d := int(ctx.when_int(case_id, 'int_arg')!)
			mut idx := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 131072, 64))!
			idx.add(3, 'temperat')! // dist 2
			idx.add(2, 'temperature')! // dist 1
			idx.add(1, 'temperatur')! // dist 0
			idx.add(4, 'humidity')! // filtered by length/dist
			mut res := idx.search(&bg, q, fuzzy.SearchOptions{
				top_k:        top_k
				max_distance: max_d
			})!
			int_out = i64(res.len())
			int_sec = i64(res.final_threshold())
			bool_out = res.at(0)!.distance == 0 && res.at(1)!.distance == 1
				&& res.final_threshold() < max_d
			items_out = []json2.Any{cap: res.len()}
			for h in res.hits_view() {
				items_out << json2.Any('${h.term_id}')
			}
			res.destroy()
			idx.destroy()
		}
		'fuzzy_codepoints_multibyte' {
			q := ctx.when_str(case_id, 'text_arg')!
			term := ctx.when_str(case_id, 'text_extra')!
			max_d := int(ctx.when_int(case_id, 'int_limit')!)
			mut idx_cp := fuzzy.new_index(drift_fuzzy_cfg(.codepoints, .term_id_asc, .u18_0, 65536,
				32))!
			mut idx_b := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536, 32))!
			idx_cp.add(1, term)!
			idx_b.add(1, term)!
			mut r_cp := idx_cp.search(&bg, q, fuzzy.SearchOptions{ top_k: 5, max_distance: max_d })!
			mut r_b := idx_b.search(&bg, q, fuzzy.SearchOptions{ top_k: 5, max_distance: max_d })!
			int_out = i64(r_cp.len())
			int_sec = i64(r_b.len())
			bool_out = r_cp.len() == 1 && r_cp.at(0)!.distance == 1 && r_b.len() == 0
			items_out = []json2.Any{cap: r_cp.len()}
			for h in r_cp.hits_view() {
				items_out << json2.Any('${h.term_id}')
			}
			r_b.destroy()
			r_cp.destroy()
			idx_b.destroy()
			idx_cp.destroy()
		}
		'fuzzy_graphemes_zwj_combining' {
			q1 := ctx.when_str(case_id, 'text_arg')!
			q2 := ctx.when_str(case_id, 'text_extra')!
			max_d := int(ctx.when_int(case_id, 'int_limit')!)
			mut cfg := drift_fuzzy_cfg(.graphemes, .term_id_asc, .u18_0, 65536, 32)
			cfg = fuzzy.IndexConfig{
				...cfg
				analyzer: drift_fuzzy_az_cfg(.none_norm)
			}
			mut idx := fuzzy.new_index(cfg)!
			idx.add(10, 'cafe\u0301')!
			idx.add(20, 'a👨‍👩‍👧‍👦b')!
			mut r1 := idx.search(&bg, q1, fuzzy.SearchOptions{ top_k: 5, max_distance: max_d })!
			mut r2 := idx.search(&bg, q2, fuzzy.SearchOptions{ top_k: 5, max_distance: max_d })!
			int_out = i64(r1.len())
			int_sec = i64(r2.len())
			bool_out = r1.len() == 1 && r1.at(0)!.distance == 1 && r2.len() == 1
				&& r2.at(0)!.distance == 1
			items_out = []json2.Any{cap: 2}
			items_out << json2.Any('${r1.at(0)!.term_id}')
			items_out << json2.Any('${r2.at(0)!.term_id}')
			r2.destroy()
			r1.destroy()
			idx.destroy()
		}
		'fuzzy_tie_break_preserved' {
			q := ctx.when_str(case_id, 'text_arg')!
			top_k := int(ctx.when_int(case_id, 'int_limit')!)
			max_d := int(ctx.when_int(case_id, 'int_arg')!)
			mut idx_asc := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536, 32))!
			mut idx_desc := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_desc, .u18_0, 65536, 32))!
			ids := [fuzzy.TermId(50), 40, 30, 20, 10]!
			words := ['cat', 'bat', 'rat', 'mat', 'hat']!
			for i in 0 .. 5 {
				idx_asc.add(ids[i], words[i])!
				idx_desc.add(ids[i], words[i])!
			}
			mut r_asc := idx_asc.search(&bg, q, fuzzy.SearchOptions{
				top_k:        top_k
				max_distance: max_d
			})!
			mut r_desc := idx_desc.search(&bg, q, fuzzy.SearchOptions{
				top_k:        top_k
				max_distance: max_d
			})!
			items_out = []json2.Any{cap: r_asc.len()}
			for h in r_asc.hits_view() {
				items_out << json2.Any('${h.term_id}')
			}
			text_out = '${r_desc.at(0)!.term_id},${r_desc.at(1)!.term_id}'
			bool_out = r_asc.final_threshold() == 1 && r_desc.final_threshold() == 1
				&& r_asc.at(0)!.term_id == 10 && r_desc.at(0)!.term_id == 50
			r_desc.destroy()
			r_asc.destroy()
			idx_desc.destroy()
			idx_asc.destroy()
		}
		'fuzzy_long_pattern_ukkonen' {
			max_d := int(ctx.when_int(case_id, 'int_limit')!)
			mut idx := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 131072, 32))!
			long_q := 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
			long_1 := 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
			long_3 := 'baaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab'
			idx.add(101, long_1)!
			idx.add(102, long_3)!
			mut res := idx.search(&bg, long_q, fuzzy.SearchOptions{ top_k: 2, max_distance: max_d })!
			int_out = i64(res.len())
			int_sec = i64(res.at(0)!.distance)
			bool_out = res.len() == 2 && res.at(0)!.distance == 1 && res.at(1)!.distance == 3
			items_out = []json2.Any{cap: res.len()}
			for h in res.hits_view() {
				items_out << json2.Any('${h.term_id}')
			}
			res.destroy()
			idx.destroy()
		}
		'fuzzy_dup_upsert_remove' {
			mut idx := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536, 32))!
			idx.add(1, 'boiler')!
			idx.add(2, 'valve')!
			if _ := idx.add(1, 'sensor') {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = idx.term_count() == 2
			idx.upsert(1, 'sensor')!
			rm := idx.remove(2)!
			int_out = i64(idx.term_count())
			bool_sec = rm.removed && !idx.contains(2) && idx.contains(1)
			idx.destroy()
		}
		'fuzzy_budget_and_max_terms' {
			mut bidx := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 64, 32))!
			bidx.add(1, 'ok')!
			if _ := bidx.add(2, 'thistermexceedsthetightmemorybudgetcap') {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = bidx.term_count() == 1
			bidx.destroy()

			mut midx := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536, 1))!
			midx.add(1, 'one')!
			if _ := midx.add(2, 'two') {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			midx.destroy()
		}
		'fuzzy_unset_policy' {
			if mut b1 := fuzzy.new_index(drift_fuzzy_cfg(.unset, .term_id_asc, .u18_0, 65536, 32)) {
				b1.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if mut b2 := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .unset, 65536, 32)) {
				b2.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			if mut b3 := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .unset, .u18_0, 65536, 32)) {
				b3.destroy()
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
		}
		'fuzzy_invalid_utf8_and_query' {
			mut idx := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536, 32))!
			if _ := idx.add(1, '\xff\xfe') {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if _ := idx.add(1, '') {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			if _ := idx.add(1, 'two words') {
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			idx.destroy()
		}
		'fuzzy_zero_closed_canceled' {
			mut z := fuzzy.Index{}
			if mut rz := z.search(&bg, 'x', fuzzy.SearchOptions{ top_k: 1, max_distance: 1 }) {
				rz.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut idx := fuzzy.new_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 65536, 32))!
			if _ := idx.add(0, 'zero') {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			mut bg_mut := bctx.background()
			mut cctx, mut cancel := bctx.with_cancel(mut bg_mut, bctx.ContextOptions{
				max_callbacks: 4
				max_children:  4
			})!
			cancel.cancel()
			if mut rc := idx.search(&cctx, 'x', fuzzy.SearchOptions{ top_k: 1, max_distance: 1 }) {
				rc.destroy()
			} else {
				int_tert = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			cancel.close()
			cctx.destroy()

			idx.close()!
			if _ := idx.add(1, 'after') {
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			idx.destroy()
		}
		'fuzzy_trie_automaton' {
			q := ctx.when_str(case_id, 'text_arg')!
			top_k := int(ctx.when_int(case_id, 'int_limit')!)
			max_d := int(ctx.when_int(case_id, 'int_arg')!)
			mut tr := fuzzy.new_trie_index(drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0,
				262144, 32))!
			tr.add(1, 'temperatur')!
			tr.add(2, 'temperature')!
			tr.add(3, 'Temperature')!
			tr.add(4, 'pressure')!
			mut r_exact := tr.search(&bg, q, fuzzy.AutomatonSearchOptions{
				top_k:        top_k
				max_distance: max_d
				max_states:   4096
			})!
			items_out = []json2.Any{cap: r_exact.len()}
			for h in r_exact.hits_view() {
				items_out << json2.Any('${h.term_id}')
			}
			bool_out = !r_exact.is_truncated() && r_exact.len() == 3
			r_exact.destroy()
			mut r_trunc := tr.search(&bg, q, fuzzy.AutomatonSearchOptions{
				top_k:        top_k
				max_distance: max_d
				max_states:   1
			})!
			bool_sec = r_trunc.is_truncated()
			r_trunc.destroy()
			if mut bad := tr.search(&bg, q, fuzzy.AutomatonSearchOptions{
				top_k:        top_k
				max_distance: 3
				max_states:   4096
			})
			{
				bad.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			tr.destroy()
		}
		'fuzzy_qgram_zero_fn' {
			q_rep := ctx.when_str(case_id, 'text_arg')!
			q_short := ctx.when_str(case_id, 'text_extra')!
			q_win := int(ctx.when_int(case_id, 'int_limit')!)
			base_cfg := drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 262144, 32)
			if mut bad_q := fuzzy.new_qgram_index(fuzzy.QGramConfig{ base: base_cfg, q: 1 }) {
				bad_q.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			mut qg := fuzzy.new_qgram_index(fuzzy.QGramConfig{ base: base_cfg, q: q_win })!
			qg.add(1, 'a')!
			qg.add(2, 'ab')!
			qg.add(3, 'xyz')!
			qg.add(4, 'aaaaa')!
			qg.add(5, 'aabaa')!
			mut r_rep := qg.search(&bg, q_rep, fuzzy.SearchOptions{ top_k: 5, max_distance: 1 })!
			items_out = []json2.Any{cap: r_rep.len()}
			for h in r_rep.hits_view() {
				items_out << json2.Any('${h.term_id}')
			}
			bool_out = r_rep.len() == 2 && r_rep.at(0)!.distance == 0 && r_rep.at(1)!.distance == 1
			r_rep.destroy()
			mut r_sh := qg.search(&bg, q_short, fuzzy.SearchOptions{ top_k: 5, max_distance: 1 })!
			int_sec = i64(r_sh.len())
			bool_sec = r_sh.len() == 2 && r_sh.at(0)!.term_id == 1 && r_sh.at(1)!.term_id == 2
			r_sh.destroy()
			qg.destroy()
		}
		'fuzzy_symspell_deletes' {
			q := ctx.when_str(case_id, 'text_arg')!
			max_d := int(ctx.when_int(case_id, 'int_limit')!)
			plen := int(ctx.when_int(case_id, 'int_arg')!)
			base_cfg := drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 524288, 32)
			mut di := fuzzy.new_delete_index(fuzzy.DeleteConfig{
				base:              base_cfg
				max_edit_distance: max_d
				prefix_length:     plen
			})!
			di.add(1, 'instrumentation')!
			di.add(2, 'sensor')!
			mut r := di.search(&bg, q, fuzzy.SearchOptions{ top_k: 3, max_distance: max_d })!
			items_out = []json2.Any{cap: r.len()}
			for h in r.hits_view() {
				items_out << json2.Any('${h.term_id}')
			}
			int_sec = i64(if r.len() > 0 { r.at(0)!.distance } else { -1 })
			bool_out = r.len() == 1 && r.at(0)!.term_id == 1
			r.destroy()
			if mut bad := di.search(&bg, q, fuzzy.SearchOptions{ top_k: 3, max_distance: max_d + 1 }) {
				bad.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			di.destroy()
		}
		'fuzzy_bktree_metric_osa' {
			q := ctx.when_str(case_id, 'text_arg')!
			top_k := int(ctx.when_int(case_id, 'int_limit')!)
			base_cfg := drift_fuzzy_cfg(.bytes, .term_id_asc, .u18_0, 262144, 32)
			if mut b_un := fuzzy.new_bktree_index(fuzzy.BkTreeConfig{
				base:   base_cfg
				metric: .unset
			})
			{
				b_un.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			if mut b_osa := fuzzy.new_bktree_index(fuzzy.BkTreeConfig{
				base:   base_cfg
				metric: .damerau_osa
			})
			{
				b_osa.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut bk := fuzzy.new_bktree_index(fuzzy.BkTreeConfig{
				base:   base_cfg
				metric: .levenshtein
			})!
			bk.add(1, 'book')!
			bk.add(2, 'books')!
			bk.add(3, 'cake')!
			bk.add(4, 'boo')!
			mut r := bk.search(&bg, q, fuzzy.SearchOptions{ top_k: top_k, max_distance: 1 })!
			items_out = []json2.Any{cap: r.len()}
			for h in r.hits_view() {
				items_out << json2.Any('${h.term_id}')
			}
			bool_out = r.len() == 3 && r.at(0)!.distance == 0 && r.at(1)!.distance == 1
				&& r.at(2)!.distance == 1
			r.destroy()
			bk.destroy()
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['int_tertiary'] = json2.Any(int_tert)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs_map['items'] = json2.Any(items_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			if items_out.cap > 0 {
				items_out.free()
			}
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, []string{})
	}
}

fn test_search_fuzzy_contract() ! {
	cases := [
		'fuzzy-bytes-exact-and-dynamic-topk-oracle',
		'fuzzy-codepoints-utf8-multibyte-exact',
		'fuzzy-graphemes-zwj-and-combining-exact',
		'fuzzy-tie-break-asc-and-desc-preserved',
		'fuzzy-long-pattern-ukkonen-fallback',
		'fuzzy-duplicate-upsert-and-remove-atomic',
		'fuzzy-memory-budget-and-max-terms-atomic',
		'fuzzy-unset-policy-and-invalid-config-rejected',
		'fuzzy-invalid-utf8-empty-and-multi-token-rejected',
		'fuzzy-zero-value-closed-and-canceled-ctx-rejected',
		'fuzzy-trie-automaton-exact-and-truncated-budget',
		'fuzzy-qgram-short-terms-repeated-grams-zero-fn',
		'fuzzy-symspell-deletes-exact-and-bounds',
		'fuzzy-bktree-metric-exact-and-osa-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'search-fuzzy'
		test:     'tools.drift.tests.search_fuzzy_drift_test#test_search_fuzzy_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_fuzzy_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
	unsafe { (&array(&cases)).free() }
}
