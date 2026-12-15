module main

import base.errors
import collections.hash
import drift_v
import search.analyzer
import x.json2

fn drift_az_cfg() analyzer.AnalyzerConfig {
	return analyzer.AnalyzerConfig{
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
		max_stopwords:      16
		stopword_seed:      hash.HashSeed{
			k0: 11
			k1: 22
		}
	}
}

fn json_string_items(raw json2.Any) ![]string {
	arr := drift_v.j_arr(raw) or { return error('expected json array') }
	mut out := []string{cap: arr.len}
	unsafe { out.flags.set(.noslices) }
	for item in arr {
		out << item.str()
	}
	return out
}

fn run_analyzer_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	mut items_out := []json2.Any{}

	match op {
		'unicode_nfc_ascii_fold' {
			text_arg := ctx.when_str(case_id, 'text_arg')!
			text_extra := ctx.when_str(case_id, 'text_extra')!
			mut az := analyzer.new_analyzer(drift_az_cfg())!
			defer {
				az.destroy()
			}
			mut ts := az.analyze(text_arg)!
			defer {
				ts.destroy()
			}
			int_out = i64(ts.len())
			items_out = []json2.Any{cap: ts.len()}
			for i in 0 .. ts.len() {
				s := ts.term_str(i)!
				items_out << json2.Any(s.clone())
			}
			mut ts2 := az.analyze(text_extra)!
			defer {
				ts2.destroy()
			}
			bool_out = ts2.len() == 1 && ts2.term_bytes(0)! == ts.term_bytes(0)!
		}
		'turkic_fold_and_locale_guard' {
			text_arg := ctx.when_str(case_id, 'text_arg')!
			text_extra := ctx.when_str(case_id, 'text_extra')!
			mut az := analyzer.new_analyzer(analyzer.AnalyzerConfig{
				...drift_az_cfg()
				case_fold: .turkic_lower
				locale:    text_extra
			})!
			defer {
				az.destroy()
			}
			mut ts := az.analyze(text_arg)!
			defer {
				ts.destroy()
			}
			items_out = []json2.Any{cap: ts.len()}
			for i in 0 .. ts.len() {
				s := ts.term_str(i)!
				items_out << json2.Any(s.clone())
			}
			if mut bad := analyzer.new_analyzer(analyzer.AnalyzerConfig{
				...drift_az_cfg()
				case_fold: .turkic_lower
				locale:    'en'
			}) {
				bad.destroy()
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
				bool_out = true
			}
		}
		'stopwords_position_gap' {
			text_arg := ctx.when_str(case_id, 'text_arg')!
			samples := json_string_items(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { (&array(&samples)).free() }
			}
			mut az := analyzer.new_analyzer(analyzer.AnalyzerConfig{
				...drift_az_cfg()
				stopwords: samples
			})!
			defer {
				az.destroy()
			}
			mut ts := az.analyze(text_arg)!
			defer {
				ts.destroy()
			}
			int_out = i64(ts.position(0)!)
			int_sec = i64(ts.position(1)!)
			items_out = []json2.Any{cap: ts.len()}
			for i in 0 .. ts.len() {
				s := ts.term_str(i)!
				items_out << json2.Any(s.clone())
			}
		}
		'token_bounds' {
			text_arg := ctx.when_str(case_id, 'text_arg')!
			text_extra := ctx.when_str(case_id, 'text_extra')!
			min_b := int(ctx.when_int(case_id, 'int_input')!)
			max_b := int(ctx.when_int(case_id, 'int_arg')!)
			max_toks := int(ctx.when_int(case_id, 'int_limit')!)
			mut az := analyzer.new_analyzer(analyzer.AnalyzerConfig{
				...drift_az_cfg()
				min_token_bytes:    min_b
				max_token_bytes:    max_b
				max_tokens_per_doc: max_toks
			})!
			defer {
				az.destroy()
			}
			mut ts := az.analyze(text_arg)!
			defer {
				ts.destroy()
			}
			int_out = i64(ts.len())
			items_out = []json2.Any{cap: ts.len()}
			for i in 0 .. ts.len() {
				s := ts.term_str(i)!
				items_out << json2.Any(s.clone())
			}
			bool_out = ts.len() == max_toks
			if mut ts_over := az.analyze(text_extra) {
				ts_over.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'fingerprint_canonical' {
			samples := json_string_items(ctx.when_any(case_id, 'samples')!)!
			mut rev_dup := []string{cap: samples.len + 1}
			unsafe { rev_dup.flags.set(.noslices) }
			for i := samples.len - 1; i >= 0; i-- {
				rev_dup << samples[i]
			}
			rev_dup << samples[0]
			defer {
				unsafe {
					(&array(&samples)).free()
					(&array(&rev_dup)).free()
				}
			}
			c1 := analyzer.AnalyzerConfig{
				...drift_az_cfg()
				stopwords:     samples
				stopword_seed: hash.HashSeed{
					k0: 1
					k1: 2
				}
			}
			c2 := analyzer.AnalyzerConfig{
				...drift_az_cfg()
				stopwords:     rev_dup
				stopword_seed: hash.HashSeed{
					k0: 777
					k1: 888
				}
			}
			c3 := analyzer.AnalyzerConfig{
				...drift_az_cfg()
				normalize: .nfd
				stopwords: samples
			}
			fp1 := c1.fingerprint()!
			fp2 := c2.fingerprint()!
			fp3 := c3.fingerprint()!
			bool_out = fp1 == fp2
			bool_sec = fp1 != fp3
		}
		'analyze_into_atomic' {
			text_arg := ctx.when_str(case_id, 'text_arg')!
			mut az := analyzer.new_analyzer(drift_az_cfg())!
			defer {
				az.destroy()
			}
			raw := text_arg.bytes()
			defer {
				unsafe { raw.free() }
			}
			mut ts := az.analyze_bytes(raw)!
			defer {
				ts.destroy()
			}
			mut dst := []u8{len: 64}
			mut meta := []analyzer.TokenMeta{len: 8}
			defer {
				unsafe {
					dst.free()
					meta.free()
				}
			}
			bytes_written, ntoks := az.analyze_into(raw, mut dst, mut meta)!
			int_out = i64(ntoks)
			mut expected_bytes := 0
			for i in 0 .. ts.len() {
				tb := ts.term_bytes(i)!
				expected_bytes += tb.len
			}
			mut eq := ntoks == ts.len() && bytes_written == expected_bytes
			for i in 0 .. ntoks {
				m := meta[i]
				ts_m := ts.meta(i)!
				if dst[m.term_offset..m.term_offset + m.term_len] != ts.term_bytes(i)!
					|| m.position != ts_m.position || m.offset_start != ts_m.offset_start
					|| m.offset_end != ts_m.offset_end || m.term_len != ts_m.term_len {
					eq = false
				}
			}
			bool_out = eq

			sentinel_meta := analyzer.TokenMeta{
				offset_start: -7
				offset_end:   -8
				position:     -9
				term_offset:  -10
				term_len:     -11
			}
			mut small_dst := []u8{len: 4, init: u8(0xaa)}
			mut small_meta := []analyzer.TokenMeta{len: 8, init: sentinel_meta}
			defer {
				unsafe {
					small_dst.free()
					small_meta.free()
				}
			}
			if _, _ := az.analyze_into(raw, mut small_dst, mut small_meta) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut untouched := true
			for b in small_dst {
				if b != u8(0xaa) {
					untouched = false
				}
			}
			for m in small_meta {
				if m.offset_start != sentinel_meta.offset_start
					|| m.offset_end != sentinel_meta.offset_end
					|| m.position != sentinel_meta.position
					|| m.term_offset != sentinel_meta.term_offset
					|| m.term_len != sentinel_meta.term_len {
					untouched = false
				}
			}
			bool_sec = untouched
		}
		'invalid_utf8' {
			mut az := analyzer.new_analyzer(drift_az_cfg())!
			defer {
				az.destroy()
			}
			bad := [u8(0xff), 0xfe]
			defer {
				unsafe { bad.free() }
			}
			if mut ts := az.analyze_bytes(bad) {
				ts.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'unset_policy' {
			bad_cfg := analyzer.AnalyzerConfig{
				...drift_az_cfg()
				tokenizer: .unset
			}
			if mut az := analyzer.new_analyzer(bad_cfg) {
				az.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'zero_value' {
			mut z := analyzer.Analyzer{}
			defer {
				z.destroy()
			}
			if mut ts := z.analyze('hi') {
				ts.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'combining_run_limit' {
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			mut az := analyzer.new_analyzer(analyzer.AnalyzerConfig{
				...drift_az_cfg()
				max_combining_run: lim
			})!
			defer {
				az.destroy()
			}
			if mut ts := az.analyze('a\u0300\u0301\u0302') {
				ts.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'unicode_profile_u18_delta' {
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			nfkc_cfg := analyzer.AnalyzerConfig{
				...drift_az_cfg()
				normalize: .nfkc
			}
			mut az16 := analyzer.new_analyzer_with_profile(nfkc_cfg, .u16_0)!
			mut az18 := analyzer.new_analyzer_with_profile(nfkc_cfg, .u18_0)!
			defer {
				az16.destroy()
				az18.destroy()
			}
			u18_sample := 'ga\xea\x9f\xb1'
			mut ts16 := az16.analyze(u18_sample)!
			mut ts18 := az18.analyze(u18_sample)!
			defer {
				ts16.destroy()
				ts18.destroy()
			}
			bool_out = ts16.len() == 1 && ts18.len() == 1 && ts16.term_str(0)! != 'gas'
				&& ts18.term_str(0)! == 'gas'
			items_out = []json2.Any{cap: ts18.len()}
			for i in 0 .. ts18.len() {
				s := ts18.term_str(i)!
				items_out << json2.Any(s.clone())
			}

			if mut bad := analyzer.new_analyzer_with_profile(nfkc_cfg, .unset) {
				bad.destroy()
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}

			none_cfg := analyzer.AnalyzerConfig{
				...drift_az_cfg()
				normalize:         .none_norm
				max_combining_run: lim
			}
			mut az16_none := analyzer.new_analyzer_with_profile(none_cfg, .u16_0)!
			mut az18_none := analyzer.new_analyzer_with_profile(none_cfg, .u18_0)!
			defer {
				az16_none.destroy()
				az18_none.destroy()
			}
			u05c8_run := 'x\xd7\x88\xd7\x88\xd7\x88'
			mut ts16_cm := az16_none.analyze(u05c8_run)!
			bool_sec = ts16_cm.len() == 1
			ts16_cm.destroy()
			if mut ts18_cm := az18_none.analyze(u05c8_run) {
				ts18_cm.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'fingerprint_for_profile' {
			samples := json_string_items(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { (&array(&samples)).free() }
			}
			cfg := analyzer.AnalyzerConfig{
				...drift_az_cfg()
				stopwords: samples
			}
			fp_legacy := cfg.fingerprint()!
			fp_u16 := cfg.fingerprint_for(.u16_0)!
			fp_u18 := cfg.fingerprint_for(.u18_0)!
			bool_out = fp_legacy == fp_u16 && fp_u18 != fp_u16
			mut az16 := analyzer.new_analyzer_with_profile(cfg, .u16_0)!
			mut az18 := analyzer.new_analyzer_with_profile(cfg, .u18_0)!
			defer {
				az16.destroy()
				az18.destroy()
			}
			bool_sec = az16.unicode_profile() == .u16_0 && az18.unicode_profile() == .u18_0
				&& az16.unicode_table_hash_hex()! != az18.unicode_table_hash_hex()!
			if _ := cfg.fingerprint_for(.unset) {
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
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

fn test_search_analyzer_contract() ! {
	cases := [
		'analyzer-unicode-nfc-and-ascii-fold',
		'analyzer-turkic-case-fold-and-locale-guard',
		'analyzer-stopwords-preserve-position-gap',
		'analyzer-token-length-and-count-bounds',
		'analyzer-fingerprint-canonical-order-and-seed-invariant',
		'analyzer-into-matches-analyze-and-atomic-on-small-buf',
		'analyzer-invalid-utf8-rejected',
		'analyzer-unset-policy-rejected',
		'analyzer-zero-value-rejected',
		'analyzer-combining-run-limit-enforced',
		'analyzer-unicode-profile-u18-nfkc-and-combining-freeze',
		'analyzer-fingerprint-for-profile-and-table-hash',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'search-analyzer'
		test:     'tools.drift.tests.search_analyzer_drift_test#test_search_analyzer_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_analyzer_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
