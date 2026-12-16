module analyzer

import base.errors
import codec.text
import collections.hash
import sync.stdatomic

fn base_cfg() AnalyzerConfig {
	return AnalyzerConfig{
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

fn test_zero_value_and_unset_policies_fail_closed() {
	mut z_az := Analyzer{}
	assert !z_az.is_valid()
	assert z_az.version() == .unset
	assert z_az.fingerprint() == 0
	assert z_az.stopword_count() == 0
	if mut ts := z_az.analyze('hi') {
		ts.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	hi := [u8(`h`), `i`]
	defer {
		unsafe { hi.free() }
	}
	if mut ts := z_az.analyze_bytes(hi) {
		ts.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	mut dst := []u8{len: 16}
	mut meta := []TokenMeta{len: 4}
	defer {
		unsafe {
			dst.free()
			meta.free()
		}
	}
	if _, _ := z_az.analyze_into(hi, mut dst, mut meta) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	z_az.destroy()
	z_az.destroy()

	mut z_ts := TokenStream{}
	assert !z_ts.is_valid()
	assert z_ts.len() == 0
	if _ := z_ts.term_bytes(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if _ := z_ts.meta(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	z_ts.destroy()
	z_ts.destroy()

	// Unset enums fail closed
	bads := [
		AnalyzerConfig{
			...base_cfg()
			version: .unset
		},
		AnalyzerConfig{
			...base_cfg()
			tokenizer: .unset
		},
		AnalyzerConfig{
			...base_cfg()
			normalize: .unset
		},
		AnalyzerConfig{
			...base_cfg()
			case_fold: .unset
		},
		AnalyzerConfig{
			...base_cfg()
			min_token_bytes: 0
		},
		AnalyzerConfig{
			...base_cfg()
			min_token_bytes: 10
			max_token_bytes: 5
		},
		AnalyzerConfig{
			...base_cfg()
			max_tokens_per_doc: 0
		},
		AnalyzerConfig{
			...base_cfg()
			max_input_bytes: 0
		},
		AnalyzerConfig{
			...base_cfg()
			max_output_bytes: 0
		},
		AnalyzerConfig{
			...base_cfg()
			max_combining_run: 0
		},
		AnalyzerConfig{
			...base_cfg()
			max_stopwords: -1
		},
	]
	defer {
		unsafe { bads.free() }
	}
	for bad in bads {
		if _ := bad.fingerprint() {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_config
			errors.destroy_error(err)
		}
		if mut az := new_analyzer(bad) {
			az.destroy()
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_config
			errors.destroy_error(err)
		}
	}
}

fn test_unicode_nfc_and_tokenizers() ! {
	mut az := new_analyzer(base_cfg())!
	defer {
		az.destroy()
	}
	assert az.is_valid()
	assert az.version() == .v1
	assert az.fingerprint() != 0
	assert az.stopword_count() == 0

	mut ts1 := az.analyze('Cafe\u0301 Temperature-42!')!
	defer {
		ts1.destroy()
	}
	assert ts1.is_valid()
	assert ts1.len() == 3
	assert ts1.term_str(0)! == 'café'
	assert ts1.term_str(1)! == 'temperature'
	assert ts1.term_str(2)! == '42'
	assert ts1.position(0)! == 0
	assert ts1.position(1)! == 1
	assert ts1.position(2)! == 2

	mut ts2 := az.analyze('Café')!
	defer {
		ts2.destroy()
	}
	assert ts2.len() == 1
	assert ts2.term_bytes(0)! == ts1.term_bytes(0)!

	// Out of bounds token access
	if _ := ts1.term_bytes(-1) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}
	if _ := ts1.meta(3) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}

	// Whitespace tokenizer preserves punctuation inside tokens and splits on NBSP, NEL (U+0085), and ideographic space
	mut ws_az := new_analyzer(AnalyzerConfig{
		...base_cfg()
		tokenizer: .whitespace
	})!
	defer {
		ws_az.destroy()
	}
	mut ts_ws := ws_az.analyze('a-b\u00a0c_d\u0085e\u3000f!')!
	defer {
		ts_ws.destroy()
	}
	assert ts_ws.len() == 4
	assert ts_ws.term_str(0)! == 'a-b'
	assert ts_ws.term_str(1)! == 'c_d'
	assert ts_ws.term_str(2)! == 'e'
	assert ts_ws.term_str(3)! == 'f!'

	// unicode_word also treats U+0085 as whitespace
	mut ts_nel := az.analyze('foo\u0085bar')!
	defer {
		ts_nel.destroy()
	}
	assert ts_nel.len() == 2
	assert ts_nel.term_str(0)! == 'foo'
	assert ts_nel.term_str(1)! == 'bar'

	// ASCII alnum tokenizer splits on non-ASCII bytes
	mut asc_az := new_analyzer(AnalyzerConfig{
		...base_cfg()
		tokenizer: .ascii_alnum
		normalize: .none_norm
	})!
	defer {
		asc_az.destroy()
	}
	mut ts_asc := asc_az.analyze('fooébar_baz99')!
	defer {
		ts_asc.destroy()
	}
	assert ts_asc.len() == 3
	assert ts_asc.term_str(0)! == 'foo'
	assert ts_asc.term_str(1)! == 'bar'
	assert ts_asc.term_str(2)! == 'baz99'
}

fn test_turkic_case_fold_and_locale_guard() ! {
	mut az_tr := new_analyzer(AnalyzerConfig{
		...base_cfg()
		case_fold: .turkic_lower
		locale:    'tr-TR'
	})!
	defer {
		az_tr.destroy()
	}
	mut ts := az_tr.analyze('I\u0130')!
	defer {
		ts.destroy()
	}
	assert ts.len() == 1
	assert ts.term_str(0)! == 'ıi'

	mut az_az := new_analyzer(AnalyzerConfig{
		...base_cfg()
		case_fold: .turkic_lower
		locale:    'az'
	})!
	defer {
		az_az.destroy()
	}
	mut ts2 := az_az.analyze('ISIK')!
	defer {
		ts2.destroy()
	}
	assert ts2.term_str(0)! == 'ısık'

	// Turkish uppercase letters Ç, Ğ, İ, Ö, Ş, Ü
	mut ts_tr_city := az_tr.analyze('ŞİŞLİ ÇĞÖÜ')!
	defer {
		ts_tr_city.destroy()
	}
	assert ts_tr_city.len() == 2
	assert ts_tr_city.term_str(0)! == 'şişli'
	assert ts_tr_city.term_str(1)! == 'çğöü'

	// .nfc and .nfd agree on 'İ' (decomposed I + U+0307 -> 'i')
	mut az_tr_nfd := new_analyzer(AnalyzerConfig{
		...base_cfg()
		normalize: .nfd
		case_fold: .turkic_lower
		locale:    'tr-TR'
	})!
	defer {
		az_tr_nfd.destroy()
	}
	mut ts_nfc_i := az_tr.analyze('\u0130')!
	mut ts_nfd_i := az_tr_nfd.analyze('I\u0307')!
	defer {
		ts_nfc_i.destroy()
		ts_nfd_i.destroy()
	}
	assert ts_nfc_i.len() == 1
	assert ts_nfd_i.len() == 1
	assert ts_nfc_i.term_str(0)! == 'i'
	assert ts_nfd_i.term_str(0)! == 'i'
	assert ts_nfc_i.term_bytes(0)! == ts_nfd_i.term_bytes(0)!

	// Missing or non-Turkic locale rejected
	bad_locs := ['', 'en', 'en-US', 'invalid_locale_tag_with_underscore']
	defer {
		unsafe { (&array(&bad_locs)).free() }
	}
	for bad_loc in bad_locs {
		if mut bad := new_analyzer(AnalyzerConfig{
			...base_cfg()
			case_fold: .turkic_lower
			locale:    bad_loc
		}) {
			bad.destroy()
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_locale
			errors.destroy_error(err)
		}
	}
}

fn test_stopwords_position_gap_and_ownership_isolation() ! {
	mut sw := ['THE', 'of', 'the', 'Cafe\u0301']
	defer {
		unsafe { (&array(&sw)).free() }
	}
	mut az := new_analyzer(AnalyzerConfig{
		...base_cfg()
		stopwords: sw
	})!
	defer {
		az.destroy()
	}
	// 'THE' and 'the' deduplicate to 1, plus 'of' and 'café' => 3 unique stopwords.
	assert az.stopword_count() == 3

	mut ts := az.analyze('the heat of the café boiler')!
	defer {
		ts.destroy()
	}
	assert ts.len() == 2
	assert ts.term_str(0)! == 'heat'
	assert ts.position(0)! == 1
	assert ts.term_str(1)! == 'boiler'
	assert ts.position(1)! == 5
}

fn test_bounds_utf8_and_combining_limits() ! {
	mut az := new_analyzer(AnalyzerConfig{
		...base_cfg()
		min_token_bytes:    2
		max_token_bytes:    5
		max_tokens_per_doc: 2
		max_input_bytes:    32
		max_output_bytes:   32
		max_combining_run:  2
	})!
	defer {
		az.destroy()
	}

	mut ts := az.analyze('a ok hello toolong')!
	defer {
		ts.destroy()
	}
	assert ts.len() == 2
	assert ts.term_str(0)! == 'ok'
	assert ts.term_str(1)! == 'hello'

	// Token count overflow
	if mut ts_over := az.analyze('ok hello extra') {
		ts_over.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Input byte limit
	long_in := []u8{len: 33, init: `a`}
	defer {
		unsafe { long_in.free() }
	}
	if mut ts_in := az.analyze_bytes(long_in) {
		ts_in.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Combining mark run limit
	if mut ts_comb := az.analyze('a\u0300\u0301\u0302') {
		ts_comb.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Invalid UTF-8
	bad_utf8 := [u8(0xff), 0xfe]
	defer {
		unsafe { bad_utf8.free() }
	}
	if mut ts_bad := az.analyze_bytes(bad_utf8) {
		ts_bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_utf8
		errors.destroy_error(err)
	}

	// Combining mark run limit under .none_norm with Hebrew combining points U+05B0
	mut az_none := new_analyzer(AnalyzerConfig{
		...base_cfg()
		normalize:         .none_norm
		max_combining_run: 2
	})!
	defer {
		az_none.destroy()
	}
	mut ts_heb_ok := az_none.analyze('ב\u05b0\u05b0')!
	defer {
		ts_heb_ok.destroy()
	}
	assert ts_heb_ok.len() == 1
	if mut ts_heb_over := az_none.analyze('ב\u05b0\u05b0\u05b0') {
		ts_heb_over.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Empty input with max_int max_token_bytes must not OOM or overflow scratch sizing
	mut az_big := new_analyzer(AnalyzerConfig{
		...base_cfg()
		max_token_bytes: max_int
	})!
	defer {
		az_big.destroy()
	}
	mut ts_empty := az_big.analyze('')!
	defer {
		ts_empty.destroy()
	}
	assert ts_empty.len() == 0

	// Invalid UTF-8 stopword
	mut bad_sw := ['\xff\xfe']
	defer {
		unsafe { (&array(&bad_sw)).free() }
	}
	if mut bad_az := new_analyzer(AnalyzerConfig{
		...base_cfg()
		stopwords: bad_sw
	}) {
		bad_az.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_utf8
		errors.destroy_error(err)
	}
}

fn test_analyze_into_and_copy_term_into_atomicity() ! {
	mut az := new_analyzer(base_cfg())!
	defer {
		az.destroy()
	}
	raw := 'boiler sensor'.bytes()
	defer {
		unsafe { raw.free() }
	}
	mut ts := az.analyze_bytes(raw)!
	defer {
		ts.destroy()
	}

	mut dst := []u8{len: 12}
	mut meta := []TokenMeta{len: 2}
	defer {
		unsafe {
			dst.free()
			meta.free()
		}
	}
	nbytes, ntoks := az.analyze_into(raw, mut dst, mut meta)!
	assert nbytes == 12
	assert ntoks == 2
	assert dst[meta[0].term_offset..meta[0].term_offset + meta[0].term_len] == ts.term_bytes(0)!
	assert dst[meta[1].term_offset..meta[1].term_offset + meta[1].term_len] == ts.term_bytes(1)!

	// Undersized dst leaves sentinel bytes untouched
	mut small_dst := []u8{len: 11, init: u8(0xaa)}
	mut small_meta := []TokenMeta{len: 2}
	defer {
		unsafe {
			small_dst.free()
			small_meta.free()
		}
	}
	if _, _ := az.analyze_into(raw, mut small_dst, mut small_meta) {
		assert false
	} else {
		assert errors.code_of(err) == err_buffer_too_small
		errors.destroy_error(err)
	}
	for b in small_dst {
		assert b == u8(0xaa)
	}

	// copy_term_into atomicity
	mut tiny := []u8{len: 2, init: u8(0x55)}
	defer {
		unsafe { tiny.free() }
	}
	if _ := ts.copy_term_into(0, mut tiny) {
		assert false
	} else {
		assert errors.code_of(err) == err_buffer_too_small
		errors.destroy_error(err)
	}
	assert tiny[0] == u8(0x55) && tiny[1] == u8(0x55)

	// Idempotent destroy on both Analyzer and TokenStream
	ts.destroy()
	ts.destroy()
	az.destroy()
	az.destroy()
}

fn test_fingerprint_canonical_and_sensitive() ! {
	mut sw1 := ['the', 'and', 'of']
	mut sw2 := ['OF', 'the', 'and', 'the']
	mut sw3 := ['the', 'and']
	defer {
		unsafe {
			(&array(&sw1)).free()
			(&array(&sw2)).free()
			(&array(&sw3)).free()
		}
	}
	c1 := AnalyzerConfig{
		...base_cfg()
		stopwords:     sw1
		stopword_seed: hash.HashSeed{
			k0: 1
			k1: 2
		}
	}
	c2 := AnalyzerConfig{
		...base_cfg()
		stopwords:     sw2
		stopword_seed: hash.HashSeed{
			k0: 999
			k1: 888
		}
	}
	c3 := AnalyzerConfig{
		...base_cfg()
		stopwords: sw3
	}
	c4 := AnalyzerConfig{
		...base_cfg()
		normalize: .nfd
		stopwords: sw1
	}
	fp1 := c1.fingerprint()!
	fp2 := c2.fingerprint()!
	fp3 := c3.fingerprint()!
	fp4 := c4.fingerprint()!
	assert fp1 == fp2
	assert fp1 != fp3
	assert fp1 != fp4
}

fn test_analyze_into_empty_input_and_undersized_meta() ! {
	mut az := new_analyzer(base_cfg())!
	defer {
		az.destroy()
	}
	mut empty_in := []u8{}
	mut empty_dst := []u8{}
	mut empty_meta := []TokenMeta{}
	nb, nt := az.analyze_into(empty_in, mut empty_dst, mut empty_meta)!
	assert nb == 0 && nt == 0

	raw := 'boiler sensor'.bytes()
	defer {
		unsafe { raw.free() }
	}
	mut big_dst := []u8{len: 32, init: u8(0xcc)}
	mut tiny_meta := []TokenMeta{len: 1, init: TokenMeta{
		position: 99
	}}
	defer {
		unsafe {
			big_dst.free()
			tiny_meta.free()
		}
	}
	if _, _ := az.analyze_into(raw, mut big_dst, mut tiny_meta) {
		assert false
	} else {
		assert errors.code_of(err) == err_buffer_too_small
		errors.destroy_error(err)
	}
	for b in big_dst {
		assert b == u8(0xcc)
	}
	assert tiny_meta[0].position == 99
}

fn test_unicode_profile_u16_freeze_and_u18_delta() ! {
	// 1. Frozen legacy v0.1.0 fingerprint parity bit-for-bit.
	mut sw := ['the']
	defer {
		unsafe { (&array(&sw)).free() }
	}
	legacy_cfg := AnalyzerConfig{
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
		stopword_seed:      hash.HashSeed{
			k0: 1
			k1: 2
		}
	}
	fp_legacy := legacy_cfg.fingerprint()!
	fp_u16 := legacy_cfg.fingerprint_for(.u16_0)!
	fp_u18 := legacy_cfg.fingerprint_for(.u18_0)!
	assert fp_legacy == u64(0xc48a0b3627f08f92)
	assert fp_u16 == fp_legacy
	assert fp_u18 != fp_u16

	// 2. .unset profile fails closed on fingerprint_for and new_analyzer_with_profile.
	if _ := legacy_cfg.fingerprint_for(.unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if mut bad := new_analyzer_with_profile(legacy_cfg, .unset) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// 3. Official Unicode 18.0.0 NFKC delta: U+A7F1 (MODIFIER LETTER CAPITAL S)
	// decomposes to 'S' -> 's' under .u18_0, while staying U+A7F1 under frozen .u16_0.
	nfkc_cfg := AnalyzerConfig{
		...base_cfg()
		normalize: .nfkc
	}
	mut az16 := new_analyzer_with_profile(nfkc_cfg, .u16_0)!
	mut az18 := new_analyzer_with_profile(nfkc_cfg, .u18_0)!
	defer {
		az16.destroy()
		az18.destroy()
	}
	assert az16.unicode_profile() == .u16_0
	assert az18.unicode_profile() == .u18_0
	h16 := az16.unicode_table_hash()!
	h18 := az18.unicode_table_hash()!
	mut h_diff := false
	for i in 0 .. 32 {
		if h16[i] != h18[i] {
			h_diff = true
			break
		}
	}
	assert h_diff
	assert az16.unicode_table_hash_hex()! != az18.unicode_table_hash_hex()!

	// "ga" + U+A7F1 (UTF-8: EA 9F B1)
	u18_input := [u8(`g`), `a`, 0xea, 0x9f, 0xb1]
	defer {
		unsafe { u18_input.free() }
	}
	mut ts16 := az16.analyze_bytes(u18_input)!
	mut ts18 := az18.analyze_bytes(u18_input)!
	defer {
		ts16.destroy()
		ts18.destroy()
	}
	assert ts16.len() == 1
	assert ts18.len() == 1
	assert ts16.term_str(0)! != 'gas'
	assert ts18.term_str(0)! == 'gas'

	// 4. Historical .u16_0 combining-mark classifier freeze vs full UCD 18.0.0 classifier:
	// U+05C8 (UTF-8: D7 88) is a Unicode 18.0.0 combining mark (CCC=10) NOT in legacy u16_0 list.
	none_cfg := AnalyzerConfig{
		...base_cfg()
		normalize:         .none_norm
		max_combining_run: 2
	}
	mut az16_none := new_analyzer_with_profile(none_cfg, .u16_0)!
	mut az18_none := new_analyzer_with_profile(none_cfg, .u18_0)!
	defer {
		az16_none.destroy()
		az18_none.destroy()
	}
	u05c8_run := [u8(`x`), 0xd7, 0x88, 0xd7, 0x88, 0xd7, 0x88]
	defer {
		unsafe { u05c8_run.free() }
	}
	mut ts16_cm := az16_none.analyze_bytes(u05c8_run)!
	defer {
		ts16_cm.destroy()
	}
	assert ts16_cm.len() == 1
	if mut ts18_cm := az18_none.analyze_bytes(u05c8_run) {
		ts18_cm.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Zero-value Analyzer profile/hash accessors fail closed.
	zero_az := Analyzer{}
	assert zero_az.unicode_profile() == .unset
	if _ := zero_az.unicode_table_hash() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
}

fn az_profile_worker(prof text.UnicodeProfile, expect_gas bool, err_cnt &i64) {
	cfg := AnalyzerConfig{
		...base_cfg()
		normalize: .nfkc
	}
	mut az := new_analyzer_with_profile(cfg, prof) or {
		_ = stdatomic.add_i64(err_cnt, 1)
		errors.destroy_error(err)
		return
	}
	defer {
		az.destroy()
	}
	sample := [u8(`g`), `a`, 0xea, 0x9f, 0xb1]
	defer {
		unsafe { sample.free() }
	}
	for _ in 0 .. 40 {
		mut ts := az.analyze_bytes(sample) or {
			_ = stdatomic.add_i64(err_cnt, 1)
			errors.destroy_error(err)
			return
		}
		tok := ts.term_str(0) or {
			ts.destroy()
			_ = stdatomic.add_i64(err_cnt, 1)
			errors.destroy_error(err)
			return
		}
		is_gas := tok == 'gas'
		if is_gas != expect_gas {
			_ = stdatomic.add_i64(err_cnt, 1)
		}
		ts.destroy()
	}
}

fn run_az_profile_tsan_workers(err_cnt &i64) {
	t1 := spawn az_profile_worker(.u16_0, false, err_cnt)
	t2 := spawn az_profile_worker(.u18_0, true, err_cnt)
	t3 := spawn az_profile_worker(.u16_0, false, err_cnt)
	t4 := spawn az_profile_worker(.u18_0, true, err_cnt)
	t1.wait()
	t2.wait()
	t3.wait()
	t4.wait()
}

fn test_concurrent_unicode_profile_analyzers_tsan() {
	mut err_cnt := i64(0)
	run_az_profile_tsan_workers(&err_cnt)
	assert stdatomic.load_i64(&err_cnt) == 0
}

fn test_hardening_untrusted_utf8_nfd_nfkd_expansion_and_token_limits() ! {
	// 1. Malformed UTF-8 matrix: overlong 2/3/4-byte, UTF-16 surrogates, > U+10FFFF,
	//    truncated multi-byte sequences, and stray continuation bytes must all fail closed.
	mut az := new_analyzer_with_profile(base_cfg(), .u18_0)!
	defer {
		az.destroy()
	}
	bad_cases := [
		[u8(0xc0), 0xaf], // overlong '/'
		[u8(0xe0), 0x80, 0xaf], // overlong 3-byte
		[u8(0xf0), 0x80, 0x80, 0xaf], // overlong 4-byte
		[u8(0xed), 0xa0, 0x80], // U+D800 surrogate
		[u8(0xed), 0xbf, 0xbf], // U+DFFF surrogate
		[u8(0xf4), 0x90, 0x80, 0x80], // U+110000 > U+10FFFF
		[u8(0x80)], // stray continuation byte
		[u8(0xe2), 0x82], // truncated 3-byte sequence
		[u8(0xf0), 0x9f, 0x98], // truncated 4-byte sequence
		[u8(0xff)], // invalid lead byte
	]
	defer {
		unsafe {
			for i in 0 .. bad_cases.len {
				bad_cases[i].free()
			}
			(&array(&bad_cases)).free()
		}
	}
	for raw in bad_cases {
		if mut ts := az.analyze_bytes(raw) {
			ts.destroy()
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_utf8
			errors.destroy_error(err)
		}
	}

	// 2. NFKD expansion bomb: U+FDFA (3 UTF-8 bytes) expands to 33 bytes under NFKD.
	//    Two copies (6 bytes <= max_input_bytes) expand to 66 bytes > max_output_bytes (40).
	nfkd_cfg := AnalyzerConfig{
		...base_cfg()
		normalize:         .nfkd
		max_input_bytes:   32
		max_output_bytes:  40
		max_combining_run: 16
	}
	mut az_nfkd := new_analyzer_with_profile(nfkd_cfg, .u18_0)!
	defer {
		az_nfkd.destroy()
	}
	// U+FDFA = EF B7 BA
	fdfa2 := [u8(0xef), 0xb7, 0xba, 0xef, 0xb7, 0xba]
	defer {
		unsafe { fdfa2.free() }
	}
	if mut ts := az_nfkd.analyze_bytes(fdfa2) {
		ts.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// 3. NFD combining-run expansion: U+1F82 (ᾂ, 3 bytes) decomposes into α + 3 combining marks,
	//    exceeding max_combining_run = 2 even though raw input contains 0 explicit combining marks!
	nfd_cm_cfg := AnalyzerConfig{
		...base_cfg()
		normalize:         .nfd
		max_combining_run: 2
	}
	mut az_nfd := new_analyzer_with_profile(nfd_cm_cfg, .u18_0)!
	defer {
		az_nfd.destroy()
	}
	// U+1F82 = E1 BE 82
	u1f82 := [u8(0xe1), 0xbe, 0x82]
	defer {
		unsafe { u1f82.free() }
	}
	if mut ts := az_nfd.analyze_bytes(u1f82) {
		ts.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// 4. Huge token count strictly bounded by max_tokens_per_doc.
	tok_lim_cfg := AnalyzerConfig{
		...base_cfg()
		max_tokens_per_doc: 8
	}
	mut az_lim := new_analyzer(tok_lim_cfg)!
	defer {
		az_lim.destroy()
	}
	if mut ts := az_lim.analyze('t1 t2 t3 t4 t5 t6 t7 t8 t9') {
		ts.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	mut ts_ok := az_lim.analyze('t1 t2 t3 t4 t5 t6 t7 t8')!
	assert ts_ok.len() == 8
	ts_ok.destroy()
}
