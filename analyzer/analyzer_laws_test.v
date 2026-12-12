module analyzer

import collections.hash

// Independent plain reference oracle for ASCII alnum + ASCII lower tokenization
// (used to cross-check Analyzer.analyze and Analyzer.analyze_into).
fn oracle_ascii_lower_alnum(input []u8, min_b int, max_b int) ([][]u8, []int) {
	mut terms := [][]u8{cap: 32}
	mut positions := []int{cap: 32}
	unsafe {
		terms.flags.set(.noslices)
		positions.flags.set(.noslices)
	}
	mut pos := 0
	mut i := 0
	for i < input.len {
		for i < input.len
			&& !((input[i] >= `a` && input[i] <= `z`) || (input[i] >= `A` && input[i] <= `Z`)
				|| (input[i] >= `0` && input[i] <= `9`)) {
			i++
		}
		if i >= input.len {
			break
		}
		start := i
		for i < input.len
			&& ((input[i] >= `a` && input[i] <= `z`) || (input[i] >= `A` && input[i] <= `Z`)
				|| (input[i] >= `0` && input[i] <= `9`)) {
			i++
		}
		tlen := i - start
		cur_pos := pos
		pos++
		if tlen >= min_b && tlen <= max_b {
			mut tok := []u8{len: tlen, cap: tlen}
			for j in 0 .. tlen {
				b := input[start + j]
				tok[j] = if b >= `A` && b <= `Z` { b + 32 } else { b }
			}
			terms << tok
			positions << cur_pos
		}
	}
	return terms, positions
}

// Deterministic PRNG (xorshift64*) with pinned seed for reproducible law tests.
fn next_u64(s_in u64) u64 {
	mut s := s_in
	s ^= s >> 12
	s ^= s << 25
	s ^= s >> 27
	return s * u64(0x2545f4914f6cdd1d)
}

fn law_cfg() AnalyzerConfig {
	return AnalyzerConfig{
		version:            .v1
		tokenizer:          .ascii_alnum
		normalize:          .nfc
		case_fold:          .ascii_lower
		min_token_bytes:    2
		max_token_bytes:    12
		max_tokens_per_doc: 128
		max_input_bytes:    1024
		max_output_bytes:   2048
		max_combining_run:  16
		max_stopwords:      16
		stopword_seed:      hash.HashSeed{
			k0: 42
			k1: 99
		}
	}
}

fn test_law_determinism_and_analyze_into_equivalence() ! {
	mut az := new_analyzer(law_cfg())!
	defer {
		az.destroy()
	}
	mut seed := u64(0x9e3779b97f4a7c15)
	alphabet := 'abcXYZ019 _-!/'
	mut buf := []u8{len: 80, cap: 80}
	mut dst := []u8{len: 256, cap: 256}
	mut meta := []TokenMeta{len: 128, cap: 128}
	defer {
		unsafe {
			buf.free()
			dst.free()
			meta.free()
		}
	}

	for _ in 0 .. 25 {
		for i in 0 .. buf.len {
			seed = next_u64(seed)
			buf[i] = alphabet[int(seed % u64(alphabet.len))]
		}
		mut ts1 := az.analyze_bytes(buf)!
		mut ts2 := az.analyze_bytes(buf)!
		nbytes, ntoks := az.analyze_into(buf, mut dst, mut meta)!
		mut o_terms, mut o_pos := oracle_ascii_lower_alnum(buf, 2, 12)

		assert ts1.len() == ts2.len()
		assert ts1.len() == ntoks
		assert ts1.len() == o_terms.len
		mut total := 0
		for k in 0 .. ts1.len() {
			b1 := ts1.term_bytes(k)!
			b2 := ts2.term_bytes(k)!
			m := meta[k]
			assert b1 == b2
			assert b1 == o_terms[k]
			assert ts1.position(k)! == o_pos[k]
			assert m.position == o_pos[k]
			assert dst[m.term_offset..m.term_offset + m.term_len] == b1
			total += m.term_len
		}
		assert total == nbytes

		for mut ot in o_terms {
			unsafe { ot.free() }
		}
		unsafe {
			o_terms.free()
			o_pos.free()
		}
		ts1.destroy()
		ts2.destroy()
	}
}

fn test_law_normalization_and_folding_idempotence() ! {
	mut az := new_analyzer(AnalyzerConfig{
		...law_cfg()
		tokenizer:       .unicode_word
		min_token_bytes: 1
		max_token_bytes: 64
	})!
	defer {
		az.destroy()
	}
	inputs := [
		'Cafe\u0301 A\u030aNGSTRO\u0308M 42!',
		'e\u0301\u0327 naive\u0308',
		'Z\u030c-99',
	]
	defer {
		unsafe { (&array(&inputs)).free() }
	}
	for s in inputs {
		mut ts1 := az.analyze(s)!
		for i in 0 .. ts1.len() {
			t_str := ts1.term_str(i)!
			mut ts_re := az.analyze(t_str)!
			assert ts_re.len() == 1
			assert ts_re.term_bytes(0)! == ts1.term_bytes(i)!
			ts_re.destroy()
		}
		ts1.destroy()
	}
}

fn test_law_stopword_position_gap_invariant() ! {
	mut sw := ['alpha', 'gamma']
	defer {
		unsafe { (&array(&sw)).free() }
	}
	mut az_sw := new_analyzer(AnalyzerConfig{
		...law_cfg()
		stopwords: sw
	})!
	mut az_plain := new_analyzer(law_cfg())!
	defer {
		az_sw.destroy()
		az_plain.destroy()
	}
	doc := 'alpha beta gamma delta alpha epsilon'
	mut ts_sw := az_sw.analyze(doc)!
	mut ts_pl := az_plain.analyze(doc)!
	defer {
		ts_sw.destroy()
		ts_pl.destroy()
	}
	assert ts_sw.len() == 3
	assert ts_pl.len() == 6
	// Surviving tokens retain their exact positions from the unfiltered stream.
	assert ts_sw.position(0)! == ts_pl.position(1)!
	assert ts_sw.position(1)! == ts_pl.position(3)!
	assert ts_sw.position(2)! == ts_pl.position(5)!
}

fn test_law_fingerprint_seed_and_order_invariance() ! {
	mut sw_a := ['One', 'Two', 'Three']
	mut sw_b := ['three', 'ONE', 'two', 'one']
	defer {
		unsafe {
			(&array(&sw_a)).free()
			(&array(&sw_b)).free()
		}
	}
	mut prev_fp := u64(0)
	for i in 0 .. 5 {
		cfg_a := AnalyzerConfig{
			...law_cfg()
			stopwords:     sw_a
			stopword_seed: hash.HashSeed{
				k0: u64(i + 1)
				k1: u64(i * 17 + 3)
			}
		}
		cfg_b := AnalyzerConfig{
			...law_cfg()
			stopwords:     sw_b
			stopword_seed: hash.HashSeed{
				k0: u64(1000 + i)
				k1: u64(2000 + i)
			}
		}
		fp_a := cfg_a.fingerprint()!
		fp_b := cfg_b.fingerprint()!
		assert fp_a == fp_b
		if i > 0 {
			assert fp_a == prev_fp
		}
		prev_fp = fp_a
	}
}
