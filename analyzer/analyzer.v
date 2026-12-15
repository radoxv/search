// Module analyzer provides deterministic, versioned Unicode text analysis
// (frozen Unicode 16.0.0 default and explicit Unicode 18.0.0 profile via codec.text):
// strict UTF-8 validation, explicit UAX #15 normalization (delegated to codec.text),
// explicit tokenization and case folding (including locale-guarded Turkic folding),
// bounded caller-supplied stopwords, canonical semantic fingerprinting, and contiguous
// TokenStream / error-atomic analyze_into outputs.
// Layer 0: zero internal search.* imports.
module analyzer

import base.errors
import codec
import codec.text
import collections.hash
import collections.text as ctext

// Binary format version for canonical legacy (.u16_0) analyzer metadata.
pub const analyzer_format_version = u16(1)

// Binary format version for profile-bound analyzer metadata (non-legacy UnicodeProfile).
pub const analyzer_profile_format_version = u16(2)

// Local stable error codes for module search.analyzer (110100..110199).
pub const err_invalid_config = 110101
pub const err_uninitialized = 110102
pub const err_invalid_utf8 = 110103
pub const err_limit_exceeded = 110104
pub const err_buffer_too_small = 110105
pub const err_out_of_bounds = 110106
pub const err_invalid_locale = 110107

// AnalyzerVersion identifies the semantic tokenization and normalization specification.
// Zero value .unset fails closed.
pub enum AnalyzerVersion {
	unset
	v1
}

// TokenizerMode selects how normalized UTF-8 text is split into candidate tokens.
// Zero value .unset fails closed.
pub enum TokenizerMode {
	unset
	whitespace
	ascii_alnum
	unicode_word
}

// NormalizeMode selects the explicit Unicode UAX #15 normalization form.
// Zero value .unset fails closed.
pub enum NormalizeMode {
	unset
	none_norm
	nfc
	nfd
	nfkc
	nfkd
}

// CaseFoldMode selects explicit case folding applied after normalization.
// Zero value .unset fails closed.
pub enum CaseFoldMode {
	unset
	none_fold
	ascii_lower
	turkic_lower
}

// AnalyzerConfig configures a deterministic, versioned text Analyzer.
// Zero value fails closed on validate(). Caller retains ownership of stopwords and locale;
// new_analyzer deep-copies / interns all needed data without retaining caller slices.
pub struct AnalyzerConfig {
pub:
	version            AnalyzerVersion
	tokenizer          TokenizerMode
	normalize          NormalizeMode
	case_fold          CaseFoldMode
	locale             string
	min_token_bytes    int
	max_token_bytes    int
	max_tokens_per_doc int
	max_input_bytes    int
	max_output_bytes   u64
	max_combining_run  int
	max_stopwords      int
	stopwords          []string
	stopword_seed      hash.HashSeed
}

// validate checks every policy enum, token/input/output bound, locale constraint, and
// stopword UTF-8 without mutating state.
pub fn (c AnalyzerConfig) validate() ! {
	if c.version == .unset || c.tokenizer == .unset || c.normalize == .unset || c.case_fold == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'analyzer policy enum is unset')
	}
	if c.min_token_bytes < 1 || c.max_token_bytes < c.min_token_bytes
		|| c.max_tokens_per_doc < 1 || c.max_input_bytes < 1 || c.max_output_bytes == 0
		|| c.max_combining_run < 1 || c.max_stopwords < 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'analyzer bounds must be positive and ordered')
	}
	if c.stopwords.len > c.max_stopwords {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'stopword count exceeds max_stopwords')
	}
	if c.case_fold == .turkic_lower {
		if c.locale.len == 0 {
			return errors.new_literal(err_invalid_locale, .invalid_input, 'turkic_lower requires explicit tr or az locale')
		}
		loc := text.parse_locale(c.locale) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_locale, .invalid_input, 'invalid BCP 47 locale')
		}
		if !loc.is_language('tr') && !loc.is_language('az') {
			return errors.new_literal(err_invalid_locale, .invalid_input, 'turkic_lower requires tr or az primary language')
		}
	} else if c.locale.len > 0 {
		_ = text.parse_locale(c.locale) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_locale, .invalid_input, 'invalid BCP 47 locale')
		}
	}
	for sw in c.stopwords {
		if sw.len > c.max_input_bytes {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'stopword exceeds max_input_bytes')
		}
		_ = text.view(sw) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_utf8, .invalid_input, 'stopword contains invalid UTF-8')
		}
	}
}

struct StopwordSpan {
	off int
	len int
}

fn to_text_norm(mode NormalizeMode) text.NormalizationForm {
	return match mode {
		.nfc { text.NormalizationForm.nfc }
		.nfd { text.NormalizationForm.nfd }
		.nfkc { text.NormalizationForm.nfkc }
		.nfkd { text.NormalizationForm.nfkd }
		else { text.NormalizationForm.unset }
	}
}

fn map_text_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	if code == text.err_invalid_utf8 {
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8')
	}
	if code == text.err_invalid_locale {
		return errors.new_literal(err_invalid_locale, .invalid_input, 'invalid locale')
	}
	if code == text.err_limit_exceeded || code == text.err_combining_run_exceeded
		|| code == text.err_buffer_too_small {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'text normalization limit exceeded')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'text processing error')
}

fn map_interner_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	if code == ctext.err_invalid_utf8 {
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8')
	}
	if code == ctext.err_limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'stopword interner limit exceeded')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'stopword interner error')
}

@[inline]
fn is_combining_mark_cp(cp u32) bool {
	return (cp >= 0x0300 && cp <= 0x036f)
		|| (cp >= 0x0591 && cp <= 0x05bd)
		|| cp == 0x05bf
		|| (cp >= 0x05c1 && cp <= 0x05c2)
		|| (cp >= 0x05c4 && cp <= 0x05c5)
		|| cp == 0x05c7
		|| (cp >= 0x0610 && cp <= 0x061a)
		|| (cp >= 0x064b && cp <= 0x065f)
		|| cp == 0x0670
		|| (cp >= 0x06d6 && cp <= 0x06dc)
		|| (cp >= 0x06df && cp <= 0x06e4)
		|| (cp >= 0x06e7 && cp <= 0x06e8)
		|| (cp >= 0x06ea && cp <= 0x06ed)
		|| cp == 0x0711
		|| (cp >= 0x0730 && cp <= 0x074a)
		|| (cp >= 0x07a6 && cp <= 0x07b0)
		|| (cp >= 0x0900 && cp <= 0x0903)
		|| (cp >= 0x093a && cp <= 0x094f)
		|| (cp >= 0x0951 && cp <= 0x0957)
		|| (cp >= 0x0962 && cp <= 0x0963)
		|| (cp >= 0x1ab0 && cp <= 0x1aff)
		|| (cp >= 0x1dc0 && cp <= 0x1dff)
		|| (cp >= 0x20d0 && cp <= 0x20ff)
		|| (cp >= 0xfe20 && cp <= 0xfe2f)
}

@[inline]
fn decode_utf8_cp(buf []u8, pos int) (u32, int) {
	b0 := buf[pos]
	if b0 < 0x80 {
		return u32(b0), 1
	}
	if (b0 & 0xe0) == 0xc0 && buf.len - pos > 1 {
		cp := (u32(b0 & 0x1f) << 6) | u32(buf[pos + 1] & 0x3f)
		return cp, 2
	}
	if (b0 & 0xf0) == 0xe0 && buf.len - pos > 2 {
		cp := (u32(b0 & 0x0f) << 12) | (u32(buf[pos + 1] & 0x3f) << 6) | u32(buf[pos + 2] & 0x3f)
		return cp, 3
	}
	if (b0 & 0xf8) == 0xf0 && buf.len - pos > 3 {
		cp := (u32(b0 & 0x07) << 18) | (u32(buf[pos + 1] & 0x3f) << 12) | (u32(buf[pos + 2] & 0x3f) << 6) | u32(buf[pos + 3] & 0x3f)
		return cp, 4
	}
	return u32(b0), 1
}

fn validate_unicode_profile(profile text.UnicodeProfile) ! {
	profile.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'unicode profile must not be unset')
	}
}

fn check_combining_run_u16_legacy(buf []u8, max_combining_run int) ! {
	mut run := 0
	mut pos := 0
	for pos < buf.len {
		cp, clen := decode_utf8_cp(buf, pos)
		if is_combining_mark_cp(cp) {
			run++
			if run > max_combining_run {
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'combining character run exceeds max_combining_run')
			}
		} else {
			run = 0
		}
		pos += clen
	}
}

fn is_ucd_combining_mark_checked(profile text.UnicodeProfile, cp u32) !bool {
	return profile.is_combining_mark(cp) or { return map_text_error(err) }
}

fn check_combining_run_ucd(buf []u8, profile text.UnicodeProfile, max_combining_run int) ! {
	mut run := 0
	mut pos := 0
	for pos < buf.len {
		cp, clen := decode_utf8_cp(buf, pos)
		is_cm := is_ucd_combining_mark_checked(profile, cp)!
		if is_cm {
			run++
			if run > max_combining_run {
				return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'combining character run exceeds max_combining_run')
			}
		} else {
			run = 0
		}
		pos += clen
	}
}

fn check_combining_run_for(buf []u8, profile text.UnicodeProfile, max_combining_run int) ! {
	// Freeze historical .u16_0 combining-mark classification bit-for-bit; apply full
	// UCD General_Category {Mn, Mc, Me} classification on newer profiles (.u18_0).
	if profile == .u16_0 {
		check_combining_run_u16_legacy(buf, max_combining_run)!
		return
	}
	check_combining_run_ucd(buf, profile, max_combining_run)!
}

// case_fold_into folds src into dst[0..max_out] according to mode.
// Returns (written_len, true) on success, or (0, false) if output would exceed max_out.
fn case_fold_into(src []u8, mode CaseFoldMode, mut dst []u8, max_out int) (int, bool) {
	mut out_len := 0
	match mode {
		.none_fold {
			if src.len > max_out {
				return 0, false
			}
			for b in src {
				dst[out_len] = b
				out_len++
			}
		}
		.ascii_lower {
			if src.len > max_out {
				return 0, false
			}
			for b in src {
				dst[out_len] = if b >= `A` && b <= `Z` { b + 32 } else { b }
				out_len++
			}
		}
		.turkic_lower {
			mut i := 0
			for i < src.len {
				b := src[i]
				if b == `I` {
					// Decomposed 'İ' (I + U+0307) folds to single ASCII 'i'.
					if src.len - i > 2 && src[i + 1] == 0xcc && src[i + 2] == 0x87 {
						if max_out - out_len < 1 {
							return 0, false
						}
						dst[out_len] = `i`
						out_len++
						i += 3
					} else {
						if max_out - out_len < 2 {
							return 0, false
						}
						dst[out_len] = 0xc4
						dst[out_len + 1] = 0xb1
						out_len += 2
						i++
					}
				} else if b == 0xc4 && src.len - i > 1 && src[i + 1] == 0xb0 {
					// Precomposed 'İ' (U+0130) -> 'i'.
					if max_out - out_len < 1 {
						return 0, false
					}
					dst[out_len] = `i`
					out_len++
					i += 2
				} else if b == 0xc3 && src.len - i > 1
					&& (src[i + 1] == 0x87 || src[i + 1] == 0x96 || src[i + 1] == 0x9c) {
					// 'Ç' (C3 87)->'ç' (C3 A7), 'Ö' (C3 96)->'ö' (C3 B6), 'Ü' (C3 9C)->'ü' (C3 BC).
					if max_out - out_len < 2 {
						return 0, false
					}
					dst[out_len] = 0xc3
					dst[out_len + 1] = src[i + 1] + 0x20
					out_len += 2
					i += 2
				} else if b == 0xc4 && src.len - i > 1 && src[i + 1] == 0x9e {
					// 'Ğ' (U+011E, C4 9E) -> 'ğ' (U+011F, C4 9F).
					if max_out - out_len < 2 {
						return 0, false
					}
					dst[out_len] = 0xc4
					dst[out_len + 1] = 0x9f
					out_len += 2
					i += 2
				} else if b == 0xc5 && src.len - i > 1 && src[i + 1] == 0x9e {
					// 'Ş' (U+015E, C5 9E) -> 'ş' (U+015F, C5 9F).
					if max_out - out_len < 2 {
						return 0, false
					}
					dst[out_len] = 0xc5
					dst[out_len + 1] = 0x9f
					out_len += 2
					i += 2
				} else if b >= `A` && b <= `Z` {
					if max_out - out_len < 1 {
						return 0, false
					}
					dst[out_len] = b + 32
					out_len++
					i++
				} else {
					if max_out - out_len < 1 {
						return 0, false
					}
					dst[out_len] = b
					out_len++
					i++
				}
			}
		}
		.unset {}
	}
	return out_len, true
}

fn compare_span_bytes(arena []u8, a StopwordSpan, b StopwordSpan) int {
	min_len := if a.len < b.len { a.len } else { b.len }
	for i in 0 .. min_len {
		ba := arena[a.off + i]
		bb := arena[b.off + i]
		if ba < bb {
			return -1
		}
		if ba > bb {
			return 1
		}
	}
	if a.len < b.len {
		return -1
	}
	if a.len > b.len {
		return 1
	}
	return 0
}

fn compile_canonical_stopwords_for(c AnalyzerConfig, profile text.UnicodeProfile) !([]u8, []StopwordSpan) {
	if c.stopwords.len == 0 {
		return []u8{}, []StopwordSpan{}
	}
	mut total_raw_len := 0
	for sw in c.stopwords {
		total_raw_len += sw.len
	}
	// Worst-case expansion: turkic_lower ('I' -> 2 bytes) + NUL per stopword;
	// normalization can expand up to c.max_output_bytes per stopword.
	arena_cap := total_raw_len * 2 + c.stopwords.len + 16
	mut arena := []u8{cap: arena_cap}
	mut spans := []StopwordSpan{cap: c.stopwords.len}
	unsafe {
		arena.flags.set(.noslices)
		spans.flags.set(.noslices)
	}
	mut ok := false
	defer {
		if !ok {
			unsafe {
				arena.free()
				spans.free()
			}
		}
	}
	for sw in c.stopwords {
		raw := unsafe { sw.str.vbytes(sw.len) }
		tv := text.view_bytes(raw) or { return map_text_error(err) }
		mut owned_norm := text.OwnedText{}
		if c.normalize != .none_norm {
			owned_norm = text.normalize_with_profile(tv, to_text_norm(c.normalize), profile,
				text.TextLimits{
					max_output_bytes:  c.max_output_bytes
					max_combining_run: c.max_combining_run
				}) or { return map_text_error(err) }
		}
		src_bytes := if c.normalize != .none_norm { owned_norm.as_bytes() } else { raw }
		max_folded_u64 := u64(src_bytes.len) * u64(2) + u64(1)
		if max_folded_u64 > u64(max_int) {
			owned_norm.destroy()
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'folded stopword exceeds max_int')
		}
		max_folded := int(max_folded_u64)
		mut fold_tmp := []u8{len: max_folded, cap: max_folded}
		flen, ok_fold := case_fold_into(src_bytes, c.case_fold, mut fold_tmp, src_bytes.len * 2)
		owned_norm.destroy()
		if !ok_fold {
			unsafe {
				fold_tmp.free()
			}
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'folded stopword exceeds buffer')
		}
		off := arena.len
		for i in 0 .. flen {
			arena << fold_tmp[i]
		}
		arena << u8(0)
		unsafe {
			fold_tmp.free()
		}
		spans << StopwordSpan{
			off: off
			len: flen
		}
	}
	// Insertion sort spans lexicographically by raw UTF-8 bytes.
	for i := 1; i < spans.len; i++ {
		key := spans[i]
		mut j := i - 1
		for j >= 0 && compare_span_bytes(arena, spans[j], key) > 0 {
			spans[j + 1] = spans[j]
			j--
		}
		spans[j + 1] = key
	}
	// Deduplicate in-place.
	mut unique := 0
	for i in 0 .. spans.len {
		if unique == 0 || compare_span_bytes(arena, spans[unique - 1], spans[i]) != 0 {
			spans[unique] = spans[i]
			unique++
		}
	}
	for spans.len > unique {
		spans.pop()
	}
	ok = true
	return arena, spans
}

// fingerprint_for returns the canonical, order-independent, seed-independent semantic u64
// identity of this AnalyzerConfig bound to profile.
// Under .u16_0 it preserves the legacy v0.1.0 digest bit-for-bit; under newer profiles
// (.u18_0) it binds profile and its canonical codec.text UCD table_hash().
// Fails closed on .unset profile with err_invalid_config.
pub fn (c AnalyzerConfig) fingerprint_for(profile text.UnicodeProfile) !u64 {
	c.validate()!
	validate_unicode_profile(profile)!
	mut arena, mut spans := compile_canonical_stopwords_for(c, profile)!
	defer {
		unsafe {
			arena.free()
			spans.free()
		}
	}
	mut total_sw_bytes := 0
	for sp in spans {
		total_sw_bytes += sp.len
	}
	cap_bytes := 192 + spans.len * 10 + total_sw_bytes
	limits := codec.Limits{
		max_frame_bytes:   u64(cap_bytes)
		max_nesting_depth: 1
		max_elements:      spans.len + 16
		max_string_bytes:  u64(cap_bytes)
	}
	mut ow := codec.new_writer(cap_bytes, .little, limits)!
	defer {
		ow.destroy()
	}
	if profile == .u16_0 {
		ow.write_u16(analyzer_format_version)!
	} else {
		tbl_hash := profile.table_hash() or { return map_text_error(err) }
		ow.write_u16(analyzer_profile_format_version)!
		ow.write_u8(u8(profile))!
		for i in 0 .. 32 {
			ow.write_u8(tbl_hash[i])!
		}
	}
	ow.write_u8(u8(c.version))!
	ow.write_u8(u8(c.tokenizer))!
	ow.write_u8(u8(c.normalize))!
	ow.write_u8(u8(c.case_fold))!
	// Canonical lowercase BCP 47 locale (0-length if empty).
	mut loc_buf := [32]u8{}
	mut loc_len := 0
	if c.locale.len > 0 {
		for i in 0 .. c.locale.len {
			b := c.locale[i]
			loc_buf[i] = if b >= `A` && b <= `Z` { b + 32 } else { b }
		}
		loc_len = c.locale.len
	}
	loc_slice := unsafe { (&u8(&loc_buf[0])).vbytes(loc_len) }
	ow.write_length_prefixed(loc_slice)!
	ow.write_u32(u32(c.min_token_bytes))!
	ow.write_u32(u32(c.max_token_bytes))!
	ow.write_u32(u32(c.max_tokens_per_doc))!
	ow.write_u32(u32(c.max_input_bytes))!
	ow.write_u64(c.max_output_bytes)!
	ow.write_u32(u32(c.max_combining_run))!
	ow.write_u32(u32(spans.len))!
	for sp in spans {
		sw_bytes := if sp.len == 0 { []u8{} } else { arena[sp.off..sp.off + sp.len] }
		ow.write_length_prefixed(sw_bytes)!
	}
	seed := if profile == .u16_0 {
		hash.HashSeed{
			k0: 0x534541524348415a
			k1: 0x56315f46505f3031
		}
	} else {
		hash.HashSeed{
			k0: 0x534541524348415a
			k1: 0x56325f46505f3032
		}
	}
	hb := hash.new_hash_builder(seed)
	return hb.hash_bytes(ow.bytes_view())
}

// fingerprint returns the canonical, order-independent, seed-independent semantic u64
// identity of this AnalyzerConfig under the frozen legacy .u16_0 Unicode profile.
pub fn (c AnalyzerConfig) fingerprint() !u64 {
	return c.fingerprint_for(.u16_0)
}

// TokenMeta describes byte spans and sequential position of one emitted token.
pub struct TokenMeta {
pub:
	offset_start int
	offset_end   int
	position     int
	term_offset  int
	term_len     int
}

// TokenStream owns a contiguous normalized term buffer and token metadata array.
// Call destroy() idempotently under -gc none.
pub struct TokenStream {
mut:
	term_buf    []u8
	tokens      []TokenMeta
	initialized bool
}

// is_valid reports whether ts was produced by a valid analyze call and not destroyed.
pub fn (ts &TokenStream) is_valid() bool {
	return ts.initialized
}

// len returns the number of emitted tokens (0 if uninitialized).
pub fn (ts &TokenStream) len() int {
	if !ts.initialized {
		return 0
	}
	return ts.tokens.len
}

// term_bytes returns a borrowed zero-copy byte view of token index; valid until destroy().
pub fn (ts &TokenStream) term_bytes(index int) ![]u8 {
	if !ts.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'token stream is uninitialized')
	}
	if index < 0 || index >= ts.tokens.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'token index out of bounds')
	}
	m := ts.tokens[index]
	return ts.term_buf[m.term_offset..m.term_offset + m.term_len]
}

// term_str returns a borrowed zero-copy NUL-terminated string view of token index;
// never free directly, valid strictly while ts is alive.
pub fn (ts &TokenStream) term_str(index int) !string {
	raw := ts.term_bytes(index)!
	if raw.len == 0 {
		return ''
	}
	return unsafe { tos(raw.data, raw.len) }
}

// copy_term_into copies token index bytes into dst without reallocating (error-atomic).
pub fn (ts &TokenStream) copy_term_into(index int, mut dst []u8) !int {
	raw := ts.term_bytes(index)!
	if dst.len < raw.len {
		return errors.new_literal(err_buffer_too_small, .limit_exceeded, 'destination buffer too small')
	}
	for i in 0 .. raw.len {
		dst[i] = raw[i]
	}
	return raw.len
}

// meta returns TokenMeta for token index.
pub fn (ts &TokenStream) meta(index int) !TokenMeta {
	if !ts.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'token stream is uninitialized')
	}
	if index < 0 || index >= ts.tokens.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'token index out of bounds')
	}
	return ts.tokens[index]
}

// position returns the 0-based sequential position of token index (preserving stopword gaps).
pub fn (ts &TokenStream) position(index int) !int {
	m := ts.meta(index)!
	return m.position
}

// destroy releases all heap storage owned by ts. Strictly idempotent under -gc none.
pub fn (mut ts TokenStream) destroy() {
	if !ts.initialized {
		return
	}
	unsafe {
		ts.term_buf.free()
		ts.tokens.free()
	}
	ts.term_buf = []u8{}
	ts.tokens = []TokenMeta{}
	ts.initialized = false
}

// Analyzer is an immutable, versioned Unicode text analyzer owning only scalar
// configuration fields and interned stopword bytes (never retaining borrowed caller slices).
// Call destroy() idempotently under -gc none.
pub struct Analyzer {
mut:
	ver                AnalyzerVersion
	profile            text.UnicodeProfile
	tokenizer          TokenizerMode
	normalize          NormalizeMode
	case_fold          CaseFoldMode
	min_token_bytes    int
	max_token_bytes    int
	max_tokens_per_doc int
	max_input_bytes    int
	max_output_bytes   u64
	max_combining_run  int
	fp                 u64
	sw_count           int
	sw_interner        ctext.Interner
	has_stopwords      bool
	initialized        bool
}

// new_analyzer_with_profile validates cfg and profile, compiles stopwords under profile
// into owned storage, and returns an Analyzer. Fails closed on .unset profile.
pub fn new_analyzer_with_profile(cfg AnalyzerConfig, profile text.UnicodeProfile) !Analyzer {
	fp := cfg.fingerprint_for(profile)!
	mut arena, mut spans := compile_canonical_stopwords_for(cfg, profile)!
	defer {
		unsafe {
			arena.free()
			spans.free()
		}
	}
	mut has_sw := false
	mut sw_interner := ctext.Interner{}
	mut ok := false
	defer {
		if !ok && has_sw {
			sw_interner.destroy()
		}
	}
	if spans.len > 0 {
		mut total_bytes := 0
		for sp in spans {
			total_bytes += sp.len
		}
		sw_interner = ctext.new_interner(ctext.InternerConfig{
			max_symbols: spans.len
			max_bytes:   if total_bytes > 0 { total_bytes } else { 1 }
			seed:        cfg.stopword_seed
		}) or { return map_interner_error(err) }
		has_sw = true
		for sp in spans {
			sw_str := if sp.len == 0 {
				''
			} else {
				unsafe { tos(&arena[sp.off], sp.len) }
			}
			_ = sw_interner.intern(sw_str) or { return map_interner_error(err) }
		}
	}
	ok = true
	return Analyzer{
		ver:                cfg.version
		profile:            profile
		tokenizer:          cfg.tokenizer
		normalize:          cfg.normalize
		case_fold:          cfg.case_fold
		min_token_bytes:    cfg.min_token_bytes
		max_token_bytes:    cfg.max_token_bytes
		max_tokens_per_doc: cfg.max_tokens_per_doc
		max_input_bytes:    cfg.max_input_bytes
		max_output_bytes:   cfg.max_output_bytes
		max_combining_run:  cfg.max_combining_run
		fp:                 fp
		sw_count:           spans.len
		sw_interner:        sw_interner
		has_stopwords:      has_sw
		initialized:        true
	}
}

// new_analyzer validates cfg and constructs an Analyzer under the frozen legacy .u16_0 profile.
pub fn new_analyzer(cfg AnalyzerConfig) !Analyzer {
	return new_analyzer_with_profile(cfg, .u16_0)
}

// is_valid reports whether a is initialized and not destroyed.
pub fn (a &Analyzer) is_valid() bool {
	return a.initialized
}

// version returns the analyzer specification version (.unset if uninitialized).
pub fn (a &Analyzer) version() AnalyzerVersion {
	if !a.initialized {
		return .unset
	}
	return a.ver
}

// unicode_profile returns the pinned UnicodeProfile (.unset if uninitialized).
pub fn (a &Analyzer) unicode_profile() text.UnicodeProfile {
	if !a.initialized {
		return .unset
	}
	return a.profile
}

// unicode_table_hash returns the canonical 32-byte SHA-256 UCD table digest for a's profile.
pub fn (a &Analyzer) unicode_table_hash() ![32]u8 {
	if !a.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'analyzer is uninitialized')
	}
	return a.profile.table_hash() or { return map_text_error(err) }
}

// unicode_table_hash_hex returns the 64-character lowercase hex SHA-256 UCD table digest
// as a static literal (0 heap allocations).
pub fn (a &Analyzer) unicode_table_hash_hex() !string {
	if !a.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'analyzer is uninitialized')
	}
	return a.profile.table_hash_hex() or { return map_text_error(err) }
}

// fingerprint returns the canonical semantic u64 identity (0 if uninitialized).
pub fn (a &Analyzer) fingerprint() u64 {
	if !a.initialized {
		return 0
	}
	return a.fp
}

// stopword_count returns the number of deduplicated configured stopwords (0 if uninitialized).
pub fn (a &Analyzer) stopword_count() int {
	if !a.initialized {
		return 0
	}
	return a.sw_count
}

@[inline]
fn is_ascii_alnum(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
}

@[inline]
fn is_ascii_space(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == 0x0b || b == 0x0c
}

@[inline]
fn is_unicode_space_cp(cp u32) bool {
	if cp < 0x80 {
		return is_ascii_space(u8(cp))
	}
	return cp == 0x0085 || cp == 0x00a0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a)
		|| cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000
}

@[inline]
fn is_unicode_word_cp(cp u32) bool {
	if cp < 0x80 {
		return is_ascii_alnum(u8(cp))
	}
	if is_unicode_space_cp(cp) {
		return false
	}
	if (cp >= 0x00a0 && cp <= 0x00bf) || (cp >= 0x2000 && cp <= 0x206f)
		|| (cp >= 0x2070 && cp <= 0x209f) || (cp >= 0x20a0 && cp <= 0x20cf)
		|| (cp >= 0x2190 && cp <= 0x2bff) || (cp >= 0x3000 && cp <= 0x303f)
		|| (cp >= 0xfe30 && cp <= 0xfe6f) || (cp >= 0xff00 && cp <= 0xff0f)
		|| (cp >= 0xff1a && cp <= 0xff20) || (cp >= 0xff3b && cp <= 0xff40)
		|| (cp >= 0xff5b && cp <= 0xff65) || (cp >= 0x1f000 && cp <= 0x1faff) {
		return false
	}
	return true
}

fn (a &Analyzer) emit_candidate(norm_bytes []u8, start int, end int, pos int, mut fold_buf []u8, mut term_buf []u8, mut tokens []TokenMeta) ! {
	tok_len := end - start
	// Quick pre-check for modes that preserve length.
	if (a.case_fold == .none_fold || a.case_fold == .ascii_lower)
		&& (tok_len < a.min_token_bytes || tok_len > a.max_token_bytes) {
		return
	}
	cand_slice := norm_bytes[start..end]
	max_out := if a.max_token_bytes < fold_buf.len - 1 {
		a.max_token_bytes
	} else {
		fold_buf.len - 1
	}
	folded_len, ok_fold := case_fold_into(cand_slice, a.case_fold, mut fold_buf, max_out)
	if !ok_fold || folded_len < a.min_token_bytes || folded_len > a.max_token_bytes {
		return
	}
	fold_buf[folded_len] = 0
	if a.has_stopwords {
		cand_str := unsafe { tos(fold_buf.data, folded_len) }
		if _ := a.sw_interner.lookup(cand_str) {
			return
		}
	}
	if tokens.len >= a.max_tokens_per_doc {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'emitted token count exceeds max_tokens_per_doc')
	}
	t_off := term_buf.len
	for i in 0 .. folded_len {
		term_buf << fold_buf[i]
	}
	term_buf << u8(0)
	tokens << TokenMeta{
		offset_start: start
		offset_end:   end
		position:     pos
		term_offset:  t_off
		term_len:     folded_len
	}
}

// analyze validates UTF-8 and analyzes input into an owned contiguous TokenStream.
pub fn (a &Analyzer) analyze(input string) !TokenStream {
	if !a.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'analyzer is uninitialized')
	}
	raw := if input == '' { []u8{} } else { unsafe { input.str.vbytes(input.len) } }
	return a.analyze_bytes(raw)
}

// analyze_bytes validates UTF-8 and analyzes raw bytes into an owned contiguous TokenStream.
pub fn (a &Analyzer) analyze_bytes(input []u8) !TokenStream {
	if !a.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'analyzer is uninitialized')
	}
	if input.len > a.max_input_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'input exceeds max_input_bytes')
	}
	tv := text.view_bytes(input) or { return map_text_error(err) }
	mut owned_norm := text.OwnedText{}
	if a.normalize != .none_norm {
		owned_norm = text.normalize_with_profile(tv, to_text_norm(a.normalize), a.profile,
			text.TextLimits{
				max_output_bytes:  a.max_output_bytes
				max_combining_run: a.max_combining_run
			}) or { return map_text_error(err) }
	} else {
		if u64(input.len) > a.max_output_bytes {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'input exceeds max_output_bytes')
		}
		check_combining_run_for(input, a.profile, a.max_combining_run)!
	}
	defer {
		owned_norm.destroy()
	}
	norm_bytes := if a.normalize != .none_norm { owned_norm.as_bytes() } else { input }

	term_cap_u64 := if norm_bytes.len > 0 {
		u64(norm_bytes.len) * u64(3) + u64(16)
	} else {
		u64(16)
	}
	if term_cap_u64 > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'term buffer capacity exceeds max_int')
	}
	term_cap := int(term_cap_u64)
	tok_cap := if a.max_tokens_per_doc < 64 { a.max_tokens_per_doc } else { 64 }
	norm_doubled_u64 := u64(norm_bytes.len) * u64(2)
	bounded_in_u64 := if norm_doubled_u64 > u64(1) { norm_doubled_u64 } else { u64(1) }
	max_tok_u64 := u64(a.max_token_bytes)
	scratch_base_u64 := if max_tok_u64 < bounded_in_u64 { max_tok_u64 } else { bounded_in_u64 }
	scratch_cap_u64 := scratch_base_u64 + u64(4)
	if scratch_cap_u64 > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'scratch capacity exceeds max_int')
	}
	scratch_cap := int(scratch_cap_u64)
	mut term_buf := []u8{cap: term_cap}
	mut tokens := []TokenMeta{cap: tok_cap}
	mut fold_buf := []u8{len: scratch_cap, cap: scratch_cap}
	unsafe {
		term_buf.flags.set(.noslices)
		tokens.flags.set(.noslices)
	}
	mut ok := false
	defer {
		unsafe {
			fold_buf.free()
		}
		if !ok {
			unsafe {
				term_buf.free()
				tokens.free()
			}
		}
	}

	mut next_pos := 0
	mut i := 0
	match a.tokenizer {
		.whitespace {
			for i < norm_bytes.len {
				for i < norm_bytes.len {
					cp, clen := decode_utf8_cp(norm_bytes, i)
					if !is_unicode_space_cp(cp) {
						break
					}
					i += clen
				}
				if i >= norm_bytes.len {
					break
				}
				start := i
				for i < norm_bytes.len {
					cp, clen := decode_utf8_cp(norm_bytes, i)
					if is_unicode_space_cp(cp) {
						break
					}
					i += clen
				}
				a.emit_candidate(norm_bytes, start, i, next_pos, mut fold_buf, mut term_buf,
					mut tokens)!
				next_pos++
			}
		}
		.ascii_alnum {
			for i < norm_bytes.len {
				for i < norm_bytes.len && !is_ascii_alnum(norm_bytes[i]) {
					i++
				}
				if i >= norm_bytes.len {
					break
				}
				start := i
				for i < norm_bytes.len && is_ascii_alnum(norm_bytes[i]) {
					i++
				}
				a.emit_candidate(norm_bytes, start, i, next_pos, mut fold_buf, mut term_buf,
					mut tokens)!
				next_pos++
			}
		}
		.unicode_word {
			for i < norm_bytes.len {
				for i < norm_bytes.len {
					cp, clen := decode_utf8_cp(norm_bytes, i)
					if is_unicode_word_cp(cp) {
						break
					}
					i += clen
				}
				if i >= norm_bytes.len {
					break
				}
				start := i
				for i < norm_bytes.len {
					cp, clen := decode_utf8_cp(norm_bytes, i)
					if !is_unicode_word_cp(cp) {
						break
					}
					i += clen
				}
				a.emit_candidate(norm_bytes, start, i, next_pos, mut fold_buf, mut term_buf,
					mut tokens)!
				next_pos++
			}
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'tokenizer mode is unset')
		}
	}

	ok = true
	return TokenStream{
		term_buf:    term_buf
		tokens:      tokens
		initialized: true
	}
}

// analyze_into analyzes input into caller-provided dst and meta_dst without mutating
// either buffer on error, returning (bytes_written, token_count).
pub fn (a &Analyzer) analyze_into(input []u8, mut dst []u8, mut meta_dst []TokenMeta) !(int, int) {
	if !a.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'analyzer is uninitialized')
	}
	mut ts := a.analyze_bytes(input)!
	defer {
		ts.destroy()
	}
	mut total_bytes := 0
	for m in ts.tokens {
		total_bytes += m.term_len
	}
	if dst.len < total_bytes || meta_dst.len < ts.tokens.len {
		return errors.new_literal(err_buffer_too_small, .limit_exceeded, 'destination buffer too small')
	}
	mut write_off := 0
	for idx, m in ts.tokens {
		for j in 0 .. m.term_len {
			dst[write_off + j] = ts.term_buf[m.term_offset + j]
		}
		meta_dst[idx] = TokenMeta{
			offset_start: m.offset_start
			offset_end:   m.offset_end
			position:     m.position
			term_offset:  write_off
			term_len:     m.term_len
		}
		write_off += m.term_len
	}
	return total_bytes, ts.tokens.len
}

// destroy releases all resources owned by a. Strictly idempotent under -gc none.
pub fn (mut a Analyzer) destroy() {
	if !a.initialized {
		return
	}
	if a.has_stopwords {
		a.sw_interner.destroy()
		a.has_stopwords = false
	}
	a.fp = 0
	a.sw_count = 0
	a.ver = .unset
	a.profile = .unset
	a.tokenizer = .unset
	a.normalize = .unset
	a.case_fold = .unset
	a.initialized = false
}
