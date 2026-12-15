# Module `search.analyzer` (Layer 0)

- **Import:** `import search.analyzer`
- **V6 Atlas Surface:** `search` (tokenization / versioned analyzer)
- **Internal Imports:** none (Layer 0)
- **External / `vlib` Imports:** `base.errors`, `codec`, `codec.text`, `collections.hash`, `collections.text`
- **DRIFT Contract:** [`.drift/contracts/search-analyzer.toml`](../../.drift/contracts/search-analyzer.toml)

## 1. Responsibilities

Provides deterministic, versioned Unicode text analysis (frozen Unicode 16.0.0
legacy default and explicit Unicode 18.0.0 profile via `codec.text`) for
full-text and fuzzy indexing and querying:
1. Strict RFC 3629 UTF-8 validation (`kernels.bytes.validate_utf8`) and
   explicit UAX #15 normalization (`.none_norm`, `.nfc`, `.nfd`, `.nfkc`,
   `.nfkd`) delegated directly to `codec.text.normalize_with_profile`.
2. Explicit tokenization modes (`.whitespace`, `.ascii_alnum`,
   `.unicode_word`) and explicit case folding (`.none_fold`, `.ascii_lower`,
   `.turkic_lower` with BCP 47 locale guard via `codec.text.parse_locale`).
3. Optional caller-supplied bounded stopwords interned via
   `collections.text.Interner` (no hidden default language stopword lists).
   Stopword elimination increments token `position` without emitting a token,
   preserving exact positional gaps for phrase queries.
4. Canonical semantic `AnalyzerConfig.fingerprint_for(profile) !u64` (and
   frozen `.u16_0` `fingerprint() !u64`), order-independent over stopwords,
   independent of runtime `stopword_seed`, and binding `UnicodeProfile` plus
   `codec.text.UnicodeProfile.table_hash()` for `.u18_0`, used by
   `search.fulltext` to fail closed on profile/analyzer mismatch during reload
   or query.
5. Contiguous single-buffer `TokenStream` (zero per-token string heap
   allocations) and error-atomic `analyze_into`.

## 2. Error Codes (`110100..110199`)

| Constant | Code | `base.errors.Code` | Condition |
| --- | ---: | --- | --- |
| `err_invalid_config` | `110101` | `.invalid_input` | `.unset` enum, `min_token_bytes < 1`, `max_token_bytes < min_token_bytes`, `max_tokens_per_doc < 1`, `max_combining_run < 1` |
| `err_uninitialized` | `110102` | `.invalid_input` | Operation on zero-value or destroyed `Analyzer` / `TokenStream` |
| `err_invalid_utf8` | `110103` | `.invalid_input` | Malformed UTF-8 in input text or stopword |
| `err_limit_exceeded` | `110104` | `.limit_exceeded` | Emitted token count exceeds `max_tokens_per_doc`, combining run exceeds `max_combining_run`, or normalized size overflow |
| `err_buffer_too_small` | `110105` | `.limit_exceeded` | Caller `dst` or `meta_dst` too small in `analyze_into` / `copy_term_into` (atomic) |
| `err_out_of_bounds` | `110106` | `.invalid_input` | Token index outside `[0, len())` |
| `err_invalid_locale` | `110107` | `.invalid_input` | Malformed BCP 47 `locale`, or non-Turkic locale when `case_fold == .turkic_lower` |

## 3. Public API Surface

```v
pub const analyzer_format_version = u16(1)
pub const analyzer_profile_format_version = u16(2)

pub enum AnalyzerVersion { unset, v1 }
pub enum TokenizerMode { unset, whitespace, ascii_alnum, unicode_word }
pub enum NormalizeMode { unset, none_norm, nfc, nfd, nfkc, nfkd }
pub enum CaseFoldMode { unset, none_fold, ascii_lower, turkic_lower }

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
pub fn (c AnalyzerConfig) validate() !
pub fn (c AnalyzerConfig) fingerprint() !u64
pub fn (c AnalyzerConfig) fingerprint_for(profile text.UnicodeProfile) !u64

pub struct TokenMeta {
pub:
	offset_start int
	offset_end   int
	position     int
	term_offset  int
	term_len     int
}

pub struct TokenStream { ... }
pub fn (ts &TokenStream) is_valid() bool
pub fn (ts &TokenStream) len() int
pub fn (ts &TokenStream) term_bytes(index int) ![]u8
pub fn (ts &TokenStream) term_str(index int) !string
pub fn (ts &TokenStream) copy_term_into(index int, mut dst []u8) !int
pub fn (ts &TokenStream) meta(index int) !TokenMeta
pub fn (ts &TokenStream) position(index int) !int
pub fn (mut ts TokenStream) destroy()

pub struct Analyzer { ... }
pub fn new_analyzer(cfg AnalyzerConfig) !Analyzer
pub fn new_analyzer_with_profile(cfg AnalyzerConfig, profile text.UnicodeProfile) !Analyzer
pub fn (a &Analyzer) is_valid() bool
pub fn (a &Analyzer) version() AnalyzerVersion
pub fn (a &Analyzer) unicode_profile() text.UnicodeProfile
pub fn (a &Analyzer) unicode_table_hash() ![32]u8
pub fn (a &Analyzer) unicode_table_hash_hex() !string
pub fn (a &Analyzer) fingerprint() u64
pub fn (a &Analyzer) stopword_count() int
pub fn (a &Analyzer) analyze(input string) !TokenStream
pub fn (a &Analyzer) analyze_bytes(input []u8) !TokenStream
pub fn (a &Analyzer) analyze_into(input []u8, mut dst []u8, mut meta_dst []TokenMeta) !(int, int)
pub fn (mut a Analyzer) destroy()
```

## 4. Honest Scope & Lifetimes

- `term_bytes(index)` and `term_str(index)` return **borrowed zero-copy views**
  into `TokenStream`'s internal buffer (each token is stored as
  `term_bytes || 0x00`, so `term_str` satisfies V's NUL-terminated `tos()`
  invariant); never free them directly, and do not use them after
  `ts.destroy()`.
- `Analyzer` stores only scalar policy fields and owned interned stopwords —
  it never retains caller `stopwords` or `locale` slices/strings.
- `.turkic_lower` folds `'I'` + `U+0307` (NFD decomposed `'İ'`) and precomposed
  `'İ'` to `'i'`, standalone `'I'` to `'ı'`, Turkish uppercase letters
  `Ç/Ğ/Ö/Ş/Ü` to `ç/ğ/ö/ş/ü`, and ASCII `'A'..'Z'` to `'a'..'z'`, so `.nfc`
  and `.nfd` agree on Turkish dotted-I inputs.
- `TokenMeta.offset_start` and `offset_end` are byte offsets inside the
  **normalized** UTF-8 buffer. `analyze_into` writes into caller-supplied
  output buffers with zero per-token allocations (Unicode normalization modes
  `.nfc`/`.nfd`/`.nfkc`/`.nfkd` still use internal `codec.text` scratch).
- `.unicode_word` segments on Unicode whitespace, ASCII punctuation/symbols,
  and Unicode general punctuation/symbol ranges while retaining combining marks
  inside words; full CLDR/ICU dictionary-based segmentation (e.g. CJK/Thai)
  and language-specific stemmers remain intentionally out of scope.
- Under `.u16_0`, both `fingerprint()` and the `.none_norm` combining-mark
  classifier (`is_combining_mark_cp`) stay frozen bit-for-bit for backward
  compatibility with existing SFTS v1 snapshots; under `.u18_0`, combining-mark
  classification delegates to `codec.text.UnicodeProfile.is_combining_mark`.
- Stopwords in `AnalyzerConfig.stopwords` are normalized and case-folded with
  the same `normalize` and `case_fold` policy as documents so stopword matching
  is invariant to input composition/case.
