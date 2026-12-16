# Module `search.fuzzy` (Layer 1)

- **Import:** `import search.fuzzy`
- **Internal Imports:** `search.analyzer`
- **External / `vlib` Imports:** `base.errors`, `base.context`, `base.resources`, `codec.text`, `collections.hash`, `kernels.edit`, `sync`, `sync.stdatomic`
- **DRIFT Contract:** [`.drift/contracts/search-fuzzy.toml`](../../.drift/contracts/search-fuzzy.toml)

## 1. Responsibilities

Provides exact top-k fuzzy term retrieval over a bounded vocabulary with an
explicit edit-distance symbol unit fixed prior to indexing:
1. **Single Fixed `UnitKind`:** `.bytes`, `.codepoints`, or `.graphemes`
   (UAX #29 extended grapheme clusters under the explicit `UnicodeProfile` via
   `codec.text.TextView.graphemes_with_profile`), failing closed on `.unset`.
2. **Versioned Normalization & Single-Token Analysis:** reuses
   `search.analyzer.new_analyzer_with_profile` once per indexed term and once
   per query (rejecting empty or multi-token terms fail-closed).
3. **Dynamic-Threshold Top-k Scan (`kernels.edit`):** compiles the query once
   into `kernels.edit.MyersPatternU8` / `MyersPatternU32` for patterns `<= 64`
   units (falling back to reusable-scratch Ukkonen banded DP `within_*_into`
   for `> 64` units), filters by length lower bound `|len(q) - len(t)| <= thresh`,
   and dynamically tightens the scan threshold to `<= worst.distance` while
   strictly preserving equal-distance ties for deterministic `TieBreakPolicy`
   ordering (`.term_id_asc` / `.term_id_desc`).
4. **Thread-Safe Ownership & Memory Budgets:** ref-counted mutex-protected
   `Index` (`clone_handle`, idempotent `close`/`destroy`), contiguous arenas
   with automatic compaction under churn, and error-atomic `base.resources.Budget`
   enforcement (`memory_budget_bytes`).

## 2. Error Codes (`110500..110599`)

| Constant | Code | `base.errors.Code` | Condition |
| --- | ---: | --- | --- |
| `err_invalid_config` | `110501` | `.invalid_input` | `.unset` `UnitKind`, `UnicodeProfile`, `TieBreakPolicy`, or analyzer policy; non-positive bounds |
| `err_uninitialized` | `110502` | `.invalid_input` | Operation on zero-value or destroyed `Index` / `SearchResult` |
| `err_closed` | `110503` | `.closed` | Operation on closed `Index` |
| `err_invalid_term_id` | `110504` | `.invalid_input` | `TermId == 0` |
| `err_duplicate_term` | `110505` | `.conflict` | `add` called for an already-indexed `TermId` |
| `err_not_found` | `110506` | `.not_found` | Out-of-bounds `SearchResult.at` / `term_bytes` / `term_str` |
| `err_invalid_query` | `110507` | `.invalid_input` | Empty term/query, multi-token term/query, `top_k < 1`, or `max_distance < 0` |
| `err_limit_exceeded` | `110508` | `.limit_exceeded` | `max_terms`, `max_term_units`, or `memory_budget_bytes` exceeded (atomic) |
| `err_invalid_utf8` | `110509` | `.invalid_input` | Malformed UTF-8 in term or query |
| `err_canceled` | `110510` | `.canceled` | `base.context.Context` canceled |
| `err_deadline_exceeded` | `110511` | `.timeout` | `base.context.Context` deadline exceeded |
| `err_invalid_context` | `110512` | `.invalid_input` | Uninitialized `base.context.Context` |
| `err_unsupported_metric` | `110513` | `.unsupported` | Non-metric distance (e.g. `DistanceMetric.damerau_osa`) rejected by `BkTreeIndex` |

## 3. Public API Surface

```v
pub const fuzzy_format_version = u16(1)

pub type TermId = u32

pub struct RemoveResult { pub: removed bool }

pub enum UnitKind { unset, bytes, codepoints, graphemes }
pub enum TieBreakPolicy { unset, term_id_asc, term_id_desc }

pub struct IndexConfig {
pub:
	analyzer            analyzer.AnalyzerConfig
	unicode_profile     ctext.UnicodeProfile
	unit                UnitKind
	tie_break           TieBreakPolicy
	max_terms           int
	max_term_units      int
	memory_budget_bytes u64
	hash_seed           hash.HashSeed
}
pub fn (c IndexConfig) validate() !

pub struct SearchOptions {
pub:
	top_k        int
	max_distance int
}
pub fn (o SearchOptions) validate() !

pub struct SearchHit {
pub:
	term_id  TermId
	distance int
	unit_len int
}

pub struct SearchResult { ... }
pub fn (r &SearchResult) is_valid() bool
pub fn (r &SearchResult) len() int
pub fn (r &SearchResult) terms_scanned() int
pub fn (r &SearchResult) candidates_evaluated() int
pub fn (r &SearchResult) final_threshold() int
pub fn (r &SearchResult) snapshot_rev() u64
pub fn (r &SearchResult) at(index int) !SearchHit
pub fn (r &SearchResult) hits_view() []SearchHit
pub fn (r &SearchResult) term_bytes(index int) ![]u8
pub fn (r &SearchResult) term_str(index int) !string
pub fn (mut r SearchResult) destroy()

pub struct IndexStats { ... }

pub struct Index { ... }
pub fn new_index(cfg IndexConfig) !Index
pub fn (idx &Index) clone_handle() !Index
pub fn (idx &Index) is_valid() bool
pub fn (idx &Index) unit_kind() UnitKind
pub fn (idx &Index) unicode_profile() ctext.UnicodeProfile
pub fn (idx &Index) analyzer_fingerprint() u64
pub fn (mut idx Index) add(term_id TermId, raw_term string) !
pub fn (mut idx Index) upsert(term_id TermId, raw_term string) !
pub fn (mut idx Index) remove(term_id TermId) !RemoveResult
pub fn (idx &Index) contains(term_id TermId) bool
pub fn (idx &Index) term_count() int
pub fn (idx &Index) stats() IndexStats
pub fn (idx &Index) search(ctx &bctx.Context, raw_query string, opts SearchOptions) !SearchResult
pub fn (mut idx Index) close() !
pub fn (mut idx Index) destroy()

// AC-58: Parametric Levenshtein automaton (k <= 2) x compressed u32 symbol trie.
pub const automaton_max_distance = 2
pub struct AutomatonSearchOptions { pub: top_k int; max_distance int; max_states int }
pub struct AutomatonSearchResult { ... } // is_truncated(), states_visited(), total_matched(), hits_view(), destroy()
pub struct TrieIndex { ... }
pub fn new_trie_index(cfg IndexConfig) !TrieIndex

// AC-59: Padded multiplicity q-gram inverted index (2 <= q <= 6) + exact kernels.edit verification.
pub const qgram_min_q = 2
pub const qgram_max_q = 6
pub struct QGramConfig { pub: base IndexConfig; q int }
pub struct QGramIndex { ... }
pub fn new_qgram_index(cfg QGramConfig) !QGramIndex

// AC-60: Prefix-bounded hash-only SymSpell deletion index (1 <= max_edit_distance <= 2).
pub const delete_max_edit_distance = 2
pub const delete_max_prefix_length = 16
pub struct DeleteConfig { pub: base IndexConfig; max_edit_distance int; prefix_length int }
pub struct DeleteIndex { ... }
pub fn new_delete_index(cfg DeleteConfig) !DeleteIndex

// AC-61: Metric-space BK-Tree strictly rejecting non-metric .damerau_osa fail-closed.
pub enum DistanceMetric { unset, levenshtein, damerau_osa }
pub struct BkTreeConfig { pub: base IndexConfig; metric DistanceMetric }
pub struct BkTreeIndex { ... }
pub fn new_bktree_index(cfg BkTreeConfig) !BkTreeIndex
```

## 4. Honest Guarantees & Lifetimes

- `search.fuzzy` (`Index`, `TrieIndex` when `!is_truncated()`, `QGramIndex`,
  `DeleteIndex`, and `BkTreeIndex`) returns **exact** top-k Levenshtein results
  matching an exhaustive Wagner-Fischer DP scan with deterministic tie-breaking.
- `TrieIndex` sets `is_truncated() == true` whenever `max_states` is reached
  prior to exhausting the automaton search space; `QGramIndex` falls back to
  length buckets whenever `max(|q|, |t|) + q - 1 - k*q <= 0` (0 false negatives
  on short terms and repeated q-grams); `BkTreeIndex` rejects `.damerau_osa`
  fail-closed with `err_unsupported_metric` (`110513`) because OSA violates the
  triangle inequality.
- Because pruned terms are not distance-evaluated, `SearchResult` reports
  `terms_scanned()`, `candidates_evaluated()`, and `final_threshold()` rather
  than claiming an exact count of all terms within `opts.max_distance`.
- `hits_view()`, `term_bytes(i)`, and `term_str(i)` return borrowed zero-copy
  views valid until `SearchResult.destroy()`; never free them directly.
