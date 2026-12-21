# Module `search.fulltext` (Layer 1)

- **Import:** `import search.fulltext`
- **V6 Atlas Surface:** `search` (P2 — inverted index, Roaring bitmaps, boolean/phrase queries, BM25 ranker, snapshots)
- **Internal Imports:** `search.analyzer`
- **External / `vlib` Imports:** `base.errors`, `base.context`, `base.resources`, `codec`, `codec.text`, `collections`, `collections.bitset`, `collections.hash`, `collections.text`, `collections.tree`, `kernels.bits`, `kernels.bytes`, `memory`, `storage`, `storage.pages`, `math`, `sync`, `sync.stdatomic`
- **DRIFT Contract:** [`.drift/contracts/search-fulltext.toml`](../../.drift/contracts/search-fulltext.toml)

## 1. Responsibilities

1. **Inverted Index & Roaring Bitmap Postings (`Index`):** maps each analyzed
   term to a `collections.bitset.Bitmap` of matching `DocId`s plus per-document
   term frequencies (`tf`) and optional token positions (`PositionsPolicy`),
   and maps each exact tag to a Roaring `Bitmap`.
2. **Composable Queries (`Query`):** bounded flat-arena query AST supporting
   `term_query`, `phrase_query` (strictly requiring `.with_positions` and
   respecting stopword position gaps), `tag_query`, `and_query` (Roaring
   intersection), `or_query` (Roaring union), and `not_query` (Roaring set
   difference `lhs AND NOT rhs`). Enforces `query_limits` (`max_nodes`,
   `max_depth`, and `max_text_bytes`; `max_text_bytes` also bounds raw query
   length on `search_text` and `search_text_filtered`).
3. **Deterministic Okapi BM25 (`Ranker`, `Bm25Params`):** explicit `k1 >= 0`,
   `0 <= b <= 1`, explicit `IdfMode` (`.lucene_non_negative` or
   `.robertson_classic`), and explicit `TieBreakPolicy` (`.doc_id_asc` or
   `.doc_id_desc`) using a bounded `collections.tree.Heap` for top-k extraction.
4. **Isolated `Snapshot` & Persistence:** `Index.snapshot()` returns a
   point-in-time read snapshot isolated from subsequent `add`/`upsert`/`remove`
   calls. `encode_bytes`/`decode_bytes` and `save_to_store`/`load_from_store`
   use CRC32C-framed `SFTS` binary encoding via `codec` and fail closed with
   `err_analyzer_mismatch` when the stored analyzer fingerprint differs from
   `cfg.analyzer.fingerprint()`.

## 2. Error Codes (`110200..110299`)

| Constant | Code | `base.errors.Code` | Condition |
| --- | ---: | --- | --- |
| `err_invalid_config` | `110201` | `.invalid_input` | `.unset` policy, invalid BM25 params, non-positive limits, invalid `max_containers` |
| `err_uninitialized` | `110202` | `.invalid_input` | Operation on zero-value `Index`, `Snapshot`, `Query`, `Ranker`, or `SearchResult` |
| `err_closed` | `110203` | `.closed` | Operation on closed `Index` |
| `err_invalid_doc_id` | `110204` | `.invalid_input` | `DocId == 0` |
| `err_duplicate_doc` | `110205` | `.conflict` | `add` called for an already-indexed `DocId` |
| `err_not_found` | `110206` | `.not_found` | Missing key on `load_from_store` or out-of-bounds `SearchResult.at` |
| `err_invalid_query` | `110207` | `.invalid_input` | Invalid query node, empty tag, invalid `SearchOptions` (`top_k <= 0` or non-finite `min_score`), or `.unset` `MultiTermMode` |
| `err_limit_exceeded` | `110208` | `.limit_exceeded` | `max_docs`, `max_terms`, `max_tags`, `max_query_nodes`, `max_query_depth`, `max_containers`, or `memory_budget_bytes` exceeded |
| `err_unsupported` | `110209` | `.unsupported` | `phrase_query` executed on a `.term_freq_only` index |
| `err_corrupt` | `110210` | `.corrupt` | Invalid `SFTS` magic/version/layout or CRC32C mismatch |
| `err_analyzer_mismatch` | `110211` | `.conflict` | Persisted analyzer fingerprint or `PositionsPolicy` differs from `cfg` |
| `err_canceled` | `110212` | `.canceled` | `base.context.Context` canceled |
| `err_deadline_exceeded` | `110213` | `.timeout` | `base.context.Context` deadline exceeded |
| `err_invalid_context` | `110214` | `.invalid_input` | Uninitialized `base.context.Context` |
| `err_invalid_utf8` | `110215` | `.invalid_input` | Malformed UTF-8 in document body, tag, or query text |
| `err_storage_failed` | `110216` | `.unavailable` | Underlying `storage.Store` transaction/read/write failure (including single-value `max_value_bytes` cap) |
| `err_migration_conflict` | `110217` | `.conflict` | Invalid `ShadowBuilder` phase transition, non-monotonic journal sequence, or unquiesced `writer_quiesced_seq != applied_seq` |

## 3. Public API Surface

```v
pub const fulltext_magic = [u8(`S`), `F`, `T`, `S`]!
pub const fulltext_format_version = u16(1)
pub const fulltext_format_version_v2 = u16(2)

pub type DocId = u32

pub struct RemoveResult { pub: removed bool }

pub enum PositionsPolicy { unset, term_freq_only, with_positions }
pub enum IdfMode { unset, lucene_non_negative, robertson_classic }
pub enum TieBreakPolicy { unset, doc_id_asc, doc_id_desc }
pub enum MultiTermMode { unset, all_terms, any_term }
pub enum CountMode { exact_total, top_k_upper_bound }
pub enum ScoreThresholdMode { unset, none_threshold, min_score }
pub enum QueryKind { unset, term_q, phrase_q, tag_q, and_q, or_q, not_q }

pub struct QueryLimits {
pub:
	max_nodes      int
	max_depth      int
	max_text_bytes int
}
pub fn (l QueryLimits) validate() !

pub struct Bm25Params {
pub:
	k1       f64
	b        f64
	idf_mode IdfMode
}
pub fn (p Bm25Params) validate() !

pub struct Ranker { ... }
pub fn new_ranker(params Bm25Params, tie_break TieBreakPolicy) !Ranker
pub fn (r Ranker) is_valid() bool
pub fn (r Ranker) idf(doc_freq int, total_docs int) !f64
pub fn (r Ranker) score_term(term_freq int, doc_len int, avg_doc_len f64, doc_freq int, total_docs int) !f64
pub fn (r Ranker) compare_hits(a SearchHit, b SearchHit) !int

pub struct Document {
pub:
	id   DocId
	body string
	tags []string
}

pub struct IndexConfig {
pub:
	analyzer            analyzer.AnalyzerConfig
	positions           PositionsPolicy
	bm25                Bm25Params
	tie_break           TieBreakPolicy
	max_docs            int
	max_terms           int
	max_tags            int
	query_limits        QueryLimits
	max_containers      int
	memory_budget_bytes u64
	hash_seed           hash.HashSeed
	checksum            codec.ChecksumPolicy // must be .crc32c
}
pub fn (c IndexConfig) validate() !

pub struct SearchOptions {
pub:
	top_k      int
	threshold  ScoreThresholdMode
	min_score  f64
	count_mode CountMode // defaults to .exact_total; .top_k_upper_bound enables Block-Max WAND
}
pub fn (o SearchOptions) validate() !

pub struct SearchHit {
pub:
	doc_id        DocId
	score         f64
	matched_terms int
}

pub struct SearchResult { ... }
pub fn (r &SearchResult) is_valid() bool
pub fn (r &SearchResult) len() int
pub fn (r &SearchResult) total_matched() int // exact count (.exact_total) or guaranteed upper bound (.top_k_upper_bound)
pub fn (r &SearchResult) is_total_matched_exact() bool
pub fn (r &SearchResult) docs_evaluated() int
pub fn (r &SearchResult) snapshot_rev() u64
pub fn (r &SearchResult) at(index int) !SearchHit
pub fn (r &SearchResult) hits_view() []SearchHit
pub fn (mut r SearchResult) destroy()

pub struct IndexStats { ... }

pub struct Query { ... }
pub fn term_query(raw_term string, limits QueryLimits) !Query
pub fn phrase_query(raw_phrase string, limits QueryLimits) !Query
pub fn tag_query(tag string, limits QueryLimits) !Query
pub fn (q &Query) and_query(other &Query, limits QueryLimits) !Query
pub fn (q &Query) or_query(other &Query, limits QueryLimits) !Query
pub fn (q &Query) not_query(exclude &Query, limits QueryLimits) !Query
pub fn (q &Query) is_valid() bool
pub fn (q &Query) node_count() int
pub fn (q &Query) depth() int
pub fn (mut q Query) destroy()

pub struct PreparedDoc { ... }
pub fn (p &PreparedDoc) is_valid() bool
pub fn (mut p PreparedDoc) destroy()

pub struct Snapshot { ... }
pub fn (s &Snapshot) is_valid() bool
pub fn (s &Snapshot) revision() u64
pub fn (s &Snapshot) doc_count() int
pub fn (s &Snapshot) term_count() int
pub fn (s &Snapshot) contains(doc_id DocId) bool
pub fn (s &Snapshot) search(ctx &bctx.Context, q &Query, opts SearchOptions) !SearchResult
pub fn (s &Snapshot) search_text(ctx &bctx.Context, raw_query string, mode MultiTermMode, opts SearchOptions) !SearchResult
pub fn (s &Snapshot) search_text_filtered(ctx &bctx.Context, raw_query string, mode MultiTermMode, allow_ids &bitset.Bitmap, opts SearchOptions) !SearchResult
pub fn (mut s Snapshot) destroy()

pub struct Index { ... }
pub fn new_index(cfg IndexConfig) !Index
pub fn new_index_with_profile(cfg IndexConfig, profile ctext.UnicodeProfile) !Index
pub fn (idx &Index) clone_handle() !Index
pub fn (idx &Index) is_valid() bool
pub fn (idx &Index) unicode_profile() ctext.UnicodeProfile
pub fn (idx &Index) unicode_table_hash() ![32]u8
pub fn (idx &Index) verify_analyzer(cfg analyzer.AnalyzerConfig, profile ctext.UnicodeProfile) !
pub fn (idx &Index) search_with_profile(ctx &bctx.Context, q &Query, expected_profile ctext.UnicodeProfile, opts SearchOptions) !SearchResult
pub fn (idx &Index) search_text_with_profile(ctx &bctx.Context, raw_query string, mode MultiTermMode, expected_profile ctext.UnicodeProfile, opts SearchOptions) !SearchResult
pub fn (idx &Index) search_text_filtered_with_profile(ctx &bctx.Context, raw_query string, mode MultiTermMode, allow_ids &bitset.Bitmap, expected_profile ctext.UnicodeProfile, opts SearchOptions) !SearchResult
pub fn inspect_sfts_header(raw []u8) !SftsMetadata
pub fn decode_bytes_with_profile(raw []u8, cfg IndexConfig, profile ctext.UnicodeProfile) !Index
pub fn load_from_store_with_profile(ctx &bctx.Context, mut st storage.Store, key []u8, cfg IndexConfig, profile ctext.UnicodeProfile) !Index

// Shadow-index migration contract (requires consumer-owned raw document source + mutation journal).
pub enum MigrationPhase { unset, planned, backfilling, catching_up, switched, aborted }
pub enum JournalOpKind { unset, upsert, remove }
pub struct JournalEntry { pub: seq u64; op JournalOpKind; doc Document }
pub struct ShadowMigrationConfig { ... }
pub struct ShadowMigrationPlan { ... }
pub fn plan_shadow_migration(cfg ShadowMigrationConfig) !ShadowMigrationPlan
pub struct ShadowBuilder { ... }
pub fn new_shadow_builder(cfg ShadowMigrationConfig) !ShadowBuilder
pub fn (mut sb ShadowBuilder) backfill_doc(doc Document) !
pub fn (mut sb ShadowBuilder) begin_catchup() !
pub fn (mut sb ShadowBuilder) apply_journal_entry(entry JournalEntry) !
pub fn (mut sb ShadowBuilder) finalize_for_switch(writer_quiesced_seq u64) !Index
pub fn (mut sb ShadowBuilder) abort()
pub fn (mut sb ShadowBuilder) destroy()
pub fn (mut idx Index) prepare_add(doc Document) !PreparedDoc
pub fn (mut idx Index) prepare_upsert(doc Document) !PreparedDoc
pub fn (mut idx Index) commit_prepared(mut p PreparedDoc) !
pub fn (mut idx Index) abort_prepared(mut p PreparedDoc)
pub fn (mut idx Index) add(doc Document) !
pub fn (mut idx Index) upsert(doc Document) !
pub fn (mut idx Index) remove(doc_id DocId) !RemoveResult
pub fn (idx &Index) contains(doc_id DocId) bool
pub fn (idx &Index) doc_count() int
pub fn (idx &Index) term_count() int
pub fn (idx &Index) revision() u64
pub fn (idx &Index) analyzer_fingerprint() u64
pub fn (idx &Index) stats() IndexStats
pub fn (idx &Index) posting_bitmap(raw_term string) !bitset.Bitmap
pub fn (idx &Index) tag_bitmap(tag string) !bitset.Bitmap
pub fn (idx &Index) search(ctx &bctx.Context, q &Query, opts SearchOptions) !SearchResult
pub fn (idx &Index) search_text(ctx &bctx.Context, raw_query string, mode MultiTermMode, opts SearchOptions) !SearchResult
pub fn (idx &Index) search_text_filtered(ctx &bctx.Context, raw_query string, mode MultiTermMode, allow_ids &bitset.Bitmap, opts SearchOptions) !SearchResult
pub fn (idx &Index) snapshot() !Snapshot
pub fn (idx &Index) encode_bytes() ![]u8
pub fn decode_bytes(raw []u8, cfg IndexConfig) !Index
pub fn (idx &Index) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64
pub fn load_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg IndexConfig) !Index
pub fn (mut idx Index) close() !
pub fn (mut idx Index) destroy()
```

## 4. Query Semantics & Scoring Rules

- `search_text_filtered` (including the profile-checked variant) uses the
  `allow_ids` bitmap to restrict candidates **before** top-k selection.
  BM25 inverse document frequency (IDF) and average document length (`avgdl`)
  are still computed across all live documents in the index, or across all
  live documents captured in the snapshot for a snapshot query. They are not
  recomputed over the allowed subset.

- `term_query(raw)` analyzes `raw` via the index's `Analyzer`. If analysis
  produces 0 tokens (e.g. stopword-only), the term node matches an empty set.
  If analysis produces multiple tokens, `term_query` intersects all produced
  tokens (`AND` semantics); for explicit multi-term `OR`, use `search_text`
  with `.any_term` or compose `or_query`.
- `phrase_query(raw)` analyzes `raw` preserving token position deltas
  (`pos[i] - pos[0]`), intersects term Roaring bitmaps first, then verifies
  exact contiguous positional alignment in each candidate document via
  shortest-list-first monotonic galloping/leapfrog skips (zero per-document
  allocations, signed `i64` relative deltas, bit-exact match and BM25 scores).
- **Shadow-index migration (`ShadowBuilder`):** SFTS v1/v2 snapshots persist
  analyzed terms, postings, and tags ONLY (`sfts_contains_raw_documents == false`).
  Migrating between Unicode profiles or incompatible analyzer configs requires
  a consumer-owned authoritative raw-document source, a durable monotonic
  mutation/deletion journal, a snapshot watermark, dual-index storage quota,
  and a writer-quiesced atomic generation cutover (`writer_quiesced_seq == applied_seq`).
- `tag_query(tag)` matches exact UTF-8 tag strings via Roaring `Bitmap` (tags
  are not tokenized by the text analyzer) and contributes `0.0` to BM25 score
  unless combined with scoring clauses (pure tag-only queries score `1.0` per
  matching doc so tie-break ordering is well-defined).
- `not_query(exclude)` computes set difference (`lhs_docs \ exclude_docs`) and
  retains BM25 scores strictly from `lhs`.
