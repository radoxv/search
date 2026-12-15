# Module `search` (Root `search.v`, Layer 2)

- **Import:** `import search`
- **V6 Atlas Surfaces:** `search` + `vectorsearch` (unified hybrid facade & retrieval metrics)
- **Internal Imports:** `search.fulltext`, `search.vector`
- **External / `vlib` Imports:** `base.errors`, `base.context`, `base.resources`, `codec`, `collections`, `collections.bitset`, `collections.hash`, `collections.tree`, `kernels`, `memory`, `storage`, `storage.pages`, `math`, `sync`, `sync.stdatomic`
- **DRIFT Contract:** [`.drift/contracts/search-core.toml`](../../.drift/contracts/search-core.toml)

## 1. Responsibilities

1. **Library Identity:** exposes `pub const version = '0.2.0'` matching `v.mod`.
2. **Exact Retrieval Evaluation (`evaluate_at_k`):** computes exact IR
   `recall_at_k = hit_count / relevant_ids.len` (`1.0` if both slices empty,
   `0.0` if `relevant_ids` empty and retrieved non-empty) and
   `precision_at_k = hit_count / k` over `retrieved_ids[..min(k, len)]`,
   rejecting `k <= 0` and duplicate IDs fail-closed. (Contrast with
   `vector.recall_at_k`, which compares two top-k neighbor lists using
   denominator `min(k, exact.len)`.)
3. **Explicit Hybrid Rank & Score Fusion (`fuse`):** deterministically combines
   `[]fulltext.SearchHit` and `[]vector.Neighbor` via either:
   - **Reciprocal Rank Fusion (`.rrf`):** `lexical_weight / (rrf_k + rank_lex) + vector_weight / (rrf_k + rank_vec)` (requires `score_norm == .none_norm`).
   - **Weighted Linear Combination (`.weighted_linear`):** requires `rrf_k == 0.0` and explicit `ScoreNormMode` (`.min_max` with exact direct span and overflow-safe half-span fallback, or `.none_norm` summing `lexical_weight * lex_score + vector_weight * (-vec_distance)` — note that under `.none_norm`, positive vector distances subtract from the fused score while an absent modality contributes `0.0`, so choose `.min_max` or `.rrf` when combining disjoint positive-distance lists), failing closed with `err_nan_or_inf` if any computed score overflows to non-finite.
4. **Transactional Unified `HybridIndex`:** composes `fulltext.Index` and an
   explicitly selected vector backend (`.flat_exact` or `.hnsw_ann`) under a
   single thread-safe mutex using two-phase `prepare_*`/`commit_prepared`
   cross-index atomicity on `add`/`upsert`, explicit `TagFilterMode` Roaring
   filtering on `search`, `compact(ctx)` for HNSW tombstone reclamation, and
   single-key atomic CRC32C `SHYB` envelope persistence in `storage.Store`
   (bounded by `storage.StoreConfig.max_value_bytes`).

## 2. Error Codes (`110000..110099`) & Error Provenance Rule

**Provenance rule (Design Standard 0.2 §04):** Root-native operations
(`evaluate_at_k`, `fuse`, root `HybridConfig`/`HybridSearchOptions` checks,
`HybridIndex` lifecycle/closed/context/SHYB corruption/store I/O) emit root
codes `110001..110014`. Operations delegating to `search.fulltext` or
`search.vector` (sub-config validation, UTF-8/analyzer checks, vector dim
mismatch `110307`, `NaN`/`Inf` `110308`, zero-norm `110309`, sub-index
duplicate/capacity/budget errors) **propagate the authoritative sub-module
error code verbatim** without remapping.

| Constant | Code | `base.errors.Code` | Condition |
| --- | ---: | --- | --- |
| `err_invalid_config` | `110001` | `.invalid_input` | `.unset` root policy, invalid fusion weights/inactive fields, non-zero unselected backend config |
| `err_uninitialized` | `110002` | `.invalid_input` | Operation on zero-value `HybridIndex` or `HybridResult` |
| `err_closed` | `110003` | `.closed` | Operation on closed `HybridIndex` (shared across all `clone_handle()` clones) |
| `err_invalid_id` | `110004` | `.invalid_input` | Document/vector ID `0` |
| `err_duplicate_id` | `110005` | `.conflict` | Duplicate ID in `evaluate_at_k` or `fuse` inputs |
| `err_not_found` | `110006` | `.not_found` | Missing store snapshot key or out-of-bounds `HybridResult.at` |
| `err_invalid_options` | `110007` | `.invalid_input` | `k <= 0`, `lexical_candidates < top_k`, `vector_candidates < top_k`, invalid `tag_filter`, or `hnsw_ef_search < vector_candidates` |
| `err_nan_or_inf` | `110008` | `.invalid_input` | Non-finite input score/distance or non-finite computed fused score |
| `err_limit_exceeded` | `110009` | `.limit_exceeded` | Root fusion or `SHYB` envelope size ceiling exceeded |
| `err_corrupt` | `110010` | `.corrupt` | Corrupt `SHYB` envelope, CRC32C mismatch, backend mismatch, or diverged child ID sets on decode |
| `err_canceled` | `110011` | `.canceled` | `base.context.Context` canceled |
| `err_deadline_exceeded` | `110012` | `.timeout` | `base.context.Context` deadline exceeded |
| `err_invalid_context` | `110013` | `.invalid_input` | Uninitialized `base.context.Context` |
| `err_storage_failed` | `110014` | `.unavailable` | Underlying `storage.Store` error (including single-value `max_value_bytes` cap) |

## 3. Public API Surface

```v
pub const version = '0.2.0'
pub const hybrid_magic = [u8(`S`), `H`, `Y`, `B`]!
pub const hybrid_format_version = u16(1)

pub struct EvalReport { ... }
pub fn evaluate_at_k(retrieved_ids []u32, relevant_ids []u32, k int) !EvalReport

pub enum FusionMode { unset, rrf, weighted_linear }
pub enum ScoreNormMode { unset, none_norm, min_max }
pub enum TieBreakPolicy { unset, id_asc, id_desc }
pub enum VectorBackend { unset, flat_exact, hnsw_ann }
pub enum TagFilterMode { unset, none_filter, exact_tag }

pub struct FusionConfig { ... }
pub fn (c FusionConfig) validate() !

pub struct HybridHit { ... }
pub struct HybridResult { ... }
pub fn (r &HybridResult) is_valid() bool
pub fn (r &HybridResult) len() int
pub fn (r &HybridResult) at(index int) !HybridHit
pub fn (r &HybridResult) hits_view() []HybridHit
pub fn (mut r HybridResult) destroy()

pub fn fuse(lexical []fulltext.SearchHit, dense []vector.Neighbor, k int, cfg FusionConfig) !HybridResult

pub struct HybridDocument { ... }
pub struct HybridConfig { ... }
pub fn (c HybridConfig) validate() !

pub struct HybridSearchOptions {
pub:
	top_k              int
	lexical_candidates int
	vector_candidates  int
	multi_term         fulltext.MultiTermMode
	hnsw_ef_search     int
	tag_filter         TagFilterMode
	filter_tag         string
}
pub fn (o HybridSearchOptions) validate() !

pub struct HybridStats {
pub:
	doc_count             int
	term_count            int
	vector_count          int
	tombstone_count       int
	revision              u64
	fulltext_memory_bytes u64
	vector_memory_bytes   u64
}

pub struct HybridIndex { ... }
pub fn new_hybrid_index(cfg HybridConfig) !HybridIndex
pub fn (h &HybridIndex) clone_handle() !HybridIndex
pub fn (h &HybridIndex) is_valid() bool
pub fn (mut h HybridIndex) add(doc HybridDocument) !
pub fn (mut h HybridIndex) upsert(doc HybridDocument) !
pub fn (mut h HybridIndex) remove(id u32) !vector.RemoveResult
pub fn (mut h HybridIndex) compact(ctx &bctx.Context) !int
pub fn (h &HybridIndex) contains(id u32) bool
pub fn (h &HybridIndex) len() int
pub fn (h &HybridIndex) stats() HybridStats
pub fn (h &HybridIndex) fulltext_stats() fulltext.IndexStats
pub fn (h &HybridIndex) search(ctx &bctx.Context, raw_query string, query_vec []f64, opts HybridSearchOptions) !HybridResult
pub fn (h &HybridIndex) encode_bytes() ![]u8
pub fn decode_hybrid_bytes(raw []u8, cfg HybridConfig) !HybridIndex
pub fn (h &HybridIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64
pub fn load_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg HybridConfig) !HybridIndex
pub fn (mut h HybridIndex) close() !
pub fn (mut h HybridIndex) destroy()
```
