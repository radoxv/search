# Module `search.vector` (Layer 0)

- **Import:** `import search.vector`
- **V6 Atlas Surface:** `vectorsearch` (P2 — explicit metrics, exact brute-force oracle, HNSW ANN, Roaring filters, tombstone deletions, recall@k)
- **Internal Imports:** none (Layer 0)
- **External / `vlib` Imports:** `base.errors`, `base.context`, `base.resources`, `codec`, `collections`, `collections.bitset`, `collections.hash`, `collections.tree`, `kernels`, `kernels.bits`, `kernels.bytes`, `kernels.numeric`, `kernels.random`, `memory`, `storage`, `storage.pages`, `math`, `math.bits`, `sync`, `sync.stdatomic`
- **DRIFT Contract:** [`.drift/contracts/search-vector.toml`](../../.drift/contracts/search-vector.toml)

## 1. Responsibilities

1. **Explicit `Metric` & Normalization:** distance evaluation (`smaller = closer`)
   for `.l2_squared`, `.l2`, `.cosine` (`[0.0, 2.0]`), and `.dot_product`
   (`-dot(a, b)`) backed by `kernels.dot_f64`, `kernels.numeric.dot_compensated`,
   and `kernels.numeric.norm_l2`, with explicit `kernels.FpMode`,
   `NormalizeInputPolicy`, and `ZeroNormPolicy` (`.reject` vs `.max_distance` = `2.0`).
2. **Exact Brute-Force Oracle (`FlatIndex`):** fixed-dimension contiguous-slab
   exact k-NN index using a bounded `collections.tree.Heap` with explicit
   `TieBreakPolicy`, Roaring `allow_ids` filtering, `nearest_into`, memory
   budget enforcement, and `SVFL` CRC32C persistence.
3. **Approximate HNSW Graph (`HnswIndex`):** thread-safe Malkov & Yashunin
   (2018) multi-layer navigable small world graph with deterministic
   `kernels.random.Rng` level generation, explicit `.simple`/`.heuristic`
   neighbor selection, Roaring bitmap filtered search, routing-preserving
   tombstone deletion plus explicit `compact(ctx)`, `base.resources.Budget`
   enforcement, and `SHNS` CRC32C / `storage.Store` persistence.
4. **Retrieval Quality Metrics:** exact `recall_at_k` and `precision_at_k`
   against `FlatIndex` ground truth.

## 2. Error Codes (`110300..110399`)

| Constant | Code | `base.errors.Code` | Condition |
| --- | ---: | --- | --- |
| `err_invalid_config` | `110301` | `.invalid_input` | `.unset` policy, `dim <= 0`, `m < 2`, `ef_construction < m`, `max_levels` not in `1..32`, non-positive limits |
| `err_uninitialized` | `110302` | `.invalid_input` | Operation on zero-value `FlatIndex`, `HnswIndex`, `SearchResult`, or filter bitmap |
| `err_closed` | `110303` | `.closed` | Operation on closed `FlatIndex` or `HnswIndex` |
| `err_invalid_id` | `110304` | `.invalid_input` | `VectorId == 0` |
| `err_duplicate_id` | `110305` | `.conflict` | `add` on existing live `VectorId`, or duplicate ID in `recall_at_k`/`precision_at_k` |
| `err_not_found` | `110306` | `.not_found` | Missing `VectorId` in `get_vector_into`, missing store key, or out-of-bounds `SearchResult.at` |
| `err_dim_mismatch` | `110307` | `.invalid_input` | Empty vector or length != index `dim` (or `a.len != b.len`) |
| `err_nan_or_inf` | `110308` | `.invalid_input` | `NaN` or `±Inf` element or non-finite computed distance |
| `err_zero_norm` | `110309` | `.invalid_input` | Zero L2-norm vector in `.cosine` or `.l2_normalize` under `ZeroNormPolicy.reject` |
| `err_limit_exceeded` | `110310` | `.limit_exceeded` | `max_vectors`, `max_containers`, or `memory_budget_bytes` exceeded |
| `err_invalid_options` | `110311` | `.invalid_input` | `k <= 0` or `ef_search < k` |
| `err_corrupt` | `110312` | `.corrupt` | Invalid `SVFL`/`SHNS` framing, mismatched `dim`/`metric`/`m`, or CRC32C failure |
| `err_canceled` | `110313` | `.canceled` | `base.context.Context` canceled |
| `err_deadline_exceeded` | `110314` | `.timeout` | `base.context.Context` deadline exceeded |
| `err_invalid_context` | `110315` | `.invalid_input` | Uninitialized `base.context.Context` |
| `err_storage_failed` | `110316` | `.unavailable` | Underlying `storage.Store` error (including single-value `max_value_bytes` cap) |

## 3. Public API Surface

```v
pub const flat_magic = [u8(`S`), `V`, `F`, `L`]!
pub const hnsw_magic = [u8(`S`), `H`, `N`, `S`]!
pub const vector_format_version = u16(1)

pub type VectorId = u32

pub struct RemoveResult { pub: removed bool }

pub struct PreparedVector { ... }
pub fn (p &PreparedVector) is_valid() bool
pub fn (mut p PreparedVector) destroy()

pub enum MetricKind { unset, l2_squared, l2, cosine, dot_product }
pub enum ZeroNormPolicy { unset, reject, max_distance } // .max_distance valid only for .cosine
pub enum NormalizeInputPolicy { unset, raw, l2_normalize }
pub enum TieBreakPolicy { unset, id_asc, id_desc }
pub enum NeighborSelectPolicy { unset, simple, heuristic }

pub struct Metric {
pub:
	kind      MetricKind
	fp_mode   kernels.FpMode
	zero_norm ZeroNormPolicy
}
pub fn (m Metric) validate() !
pub fn (m Metric) distance(a []f64, b []f64) !f64
pub fn normalize_into(src []f64, mut dst []f64, zero_norm ZeroNormPolicy) !f64

pub struct Neighbor {
pub:
	id       VectorId
	distance f64
}
pub fn compare_neighbors(a Neighbor, b Neighbor, tie_break TieBreakPolicy) !int

pub enum FilterPlanMode { adaptive, force_exact, force_hnsw }
pub enum SearchPlanKind { exact_flat, hnsw_graph, hnsw_with_fallback, quantized_approx, quantized_reranked }

pub struct SearchResult { ... }
pub fn new_search_result(neighbors []Neighbor, visited int) !SearchResult
pub fn new_search_result_with_plan(neighbors []Neighbor, visited int, plan SearchPlanKind) !SearchResult
pub fn (r &SearchResult) is_valid() bool
pub fn (r &SearchResult) len() int
pub fn (r &SearchResult) visited_nodes() int
pub fn (r &SearchResult) plan_used() SearchPlanKind
pub fn (r &SearchResult) at(index int) !Neighbor
pub fn (r &SearchResult) neighbors_view() []Neighbor
pub fn (mut r SearchResult) destroy()

pub struct BatchSearchResult { ... }
pub fn (r &BatchSearchResult) is_valid() bool
pub fn (r &BatchSearchResult) query_count() int
pub fn (r &BatchSearchResult) visited_nodes() int
pub fn (r &BatchSearchResult) len_at(query_idx int) !int
pub fn (r &BatchSearchResult) at(query_idx int, rank int) !Neighbor
pub fn (r &BatchSearchResult) neighbors_view_at(query_idx int) ![]Neighbor
pub fn (mut r BatchSearchResult) destroy()

pub struct HnswSearchOptions {
pub:
	ef_search              int
	filter_plan            FilterPlanMode
	exact_filter_threshold int
}
pub fn (o HnswSearchOptions) validate() !

pub struct FlatConfig {
pub:
	dim                 int
	metric              MetricKind
	fp_mode             kernels.FpMode
	normalize           NormalizeInputPolicy
	zero_norm           ZeroNormPolicy
	tie_break           TieBreakPolicy
	max_vectors         int
	max_containers      int
	memory_budget_bytes u64
	checksum            codec.ChecksumPolicy // must be .crc32c
}
pub fn (c FlatConfig) validate() !

pub struct FlatStats { ... }

pub struct FlatIndex { ... }
pub fn new_flat_index(cfg FlatConfig) !FlatIndex
pub fn (idx &FlatIndex) is_valid() bool
pub fn (mut idx FlatIndex) prepare_add(id VectorId, vec []f64) !PreparedVector
pub fn (mut idx FlatIndex) prepare_upsert(id VectorId, vec []f64) !PreparedVector
pub fn (mut idx FlatIndex) commit_prepared(mut p PreparedVector) !
pub fn (mut idx FlatIndex) abort_prepared(mut p PreparedVector)
pub fn (mut idx FlatIndex) add(id VectorId, vec []f64) !
pub fn (mut idx FlatIndex) upsert(id VectorId, vec []f64) !
pub fn (mut idx FlatIndex) remove(id VectorId) !RemoveResult
pub fn (idx &FlatIndex) contains(id VectorId) bool
pub fn (idx &FlatIndex) get_vector_into(id VectorId, mut dst []f64) !
pub fn (idx &FlatIndex) len() int
pub fn (idx &FlatIndex) dim() int
pub fn (idx &FlatIndex) stats() FlatStats
pub fn (idx &FlatIndex) nearest(ctx &bctx.Context, query []f64, k int) !SearchResult
pub fn (idx &FlatIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap) !SearchResult
pub fn (idx &FlatIndex) nearest_batch(ctx &bctx.Context, queries []f64, query_count int, k int) !BatchSearchResult
pub fn (idx &FlatIndex) nearest_batch_filtered(ctx &bctx.Context, queries []f64, query_count int, k int, allow_ids &bitset.Bitmap) !BatchSearchResult
pub fn (idx &FlatIndex) nearest_into(ctx &bctx.Context, query []f64, mut dst []Neighbor) !int
pub fn (idx &FlatIndex) encode_bytes() ![]u8
pub fn decode_flat_bytes(raw []u8, cfg FlatConfig) !FlatIndex
pub fn (idx &FlatIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64
pub fn load_flat_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg FlatConfig) !FlatIndex
pub fn (mut idx FlatIndex) close() !
pub fn (mut idx FlatIndex) destroy()

pub struct HnswConfig {
pub:
	dim                 int
	metric              MetricKind
	fp_mode             kernels.FpMode
	normalize           NormalizeInputPolicy
	zero_norm           ZeroNormPolicy
	tie_break           TieBreakPolicy
	neighbor_select     NeighborSelectPolicy
	m                   int
	ef_construction     int
	max_levels          int
	max_vectors         int
	max_slots           int // >= max_vectors (physical live + tombstone slot bound)
	max_containers      int
	memory_budget_bytes u64
	seed                random.Seed
	rng_algo            random.Algorithm
	checksum            codec.ChecksumPolicy // must be .crc32c
}
pub fn (c HnswConfig) validate() !

pub struct HnswStats { ... }

pub struct HnswIndex { ... }
pub fn new_hnsw_index(cfg HnswConfig) !HnswIndex
pub fn (idx &HnswIndex) clone_handle() !HnswIndex
pub fn (idx &HnswIndex) is_valid() bool
pub fn (mut idx HnswIndex) prepare_add(id VectorId, vec []f64) !PreparedVector
pub fn (mut idx HnswIndex) prepare_upsert(id VectorId, vec []f64) !PreparedVector
pub fn (mut idx HnswIndex) commit_prepared(mut p PreparedVector) !
pub fn (mut idx HnswIndex) abort_prepared(mut p PreparedVector)
pub fn (mut idx HnswIndex) add(id VectorId, vec []f64) !
pub fn (mut idx HnswIndex) upsert(id VectorId, vec []f64) !
pub fn (mut idx HnswIndex) remove(id VectorId) !RemoveResult
pub fn (mut idx HnswIndex) compact(ctx &bctx.Context) !int
pub fn (idx &HnswIndex) contains(id VectorId) bool
pub fn (idx &HnswIndex) get_vector_into(id VectorId, mut dst []f64) !
pub fn (idx &HnswIndex) len() int
pub fn (idx &HnswIndex) tombstone_count() int
pub fn (idx &HnswIndex) dim() int
pub fn (idx &HnswIndex) stats() HnswStats
pub fn (idx &HnswIndex) nearest(ctx &bctx.Context, query []f64, k int, opts HnswSearchOptions) !SearchResult
pub fn (idx &HnswIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap, opts HnswSearchOptions) !SearchResult
pub fn (idx &HnswIndex) encode_bytes() ![]u8
pub fn decode_hnsw_bytes(raw []u8, cfg HnswConfig) !HnswIndex
pub fn (idx &HnswIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64
pub fn load_hnsw_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg HnswConfig) !HnswIndex
pub fn (mut idx HnswIndex) close() !
pub fn (mut idx HnswIndex) destroy()

// k-NN recall@k = |approx[..min(k,len)] ∩ exact[..min(k,len)]| / min(k, exact.len)
// k-NN precision@k = |approx[..min(k,len)] ∩ exact[..min(k,len)]| / k
pub fn recall_at_k(approx []Neighbor, exact []Neighbor, k int) !f64
pub fn precision_at_k(approx []Neighbor, exact []Neighbor, k int) !f64
```
