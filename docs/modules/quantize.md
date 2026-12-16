# Module `search.quantize` (Layer 1)

- **Import:** `import search.quantize`
- **V6 Atlas Surface:** `vectorsearch` (P2 — Product Quantization `QuantizedIndex`)
- **Internal Imports:** `search.vector`
- **External / `vlib` Imports:** `base.errors`, `base.context`, `base.resources`, `codec`, `collections.bitset`, `collections.hash`, `kernels`, `kernels.random`, `storage`, `storage.pages`, `math`
- **DRIFT Contract:** [`.drift/contracts/search-quantize.toml`](../../.drift/contracts/search-quantize.toml)

## 1. Responsibilities

Provides memory-compressed Product Quantization (PQ) over fixed-dimension `f64`
vectors with explicit training lifecycle and Asymmetric Distance Computation
(ADC):
1. **Explicit Subspace Geometry:** divides `dim` evenly into `subspaces`
   (`dim % subspaces == 0`) with `2 <= centroids_per_subspace <= 256`, encoding
   each vector into `subspaces` compact `u8` centroid indices.
2. **Deterministic Seeded K-Means++ Training (`train`):** fails closed on
   untrained `add`/`upsert`/`nearest`/`encode_into`/`reconstruct_into`
   (`err_not_trained`) and on duplicate `train` (`err_already_trained`). Uses
   `kernels.random.Rng` for reproducible k-means++ initialization and Lloyd's
   iterations with overflow-safe online mean updates, rescuing empty clusters
   deterministically by assigning the highest-error training point. Reports
   exact `reconstruction_mse`.
3. **Asymmetric Distance Computation (`nearest`, `nearest_filtered`):**
   computes an exact per-subspace lookup table `lut[m][c]` against the
   unquantized query vector (exact sub-vector L2² or inner product) and scans
   compressed `u8` codes using a bounded binary top-k heap with explicit
   `vector.TieBreakPolicy` and optional Roaring `allow_ids` filter.
4. **CRC32C `SPQX` Persistence:** serializes full codebook + codes + live IDs
   via `codec` and `storage.Store`.

## 2. Error Codes (`110400..110499`)

| Constant | Code | `base.errors.Code` | Condition |
| --- | ---: | --- | --- |
| `err_invalid_config` | `110401` | `.invalid_input` | `.unset` policy, `dim <= 0`, `subspaces <= 0`, `dim % subspaces != 0`, `centroids_per_subspace` not in `2..256`, `kmeans_iters < 1`, invalid limits |
| `err_uninitialized` | `110402` | `.invalid_input` | Operation on zero-value `QuantizedIndex` or filter bitmap |
| `err_closed` | `110403` | `.closed` | Operation on closed `QuantizedIndex` |
| `err_not_trained` | `110404` | `.conflict` | `add`/`upsert`/`encode_into`/`reconstruct_into`/`nearest` before `train` |
| `err_already_trained` | `110405` | `.conflict` | `train` called when codebook is already trained |
| `err_insufficient_samples` | `110406` | `.invalid_input` | `samples.len < cfg.centroids_per_subspace` |
| `err_invalid_id` | `110407` | `.invalid_input` | `VectorId == 0` |
| `err_duplicate_id` | `110408` | `.conflict` | `add` on existing live `VectorId` |
| `err_not_found` | `110409` | `.not_found` | Missing `VectorId` in `get_codes_into` or missing store key |
| `err_dim_mismatch` | `110410` | `.invalid_input` | Sample, vector, query, or `dst` length != `dim` (or codes != `subspaces`) |
| `err_nan_or_inf` | `110411` | `.invalid_input` | `NaN` or `±Inf` in training sample, vector, or query |
| `err_zero_norm` | `110412` | `.invalid_input` | Zero L2-norm vector in `.cosine` or `.l2_normalize` under `ZeroNormPolicy.reject` |
| `err_limit_exceeded` | `110413` | `.limit_exceeded` | `max_vectors`, `max_containers`, or `memory_budget_bytes` exceeded |
| `err_invalid_options` | `110414` | `.invalid_input` | `k <= 0` or out-of-range centroid code byte (`>= centroids_per_subspace`) |
| `err_corrupt` | `110415` | `.corrupt` | Invalid `SPQX` header/config parity/code bounds or CRC32C failure |
| `err_canceled` | `110416` | `.canceled` | `base.context.Context` canceled |
| `err_deadline_exceeded` | `110417` | `.timeout` | `base.context.Context` deadline exceeded |
| `err_invalid_context` | `110418` | `.invalid_input` | Uninitialized `base.context.Context` |
| `err_storage_failed` | `110419` | `.unavailable` | Underlying `storage.Store` error (including single-value `max_value_bytes` cap) |

## 3. Public API Surface

```v
pub const pq_magic = [u8(`S`), `P`, `Q`, `X`]!
pub const quantize_format_version = u16(1)

pub struct PqConfig {
pub:
	dim                    int
	subspaces              int
	centroids_per_subspace int
	kmeans_iters           int
	metric                 vector.MetricKind
	fp_mode                kernels.FpMode
	normalize              vector.NormalizeInputPolicy // must be .l2_normalize when metric == .cosine
	zero_norm              vector.ZeroNormPolicy       // .max_distance valid only for .cosine
	tie_break              vector.TieBreakPolicy
	max_vectors            int
	max_containers         int
	memory_budget_bytes    u64
	seed                   random.Seed
	rng_algo               random.Algorithm
	checksum               codec.ChecksumPolicy        // must be .crc32c
}
pub fn (c PqConfig) validate() !

pub struct TrainReport { ... }
pub struct PqStats { ... }

pub struct QuantizedIndex { ... }
pub fn new_quantized_index(cfg PqConfig) !QuantizedIndex
pub fn (q &QuantizedIndex) is_valid() bool
pub fn (q &QuantizedIndex) is_trained() bool
pub fn (q &QuantizedIndex) len() int
pub fn (q &QuantizedIndex) dim() int
pub fn (q &QuantizedIndex) subspaces() int
pub fn (q &QuantizedIndex) contains(id vector.VectorId) bool
pub fn (q &QuantizedIndex) stats() PqStats
pub fn (mut q QuantizedIndex) train(ctx &bctx.Context, samples []f64) !TrainReport
pub fn (q &QuantizedIndex) encode_into(vec []f64, mut dst []u8) !
pub fn (q &QuantizedIndex) reconstruct_into(codes []u8, mut dst []f64) !
pub fn (mut q QuantizedIndex) add(id vector.VectorId, vec []f64) !
pub fn (mut q QuantizedIndex) upsert(id vector.VectorId, vec []f64) !
pub fn (mut q QuantizedIndex) remove(id vector.VectorId) !vector.RemoveResult
pub fn (q &QuantizedIndex) get_codes_into(id vector.VectorId, mut dst []u8) !
pub fn (q &QuantizedIndex) nearest(ctx &bctx.Context, query []f64, k int) !vector.SearchResult
pub fn (q &QuantizedIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap) !vector.SearchResult
pub fn (q &QuantizedIndex) encode_bytes() ![]u8
pub fn decode_bytes(raw []u8, cfg PqConfig) !QuantizedIndex
pub fn (q &QuantizedIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64
pub fn load_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg PqConfig) !QuantizedIndex
pub fn (mut q QuantizedIndex) close() !
pub fn (mut q QuantizedIndex) destroy()

// AC-67: RaBitQ randomized binary quantization (3-round FWHT + 4-bit POPCNT) + exact top-M rerank.
pub const rabitq_magic = [u8(`S`), `R`, `B`, `Q`]!
pub const rabitq_format_version = u16(1)
pub enum RerankPolicy { unset, none_rerank, exact_rerank }
pub struct RabitqConfig { ... }
pub struct RabitqSearchOptions { pub: rerank_k int }
pub struct RabitqTrainReport { pub: samples_used int; dim int; padded_dim int; mean_alignment f64 }
pub struct RabitqStats { ... }
pub struct RabitqIndex { ... }
pub fn new_rabitq_index(cfg RabitqConfig) !RabitqIndex
pub fn (mut r RabitqIndex) train(ctx &bctx.Context, samples []f64) !RabitqTrainReport
pub fn (mut r RabitqIndex) add(id vector.VectorId, vec []f64) !
pub fn (mut r RabitqIndex) upsert(id vector.VectorId, vec []f64) !
pub fn (mut r RabitqIndex) remove(id vector.VectorId) !vector.RemoveResult
pub fn (r &RabitqIndex) estimate_distance_for_id(query []f64, id vector.VectorId) !f64
pub fn (r &RabitqIndex) nearest(ctx &bctx.Context, query []f64, k int, opts RabitqSearchOptions) !vector.SearchResult
pub fn (r &RabitqIndex) nearest_filtered(ctx &bctx.Context, query []f64, k int, allow_ids &bitset.Bitmap, opts RabitqSearchOptions) !vector.SearchResult
pub fn (r &RabitqIndex) encode_bytes() ![]u8
pub fn decode_rabitq_bytes(raw []u8, cfg RabitqConfig) !RabitqIndex
pub fn (r &RabitqIndex) save_to_store(ctx &bctx.Context, mut st storage.Store, key []u8, durability pages.DurabilityMode) !u64
pub fn load_rabitq_from_store(ctx &bctx.Context, mut st storage.Store, key []u8, cfg RabitqConfig) !RabitqIndex
pub fn (mut r RabitqIndex) close() !
pub fn (mut r RabitqIndex) destroy()
```

## 4. Honest Metric & Accuracy Notes

- `RabitqIndex` applies a deterministic 3-round seeded Rademacher-FWHT
  orthogonal projection (`O(d log d)` with zero `linalg` dependency), quantizes
  each centered vector to 1 bit per padded coordinate (`ceil(d_pad / 64)` `u64`
  words), and scores candidates via 4-bit asymmetric bit-plane POPCNT. Under
  `RerankPolicy.exact_rerank`, prepared `f64` vectors are retained and counted
  honestly inside `memory_budget_bytes` to rerank the top-`rerank_k` shortlist
  with exact `vector.Metric` distances. `SRBQ` snapshots bind the rotation seed
  fingerprint and fail closed on mismatch or CRC32C corruption.

- `train(ctx, samples []f64)` accepts a flat contiguous buffer of length
  `sample_count * dim` (avoiding nested `[][]f64` allocations under `-gc none`).
  When all remaining k-means++ squared distances sum to `0.0` (e.g., duplicate
  samples), centroid seeding falls back deterministically to the next sample
  index without `NaN` or division by zero.
- Under `.cosine`, `PqConfig.validate()` requires explicit
  `normalize == .l2_normalize` (no silent normalization). Under
  `zero_norm == .max_distance`, each slot records an explicit zero-norm flag
  bit and ADC short-circuits cosine distance to exact `2.0` whenever either the
  query or stored vector has zero norm (matching `vector.Metric` identically).
  Returned `vector.SearchResult` values are constructed via
  `vector.new_search_result(...)` and own their neighbor buffers independently
  of the `QuantizedIndex` lifetime.
- PQ trades memory (`subspaces` bytes per vector vs `8 * dim` bytes for `f64`)
  for quantization error; measure `recall@k` against `vector.FlatIndex` for
  every target dataset and `(subspaces, centroids_per_subspace)` choice.
