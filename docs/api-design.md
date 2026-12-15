# API Design Guidelines — `radoxv/search`

Concise design rules and review checklist for public APIs in `radoxv/search`,
aligned with **V Design Standard 0.2**. Approved behavioural guarantees live in
`.drift/contracts/search-*.toml`; this document governs naming, error
contracts, explicit policies, and evolution.

## 1. Core Principles

1. **Native first & progressive dogfooding.** Reuse V's native `[]f64`, `[]u8`,
   `string`, `?T`, `!T`, `IError`, and lower-layer V6 primitives
   (`base.errors`, `base.context` as `bctx`, `base.resources`, `codec`,
   `codec.text`, `collections.bitset` Roaring `Bitmap`, `collections.hash`,
   `collections.text`, `collections.tree` `Heap`, `kernels`,
   `kernels.numeric`, `kernels.random`, `storage`, `storage.pages`) instead of
   inventing parallel types.
2. **Concrete types before interfaces.** Prefer concrete index and ranker types
   (`fulltext.Index`, `vector.FlatIndex`, `vector.HnswIndex`,
   `quantize.QuantizedIndex`, `search.HybridIndex`) and zero-boxing function
   pointers over boxed interfaces that allocate under `-gc none`.
3. **Mechanism over policy.** Never embed hidden defaults in `*Config` or
   `*Options` structs. Every policy enum (`AnalyzerVersion`, `TokenizerMode`,
   `NormalizeMode`, `CaseFoldMode`, `PositionsPolicy`, `IdfMode`,
   `TieBreakPolicy`, `MultiTermMode`, `ScoreThresholdMode`, `MetricKind`,
   `ZeroNormPolicy`, `NormalizeInputPolicy`, `NeighborSelectPolicy`,
   `FusionMode`, `ScoreNormMode`, `TagFilterMode`, `VectorBackend`,
   `codec.ChecksumPolicy`, `kernels.FpMode`, `kernels.random.Algorithm`,
   `pages.DurabilityMode`) defines `.unset` as its zero value and fails closed.
   Every `*Config`/`*Options`/`*Params` exposes an argument-less public
   `validate() !` method that also rejects contradictory inactive fields. Never
   expose `pub: valid bool` or `pub: initialized bool` fields on input structs.
4. **Canonical `*_into` parameter ordering.** Every `*_into` function uses
   `(inputs..., mut dst, policy/limits...)` with canonical destination name
   `dst` (and for `copy_*_into` methods, inputs precede `mut dst`). All
   `*_into` functions validate capacity/bounds before mutating `dst`
   (error-atomic).
5. **Uniform distance and tie-break conventions.** Every vector `Metric`
   defines `distance(a, b) !f64` such that **smaller is closer** (`.l2_squared`,
   `.l2`, `.cosine` in `[0.0, 2.0]`, `.dot_product` = `-dot(a, b)`). Every
   full-text and hybrid score defines **larger is more relevant**. Equal scores
   or distances break ties strictly according to the declared `TieBreakPolicy`.
6. **Honest guarantees.** `FlatIndex` is exact; `HnswIndex` and
   `QuantizedIndex` are approximate and evaluated by measured `recall@k`.
   `Analyzer` supports pinned Unicode 16.0.0 (frozen legacy) and 18.0.0 normalization (`codec.text`) without
   claiming full CLDR/ICU dictionary segmentation.
7. **Minimal acyclic dependencies.** Depend solely on `radoxv/codec`,
   `radoxv/kernels`, `radoxv/storage` (plus transitive `radoxv/base`,
   `radoxv/memory`, `radoxv/collections`, `radoxv/tasks`) and audited V 0.5.3
   `vlib`, verified by `python3 tools/check_imports.py`.

## 2. Public Naming Dictionary

Use English identifiers: `snake_case` for functions/fields and `PascalCase` for
types. Avoid vague suffixes (`Manager`, `Helper`, `Service`, `Base`, `Impl`).

| Verb / Name | Meaning in `radoxv/search` | Avoid using for |
| --- | --- | --- |
| `new_*` | Construct an in-memory analyzer, ranker, or index with validated explicit config | Implicit I/O or global state |
| `validate` | `validate() !` on `*Config`/`*Options`/`*Params`: check invariants without mutating | Silently repairing invalid inputs |
| `is_valid` | Pure validity predicate on opaque handles/results (`false` for zero value) | Validation returning diagnostics |
| `analyze` / `analyze_into` | Apply versioned Unicode normalization, tokenization, case folding, and stopword filter | Mutating the analyzer |
| `fingerprint` | Canonical deterministic `u64` semantic identity of an `AnalyzerConfig` | Runtime-seeded hash that varies across runs |
| `add` | Strict insert of a new `DocId`/`VectorId`; rejects existing live ID (`err_duplicate_*`) | Silent overwrite |
| `upsert` | Insert or atomically replace an existing `DocId`/`VectorId` | Partial overwrite on error |
| `remove` | Delete a document or vector (`true` if removed, `false` if absent); in HNSW, marks tombstone preserving routing bridges | Destroying unrelated neighbors |
| `compact` | Rebuild HNSW graph without tombstones and reclaim tombstoned memory leases | Silent background compaction |
| `search` / `search_text` | Execute structured `Query` or analyzed text query returning owned `SearchResult` | Mutating index state |
| `nearest` / `nearest_filtered` / `nearest_into` | Top-k nearest-neighbor retrieval (unfiltered, Roaring bitmap filtered, or caller buffer) | Unbounded materialization |
| `train` | Fit PQ k-means++ codebooks on validated training samples before indexing | Silent random codebook |
| `encode_into` / `reconstruct_into` | Quantize vector to PQ `u8` codes / reconstruct approximate `[]f64` vector | Hidden heap allocation |
| `distance` | Compute explicit metric distance (`smaller = closer`) honoring `FpMode` and `ZeroNormPolicy` | Hidden zero-norm NaN |
| `fuse` | Deterministically combine lexical hits and vector neighbors (RRF or weighted linear) | Implicit modality weights |
| `evaluate_at_k` / `recall_at_k` / `precision_at_k` | Exact retrieval quality metrics against ground-truth IDs/neighbors | Approximate sampling |
| `snapshot` | Capture an isolated point-in-time read snapshot of `fulltext.Index` | Live mutable alias |
| `encode_bytes` / `decode_*_bytes` | CRC32C-framed binary snapshot codec via `codec` (`fulltext.decode_bytes`, `quantize.decode_bytes`, `vector.decode_flat_bytes`, `vector.decode_hnsw_bytes`, `search.decode_hybrid_bytes`) | Unverified raw dumps |
| `save_to_store` / `load_*_from_store` | Persist / reload snapshots via `storage.Store` transactions (`fulltext.load_from_store`, `quantize.load_from_store`, `vector.load_flat_from_store`, `vector.load_hnsw_from_store`, `search.load_from_store`) | Implicit filesystem paths |
| `close` / `destroy` | Idempotent teardown releasing state, handles, and budget leases under `-gc none` | Freeing borrowed views |

## 3. Absence, Errors, and Codes (`110000..111999`)

- Use `!T` with disjoint local error codes (`110000..111999`) paired with
  canonical `base.errors.Code` categories via `errors.new_literal(...)`.
- Control flow and tests must discriminate on `errors.code_of(err)` and
  `errors.category_of(err)`, never by parsing diagnostic message text.
- Every public `pub struct`, `pub enum`, `pub type`, `pub const`, and `pub fn`
  carries a concise docstring stating preconditions, ownership, and error
  outcomes where applicable.

## 4. API Review Checklist

- [ ] Native V/`vlib` and Phase-01..03 ecosystem primitives reused before adding new types.
- [ ] Every policy enum starts with `.unset` and fails closed; every `*Config` exposes `validate() !`; no `pub: valid`/`pub: initialized` bool fields on input structs.
- [ ] `*_into` signatures follow `(inputs..., mut dst, policy/limits...)` with canonical `dst` and error atomicity.
- [ ] Zero-norm, `NaN`/`Inf`, dimension mismatch, analyzer version mismatch, untrained PQ, and budget exhaustion fail closed without partial mutation.
- [ ] Ownership, borrowing, concurrency (`clone_handle`), and idempotent `close()`/`destroy()` pass `make lsan` (0 leaks), `make tsan` (0 races), and `make lint` (0 diagnostics).
- [ ] Import DAG stays strictly acyclic (`make check-imports`) with zero forbidden runtime imports and zero `vlib` shadowing.
- [ ] Unit, negative, corruption, recall@k, deletion/filter, law/oracle tests, module docs, and DRIFT contracts agree.
