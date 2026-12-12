# Changelog

User-visible changes, newest release first.

## [Unreleased]

## 0.1.0

Initial open-source release under the MIT License.

- `search.analyzer`: versioned Unicode 16.0.0 text `Analyzer` delegating
  normalization and locale validation to `codec.text`, explicit
  `TokenizerMode`/`NormalizeMode`/`CaseFoldMode`, bounded caller-supplied
  stopwords (`collections.text.Interner`), canonical SipHash-2-4
  `fingerprint()`, contiguous `TokenStream`, and error-atomic `analyze_into`.
- `search.fulltext`: thread-safe inverted `Index` backed by Roaring
  `collections.bitset.Bitmap` postings and tag filters, composable boolean,
  phrase, and tag `Query` AST, deterministic Okapi BM25 `Ranker` with explicit
  `IdfMode` and `TieBreakPolicy`, isolated point-in-time `Snapshot`, memory
  budgeting (`base.resources.Budget`), CRC32C-framed `SFTS` binary codec
  verifying analyzer fingerprint parity, and `storage.Store` persistence.
- `search.vector`: explicit `Metric` (`.l2_squared`, `.l2`, `.cosine`,
  `.dot_product`) over `kernels` and `kernels.numeric` with explicit
  `NormalizeInputPolicy` and `ZeroNormPolicy`, exact brute-force `FlatIndex`
  oracle, thread-safe `HnswIndex` with deterministic `kernels.random.Rng`
  level sampling, heuristic/simple neighbor selection, Roaring bitmap filtered
  search, routing-preserving tombstone deletion plus `compact()`, exact
  `recall_at_k`/`precision_at_k`, and `storage.Store` persistence.
- `search.quantize`: Product Quantization `QuantizedIndex` with explicit
  subspace/centroid config, deterministic seeded k-means++ training,
  `encode_into`/`reconstruct_into`, Asymmetric Distance Computation (ADC)
  top-k and filtered search, memory budget enforcement, and `SPQX`
  `storage.Store` persistence.
- `search` (root): `version`, `evaluate_at_k`, deterministic RRF and weighted
  linear `fuse`, and thread-safe `HybridIndex` with cross-index error
  atomicity, shared tag Roaring bitmap filtering, and single-transaction
  `storage.Store` snapshot save/load.
- Strictly acyclic Phase-06 runtime dependency DAG over `radoxv/codec`,
  `radoxv/kernels`, and `radoxv/storage` (plus transitive lower layers
  `radoxv/base`, `radoxv/memory`, `radoxv/collections`, `radoxv/tasks`),
  disjoint error codes `110000..111999`, verified under default GC and
  `-gc none` (`make lsan`, `make tsan`, `vlint` policy v2, and 5 DRIFT
  behaviour contracts / 54 cases).
