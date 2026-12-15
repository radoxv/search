# Changelog

User-visible changes, newest release first.

## [Unreleased]

## 0.2.0

- **`search.analyzer` (`RM-14`):** connect explicit `codec.text.UnicodeProfile`
  (`.u16_0` / `.u18_0`) and canonical SHA-256 `table_hash()` via
  `AnalyzerConfig.fingerprint_for(profile)`, `new_analyzer_with_profile`,
  `unicode_profile()`, and `unicode_table_hash()` / `unicode_table_hash_hex()`.
  Preserves legacy `.u16_0` `fingerprint()` and historical combining-mark
  semantics (`is_combining_mark_cp`) bit-for-bit while applying the full UCD
  18.0.0 normalization and combining-mark classifier under `.u18_0` and failing
  closed on `.unset`.
- **`search.fulltext` (`RM-14`, `AC-63`):**
  - Add profile-aware `new_index_with_profile`, `decode_bytes_with_profile`,
    `load_from_store_with_profile`, `inspect_sfts_header` (`SftsMetadata`),
    `verify_analyzer`, and query-time guards `search_with_profile` /
    `search_text_with_profile` / `search_text_filtered_with_profile` on `Index`
    and `Snapshot`.
  - Keep `.u16_0` serialization on backward-compatible SFTS v1 (reading frozen
    `v0.1.0` snapshots bit-for-bit) and emit SFTS v2 (`fulltext_format_version_v2`)
    binding `UnicodeProfile` and 32-byte `table_hash()` for `.u18_0`, failing
    closed with `err_analyzer_mismatch` (`110211`) on any profile, table-hash,
    or fingerprint divergence.
  - Add consumer-driven shadow-index migration contract and abortable in-memory
    rebuild state machine (`fulltext/migration.v`: `ShadowMigrationConfig`,
    `ShadowMigrationPlan`, `plan_shadow_migration`, `JournalEntry`,
    `ShadowBuilder`, `err_migration_conflict` `110217`) explicitly declaring
    that SFTS stores analyzed postings only (no raw documents) and enforcing
    dual-index storage quota (including SFTS v2 framing overhead), watermark
    backfill, monotonic bounded catch-up, and quiesce-watermark verification
    prior to atomic cutover (with journal completeness and durable rollback
    owned by the consumer).
  - Replace linear phrase positional scan (`doc_matches_phrase`) with
    shortest-list-first monotonic galloping / leapfrog positional intersection
    using signed `i64` relative deltas and reusable per-query buffers,
    preserving bit-for-bit matches and BM25 scores (`AC-63`).
- **`search.fuzzy` (`AC-57`):** add new Layer-1 submodule `search.fuzzy`
  (`fuzzy/`, error range `110500..110599`) implementing exact dynamic-threshold
  top-k fuzzy term retrieval over a single explicit `UnitKind` (`.bytes`,
  `.codepoints`, `.graphemes`) fixed prior to indexing, reusing
  `search.analyzer` and `kernels.edit` (precompiled Myers 64-bit bit-vectors
  for patterns `<= 64` units + reusable-scratch Ukkonen banded DP fallback for
  `> 64`), length lower-bound filtering, tie-preserving dynamic threshold
  tightening (`<= worst.distance`), memory budgeting, arena compaction, and
  thread-safe `clone_handle()`.
- **Tooling, CI & release:** bump version to `0.2.0` (`v.mod`, `search.v`),
  parameterize `Makefile` `ext-probe` against `$(VERSION)` and cover
  `search.fuzzy`, add `analyzer` and `fuzzy` concurrent suites to `TSAN_TESTS`,
  register `search.fuzzy` in `tools/check_imports.py` and `vlint.toml`, update
  `.github/workflows/ci.yml` `v_deps`, enable `attach_drift_evidence: true` in
  `.github/workflows/release.yml`, add `docs/modules/fuzzy.md`, and expand
  DRIFT contracts to `6 contracts / 69 cases`.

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
