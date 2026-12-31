# Changelog

User-visible changes, newest release first.

## [Unreleased]

## 0.3.3

- **`search.vector`:** cache HNSW cosine norms, streamline approximate squared L2, and allow concurrent graph readers with reusable traversal scratch. Cosine norms add 8 bytes per slot to `memory_budget_bytes` accounting.
- **`search.fulltext`:** speed up exact BM25 term and phrase scoring with precomputed IDF and forward posting cursors.
- Add a fail-closed Linux CI gate requiring 65% line coverage in each executable library source file.

## 0.3.2

- Remove PQ encoding buffers and reuse grapheme spans for deduplication; update vlint, DRIFT, and shared CI pins.
- **`search.fulltext`:** clarify that bitmap filtering precedes top-k selection but does not change the corpus used for BM25 statistics.
- **Tooling (`vlint.toml`):** enable `vlint 0.3.6` rules `mem-spawn-stack-addr-leak = "error"` (`vlang/v#35004`) and `mem-uninit-voidptr-hazard = "warn"` (76/76 rules).
- **CI (`v_deps`):** sync pinned dependency refs to v0.2.2 (storage).
- Bump `tools/drift/cli-version` to `0.16.2` and enable `vlint 0.3.5` (74 rules: `build-prod-lto-perf`, `mem-unsafe-mut-alias-hazard`).

## 0.3.1
- **`search.vector`:**
  - Fix `vector.normalize_into` precision for subnormal inputs (`norm < 1e-290`,
    such as `[5e-324, 5e-324]`) via overlap-safe, error-atomic power-of-two
    (`2^1024`) rescaling so `.l2_normalize` always produces unit-norm vectors
    that round-trip cleanly across `SVFL`, `SHNS`, and `SRBQ`.
  - Stage all HNSW reciprocal neighbor prunings and RNG level draws before
    publishing slots or edges (`commit_hnsw_locked`, `apply_planned_links`)
    with unconditional `defer` cleanup, ensuring strict error-atomicity and
    zero leaks on late reciprocal-pruning failures; when a tombstoned/replaced
    entry reaches no live layer-0 nodes, replan from the highest-level live
    slot to maintain graph connectivity and `SHNS` invariants.
  - Enforce `zero_norm == .reject` cosine validation consistently across
    `prepare_vec_into`, `HnswIndex`/`FlatIndex` insert and query paths (before
    empty-graph/empty-filter short-circuits), and `SVFL`/`SHNS` decode.
  - Bound HNSW query/construction allocations (`k`, `ef_search`,
    `ef_construction`), saturate `adaptive_exact_cutoff` multiplication, add
    periodic context cancellation and dense-filter iteration to
    `.hnsw_with_fallback`, map `SVFL` container errors into `vector`'s error
    range (`110310`), validate `dim <= max_u32`, and validate `SHNS`/`SVFL`
    payload byte counts and memory budgets using overflow-safe `u64` math.
- **`search.quantize`:**
  - Preserve directional quantization codes for tiny residuals whose squared
    norm `r2 = r_x * r_x` underflows to `0.0` (e.g. `1e-200`, keeping
    `.dot_product` direction and magnitude intact) via `vector.normalize_into`
    prior to FWHT and matching underflow-aware `SRBQ` validation (`sc == 0`
    requires `r2 == 0 && all_zero_codes`; `r2 == 0` requires `sc * sc == 0`).
  - Add overflow-safe norm and `math.is_finite` validation to
    `RabitqIndex.estimate_distance_for_id` and `QuantizedIndex.search_adc`,
    short-circuit `QuantizedIndex.nearest_filtered` on empty `allow_ids` after
    query validation, enforce `.l2_normalize` unit-norm validation on `SRBQ`
    `exact_rerank` raw vectors during `decode_rabitq_bytes` (note: snapshots
    built by earlier versions from unrescaled subnormals must be rebuilt),
    saturate `id_to_slot` capacity math, validate `dim <= max_u32`, and check
    `SPQX` counts with `u64` arithmetic.
- **`search.fuzzy`:**
  - Fix `QGramIndex.upsert` error-atomicity under tight `memory_budget_bytes`
    when replacing terms with repeated q-grams by reporting exact unique
    posting counts from `count_reclaimable_keys` and checking duplicate `add`
    prior to capacity bounds on `QGramIndex` and `DeleteIndex`.
- **`search.fulltext`:**
  - Enforce `query_limits.max_text_bytes` on `search_text` and
    `search_text_filtered` prior to UTF-8 scanning, cap top-k heap allocations
    by candidate count in both `.exact_total` and Block-Max WAND paths,
    preflight the effective hash-map ceiling, eliminate signed `int` overflow
    on large `max_docs`/`max_terms`/`max_tags` hash-table sizing and `SFTS`
    count/length checks, and use `analyze_bytes` in
    `try_extract_pure_or_terms`.

## 0.3.0

- **`search.fuzzy` (`AC-58`, `AC-59`, `AC-60`, `AC-61`):**
  - Add `TrieIndex` (`fuzzy/automaton.v`): exact parametric Levenshtein
    automaton (`k <= 2`) intersected with a path-compressed `u32` symbol trie
    over `.bytes`/`.codepoints`/`.graphemes`, with explicit
    `AutomatonSearchOptions.max_states` budget and `is_truncated()` flag.
  - Add `QGramIndex` (`fuzzy/qgram.v`): padded multiplicity-aware q-gram
    inverted index (`2 <= q <= 6`) with exact `kernels.edit` verification and
    automatic length-bucket fallback when `max(|q|, |t|) + q - 1 - k*q <= 0`,
    guaranteeing 100% recall (0 false negatives) on short terms and repeated
    q-grams across arbitrary `k`.
  - Add `DeleteIndex` (`fuzzy/deletes.v`): prefix-bounded hash-only SymSpell
    deletion index (`1 <= max_edit_distance <= 2`, `1 <= prefix_length <= 16`)
    with strictly bounded RAM and exact `kernels.edit` verification.
  - Add `BkTreeIndex` (`fuzzy/metric.v`): metric-space BK-Tree with subtree
    length bounds and degeneration scan fallback, explicitly rejecting
    non-metric distances lacking triangle inequality (`DistanceMetric.damerau_osa`)
    fail-closed with `err_unsupported_metric` (`110513`).
- **`search.fulltext` (`AC-62`):**
  - Add `CountMode` (`.exact_total` default preserving zero drift vs
    `.top_k_upper_bound` opt-in Block-Max WAND) to `SearchOptions`, plus
    `SearchResult.is_total_matched_exact()` and `docs_evaluated()`.
  - Maintain 64-posting `PostingBlock` metadata (`max_doc_id`, `max_tf`, exact
    `min(doc_len / tf)` ratio) across `add`, `upsert`, `remove`, `snapshot`,
    and `decode_bytes`, enabling conservative Block-Max WAND skipping
    (`fulltext/bmw.v`) under `.lucene_non_negative` with bit-exact BM25 scores,
    original term summation order, and deterministic tie-breaking, while safely
    falling back to exhaustive evaluation under `.robertson_classic` (negative
    IDF when `df > N / 2`).
- **`search.vector` (`AC-64`, `AC-65`):**
  - Add cache-tiled `Q x N` batched exact nearest-neighbor search
    (`FlatIndex.nearest_batch`, `nearest_batch_filtered`, `BatchSearchResult`)
    preserving bit-exact parity with single `FlatIndex.nearest` /
    `nearest_filtered` across all metrics, `FpMode`, `zero_norm`, and
    `tie_break`, while pre-validating all queries before empty short-circuits.
  - Add selectivity-aware adaptive filtered planning (`FilterPlanMode`:
    `.adaptive` default — bounded by `max(128, ef_search * m)` graph work; pass
    `.force_hnsw` to force legacy graph-first search or `.force_exact` for
    guaranteed 100% recall; plus `exact_filter_threshold` and transparent
    `SearchResult.plan_used()` -> `SearchPlanKind` including `.quantized_approx`
    and `.quantized_reranked`) to `HnswIndex.nearest_filtered` without
    allocating intersection bitmaps.
- **`search.quantize` (`AC-67`):**
  - Add `RabitqIndex` (`quantize/rabitq.v`, `quantize/rabitq_codec.v`):
    3-round seeded Rademacher-FWHT randomized orthogonal binary quantization,
    4-bit asymmetric bit-plane POPCNT distance estimation, explicit
    `RerankPolicy` (`.none_rerank` vs `.exact_rerank` with `rerank_k` exact
    top-M reranking), `estimate_distance_for_id`, and CRC32C-framed `SRBQ`
    versioned persistence (`encode_bytes`, `decode_rabitq_bytes`,
    `save_to_store`, `load_rabitq_from_store`) validating rotation seed
    fingerprints.
- **Tooling & contracts:** bump version to `0.3.0` (`v.mod`, `search.v`),
  extend `Makefile` `ext-probe` across all new Wave 9.4 APIs, add TSan
  concurrent coverage for additive fuzzy indices and adaptive filtered HNSW,
  and expand DRIFT contracts to `6 contracts / 79 cases`.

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
