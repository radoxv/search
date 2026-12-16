# Behaviour Contracts and DRIFT Assurance — `radoxv/search`

DRIFT schema `0.3` is the sole authoritative source for approved behavioural
contracts (pins in `tools/drift/cli-version` and `tools/drift/revision`).
`README.md` and `docs/modules/*.md` explain the API; they never override
approved contracts. Approval of `.drift/config.toml` and all 6 contracts
remains strictly owner-controlled (`drift approve`).

## Contract Plan (6 Modules / 79 Cases)

All 6 contracts use the typed `search-api@1` profile
(`.drift/profiles/search-api@1.toml`), where:
- Every contract declares `scope.indirect = "none"` (never `"unknown"`) and
  complete `bind.code` coverage verified by `drift sweep .drift/contracts --root . --json`.
- Every case has explicit `when.*` inputs and its scenario and slot mapping
  documented below (DRIFT 0.3 canonical TOML forbids inline `#` comments:
  `DR-E004`).
- `then.error_code` records the stable local decimal error code as text (`""`
  on success) and `then.category` records the canonical `base.errors.Code` name
  — never fragile diagnostic prose.
- All DRIFT tests under `tools/drift/tests/` use qualified imports
  (`import search`, `import search.analyzer`, `import search.fulltext`,
  `import search.vector`, `import search.quantize`).

| Contract file | Module | Code binding | Cases |
| --- | --- | --- | ---: |
| `.drift/contracts/search-analyzer.toml` | `search.analyzer` | `analyzer/*.v` | 12 |
| `.drift/contracts/search-fulltext.toml` | `search.fulltext` | `fulltext/*.v` | 17 |
| `.drift/contracts/search-fuzzy.toml` | `search.fuzzy` | `fuzzy/*.v` | 14 |
| `.drift/contracts/search-vector.toml` | `search.vector` | `vector/*.v` | 14 |
| `.drift/contracts/search-quantize.toml` | `search.quantize` | `quantize/*.v` | 12 |
| `.drift/contracts/search-core.toml` | `search` | `*.v` | 10 |

## Case Scenario & Slot Mapping Registry (79 Cases)

### `search-analyzer` (12 cases)

- **`analyzer-unicode-nfc-and-ascii-fold`:** analyze decomposed UTF-8 (`"Cafe\u0301 Temperature-42!"`) with `.unicode_word`, `.nfc`, `.ascii_lower` -> `ok = true`, `int_output = 3`, `items = ["café", "temperature", "42"]`, matching precomposed `"Café"` byte-for-byte (`bool_output = true`).
- **`analyzer-turkic-case-fold-and-locale-guard`:** `.turkic_lower` with locale `"tr"` folds `"I\u0130"` (`"Iİ"`) to `items = ["ıi"]` (`ok = true`, `bool_output = true`); `.turkic_lower` with locale `"en"` fails `int_secondary = 110107` (`err_invalid_locale`).
- **`analyzer-stopwords-preserve-position-gap`:** stopwords `["the", "of"]` on `"the heat of the boiler"` -> emits `items = ["heat", "boiler"]`, `int_output = 1` (position of `"heat"`), `int_secondary = 4` (position of `"boiler"`, preserving stopword position gap for phrase matching).
- **`analyzer-token-length-and-count-bounds`:** `min_token_bytes = 2`, `max_token_bytes = 5`, `max_tokens_per_doc = 2`: analyzing `"a ok hello toolong"` drops `"a"` and `"toolong"` and emits `items = ["ok", "hello"]` (`int_output = 2`, `bool_output = true`); analyzing `"ok hello extra"` exceeds `max_tokens_per_doc` and fails `110104` (`limit_exceeded`).
- **`analyzer-fingerprint-canonical-order-and-seed-invariant`:** two `AnalyzerConfig`s with reversed/duplicated stopwords and different `stopword_seed`s produce identical `fingerprint()` (`bool_output = true`), while changing `normalize` or `stopwords` produces a distinct `fingerprint()` (`bool_secondary = true`).
- **`analyzer-into-matches-analyze-and-atomic-on-small-buf`:** `analyze_into` with exact buffer writes identical bytes/tokens (`bool_output = true`, `int_output = 2`); calling `analyze_into` with undersized `dst` fails `110105` (`limit_exceeded`) leaving sentinel bytes in `dst` untouched (`bool_secondary = true`).
- **`analyzer-invalid-utf8-rejected`:** invalid UTF-8 `[0xff, 0xfe]` fails `110103` (`invalid_input`).
- **`analyzer-unset-policy-rejected`:** `AnalyzerConfig` with `.unset` `tokenizer` fails `110101` (`invalid_input`).
- **`analyzer-zero-value-rejected`:** zero-value `Analyzer{}.analyze("hi")` fails `110102` (`invalid_input`).
- **`analyzer-combining-run-limit-enforced`:** input with combining mark run exceeding `max_combining_run = 2` fails `110104` (`limit_exceeded`).
- **`analyzer-unicode-profile-u18-nfkc-and-combining-freeze`:** under `.u18_0` NFKC decomposes `U+A7F1` to `'s'` (`items = ["gas"]`, `bool_output = true`) and enforces UCD combining-mark limits on `U+05C8` (`110104`, `limit_exceeded`), while `.u16_0` preserves frozen legacy behavior (`bool_secondary = true`) and `.unset` fails `int_secondary = 110101`.
- **`analyzer-fingerprint-for-profile-and-table-hash`:** `fingerprint_for(.u16_0)` matches legacy `fingerprint()` and differs from `fingerprint_for(.u18_0)` (`bool_output = true`), UCD table hashes differ (`bool_secondary = true`), and `.unset` fails `int_secondary = 110101`.

### `search-fulltext` (17 cases)

- **`fulltext-add-and-bm25-ranking-order`:** index 3 documents (`doc 1`: `"temperature temperature"`, `dl = 2`; `doc 2`: `"temperature sensor ambient log"`, `dl = 4`; `doc 3`: `"humidity valve"`, `dl = 2`, so `N = 3, avgdl = 8/3, df = 2`, `k1 = 1.2, b = 0.75`, `.lucene_non_negative`); `search_text("temperature", .all_terms)` returns `items = ["1", "2"]`, `int_output = 2`, `bool_output = true`, and `text_output` records exact 4-decimal BM25 scores (`"0.6951,0.3902"`, verified against independent exact formula so a TF-only scorer cannot pass!).
- **`fulltext-bm25-deterministic-tie-break`:** two identical-body documents (`id = 5`, `id = 2`) yield equal BM25 scores; `.doc_id_asc` returns `items = ["2", "5"]` and `.doc_id_desc` returns `text_output = "5,2"` (`bool_output = true`).
- **`fulltext-boolean-and-or-not-set-semantics`:** compose `(term("sensor") AND term("temp")) OR term("pressure")` then `NOT term("fault")` against 4 documents -> exact Roaring posting evaluation yields `items = ["1", "3"]`, `int_output = 2`.
- **`fulltext-phrase-query-respects-order-and-stopword-gap`:** with `.with_positions` and stopword `"the"`, `phrase_query("high pressure")` matches doc 1 (`"high pressure valve"`) and rejects doc 2 (`"pressure high"`) and doc 3 (`"high the pressure"`) -> `items = ["1"]`, `int_output = 1`.
- **`fulltext-phrase-query-rejected-without-positions`:** running `phrase_query("high pressure")` on a `.term_freq_only` index fails `110209` (`unsupported`).
- **`fulltext-tag-bitmap-filter-and-posting-interop`:** `term("sensor") AND tag("prod")` returns only tagged doc `items = ["2"]`, and `posting_bitmap("sensor")` / `tag_bitmap("prod")` cardinality matches `int_output = 2`, `int_secondary = 1`.
- **`fulltext-duplicate-add-atomic-and-upsert-remove-exact-stats`:** duplicate `add(1)` fails `110205` (`conflict`) atomically keeping original terms and revision (`bool_output = true`); `upsert(1)` replaces old term `"alpha"` with `"beta"`, and `remove(2)` updates `doc_count = 1` (`int_output = 1`), `term_count` exact (`bool_secondary = true`).
- **`fulltext-snapshot-isolated-from-mutations`:** capture `snap := idx.snapshot()`, then `upsert(1)`, `remove(2)`, and `close()` on live `idx`; `snap.search_text("alpha")` still finds `items = ["1", "2"]` (`int_output = 2`) while live `idx` pre-close found `int_secondary = 0` (`bool_output = true`).
- **`fulltext-codec-and-store-roundtrip-with-analyzer-guard`:** save index to `storage.Store` and reload with matching config -> identical hits `items = ["1", "2"]` (`bool_output = true`); reloading with changed `AnalyzerConfig` fails `110211` (`conflict`).
- **`fulltext-corrupt-payload-rejected`:** flip 1 byte in `encode_bytes()` output -> `decode_bytes` fails `110210` (`corrupt`).
- **`fulltext-memory-budget-and-query-depth-atomic`:** tight `memory_budget_bytes` rejects oversized `add` with `110208` (`limit_exceeded`) leaving `doc_count` unchanged (`bool_output = true`), and query exceeding `QueryLimits.max_depth` fails `int_output = 110208`.
- **`fulltext-zero-value-unset-and-canceled-ctx-rejected`:** zero-value `Index{}` fails `110202` (`invalid_input`), `.unset` config fails `int_output = 110201`, `DocId(0)` fails `int_secondary = 110204`, and canceled `bctx.Context` fails `int_tertiary = 110212`.
- **`fulltext-unicode-profile-sfts-compat-and-mismatch`:** `.u16_0` emits SFTS v1 and `.u18_0` emits SFTS v2 (`bool_output = true`, `items = ["1"]`); cross-profile reload (`.u16_0` <-> `.u18_0`) and query-time `search_text_with_profile` mismatch all fail closed with `110211` (`conflict`, `bool_secondary = true`).
- **`fulltext-shadow-migration-plan-and-cutover`:** `plan_shadow_migration` declares `sfts_contains_raw_documents == false`, `requires_raw_document_source == true`, `requires_mutation_journal == true` (`bool_output = true`); tight storage quota fails `int_output = 110208`; `ShadowBuilder` backfills raw docs, replays monotonic `.upsert`/`.remove` journal entries, rejects unquiesced cutover with `int_secondary = 110217`, and switches cleanly to `.u18_0` (`int_tertiary = 3`, `items = ["1"]`, `bool_secondary = true`).
- **`fulltext-phrase-skip-intersection-parity`:** shortest-list-first galloping positional intersection matches rare-last (`items = ["3", "1"]` by BM25 length normalization, `int_output = 2`) and rare-middle (`int_secondary = 1`, `bool_output = true`) phrases bit-identically.
- **`fulltext-bmw-bit-exact-topk-and-upper-bound`:** opt-in `CountMode.top_k_upper_bound` executes Block-Max WAND over 320 docs returning bit-exact BM25 scores/IDs (`items = ["150", "290"]`, `int_output = 5`, `bool_output = true`) while evaluating fewer documents than `.exact_total` with `total_matched() >= exact_total_matched` (`bool_secondary = true`).
- **`fulltext-bmw-robertson-negative-idf-safe-fallback`:** under `.robertson_classic` where `df > N/2` yields negative IDF, `.top_k_upper_bound` safely falls back to exact evaluation with bit-exact parity (`bool_output = true`, `bool_secondary = true`, `int_output = 5`).

### `search-fuzzy` (14 cases)

- **`fuzzy-bytes-exact-and-dynamic-topk-oracle`:** `.bytes` dynamic-threshold scan ranks exact top-2 (`items = ["1", "2"]`, `int_output = 2`) and tightens `final_threshold()` to `1` (`int_secondary = 1`, `bool_output = true`).
- **`fuzzy-codepoints-utf8-multibyte-exact`:** `.codepoints` matches `"Café"` vs `"cafe"` at distance 1 (`int_output = 1`, `items = ["1"]`) where `.bytes` requires distance 2 (`int_secondary = 0`, `bool_output = true`).
- **`fuzzy-graphemes-zwj-and-combining-exact`:** `.graphemes` under `.u18_0` treats NFD base+combining and ZWJ family emoji as single units (`items = ["10", "20"]`, `int_output = 1`, `int_secondary = 1`, `bool_output = true`).
- **`fuzzy-tie-break-asc-and-desc-preserved`:** equal-distance ties under `.term_id_asc` (`items = ["10", "20"]`) and `.term_id_desc` (`text_output = "50,40"`) are never pruned by dynamic threshold (`bool_output = true`).
- **`fuzzy-long-pattern-ukkonen-fallback`:** patterns `> 64` units use `kernels.edit` Ukkonen banded DP (`items = ["101", "102"]`, `int_output = 2`, `int_secondary = 1`, `bool_output = true`).
- **`fuzzy-duplicate-upsert-and-remove-atomic`:** duplicate `add` fails `110505` (`conflict`) atomically (`bool_output = true`), `upsert` replaces term, `remove` deletes (`int_output = 1`, `bool_secondary = true`).
- **`fuzzy-memory-budget-and-max-terms-atomic`:** tight `memory_budget_bytes` fails `110508` (`limit_exceeded`, `bool_output = true`) and `max_terms` fails `int_output = 110508`.
- **`fuzzy-unset-policy-and-invalid-config-rejected`:** `.unset` `UnitKind`, `UnicodeProfile`, and `TieBreakPolicy` all fail `110501` (`invalid_input`).
- **`fuzzy-invalid-utf8-empty-and-multi-token-rejected`:** malformed UTF-8 fails `110509` (`invalid_input`), empty and multi-token inputs fail `110507`.
- **`fuzzy-zero-value-closed-and-canceled-ctx-rejected`:** zero-value `Index{}` fails `110502`, `TermId(0)` fails `int_output = 110504`, closed handle fails `int_secondary = 110503`, and canceled `bctx.Context` fails `int_tertiary = 110510`.
- **`fuzzy-trie-automaton-exact-and-truncated-budget`:** `TrieIndex` returns exact `k<=2` hits (`items = ["1", "2", "3"]`, `bool_output = true`), reports `is_truncated() == true` when `max_states = 1` (`bool_secondary = true`), and rejects `max_distance = 3` (`int_output = 110507`).
- **`fuzzy-qgram-short-terms-repeated-grams-zero-fn`:** `QGramIndex` rejects invalid `q = 1` (`int_output = 110501`), matches repeated-gram `"aaaaa"`/`"aabaa"` (`items = ["4", "5"]`, `bool_output = true`), and falls back on short `"a"`/`"ab"` with 0 false negatives (`int_secondary = 2`, `bool_secondary = true`).
- **`fuzzy-symspell-deletes-exact-and-bounds`:** `DeleteIndex` with `prefix_length = 6, max_edit_distance = 2` matches long `"instrumentatxon"` -> `"instrumentation"` (`items = ["1"]`, `int_secondary = 1`, `bool_output = true`) and rejects `max_distance = 3` (`int_output = 110507`).
- **`fuzzy-bktree-metric-exact-and-osa-rejected`:** `BkTreeIndex` rejects `.unset` (`int_output = 110501`) and non-metric `.damerau_osa` (`110513`, `unsupported`), and matches exact `.levenshtein` hits (`items = ["1", "2", "4"]`, `bool_output = true`).

### `search-vector` (14 cases)

- **`vector-metric-l2-cosine-dot-exact`:** compute `.l2` (`[3, 4]` vs `[0, 0]` == `5.0`), `.l2_squared` (`25.0`), `.cosine` (orthogonal == `1.0`, antipodal == `2.0`), and `.dot_product` (`-dot == -11.0`) -> `ok = true`, `bool_output = true`, `int_output = 5`.
- **`vector-cosine-zero-norm-policies`:** `.cosine` with `[0.0, 0.0]` under `.max_distance` yields exact `2.0` (`bool_output = true`), while under `.reject` fails `110309` (`invalid_input`).
- **`vector-flat-exact-nearest-and-tie-break`:** equidistant vectors `id = 5` (`[1, 0]`) and `id = 2` (`[0, 1]`) queried from `[0, 0]` under `.id_asc` yield `items = ["2", "5"]`, and under `.id_desc` yield `text_output = "5,2"` (`bool_output = true`).
- **`vector-flat-filtered-and-nearest-into`:** Roaring `allow_ids = {2, 4}` filters out closer `id = 1` returning `items = ["2", "4"]` (`int_output = 2`), and `nearest_into` matches `nearest` (`bool_output = true`).
- **`vector-hnsw-recall-against-flat-oracle`:** on a fixed-seed 250-vector 8-D clustered corpus (`Seed{ lo: 42, hi: 7 }`), `HnswIndex` (`.heuristic`, `m = 12`, `ef_construction = 64`, `ef_search = 32` — only 12.8% of corpus!) across 5 deterministic queries (`k = 10`, 50 oracle hits total) achieves `recall@10 >= 0.90` against exact `FlatIndex` (`ok = true`, `bool_output = true`, `int_output = 50` oracle denominator, `int_secondary = 10` per query).
- **`vector-hnsw-filtered-search-strict-allowlist`:** `HnswIndex.nearest_filtered` with Roaring `allow_ids` subset returns ONLY IDs inside `allow_ids` (`bool_output = true`), with `int_output = 5` hits and high filtered recall (`bool_secondary = true`).
- **`vector-hnsw-tombstone-delete-routing-and-compact`:** delete 25% of 80 indexed vectors (`20` tombstones), re-`add` a previously removed ID (`id = 5`) into a fresh physical slot (`bool_output = true`, confirming slot-keyed tombstones never shadow live re-inserted IDs!), confirm high recall on surviving vectors (`bool_secondary = true`), and call `compact(&ctx)` reclaiming exact `int_output = 20` tombstones leaving `int_secondary = 0` tombstones.
- **`vector-dim-mismatch-and-nan-atomic`:** adding wrong-dim vector fails `110307` (`invalid_input`) and adding `NaN`/`Inf` vector fails `int_output = 110308` (`invalid_input`), leaving `len()` unchanged (`bool_output = true`).
- **`vector-duplicate-id-atomic-and-upsert`:** duplicate `add(1, ...)` fails `110305` (`conflict`) preserving original vector (`bool_output = true`); `upsert(1, new_vec)` updates stored vector cleanly (`bool_secondary = true`).
- **`vector-memory-budget-enforced-atomic`:** tight `memory_budget_bytes` rejects excess `add` with `110310` (`limit_exceeded`) leaving `len()` unchanged (`bool_output = true`).
- **`vector-hnsw-store-roundtrip-and-corrupt-rejected`:** save `HnswIndex` to `storage.Store` and reload -> identical top-5 neighbors (`bool_output = true`); flipping 1 byte in `encode_bytes()` fails `110312` (`corrupt`).
- **`vector-zero-value-unset-ef-and-canceled-ctx-rejected`:** zero-value `FlatIndex{}` fails `110302` (`invalid_input`), `.unset` config fails `int_output = 110301`, `ef_search < k` fails `int_secondary = 110311`, and canceled `bctx.Context` fails `int_tertiary = 110313`.
- **`vector-flat-batched-nearest-bit-exact-and-prevalidate`:** `FlatIndex.nearest_batch` rejects `NaN` (`110308`) and zero-norm (`int_output = 110309`) BEFORE empty short-circuit, and matches single `nearest` and `nearest_filtered` bit-for-bit across `int_secondary = 8` queries (`bool_output = true`, `bool_secondary = true`).
- **`vector-hnsw-adaptive-filtered-selector-and-exact-parity`:** `HnswIndex.nearest_filtered` under `.adaptive` selects `.exact_flat` on sparse filters with bit-exact `FlatIndex` parity (`bool_output = true`, `int_secondary = 5`), `.hnsw_graph` on dense filters (`bool_secondary = true`), and rejects negative `exact_filter_threshold` (`int_output = 110311`).

### `search-quantize` (12 cases)

- **`pq-untrained-add-and-nearest-rejected`:** calling `add` before `train` fails `110404` (`conflict`) and `nearest` before `train` fails `int_output = 110404`.
- **`pq-train-insufficient-samples-atomic`:** calling `train` with fewer flat samples than `centroids_per_subspace` fails `110406` (`invalid_input`) leaving `is_trained() == false` (`bool_output = false`).
- **`pq-train-exact-centroids-and-reconstruct-into`:** training on 4 distinct flat 4-D points (`k_sub = 4`, `subspaces = 2`, `dim = 4`) succeeds (`ok = true`) with `int_output = 0` (rounded micro-MSE), exact reconstructed vector `text_output = "1.0,2.0,3.0,4.0"` (`bool_output = true`), and calling `train` a second time fails `int_secondary = 110405` (`conflict`, `bool_secondary = true`).
- **`pq-adc-recall-against-flat-oracle`:** on a fixed-seed 160-vector 8-D clustered corpus (`subspaces = 4`, `k_sub = 8`) across 5 queries (`k = 10`), `QuantizedIndex.nearest` achieves measured `recall@10 >= 0.80` against exact `FlatIndex` (`ok = true`, `bool_output = true`, `int_output = 50` denominator).
- **`pq-filtered-search-and-remove`:** Roaring `allow_ids` strictly filters ADC results and `remove(id)` excludes removed ID from subsequent `nearest` (`bool_output = true`, `bool_secondary = true`, `int_output = 3`).
- **`pq-dim-subspaces-indivisible-and-unset-rejected`:** `PqConfig` with `dim = 7, subspaces = 2` fails `110401` (`invalid_input`) and `centroids_per_subspace = 257` fails `int_output = 110401`.
- **`pq-dim-mismatch-nan-and-bad-code-atomic`:** `encode_into` with `NaN` fails `110411` (`invalid_input`), wrong dim fails `int_output = 110410`, and `reconstruct_into` with out-of-range code byte fails `int_secondary = 110414` leaving `dst` untouched (`bool_output = true`).
- **`pq-memory-budget-and-duplicate-id-atomic`:** duplicate `add(1, ...)` fails `110408` (`conflict`) and tight `memory_budget_bytes` fails `int_output = 110413` (`limit_exceeded`) leaving `len()` unchanged (`bool_output = true`).
- **`pq-store-roundtrip-and-corrupt-rejected`:** save trained `QuantizedIndex` to `storage.Store` and reload -> identical codes and top-5 neighbors (`bool_output = true`); flipping 1 byte in `encode_bytes()` fails `110415` (`corrupt`).
- **`pq-zero-value-and-canceled-ctx-rejected`:** zero-value `QuantizedIndex{}` fails `110402` (`invalid_input`) and canceled `bctx.Context` on `train`/`nearest` fails `int_output = 110416` (`canceled`).
- **`quantize-rabitq-train-recall-and-exact-rerank`:** `RabitqIndex` rejects untrained `add` (`int_output = 110404`) and `rerank_k < k` (`int_secondary = 110414`), achieves `recall@10 >= 0.90` against `FlatIndex` with exact top-M reranking (`bool_output = true`), and enforces Roaring filters and removal (`bool_secondary = true`).
- **`quantize-rabitq-srbq-store-roundtrip-and-corrupt-rejected`:** `RabitqIndex` `SRBQ` `save_to_store`/`load_rabitq_from_store` reproduces bit-exact neighbors (`bool_output = true`), rejects rotation seed mismatch (`int_output = 110415`), and rejects CRC32C bit-flip corruption (`110415`, `corrupt`).

### `search-core` (10 cases)

- **`core-evaluate-at-k-exact-recall-precision`:** `evaluate_at_k([10, 20, 30, 40], [20, 50], 4)` yields `hit_count = 1` (`int_output`), distinct `recall@4 = 0.5000` and `precision@4 = 0.2500` (`text_output = "0.5000,0.2500"`, `bool_output = true`), and duplicate IDs fail `int_secondary = 110005`.
- **`core-fuse-rrf-rank-symmetry-and-tie-break`:** RRF fusion (`rrf_k = 60`, equal weights `1.0`) boosts doc appearing in both modalities to rank 1 (`items = ["2", "1", "3"]`), is score-symmetric under modality swap (`bool_output = true`), and breaks tied scores by `TieBreakPolicy` (`bool_secondary = true`).
- **`core-fuse-weighted-linear-min-max-and-none-norm`:** `.weighted_linear` with `.min_max` normalizes lexical scores and inverted vector distances to `[0, 1]` and ranks by explicit `(lexical_weight, vector_weight)` (`items = ["1", "2"]`, `bool_output = true`); `.none_norm` matches exact linear formula (`bool_secondary = true`).
- **`core-fuse-invalid-inputs-rejected`:** `.unset` `FusionConfig` fails `110001` (`invalid_input`), duplicate ID in input fails `int_output = 110005`, `NaN` score fails `int_secondary = 110008`, and `k <= 0` fails `int_tertiary = 110007`.
- **`core-hybrid-add-search-and-tag-filter`:** `HybridIndex` (`.hnsw_ann` backend) indexes 4 tagged documents; tag-filtered hybrid search (`.exact_tag`) returns only matching tagged docs ranked by fused lexical + vector relevance (`items = ["1", "3"]`, `int_output = 2`, `bool_output = true`).
- **`core-hybrid-cross-index-add-rollback-atomic`:** two-phase staging rejects wrong-dim `add` (`110307`) AND rejects a late vector budget-exhaustion `upsert` on existing `id = 1` (`int_secondary = 110310`) with **zero** mutation to full-text postings, tags, `revision` (`int_output = 1`), old BM25 score (`bool_output = true`), or old embedding (`bool_secondary = true`).
- **`core-hybrid-upsert-and-remove-consistent`:** `upsert` updates both body and embedding cleanly; `remove` removes from both sub-indexes and `compact(&ctx)` reclaims tombstones (`int_output = 1`, `bool_output = false`, `bool_secondary = true`).
- **`core-hybrid-transactional-store-save-load`:** `save_to_store` persists one atomic `SHYB` envelope under one key in one `storage.Transaction`; `load_from_store` restores identical hybrid top-k ranking (`items = ["1", "2"]`, `bool_output = true`), and tampering 1 byte in `encode_bytes()` fails `int_secondary = 110010` (`corrupt`, `bool_secondary = true`).
- **`core-hybrid-close-rejects-subsequent-ops`:** closing one `clone_handle()` clone closes the shared state so subsequent `add`/`search` on BOTH original and clone fail `110003` (`closed`) while repeated `close()`/`destroy()` remain idempotent (`bool_output = true`).
- **`core-hybrid-zero-value-and-canceled-ctx-rejected`:** zero-value `HybridIndex{}` fails `110002` (`invalid_input`) and canceled `bctx.Context` fails `int_output = 110011` (`canceled`).
