# Architecture and Acyclic Import DAG — `radoxv/search`

`radoxv/search` sits in **Phase 06 (Specialist / Vertical)** of the V6
industrial ecosystem DAG. It implements the two retrieval surfaces assigned in
the V6 architecture registry — **`search`** (full-text inverted index,
tokenization, Roaring bitmap postings/filters, boolean/phrase queries, BM25
ranking, snapshots) and **`vectorsearch`** (exact nearest-neighbor reference
oracle, explicit metrics, HNSW ANN, Product Quantization, filtered search,
tombstone deletions, recall@k) — plus unified hybrid fusion (`HybridIndex`).

All production modules progressively dogfood the published lower-layer V6 stack
(`radoxv/codec`, `radoxv/kernels`, `radoxv/storage`, plus transitive
`radoxv/base`, `radoxv/memory`, `radoxv/collections`, `radoxv/tasks`) with zero
external C search/ANN libraries and a strictly acyclic import DAG.

## 1. Repository Layout & Surface Mapping

Root-level V module layout (`v.mod` with `name: 'search'` at repository root
alongside `search.v` and four submodule directories) guarantees identical
import paths (`import search`, `import search.analyzer`,
`import search.fulltext`, `import search.vector`, `import search.quantize`)
inside the repository and from external `VMODULES` consumers (verified by
`make ext-probe`). Every submodule directory name is checked against V's
standard `vlib` top-level namespace (`build-submodule-vlib-conflict`).

```text
search.v                        # Layer 2: root module `search` (version, evaluate_at_k, fuse, HybridIndex)
analyzer/                       # Layer 0: `search.analyzer` (versioned Unicode Analyzer, fingerprint_for, TokenStream)
fulltext/                       # Layer 1: `search.fulltext` (V6 `search`: Index, Query, Ranker, Snapshot, SFTS v1/v2, ShadowBuilder)
fuzzy/                          # Layer 1: `search.fuzzy` (exact top-k dynamic-threshold scan over bytes/codepoints/graphemes)
vector/                         # Layer 0: `search.vector` (V6 `vectorsearch`: Metric, FlatIndex, HnswIndex, recall@k)
quantize/                       # Layer 1: `search.quantize` (V6 `vectorsearch`: PQ QuantizedIndex, k-means++, ADC)
docs/
  architecture.md               # This document
  api-design.md                 # Design Standard 0.2 rules and API review checklist
  ownership-lifetime.md         # GC default & -gc none ownership, concurrency, budgets, error atomicity
  laws.md                       # Mathematical laws and independent oracles per module
  contract.md                   # DRIFT 0.3 assurance boundary and 69-case scenario registry
  testing.md                    # Verification gates (unit, laws, recall@k, LSan, TSan, vlint, DRIFT)
  governance.md                 # Owner-controlled DRIFT governance activation
  evidence.md                   # Evidence capture and reproducibility
  release.md                    # Release and packaging checklist
  modules/                      # Per-module public API & invariant specs (6 files)
.drift/
  config.toml                   # Area configuration (owner approval required)
  profiles/search-api@1.toml    # Typed domain profile
  contracts/search-*.toml       # 6 behavioural contracts (69 cases total)
vlint.toml                      # Fail-closed schema v2 policy (gc_none = true, v_version = "0.5.3")
examples/basic/                 # Compilable runnable tour across all 5 modules
tools/                          # Dev-only scripts, tools/v-commit, and tools/drift/ (bridge, tests, runners)
```

## 2. Strictly Acyclic DAG (External & Internal)

Production runtime imports flow strictly downward and are audited by an
explicit per-module allow-list, bare-submodule rejection, and forbidden-prefix
list (`drift_v`, `log`, `flow`, `query`, `check`, `bench`, `wire`, `security`,
`syncdata`, `state`, `ai`, `tensor`, `compute`, `observe`, `inspect`,
`embedded`, `geometry`, `linalg`, `observations`, `quantum`, `robotics`,
`science`, `simulation`, `iot`, `app`, `energy`) in
`python3 tools/check_imports.py`:

```text
radoxv/search (Phase 06 — Specialist / Vertical):
  Layer 2:  search           ──► search.analyzer, search.fulltext, search.vector, search.quantize,
                                 base.{errors,context,resources}, codec, collections.{bitset,hash,tree},
                                 kernels.{random}, storage.{pages}, vlib:{math,sync,sync.stdatomic}
  Layer 1:  search.fulltext  ──► search.analyzer, base.{errors,context,resources}, codec.{text},
                                 collections.{bitset,hash,text,tree}, kernels.{bits,bytes}, memory,
                                 storage.{pages}, vlib:{math,sync,sync.stdatomic}
            search.quantize  ──► search.vector, base.{errors,context,resources}, codec,
                                 collections.{bitset,hash,tree}, kernels.{bits,bytes,numeric,random},
                                 memory, storage.{pages}, vlib:{math,sync,sync.stdatomic}
  Layer 0:  search.analyzer  ──► base.errors, codec.{text}, collections.{hash,text},
                                 kernels.{bits,bytes}, memory
            search.vector    ──► base.{errors,context,resources}, codec,
                                 collections.{bitset,hash,tree}, kernels.{bits,bytes,numeric,random},
                                 memory, storage.{pages}, vlib:{math,math.bits,sync,sync.stdatomic}

Allowed external runtime dependencies (zero cycles):
  radoxv/storage     (v0.1.2) ──► base, memory, kernels, collections, codec, tasks
  radoxv/codec       (v0.1.1) ──► base, memory, kernels
  radoxv/kernels     (v0.2.1) ──► base, memory
  radoxv/collections (v0.1.1) ──► base, memory
  radoxv/tasks       (v0.1.1) ──► base, memory, collections
  radoxv/memory      (v0.1.1) ──► base
  radoxv/base        (v0.2.3) ──► vlib only
```

### Runtime vs Dev Import Separation

| Relation kind | Modules / artifacts | Enters runtime DAG? |
| --- | --- | --- |
| `runtime_import` | Edges shown above (`search.*`, `codec*`, `kernels*`, `storage*`, `base.*`, `memory`, `collections*`, audited `vlib`) | Yes |
| `test_import` | `*_test.v` and `*_laws_test.v` files across root and all 4 submodules | No (test build only) |
| `tool` | `tools/*.py`, `vlint`, `drift`, `tools/drift/bridges/drift_v` | No |
| `concept` | V6 Atlas conceptual links (`search -> SQLite FTS provider`, `vectorsearch -> FAISS provider`, `ai -> search`) | No |

## 3. Disjoint Local Error Code Ranges (`110000..111999`)

Allocated from the V6 global error registry (`error_ranges.json` assigns
`110000..111999` exclusively to `radoxv/search`). Every error is constructed
with `base.errors.new_literal(code, category, ...)` for zero-leak `-gc none`
safety:

| Module | Range | Spec |
| --- | --- | --- |
| `search` (root) | `110000..110099` | [docs/modules/search.md](modules/search.md) |
| `search.analyzer` | `110100..110199` | [docs/modules/analyzer.md](modules/analyzer.md) |
| `search.fulltext` | `110200..110299` | [docs/modules/fulltext.md](modules/fulltext.md) |
| `search.vector` | `110300..110399` | [docs/modules/vector.md](modules/vector.md) |
| `search.quantize` | `110400..110499` | [docs/modules/quantize.md](modules/quantize.md) |
| `search.fuzzy` | `110500..110599` | [docs/modules/fuzzy.md](modules/fuzzy.md) |
| Reserved | `110600..111999` | Future `search.*` extensions |

## 4. Key Architectural Decisions

### A. Versioned Analyzer Identity (`AnalyzerConfig.fingerprint()`)
Full-text inverted indexes depend critically on tokenization, Unicode
normalization, case folding, bounds, and stopwords. `search.analyzer` computes
a canonical order-independent SipHash-2-4 `fingerprint() u64` over the semantic
analyzer specification (independent of runtime `stopword_seed`). Serialized
`SFTS` full-text payloads embed this fingerprint and fail closed with
`err_analyzer_mismatch` (`110211`) if reopened with an incompatible analyzer.

### B. Progressive Dogfooding (Zero Duplication of Lower Layers)
1. **Unicode 16.0.0 / 18.0.0 (`codec.text`):** normalization (`.nfc`, `.nfd`, `.nfkc`,
   `.nfkd`), profile table hashes (`table_hash()`), grapheme segmentation, strict UTF-8 validation, and BCP 47 locale checking for Turkic
   folding delegate directly to `codec.text`.
2. **Roaring Bitmaps & Priority Queues (`collections.bitset`, `collections.tree`):**
   posting doc-ID sets, live-document sets, tag/facet sets, tombstone sets, and
   filtered vector allow-lists reuse `collections.bitset.Bitmap` directly.
   Top-k ranking and HNSW candidate/result queues reuse `collections.tree.Heap`.
3. **Deterministic Numerical Kernels & PRNG (`kernels`, `kernels.numeric`, `kernels.random`):**
   vector distances delegate to `kernels.dot_f64`, `kernels.numeric.dot_compensated`,
   and `kernels.numeric.norm_l2` with explicit `kernels.FpMode`; HNSW layer
   sampling and PQ k-means++ training use explicit `kernels.random.Rng` (zero
   global RNG state).
4. **Memory Budgets (`base.resources.Budget`):** every index enforces explicit
   `memory_budget_bytes` ceilings via `base.resources.Budget` leases so memory
   exhaustion fails closed atomically with `err_limit_exceeded`.
5. **CRC32C Framing & Atomic Persistence (`codec`, `storage.Store`):** binary
   snapshots (`SFTS`, `SVFL`, `SHNS`, `SPQX`, `SHYB`) reuse
   `codec.encode_frame_into`/`codec.decode_frame` requiring
   `codec.ChecksumPolicy.crc32c` over canonical little-endian payloads, and
   `HybridIndex.save_to_store`/`load_from_store` persist and reload a single
   atomic `SHYB` envelope under one key inside a single `storage.Transaction`.

### C. HNSW Physical Slots, Routing Bridges, and Filtering
Graph nodes, edges, `entry_point_slot`, and the Roaring tombstone bitmap in
`HnswIndex` are keyed strictly by **physical slot index** (`0..max_slots - 1`),
while a separate `id_to_slot` map tracks each live `VectorId -> physical slot`.
Deleting a vector tombstones its physical slot and removes its ID from
`id_to_slot` while keeping its graph edges intact as routing bridges so
multi-hop reachability does not fracture and subsequent `add(same_id, ...)` or
`upsert(same_id, ...)` allocates a clean live slot without colliding with old
tombstones. Search skips tombstoned slots and non-matching filtered IDs when
populating the result heap while still traversing through them. Explicit
`compact(ctx)` (also exposed on `HybridIndex`) rebuilds the graph from live
vectors only and reclaims tombstoned physical slots and memory leases.

### D. Honest Scope Boundaries
- Pure-V embedded library with zero external C search engines (`libsqlite3`,
  `faiss`, `icu`). Optional external FFI adapters belong in separate provider
  packages per Design Standard 0.2 Section 08.
- `search.analyzer` implements pinned Unicode 16.0.0 (frozen legacy) and
  Unicode 18.0.0 normalization plus explicit ASCII/Turkic case folding;
  dictionary-based CJK/Thai word segmentation and language-specific
  stemming/lemmatization remain out of scope.
- `HnswIndex` and `QuantizedIndex` are approximate nearest-neighbor structures:
  their quality is characterized by measured `recall@k` against the exact
  `FlatIndex` oracle under seeded workloads, never promised as exact `1.0`.
