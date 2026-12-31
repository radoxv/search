# Ownership, Lifetime (`-gc none`), Concurrency, and Error Atomicity — `radoxv/search`

This document specifies memory ownership, resource budgets, snapshot isolation,
thread safety, and error atomicity for `radoxv/search` under both **V default
GC** and **`-gc none`** (verified with 0 leaks under GCC ASan/LSan/UBSan via
`make lsan` and 0 data races under GCC ThreadSanitizer via `make tsan`).

V does not provide static affine/move-only borrow checking or automatic RAII
destructors. `radoxv/search` enforces deterministic resource lifetimes through
single-owner types, ref-counted lock-protected handles for concurrent indexes
(`fulltext.Index`, `vector.HnswIndex`, `search.HybridIndex`), strictly
idempotent `close()`/`destroy()`, contiguous byte buffers avoiding per-string
allocations, explicit `base.resources.Budget` leases, and static-literal
`base.errors.new_literal(...)` errors.

---

## 1. Dual-Mode Ownership Matrix (GC Default & `-gc none`)

| Category | Public types | Cleanup under `-gc none` | Copy rule |
| --- | --- | --- | --- |
| **Value (0 heap)** | `DocId`, `VectorId`, `RemoveResult`, `TokenMeta`, `QueryLimits`, `Bm25Params`, `Ranker`, `SearchHit`, `SearchOptions`, `IndexStats`, `Metric`, `Neighbor`, `HnswSearchOptions`, `FlatStats`, `HnswStats`, `TrainReport`, `PqStats`, `EvalReport`, `FusionConfig`, `HybridHit`, `HybridSearchOptions`, `HybridStats`, all policy enums | None | Freely copyable |
| **Borrowed input struct** | `fulltext.Document`, `search.HybridDocument`, `*Config` structs containing borrowed slices (`AnalyzerConfig.stopwords`, `AnalyzerConfig.locale`) | Caller owns input slices/strings; constructors and mutators deep-copy or intern all retained data and **never** retain caller slices/strings | Do not destroy index-copied data through input struct |
| **Non-owning view (0 heap, borrowed)** | `TokenStream.term_bytes(i)`, `TokenStream.term_str(i)` (NUL-terminated inside packed buffer), `SearchResult.hits_view()`, `vector.SearchResult.neighbors_view()`, `HybridResult.hits_view()` | **Never free/destroy** | Valid strictly while owning `TokenStream` / `*Result` is alive and unmutated |
| **Single-owner heap value** | `analyzer.Analyzer`, `analyzer.TokenStream`, `fulltext.Query`, `fulltext.PreparedDoc`, `fulltext.SearchResult`, `fulltext.Snapshot`, `vector.FlatIndex`, `vector.PreparedVector`, `vector.SearchResult`, `quantize.QuantizedIndex`, `search.HybridResult`, returned `bitset.Bitmap` from `posting_bitmap`/`tag_bitmap`, returned `[]u8` from `encode_bytes` | Call `destroy()` (or `unsafe { raw.free() }` for `[]u8`) idempotently under `-gc none` | **Single owner only:** never destroy shallow struct copies |
| **Ref-counted concurrent handle** | `fulltext.Index`, `vector.HnswIndex`, `search.HybridIndex` | The `closed` flag, lock, and atomic `refs` live in shared heap state. `close()` marks the shared state closed for **all** clones (in-flight ops holding the lock finish cleanly first); `destroy()` releases only the calling handle and frees shared state when `refs == 0`. Never concurrently call `destroy()` on the exact same handle value being used by another thread — give each thread its own handle via `clone_handle()` | Use `clone_handle()` before sharing across threads; never destroy shallow struct copies |

---

## 2. Contiguous Storage & `-gc none` Discipline

1. **Zero per-token string allocations & NUL-terminated views:**
   `analyzer.TokenStream` packs each emitted token as `term_bytes || 0x00` into
   one contiguous `term_buf []u8` indexed by `TokenMeta{ term_offset, term_len }`.
   Freeing `TokenStream` frees exactly two buffers regardless of document
   length, and `term_str(i)` satisfies V's NUL-terminated `tos()` invariant.
2. **Contiguous vector, sample & code slabs:** `FlatIndex`, `HnswIndex`, and
   `QuantizedIndex` (including `QuantizedIndex.train(ctx, samples []f64)`) use
   flat contiguous `[]f64` and `[]u8` slabs rather than nested `[][]f64`
   arrays, eliminating per-vector heap fragmentation and outer-free leak traps.
3. **Value-struct `RemoveResult`:** all `remove()` methods return
   `!RemoveResult` rather than `!bool` to eliminate the V 0.5.3 `-gc none`
   narrow-scalar `memdup` leak (`vlang/v#33658`, empirically verified via LSan).
4. **Flat query node arena:** `fulltext.Query` stores boolean/phrase/tag AST
   nodes in a flat `nodes []QueryNode` array plus a single `text_buf []u8`,
   bounded at construction time by explicit `QueryLimits`.
5. **Independent `Snapshot` lifetime:** `fulltext.Snapshot` owns its own deep-copied
   postings and stats and remains safely usable after `Index.close()` or final
   `Index.destroy()`.
6. **Static-literal errors:** all error returns use `errors.new_literal(...)`.
   Callers catching errors under `-gc none` must still release the boxed
   `IError` via `errors.destroy_error(err)`.
7. **No `vlib/log`, `os.stat`, or `os.mmap_open`:** none of these V 0.5.3
   `-gc none` leak-prone standard calls appear anywhere in `radoxv/search`.

---

## 3. Memory Budget Accounting (`base.resources.Budget`)

Every index (`fulltext.Index`, `vector.FlatIndex`, `vector.HnswIndex`,
`quantize.QuantizedIndex`) enforces its caller-supplied `memory_budget_bytes`
using an internal `base.resources.Budget`:
- Estimated retained byte footprint (posting entries, contiguous vector/code
  slabs, graph adjacency lists, codebooks, and doc metadata) is checked and
  acquired **before** committing new state.
- If an `add`, `upsert`, `train`, or `decode_*` operation would exceed
  `memory_budget_bytes`, it fails closed with `err_limit_exceeded` and releases
  any tentative reservation without mutating live index state.
- `remove` in `fulltext.Index`, `vector.FlatIndex`, and `quantize.QuantizedIndex`
  releases reclaimed accounting; in `vector.HnswIndex`, `remove` marks a
  tombstone (retaining graph routing bridges) and `compact(ctx)` reclaims
  tombstoned memory leases cleanly.
- **Honest limit:** `base.resources.Budget` accounts for deterministic
  library-level retained structures; it does not enforce OS cgroup/RSS limits
  or account for transient caller stack/heap allocations outside the index.

---

## 4. Thread Safety & Concurrency Matrix

| Type | Concurrency contract | TSan verification |
| --- | --- | --- |
| `analyzer.Analyzer` | Immutable after construction; read-only `analyze`/`analyze_bytes`/`analyze_into` are safe across concurrent readers if not concurrently destroyed | Covered via concurrent `fulltext` / `search` suites |
| `fulltext.Index` (via `clone_handle()`) | Thread-safe (`&sync.Mutex` protecting postings, doc stats, tags, revision, and budget); returned `Snapshot` and `SearchResult` are independent single-owner values | `fulltext/fulltext_test.v` (`make tsan`) |
| `fulltext.Snapshot` | Immutable point-in-time snapshot; single-owner cleanup (`destroy()`) | `fulltext/fulltext_test.v` |
| `vector.FlatIndex` | Single-owner, externally synchronized (pure exact oracle / local index) | `vector/vector_test.v` |
| `vector.HnswIndex` (via `clone_handle()`) | Concurrent reads and exclusive writes (`&sync.RwMutex` protecting the graph, vectors, bitmaps, RNG, and budget); returned `SearchResult` is independent single-owner | `vector/vector_test.v` (`make tsan`) |
| `quantize.QuantizedIndex` | Single-owner, externally synchronized | `quantize/quantize_test.v` |
| `search.HybridIndex` (via `clone_handle()`) | Thread-safe (`&sync.Mutex` serializing cross-index atomic `add`/`upsert`/`remove`, filtered hybrid `search`, and transactional `save_to_store`) | `search_test.v` (`make tsan`) |

HNSW counts one cached `f64` norm per cosine slot in its retained index budget,
including tombstones. Graph traversals borrow private visited marks. Up to four
buffers, each at most `max_slots` marks, are cached separately from index
accounting; surplus buffers are freed when the traversal ends. Compaction
clears the old scratch cache.

---

## 5. Error Atomicity Guarantees

Every mutating operation validates preconditions, input UTF-8 / finiteness /
dimensions / zero-norm policies, capacity limits, memory budget, and context
state before publishing changes:

- **`analyzer.analyze_into`:** rejects undersized `dst` or `meta_dst` before
  writing any byte or `TokenMeta`.
- **`fulltext.Index.add` / `upsert` / `remove`:** duplicate `add`, invalid UTF-8,
  or limit/budget breach leaves doc count, term counts, Roaring posting bitmaps,
  `avg_doc_len`, and `revision` completely unchanged. Failed `upsert` preserves
  the previous document's terms, positions, tags, and length intact.
- **`vector.FlatIndex` & `vector.HnswIndex` (`add`, `upsert`, `remove`, `compact`):**
  invalid ID (`0`), duplicate live ID on `add`, dimension mismatch, `NaN`/`Inf`,
  zero-norm under `.reject`, or capacity/budget breach leaves live vectors,
  graph edges, and tombstones unchanged. Failed `compact` (e.g. canceled
  context) preserves the pre-compaction graph intact.
- **`quantize.QuantizedIndex` (`train`, `add`, `upsert`, `encode_into`, `reconstruct_into`):**
  invalid samples, insufficient sample count, or canceled context during `train`
  leaves `is_trained() == false` with zero partial codebook state. Failed
  `encode_into`/`reconstruct_into` leaves `dst` unmodified.
- **`search.HybridIndex` (`add`, `upsert`, `remove`, `save_to_store`):**
  cross-index `add` and `upsert` execute two-phase staging (`prepare_add` /
  `prepare_upsert` on **both** `fulltext` and `vector`, acquiring both budget
  leases and verifying all limits before calling `commit_prepared` on either).
  Any rejection — including late second-child capacity or memory-budget
  exhaustion during `upsert` — aborts both staged writes leaving previous body,
  positions, tags, BM25 scores, embedding, `revision`, and budget usage 100%
  unchanged. `save_to_store` writes one atomic `SHYB` envelope under one key
  inside a single `storage.Transaction`.
