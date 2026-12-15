# Verification Strategy — `radoxv/search`

Verification separates native tests, deterministic recall@k & oracle law tests,
corruption and budget-exhaustion fault tests, Linux `-gc none` ASan/LSan/UBSan
checks, ThreadSanitizer concurrency checks, static policy linting (`vlint`),
documentation and import audits, external consumer probes, Windows cross-check,
and owner-controlled DRIFT gates.

## Verification Gates

| Command | Scope | Pass criterion |
| --- | --- | --- |
| `make check-imports` (`python3 tools/check_imports.py`) | All production `.v` files across root, 4 submodules, and `examples/` | 0 import cycles, 0 bare submodule imports, 0 forbidden prefixes (`drift_v`, `log`, peer/downstream repos), strictly allow-listed Phase-06 DAG |
| `make check-docs` | Version parity, Markdown links, DRIFT contract/case counts, module doc coverage, and README Quick Start | Documentation checks pass and Quick Start compiles with `-W -gc none -check` |
| `make ext-probe` | External `VMODULES` consumer importing `search` and all 4 submodules + `vlib/log` shadow probe | Compiles and **executes** cleanly under both default GC and `-gc none` + ASan/LSan/UBSan (`0` leaks) |
| `make fmt` | Root `*.v`, 4 submodules, `examples/` | 0 formatting diffs (`v fmt -verify`) |
| `make vet` | Per-file `v vet` across **all** `.v` files including `*_test.v` | 0 diagnostics (empty stdout/stderr) |
| `make test` (`python3 tools/test.py`) | Every `*_test.v` + `examples/**/main.v` (GC default) | All unit, negative, boundary, corruption, recall@k, law, and example tests pass |
| `make lsan` | Every `*_test.v` and `examples/*/main.v` compiled under `-gc none` with GCC ASan/LSan/UBSan | **0 leaks** (`LSAN_OPTIONS=exitcode=23`), 0 ASan/UBSan/UAF/OOB findings |
| `make tsan` | `fulltext/fulltext_test.v`, `vector/vector_test.v`, `search_test.v` under `-gc none` with GCC ThreadSanitizer and `setarch -R` | 0 data races reported |
| `make lint` | Complete schema v2 policy in `vlint.toml` (`version = 2`, `gc_none = true`, `v_version = "0.5.3"`) | 0 errors and **0 warnings** |
| `make drift-check` | `.drift/` config, profile, and 5 module contracts | `drift check .drift` passes with 0 findings |
| `make drift-gate` | Local development DRIFT gate (`bridge-provenance` + `tools/drift/tests/` + contract mutants) | All 6 contracts `verified` and mutants `killed` (owner approval required before green release status) |
| `make bridge-provenance` | `tools/drift/bridges/drift_v/PROVENANCE.sha256` | All vendored bridge SHA-256 digests match |

## Test Categories Required per Module

Every module ships both focused unit/boundary/negative/corruption tests
(`<module>_test.v`) and mathematical law / seeded oracle tests
(`<module>_laws_test.v`):

1. **Boundary & negative inputs:** zero values (`Struct{}`), `.unset` policy
   enums, `DocId(0)` / `VectorId(0)`, invalid UTF-8, invalid BCP 47 locale,
   wrong vector dimensions, `NaN`/`Inf`, zero-norm cosine under `.reject` and
   `.max_distance`, untrained PQ calls, `ef_search < k`, `dim % subspaces != 0`,
   canceled/expired `base.context.Context`, and tight memory budgets.
2. **Corruption & version-mismatch rejection:** single-bit flips in `SFTS`,
   `SVFL`, `SHNS`, and `SPQX` binary headers, payloads, and CRC32C trailers;
   analyzer fingerprint mismatch (`err_analyzer_mismatch`) on reload.
3. **Independent reference oracles & recall@k:** plain brute-force document
   list oracle for boolean/phrase/BM25 full-text search; exact `FlatIndex`
   oracle measuring `recall@k` for `HnswIndex` (before/after tombstone
   deletions, after `compact()`, and with Roaring `allow_ids` filters) and
   `QuantizedIndex` (ADC search and reconstruction MSE).
4. **Concurrency (`make tsan`):** multi-threaded concurrent readers/writers on
   `fulltext.Index`, `vector.HnswIndex`, and `search.HybridIndex` via
   `clone_handle()`.
5. **Memory safety (`make lsan`):** 0 leaked bytes across both normal and
   error/rollback paths under `-gc none`.

## Claim Boundaries

- Fixed-seed recall@k and model tests are reproducible falsification checks on
  stated corpora and hyperparameters, not universal recall bounds over arbitrary
  adversarial distributions.
- Memory budget accounting tracks library-owned structures via
  `base.resources.Budget`, not OS RSS or cgroup limits.
- Ordinary CI is not the protected DRIFT release gate; see
  [docs/governance.md](governance.md) and [docs/evidence.md](evidence.md).
