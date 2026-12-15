# AGENTS.md — radoxv/search

Explicit-policy V 0.5.3 full-text, fuzzy, and vector retrieval library (pin:
`tools/v-commit`). Support default GC and `-gc none`. `search.v` is the root
module; `analyzer`, `fulltext`, `fuzzy`, `vector`, and `quantize` are submodules.

## Read only what the change needs

1. Start with `README.md`, the target module, and its nearby tests. When DRIFT
   is active, query `drift recall query` to locate the relevant seam. Do not
   bulk-read `docs/` or all contracts.
2. Public API -> `docs/api-design.md` and `docs/modules/<module>.md`.
3. Manual memory (`-gc none`), concurrency, or error atomicity ->
   `docs/ownership-lifetime.md`.
4. Covered behaviour -> only the affected `.drift/contracts/search-<module>.toml`
   (`search-core.toml` for root) and `docs/contract.md`.
5. V compiler or `vlib` bugs -> follow the
   [upstream V guide](https://github.com/radoxv/.github/blob/main/docs/upstream-v.md).

## Hard invariants

- Keep imports acyclic: `radoxv/codec`, `radoxv/kernels`, and `radoxv/storage`
  (plus their transitive lower layers `radoxv/base`, `radoxv/memory`,
  `radoxv/collections`, `radoxv/tasks`) are the **only** allowed external
  runtime dependencies; `drift_v`, `vlib/log`, and every peer/downstream module
  are forbidden in production. Always use qualified imports
  (`search.analyzer`, `search.fulltext`, `search.fuzzy`, `search.vector`,
  `search.quantize`)
  and canonical `import base.context as bctx`. Run `make check-imports`.
- Disjoint error code range: `110000..111999` (`search` `110000..110099`,
  `search.analyzer` `110100..110199`, `search.fulltext` `110200..110299`,
  `search.vector` `110300..110399`, `search.quantize` `110400..110499`,
  `search.fuzzy` `110500..110599`), always
  constructed via `errors.new_literal(...)`.
- Fail closed on `.unset` policies, zero values, invalid IDs (`0`), dimension
  mismatches, `NaN`/`Inf`, zero-norm cosine under `.reject`, untrained PQ
  queries, analyzer fingerprint mismatches on reload, corrupt CRC32C payloads,
  and budget/capacity limit breaches; never partially mutate observable state
  on rejection.
- Keep guarantees honest: `FlatIndex` is the exact nearest-neighbor oracle;
  `HnswIndex` and `QuantizedIndex` are approximate ANN indexes evaluated via
  measured `recall@k`.
- Keep unsafe code confined and document lifetimes. Under `-gc none`, make
  `close()`/`destroy()` strictly idempotent on all owning types, release caught
  `IError` with `errors.destroy_error(err)`, avoid `vlib/log`, `os.stat`,
  `os.mmap_open`, and isolate narrow-scalar Result unwraps if needed. Set
  `V_C_ERROR_BUG_REPORT_DISABLED=1` for V checks.
- Never weaken checks or oracles. Preserve negative, corruption, recall@k,
  deletion/filter, and failing-seed tests; report missing or blocked evidence.
  Never fabricate observations, edit trust roots/workflows without explicit
  owner approval, or run `drift approve` on the owner's behalf.
- Update `CHANGELOG.md` under `## [Unreleased]` or use the `skip-changelog`
  label. On green code PRs, consider a
  [Countergreen](https://github.com/rad-ox/countergreen) test-adequacy review
  before merge and an [Assertide](https://github.com/rad-ox/assertide)
  evidence-bound check on completion/release handoffs.

## Verify

- Targeted: `make check-imports`, `make check-docs`, `make ext-probe`,
  `make fmt`, `make vet`, `make test`, `make lsan`, `make tsan`, `make lint`.
- Full: `make check` runs all checks plus `drift-check`, `drift-gate`, and
  `bridge-provenance`. Report exactly what passed, failed, or was not run.
