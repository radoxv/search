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

## Case Definitions

Individual case scenarios, inputs, and expected observations live exclusively in
`.drift/contracts/*.toml` and are verified via `make drift-check` and
`make drift-gate`. They are intentionally not duplicated in Markdown to avoid drift.
