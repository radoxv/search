# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Do not disclose vulnerabilities in public issues, discussions, or pull requests.
Use one of these private channels:

1. [GitHub Private Vulnerability Reporting](https://github.com/radoxv/search/security/advisories/new).
2. Email `275622300+rad-ox@users.noreply.github.com` with `[SECURITY] search` in the subject.

Include the affected version, OS and architecture, V version (`v version`),
a minimal reproduction, and the impact and conditions needed to trigger it.
Sanitize indexed documents, vector payloads, and logs before sharing.

## Security Model and Verification

- **Minimal acyclic dependencies.** All 5 modules depend exclusively on
  `radoxv/codec`, `radoxv/kernels`, `radoxv/storage` (plus their transitive
  lower layers `radoxv/base`, `radoxv/memory`, `radoxv/collections`,
  `radoxv/tasks`) and audited V 0.5.3 `vlib`, enforced by
  `python3 tools/check_imports.py`.
- **Fail-closed defaults and anti-DoS bounds.** Zero values (`Struct{}`,
  `.unset`), invalid UTF-8, combining-mark runs past `max_combining_run`,
  oversized queries (`max_query_nodes`/`max_query_depth`), non-finite vectors,
  untrained PQ indexes, analyzer fingerprint mismatches, corrupt CRC32C
  snapshots, and memory budget breaches (`base.resources.Budget`) fail closed
  without mutating observable state.
- **Integrity vs cryptographic authentication.** Castagnoli CRC32C in `SFTS`,
  `SVFL`, `SHNS`, and `SPQX` binary payloads detects accidental corruption; it
  is **not** a cryptographic MAC against an active attacker.
- **Manual-memory and concurrency safety.** `make lsan` compiles and runs every
  module test suite and example under `-gc none` with ASan, LSan, and UBSan
  (`0` leaks), `make tsan` checks concurrent full-text, HNSW, and hybrid suites
  under GCC ThreadSanitizer (`0` data races), and `vlint` enforces the schema
  v2 policy in [`vlint.toml`](../vlint.toml).
- **Offline verification.** The Makefile exports
  `V_C_ERROR_BUG_REPORT_DISABLED=1` so V compiler checks do not send compile
  snippets externally. `make bridge-provenance` checks the vendored MIT DRIFT V
  bridge against `tools/drift/bridges/drift_v/PROVENANCE.sha256`.

See the [release checklist](../docs/release.md) and
[governance guide](../docs/governance.md) for repository controls.
