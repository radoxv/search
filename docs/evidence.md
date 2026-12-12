# Evidence and Reproducibility — `radoxv/search`

`tools/drift/run-drift.sh` allocates a fresh `.drift-work/run.*` directory per
invocation after validating the CLI and vendored bridge
(`tools/drift/bridges/drift_v/PROVENANCE.sha256`). Resolved views, the mutant
plan, proof shards, native output, toolchain/commit metadata, and exit code
remain there on success or failure. Do not mix shards across invocations.

For authenticated DRIFT CLI installation, use upstream release verification
(signature/provenance and trust root), then write the verified **executable**
SHA-256 as one hexadecimal digest in `tools/drift/cli.sha256`. This digest is
platform-specific; a trusted multi-platform runner needs an owner-managed
per-platform policy. Never derive the trusted digest from an unverified
download.

`bash tools/drift/run-drift.sh pilot` uses the ordinary local gate.
`bash tools/drift/run-drift.sh release` requests the explicit upstream release
phase. Neither establishes trusted workflow provenance or independently
observed acceptance by itself. Required domain receipts must be configured and
provided through upstream interfaces; missing evidence is a blocker, not a
waiver.

Approval of `.drift/config.toml` and all 5 contracts in
`.drift/contracts/search-*.toml` (54 cases) is owner-controlled via
`drift approve`. Local proof runs execute via `make drift-gate` using
`tools/drift/bridges/drift_v/` (`make bridge-provenance`). Protected upstream
CI workflows and owner-authenticated CLI digests (`tools/drift/cli.sha256`)
remain governed by [docs/governance.md](governance.md).
