# DRIFT Tooling Perimeter (`radoxv/search`)

- `cli-version` and `revision` pin the DRIFT 0.3 schema CLI baseline.
- `bridges/drift_v/` contains the vendored V test bridge verified by
  `bridges/drift_v/PROVENANCE.sha256` (`make bridge-provenance`).
- `tests/` contains qualified-import V DRIFT bridge suites exercising the 5
  behaviour contracts in `.drift/contracts/search-*.toml`.
- `run-drift.sh` executes local `pilot` or `release` runs after verifying the
  owner-pinned CLI digest (`tools/drift/cli.sha256`) and bridge provenance.
- `run-pr-tests.sh` is the candidate trusted-runner hook for protected CI.

Never self-approve `.drift/config.toml` or `.drift/contracts/*.toml`; owner
approval is sealed explicitly via `drift approve`.
