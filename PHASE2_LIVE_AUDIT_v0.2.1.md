# Live Phase 2 Audit Report

This report records the live Phase 2 verification of the complete `v0.2.1`
release for `RAMZI0TO99/risk-controlled-tta`.

## Release identity

- Release URL: <https://github.com/RAMZI0TO99/risk-controlled-tta/releases/tag/v0.2.1>
- Tag: `v0.2.1`
- Tag object: `584822b6d4a6fd287c3d705d310af395665a8da1`
- Release tag commit: `9e0395a69320f6f5cdbf700535648d5da49b240c`
- Audit-baseline `main` commit: `9e0395a69320f6f5cdbf700535648d5da49b240c`
- Release state: published, non-draft, non-prerelease

## Public asset verification

| Asset | Size | SHA-256 | State |
| --- | ---: | --- | --- |
| `final_results_v0.2.1_scale4_2026-12-26.zip` | `252677147` bytes | `87b54c07fc4079b671934a7c95d0ba4434ef58bd0647c4c975faf460702bef30` | uploaded |
| `maintenance_v0.2.1_audit_2026-12-26.zip` | `101584` bytes | `69f1eda3b219ea7c40501d11e25ace308ea7fbbef284a1197f122b7abb79d91c` | uploaded |

The full archive was downloaded from the public release and its local SHA-256
matched the GitHub asset digest exactly. Its package manifest also passed
byte-level verification.

- Manifest canonical SHA-256: `7f9b3de8f3600bc362bcaec45f03a4dd3af63e30c5fba605207f5aafcc168825`
- Manifest-listed files: `945`
- ZIP entries: `946`
- Manifest mismatches: `0`

## Clean-room replay

The archive was extracted into a clean directory and the locked auditors were
run against the extracted package. The release intentionally excludes two
separately locked external inputs. The replay supplied the exact host copies
by hard link after verifying their locked hashes.

| External input | Size | Locked SHA-256 |
| --- | ---: | --- |
| OpenCLIP model artifact | `598516980` bytes | `4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f` |
| CIFAR-10 raw archive | `170498071` bytes | `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` |

These inputs were not added to the release archive. The tracked repository
remained unchanged during the replay.

## Verification results

| Check | Result | Evidence |
| --- | --- | --- |
| `audit_receipts.py` | PASS | `12/12` checks, `0` findings, `320/320` development receipts |
| `run_final_dev_gate.py` | PASS | `12/12` checks, zero failures |
| `accept_heldout.py` | PASS | `80/80` held-out receipts, zero failures |
| `verify_release_integrity.py --verify-final-lock` | PASS | zero failures, development and held-out deep audits pass |
| Direct package tests | PASS | `39 passed` |
| Ruff | PASS | no findings |
| Git LFS integrity | PASS | `git lfs fsck` passed |
| Working tree | PASS | clean on `main` |

The deep integrity report recorded `320` development receipts, `80` held-out
receipts, `48` paired intervals, `20` clean gated receipts, and `120` OOD
receipts.

## Safety telemetry

- Gated OOD updates: `0`
- Gated OOD admissions: `0`
- OOD cache occupancy: `0`
- Maximum prototype drift: `0.01884982`
- Drift bound: `0.02000000`
- Gated rows meeting the prediction-change requirement: `150`

## Limitations

The audit reused the already-installed locked project environment. A fresh
`uv sync --frozen --group dev` was started but stopped while beginning a new
3.1 GB Torch download. Package tests, Ruff, and all fail-closed auditors passed
in the existing locked environment. This report therefore covers public asset
identity, manifest integrity, locked-input provenance, and clean-room package
replay. It does not claim an independent dependency installation.

This is maintenance documentation only. It does not change the final protocol
lock or regenerate the locked receipt matrices.
