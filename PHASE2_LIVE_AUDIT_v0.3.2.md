# v0.3.2 live Phase 2 audit

Status: **PASS with an environment note**

The public v0.3.2 release was downloaded from GitHub into a new cache and
replayed from the downloaded bytes. The immutable v0.3.1 release and tag were
not modified.

## Release identity

- Repository: `RAMZI0TO99/risk-controlled-tta`
- Release: <https://github.com/RAMZI0TO99/risk-controlled-tta/releases/tag/v0.3.2>
- Published: `2026-12-26T21:57:55Z`
- Draft: `false`
- Pre-release: `false`
- Annotated tag object: `28d5f2affa042355645d1d81ee7061f4217466fe`
- Tag commit: `9faf20cdca6d721fc11ee9dc60e20cb6f1d2dd1a`
- Source evidence tag commit: `2dddf41d20ced541d51cd912c39167768a087453`
- Asset: `v0.3.2_heldout_cifar100_maintenance_2026-12-26.zip`
- Asset size: `643232891` bytes
- Asset SHA-256: `9f43b1cede297b75f47ff2f295e4ba4f3cfa3a7dfad65c9ce6489fe363b1dbfa`
- Package manifest SHA-256: `59b170f91fff951a6d98e43b363ace0d463682d125808cf3b14cdff342815f04`
- Manifest files and ZIP entries: `283` and `284`
- Fresh download: `.cache/phase2_live_v0.3.2_20261226_2205/v0.3.2_heldout_cifar100_maintenance_2026-12-26.zip`

## Checks

- GitHub asset metadata and fresh byte hash: **PASS**
- Package manifest self-hash and entry replay: **PASS**. All `283` manifest
  files and `284` ZIP entries match their recorded bytes and hashes.
- Source package completeness: **PASS**. `src/rctta/__init__.py`, `protocol.py`,
  `splits.py`, `tta_vlm_adapter.py`, and every other regular source module are
  present.
- Line-ending policy: **PASS**. Source, documentation, TOML, and workflow text
  is LF. Configuration YAML and JSON under `configs/` is CRLF.
- CIFAR-100 artifact: **PASS**. SHA-256
  `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`.
- Extracted-package tests: **PASS**. `6 passed`.
- Ruff: **PASS**.
- `uv lock --check`: **PASS**.
- Held-out receipt audit: **PASS**. `80/80` receipts, `48` paired intervals,
  `8/8` checks, and `0` errors.
- OOD safety: **PASS**. Every OOD row has zero updates, admissions, and cache
  occupancy, with bounded prototype drift.
- Git LFS integrity: **PASS**. `git lfs fsck OK`.

## Correction and evidence boundary

The fresh v0.3.1 replay identified a clean-room packaging omission. Its ZIP
copied only lock-listed provenance files under `src/rctta`, omitting package
metadata and runtime modules. v0.3.2 adds the complete source package without
changing the v0.3.1 lock or receipts.

The receipts retain generating commit
`6df9c3087a70dbedbffcd1a9c72b484ef09861b7`. No model inference, target labels,
stream orders, pools, metrics, or confidence intervals were rerun. This is a
packaging and reproducibility correction.

The replay used the existing verified Python environment. A fresh dependency
installation was not completed because the locked environment includes a
multi-gigabyte Torch download. The public asset, manifest, line-ending policy,
external artifact hash, tests, lint, lockfile, held-out audit, and LFS checks
were independently replayed from the fresh download.