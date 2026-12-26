# v0.3.1 live Phase 2 audit

Status: **PASS with an environment note**

The public v0.3.1 release was downloaded from GitHub and audited from the
downloaded bytes. The v0.3.0 tag and its release remain unchanged.

## Release identity

- Repository: `RAMZI0TO99/risk-controlled-tta`
- Release: [v0.3.1](https://github.com/RAMZI0TO99/risk-controlled-tta/releases/tag/v0.3.1)
- Published: `2026-12-26T18:37:41Z`
- Draft: `false`
- Pre-release: `false`
- Tag commit: `458c468e8d01c3d287fad7823b58adb864a422a9`
- Parent source tag commit: `2dddf41d20ced541d51cd912c39167768a087453`
- Asset: `v0.3.1_heldout_cifar100_maintenance_2026-12-26.zip`
- Asset size: `643216817` bytes
- Asset SHA-256: `738442f55c9ec35af4781c1720db663a9700b4d50b5c8d33501df93af91fc79c`
- Package manifest SHA-256: `bef0e8ea6ef26d0db16e814e14e46bf6171c92ebeb4c6076c1fbd6c266d7664c`
- Manifest files and ZIP entries: `274` and `275`

The downloaded asset is stored locally at
`.cache/phase2_live_v0.3.1_20261226/v0.3.1_heldout_cifar100_maintenance_2026-12-26.zip`.
The clean-room extraction is under
`.cache/phase2_live_v0.3.1_20261226/unpacked_live/`.

## Checks

- GitHub asset metadata: **PASS**. The public size and digest match the local
  build and the downloaded file.
- Package manifest self-hash and entry replay: **PASS**. All 274 manifest files
  and the 275 ZIP entries match their recorded bytes and hashes.
- Held-out receipt audit: **PASS**. `80/80` receipts, `48` paired intervals,
  `8/8` checks, and `0` errors.
- OOD safety: **PASS**. Every OOD row has zero updates, admissions, and cache
  occupancy. Prototype drift remains within the locked bound.
- CIFAR-100 artifact: **PASS**. The external archive was materialized in the
  clean-room directory and matched SHA-256
  `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`.
- Protocol tests: **PASS**. `5 passed` for `tests/test_v03_protocol.py`.
- Ruff: **PASS** against the extracted package.
- `uv lock --check`: **PASS** in the extracted package.
- Git LFS integrity: **PASS** with `git lfs fsck` in the source checkout.
- Manifest-listed line endings: **PASS**. Source, documentation, TOML, and
  workflow text is LF. Configuration YAML and JSON under `configs/` is CRLF.
- Source drift review: **PASS**. No unexpected byte-normalized differences
  were found against the v0.3.0 tag. The two documented maintenance changes
  point the audit and protocol test at the v0.3.1 lock.

## Evidence boundary

The package retains the 80 receipts and 48 paired intervals generated at
commit `6df9c3087a70dbedbffcd1a9c72b484ef09861b7`. The maintenance cycle
restamped lock and code provenance after the line-ending repair. It did not
rerun model inference, change target labels, alter stream orders, or recompute
metrics. The release is a reproducibility and packaging maintenance release.

The protocol tests and Ruff replay used the existing verified project Python
environment. A fresh dependency installation was not completed because the
locked environment includes a multi-gigabyte Torch download. The public asset,
manifest, held-out audit, external artifact hash, tests, lint, and lockfile
checks were independently replayed from the downloaded package.

