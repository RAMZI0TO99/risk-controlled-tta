# v0.3.2 corrective maintenance release

This patch preserves the immutable v0.3.1 release and repairs its clean-room
package omission. The v0.3.1 ZIP copied only lock-listed provenance files under
`src/rctta`, which omitted package metadata and runtime modules. The v0.3.2
builder ships every regular source module and keeps the v0.3.1 lock and held-out
evidence unchanged.

## Package

- Source evidence tag: `v0.3.0`
- Source commit: `2dddf41d20ced541d51cd912c39167768a087453`
- Tag commit: `9faf20cdca6d721fc11ee9dc60e20cb6f1d2dd1a`
- Preserved maintenance lock SHA-256: `2b742ac0e3573ecbf84ef8990ceccdc1a6eb21356ed708cae36e8850a4531f2f`
- Receipt-generating commit: `6df9c3087a70dbedbffcd1a9c72b484ef09861b7`
- Asset: `v0.3.2_heldout_cifar100_maintenance_2026-12-26.zip`
- Asset size: `643232891` bytes
- Asset SHA-256: `9f43b1cede297b75f47ff2f295e4ba4f3cfa3a7dfad65c9ce6489fe363b1dbfa`
- Package manifest SHA-256: `59b170f91fff951a6d98e43b363ace0d463682d125808cf3b14cdff342815f04`
- Manifest files and ZIP entries: `283` and `284`

## Verification

- Extracted-package tests: `6 passed`
- Ruff: pass
- `uv lock --check`: pass
- Held-out receipt audit: `80/80` receipts, `48` paired intervals, `8/8` checks,
  `0` errors
- OOD safety: zero updates, admissions, and cache occupancy
- Line-ending policy: pass. Source/documentation/TOML/workflow files are LF and
  configuration YAML/JSON files are CRLF
- Git LFS: `git lfs fsck OK`

This is a packaging and reproducibility correction. It does not claim new model
inference or changed metrics.

## Live Phase 2 audit

The public asset was downloaded again from GitHub and replayed from fresh
bytes. The live asset metadata, manifest, complete source package, line-ending
policy, CIFAR-100 hash, six extracted-package tests, Ruff, `uv lock --check`,
held-out receipt audit, OOD safety, and Git LFS checks all passed. The complete
report is [`PHASE2_LIVE_AUDIT_v0.3.2.md`](https://github.com/RAMZI0TO99/risk-controlled-tta/blob/codex/v0.3.2-maintenance/PHASE2_LIVE_AUDIT_v0.3.2.md).
