# Project status

Updated 2026-12-26 (`v0.3.1` published and live-audited).

## v0.3 protocol cycle and v0.3.1 maintenance release

The v0.3.0 protocol and reproducibility cycle completed its held-out evidence
slice on `codex/v0.3.0-bootstrap`, followed by the v0.3.1 maintenance release
on `codex/v0.3.1-maintenance`. The first slice adds the relative-path bootstrap
contract in `configs/v0.3.0_protocol_lock.yaml` and the fail-closed external
input materializer in `scripts/bootstrap_clean_room.py`.

- The v0.3 lock canonical SHA-256 is
  `3c9e005ed7eb0bfeb9aaa10d8cb108b7036bfa53ecba5786d9b6f3477f5876cb`.
- The bootstrap verifies the pinned OpenCLIP model, CIFAR-10 archive, and
  materialized CIFAR-100 archive by size and SHA-256.
- Network download requires an explicit `--download` flag.
- Safe extraction rejects absolute paths, traversal, symlinks, and non-regular
  tar members.
- The bootstrap replay passes with all three external inputs. Prompt mappings,
  fixed split hashes, five stream seeds, and true Dirichlet alpha sensitivity
  are covered by tests. The bounded v0.3 matrix produced 160 receipts with
  zero gated OOD updates, and its 14-check receipt audit passed with zero
  errors.
- The original v0.3 held-out lock is `configs/v0.3.0_heldout_lock.yaml` with canonical
  SHA-256 `15f8cb48608d3f09b62b7d150600e928f7c1c9c4709027ed54b9eba08220f17c`.
  It binds the EuroSAT held-out split, CIFAR-100 archive, prompt mapping,
  evaluator code, five held-out seeds, and the four severity-5 corruption
  families.
- The committed held-out evaluator produced
  `results/heldout_matrix/heldout_v0.3.0_cifar100_6df9c3087a70` with 80
  receipts and 48 paired intervals from source commit
  `6df9c3087a70dbedbffcd1a9c72b484ef09861b7`. The v0.3 held-out audit passes
  all 8 checks with zero errors. Gated OOD updates, admissions, and cache
  occupancy are zero in every row, with maximum prototype drift `0.00376696`.
- The held-out commands, artifact digests, and limitations are recorded in
  `V0.3.0_HELDOUT.md`.
- The v0.3.1 maintenance lock is
  `configs/v0.3.1_heldout_lock.yaml` with canonical SHA-256
  `2b742ac0e3573ecbf84ef8990ceccdc1a6eb21356ed708cae36e8850a4531f2f`.
- The v0.3.1 release archive is
  `v0.3.1_heldout_cifar100_maintenance_2026-12-26.zip` with SHA-256
  `738442f55c9ec35af4781c1720db663a9700b4d50b5c8d33501df93af91fc79c` and
  size `643216817` bytes.
- The public asset replay passes its manifest check, held-out audit, five
  protocol tests, Ruff, `uv lock --check`, and Git LFS verification. The live
  Phase 2 report is `PHASE2_LIVE_AUDIT_v0.3.1.md`.
- The receipts and metrics are retained from the original generating commit
  `6df9c3087a70dbedbffcd1a9c72b484ef09861b7`. v0.3.1 is a packaging and
  provenance maintenance release, with no new model evaluation.
- The v0.2.1 tag, final protocol lock, and 400 receipt matrix remain frozen.

The procedure and current limitations are recorded in
`V0.3.0_BOOTSTRAP.md`.

## Next cycle after v0.3.1

The v0.3.1 package is the frozen reproducibility baseline. The next
engineering slice is defined in `V0.4.0_PLAN.md`. It proposes a bounded
CIFAR-100 known-domain development study with EuroSAT, Oxford-IIIT Pet, and
CIFAR-10 as explicit OOD controls. The new lock, split manifests, prompt
mapping, and source-only calibration contract must be audited before any
held-out run. No v0.4 result may modify the v0.3.1 receipt directories or
published asset.

## Current protocol state (`v0.2.0-final`)

Release `v0.2.0-final` completes all post-audit protocol, telemetry,
provenance, statistical, and licensing repairs and regenerates the full
development and held-out evidence matrices from a clean working tree
(`d027a3b70687c217f55a6db780fa92e8f6f0b576`, `git_dirty: false`):

- **Licensing & attribution**: MIT License added in `LICENSE` (`Copyright (c)
  2026 Ramzi Alashmali`), `pyproject.toml` bumped to `0.2.0` with `license =
  "MIT"` and explicit `pillow>=11.0`, and `src/rctta/tta_vlm_adapter.py`
  documented as a clean-room PyTorch implementation of TDA (Karmanov et al.,
  CVPR 2024; Sheng et al., NeurIPS 2025; `external/tta-vlm` unredistributed).
- **Telemetry & provenance repairs**: Emitted-only `prediction_change`
  telemetry (0 unemitted counterfactual events and 0 pre-first-update changes
  across 240 gated receipts), exact `0.0` drift and `0.0` change on zero-update
  streams, `adaptation.py` and `metrics.py` hashed in both locks' `code_files`,
  `git_dirty: false` and repo-relative `config_path` in receipt provenance,
  build-host working-copy/`.venv` paths confined strictly to the 3 raw CLI
  gate-runner invocation JSONs (`final_v0.2.0_scale4_dev_gate.json`,
  `heldout_v0.2.0_acceptance.json`, and historical `final_scale20_dev_gate.json`),
  with the two `receipt_audit.json` files using only relative Windows backslash
  paths and zero host paths across all 89 tracked files, all 400 individual
  `receipt.json` files, `v0.2.0_deep_integrity_audit.{json,md}`, and
  `v0.2.0_scale4_vs_scale20_comparison.{json,md}`, plus CIFAR-10 held-out OOD
  pool agreement (`compute_agreement: true`, mean agreement `0.8885`).
- **Statistical & validator hardening**: Davison-Hinkley finite-sample p-value
  floor in `summarize_stress.py`, paired hierarchical non-inferiority Holm
  p-values in `run_heldout.py` (`48` intervals across `16` families: `10`
  actively adapting families / 50 receipts with gated-minus-frozen mean
  differences `-0.00068` to `-0.00167` accuracy [all ten 95% CIs `< 0`],
  `+0.00090` to `+0.01502` ECE, and `+0.00027` to `+0.01011` Brier — within
  non-inferiority margins without claiming superiority over frozen CLIP — and
  `6` zero-update safe-rejection families / 30 receipts hitting the `1/20001`
  -> Holm `3/20001 = 0.00015` exceedance floor; Dirichlet OOD known metrics
  duplicate `clean`; fixed 13,500-item EuroSAT pool shared across 5 seed
  blocks; within-family `m = 3` Holm scope using an uncentered
  percentile-bootstrap exceedance floor), fail-closed locked gate scripts
  (`accept_heldout.py`, `audit_receipts.py`, `run_final_dev_gate.py`), and
  independent deep verification via `scripts/verify_release_integrity.py`.
- **Regenerated evidence**:
  - Development matrix: `results/stress_matrix/final_v0.2.0_scale4_dev` (320
    receipts, 120 paired intervals, `receipt_audit` 12/12 pass / 0 findings,
    `final_v0.2.0_scale4_dev_gate` 12/12 pass, JSON SHA-256
    `de9daddf11aac8bfb607114faad913f7802888096718fbe2772edd031d39683a`).
  - Scale-4 vs scale-20 comparison: `results/dev_matrix/v0.2.0_scale4_vs_scale20_comparison.md`
    (320 matched rows, 0 manifest mismatches, 0.0 TDA primary delta).
  - Held-out matrix: `results/heldout_matrix/heldout_ae50615446d3` (80 receipts,
    48 paired non-inferiority intervals, `heldout_v0.2.0_acceptance` 80/80 pass
    with 0 failures under the post-diagnostic `change_or_safe_rejection` repair).
  - Deep integrity audit: packaged pre-lock snapshot
    `results/dev_matrix/v0.2.0_deep_integrity_audit.json` (SHA-256
    `7b1db26dd737626fdb9f5a96404cb88bf3e344de0b9411ee4f99d87cb62d38f5`,
    `"verify_final_lock": false`, hashed inside `configs/final_protocol_lock.yaml`
    to avoid a circular self-digest) and post-lock verification
    (`scripts/verify_release_integrity.py --verify-final-lock` and `pytest`'s
    `test_full_release_deep_integrity_passes_when_results_present`,
    `"verify_final_lock": true`) both **pass** with 0 failures across all 30
    dev and 15 held-out unique OOD manifests (`45` unique manifests total,
    verified across `120` dev and `30` held-out OOD receipts), all 400
    receipts, and all 34 final-lock artifacts.
  - Safety invariants: 0 gated OOD updates, 0 OOD admissions, 0 OOD cache
    occupancy across all 400 receipts; max drift `0.018850` (dev) and `0.003796`
    (held-out). OOD inference routing (`0.00%` Pet dev, `3.54%` EuroSAT dev,
    `17.64%` EuroSAT held-out CIFAR-10) produces `0.00%` dev and `<= 0.030%`
    held-out OOD prediction changes without ever admitting an OOD update.
  - Final protocol lock (`configs/final_protocol_lock.yaml`, `version: 2`):
    canonical hash `899d39077e1411120a5357b2094114002a2733d373a06ff335c5b86d1ad0af90`,
    file SHA-256 `e6e6eb6a38a76eecc98c37a5ae27feb33ed2f7b71581a8735f28b8f0f3aea950`.
  - Release package & live GitHub release (`id 495931702`, published
    `2026-12-24T10:08:34Z`): annotated tag `v0.2.0-final`
    (`d34cf1e702c10557a33634eacf3bd337c8904407` -> commit
    `89ba93ccdb3a3b00c3f52ad2a9a54d4a3d3570bb`, `draft: false`,
    `prerelease: false`), archive
    `artifacts/final_results_v0.2.0_scale4_2026-12-23.zip` (`252,669,876` bytes,
    SHA-256 `bf879060c8116aa7e36a435a5567ddee8fcc27866baf19a8e6400b353ea92054`),
    `PACKAGE_MANIFEST.json` canonical SHA-256
    `3e17e8bd7380ae965107421ad6f0ac3d184d44362bc6227eedb5b055ae894d51` (`944`
    manifest files / `945` ZIP entries), public download HTTP `200`, and
    `git lfs fsck` OK. Branch `main` carries post-release documentation updates
    ahead of the frozen `v0.2.0-final` tag.
  - Local workspace cleanup (`2026-12-26`): reclaimed ~`101.30 GB` (`112.42 GB`
    -> `11.12 GB`) by removing temporary clean-room/audit sandboxes, `.cache/uv`,
    superseded `v0.1` encode caches, redundant unpacked `artifacts/final_results_*/`
    directories, debug/aborted/exploratory `results/` runs and logs, misplaced
    `data/oxford_iiit_pet/`, unused `data/raw/caltech101/`, and tool/bytecode
    caches while keeping `.venv`, `.cache/{open_clip, heldout_pool_encodes_v0.2.0,
    stress_pool_encodes_v0.2.0}`, `data/raw/{oxford_iiit_pet, cifar10, eurosat}`,
    both tracked Git LFS `.zip` archives, and all 34 canonical
    `final_protocol_lock.yaml` artifacts (post-cleanup `36 passed` pytest, Ruff
    clean, `verify_release_integrity --verify-final-lock` 0 failures, `git status`
    clean, `git lfs fsck` OK).
  - Unit tests & lint: **36 passing pytest tests** in the full repository /
    unpacked release package (**35 passed, 1 skipped** in a source-only
    checkout without `results/`), and Ruff clean.
- **Historical `v0.1.1-final` record**: Frozen tag
  `36584de2c1bd90bfc6fee1dd7646fb527509f254` and archive
  `artifacts/final_results_scale4_2026-12-23.zip` (`ecf6f0a3...`) remain
  unchanged with an erratum and are superseded by `v0.2.0-final`.

> [!NOTE] Historical / Superseded Record
> The sections below preserve the pre-`v0.2.0` (`v0.1.x` and pre-`v0.1.0`)
> status log for historical traceability.

## Historical protocol state (v0.1.x)

The remaining held-out acceptance and protocol repairs are implemented in the
working tree. The development lock now includes fixed split and OOD-selection
manifests, clean rows, immutable run directories, source-calibration feature
and threshold-artifact hashes, per-item stream identity, known/OOD action
telemetry, hierarchical paired intervals, Holm correction, and the
change-or-safe-rejection acceptance rule. `tests/` now contains 23 passing
tests, including manifest determinism, held-out-lock, and safe-rejection
checks.

The previous five-seed development stress run at
`results/stress_matrix/final_scale20_dev_v4` remains a completed scale-20
baseline. The current development configuration uses residual scale 4 after a
severity-5 source-calibrated sweep. The bounded scale-4 matrix is in
`results/dev_matrix/gated_repair_bounded` and keeps OOD updates and admissions
at zero with bounded drift. Its EuroSAT low-light accuracy, ECE, and Brier
changes remain within the held-out margins in the development sweep.

The runner now prepares seed-invariant pools through isolated worker processes
and fixed-order cache concatenation. This keeps the locked inputs unchanged
while avoiding the host memory ceiling during OpenCLIP encoding.

The full repaired scale-4 stress run completed 320 receipts in
`results/stress_matrix/final_scale4_repaired_protocol_v1`. Its paired interval
summary, receipt audit, and final development gate all pass. The comparison
against the locked scale-20 baseline is recorded in
`results/dev_matrix/scale4_vs_scale20_comparison.md` and its CSV/JSON siblings.

Scale 4 is now the selected final setting. The final protocol lock is
`configs/final_protocol_lock.yaml` with lock hash
`3a5247486a0c1706596ae44b1fe8f776c196313eeca899963d2c124996ada1be`. The
results package is available as
`artifacts/final_results_scale4_2026-12-23.zip`, with the unpacked directory
under `artifacts/final_results_scale4_2026-12-23`.

The prepared held-out lock is tied to the current development configuration
and remains fail-closed. The official CIFAR-10 Python archive is verified and
extracted under `data/raw/cifar10/cifar-10-batches-py`, with its archive hash
recorded in the held-out lock. The prior scale-4 run remains an immutable
diagnostic artifact with 30 no-change failures. The repaired evaluator
completed all 80 receipts in
`results/heldout_matrix/heldout_change_or_safe_reject_d5718181a71f`.
The new audit passes provenance, denominators, metric margins, and OOD safety
under the explicit change-or-safe-rejection rule. Severe blur, JPEG, and noise
are accepted only because every known item was rejected before adaptation and
each of those streams has zero OOD samples.

## Working locally

- Git repository initialized on `main`
- Python 3.13.5 virtual environment created in `.venv`
- PyTorch 2.7.0 with CUDA 12.8 wheels installed
- OpenCLIP 4.3.0 installed
- RTX 4080 CUDA smoke test passed
- OpenAI CLIP ViT-B/16 checkpoint cached on D:
- Oxford-IIIT Pet and EuroSAT downloaded on D:
- Configuration loading, deterministic streams, metrics, gating, and prototype
  projection have unit coverage

## Current full pilot receipts

These are exploratory development results from the current implementation.
They are not publication results and were not tuned on the held-out target
labels.

| Dataset | Method | Accuracy | ECE | Adaptation rate | Prototype drift |
|---|---|---:|---:|---:|---:|
| Oxford-IIIT Pet | Frozen CLIP | 0.8741 | 0.0419 | 0.0000 | 0.0000 |
| Oxford-IIIT Pet | Gated prototype with consistency fallback | 0.8741 | 0.0403 | 0.0185 | 0.0031 |
| EuroSAT | Frozen CLIP | 0.3572 | 0.1130 | 0.0000 | 0.0000 |
| EuroSAT | Gated prototype with precision and consistency gates | 0.3572 | 0.1132 | 0.0025 | 0.0020 |

Cross-domain OOD development AUROC was 0.9997 for Pet versus EuroSAT and 0.9575
for EuroSAT versus Pet after replacing confidence-only OOD scoring with the
distance from the image embedding to the nearest known text prototype. The
earlier confidence-only score failed on EuroSAT versus Pet with AUROC 0.2235.

## Corruption and ablation receipts

The first deterministic corruption stream uses Gaussian blur at severity 3 with
class-block ordering.

| Dataset | Method | Accuracy | ECE | Adaptation rate | Prototype drift |
|---|---|---:|---:|---:|---:|
| Oxford-IIIT Pet | Frozen blur | 0.8261 | 0.0378 | 0.0000 | 0.0000 |
| Oxford-IIIT Pet | Gated blur | 0.8261 | 0.0363 | 0.0142 | 0.0017 |
| EuroSAT | Frozen blur | 0.1489 | 0.2188 | 0.0000 | 0.0000 |
| EuroSAT | Gated blur | 0.1489 | 0.2202 | 0.0087 | 0.0021 |

On a 256-sample blurred Pet check, the no-update ablation matched frozen CLIP
at 0.8516 accuracy and 0.0792 ECE. The unconstrained update fell to 0.8281
accuracy, rose to 0.1288 ECE, and reached 0.0040 prototype drift. This supports
keeping the anchor and consistency safeguards in the main method.

The bounded severity-3 checks below use 256 target samples and class-block
ordering. Gated accuracy matched frozen accuracy in every case.

| Dataset | Corruption | Frozen accuracy | Gated ECE | Adaptation rate |
|---|---|---:|---:|---:|
| Oxford-IIIT Pet | Noise | 0.8594 | 0.0865 | 0.0469 |
| Oxford-IIIT Pet | JPEG | 0.8984 | 0.0820 | 0.0820 |
| Oxford-IIIT Pet | Low light | 0.9141 | 0.0946 | 0.0820 |
| EuroSAT | Noise | 0.0781 | 0.3987 | 0.0000 |
| EuroSAT | JPEG | 0.2813 | 0.1038 | 0.0039 |
| EuroSAT | Low light | 0.6836 | 0.2606 | 0.0000 |

## TTA-VLM TDA baseline

`src/rctta/tta_vlm_adapter.py` follows the positive and negative cache equations
in the pinned `external/tta-vlm/online_method/tda.py` implementation. It keeps
the reference alpha and beta settings for Pets and EuroSAT while removing the
reference code's hard-coded CUDA calls.

| Dataset | Stream | Method | Accuracy | ECE | Prediction change rate |
|---|---|---|---:|---:|---:|
| Oxford-IIIT Pet | Clean | Frozen | 0.8741 | 0.0419 | 0.0000 |
| Oxford-IIIT Pet | Clean | TDA | 0.8795 | 0.0107 | 0.0376 |
| EuroSAT | Clean | Frozen | 0.3572 | 0.1130 | 0.0000 |
| EuroSAT | Clean | TDA | 0.4384 | 0.1781 | 0.5256 |
| Oxford-IIIT Pet | Blur | Frozen | 0.8261 | 0.0378 | 0.0000 |
| Oxford-IIIT Pet | Blur | TDA | 0.8411 | 0.0204 | 0.0531 |
| EuroSAT | Blur | Frozen | 0.1489 | 0.2188 | 0.0000 |
| EuroSAT | Blur | TDA | 0.1976 | 0.4043 | 0.8230 |

TDA is therefore a useful accuracy baseline with a clear calibration cost on
EuroSAT. Its high prediction-change rate under EuroSAT blur is a relevant
failure mode for the paper's reliability comparison.

## Fixed-seed stream comparison

The shared-feature matrix completed 24 full-target receipts using seeds 17, 23,
and 29. Every TDA and gated result for a dataset, order, and seed consumed the
same encoded target features.

| Dataset | Order | Method | Accuracy mean +/- SD | ECE mean +/- SD | Brier mean +/- SD |
|---|---|---|---:|---:|---:|
| Oxford-IIIT Pet | Random | Gated | 0.8741 +/- 0.0000 | 0.0383 +/- 0.0002 | 0.1844 +/- 0.0003 |
| Oxford-IIIT Pet | Random | TDA | 0.8841 +/- 0.0018 | 0.0237 +/- 0.0003 | 0.1697 +/- 0.0009 |
| Oxford-IIIT Pet | Dirichlet | Gated | 0.8741 +/- 0.0000 | 0.0406 +/- 0.0002 | 0.1837 +/- 0.0002 |
| Oxford-IIIT Pet | Dirichlet | TDA | 0.8784 +/- 0.0007 | 0.0120 +/- 0.0017 | 0.1805 +/- 0.0014 |
| EuroSAT | Random | Gated | 0.3581 +/- 0.0048 | 0.1161 +/- 0.0044 | 0.7591 +/- 0.0029 |
| EuroSAT | Random | TDA | 0.5093 +/- 0.0277 | 0.1233 +/- 0.0320 | 0.6220 +/- 0.0348 |
| EuroSAT | Dirichlet | Gated | 0.3581 +/- 0.0048 | 0.1149 +/- 0.0033 | 0.7585 +/- 0.0022 |
| EuroSAT | Dirichlet | TDA | 0.4620 +/- 0.0430 | 0.1712 +/- 0.0645 | 0.7032 +/- 0.0779 |

TDA improves accuracy on every clean stream comparison. Its calibration cost
is small on Pet and material on EuroSAT under Dirichlet order. The gated method
keeps adaptation rates low and remains close to the frozen model, which makes
the comparison a useful accuracy-versus-reliability result rather than a
single-metric ranking.

## Locked five-seed comparison

The locked evaluation contract in `configs/evaluation_lock.yaml` was applied to
seeds 17, 23, 29, 31, and 37. The shared-feature runner produced 40 receipts
for the two datasets and two stream orders. Paired intervals use 20,000
bootstrap resamples of TDA minus gated differences.

| Dataset | Order | Method | Accuracy mean +/- SD | ECE mean +/- SD | Brier mean +/- SD |
|---|---|---|---:|---:|---:|
| Oxford-IIIT Pet | Random | Gated | 0.8741 +/- 0.0000 | 0.0387 +/- 0.0006 | 0.1842 +/- 0.0004 |
| Oxford-IIIT Pet | Random | TDA | 0.8834 +/- 0.0018 | 0.0226 +/- 0.0019 | 0.1706 +/- 0.0015 |
| Oxford-IIIT Pet | Dirichlet | Gated | 0.8741 +/- 0.0000 | 0.0402 +/- 0.0006 | 0.1840 +/- 0.0006 |
| Oxford-IIIT Pet | Dirichlet | TDA | 0.8800 +/- 0.0039 | 0.0134 +/- 0.0027 | 0.1792 +/- 0.0043 |
| EuroSAT | Random | Gated | 0.3571 +/- 0.0052 | 0.1168 +/- 0.0040 | 0.7588 +/- 0.0032 |
| EuroSAT | Random | TDA | 0.5036 +/- 0.0211 | 0.1284 +/- 0.0246 | 0.6293 +/- 0.0269 |
| EuroSAT | Dirichlet | Gated | 0.3571 +/- 0.0052 | 0.1163 +/- 0.0040 | 0.7585 +/- 0.0029 |
| EuroSAT | Dirichlet | TDA | 0.4546 +/- 0.0347 | 0.1775 +/- 0.0570 | 0.7123 +/- 0.0708 |

Paired TDA-minus-gated intervals are recorded in
`results/comparison_matrix/17_23_29_31_37_random_dirichlet/paired_intervals.csv`.

| Dataset | Order | Metric | Mean difference | 95% paired CI |
|---|---|---|---:|---:|
| Pet | Random | Accuracy | +0.0093 | [+0.0079, +0.0107] |
| Pet | Random | ECE | -0.0161 | [-0.0180, -0.0146] |
| Pet | Dirichlet | Accuracy | +0.0059 | [+0.0038, +0.0094] |
| Pet | Dirichlet | ECE | -0.0268 | [-0.0292, -0.0243] |
| EuroSAT | Random | Accuracy | +0.1466 | [+0.1341, +0.1628] |
| EuroSAT | Random | ECE | +0.0116 | [-0.0061, +0.0299] |
| EuroSAT | Dirichlet | Accuracy | +0.0976 | [+0.0712, +0.1231] |
| EuroSAT | Dirichlet | ECE | +0.0612 | [+0.0186, +0.1048] |

## Locked corruption and OOD stress matrix

The locked contract was applied without changing the five seeds, stream orders,
methods, or confidence-interval settings. The stress runner produced 280 rows
and 280 per-method receipts for two datasets, four severity-3 corruptions, OOD
contamination at 5%, 10%, and 20%, random and Dirichlet orders, and seeds 17,
23, 29, 31, and 37. Known-label metrics exclude the synthetic OOD labels.

The table below averages the four corruption scenarios and five seeds. The
primary paired intervals for each individual scenario and order are in
`results/stress_matrix/17_23_29_31_37/paired_intervals.csv`.

| Dataset | Order | Method | Accuracy | ECE | Brier |
|---|---|---|---:|---:|---:|
| Oxford-IIIT Pet | Random | Gated | 0.8493 | 0.0333 | 0.2198 |
| Oxford-IIIT Pet | Random | TDA | 0.8604 | 0.0194 | 0.2032 |
| Oxford-IIIT Pet | Dirichlet | Gated | 0.8493 | 0.0348 | 0.2177 |
| Oxford-IIIT Pet | Dirichlet | TDA | 0.8565 | 0.0190 | 0.2100 |
| EuroSAT | Random | Gated | 0.1985 | 0.1993 | 0.9386 |
| EuroSAT | Random | TDA | 0.2465 | 0.3732 | 1.0422 |
| EuroSAT | Dirichlet | Gated | 0.1985 | 0.1994 | 0.9387 |
| EuroSAT | Dirichlet | TDA | 0.2324 | 0.3939 | 1.0806 |

TDA improves all three known-label primary metrics on the Pet corruption
aggregate. On EuroSAT it improves accuracy while worsening ECE and Brier. The
same accuracy-versus-calibration tradeoff remains visible in the per-scenario
paired intervals.

The embedding OOD score is shared by both methods, so its stress summary is a
seed interval rather than a method difference. Across the five seeds and both
orders, Pet contamination produced AUROC 0.999787 to 0.999790 with FPR95 below
0.0011. EuroSAT contamination produced AUROC 0.94231 to 0.94385 with FPR95
between 0.2467 and 0.2604. The known-label OOD rows show TDA accuracy gains on
both datasets, with a calibration cost on EuroSAT.

`scripts/run_stress_matrix.py` runs this protocol and
`scripts/summarize_stress.py` validates the locked row count and writes the
paired intervals. The raw matrix is in
`results/stress_matrix/17_23_29_31_37/summary.csv`.

## Interpretation

The measurement and reproducibility path works. The initial gated policy was
too aggressive for Pet and admitted weak EuroSAT pseudo-labels. Class-
conditional shift scoring, a source pseudo-label precision requirement, and a
prediction-consistency fallback now preserve frozen accuracy on both clean
pilot streams while keeping prototype drift small. The next design work should
test whether this safety behavior holds under actual corruptions and stronger
non-IID streams.

## Receipt and protocol audit

The latest held-out acceptance audit is recorded in
`results/dev_matrix/heldout_acceptance_change_or_safe_reject.json` and
`results/dev_matrix/heldout_acceptance_change_or_safe_reject.md`. It is
fail-closed with 80 of 80 receipts present. All 80 receipts have one immutable
run ID and coherent threshold, stream-manifest, lock, and observation-sidecar
provenance. The prior scale-4 audit remains available as the diagnostic record
of the unconditional no-change failure.

The repaired acceptance groups are

- blur, JPEG, and noise pass through the safe-rejection branch because all
  known items were rejected before adaptation
- clean and low-light still meet the prediction-change and metric requirements
- contaminated OOD rows still require ordinary prediction-change behavior and
  retain zero OOD updates, admissions, and cache occupancy

All held-out OOD rows recorded zero OOD updates, zero admissions, and zero OOD
cache occupancy. The repaired run is structurally complete and passes the
current fail-closed acceptance contract. The contract change was made after
diagnosing the prior held-out failures, so this is a repaired protocol result
and should not be described as a pre-registered confirmation. An earlier
scale-4 stress attempt remains an incomplete immutable artifact. The later
full rebuild completed under
`results/stress_matrix/final_scale4_repaired_protocol_v1`.

The 2026-12-20 audit found a structurally complete matrix with 280 valid stress
receipts. The scientific protocol is blocked for held-out evaluation. The main
blockers are the gated top-1 no-op caused by `require_prediction_consistency`,
cross-modal prototype collapse, OOD threshold leakage, OOD cache and prototype
admission, a degenerate Dirichlet stream, seed-varying EuroSAT splits, mixed
metric denominators, and seed-level bootstrap intervals that do not provide the
stated sample-level 95% guarantee.

The complete findings and repair order are recorded in `AUDIT.md`. The
machine-generated receipt audit is in
`results/stress_matrix/17_23_29_31_37/receipt_audit.md`. Its structural checks
pass, and it exits with failure status because missing TDA update and OOD
rejection telemetry is a high-severity finding.

Carbon High, Neon XHigh, and the Orchestrator reviews agree on a no-go verdict.
The required sequence is to repair splits and prompts, rebuild Dirichlet
streams, redesign modality-consistent adaptation and source-only calibration,
add provenance and action telemetry, then replace the statistical summary and
expand tests. Held-out data must wait for those gates.

## Repair slice 1

The first repair slice is implemented but the matrices have not been rerun.
EuroSAT now uses the persisted fixed split in `configs/splits/eurosat_split.json`
with stream seeds separated from the split seed. EuroSAT prompt names are
canonical natural-language names and the default prompt has a trailing period.
Dirichlet streams now allocate known classes across temporal slots and insert
OOD indices through an explicit uniform schedule. OOD items are no longer
treated as a class. Corruption seeds now include a deterministic corruption
identity to avoid cross-seed collisions.

The regression suite now has 13 passing tests covering split reuse, prompt
normalization, Dirichlet alpha sensitivity, OOD interleaving, and corruption
seed separation.

## Repair slice 2

Adaptation now keeps frozen text prototypes intact and updates same-modality
visual anchors through bounded residual logits. Update admission uses an
in-distribution shift upper bound, source confidence, augmentation agreement,
and a source-calibrated OOD threshold. Inference is separated from update
admission, and the old prediction-consistency top-1 no-op is removed.

OOD calibration now rejects evaluation-pool scores and uses only source known
scores. The comparison and pilot runners no longer fit thresholds on an OOD
evaluation pool. The development suite has 15 passing tests covering bounded
visual residuals, nonzero shift calibration, and source-only OOD enforcement.

The matrices have not been rerun after this slice. Existing results remain
exploratory until the new adaptation behavior receives a bounded development
matrix and the remaining telemetry and statistical repairs are complete.

The EuroSAT source-calibrated residual sweep is in
`results/dev_matrix/eurosat_residual_sweep/summary.csv`. The selected
development setting is `visual_residual_scale: 32.0` with
`max_logit_delta: 1.0`. It produced known prediction changes in 8 sweep rows
across seeds 17 and 23, zero OOD updates in every contaminated row, a maximum
accuracy change of -0.78 percentage points, maximum drift of 0.000132, and a
maximum single-class update count of 6. Lower scale 16 changed only one row,
so scale 32 is the smallest setting with repeatable changes across both seeds.

The initial bounded matrix was rerun with that setting and compared Frozen CLIP,
the repaired gated method, and TDA in
`results/dev_matrix/gated_repair_bounded/summary.csv`. Across all 32 rows,
mean accuracy was 0.5869 for Frozen, 0.5857 for gated, and 0.5925 for TDA.
Mean ECE was 0.1076, 0.1079, and 0.2591 respectively. Mean Brier score was
0.4870, 0.4872, and 0.6336. TDA changed predictions much more often, with a
mean change rate of 17.1%, while gated changes averaged 1.0% on known samples.
The gated method recorded zero OOD updates in all contaminated rows. At that
stage, TDA cache sizes and prediction changes were logged without per-item
known/OOD update provenance. Repair slice 3 below adds that provenance.

The bounded development matrix is now complete under
`results/dev_matrix/gated_repair_bounded/summary.csv`. It contains 32 rows for
Pet and EuroSAT, seeds 17 and 23, random and Dirichlet orders, clean and blur
streams, and 20% OOD contamination. All 16 OOD rows recorded zero accepted OOD
items and zero OOD updates. Maximum prototype drift was 0.00104, and the
largest single-class update count was 7. Pet blur produced a nonzero prediction
change rate of 0.78% without class collapse. EuroSAT produced no prediction
changes in this small sample, so the repaired method is currently safe but
conservative there.

## Repair slice 3

TDA cache entries now retain the stream item ID that admitted each feature.
Positive and negative cache insertions and evictions return per-item events,
and `evaluate_tda_stream` reports known/OOD insertion counts, eviction counts,
prediction-change rates, and final cache occupancy by provenance. The metric
mask is consulted only after processing for evaluation telemetry. It is not
passed into TDA admission or inference.

The bounded comparison was rerun with the new telemetry and still contains 32
rows. The mean metrics are Frozen accuracy 0.5869, gated accuracy 0.5857, and
TDA accuracy 0.5925. Mean ECE is 0.1076, 0.1079, and 0.2591 respectively.
Mean Brier score is 0.4870, 0.4872, and 0.6336. Gated OOD updates remain zero
in every contaminated row. TDA admits OOD items into its baseline caches on
all 16 contaminated rows. Across those rows, mean OOD insertions are 13.0 in
the positive cache and 5.31 in the negative cache, with mean final OOD cache
occupancy of 6.50 and 3.50. This is now visible in the bounded summary rather
than being hidden inside aggregate cache sizes.

The new regression suite has 16 passing tests. The bounded receipt is
`results/dev_matrix/gated_repair_bounded/summary.csv`.

## Locked five-seed rerun

The locked stress runner was rerun with seeds 17, 23, 29, 31, and 37 across
Pet and EuroSAT, random and Dirichlet orders, four severity-3 corruptions, and
5%, 10%, and 20% cross-domain OOD contamination. It regenerated 280 method
receipts and 108 paired-interval records under
`results/stress_matrix/17_23_29_31_37`.

The receipt audit passed all eleven checks. Evaluation-lock provenance,
receipt and observation-sidecar provenance, JSON parsing, locked completeness,
schema, metric ranges, method-specific known/OOD action telemetry, TDA
provenance consistency, summary parity, paired base metrics, and shared OOD
metric invariance all pass. The audit has zero blocking findings and zero
remaining findings.

Across the 140 TDA receipts, mean accuracy is 0.6335, mean ECE is 0.1347, and
mean Brier score is 0.5159. Across the 140 gated receipts, the corresponding
means are 0.5850, 0.0717, and 0.5035. TDA admitted OOD items and retained OOD
cache entries on all 60 contaminated receipts. Their mean OOD insertions were
31.52 positive and 19.00 negative, with mean final OOD occupancy of 6.07 and
4.23. No cache entries were untracked by provenance.

The regenerated audit report is
`results/stress_matrix/17_23_29_31_37/receipt_audit.md`. These are still
development diagnostics. The held-out gate remains closed for the remaining
held-out design and acceptance work.

## Repair slice 4

The evaluation lock now records canonical hashes for the resolved pilot
configuration, protocol source files, the EuroSAT split manifest, and the
runtime. Stress and comparison runners read datasets, orders, seeds, and
stress scenarios from that lock. Each stress receipt carries the lock and
config hashes, code hash, runtime, split-manifest hash, calibration thresholds,
stream contract, and a hashed observation sidecar.

The old seed-scalar bootstrap has been replaced by a paired hierarchical
bootstrap. Each interval resamples the five dataset/scenario/order/seed blocks
and resamples known target items within each selected block using shared item
indices for TDA and gated probabilities. The lock records the method,
block unit, within-block unit, 20,000 outer resamples, and 64 within-block
resamples. The regenerated intervals are in
`results/stress_matrix/17_23_29_31_37/paired_intervals.csv`.

## Known limitations

- The target stream now covers clean, corruption, and OOD-contamination cases
  with locked random and Dirichlet orders across five seeds.
- Horizontal flip is the first augmentation-consistency view.
- OOD development data come from the other pilot domain. The CIFAR-10 artifact
  is prepared for the held-out corruption and OOD checks.
- The local TTA-VLM TDA adapter has been implemented and evaluated in the new
  harness. The upstream snapshot still needs a separate license and parity
  review before external reproduction claims.
- No target labels are consumed by the adaptation code. They are used only by
  the evaluation receipt.

## v0.4 bounded development matrix

The prepared v0.4 lock now binds the bounded evaluator and receipt auditor.
The source-only OOD gate uses `ood_quantile: 0.1` after the initial 0.95
setting admitted CIFAR-10 items. This stricter setting was selected from the
known CIFAR-100 calibration pool before the rerun.

Commit `113501330c8b03b82f610de7af50ee09e2483475` regenerated the full bounded
matrix with all five locked seeds, random, class-block, and true Dirichlet
orders, clean streams, and 5%, 10%, and 20% contamination from EuroSAT,
Oxford-IIIT Pet, and CIFAR-10. The run contains 300 method receipts and 30
selection manifests under
`results/dev_matrix/v0.4_bounded_cifar100`.

The fail-closed audit passed 15 checks. It found one consistent clean Git
revision, 300 unique receipts, one fixed target ID set across all seeds and
orders, valid selection-manifest hashes, finite metrics, zero accepted OOD
items, zero OOD updates, and zero OOD cache occupancy. The original development
audit counted zero OOD admissions and updates as safe rejection. That check
does not establish whether known items were rejected before adaptation.

The full corruption matrix was generated at commit
`b71e06763db9f39fd0c4cb947648ad8b99683829`. It contains 1,500 receipts and
passes the 16-check audit at
`results/dev_matrix/v0.4_corruption_cifar100/receipt_audit.json`.

**Decision on 2026-12-27 — keep held-out evaluation closed.** Replaying the
prepared change rule on the archived development measurements gives 45 passes
and 705 failures across 750 gated streams. No known top-1 prediction changed,
including in the 300 streams with known updates. All OOD safety counts were
zero. The archived run lacks the per-example outputs needed for paired
confidence intervals and Holm correction. See [the review packet](V0.4_REVIEW_PACKET.md)
for the command, evidence limits and required follow-up.

## v0.4 held-out lock preparation

Draft PR #12 contains the prepared held-out lock.
`configs/splits/cifar100_heldout_split.json` contains the 5,000 indices from
the unused partition of the development CIFAR-100 split. Its manifest SHA is
`11cd944f02a68a3cbb893b68b5da7c0025ba4016760d14e14f323d84a69c470d`, and its
file SHA is
`5475c3a9b75cbae89df39b0e23a44627b104596bf9412662a484d73359aa2a22`.

The held-out lock is
`configs/v0.4.0_heldout_lock.yaml` with lock SHA
`2be35bfa536fd9806011a3279f3699be41dd66ccf7e4823f553dd5625d84b5ea`. It
binds the v0.4 development lock, prompt mapping, both split manifests, the
three OOD pool sources, the CIFAR-100 archive, the OpenCLIP checkpoint,
`uv.lock`, the evaluator, and the shared prediction-change policy.
Its status is `prepared` and `evaluation_allowed` is `false`.

`uv run python scripts/run_v04_heldout.py --dry-run` returns `CLOSED` without
requiring external datasets. The `--preflight` path reports `INPUTS_VERIFIED`
after checking the bound inputs without loading the model or writing receipts.
The prepared lock refuses execution before model loading. The held-out audit also
requires an explicitly opened lock. No held-out receipts have been generated.

The OOD selection scopes are now documented in `V0.4_OOD_SELECTION.md`. The
pool manifest's 3,500-item count is the full CIFAR-100 target partition. The
bounded development cap and held-out development reservation both use 128
known items, with the held-out evaluator excluding the deterministic development
reservation before applying its offset seed. The regression coverage is in
`tests/test_v04_ood_selection_contract.py` and does not change the existing
receipts or open the held-out lock.

The v0.4 lock also received a line-ending repair documented in
`V0.4_LINE_ENDINGS.md`. All lock-bound source files are now LF in the clean
checkout. The archived development lock SHA is
`9d7f9d34b9fc613b955e29ed0f2d5f6ea0237774a70ec394165f4ede3a981279`.
The corruption matrix above retains that lock. The successor development
lock SHA is `03dc0ca6b1dfcf76a5f41b65e230f25f84e289829d8d5cf8667ec0f0ca691cd8`.
Both phases now use `src/rctta/v04_acceptance.py`. The read-only historical
replay produced the same 45 passes and 705 prediction-change failures with
no OOD, telemetry or point-margin violations.

The held-out verifier now recomputes the locked target count, parent-file and
manifest hashes, label range, and split disjointness. The held-out audit is
fail-closed on the complete 1,500-receipt matrix, all 45 selection manifests,
stream IDs, provenance, summary rows, run-manifest digest, OOD safety, and the
change-or-safe-rejection policy.

## Next actions

1. Add paired per-example outputs and independent interval and Holm replay
   to both pipelines. Investigate the 300 updating streams on development data.
2. Check the method on development data only. Preserve all three zero-OOD
   limits and recompute paired intervals and Holm corrections from those outputs.
3. Review the new evidence and both draft PRs independently before any
   held-out decision. Preserve the existing receipts and public releases.
