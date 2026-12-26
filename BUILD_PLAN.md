# Build plan

## Current v0.2.0-final release milestone (2026-12-26)

Protocol release `v0.2.0-final` completes the post-`v0.1.1-final` audit
remediation and full 5-seed regeneration on the local RTX 4080 GPU:

- Clean-tree implementation commit `d027a3b70687c217f55a6db780fa92e8f6f0b576`
  (`git_dirty: false`) fixes emitted-only `prediction_change` telemetry, exact
  zero-update drift, complete lock `code_files` (`adaptation.py`, `metrics.py`),
  CIFAR-10 OOD agreement (`compute_agreement: true`), paired hierarchical
  non-inferiority Holm p-values, fail-closed held-out provenance and
  `observations.npz` verification, portable cache paths, Pillow dependency
  declaration, and MIT licensing (`LICENSE`) with clean-room TDA attribution.
- Regenerated evidence passes all gates: 320/320 development receipts in
  `results/stress_matrix/final_v0.2.0_scale4_dev` (`receipt_audit` 12/12 pass /
  0 findings, `final_v0.2.0_scale4_dev_gate` 12/12 pass, **36 pytest tests**
  pass in the full repo / unpacked package and **35 passed, 1 skipped** in
  source-only checkouts, Ruff pass), scale-4 vs scale-20 comparison in
  `results/dev_matrix/v0.2.0_scale4_vs_scale20_comparison.md`, 80/80 held-out
  receipts in `results/heldout_matrix/heldout_ae50615446d3` (`48` paired
  non-inferiority intervals across `16` families: `10` actively adapting / 50
  receipts with gated-minus-frozen mean deltas `-0.00068` to `-0.00167`
  accuracy, `+0.00090` to `+0.01502` ECE, `+0.00027` to `+0.01011` Brier, and
  `6` zero-update safe-rejection / 30 receipts hitting the `1/20001` -> Holm
  `3/20001 = 0.00015` exceedance floor, with Dirichlet OOD known metrics
  duplicating `clean`, fixed 13,500-item EuroSAT pool across 5 seed blocks, and
  within-family `m = 3` Holm scope; `heldout_v0.2.0_acceptance` 80/80 pass
  under the post-diagnostic `change_or_safe_rejection` repair), and independent
  deep verification via `scripts/verify_release_integrity.py` (pre-lock
  packaged snapshot `results/dev_matrix/v0.2.0_deep_integrity_audit.json`
  `"verify_final_lock": false` and post-lock `--verify-final-lock` `"verify_final_lock": true`
  both passing with 0 failures across 30 dev + 15 held-out unique OOD
  manifests).
- `configs/final_protocol_lock.yaml` (`version: 2`, canonical hash
  `899d39077e1411120a5357b2094114002a2733d373a06ff335c5b86d1ad0af90`, file
  SHA-256 `e6e6eb6a38a76eecc98c37a5ae27feb33ed2f7b71581a8735f28b8f0f3aea950`)
  locks the final setting (`visual_residual_scale=4.0`), tradeoffs (including
  OOD inference routing vs zero OOD updates/admissions/cache and H1/M4
  statistical qualifications), and artifact hashes.
- `scripts/build_release_package.py` deterministically constructs and
  self-verifies `artifacts/final_results_v0.2.0_scale4_2026-12-23.zip`
  (`252,669,876` bytes, SHA-256
  `bf879060c8116aa7e36a435a5567ddee8fcc27866baf19a8e6400b353ea92054`,
  `PACKAGE_MANIFEST.json` canonical SHA-256
  `3e17e8bd7380ae965107421ad6f0ac3d184d44362bc6227eedb5b055ae894d51`, `944`
  files / `945` ZIP entries) with symlink rejection and strict path-containment
  checks. Published on GitHub as release `v0.2.0-final` (`id 495931702`,
  annotated tag `d34cf1e702c10557a33634eacf3bd337c8904407` -> commit
  `89ba93ccdb3a3b00c3f52ad2a9a54d4a3d3570bb`, `2026-12-24T10:08:34Z`).
- Post-release workspace cleanup (`2026-12-26`) reclaimed ~`101.30 GB` on `D:`
  (`112.42 GB` -> `11.12 GB`), keeping `.venv`, `.cache/{open_clip,
  heldout_pool_encodes_v0.2.0, stress_pool_encodes_v0.2.0}`, active raw
  datasets, tracked Git LFS release archives, and all 34 canonical
  `final_protocol_lock.yaml` artifacts verified.
- Historical release `v0.1.1-final` (`36584de2c1bd90bfc6fee1dd7646fb527509f254`)
  and `artifacts/final_results_scale4_2026-12-23.zip` (`ecf6f0a3...`) remain
  frozen with a published erratum for traceability.

> [!NOTE] Historical / Superseded Record
> The sections below preserve the original build plan and pre-`v0.2.0`
> engineering history verbatim for traceability.

## Objective

Produce a working prototype and a publication-quality evaluation of a
risk-controlled prototype adaptation policy for vision-language classification.
The first result must be achievable locally without paid compute.

## Hardware and storage constraints

- Lenovo Legion Pro 7 16IRX9H
- Intel Core i9-14900HX, 24 cores and 32 logical processors
- 34 GB system RAM
- NVIDIA RTX 4080 Laptop GPU, 12,282 MiB reported VRAM
- Approximately 107 GB free on D: during setup
- Approximately 24 GB free on C: during setup

All large caches, datasets, model weights, and results must remain on D:. The
project must avoid downloading the full benchmark until the pilot passes its
go/no-go gates.

## Current environment

- Python 3.13.5
- PyTorch 2.7.0+cu128
- torchvision 0.22.0+cu128
- open_clip_torch 4.3.0
- uv 0.12.21
- Git 2.53.0

CUDA was verified with a matrix multiplication smoke test on the RTX 4080.
The OpenAI CLIP checkpoint is cached on D: and was loaded successfully. The
model configuration enables QuickGELU to match the checkpoint metadata.

## Pilot scope

### Data

1. Oxford-IIIT Pet for a fine-grained object-classification pilot
2. EuroSAT for a distinct remote-sensing visual domain
3. The other pilot domain as a cross-domain OOD development source

The first pilot will create a fixed, class-aware source calibration split and a
fixed target stream manifest. It will test random order, class blocks, and a
Dirichlet class-imbalance stream.

Caltech101 was considered first, but the current torchvision download endpoint
returned HTTP 404 on this machine. EuroSAT is the replacement because it is
small enough for local work and provides a genuinely different visual domain.

The initial confidence-only OOD score was rejected after it produced a
development AUROC of 0.224 on EuroSAT versus Pet. The pilot now uses the
distance from an image embedding to the nearest known text prototype. This
raised the EuroSAT-versus-Pet development AUROC to 0.957 in the 500-sample
check. CIFAR-10 remains a later external OOD check.

### Model and methods

The image and text encoders remain frozen. Image and text features are
normalized in their shared embedding space.

Methods will be implemented in this order:

1. Frozen zero-shot CLIP
2. Unconstrained prototype EMA
3. Anchor-constrained prototype EMA
4. Reliability-gated anchor-constrained adaptation
5. External TTA-VLM prototype shifting after compatibility review

The proposed gate will be explicit and auditable. A sample may update the
prototype only when shift, confidence, augmentation agreement, and OOD checks
all pass their source-calibrated thresholds.

## Go/no-go gates

1. The frozen baseline runs twice from the same configuration and produces the
   same predictions.
2. The pilot records accuracy, macro-F1, ECE, Brier score, latency, memory,
   update count, and prototype drift.
3. The adaptation method runs without reading target labels.
4. A deliberately unsafe unconstrained update demonstrates measurable drift or
   degradation on at least one stream before the trust-region result is claimed.
5. Thresholds are locked before held-out evaluation.

## Evaluation policy

The primary claim will be written as a constrained comparison against frozen
CLIP. Accuracy gains alone are insufficient. The result must report accuracy,
calibration, OOD behavior, drift, and efficiency together, with per-dataset and
macro summaries across fixed seeds.

## External benchmark reference

The local reference clone is `external/tta-vlm` at commit
`bcc735fe49cbd2ab5b683781c41c66e1d3f78589` from 2025-10-26. It supports
episodic algorithms including `tps` and online algorithms including `tda`, but
it has no requirements file, uses hard-coded dataset paths, and no license file
was visible in the snapshot. It will be used as a reference and comparison
target after a compatibility and licensing review.

## Next implementation order

1. Add configuration loading and run identifiers.
2. Add dataset manifests and deterministic split generation.
3. Add frozen zero-shot evaluation.
4. Add metric logging and reproducibility receipts.
5. Add prototype adaptation and drift checks.
6. Add non-IID and OOD stream generators.
7. Reproduce or wrap one external baseline.

The current pilot already includes class-conditional residual distances, a
source pseudo-label precision gate, and a prediction-consistency fallback.
Those safeguards now need verification under corruption and stronger class-
prior shift.

The corruption and ablation harness is now implemented. The full blur stream
and bounded noise, JPEG, and low-light checks preserved frozen accuracy on both
pilot domains. The unconstrained control showed the expected accuracy and
calibration degradation. Remaining stress work covers random and Dirichlet
orders with fixed seeds.

The TTA-VLM TDA adapter is now implemented in `src/rctta/tta_vlm_adapter.py`
with a runnable receipt script at `scripts/run_tta_vlm_baseline.py`. Clean and
blur comparisons show that TDA can improve accuracy while worsening
calibration, especially on EuroSAT. This is the intended baseline tradeoff to
carry into the multi-seed comparison.

The evaluation contract is locked in `configs/evaluation_lock.yaml`. The
shared-feature comparison runner has completed full Pet and EuroSAT target
streams for random and Dirichlet orders across seeds 17, 23, 29, 31, and 37.
Paired bootstrap intervals are written beside the comparison receipts. TDA wins
accuracy in this matrix, while the gated method retains the safer calibration
behavior on EuroSAT.

The same locked protocol is now applied to the stress streams. The stress
runner completed 280 method rows and 280 receipts covering blur, noise, JPEG,
and low-light corruption at severity 3, plus 5%, 10%, and 20% cross-domain OOD
contamination. Each scenario uses random and Dirichlet orders and seeds 17, 23,
29, 31, and 37. Known-label primary metrics and shared embedding OOD metrics
are summarized in `results/stress_matrix/17_23_29_31_37/paired_intervals.csv`.
The stress matrix shows a useful split. TDA improves Pet accuracy and
calibration under corruption and contamination. On EuroSAT it improves
accuracy while increasing calibration error under corruption and contamination.
The embedding OOD score remains strong on Pet and moderate on EuroSAT.

The next evaluation step is a held-out corruption suite or a third OOD source,
while preserving the locked clean and stress matrices as baselines.

The 2026-12-20 AGY and EGM audit changed that gate. The current matrices are
exploratory diagnostics because the gated method is top-1 equivalent to frozen
CLIP under the consistency fallback, OOD calibration uses the future OOD pool,
the Dirichlet stream is a class-block permutation, and the EuroSAT split varies
with the stream seed. The complete findings are in `AUDIT.md`.

The project must repair the data splits and prompt mappings, implement a true
Dirichlet stream with explicit OOD interleaving, redesign the adaptation in a
modality-consistent bounded space, enforce source-only calibration, add
known/OOD action telemetry and provenance, and replace the seed-only bootstrap
before running any held-out data. A held-out lock should be created only after
the development audit passes with no high-severity finding.

Repair slice 1 is now complete for fixed splits, prompt normalization, and
stream generation. The persisted EuroSAT split is under
`configs/splits/eurosat_split.json`. The new stream tests pass, and the old
stress receipts remain exploratory because they were produced before this
repair.

Repair slice 2 is now implemented. Gated adaptation uses visual-anchor updates
with bounded residual logits over frozen text logits, and inference no longer
falls back to frozen predictions because of a prediction-consistency veto.
`calibrate_gate` rejects evaluation OOD scores and computes its OOD threshold
from source known scores only. Fifteen development tests pass. The next check
is a bounded development matrix to verify that adaptation changes predictions
without collapse and rejects OOD updates before any held-out run.

That bounded matrix completed with 32 rows. OOD admission and OOD updates were
zero in every contaminated row, and prototype drift remained below 0.00104.
Pet blur showed limited nonzero prediction changes without class concentration.
EuroSAT remained prediction-stable in the bounded sample. This is sufficient
for the safety check and exposes the next design question. The visual residual
strength may need source-calibrated development tuning if useful adaptation on
EuroSAT is required. A source-calibrated EuroSAT sweep selected visual residual
scale 32 with a one-nat logit cap. It changes predictions across both seeds,
keeps OOD updates at zero, and has a sub-one-point worst accuracy change in the
bounded sample. This remains a development setting until the telemetry and
statistical repairs are complete.

The bounded comparison now includes Frozen CLIP and TDA. Frozen and gated have
similar accuracy and calibration in this small matrix. TDA has a small mean
accuracy advantage with a large calibration cost and much higher prediction
volatility. The repaired gated method has zero measured OOD updates. TDA cache
provenance and known/OOD update telemetry are now recorded. Cache entries carry
stream item IDs, and the bounded summary reports per-cache known/OOD
insertions, evictions, final occupancy, and prediction-change rates. The
rerun still shows TDA admitting OOD items on all 16 contaminated rows, while
the repaired gated method records zero OOD updates. The 32-row bounded receipt
is in `results/dev_matrix/gated_repair_bounded/summary.csv`.

The locked five-seed stress matrix was then regenerated with the repaired TDA
telemetry. It produced 280 receipts and 108 paired-interval records under
`results/stress_matrix/17_23_29_31_37`. The receipt audit passed all eleven
checks, including lock and sidecar provenance, summary completeness, gated
known/OOD action telemetry, and TDA known/OOD insertion, eviction, and final
cache provenance consistency, with zero blocking findings and zero remaining
findings. TDA retained OOD cache entries on all 60 contaminated receipts.
Shared detector scores remain in the summary alongside method-specific action
metrics.

The confidence intervals now use a paired hierarchical bootstrap over five
seed-stream blocks and shared within-block known-item resamples. The lock
contains the config, split, code, runtime, and interval-contract hashes needed
to reject protocol drift before a runner consumes the evaluation artifacts.

The held-out acceptance and protocol repair slice is now implemented. Locked
stress runs reject `--limit`, include clean streams, use immutable run roots,
and cache seed-invariant feature pools without changing seed-specific
corruptions or stream orders. Receipts hash source-calibration features,
threshold artifacts, stream identities, and action sidecars. The summary
declares its fixed-trajectory item-resampling estimand and Holm correction.
`scripts/accept_heldout.py` is fail-closed on missing receipts, denominator
drift, target-label use, OOD updates or admissions, OOD cache occupancy,
prototype drift, manifest mismatch, and incomplete acceptance telemetry.

The final gate has passed over the completed locked five-seed development
matrix. The completed run is under
`results/stress_matrix/final_scale20_dev_v4` with 320 receipts and 120 paired
intervals. The receipt audit is green, and all 12 development gate checks pass.
The EuroSAT residual-strength sweep selected scale 20, which clears the strict
EuroSAT Dirichlet clean margin while retaining prediction changes, zero OOD
updates, zero OOD cache occupancy, and bounded prototype drift. The pool cache
is built through isolated worker processes because the host reaches its memory
ceiling during a monolithic OpenCLIP encode.

The CIFAR-10 OOD source artifact is verified, extracted, and recorded in the
held-out lock. A development-only severity-5 sweep selected residual scale 4
as the safer setting. Diagnosis of the prior held-out run found that blur,
JPEG, and noise failed only because source-calibrated gating rejected every
known item while the acceptance contract still required a prediction change.
The repaired contract requires a prediction change after any known admission
and permits a no-change receipt only when all known items were rejected before
adaptation and no OOD items are present.

The locked held-out evaluator completed 80 receipts in
`results/heldout_matrix/heldout_change_or_safe_reject_d5718181a71f` using
isolated, lock-bound EuroSAT and CIFAR-10 feature pools. The rerun of
`scripts/accept_heldout.py` passes all 80 receipts. OOD updates, admissions,
and cache occupancy remain zero. This policy repair was made after inspecting
the prior held-out failures, so the repaired run is recorded as a protocol
repair result rather than a pre-registered confirmation.

The full scale-4 development rebuild completed under
`results/stress_matrix/final_scale4_repaired_protocol_v1` with 320 receipts,
120 paired interval records, a passing receipt audit, and a passing final
development gate. The scale-4 versus scale-20 comparison is stored in
`results/dev_matrix/scale4_vs_scale20_comparison.md`. TDA primary metrics are
unchanged between the runs. Scale 4 lowers gated prediction-change rates while
improving or preserving most corruption accuracy and Brier values. Both runs
retain zero gated OOD updates, admissions, and cache occupancy.

Scale 4 is locked as the final setting in
`configs/final_protocol_lock.yaml`. The final package is
`artifacts/final_results_scale4_2026-12-23.zip`, with a verified package
manifest and the unpacked files alongside it.

