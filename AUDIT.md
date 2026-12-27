# Receipt and protocol audit

## Corrected maintenance verdict, 2026-12-27

Use [v0.3.2](https://github.com/RAMZI0TO99/risk-controlled-tta/releases/tag/v0.3.2)
and the [corrected commands](REPRODUCE_V0.3.2.md). Both GitHub asset
digests matched the previously downloaded ZIPs. With imports confined to
each extraction plus the existing third-party dependencies, both receipt
audits passed 8/8 checks with 80 receipts, 48 intervals and zero errors.

The v0.3.1 manifest accurately describes the files it contains, but the
package omits six Python files from its source tag. An editable environment
can import another checkout's modules. Five isolated protocol tests passed
and Ruff reported three I001 errors in the extracted package. The original
Ruff verdict below is superseded.

The v0.3.2 ZIP contains all 20 source files, 283 manifest entries and 284
ZIP entries. Six isolated tests, Ruff and the dependency check passed.
The preserved evidence supports the same metrics as before. See the
[v0.4 review packet](V0.4_REVIEW_PACKET.md) for the separate development
decision.

## Historical verdict (`v0.3.1`, 2026-12-26)

The v0.3 protocol cycle completed its CIFAR-100 held-out evidence slice and
the v0.3.1 maintenance release. The original release record is
`PHASE2_LIVE_AUDIT_v0.3.1.md` and the public package is
`v0.3.1_heldout_cifar100_maintenance_2026-12-26.zip`.

- **Held-out evidence** contains 80 receipts and 48 paired intervals from the
  locked EuroSAT target pool, five stream seeds, four severity-5 corruption
  families, and CIFAR-100 contamination scenarios.
- **Held-out audit** passes all 8 checks with 0 errors. Gated OOD updates,
  admissions, and cache occupancy are zero across every receipt.
- **Maintenance lock** `configs/v0.3.1_heldout_lock.yaml` has canonical
  SHA-256 `2b742ac0e3573ecbf84ef8990ceccdc1a6eb21356ed708cae36e8850a4531f2f`
  and normalized code SHA-256
  `88a0b2b04cd156433ccdc3b3eeb6995fc0dffd77f611f874ce24ca3153e7fd01`.
- **Public asset replay** matches the GitHub size `643216817` bytes and
  SHA-256 `738442f55c9ec35af4781c1720db663a9700b4d50b5c8d33501df93af91fc79c`.
  The package manifest has canonical SHA-256
  `bef0e8ea6ef26d0db16e814e14e46bf6171c92ebeb4c6076c1fbd6c266d7664c`.
- **Clean-room checks** pass the manifest replay, five protocol tests, Ruff,
  `uv lock --check`, and Git LFS verification. GitHub Actions also passes on
  the merged `main` commit `bca576868caa473c4573ad7c0f9902b3594eedd3`.
- **Evidence boundary** is explicit. The receipts retain generating commit
  `6df9c3087a70dbedbffcd1a9c72b484ef09861b7`; v0.3.1 repairs packaging and
  provenance and does not claim a new model evaluation.

The earlier v0.2.0 and pre-v0.2 findings below remain historical records. They
are retained to show the repair sequence and should not be read as active
findings against the v0.3.1 package.

## Historical verdict (`v0.2.0-final`)

All `v0.2.0` protocol, telemetry, provenance, statistical, and licensing repairs
are implemented on clean commit `d027a3b70687c217f55a6db780fa92e8f6f0b576`
(`git_dirty: false`) and fully regenerated across all 5 development seeds and
all 5 held-out seeds on an RTX 4080 GPU:

- **Development matrix (`results/stress_matrix/final_v0.2.0_scale4_dev`)**: 320
  receipts, 120 paired hierarchical bootstrap intervals with Davison-Hinkley
  finite-sample p-values (`min p = 0.000100 > 0`), `audit_receipts.py` **pass**
  (12/12 checks, 0 findings), and `run_final_dev_gate.py` **pass** (12/12
  checks, `final_v0.2.0_scale4_dev_gate.json` SHA-256
  `de9daddf11aac8bfb607114faad913f7802888096718fbe2772edd031d39683a`, **36**
  pytest tests pass in the full repo / unpacked package and **35 passed, 1
  skipped** in source-only checkouts, Ruff pass).
- **Scale-4 vs scale-20 comparison (`results/dev_matrix/v0.2.0_scale4_vs_scale20_comparison.md`)**:
  320 matched keys, 0 scenario-manifest mismatches, `0.0` max absolute TDA
  primary metric delta. Scale 4 improves EuroSAT corruption accuracy/ECE/Brier
  (low-light ECE `-0.0279`, Brier `-0.0171`) and Pet accuracy/Brier across all
  scenarios, with modest ECE tradeoffs (`+0.0020` to `+0.0074`) and slightly
  lower EuroSAT clean/OOD accuracy (`-0.0021` to `-0.0038`) recorded in
  `configs/final_protocol_lock.yaml`.
- **Held-out matrix (`results/heldout_matrix/heldout_ae50615446d3`)**: 80 of 80
  receipts freshly generated from 23 lock-bound pools with `compute_agreement:
  true` (including CIFAR-10 OOD pool, mean agreement `0.8885`), 48 paired
  hierarchical non-inferiority Holm intervals across 16 families (`max Holm
  adjusted p = 0.00015 <= 0.05`), and `accept_heldout.py` **pass** (0
  failures).
- **Independent deep integrity audit (`scripts/verify_release_integrity.py`)**:
  The 3 locked gate scripts (`audit_receipts.py`, `run_final_dev_gate.py`,
  `accept_heldout.py`) remain frozen at `d027a3b7` so both v2 locks stay
  untouched, while `scripts/verify_release_integrity.py` closes their edge-case
  checks in `v0.2.0-final` by independently recomputing all metrics and all 48
  held-out non-inferiority Holm intervals directly from `observations.npz`,
  verifying all 30 dev and 15 held-out unique OOD selection manifests (`45`
  unique manifests total, verified across `120` dev and `30` held-out OOD
  receipts) against split and CIFAR-10 tar.gz test-batch label hashes and
  `observations.npz` OOD IDs, and enforcing lock path containment. To avoid a
  circular self-digest, the packaged pre-lock report snapshot
  `results/dev_matrix/v0.2.0_deep_integrity_audit.{json,md}` (JSON SHA-256
  `7b1db26dd737626fdb9f5a96404cb88bf3e344de0b9411ee4f99d87cb62d38f5`) records
  `"verify_final_lock": false` and is hashed inside
  `configs/final_protocol_lock.yaml`; post-lock verification
  (`scripts/verify_release_integrity.py --verify-final-lock` in `REPRODUCE.md`
  Step 6d and `pytest`'s
  `test_full_release_deep_integrity_passes_when_results_present`) runs with
  `"verify_final_lock": true` and validates `configs/final_protocol_lock.yaml`
  and all 34 listed artifacts with 0 failures.
- **Held-out statistical scope qualifications (H1/M4)**:
  - **Active vs zero-update safe-rejection families**: 10 of 16 families (50
    receipts) actively adapt, whereas 6 of 16 families (30 receipts: `blur_s5`,
    `jpeg_s5`, `noise_s5` × random/dirichlet) are zero-update safe-rejection
    streams (`mean_difference = 0.0`, CI `[0.0, 0.0]`) that trivially hit the
    `1/20001` -> Holm `3/20001 = 0.00015` floor.
  - **Observed active-family delta ranges vs frozen CLIP**: Across the 10
    actively adapting held-out families, gated-minus-frozen mean differences
    are `-0.00068` to `-0.00167` in accuracy (all ten 95% CIs `< 0`),
    `+0.00090` to `+0.01502` in ECE, and `+0.00027` to `+0.01011` in Brier —
    remaining within the locked non-inferiority margins (`-0.01` accuracy,
    `+0.02` ECE/Brier) while reflecting bounded risk-control rather than
    accuracy or calibration gains over frozen CLIP on EuroSAT held-out streams.
  - **Dirichlet OOD duplication**: Under zero OOD updates, Dirichlet OOD known
    metrics identically duplicate `clean` and are not statistically independent
    from `clean`.
  - **Fixed-pool block sharing**: All 5 seed blocks resample the same fixed
    13,500-item EuroSAT held-out target pool (`fixed_13500_eurosat_target_pool`)
    rather than 5 independent target datasets.
  - **Multiplicity scope and estimator**: Holm correction controls `m = 3`
    primary metrics within each family (`within_family_m3`, not across all 16
    families) using an uncentered percentile-bootstrap exceedance floor.
- **Telemetry, provenance & implementation notes (H2/M1/M2/L2/L7)**:
  - `git_dirty: false` and consistent `git_revision` (`d027a3b70687c217f55a6db780fa92e8f6f0b576`)
    across all 400 receipts. Build-host working-copy/`.venv` paths appear
    **only** in the 3 raw CLI gate-runner invocation JSONs
    (`results/dev_matrix/final_v0.2.0_scale4_dev_gate.json`,
    `results/dev_matrix/heldout_v0.2.0_acceptance.json`, and historical
    `results/dev_matrix/final_scale20_dev_gate.json`), whereas the two
    `receipt_audit.json` files contain only relative Windows backslash paths
    (`results\\stress_matrix\\...`), and all 89 tracked files, all 400
    individual `receipt.json` files, `v0.2.0_deep_integrity_audit.{json,md}`,
    and `v0.2.0_scale4_vs_scale20_comparison.{json,md}` contain zero host
    paths.
  - `0` unemitted counterfactual `prediction_change` events across all 240
    gated receipts, `0` pre-first-update prediction changes, and exact `0.0`
    drift and `0.0` prediction-change rate on every zero-update row.
  - `0` gated OOD updates, `0` gated OOD admissions, and `0` gated OOD cache
    occupancy; max drift `0.018850` (dev) and `0.003796` (held-out).
  - `known_inference_adapted_count` records OOD-gate eligibility
    (`ood_score <= ood_threshold`), whereas adapted logits are emitted only
    after at least one known update (`has_updates`). OOD inference routing is
    `0.00%` (Pet dev), `3.54%` mean (EuroSAT dev, `0.00%` OOD prediction
    change), and `17.64%` mean (EuroSAT held-out CIFAR-10, `<= 0.030%` OOD
    prediction change) with zero OOD updates or admissions.
  - `source_calibration.manifest_sha256` records raw split-file SHA-256 in dev
    receipts (`59bc6c3e...` EuroSAT, `7d88ff25...` Pet) vs canonical split JSON
    `manifest_sha256` in held-out receipts (`712d1edc...`); both are verified
    explicitly by `scripts/verify_release_integrity.py`.
  - Dev (`batch_size=16`, `features_sha256` `19ea6d00...`) vs held-out
    (`batch_size=64`, `features_sha256` `d6905fd8...`) fp16 encoding shifts
    calibrated thresholds by `< 3.6e-4` (`confidence_threshold` `0.831772` vs
    `0.831421`) alongside `features_sha256`.
  - `configs/heldout_evaluation_lock.yaml` remains frozen at `status: prepared`
    to preserve its locked canonical `lock_sha256` (`ae506154...`).
- **Final protocol lock (`configs/final_protocol_lock.yaml`, `version: 2`)**:
  canonical `lock_sha256` `899d39077e1411120a5357b2094114002a2733d373a06ff335c5b86d1ad0af90`,
  file SHA-256 `e6e6eb6a38a76eecc98c37a5ae27feb33ed2f7b71581a8735f28b8f0f3aea950`,
  `post_diagnostic_repair: true`.
- **Release package & live verification (`2026-12-24` / `2026-12-26`)**:
  Published at GitHub release `v0.2.0-final` (`id 495931702`, `draft: false`,
  `prerelease: false`, published `2026-12-24T10:08:34Z`), annotated tag object
  `d34cf1e702c10557a33634eacf3bd337c8904407` -> commit
  `89ba93ccdb3a3b00c3f52ad2a9a54d4a3d3570bb` (`0` file differences vs verified
  pre-squash candidate; `0` locked-file changes since `d027a3b7`). Archive
  `artifacts/final_results_v0.2.0_scale4_2026-12-23.zip` (`252,669,876` bytes,
  SHA-256 `bf879060c8116aa7e36a435a5567ddee8fcc27866baf19a8e6400b353ea92054`,
  `PACKAGE_MANIFEST.json` canonical SHA-256
  `3e17e8bd7380ae965107421ad6f0ac3d184d44362bc6227eedb5b055ae894d51`, `944`
  files / `945` ZIP entries) returns public HTTP `200` with matching digest;
  `git lfs fsck` passes cleanly; independent clean-room verification (`89/89`
  dual-EOL parity, `86/86` packaged tracked byte-identity, all 4 unpacked
  fail-closed audits PASS) and fresh read-only Goldfish audit (`GO`, `0
  Critical, 0 High`) passed prior to publication.
- **Post-`v0.2.0-final` maintenance backlog (`v0.2.1` / `v0.3.0`, non-blocking)**:
  - Extend `scripts/verify_release_integrity.py` to check held-out
    `summary.{csv,json}` and dev `summary.json` row-for-row receipt parity and
    recompute `ood_auroc`/`ood_fpr95` directly from `observations.npz`.
  - In the next lock cycle (`v0.3.0`), serialize repo-relative POSIX paths and
    command basenames (`python`, `ruff`) in `run_final_dev_gate.py`,
    `accept_heldout.py`, and `audit_receipts.py`, close their edge-case guards,
    add library-level `is_relative_to` containment checks in `provenance.py` and
    `protocol.py`, and add direct unit tests for `build_release_package.py` and
    the locked gate scripts.
- **Historical `v0.1.1-final` traceability**: Tag `v0.1.1-final`
  (`36584de2c1bd90bfc6fee1dd7646fb527509f254`) and archive
  `artifacts/final_results_scale4_2026-12-23.zip` (`ecf6f0a3...`) remain
  untouched with a published release erratum and are superseded by `v0.2.0-final`.

> [!NOTE] Historical / Superseded Record
> The sections below preserve the pre-`v0.2.0` (`v0.1.x` and pre-`v0.1.0`) audit
> history verbatim for traceability. They are superseded by the `v0.2.0-final`
> verdict above.

## Verdict (v0.1.x historical)

The versioned development protocol has a completed scale-20 baseline, a
scale-4 diagnostic run, and a repaired change-or-safe-rejection contract. The
official CIFAR-10 Python archive is verified, extracted, and hash-recorded in
the held-out lock. The repaired locked held-out evaluator completed 80 of 80
receipts in
`results/heldout_matrix/heldout_change_or_safe_reject_d5718181a71f`.

The full repaired scale-4 development stress run completed 320 receipts in
`results/stress_matrix/final_scale4_repaired_protocol_v1`. Its paired interval
summary, receipt audit, and final development gate all pass. The locked
scale-4 versus scale-20 comparison is recorded in
`results/dev_matrix/scale4_vs_scale20_comparison.md`.

Scale 4 is the selected final setting under
`configs/final_protocol_lock.yaml`. The lock self-hash is
`3a5247486a0c1706596ae44b1fe8f776c196313eeca899963d2c124996ada1be`. The
archival package is `artifacts/final_results_scale4_2026-12-23.zip` and its
manifest covers the copied files and hashes.

The repaired held-out acceptance audit is **pass** and remains fail-closed.
Structural provenance, receipt completeness, denominators, target-label
policy, metric margins, and OOD safety pass. Blur, JPEG, and noise use the
safe-rejection branch because every known item was rejected before adaptation
and those streams contain no OOD items. Clean, low-light, and contaminated OOD
rows still meet the ordinary prediction-change requirement. All held-out OOD
rows record zero updates, zero admissions, and zero cache occupancy.

The machine-readable report is
`results/dev_matrix/heldout_acceptance_change_or_safe_reject.json`, with the
companion report at
`results/dev_matrix/heldout_acceptance_change_or_safe_reject.md`. The policy
change was made after diagnosing the prior held-out receipts, so this is a
repaired protocol result rather than a pre-registered confirmation.

## Current repair slice

The current lock now fixes the source and target manifests, hashes every OOD
selection, verifies true Dirichlet ordering and explicit OOD interleaving, and
rejects reduced locked runs. Each immutable run directory carries stream item
IDs, source-calibration feature hashes, threshold-artifact hashes, action
telemetry, timing, and sidecar hashes. Clean streams are part of the locked
development matrix so gated results are checked against frozen CLIP directly.

The paired interval contract declares fixed-trajectory item resampling and
applies Holm correction within each dataset, scenario, and order family. OOD
intervals declare evaluation-item resampling and remain detector summaries
rather than method claims.

`configs/heldout_evaluation_lock.yaml` is a prepared, fail-closed contract tied
to the current development lock. It requires the held-out EuroSAT partition,
source-only calibration, zero OOD updates or admissions for gated, zero OOD
cache occupancy, complete acceptance fields, and the explicit
change-or-safe-rejection policy. The CIFAR-10 source artifact is present and
hash-verified. The repaired acceptance audit reports 80 of 80 receipts with no
failures. The earlier scale-4 audit remains the diagnostic artifact for the
unconditional no-change failure.

The final coherent development run is
`results/stress_matrix/final_scale20_dev_v4`. It has 320 method receipts and
120 interval records. `receipt_audit.json` passes all 12 checks with zero
errors, findings, or blocking findings. The final gate report is
`results/dev_matrix/final_scale20_dev_gate.json`, and all 12 gate checks pass.
The repaired EuroSAT Dirichlet seed 23 clean accuracy delta is -0.005608
against the -0.010000 bound. Gated OOD updates, admissions, and cache
occupancy remain zero, 150 rows meet the prediction-change requirement, and
maximum prototype drift is 0.01885 against the 0.02 bound.

The OpenCLIP pool cache is prepared by isolated workers with fixed index-order
concatenation. This operational change addresses the host memory ceiling while
preserving the locked model, prompts, splits, and stream inputs.

The scale-4 configuration was selected from a development-only severity-5
sweep. It reduced held-out low-light accuracy, ECE, and Brier regressions to
within the locked margins without changing OOD rejection behavior. The prior
held-out audit exposed that severe corruption could be safely rejected yet
still fail an unconditional prediction-change check. The repaired contract
requires prediction changes after any known admission and allows a no-change
receipt only when every known item was rejected before adaptation and no OOD
items are present. An earlier scale-4 stress attempt was stopped during
corruption encoding and is retained as an incomplete immutable artifact. The
later full rebuild completed under
`results/stress_matrix/final_scale4_repaired_protocol_v1` and is the current
scale-4 development result.

The held-out feature pools are under
`.cache/heldout_pool_encodes/eurosat`. Each pool has a sidecar recording the
held-out lock hash, split identity, item count, item-ID digest, and NPZ hash.
The first monolithic evaluator stopped after 29 receipts without a Python
exception. It was retained as an incomplete immutable attempt. The isolated
workers and feature-only evaluator were used for the complete run and avoided
that long-lived process failure.

## Repair status after bounded telemetry rerun

The bounded development matrix was rerun after the TDA telemetry repair. It
contains 32 rows with fixed seeds 17 and 23, random and Dirichlet orders, clean
and blur streams, and clean or 20% cross-domain contamination. TDA now retains
stream item IDs in both caches and reports known/OOD insertions, evictions,
prediction changes, and final cache provenance. The metric mask is used only
after processing for these evaluation fields.

This closes the earlier missing-TDA-telemetry implementation gap. It does not
make TDA OOD-safe. TDA inserted OOD items and retained OOD cache entries on all
16 contaminated bounded rows, while the repaired gated method recorded zero
OOD updates in that bounded run.

The locked stress matrix has now been regenerated with all five locked seeds.
It contains 280 receipts and 108 paired-interval records. The receipt audit
passes all eleven checks with zero blocking findings and zero remaining
findings. The lock and receipt provenance checks validate the config, protocol
code, split manifest, runtime, and observation sidecars. The TDA telemetry
check confirms that known/OOD insertion, eviction, and final cache provenance
counts are internally consistent across all 140 TDA receipts. Gated receipts
now include known/OOD admission, update, rejection, and prediction-change
fields. TDA retained OOD cache entries on all 60 contaminated receipts.

The paired intervals now use `paired_hierarchical_bootstrap` with five
dataset/scenario/order/seed blocks and shared within-block known-target item
resampling. The interval contract is recorded in
`configs/evaluation_lock.yaml` and the 108 records are in
`results/stress_matrix/17_23_29_31_37/paired_intervals.csv`.

## Review coverage

- Local receipt audit over 280 stress receipts
- Carbon High AGY independent review
- Neon XHigh AGY independent review
- AGY Carbon Orchestrator synthesis
- Fresh read-only EGM design and codebase-detail reviews launched by the
  Orchestrator
- Source inspection of all runners, adaptation modules, metrics, tests,
  configuration locks, proposal, and the pinned TTA-VLM reference

## Local audit result

The regenerated audit passes evaluation-lock provenance, receipt and
observation-sidecar provenance, JSON parsing, locked receipt completeness,
schema presence, metric ranges, method-specific known/OOD action telemetry,
TDA known/OOD telemetry consistency, summary parity, paired base metrics, and
shared OOD metric invariance. It reports no findings and no blocking findings.

The generated artifacts are

- `results/stress_matrix/17_23_29_31_37/receipt_audit.json`
- `results/stress_matrix/17_23_29_31_37/receipt_audit.md`
- `results/stress_matrix/17_23_29_31_37/receipt_audit_risk_summary.csv`

## Blocking findings

### P0 adaptation degeneracy

`require_prediction_consistency: true` makes gated top-1 predictions equal to
the frozen model by construction. Prototype updates still move image features
directly into text prototypes, which creates a cross-modal hubness failure.
The current gated accuracy result is therefore a frozen-model no-op with extra
state and compute.

### P0 OOD calibration leakage and poisoning

The stress runner fits the OOD threshold with the full future OOD pool and then
samples evaluation OOD items from that same pool. TDA updates its caches on OOD
items unconditionally. Gated adaptation also admits OOD items on EuroSAT, with
adaptation rate and prototype drift increasing as contamination rises.

### P0 stream protocol defect

The current `dirichlet` implementation only samples a class permutation and
concatenates class blocks. Its alpha parameter has no effect. OOD label `-1`
is treated as a class, so OOD items form one contiguous burst.

### P0 split and inference protocol defects

EuroSAT source and target splits change with the stream seed. This mixes split
variance with stream-order variance. OOD detector scores are computed before
adaptation and copied to both methods, so they do not measure method-specific
OOD preservation.

### P1 statistical and provenance defects

The paired interval and evaluation-lock provenance findings are resolved. The
intervals use shared known-item observation sidecars within five seed-stream
blocks. The lock hashes the resolved config, protocol source files, split
manifest, and runtime, and the runners verify it before execution. Receipts
carry calibration thresholds, stream contracts, provenance, and observation
sidecar hashes. Held-out receipts still need the final deployment-specific
acceptance fields before publication claims.

### P1 fairness and observability defects

The flat summary now includes samples and prototype drift. Gated stress
receipts report known/OOD admission, update, rejection, and prediction-change
telemetry. TDA receipts include update and cache provenance telemetry. Shared
embedding OOD AUROC and FPR95 remain detector metrics, and method-specific
action fields accompany them. The upstream TTA-VLM snapshot also needs a
separate license and provenance review before publication claims.

One review nuance is important. In-domain target labels are not passed directly
to `calibrate_gate` inside a single run. The confirmed leakage comes from
seed-varying source/target splits and supervised OOD threshold fitting on the
future OOD pool.

## Required repair order

1. Freeze canonical splits and prompt mappings. Remove hardcoded cache paths,
   declare Pillow, and make corruption seeds collision-free.
2. Implement true temporal Dirichlet slots and explicit OOD interleaving.
3. Replace cross-modal EMA with modality-consistent, logit-bounded adaptation.
   Separate update admission from inference routing and use source-only
   calibration.
4. Enforce a versioned lock with config hashes, immutable run directories,
   known/OOD denominators, per-item decisions, thresholds, provenance, latency,
   memory, and cache provenance.
5. Replace the five-seed scalar bootstrap with paired block or hierarchical
   inference, report exact seed summaries, add Holm correction, and expand
   regression tests.

## Stop conditions

Do not run held-out evaluation until all of the following hold on development
data

- gated predictions can change without prototype collapse
- no target or evaluation-OOD items enter threshold calibration
- fixed splits are disjoint and invariant across stream seeds
- Dirichlet alpha changes stream statistics and OOD items are interleaved
- known and OOD update counts are separately reported
- the new audit passes with no high-severity finding

The current clean and stress matrices remain useful as exploratory diagnostics.
They should not be presented as the final risk-control result.
