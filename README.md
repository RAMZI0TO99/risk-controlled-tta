# Risk-Controlled Test-Time Adaptation

This repository implements a risk-controlled vision-language test-time
adaptation protocol. The locked evaluation uses frozen OpenCLIP `ViT-B-16`,
source-only calibration, fixed dataset splits, random and Dirichlet streams,
explicit OOD update gates, paired hierarchical non-inferiority testing with
within-family Holm multiplicity control, and receipt-level provenance.

## Corrected release (`v0.3.2`)

Use [v0.3.2](https://github.com/RAMZI0TO99/risk-controlled-tta/releases/tag/v0.3.2)
for standalone reproduction. It includes the six Python files omitted
from the v0.3.1 ZIP and retains the original evaluation evidence.

- **Release tag** `v0.3.2` at commit `9faf20cdca6d721fc11ee9dc60e20cb6f1d2dd1a`
- **Source tag** `v0.3.0` at commit `2dddf41d20ced541d51cd912c39167768a087453`
- **Maintenance lock** `configs/v0.3.1_heldout_lock.yaml`
- **Maintenance lock canonical SHA-256** `2b742ac0e3573ecbf84ef8990ceccdc1a6eb21356ed708cae36e8850a4531f2f`
- **Maintenance code SHA-256** `88a0b2b04cd156433ccdc3b3eeb6995fc0dffd77f611f874ce24ca3153e7fd01`
- **Release archive** `v0.3.2_heldout_cifar100_maintenance_2026-12-26.zip`
- **Release archive SHA-256** `9f43b1cede297b75f47ff2f295e4ba4f3cfa3a7dfad65c9ce6489fe363b1dbfa`
- **Release archive size** `643,232,891` bytes
- **Package manifest canonical SHA-256** `59b170f91fff951a6d98e43b363ace0d463682d125808cf3b14cdff342815f04`
- **Held-out evidence** 80 receipts and 48 paired intervals
- **Live Phase 2 audit** 8/8 checks passed with 0 errors

The v0.3.2 archive excludes raw datasets and model weights. CIFAR-100 is
materialized separately and verified against SHA-256
`85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`.
The receipts retain the original generating commit
`6df9c3087a70dbedbffcd1a9c72b484ef09861b7`. No new model evaluation was run
for this maintenance package.

Follow [the corrected reproduction guide](REPRODUCE_V0.3.2.md) to replay
the public package. The [v0.3.2 live audit](https://github.com/RAMZI0TO99/risk-controlled-tta/blob/8ddf8e15ed33f6c9016916d96aa27b33f38c6f69/PHASE2_LIVE_AUDIT_v0.3.2.md)
records the download checks. The [v0.4 development decision](V0.4_REVIEW_PACKET.md)
keeps the new held-out evaluation closed.

## Historical final release (`v0.2.0-final`)

The historical release record is
[v0.2.0-final](https://github.com/RAMZI0TO99/risk-controlled-tta/releases/tag/v0.2.0-final)
(published `2026-12-24T10:08:34Z`). Branch `main` carries post-release
documentation updates ahead of the frozen `v0.2.0-final` tag
(`89ba93ccdb3a3b00c3f52ad2a9a54d4a3d3570bb`); clean-room byte-identity checks
against packaged tracked files must clone `--branch v0.2.0-final` (see
`REPRODUCE.md` Step 1).

- **Selected setting** `visual_residual_scale=4.0`, `max_logit_delta=1.0`
- **Annotated release tag** `v0.2.0-final` (tag object `d34cf1e702c10557a33634eacf3bd337c8904407` -> commit `89ba93ccdb3a3b00c3f52ad2a9a54d4a3d3570bb`)
- **Receipt-generating source commit** `d027a3b70687c217f55a6db780fa92e8f6f0b576` (`git_dirty: false` in all 400 receipts; `0` locked-file changes between `d027a3b7` and `89ba93cc`)
- **Final protocol lock** `configs/final_protocol_lock.yaml` (`version: 2`)
- **Final protocol lock file SHA-256** `e6e6eb6a38a76eecc98c37a5ae27feb33ed2f7b71581a8735f28b8f0f3aea950`
- **Final protocol canonical hash** `899d39077e1411120a5357b2094114002a2733d373a06ff335c5b86d1ad0af90`
- **Development lock file SHA-256** `64548da3857524611c125f8a5f8a23c27fe2995b65125318cf42adb5b266b657`
- **Development lock canonical hash** `6be55e736b1a8f037b62bed0e8c76ba6815f1ceb1743009eb4a0fcc7e3efb828`
- **Held-out lock file SHA-256** `54c2fed48b895bf079a66a5bf10383dab596014341c2021e1ffcb02b3dcccd6f`
- **Held-out lock canonical hash** `ae50615446d36f291498235383fd392b40f8c43fc03c72837eb058333777207c`
- **Results archive** `artifacts/final_results_v0.2.0_scale4_2026-12-23.zip` (`252,669,876` bytes, SHA-256 `bf879060c8116aa7e36a435a5567ddee8fcc27866baf19a8e6400b353ea92054`)
- **Package manifest (`PACKAGE_MANIFEST.json`) canonical SHA-256** `3e17e8bd7380ae965107421ad6f0ac3d184d44362bc6227eedb5b055ae894d51` (`944` manifest files / `945` ZIP entries)
- **Development stress summary SHA-256** `7c54f0a0228406c6ed3d10e457f93797c402d53947ca849537636364fc128172`
- **Development paired intervals SHA-256** `3cec107ec83827a659ca6e35e9b7f94b30a2de2c378ec7e94aba52a16d9fa52d`
- **Development receipt audit SHA-256** `bce852f028b88b273c435e9f09682f934885c14e5f711dae7586a774fa532556`
- **Final development gate SHA-256** `de9daddf11aac8bfb607114faad913f7802888096718fbe2772edd031d39683a`
- **Held-out summary SHA-256** `a491c0b6d94263b694408b0b634b090946bd9e1a1f86ebb55daaf3c8eb9a0930`
- **Held-out paired intervals SHA-256** `09275382b007ab869fd5e122473d82c0146d215e258aa11cae392dd4cc79849f`
- **Held-out acceptance SHA-256** `6598738cd4ef0bdac6a257c165212386bdaef669234923860c1b659f10bc3152`
- **Deep integrity audit JSON SHA-256** `7b1db26dd737626fdb9f5a96404cb88bf3e344de0b9411ee4f99d87cb62d38f5`
- **Scale-4 vs scale-20 comparison SHA-256** `ac94d692e33a33b3b3f979ddba8f5781526dc0a8d8464477a96c3c3f77f610f7`

The release archive contains the locked source, license, `.gitattributes`,
documentation, configuration locks, split/selection manifests, all 320
development receipts, all 80 held-out receipts, paired intervals, audits,
gates, deep integrity audit report, and `PACKAGE_MANIFEST.json`.

## Maintenance release (`v0.2.1`)

The `v0.2.1` maintenance release preserves the `v0.2.0-final` protocol lock
and its 400 receipt evidence. It hardens `scripts/verify_release_integrity.py`
with explicit development and held-out summary schemas, full CSV/JSON parity
checks, and direct recomputation of development OOD metrics from receipt
sidecars. The maintenance regression suite contains 39 tests and the package
includes `V0.2.1_MAINTENANCE.md` with the audit scope, commands, results, and
deferred protocol-level work.

## v0.3 protocol cycle

The v0.3.0 cycle started on the `codex/v0.3.0-bootstrap` branch. The new
`configs/v0.3.0_protocol_lock.yaml` and
`scripts/bootstrap_clean_room.py` make external model and dataset acquisition
hash-verified, relative-path based, and reproducible from a clean checkout.
The bootstrap procedure and current verification are documented in
`V0.3.0_BOOTSTRAP.md`. The bounded CIFAR-100 development run is documented in
`V0.3.0_BOUNDED_MATRIX.md`, including its 160-receipt audit. The v0.3 held-out
lock, pool commands, five-seed evaluator, and receipt audit are documented in
`V0.3.0_HELDOUT.md`. That audit covers 80 receipts and 48 paired intervals with
zero gated OOD updates, admissions, or cache occupancy. The v0.3.1 maintenance
lock and the corrected package replay are documented in
`V0.3.1_MAINTENANCE.md` and `REPRODUCE_V0.3.2.md`. The v0.2.1 tag and its
frozen evidence remain unchanged.

## Verified results (`v0.2.0-final`)

- The regenerated development matrix (`results/stress_matrix/final_v0.2.0_scale4_dev`)
  contains 320 receipts and 120 paired hierarchical bootstrap interval records
  with Davison-Hinkley finite-sample p-values (`min p = 0.000100 > 0`).
- `scripts/audit_receipts.py` passes all 12 checks with zero findings
  (`git_dirty: false`, single commit `d027a3b70687c217f55a6db780fa92e8f6f0b576`).
- `scripts/run_final_dev_gate.py` passes all 12 checks.
- Held-out evaluation (`results/heldout_matrix/heldout_ae50615446d3`) passes 80
  of 80 receipts under `scripts/accept_heldout.py` (0 failures), with 48
  paired hierarchical non-inferiority intervals across 16
  `(dataset, scenario, stream_order)` families (`max Holm-adjusted p = 0.00015 <= 0.05`;
  see statistical scope qualifications below).
- Independent deep verification (`scripts/verify_release_integrity.py`) passes
  all 3 sub-audits with 0 failures: the packaged pre-lock report snapshot
  `results/dev_matrix/v0.2.0_deep_integrity_audit.{json,md}` runs with
  `"verify_final_lock": false` so it can be hashed inside
  `configs/final_protocol_lock.yaml` without a circular self-digest, while
  post-lock verification (`scripts/verify_release_integrity.py --verify-final-lock`
  in `REPRODUCE.md` Step 6d and `pytest`'s
  `test_full_release_deep_integrity_passes_when_results_present`) runs with
  `"verify_final_lock": true` and validates `configs/final_protocol_lock.yaml`
  plus all 34 listed artifacts with 0 failures. Together they verify lock/path
  containment, direct metric and 48-interval non-inferiority Holm recomputation
  from `observations.npz`, all 30 dev and 15 held-out unique OOD selection
  manifests (`45` unique manifests total, verified across `120` dev and `30`
  held-out OOD receipts) against split/CIFAR-10 label hashes, and H2/L7
  telemetry across all 400 receipts.
- Emitted-only `prediction_change` telemetry records zero unemitted
  counterfactual prediction changes across all 240 gated receipts (160 dev + 80
  held-out), zero pre-first-update prediction changes, and exact `0.0` drift
  and `0.0` prediction change on every zero-update receipt.
- CIFAR-10 held-out OOD pools are encoded with `compute_agreement: true`
  (mean agreement `0.8885`), while OOD updates, OOD admissions, and OOD cache
  occupancy remain strictly zero for the gated method in every receipt.
- The test suite passes **36 pytest tests** in the full repository / unpacked
  release package (**35 passed, 1 skipped** in a source-only Git checkout where
  `results/` is absent), and Ruff passes cleanly.

Primary evidence paths:

- `results/stress_matrix/final_v0.2.0_scale4_dev/summary.csv`
- `results/stress_matrix/final_v0.2.0_scale4_dev/paired_intervals.csv`
- `results/stress_matrix/final_v0.2.0_scale4_dev/receipt_audit.json`
- `results/dev_matrix/final_v0.2.0_scale4_dev_gate.json`
- `results/dev_matrix/v0.2.0_scale4_vs_scale20_comparison.md`
- `results/heldout_matrix/heldout_ae50615446d3/summary.csv`
- `results/heldout_matrix/heldout_ae50615446d3/paired_intervals.csv`
- `results/dev_matrix/heldout_v0.2.0_acceptance.json`
- `results/dev_matrix/v0.2.0_deep_integrity_audit.json`

### Scale-4 vs scale-20 development tradeoffs

Relative to the historical scale-20 baseline (`final_scale20_dev_v4`, 320
matched rows, 0 manifest mismatches, `0.0` max absolute TDA primary delta):

- **EuroSAT corruptions**: scale 4 improves accuracy, ECE, and Brier on blur,
  JPEG, and low-light (low-light accuracy `+0.0098`, ECE `-0.0279`, Brier
  `-0.0171`; JPEG accuracy `+0.0081`, ECE `-0.0193`, Brier `-0.0084`); noise
  is zero-update in both settings (`0.0000` delta).
- **EuroSAT clean & OOD**: scale 4 trades slightly lower accuracy (`-0.0021` to
  `-0.0038`) and higher ECE (`+0.0060` to `+0.0074`) for better Brier
  (`-0.0029` to `-0.0036`).
- **Oxford-IIIT Pet (all 8 scenarios)**: scale 4 improves accuracy (`+0.0017`
  to `+0.0061`) and Brier (`-0.0011` to `-0.0071`) while ECE is slightly higher
  (`+0.0020` to `+0.0065`).
- Both settings keep gated OOD updates, admissions, and cache occupancy at zero
  and max prototype drift at `0.018850 <= 0.02`.

### Post-diagnostic held-out policy and statistical scope

Held-out acceptance uses the explicit `change_or_safe_rejection` policy
(`post_diagnostic_repair: true`). Because this rule was introduced after
diagnosing the earlier held-out run, it is documented as a post-diagnostic
protocol repair rather than a preregistered confirmation. Five statistical
qualifications apply to the held-out non-inferiority result (`max Holm p = 0.00015`):

1. **Active vs zero-update safe-rejection families**: 10 of the 16 families (50
   receipts: `clean`, `low_light_s5`, `ood_05`, `ood_10`, `ood_20` across
   random/dirichlet) actively adapt, whereas 6 of the 16 families (30 receipts:
   `blur_s5`, `jpeg_s5`, `noise_s5` across random/dirichlet) are zero-update
   safe-rejection streams (`mean_difference = 0.0`, CI `[0.0, 0.0]`) that
   trivially attain the `1/20001` -> Holm `3/20001 = 0.00015` finite-sample
   exceedance floor.
2. **Dirichlet OOD duplication**: Because gated OOD updates are strictly zero,
   Dirichlet OOD streams (`ood_05`, `ood_10`, `ood_20`) have known-item metrics
   that identically duplicate `clean` and are not statistically independent from
   `clean`.
3. **Fixed-pool block sharing**: All 5 seed blocks resample the same fixed
   13,500-item EuroSAT held-out target pool (`fixed_13500_eurosat_target_pool`,
   trajectory resampling across stream seeds) rather than 5 independent target
   datasets.
4. **Multiplicity scope and p-value estimator**: Holm adjustment controls
   `m = 3` primary metrics (`accuracy`, `ece`, `brier`) **within each family**
   (`within_family_m3`, not across all 16 families), and raw p-values are
   computed via an uncentered percentile-bootstrap exceedance floor
   `(exceedances + 1) / (20000 + 1)`.
5. **Observed active-family effect sizes vs frozen CLIP**: Across the 10
   actively adapting held-out families, gated-minus-frozen mean differences are
   `-0.00068` to `-0.00167` in accuracy (all ten 95% CIs `< 0`), `+0.00090` to
   `+0.01502` in ECE, and `+0.00027` to `+0.01011` in Brier — remaining within
   the locked non-inferiority margins (`-0.01` accuracy, `+0.02` ECE/Brier)
   while reflecting bounded risk-control rather than accuracy or calibration
   gains over frozen CLIP on EuroSAT held-out streams.

### OOD inference routing vs update-admission safety

Prototype updates and inference routing are separated. Across all 400 dev and
held-out receipts, gated **OOD updates, OOD admissions, and OOD cache occupancy
are strictly zero**. At inference time, items whose embedding OOD score falls
at or below the source-calibrated `ood_threshold` are eligible for adapted-head
routing (`inference_adapted`), and adapted logits are emitted only once at least
one known update has occurred (`has_updates`):

- Oxford-IIIT Pet dev OOD streams: `0.00%` of OOD items routed to adapted inference (`0.00%` OOD prediction-change rate).
- EuroSAT dev OOD streams: `3.54%` mean (`4.02%` max) of OOD items routed to adapted inference (`0.00%` OOD prediction-change rate).
- EuroSAT held-out CIFAR-10 OOD streams: `17.64%` mean (`19.97%` max) of OOD items routed to adapted inference (`0.003%` mean, `0.030%` max OOD prediction-change rate).

## Historical traceability & `v0.1.1-final` erratum

Tag `v0.1.1-final` (`36584de2c1bd90bfc6fee1dd7646fb527509f254`) and its frozen
archive `artifacts/final_results_scale4_2026-12-23.zip`
(SHA-256 `ecf6f0a32a97a60c1dd5d658fedb3aeed0803b29f0b13505b0ce212295a677ef`,
`213,148,518` bytes) remain untouched for historical traceability and carry a
published release erratum. `v0.2.0-final` supersedes `v0.1.1-final` with
regenerated receipts, emitted-only `prediction_change` telemetry, exact
zero-update drift, complete lock `code_files` (`adaptation.py`, `metrics.py`),
`git_dirty` and relative `config_path` provenance, CIFAR-10 OOD agreement,
paired hierarchical non-inferiority Holm p-values, independent deep integrity
verification (`scripts/verify_release_integrity.py`), portable cache paths,
Pillow dependency pinning, and MIT licensing.

## External datasets and model weights

This repository and its release archives do **not** redistribute raw datasets
(Oxford-IIIT Pet, EuroSAT, CIFAR-10, CIFAR-100) or OpenCLIP weights. Their required paths,
sources, and SHA-256 digests are pinned in the reproduction guides and in the
evaluation locks:

- OpenCLIP `ViT-B-16` (`openai`, `timm/vit_base_patch16_clip_224.openai`):
  SHA-256 `4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f`
- Official CIFAR-10 Python archive (`cifar-10-python.tar.gz`):
  SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`
- Official CIFAR-100 Python archive (`cifar-100-python.tar.gz`):
  SHA-256 `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`

## Reproduction

Follow [REPRODUCE_V0.3.2.md](REPRODUCE_V0.3.2.md) to verify `v0.3.2` in a clean-room
checkout and fresh Python environment. It verifies the release ZIP against its
GitHub Release digest, checks `PACKAGE_MANIFEST.json` and all packaged files,
materializes CIFAR-100 with its locked SHA-256, runs the protocol tests and
Ruff, and replays the held-out receipt audit. The historical v0.2.0 procedure
remains in [REPRODUCE.md](REPRODUCE.md).

## Project documents

- [REPRODUCE.md](REPRODUCE.md) — Clean-room verification procedure for `v0.2.0-final`.
- [REPRODUCE_V0.3.2.md](REPRODUCE_V0.3.2.md) — Corrected verification procedure for `v0.3.2`.
- [AUDIT.md](AUDIT.md) — Scientific, receipt, and protocol audit record.
- [STATUS.md](STATUS.md) — Implementation and evidence state.
- [V0.2.1_MAINTENANCE.md](V0.2.1_MAINTENANCE.md) — Post-release audit-hardening
  work and verification record.
- [V0.3.0_BOOTSTRAP.md](V0.3.0_BOOTSTRAP.md) — v0.3.0 protocol-cycle bootstrap
  contract and clean-room verification.
- [V0.3.0_HELDOUT.md](V0.3.0_HELDOUT.md) — v0.3.0 CIFAR-100 held-out lock,
  pool commands, five-seed evaluator, and audit results.
- [V0.3.1_MAINTENANCE.md](V0.3.1_MAINTENANCE.md) — v0.3.1 packaging repair,
  provenance restamp, and local audit commands.
- [PHASE2_LIVE_AUDIT_v0.3.1.md](PHASE2_LIVE_AUDIT_v0.3.1.md) — Public v0.3.1
  asset replay and live Phase 2 verification.
- [BUILD_PLAN.md](BUILD_PLAN.md) — Build plan and engineering decisions.
- [IEEE_Risk_Controlled_TTA_VLM_Research_Proposal.md](IEEE_Risk_Controlled_TTA_VLM_Research_Proposal.md) — Research proposal.
- [LICENSE](LICENSE) — MIT License.

## Local development

The project targets Python 3.13 and uses `uv` with the pinned `uv.lock`:

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.cache\uv'
uv sync --frozen --group dev
uv run pytest
uv run ruff check .
```

Full matrix reruns require the external datasets, the pinned OpenCLIP weight,
and a CUDA-capable GPU.

## License and baseline attribution

This project is licensed under the [MIT License](LICENSE) (`Copyright (c) 2026
Ramzi Alashmali`).

The online TDA baseline in `src/rctta/tta_vlm_adapter.py` is an independent
clean-room PyTorch implementation of the Training-Free Dynamic Adapter (TDA)
positive/negative cache equations (Karmanov et al., CVPR 2024) using the online
evaluation parameterization studied in TTA-VLM (Sheng et al., NeurIPS 2025).
The third-party `external/tta-vlm` reference repository is not redistributed
with this project.

## Safety boundaries

- No target labels are used during adaptation or calibration.
- Calibration thresholds are strictly source-only.
- OOD items cannot update gated prototypes or occupy gated caches.
- All evaluation locks, observation sidecars, and receipt hashes are verified
  fail-closed (`scripts/audit_receipts.py`, `scripts/accept_heldout.py`,
  `scripts/run_final_dev_gate.py`, and `scripts/verify_release_integrity.py`).
