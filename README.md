# Risk-Controlled Test-Time Adaptation

This repository implements the research proposal in
`IEEE_Risk_Controlled_TTA_VLM_Research_Proposal.md`.

The first milestone is a reproducible local pilot on the RTX 4080 laptop. It
uses a frozen CLIP ViT-B/16 model, two torchvision datasets, deterministic
non-IID streams, and a prototype-adaptation method with explicit safety gates.

## Current decisions

- Primary implementation model: OpenCLIP `ViT-B-16` with OpenAI weights and
  `force_quick_gelu=true` to match the checkpoint's activation behavior
- Initial datasets: Oxford-IIIT Pet and EuroSAT
- Initial OOD source: images from the other pilot domain, held out from adaptation
- First baseline: frozen zero-shot CLIP
- Second baseline: the official TTA-VLM prototype-shifting implementation,
  adapted through a local wrapper after its behavior is inspected
- Target hardware: NVIDIA RTX 4080 Laptop GPU with 12 GB VRAM
- Runtime: Python 3.13, PyTorch 2.7.0 with CUDA 12.8 wheels
- Data and model caches: D: drive only

The external TTA-VLM repository is kept as a local reference under
`external/tta-vlm` and is ignored by Git. Its current snapshot is recorded in
`BUILD_PLAN.md`.

## Local commands

```powershell
$env:UV_CACHE_DIR = 'D:\Aenv\pro 4\.cache\uv'
.\.venv\Scripts\Activate.ps1
python -m rctta.cli --config configs\pilot.yaml
pytest
ruff check .
```

The locked five-seed stress evaluation can be run with no sample limit

```powershell
python scripts\run_stress_matrix.py
python scripts\summarize_stress.py `
  --summary results\stress_matrix\17_23_29_31_37\summary.csv `
  --output results\stress_matrix\17_23_29_31_37\paired_intervals
python scripts\audit_receipts.py `
  --receipts-root results\stress_matrix\<run_id> `
  --summary results\stress_matrix\<run_id>\summary.csv `
  --output results\stress_matrix\<run_id>\receipt_audit
```

It writes per-method receipts and the validated stress matrix under one
immutable `results\stress_matrix\<run_id>` directory. The run refuses partial
seed, dataset, or order selections.

After summarizing and auditing, run the final development gate with

```powershell
python -m scripts.run_final_dev_gate `
  --summary results\stress_matrix\<run_id>\summary.csv
```

No held-out stream should be launched until this gate passes. The prepared
held-out contract and fail-closed acceptance audit are in
`configs\heldout_evaluation_lock.yaml` and `scripts\accept_heldout.py`.

The completed scale-20 development baseline is in
`results\stress_matrix\final_scale20_dev_v4`. The current configuration uses
residual scale 4, selected by a severity-5 source-calibrated development
sweep. The bounded scale-4 matrix keeps OOD updates and admissions at zero.
The CIFAR-10 OOD artifact is prepared and hash-recorded. The prior scale-4
held-out run remains an immutable diagnostic artifact. The repaired evaluator
generated all 80 receipts in
`results\heldout_matrix\heldout_change_or_safe_reject_d5718181a71f`.

The repaired held-out acceptance audit is at
`results\dev_matrix\heldout_acceptance_change_or_safe_reject.json`. It passes
all 80 receipts. Severe blur, JPEG, and noise use the explicit safe-rejection
branch because all known items were rejected before adaptation and no OOD items
are present. OOD updates, admissions, and cache occupancy remain zero. This
policy repair was made after diagnosing the prior held-out run, so it is not a
pre-registered confirmation.

The full repaired scale-4 development run is
`results\stress_matrix\final_scale4_repaired_protocol_v1`. It contains 320
receipts, 120 paired interval records, a passing receipt audit, and a passing
final development gate. The comparison against the locked scale-20 baseline is
in `results\dev_matrix\scale4_vs_scale20_comparison.md`.

Scale 4 is locked as the final setting in
`configs\final_protocol_lock.yaml`. The packaged results are in
`artifacts\final_results_scale4_2026-12-23.zip`, with the unpacked package
directory beside it.

The held-out run command is

```powershell
python -m scripts.run_heldout --run-id <immutable-run-id>
python -m scripts.accept_heldout `
  --receipts-root results\heldout_matrix\<immutable-run-id> `
  --output results\dev_matrix\heldout_acceptance_final
```

The audit exits with status 1 when a high-severity telemetry or protocol
finding remains, even when the structural receipt checks pass.

No target labels are used during adaptation. Labels are used only for source
calibration and final evaluation.

