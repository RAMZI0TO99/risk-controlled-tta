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

The locked five-seed stress evaluation can be run with

```powershell
python scripts\run_stress_matrix.py
python scripts\summarize_stress.py `
  --summary results\stress_matrix\17_23_29_31_37\summary.csv `
  --output results\stress_matrix\17_23_29_31_37\paired_intervals
python scripts\audit_receipts.py `
  --receipts-root results\stress_matrix `
  --summary results\stress_matrix\17_23_29_31_37\summary.csv `
  --output results\stress_matrix\17_23_29_31_37\receipt_audit
```

It writes per-method receipts and the validated stress matrix under
`results\stress_matrix\17_23_29_31_37`.

The audit exits with status 1 when a high-severity telemetry or protocol
finding remains, even when the structural receipt checks pass.

No target labels are used during adaptation. Labels are used only for source
calibration and final evaluation.

