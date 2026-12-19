# Project status

Updated 2026-12-19.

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

## Interpretation

The measurement and reproducibility path works. The initial gated policy was
too aggressive for Pet and admitted weak EuroSAT pseudo-labels. Class-
conditional shift scoring, a source pseudo-label precision requirement, and a
prediction-consistency fallback now preserve frozen accuracy on both clean
pilot streams while keeping prototype drift small. The next design work should
test whether this safety behavior holds under actual corruptions and stronger
non-IID streams.

## Known limitations

- The target stream currently uses clean images in deterministic class blocks.
- Horizontal flip is the first augmentation-consistency view.
- OOD development data come from the other pilot domain. CIFAR-10 and a held-
  out corruption suite remain future checks.
- The official TTA-VLM baseline has been cloned for reference but has not been
  reproduced in the new harness yet.
- No target labels are consumed by the adaptation code. They are used only by
  the evaluation receipt.

## Next actions

1. Add a no-update baseline and an unconstrained update ablation to every
   receipt.
2. Add deterministic blur, noise, and compression streams.
3. Reproduce one compatible method from the TTA-VLM reference repository.
4. Lock primary metrics and thresholds before any final held-out evaluation.

