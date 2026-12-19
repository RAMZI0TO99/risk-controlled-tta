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

## Interpretation

The measurement and reproducibility path works. The initial gated policy was
too aggressive for Pet and admitted weak EuroSAT pseudo-labels. Class-
conditional shift scoring, a source pseudo-label precision requirement, and a
prediction-consistency fallback now preserve frozen accuracy on both clean
pilot streams while keeping prototype drift small. The next design work should
test whether this safety behavior holds under actual corruptions and stronger
non-IID streams.

## Known limitations

- The target stream now covers clean and blur-severity-3 images in deterministic
  class blocks.
- Horizontal flip is the first augmentation-consistency view.
- OOD development data come from the other pilot domain. CIFAR-10 and a held-
  out corruption suite remain future checks.
- The official TTA-VLM baseline has been cloned for reference but has not been
  reproduced in the new harness yet.
- No target labels are consumed by the adaptation code. They are used only by
  the evaluation receipt.

## Next actions

1. Run TDA and the gated method on random and Dirichlet stream orders with
   fixed seeds.
2. Lock primary metrics and thresholds before any final held-out evaluation.

