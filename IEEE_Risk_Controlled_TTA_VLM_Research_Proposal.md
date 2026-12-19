# IEEE-Grade Research Proposal

## Risk-Controlled Test-Time Adaptation of Vision-Language Models under Non-IID Distribution Shift

**Author:** Ramzi [family name to be confirmed]  
**Project type:** Pure artificial intelligence research  
**Target area:** Vision-language learning, test-time adaptation, uncertainty, calibration, and robustness  
**Primary target:** IEEE Transactions on Artificial Intelligence  
**Practical alternatives:** IEEE Access or a suitable IEEE AI/signal-processing conference  
**Expected duration:** 6–9 months

> IEEE-grade describes the quality target. It does not guarantee acceptance. The final novelty claim must be checked against the literature available at submission time.

---

## 1. Abstract

Vision-language models such as CLIP and SigLIP perform strongly on standard image classification benchmarks but can degrade when test data arrive from shifted, non-independent, or partially unknown distributions. Test-time adaptation can improve accuracy without labeled target data, yet recent studies show that adaptation may reduce calibration, out-of-distribution detection, and model stability. This research proposes a reliability-controlled adaptation method that detects distribution shift, selects only reliable pseudo-labels, constrains updates around the original model state, and preserves the frozen model when adaptation is unsafe. The method will be evaluated across multiple vision-language models and labeled datasets under episodic, online, non-IID, variable-class, corruption, and OOD conditions. Evaluation will cover accuracy, calibration, selective risk, robustness, stability, forgetting, and computational cost.

---

## 2. Research motivation

Test-time adaptation allows a model to adjust during inference using unlabeled test samples. The central problem is that adaptation can help on one stream and damage the model on another.

The NeurIPS 2025 TTA-VLM benchmark implemented 15 adaptation methods across 15 datasets. It found that existing methods can provide limited gains while damaging calibration, robustness, and trustworthiness.

A CVPR 2025 study also found that many adaptation methods rely on unrealistic assumptions such as stable class composition and independent test batches.

This creates the central research question.

> Can a vision-language model improve under distribution shift while preserving calibration, out-of-distribution detection, and stability?

---

## 3. Proposed contribution

The proposed method will use a reliability-gated, anchor-constrained adaptation policy.

The frozen original model remains the anchor. Adaptation occurs only when the system detects evidence that the update is likely to be reliable.

### Main components

1. **Shift detection**

   Estimate whether the current sample or batch differs from the source distribution using image-embedding distance, prediction entropy, confidence margin, augmentation disagreement, and recent stream statistics.

2. **Pseudo-label reliability filtering**

   A test sample contributes to adaptation only when its prediction confidence is sufficiently high, augmented versions produce consistent predictions, the prediction margin is stable, and the sample does not appear to be out-of-distribution.

3. **Anchor-constrained update**

   Update only lightweight class prototypes or prompt parameters. Keep the visual and text encoders frozen. Constrain the update so it stays within a fixed radius of the original model state.

4. **Safe fallback**

   When shift evidence is weak or uncertainty is high, keep the original model prediction, skip the adaptation update, and optionally abstain when selective prediction is enabled.

5. **Confidence calibration**

   Use a source validation set to calibrate confidence thresholds. Target test labels remain hidden during adaptation.

---

## 4. Mathematical formulation

Let:

- (f_0) be the frozen base vision-language model
- (z_t) be the image embedding at time (t)
- (w_c^0) be the original text prototype for class (c)
- (p_t^0) be the base prediction distribution

Define a shift score:

\[
D_t = \alpha D_{embedding} + \beta H(p_t^0) + \gamma D_{augmentation}
\]

where:

- (D_{embedding}) measures distance from source statistics
- (H(p_t^0)) is prediction entropy
- (D_{augmentation}) measures disagreement across image augmentations

Adaptation is allowed only when the shift score and reliability score pass validation thresholds.

For a reliable pseudo-label \(\hat{y}_t\), update the class prototype:

\[
\tilde{w}_{c,t+1} = (1-\eta)w_{c,t} + \eta z_t
\]

Then project the update into a trust region around the original prototype:

\[
w_{c,t+1} = \Pi_{\rho}(\tilde{w}_{c,t+1}, w_c^0)
\]

This guarantees that the adapted prototype remains within radius \(\rho\) of the original state.

The first implementation will use prototype adaptation. Prompt adaptation can be added as a secondary experiment after the prototype version is stable.

---

## 5. Latest related work

### TTA-VLM

**The Illusion of Progress? A Critical Look at Test-Time Adaptation for Vision-Language Models**  
NeurIPS 2025 introduced a unified benchmark with 15 datasets, eight episodic methods, and seven online methods. It evaluates accuracy, calibration, robustness, OOD detection, and stability.

- Paper: https://proceedings.neurips.cc/paper_files/paper/2025/hash/b57ddd8726c217a6fef9a48ce3e09ffd-Abstract-Datasets_and_Benchmarks_Track.html
- Code: https://github.com/TomSheng21/tta-vlm

### Realistic Test-Time Adaptation of Vision-Language Models

CVPR 2025 studied variable class composition and non-IID online batches. It reported that many methods lose the original model's robustness under realistic deployment conditions.

- Paper: https://openaccess.thecvf.com/content/CVPR2025/papers/Zanella_Realistic_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2025_paper.pdf
- Code: https://github.com/MaxZanella/StatA

### Just Shift It

**Test-Time Prototype Shifting for Zero-Shot Generalization with Vision-Language Models**  
WACV 2025 proposed lightweight prototype shifting for test-time adaptation with low memory and computational requirements.

- Paper: https://openaccess.thecvf.com/content/WACV2025/papers/Sui_Just_Shift_It_Test-Time_Prototype_Shifting_for_Zero-Shot_Generalization_with_WACV_2025_paper.pdf

### Ultra-Light Test-Time Adaptation for Vision-Language Models

This 2025 preprint studies logit-level adaptation, class priors, prototype updates, and temperature adaptation without updating the backbone.

- Paper: https://arxiv.org/abs/2511.09101

### Efficient Open-Set Test-Time Adaptation of Vision Language Models

ROSITA studies test-time adaptation when unknown classes appear. It uses feature banks and consistency-based adaptation.

- Paper: https://mlanthology.org/iclrw/2025/sreenivas2025iclrw-efficient/

### Test-Time Adaptation of Vision-Language Models for Open-Vocabulary Semantic Segmentation

NeurIPS 2025 extended test-time adaptation to open-vocabulary segmentation and evaluated robustness under many synthetic corruptions.

- Paper: https://proceedings.neurips.cc/paper_files/paper/2025/hash/6c5b82193c5d8e6aa5806239676ddc97-Abstract-Conference.html

### VLM-RobustBench

The 2026 ICML benchmark evaluates vision-language models under 49 augmentation types and 133 corrupted settings. It reports that low-severity spatial distortions can be more damaging than visually severe photometric changes.

- Paper: https://proceedings.mlr.press/v306/saxena26b.html

### Novelty position

The paper should not claim that adaptation, uncertainty gating, calibration, or prototype updates are individually new. The defensible contribution is the integrated risk-controlled policy that combines shift detection, reliable pseudo-label selection, anchor-constrained adaptation, safe fallback, selective prediction, and evaluation under realistic non-IID and OOD streams.

---

## 6. Datasets

### Primary benchmark

Use the official TTA-VLM benchmark and its released evaluation code. It provides existing labels and standardized protocols across 15 datasets.

### Pilot datasets

Begin with five datasets to reduce development time:

- PACS
- OfficeHome
- DomainNet
- ImageNet-R
- ImageNet-A

After the method is stable, expand to the full benchmark.

### Additional robustness evaluation

Use corruption and OOD conditions from the benchmark where possible. VLM-RobustBench can provide an external robustness reference, although its task format is broader than standard CLIP classification.

### Label protocol

- Target labels are used only for final evaluation.
- Adaptation receives images without labels.
- Thresholds are selected using a source validation set.
- The test set remains untouched until final evaluation.
- No new manual annotation is required for the main study.

---

## 7. Models and compute

### Primary model

**CLIP ViT-B/16**

### Transfer model

**SigLIP base**

### Compute plan

The RTX 4080 laptop with 12 GB VRAM is sufficient because the visual and text encoders remain frozen. Only prototypes or small prompt parameters are updated. Large-scale model fine-tuning is unnecessary.

Kaggle GPUs can be used for the complete benchmark, repeated seeds, and transfer experiments.

---

## 8. Baselines

Compare against:

1. Frozen zero-shot CLIP
2. Test-Time Prompt Tuning
3. T3A
4. TENT
5. CoTTA
6. EATA
7. SAR
8. StatA
9. Test-Time Prototype Shifting
10. Ultra-Light Test-Time Adaptation
11. The proposed reliability-controlled adaptation

Use the TTA-VLM implementations whenever possible to keep comparisons consistent.

---

## 9. Experimental scenarios

### Experiment 1

**Clean cross-domain adaptation**

Measure adaptation on standard domain-shifted datasets.

### Experiment 2

**Episodic adaptation**

Adapt independently for each sample or short episode.

### Experiment 3

**Online IID adaptation**

Process a stream with approximately stable class distribution.

### Experiment 4

**Online non-IID adaptation**

Create streams with class blocks, class imbalance, variable class presence, domain order changes, and Dirichlet-based class distributions.

### Experiment 5

**OOD contamination**

Insert unknown or unrelated images into the stream at 0%, 5%, 10%, and 20%.

### Experiment 6

**Image corruption**

Evaluate blur, noise, compression, weather, geometric distortion, and low-light conditions.

### Experiment 7

**Long-stream stability**

Evaluate whether performance, calibration, and prototype drift remain stable during long online streams.

---

## 10. Evaluation metrics

### Accuracy

- Top-1 accuracy
- Macro-F1
- Accuracy by dataset
- Accuracy by shift type

### Calibration

- Expected Calibration Error
- Brier score
- Negative log-likelihood
- Reliability diagrams

### Selective prediction

- Risk-coverage curve
- Area under the risk-coverage curve
- Selective accuracy
- Abstention rate
- Error rate among accepted predictions

### Robustness

- OOD AUROC
- OOD FPR95
- Corruption accuracy
- Accuracy drop from clean data
- Performance after OOD contamination

### Stability

- Accuracy by stream segment
- Forgetting
- Prototype drift
- Prediction volatility
- Recovery after distribution changes

### Efficiency

- Adaptation latency
- Images per second
- GPU memory
- Number of updates
- Energy cost if measurable

---

## 11. Research hypotheses

### H1

The proposed method improves accuracy over frozen zero-shot prediction under meaningful domain shifts.

### H2

The proposed method reduces calibration degradation compared with ordinary entropy-based adaptation.

### H3

The proposed method has lower performance degradation when OOD samples contaminate an online stream.

### H4

The trust-region constraint reduces prototype drift and long-stream forgetting.

### H5

The method provides a better accuracy-calibration-efficiency tradeoff than existing adaptation methods.

---

## 12. Ablation studies

Remove one component at a time:

- No shift detector
- No augmentation consistency
- No pseudo-label filtering
- No trust-region constraint
- No safe fallback
- No confidence calibration
- Global threshold instead of dataset-specific threshold
- Prototype adaptation instead of prompt adaptation
- CLIP versus SigLIP
- Episodic versus online adaptation

Each component should demonstrate its contribution independently.

---

## 13. Statistical protocol

For IEEE-quality evaluation:

- Use at least five random seeds.
- Keep dataset splits fixed.
- Select hyperparameters only on source validation data.
- Report 95% confidence intervals.
- Use paired bootstrap intervals across samples.
- Use Wilcoxon signed-rank tests across datasets.
- Apply Holm correction for multiple comparisons.
- Report effect sizes.
- Predefine primary metrics before final testing.
- Report failed cases and negative results.
- Include complete configuration files.

The main comparison should use paired evaluation because every method processes the same images.

---

## 14. Expected contributions

The final paper should claim:

1. A reliability-controlled test-time adaptation policy for vision-language models.
2. An anchor-constrained prototype update mechanism.
3. A shift and pseudo-label reliability gate.
4. A safe fallback mechanism for uncertain or OOD samples.
5. A unified evaluation under IID, non-IID, OOD, corruption, and long-stream conditions.
6. Reproducible code, configuration files, random seeds, and evaluation scripts.

---

## 15. Timeline

| Period | Work |
|---|---|
| Month 1 | Literature review, environment setup, benchmark installation, dataset verification |
| Month 2 | Reproduce zero-shot and existing baseline results |
| Month 3 | Implement shift detector and reliability gate |
| Month 4 | Implement trust-region prototype adaptation |
| Month 5 | Run pilot experiments and tune only on validation data |
| Month 6 | Run full 15-dataset experiments |
| Month 7 | Run OOD, corruption, non-IID, and long-stream tests |
| Month 8 | Statistical analysis, ablations, failure analysis, and paper writing |
| Month 9 | Reproducibility audit, revision, and submission preparation |

---

## 16. First implementation steps

### Step 1

Create the repository structure.

```text
risk_controlled_tta/
├── configs/
├── data/
├── models/
├── methods/
├── baselines/
├── metrics/
├── experiments/
├── scripts/
├── results/
└── paper/
```

### Step 2

Clone the official TTA-VLM implementation.

```bash
git clone https://github.com/TomSheng21/tta-vlm.git
cd tta-vlm
```

### Step 3

Create a clean Python environment with PyTorch CUDA, OpenCLIP or the benchmark model package, NumPy, SciPy, scikit-learn, pandas, matplotlib, seaborn, tqdm, and YAML configuration support.

### Step 4

Run the frozen zero-shot model on two datasets. Record accuracy, runtime, GPU memory, random seed, model checkpoint, and prompt templates.

### Step 5

Reproduce one existing baseline, preferably T3A or prototype shifting. Do not begin the proposed method until one baseline result is reproducible.

### Step 6

Implement the first shift detector using entropy, maximum probability, augmentation agreement, and embedding distance.

### Step 7

Implement prototype adaptation with a trust-region projection. Run three versions:

- No adaptation
- Unconstrained adaptation
- Anchor-constrained adaptation

### Step 8

Add OOD contamination and non-IID stream generators. Store the exact stream order used by every experiment.

### Step 9

Lock the validation thresholds. Do not tune thresholds on final test results.

### Step 10

Expand from two pilot datasets to the complete benchmark.

---

## 17. Paper structure

1. Introduction
2. Background and related work
3. Problem definition
4. Risk-controlled adaptation method
5. Theoretical stability analysis
6. Experimental setup
7. Main results
8. Robustness and non-IID results
9. Ablation studies
10. Failure analysis
11. Limitations
12. Reproducibility statement
13. Conclusion

---

## 18. IEEE target

The best long-term target is **IEEE Transactions on Artificial Intelligence**. Its scope includes AI theories, methodologies, learning, reasoning, and applications.

IEEE Access is a more accessible alternative. A shorter conference version can target a suitable IEEE AI or signal-processing conference if the experimental results are ready.

IEEE-grade does not guarantee acceptance. The method, evaluation, writing, related-work coverage, and reproducibility must all meet the standard expected by reviewers.

---

## 19. AI-use and authorship policy

AI can assist with code scaffolding, debugging, experiment planning, literature organization, error analysis, and language editing. The author must verify every result, claim, figure, and code path.

IEEE requires disclosure of AI-generated text, figures, and code in the acknowledgments section.

Suggested disclosure:

> Generative AI tools were used to assist with code scaffolding, debugging, literature organization, and language editing. The authors independently verified the implementation, experimental results, statistical analyses, figures, and final manuscript.

The disclosure should be adjusted to match the exact sections where AI was used. The user should remain responsible for every result and claim.

---

## 20. Initial success criteria

The project is ready for full-scale experimentation when:

- Zero-shot CLIP results are reproducible.
- At least one baseline is reproduced within a reasonable tolerance.
- The proposed method runs without target labels.
- Thresholds are selected only from validation data.
- The method works on at least two datasets.
- Accuracy, calibration, and runtime metrics are logged automatically.
- Every experiment can be repeated from a configuration file.

