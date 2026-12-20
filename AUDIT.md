# Receipt and protocol audit

Updated 2026-12-20.

## Verdict

The receipt files are structurally complete. The experimental protocol is
blocked for held-out evaluation until the adaptation, calibration, stream, and
statistical defects below are repaired.

No held-out corruption suite or third OOD source was launched during this
audit.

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
