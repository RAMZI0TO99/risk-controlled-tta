# Risk-Controlled Test-Time Adaptation

This repository implements a risk-controlled vision-language test-time
adaptation pilot. The final protocol uses frozen OpenCLIP `ViT-B-16`, source-only
calibration, fixed dataset splits, random and Dirichlet streams, explicit OOD
gates, and receipt-level provenance.

## Final release

The frozen release is [v0.1.0-final](https://github.com/RAMZI0TO99/risk-controlled-tta/releases/tag/v0.1.0-final).

- **Source commit** `7a8b4348f1009c4e8ea8ade1c35d3fa3367725ed`
- **Selected setting** `visual_residual_scale=4.0`
- **Protocol lock** `configs/final_protocol_lock.yaml`
- **Protocol lock file SHA-256** `d84f7174e881d98ec4ceaad2e0157e9694e28a7222991c49798172f1debfbd4f`
- **Canonical protocol lock hash** `3a5247486a0c1706596ae44b1fe8f776c196313eeca899963d2c124996ada1be`
- **Results archive** `final_results_scale4_2026-12-23.zip`
- **Archive SHA-256** `ecf6f0a32a97a60c1dd5d658fedb3aeed0803b29f0b13505b0ce212295a677ef`
- **Archive size** `213,148,518` bytes
- **Package manifest hash** `7709aea7555b0586687d505dd040560a1f4fc22a3f8b313ce5a6d482707bb6dc`
- **Stress summary SHA-256** `3a832879e22df8a70fca691fa2bdc24d0d69e2e21e0d4cf6105a9cc7c1246828`
- **Receipt audit SHA-256** `89cd3b8e0b42dd7612e087de5a54b8938c63a0addd0c581c80fae43fbc126f2f`
- **Final development gate SHA-256** `3325a19200c86222ec25dab46b94f9951cb48d6a2dc9c98cea2e1dd869a7a89a`
- **Held-out acceptance SHA-256** `82194147d4bdffe9466b73c2f447dc93a1aef73b08e1188093a8df5a28ed27c0`

The release contains the locked source, configuration, receipts, paired
intervals, audits, and results. The archive has 933 manifest files and 934
file entries including the manifest itself.

## Verified results

- The final development matrix contains 320 receipts and 120 paired interval
  records.
- The receipt audit passes with zero findings.
- The final development gate passes all 12 checks.
- Held-out acceptance passes 80 of 80 receipts.
- OOD updates, admissions, and cache occupancy are zero for the gated method.
- The clean-room package replay passes 23 pytest tests and Ruff.

The primary evidence paths are

- `results/stress_matrix/final_scale4_repaired_protocol_v1/summary.csv`
- `results/stress_matrix/final_scale4_repaired_protocol_v1/receipt_audit.json`
- `results/dev_matrix/final_scale4_repaired_protocol_gate.json`
- `results/dev_matrix/heldout_acceptance_change_or_safe_reject.json`

The held-out repair uses the explicit change-or-safe-rejection policy. Severe
corruption cases may take the safe-rejection branch. That policy was introduced
after diagnosing the earlier held-out run and is not a preregistered
confirmation.

## Reproduction

Run the exact clean-room procedure in [REPRODUCE.md](REPRODUCE.md). It verifies
the public tag, downloads and hashes the release archive, checks every package
file, installs the pinned environment, reruns tests and lint, audits all 320
packaged receipts, reruns the final development gate, and reruns held-out
acceptance.

The release archive does not contain raw datasets or model weights. Their
required paths and hashes are recorded in the reproduction guide and in the
evaluation locks. Full matrix reruns require the external data, the OpenCLIP
weight, and a CUDA-capable environment. The clean-room audit verifies the
packaged evidence without rerunning the 320-stream GPU matrix.

## Project documents

- [REPRODUCE.md](REPRODUCE.md) contains the release verification procedure.
- [AUDIT.md](AUDIT.md) contains the scientific and receipt audit.
- [STATUS.md](STATUS.md) records the implementation and evidence state.
- [BUILD_PLAN.md](BUILD_PLAN.md) records the original build plan and decisions.
- [IEEE_Risk_Controlled_TTA_VLM_Research_Proposal.md](IEEE_Risk_Controlled_TTA_VLM_Research_Proposal.md) contains the research proposal.

## Local development

The project targets Python 3.13 and uses `uv` with the pinned `uv.lock`.

```powershell
$env:UV_CACHE_DIR = 'D:\Aenv\pro 4\.cache\uv'
uv sync --frozen --group dev
uv run pytest
uv run ruff check .
```

The full locked development matrix is expensive and requires the external
datasets and model cache. Its runner, summary, audit, and fail-closed gate are
under `scripts/`.

## Safety boundaries

- No target labels are used during adaptation.
- Calibration thresholds are source-only.
- OOD items cannot update the gated prototype or occupy the gated cache.
- The final protocol lock and receipt hashes are immutable evidence for the
  released run.
