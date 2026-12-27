"""Exercise the real v0.4 CSV, receipt and audit paths with tiny generated inputs."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torchvision.transforms.functional import to_tensor

from rctta.datasets import DatasetInfo
from rctta.provenance import canonical_hash, file_sha256, loaded_yaml, lock_sha256
from rctta.splits import write_split_manifest
from scripts import audit_v04_bounded as dev_audit
from scripts import audit_v04_heldout as audit
from scripts import run_v04_bounded_matrix as dev
from scripts import run_v04_heldout as run

ROOT = Path(__file__).parents[1]


@pytest.fixture
def synthetic_matrix(tmp_path, monkeypatch):
    # Never touch the real image pools, model, lock or output directory.
    for module in (run, audit):
        monkeypatch.setattr(
            module, "__file__", str(tmp_path / "scripts" / Path(module.__file__).name)
        )
    config = loaded_yaml(ROOT / "configs/v0.4.0_heldout.yaml")
    lock = loaded_yaml(ROOT / "configs/v0.4.0_heldout_lock.yaml")
    lock.update(seeds=[17], stream_orders=["random"])
    held = lock["heldout"]
    held.update(scenarios=["clean", "blur_s5"], target_count=20)
    monkeypatch.setattr(run, "TARGET_SCENARIOS", tuple(held["scenarios"]))
    labels = [1, 0] * 20
    parent = tmp_path / "configs/splits/cifar100_split.json"
    parent_hash = write_split_manifest(
        parent,
        dataset="cifar100",
        labels=labels,
        calibration_indices=np.arange(6),
        target_indices=np.arange(6, 20),
        unused_indices=np.arange(20, 40),
        calibration_fraction=0.15,
        target_fraction=0.35,
        split_seed=17,
    )
    target = tmp_path / held["source_split_manifest"]
    pool = tmp_path / held["ood_pool_manifests"][0]
    target_body = {"heldout_indices": list(range(20, 40)), "parent_manifest_sha256": parent_hash}
    sources = [
        {"dataset": name, "source_count": 512, "source_labels_sha256": canonical_hash(name)}
        for name in run.OOD_SOURCES
    ]
    for path, body in ((target, target_body), (pool, {"sources": sources})):
        run._write_json(path, {**body, "manifest_sha256": canonical_hash(body)})
    prov = lock["provenance"]
    prov["split_manifests"] = {
        p.relative_to(tmp_path).as_posix(): file_sha256(p) for p in (parent, target)
    }
    prov["lock_sha256"] = lock_sha256(lock)
    image = Image.new("RGB", (4, 4))

    def dataset(name, root, transform, split=None, *, download=False):
        assert root == tmp_path / "data/raw" and not download
        sample = transform(image) if transform else image
        targets = labels if name == "cifar100" else [0] * 512
        return DatasetInfo([(sample, y) for y in targets], ["a", "b"], targets)

    # A constant classifier cannot pass the prediction-change rule on OOD streams.
    clip = SimpleNamespace(
        preprocess=to_tensor,
        device=torch.device("cpu"),
        logit_scale=torch.tensor(1.0),
        encode_text=lambda names: torch.eye(2),
        encode_images=lambda batch: torch.ones((len(batch), 2)),
        logits=lambda images, text: images @ text.T,
    )

    def load_model(**kwargs):
        assert kwargs["pretrained"] == str(tmp_path / prov["model_checkpoint"])
        return clip

    monkeypatch.setattr(run, "load_v03_dataset", dataset)
    monkeypatch.setattr(run.FrozenCLIP, "load", load_model)
    monkeypatch.setattr(run, "_load_contract", lambda *args: (config, lock))
    monkeypatch.setattr(
        run, "receipt_provenance", lambda **kw: dict(prov, git_revision="fixture", git_dirty=False)
    )
    monkeypatch.setattr(audit, "git_revision", lambda root: "fixture")
    monkeypatch.setattr(audit, "loaded_yaml", lambda path: lock)
    output = tmp_path / "synthetic"
    monkeypatch.setattr(sys, "argv", ["run", "--output", str(output)])
    assert run.main() == 0
    monkeypatch.setattr(sys, "argv", ["audit", "--receipts-root", str(output)])
    return output


def audit_failures(output):
    assert audit.main() == 1  # The real audit must still reject the prepared lock.
    report = json.loads((output / "heldout_audit.json").read_text(encoding="utf-8"))
    assert report["expected_receipt_count"] == report["receipt_count"] == 40
    return {item["name"] for item in report["checks"] if item["status"] == "FAIL"}


def test_three_source_receipt_roundtrip(synthetic_matrix):
    output = synthetic_matrix
    assert len(list((output / "selection_manifests").glob("*.json"))) == 9
    assert audit_failures(output) == {"heldout_lock_provenance", "prediction_change_acceptance"}

    summary = output / "summary.csv"
    with summary.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["accuracy"] = "0.125"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert "summary_completeness" in audit_failures(output)


def test_audit_rejects_inconsistent_pairs_and_selection_files(synthetic_matrix):
    output = synthetic_matrix
    path = next((output / "receipts").glob("gated__*__cifar10.json"))
    record = json.loads(path.read_text(encoding="utf-8"))
    record["stream_item_ids"].reverse()
    record["metrics"]["total_samples"] += 1
    run._write_json(path, record)
    (output / record["selection_manifest"]["path"]).write_text("{", encoding="utf-8")
    assert {
        "receipt_schema",
        "gated_ood_safety",
        "selection_manifests",
        "run_manifest",
    } <= audit_failures(output)


def test_development_and_heldout_agree_on_synthetic_streams(
    synthetic_matrix, tmp_path, monkeypatch
):
    assert audit_failures(synthetic_matrix) == {
        "heldout_lock_provenance",
        "prediction_change_acceptance",
    }
    held = json.loads((synthetic_matrix / "heldout_audit.json").read_text(encoding="utf-8"))
    for module in (dev, dev_audit):
        monkeypatch.setattr(
            module, "__file__", str(tmp_path / "scripts" / Path(module.__file__).name)
        )
    lock = loaded_yaml(ROOT / "configs/v0.4.0_protocol_lock.yaml")
    lock.update(seeds=[17], stream_orders=["random"])
    prov = lock["provenance"]
    path = tmp_path / prov["config_path"]
    config = loaded_yaml(ROOT / prov["config_path"])
    config["evaluation"].update(target_limit=14, scenarios=["clean", "blur_s5"])
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    prov["config_file_sha256"] = file_sha256(path)
    prov["config_sha256"] = canonical_hash(config)
    prov["lock_sha256"] = lock_sha256(lock)
    (tmp_path / "configs/v0.4.0_protocol_lock.yaml").write_text(
        yaml.safe_dump(lock), encoding="utf-8"
    )
    pools = json.loads(
        (tmp_path / lock["development"]["ood_pool_manifests"][0]).read_text(encoding="utf-8")
    )
    monkeypatch.setattr(dev, "_load_contract", lambda *args: (config, lock, pools))
    monkeypatch.setattr(dev, "load_v03_dataset", run.load_v03_dataset)
    monkeypatch.setattr(
        dev, "receipt_provenance", lambda **kw: dict(prov, git_revision="fixture", git_dirty=False)
    )
    monkeypatch.setattr(dev_audit, "git_revision", lambda root: "fixture")
    output = tmp_path / "development"
    monkeypatch.setattr(sys, "argv", ["run", "--output", str(output), "--orders", "random"])
    assert dev.main() == 0
    with pytest.raises(FileExistsError):
        dev.main()
    monkeypatch.setattr(sys, "argv", ["audit", "--receipts-root", str(output)])
    assert dev_audit.main() == 1
    report_path = output / "receipt_policy_audit.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["receipt_count"] == report["expected_receipt_count"] == 40
    # Neither temporary fixture has real lock provenance. Both fail the same row rule.
    assert {c["name"] for c in report["checks"] if c["status"] == "FAIL"} == {
        "protocol_lock",
        "prediction_change_acceptance",
    }, report["errors"][:5]
    assert report["summary"] == held["summary"]
    assert report["summary"]["failures_with_ood"] == 18

    # A rehashed selection must still match the original deterministic draw.
    selection = next((output / "selection_manifests").glob("cifar10__ood_20*.json"))
    changed_selection = json.loads(selection.read_text(encoding="utf-8"))
    changed_selection.pop("manifest_sha256")
    changed_selection["selected_indices"].reverse()
    changed_selection["manifest_sha256"] = canonical_hash(changed_selection)
    dev._write_json(selection, changed_selection)
    manifest = output / "run_manifest.json"
    body = json.loads(manifest.read_text(encoding="utf-8"))
    body["seeds"] = []
    dev._write_json(manifest, body)
    assert dev_audit.main() == 1
    changed = json.loads(report_path.read_text(encoding="utf-8"))
    assert {"run_manifest", "ood_selection_manifests"} <= {
        c["name"] for c in changed["checks"] if c["status"] == "FAIL"
    }
