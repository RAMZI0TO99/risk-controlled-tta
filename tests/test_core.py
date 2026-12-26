import numpy as np
import pytest
import torch
from PIL import Image

from rctta.adaptation import PrototypeState, ReliabilityGate
from rctta.corruptions import apply_corruption
from rctta.datasets import canonical_class_names
from rctta.metrics import classification_metrics
from rctta.model import build_prompts
from rctta.splits import get_or_create_stratified_split
from rctta.stream_eval import CalibratedGate, calibrate_gate, evaluate_gated_stream
from rctta.streams import make_stream_indices
from rctta.tta_vlm_adapter import TDAAdapter, evaluate_tda_stream


def test_stream_orders_are_deterministic_and_complete() -> None:
    labels = np.array([0, 0, 1, 1, 2, 2])
    first = make_stream_indices(labels, "class_blocks", seed=17)
    second = make_stream_indices(labels, "class_blocks", seed=17)
    assert np.array_equal(first, second)
    assert sorted(first.tolist()) == list(range(len(labels)))


def test_dirichlet_alpha_changes_temporal_stream() -> None:
    labels = np.repeat(np.arange(8), 200)
    low = make_stream_indices(
        labels, "dirichlet", seed=17, dirichlet_alpha=0.05, dirichlet_num_slots=20
    )
    high = make_stream_indices(
        labels, "dirichlet", seed=17, dirichlet_alpha=10.0, dirichlet_num_slots=20
    )
    assert np.array_equal(np.sort(low), np.arange(len(labels)))
    assert np.array_equal(np.sort(high), np.arange(len(labels)))
    assert not np.array_equal(low, high)
    low_chunks = np.array_split(labels[low], 20)
    high_chunks = np.array_split(labels[high], 20)
    low_concentration = np.mean(
        [np.bincount(chunk, minlength=8).max() / len(chunk) for chunk in low_chunks]
    )
    high_concentration = np.mean(
        [np.bincount(chunk, minlength=8).max() / len(chunk) for chunk in high_chunks]
    )
    assert low_concentration > high_concentration


def test_ood_items_are_interleaved_outside_class_ordering() -> None:
    labels = np.array([0] * 20 + [1] * 20 + [-1] * 6)
    indices = make_stream_indices(labels, "dirichlet", seed=23, dirichlet_num_slots=8)
    ood_positions = np.flatnonzero(labels[indices] < 0)
    assert len(ood_positions) == 6
    assert not np.all(np.diff(ood_positions) == 1)


def test_fixed_split_manifest_is_reused_across_stream_seeds(tmp_path) -> None:
    labels = np.repeat(np.arange(3), 20)
    path = tmp_path / "split.json"
    first = get_or_create_stratified_split(
        path,
        dataset="toy",
        labels=labels,
        calibration_fraction=0.2,
        target_fraction=0.4,
        split_seed=17,
    )
    for stream_seed in (17, 23, 29):
        make_stream_indices(labels, "dirichlet", seed=stream_seed, dirichlet_num_slots=6)
        second = get_or_create_stratified_split(
            path,
            dataset="toy",
            labels=labels,
            calibration_fraction=0.2,
            target_fraction=0.4,
            split_seed=17,
        )
        assert all(
            np.array_equal(left, right) for left, right in zip(first[:3], second[:3], strict=True)
        )
        assert first[3] == second[3]
    assert len(np.intersect1d(first[0], first[1])) == 0


def test_eurosat_prompt_names_are_canonical() -> None:
    names = canonical_class_names(
        "eurosat",
        [
            "AnnualCrop",
            "Forest",
            "HerbaceousVegetation",
            "Highway",
            "Industrial",
            "Pasture",
            "PermanentCrop",
            "Residential",
            "River",
            "SeaLake",
        ],
    )
    assert names[:2] == ["Annual Crop Land", "Forest"]
    assert build_prompts(names[:2]) == ["a photo of a Annual Crop Land.", "a photo of a Forest."]


def test_gate_requires_all_checks() -> None:
    gate = ReliabilityGate(0.5, 0.8, 0.9, 0.2)
    assert gate.decide(shift_score=0.4, confidence=0.9, agreement=0.95, ood_score=0.1).adapt
    assert not gate.decide(shift_score=0.6, confidence=0.9, agreement=0.95, ood_score=0.1).adapt
    assert not gate.decide(shift_score=0.6, confidence=0.7, agreement=0.95, ood_score=0.1).adapt


def test_anchor_projection_bounds_prototype_drift() -> None:
    base = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    state = PrototypeState(base, max_updates_per_class=2)
    outcome = state.update(
        torch.tensor([-1.0, 0.0]),
        0,
        ema_rate=1.0,
        cosine_floor=0.95,
        allowed=True,
    )
    assert outcome["updated"]
    assert float(torch.dot(state.current[0], state.base[0])) >= 0.95 - 1e-5


def test_visual_residual_starts_at_frozen_logits() -> None:
    text = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    visual = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    state = PrototypeState(text, visual_anchors=visual, max_logit_delta=0.5)
    feature = torch.tensor([[1.0, 0.0]])
    before = state.logits(feature, 10.0)
    state.update(
        feature.squeeze(0),
        0,
        ema_rate=1.0,
        cosine_floor=0.0,
        allowed=True,
    )
    after = state.logits(feature, 10.0)
    assert torch.allclose(before, torch.tensor([[10.0, 0.0]]))
    assert torch.max(torch.abs(after - before)) <= 0.5 + 1e-6


def test_metrics_return_expected_keys() -> None:
    probabilities = np.array([[0.8, 0.2], [0.4, 0.6]])
    targets = np.array([0, 1])
    metrics = classification_metrics(probabilities, targets)
    assert metrics["accuracy"] == 1.0
    assert {"macro_f1", "ece", "brier"}.issubset(metrics)


def test_gate_calibration_produces_finite_thresholds() -> None:
    features = np.eye(3, dtype=np.float32)
    probabilities = np.full((3, 3), 0.1, dtype=np.float32)
    probabilities[np.arange(3), np.arange(3)] = 0.8
    calibrated = calibrate_gate(features, probabilities, np.arange(3))
    assert np.isfinite(calibrated.shift_threshold)
    assert np.isfinite(calibrated.confidence_threshold)
    assert calibrated.shift_threshold > 0.0
    assert calibrated.class_means.shape == (3, 3)


def test_gate_calibration_rejects_evaluation_ood_scores() -> None:
    features = np.eye(3, dtype=np.float32)
    probabilities = np.full((3, 3), 0.1, dtype=np.float32)
    probabilities[np.arange(3), np.arange(3)] = 0.8
    with pytest.raises(ValueError, match="source-only"):
        calibrate_gate(
            features,
            probabilities,
            np.arange(3),
            known_ood_scores=np.array([0.1, 0.2, 0.3]),
            unknown_ood_scores=np.array([0.8, 0.9]),
        )


def test_gated_stream_reports_known_ood_action_telemetry() -> None:
    features = np.eye(2, dtype=np.float32).tolist() + (-np.eye(2, dtype=np.float32)).tolist()
    features = np.asarray(features, dtype=np.float32)
    base_probabilities = np.asarray(
        [[0.9, 0.1], [0.1, 0.9], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32
    )
    targets = np.array([0, 1, -1, -1], dtype=np.int64)
    calibrated = CalibratedGate(
        source_mean=np.zeros(2, dtype=np.float32),
        shift_threshold=2.0,
        class_means=np.eye(2, dtype=np.float32),
        class_shift_thresholds=np.full(2, 2.0, dtype=np.float32),
        confidence_threshold=0.0,
        agreement_threshold=0.0,
        ood_threshold=0.5,
    )
    result = evaluate_gated_stream(
        features=features,
        base_probabilities=base_probabilities,
        targets=targets,
        text_features=np.eye(2, dtype=np.float32),
        logit_scale=5.0,
        calibrated=calibrated,
        ema_rate=0.1,
        anchor_cosine_floor=0.0,
        max_updates_per_class=4,
        agreements=np.ones(4, dtype=np.float32),
        ood_scores=np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        metric_mask=np.array([True, True, False, False]),
    )
    metrics = result["metrics"]
    assert metrics["total_samples"] == 4
    assert metrics["known_samples"] == 2
    assert metrics["ood_samples"] == 2
    assert metrics["accepted_ood_count"] == 0
    assert metrics["updated_ood_count"] == 0
    assert metrics["rejected_ood_count"] == 2
    assert metrics["accepted_known_count"] + metrics["rejected_known_count"] == 2


def test_gated_stream_never_records_unemitted_counterfactual_prediction_changes() -> None:
    # First item is known and updates class 0 heavily away from class 0 toward class 1;
    # second item is OOD (ood_score > ood_threshold) so adapted inference is NOT emitted.
    features = np.array([[0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    base_probabilities = np.array([[0.95, 0.05], [0.51, 0.49]], dtype=np.float32)
    targets = np.array([0, -1], dtype=np.int64)
    calibrated = CalibratedGate(
        source_mean=np.array([1.0, 0.0], dtype=np.float32),
        shift_threshold=2.0,
        class_means=np.eye(2, dtype=np.float32),
        class_shift_thresholds=np.full(2, 2.0, dtype=np.float32),
        confidence_threshold=0.0,
        agreement_threshold=0.0,
        ood_threshold=0.5,
    )
    result = evaluate_gated_stream(
        features=features,
        base_probabilities=base_probabilities,
        targets=targets,
        text_features=np.eye(2, dtype=np.float32),
        logit_scale=5.0,
        calibrated=calibrated,
        ema_rate=1.0,
        anchor_cosine_floor=0.0,
        max_updates_per_class=4,
        visual_residual_scale=20.0,
        max_logit_delta=5.0,
        agreements=np.ones(2, dtype=np.float32),
        ood_scores=np.array([0.0, 0.9], dtype=np.float32),
        metric_mask=np.array([True, False]),
    )
    ood_decision = result["decisions"][1]
    assert ood_decision["inference_adapted"] is False
    assert ood_decision["prediction_change"] is False
    assert np.allclose(result["probabilities"][1], base_probabilities[1])
    assert result["metrics"]["ood_prediction_change_rate"] == 0.0


def test_zero_update_stream_has_exact_zero_drift_and_prediction_change() -> None:
    text = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    visual = torch.tensor([[0.6, 0.8], [0.8, 0.6]], dtype=torch.float32)
    state = PrototypeState(text, visual_anchors=visual)
    assert state.drift() == 0.0
    assert state.drift(0) == 0.0
    assert state.drift(1) == 0.0

    features = np.array([[0.70710678, 0.70710678], [0.70710678, 0.70710678]], dtype=np.float32)
    base_probabilities = np.array([[0.500001, 0.499999], [0.499999, 0.500001]], dtype=np.float32)
    targets = np.array([0, 1], dtype=np.int64)
    calibrated = CalibratedGate(
        source_mean=np.array([1.0, 0.0], dtype=np.float32),
        shift_threshold=2.0,
        class_means=np.array([[0.6, 0.8], [0.8, 0.6]], dtype=np.float32),
        class_shift_thresholds=np.full(2, 2.0, dtype=np.float32),
        confidence_threshold=0.99,
        agreement_threshold=1.0,
        ood_threshold=0.5,
    )
    result = evaluate_gated_stream(
        features=features,
        base_probabilities=base_probabilities,
        targets=targets,
        text_features=np.eye(2, dtype=np.float32),
        logit_scale=10.0,
        calibrated=calibrated,
        ema_rate=0.05,
        anchor_cosine_floor=0.98,
        max_updates_per_class=4,
        agreements=np.ones(2, dtype=np.float32),
        ood_scores=np.array([0.1, 0.1], dtype=np.float32),
        enable_updates=False,
        metric_mask=np.array([True, True]),
    )
    assert result["metrics"]["final_prototype_drift"] == 0.0
    assert result["metrics"]["known_prediction_change_rate"] == 0.0
    assert np.array_equal(result["probabilities"], base_probabilities)


def test_noise_corruption_is_deterministic() -> None:
    image = Image.new("RGB", (8, 8), color=(128, 128, 128))
    first = apply_corruption(image, "noise", 3, seed=17)
    second = apply_corruption(image, "noise", 3, seed=17)
    assert first.tobytes() == second.tobytes()


def test_noise_corruption_seeds_are_distinct() -> None:
    image = Image.new("RGB", (8, 8), color=(128, 128, 128))
    first = apply_corruption(image, "noise", 3, seed=17)
    second = apply_corruption(image, "noise", 3, seed=23)
    assert first.tobytes() != second.tobytes()


def test_tda_adapter_populates_positive_cache() -> None:
    adapter = TDAAdapter("oxford_iiit_pet", num_classes=2)
    feature = torch.tensor([1.0, 0.0])
    text_features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    probabilities, decision = adapter.process(feature, text_features, logit_scale=10.0)
    assert probabilities.shape == (1, 2)
    assert decision["positive_cache_size"] == 1
    assert decision["positive_inserted"]


def test_tda_stream_reports_known_ood_cache_provenance() -> None:
    features = np.array(
        [[0.4, 0.0], [0.0, 0.4], [-0.4, 0.0], [0.0, -0.4]],
        dtype=np.float32,
    )
    targets = np.array([0, -1, 1, -1], dtype=np.int64)
    text_features = np.eye(2, dtype=np.float32)
    result = evaluate_tda_stream(
        dataset_name="oxford_iiit_pet",
        features=features,
        targets=targets,
        text_features=text_features,
        logit_scale=5.0,
        metric_mask=np.array([True, False, True, False]),
    )

    assert result.metrics["total_samples"] == 4
    assert result.metrics["known_samples"] == 2
    assert result.metrics["ood_samples"] == 2
    assert result.metrics["positive_inserted_count"] == 4
    assert (
        result.metrics["positive_inserted_known_count"]
        + result.metrics["positive_inserted_ood_count"]
        == result.metrics["positive_inserted_count"]
    )
    assert result.metrics["negative_inserted_count"] == 4
    assert (
        result.metrics["negative_inserted_known_count"]
        + result.metrics["negative_inserted_ood_count"]
        == result.metrics["negative_inserted_count"]
    )
    assert (
        result.metrics["positive_cache_known_size"] + result.metrics["positive_cache_ood_size"]
        == result.metrics["positive_cache_size"]
    )
    assert (
        result.metrics["negative_cache_known_size"] + result.metrics["negative_cache_ood_size"]
        == result.metrics["negative_cache_size"]
    )
    assert np.isfinite(result.probabilities).all()
    assert np.isfinite(result.metrics["prediction_change_rate_known"])
    assert np.isfinite(result.metrics["prediction_change_rate_ood"])
