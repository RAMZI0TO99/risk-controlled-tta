import numpy as np
import torch

from rctta.adaptation import PrototypeState, ReliabilityGate
from rctta.corruptions import apply_corruption
from rctta.metrics import classification_metrics
from rctta.stream_eval import calibrate_gate
from rctta.streams import make_stream_indices
from rctta.tta_vlm_adapter import TDAAdapter


def test_stream_orders_are_deterministic_and_complete() -> None:
    labels = np.array([0, 0, 1, 1, 2, 2])
    first = make_stream_indices(labels, "class_blocks", seed=17)
    second = make_stream_indices(labels, "class_blocks", seed=17)
    assert np.array_equal(first, second)
    assert sorted(first.tolist()) == list(range(len(labels)))


def test_gate_requires_all_checks() -> None:
    gate = ReliabilityGate(0.5, 0.8, 0.9, 0.2)
    assert gate.decide(shift_score=0.6, confidence=0.9, agreement=0.95, ood_score=0.1).adapt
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
    assert calibrated.class_means.shape == (3, 3)


def test_noise_corruption_is_deterministic() -> None:
    from PIL import Image

    image = Image.new("RGB", (8, 8), color=(128, 128, 128))
    first = apply_corruption(image, "noise", 3, seed=17)
    second = apply_corruption(image, "noise", 3, seed=17)
    assert first.tobytes() == second.tobytes()


def test_tda_adapter_populates_positive_cache() -> None:
    adapter = TDAAdapter("oxford_iiit_pet", num_classes=2)
    feature = torch.tensor([1.0, 0.0])
    text_features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    probabilities, decision = adapter.process(feature, text_features, logit_scale=10.0)
    assert probabilities.shape == (1, 2)
    assert decision["positive_cache_size"] == 1

