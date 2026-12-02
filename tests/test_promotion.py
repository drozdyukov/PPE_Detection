from pathlib import Path

import pytest

from ppe_detection.config import CLASSES
from ppe_detection.promotion import read_gate, reject_reasons

GATE_PATH = Path(__file__).resolve().parents[1] / "configs/quality-gate.toml"


def report(score=0.40, ap=0.20, latency=20):
    return {
        "overall": {"map50_95": score},
        "classes": {name: {"ap50_95": ap} for name in CLASSES},
        "latency": {"p95_ms": latency},
        "manifest_sha256": "dataset-v1",
        "data_yaml_sha256": "config-v1",
        "split": "val",
        "image_size": 320,
        "images": 20,
    }


@pytest.mark.parametrize(
    ("score", "ap", "latency", "accepted"),
    [
        (0.25, 0.08, 50, True),
        (0.24, 0.08, 50, False),
        (0.30, 0.07, 50, False),
        (0.30, 0.20, 51, False),
    ],
)
def test_first_model_has_to_meet_all_thresholds(score, ap, latency, accepted):
    reasons = reject_reasons(report(score, ap, latency), None, read_gate(GATE_PATH))
    assert (not reasons) is accepted


def test_overall_improvement_cannot_hide_a_class_regression():
    gate = read_gate(GATE_PATH)
    incumbent = report()
    candidate = report(score=0.45)
    candidate["classes"]["helmet"]["ap50_95"] = 0.15
    assert any("helmet" in reason for reason in reject_reasons(candidate, incumbent, gate))
    candidate["classes"]["helmet"]["ap50_95"] = 0.18
    assert not reject_reasons(candidate, incumbent, gate)
    candidate["manifest_sha256"] = "dataset-v2"
    with pytest.raises(ValueError, match="разных версиях"):
        reject_reasons(candidate, incumbent, gate)
