import numpy as np
from sklearn.metrics import f1_score

from p2m.tools.supervised_ensemble import (
    log_probability_features,
    optimize_class_bias,
)


def test_context_features_do_not_cross_conversations():
    probabilities = np.asarray(
        [
            [0.8, 0.2],
            [0.3, 0.7],
            [0.6, 0.4],
        ]
    )
    sample_ids = ["valid:0:0", "valid:0:1", "valid:1:0"]
    result = log_probability_features(
        [probabilities], sample_ids, context_offsets=(-1, 1)
    )
    # Layout: current(2), previous(2), previous-mask(1), next(2), next-mask(1).
    assert result.shape == (3, 8)
    assert result[0, 4] == 0.0
    assert result[0, 7] == 1.0
    assert result[1, 4] == 1.0
    assert result[1, 7] == 0.0
    assert result[2, 4] == 0.0
    assert result[2, 7] == 0.0


def test_oof_decision_bias_is_bounded_and_can_improve_weighted_f1():
    probabilities = np.asarray(
        [[0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.55, 0.45]],
        dtype=np.float64,
    )
    labels = np.asarray([0, 0, 0, 1])
    baseline = f1_score(labels, probabilities.argmax(axis=1), average="weighted")
    bias, calibrated = optimize_class_bias(probabilities, labels)
    assert np.max(np.abs(bias)) <= 0.75 + 1e-12
    assert abs(bias.mean()) < 1e-12
    assert calibrated["weighted_f1"] > baseline
