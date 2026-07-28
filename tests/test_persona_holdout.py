import numpy as np

from p2m.tools.evaluate_persona_holdout import composite_probabilities


def test_composite_probabilities_select_each_main_holdout_once():
    speakers = ("a", "b")
    sample_speakers = np.asarray(["a", "b", "other"])
    probabilities = {
        "a": np.asarray([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4]]),
        "b": np.asarray([[0.3, 0.7], [0.2, 0.8], [0.4, 0.6]]),
    }
    result = composite_probabilities(probabilities, sample_speakers, speakers)
    np.testing.assert_allclose(result[0], probabilities["a"][0])
    np.testing.assert_allclose(result[1], probabilities["b"][1])
    np.testing.assert_allclose(
        result[2], (probabilities["a"][2] + probabilities["b"][2]) / 2
    )
