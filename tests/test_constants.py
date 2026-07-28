import torch

from p2m.constants import MELD_M0, iemocap_m0, iemocap_sentiment


def test_meld_prior_shape_and_values():
    assert MELD_M0.shape == (5, 7)
    assert MELD_M0[0].tolist() == [-1.0, 1.0, 2.0, 0.0, -0.5, 0.0, 0.5]


def test_iemocap_prior_alignment():
    prior = iemocap_m0()
    assert prior.shape == (5, 6)
    torch.testing.assert_close(prior[:, 0], MELD_M0[:, 1])
    torch.testing.assert_close(prior[:, 1], MELD_M0[:, 4])
    torch.testing.assert_close(prior[:, 4], 0.5 * (MELD_M0[:, 1] + MELD_M0[:, 2]))
    torch.testing.assert_close(prior[:, 5], 0.5 * (MELD_M0[:, 3] + MELD_M0[:, 4]))


def test_iemocap_sentiment_mapping():
    assert [iemocap_sentiment(index) for index in range(6)] == [1, 2, 0, 2, 1, 2]
