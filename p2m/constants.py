from __future__ import annotations

import torch

MELD_EMOTIONS = ("neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear")
IEMOCAP_EMOTIONS = ("happy", "sad", "neutral", "anger", "excited", "frustrated")
SENTIMENTS = ("neutral", "positive", "negative")

MELD_EMOTION_TO_ID = {label: index for index, label in enumerate(MELD_EMOTIONS)}
IEMOCAP_EMOTION_TO_ID = {label: index for index, label in enumerate(IEMOCAP_EMOTIONS)}
SENTIMENT_TO_ID = {label: index for index, label in enumerate(SENTIMENTS)}

# Rows: O, C, E, A, N. Columns follow MELD_EMOTIONS.
MELD_M0 = torch.tensor(
    [
        [-1.0, 1.0, 2.0, 0.0, -0.5, 0.0, 0.5],
        [2.0, -0.5, -1.0, 0.5, -0.5, 0.0, -1.0],
        [-1.5, 2.0, 1.0, 1.0, -1.0, 0.0, -0.5],
        [0.5, 1.5, 0.0, -2.0, 1.0, -2.0, 0.0],
        [-2.0, -1.0, 0.5, 1.5, 2.0, 1.0, 2.5],
    ],
    dtype=torch.float32,
)


def iemocap_m0() -> torch.Tensor:
    """Build the paper's IEMOCAP-aligned prior from the MELD prior."""

    columns = {label: MELD_M0[:, index] for index, label in enumerate(MELD_EMOTIONS)}
    return torch.stack(
        [
            columns["joy"],
            columns["sadness"],
            columns["neutral"],
            columns["anger"],
            0.5 * (columns["joy"] + columns["surprise"]),
            0.5 * (columns["anger"] + columns["sadness"]),
        ],
        dim=1,
    )


def iemocap_sentiment(emotion_id: int) -> int:
    if emotion_id in (0, 4):
        return SENTIMENT_TO_ID["positive"]
    if emotion_id == 2:
        return SENTIMENT_TO_ID["neutral"]
    return SENTIMENT_TO_ID["negative"]
