# Reproduction details

## Core model

Text, audio, and visual features are projected independently to a 256-dimensional
space. A modality-mask-aware softmax gate produces the fused utterance vector.
The speaker-level history distribution is mapped to a five-dimensional
persona-like prior, encoded by the persona variational encoder, and injected
through FiLM:

```text
h_tilde = (1 + gamma) * h + beta
```

Training optimizes emotion, sentiment, and speaker classification together with
the structural, distinctness, consistency, and KL persona objectives. Validation
and test use the PVE mean rather than sampling, making inference deterministic.

The `no_persona` baseline retains the same input features, modality projections,
fusion, and task heads, but removes the persona prior, PVE, FiLM, and persona
regularizers.

## Default feature dimensions

| Dataset | Text | Audio | Visual |
|---|---:|---:|---:|
| MELD | 768 | 768 | 512 |
| IEMOCAP | 100 | 100 | 512 |

MELD uses the final `<s>` RoBERTa representation, masked mean pooling over
HuBERT time steps, and mean pooling over at most eight uniformly sampled
ResNet-18 frame features.
