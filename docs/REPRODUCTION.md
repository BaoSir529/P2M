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

## Seeds and metrics

The default formal seeds are `13, 21, 42, 87, 100`. The main metrics are
accuracy, weighted F1, and per-class F1. Model selection is controlled by each
variant's `training.monitor` setting.

## Human-rated persona prior

Generate three independent observer Mini-IPIP forms with:

```bash
python -m p2m.tools.prepare_persona_questionnaire \
  --output-root artifacts/persona_questionnaire
```

After the three raters independently complete their CSV files, validate and
aggregate them:

```bash
python -m p2m.tools.score_persona_questionnaire \
  artifacts/persona_questionnaire/forms/rater_01.csv \
  artifacts/persona_questionnaire/forms/rater_02.csv \
  artifacts/persona_questionnaire/forms/rater_03.csv \
  --output artifacts/persona_questionnaire/observer_persona_priors.json
```

Pass the resulting JSON with `--persona-prior-file`. Never describe synthetic,
AI-generated, or author-invented values as independent expert annotations.

## Persona holdout

`--persona-mask-speakers` preserves a selected speaker's supervised utterances
but masks their speaker-specific persona prior during training. Evaluation tools
can then compare the shared `Other` prior, train-history prior, and an external
human-rated B5 prior while keeping model weights and multimodal input fixed.

The held-out target subsets for distinct speakers are disjoint. To report a
combined result, sum their raw confusion matrices and recompute metrics; do not
average speaker-level weighted-F1 values.
