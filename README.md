# Persona Prior Training Framework

This repository contains a clean text-only implementation of a persona-prior training framework for emotion recognition in conversations.

The project supports two datasets:

- MELD, stored in `data/meld`
- IEMOCAP, stored in `data/IEMOCAP_features_raw.pkl`

The main idea is to build speaker-level persona priors from historical emotion distributions in the training split, encode those priors with a persona variational encoder, and inject the resulting persona representation into a RoBERTa-based utterance emotion classifier through FiLM modulation.

## Project Layout

```text
.
├── config.py                      # Shared configuration
├── dataloader.py                  # MELD and IEMOCAP dataloaders
├── emotion_classify.py            # RoBERTa + P2M model
├── persona_prior.py               # Historical emotion statistics and persona prior construction
├── personaencoder.py              # Persona variational encoder
├── persona_modules.py             # FiLM fusion and persona regularization losses
├── train.py                       # P2M/persona training entry
├── evaluate.py                    # P2M checkpoint evaluation
├── inference.py                   # P2M inference
├── emotion_predict/               # Pure text emotion classifier and persona connector
├── data/                          # Included MELD and IEMOCAP data
├── outputs/                       # Runtime outputs, ignored by git
└── cache/                         # Runtime persona-prior cache, ignored by git
```

## Environment

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate p2m-text
```

The default RoBERTa model name is `roberta-base`. If you use a local model directory, set:

```bash
export ROBERTA_CACHE_PATH=/path/to/roberta-base
```

or pass `--roberta_cache_path /path/to/roberta-base --local_files_only` in commands.

## Quick Smoke Test

```bash
bash run.bash smoke
```

This runs a one-batch MELD training check for both the persona model and the text emotion classifier.

## Train Persona Model

MELD:

```bash
bash run.bash train_p2m_meld
```

IEMOCAP:

```bash
bash run.bash train_p2m_iemocap
```

Persona modules are exported to:

```text
outputs/persona_exports/<experiment_name>/persona_module.pt
```

## Train Text Emotion Classifier

MELD baseline:

```bash
bash run.bash train_emotion_meld
```

IEMOCAP baseline:

```bash
bash run.bash train_emotion_iemocap
```

## Evaluate Text Emotion Classifier

Example for MELD:

```bash
python emotion_predict/evaluate.py \
  --checkpoint outputs/checkpoints/emotion_meld/best.ckpt \
  --split test \
  --output_json outputs/results/emotion_meld_test.json \
  --accelerator gpu \
  --devices 1
```

Evaluate with a trained persona module:

```bash
python emotion_predict/evaluate.py \
  --checkpoint outputs/checkpoints/emotion_meld/best.ckpt \
  --split test \
  --enable_persona_connector \
  --persona_module_path outputs/persona_exports/p2m_meld/persona_module.pt \
  --output_json outputs/results/emotion_meld_persona_test.json \
  --accelerator gpu \
  --devices 1
```

## Dataset Notes

MELD uses JSON files in `data/meld`.

IEMOCAP uses `data/IEMOCAP_features_raw.pkl`. The adapter reads the pickle with a Python 2 compatibility fallback and maps the six label ids as:

```text
0 happy
1 sad
2 neutral
3 anger
4 excited
5 frustrated
```

The IEMOCAP official test set is Session 5. The validation split is deterministically sampled from the official training set using `seed` and `iemocap_valid_ratio`.

## Common Options

```text
--dataset_name meld|iemocap
--batch_size 6
--epochs 8
--accelerator gpu
--devices 1
--roberta_cache_path /path/to/roberta-base
--local_files_only
```

GPU selection is controlled through `CUDA_VISIBLE_DEVICES`.

Example:

```bash
CUDA_VISIBLE_DEVICES=3 bash run.bash train_emotion_meld
```
