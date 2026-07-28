# P2M

Official-style PyTorch Lightning implementation of **P2M: Persona-like Prior
Modulation for Multimodal Emotion Recognition in Conversation**.

[中文说明](README_ZH.md)

P2M estimates a reproducible speaker-level persona prior from training-set
emotion history, maps it into a latent persona space, and uses FiLM modulation
to condition multimodal emotion representations. The repository supports MELD
and IEMOCAP, the full P2M model, the no-persona baseline, context-enhanced
variants, human-rated B5 priors, and persona-holdout evaluation.

## Repository contents

```text
P2M-git/
├── configs/                 # Portable MELD and IEMOCAP configurations
├── data/                    # Dataset placement instructions only
├── docs/                    # Data, configuration, and reproduction guides
├── models/                  # Pretrained-model placement instructions only
├── p2m/
│   ├── data/                # Dataset parsing and Lightning data module
│   ├── features/            # MELD text/audio/visual feature extraction
│   ├── lightning/           # Training and evaluation module
│   ├── models/              # P2M and baseline architectures
│   └── tools/               # Auditing, reporting, and persona experiments
├── tests/
├── train.py
├── environment.yml
└── pyproject.toml
```

Datasets, pretrained weights, extracted features, checkpoints, W&B logs, and
completed human-rating forms are intentionally not distributed. See
[docs/DATA.md](docs/DATA.md).

## Installation

The reference environment uses Python 3.10, PyTorch 2.8, and PyTorch Lightning
2.5.6. A CUDA-capable GPU is recommended.

```bash
conda env create -f environment.yml
conda activate p2m
pip install -e .
```

If the PyTorch wheel selected by pip does not match your CUDA driver, install a
compatible PyTorch build first and then run `pip install -e . --no-deps`.

## Data and pretrained models

Prepare the following paths, or edit the two YAML files:

```text
data/
├── MELD/
│   ├── train/*.mp4
│   ├── dev/*.mp4
│   ├── test/*.mp4
│   ├── train_sent_emo.csv
│   ├── dev_sent_emo.csv
│   └── test_sent_emo.csv
├── meld/{train,valid,test}.json
└── iemocap/IEMOCAP_features_raw.pkl

models/
├── roberta-base/
├── hubert-base-ls960/
├── resnet18/resnet18.pth
└── bertweet/                 # optional advanced MELD variant
```

The feature extractors load models with `local_files_only=True`; no model is
silently downloaded during an experiment.

## Reproduction workflow

Run commands from the repository root.

```bash
# 1. Audit the prepared datasets
python -m p2m.tools.prepare_meld_metadata \
  --raw-root data/MELD --output-root data/meld
python -m p2m.data.audit --dataset meld --config configs/meld.yaml
python -m p2m.data.audit --dataset iemocap --config configs/iemocap.yaml

# 2. Extract and validate MELD features
python -m p2m.features.extract_meld --config configs/meld.yaml
python -m p2m.features.validate_cache --config configs/meld.yaml

# 3. Smoke tests without W&B
python train.py --config configs/meld.yaml --variant full --seed 42 \
  --limit-train-batches 1 --limit-val-batches 1 --limit-test-batches 1 \
  --max-epochs 1 --no-wandb

# 4. Main runs
python train.py --config configs/meld.yaml --variant enhanced --seed 42
python train.py --config configs/iemocap.yaml --variant full --seed 42

# 5. Five-seed experiment
python -m p2m.tools.run_seeds \
  --config configs/meld.yaml --variants full no_persona
```

W&B is enabled unless `--no-wandb` is passed. Set `wandb.entity` in the YAML or
leave it as `null` to use the default entity associated with your login.

## Model variants

- `full`: the core P2M architecture and persona regularizers.
- `no_persona`: the same multimodal backbone and task heads without the persona
  prior, PVE, FiLM, or persona regularization.
- `enhanced`: conversational context and class-imbalance improvements while
  retaining the persona path.
- `advanced`: supervised PLM fine-tuning with contextual text encoding; this is
  still supervised classification and does not use an LLM.

See [docs/REPRODUCTION.md](docs/REPRODUCTION.md) for the loss definition,
splits, expected dimensions, and persona experiments.

## Tests

```bash
pytest -q
```

Tests requiring licensed datasets or extracted MELD features are skipped when
those files are absent. After preparing the data, `tests/test_data.py` becomes
an integration test for counts, split isolation, feature shapes, and known
missing-media handling.

## Dataset statistics used by the code

| Dataset | Split | Conversations | Utterances | Unique speakers |
|---|---|---:|---:|---:|
| MELD | Train/Validation | 1,152 | 11,098 | 274 |
| MELD | Test | 280 | 2,610 | 100 |
| IEMOCAP | Train/Validation | 120 | 5,810 | 8 |
| IEMOCAP | Test | 31 | 1,623 | 2 |

IEMOCAP actor IDs use `Session + M/F` (for example, `Ses03F`). Session 5 is the
test set, so its two actors are unseen during training.

## License and citation

The code is released under the [MIT License](LICENSE). Dataset and pretrained
model licenses remain with their respective owners.

If you use this repository, please cite the accompanying P2M paper. A final
BibTeX entry should be added after publication metadata is available.
