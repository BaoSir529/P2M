# P2M

Official-style PyTorch Lightning implementation of **P2M: Persona-like Prior
Modulation for Multimodal Emotion Recognition in Conversation**.

[FOR CHINESE](README_ZH.md)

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

# 3. Main runs
python train.py --config configs/meld.yaml --variant enhanced --seed 42
python train.py --config configs/iemocap.yaml --variant full --seed 42
```

## Tests

```bash
pytest -q
```

## License and citation

The code is released under the [MIT License](LICENSE). Dataset and pretrained
model licenses remain with their respective owners.

If you use this repository, please cite the accompanying P2M paper. A final
BibTeX entry should be added after publication metadata is available.
