# Data preparation

The repository does not redistribute MELD, IEMOCAP, or pretrained model
weights. Obtain each resource from its official provider and comply with its
license.

## MELD

`configs/meld.yaml` expects:

```text
data/MELD/
├── train/*.mp4
├── dev/*.mp4
├── test/*.mp4
├── train_sent_emo.csv
├── dev_sent_emo.csv
└── test_sent_emo.csv
```

Build the conversation-oriented metadata used by this code from the official
CSV files:

```bash
python -m p2m.tools.prepare_meld_metadata \
  --raw-root data/MELD --output-root data/meld
```

This creates:

```text
data/meld/train.json
data/meld/valid.json
data/meld/test.json
```

Each JSON file is a list of conversations. A conversation contains
`conversation_ID` and a `conversation` list; every utterance contains
`utterance_ID`, `speaker`, `text`, `emotion`, and `video_name`. The audit command
cross-checks JSON and CSV labels before feature extraction.

MELD video filenames such as `dia0utt0.mp4` in JSON are mapped to
`dia0_utt0.mp4` on disk. Missing or undecodable audio/video is represented by a
zero feature vector and a false modality mask; text remains available.

## IEMOCAP

The core reproduction reads the common nine-field DialogueRNN-style pickle:

```text
data/iemocap/IEMOCAP_features_raw.pkl
```

The fields are video IDs, local speaker labels, emotion labels, 100-dimensional
text features, 100-dimensional audio features, 512-dimensional visual features,
utterance text, train conversation IDs, and test conversation IDs.

The 120 train-side conversations are split deterministically into 108 train and
12 validation conversations with seed 42. The 31 Session-5 conversations are
the test set. Actor identities are `Session + M/F`; consequently the train/val
side contains eight actors and the test side contains two unseen actors.

## Pretrained models

Default local paths are:

```text
models/roberta-base/
models/hubert-base-ls960/
models/resnet18/resnet18.pth
models/bertweet/                  # optional
```

Edit the YAML paths if you use a shared model cache. Hugging Face components are
loaded with `local_files_only=True` to make model provenance explicit.

## Generated files

Feature shards, manifests, checkpoints, predictions, and reports are written to
`artifacts/`, which is ignored by Git.
