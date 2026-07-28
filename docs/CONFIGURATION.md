# Configuration

Both dataset YAML files contain four main sections.

- `dataset`: paths, feature dimensions, labels, split policy, and the minimum
  number of training utterances required for a speaker-specific persona prior.
- `model`: hidden dimensions, latent persona size, dropout, and loss weights.
- `training`: optimizer settings, precision, devices, checkpoint roots, and
  early stopping.
- `wandb`: project metadata. Use `entity: null` to select the entity associated
  with the active W&B login, or pass `--no-wandb`.

`enhanced` and `advanced` override selected model/training fields only when the
corresponding `--variant` is selected.

All distributed paths are relative to the repository root. Commands should be
run from that root, or paths should be replaced with absolute paths appropriate
for the local machine.

Useful command-line overrides include:

```text
--feature-root PATH
--persona-prior-file PATH
--persona-mask-speakers SPEAKER [SPEAKER ...]
--devices N
--strategy ddp
--batch-size N
--accumulate-grad-batches N
--learning-rate FLOAT
--max-epochs N
--no-wandb
```

Run `python train.py --help` for the complete list.
