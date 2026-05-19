'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


def _default_project_dir() -> Path:
    'English documentation.'
    return Path(__file__).resolve().parent


def _default_data_dir() -> str:
    'English documentation.'
    return os.environ.get("P2M_DATA_DIR", str(_default_project_dir() / "data" / "meld"))


def _default_iemocap_pickle_file() -> str:
    'English documentation.'
    return os.environ.get(
        "IEMOCAP_PICKLE_FILE",
        str(_default_project_dir() / "data" / "IEMOCAP_features_raw.pkl"),
    )


def _default_roberta_path() -> str:
    'English documentation.'
    return os.environ.get("ROBERTA_CACHE_PATH", "roberta-base")


def _default_output_dir() -> str:
    'English documentation.'
    return str(_default_project_dir() / "outputs")


def _default_cache_dir() -> str:
    'English documentation.'
    return str(_default_project_dir() / "cache")


@dataclass
class P2MConfig:
    'English documentation.'

    # English note.
    dataset_name: str = "meld"
    data_dir: str = field(default_factory=_default_data_dir)
    train_file: str = "train.json"
    valid_file: str = "valid.json"
    test_file: str = "test.json"
    iemocap_pickle_file: str = field(default_factory=_default_iemocap_pickle_file)
    iemocap_valid_ratio: float = 0.1
    output_dir: str = field(default_factory=_default_output_dir)
    cache_dir: str = field(default_factory=_default_cache_dir)
    roberta_cache_path: str = field(default_factory=_default_roberta_path)
    local_files_only: bool = False

    # English note.
    emotion_labels: List[str] = field(
        default_factory=lambda: ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
    )
    sentiment_labels: List[str] = field(default_factory=lambda: ["positive", "negative", "neutral"])
    sentiment_from_emotion: Dict[str, str] = field(
        default_factory=lambda: {
            "neutral": "neutral",
            "joy": "positive",
            "surprise": "positive",
            "anger": "negative",
            "sadness": "negative",
            "disgust": "negative",
            "fear": "negative",
        }
    )
    unknown_speaker: str = "other"
    min_speaker_utterances: int = 10

    # English note.
    max_len: int = 256
    feat_dim: int = 768
    freeze_roberta_layers: int = 6
    dropout: float = 0.3
    utterance_context_layers: int = 0
    utterance_context_heads: int = 4

    # English note.
    persona_prior_dim: int = 5
    persona_latent_dim: int = 128
    persona_hidden_dim: int = 256
    persona_dropout: float = 0.1
    enable_persona_modulation: bool = True
    disable_pve: bool = False
    fusion_mode: str = "film"  # film / concat / none
    eval_use_mu: bool = True
    freeze_persona_encoder: bool = False
    film_scale: float = 0.1
    emotion_persona_fusion: str = "film"
    persona_residual_scale: float = 1.0

    # English note.
    lambda_e: float = 1.0
    lambda_s: float = 0.5
    lambda_p: float = 0.5

    # English note.
    lambda_struct: float = 0.2
    lambda_dist: float = 0.05
    lambda_cons: float = 0.1
    lambda_kl: float = 0.1
    distinct_delta: float = 0.3
    delta_m_l2: float = 1.0

    # English note.
    epochs: int = 20
    batch_size: int = 6
    num_workers: int = 4
    lr: float = 1e-4
    lr_roberta: float = 1e-5
    lr_persona: float = 1e-4
    weight_decay: float = 1e-4
    adam_epsilon: float = 1e-8
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.0
    class_weight_power: float = 0.0
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    early_stop_patience: int = 5
    seed: int = 42
    accelerator: str = "auto"
    devices: str = "1"
    precision: str = "32-true"
    log_every_n_steps: int = 10
    fast_dev_run: bool = False
    limit_train_batches: Optional[float] = None
    limit_val_batches: Optional[float] = None
    limit_test_batches: Optional[float] = None

    # English note.
    emotion_class_weights: List[float] = field(default_factory=list)
    sentiment_class_weights: List[float] = field(default_factory=list)

    # English note.
    experiment_name: str = "p2m_text"
    monitor_metric: str = "val_emotion_f1"
    export_persona_path: str = ""
    export_results_path: str = ""
    efficiency_warmup_batches: int = 20
    efficiency_measure_batches: int = 100

    def __post_init__(self) -> None:
        'English documentation.'
        self.dataset_name = self.dataset_name.lower()
        if self.dataset_name == "iemocap":
            self.emotion_labels = ["happy", "sad", "neutral", "anger", "excited", "frustrated"]
            self.sentiment_from_emotion = {
                "happy": "positive",
                "excited": "positive",
                "neutral": "neutral",
                "anger": "negative",
                "sad": "negative",
                "frustrated": "negative",
            }

        if self.fusion_mode not in {"film", "concat", "none"}:
            raise ValueError('English documentation.')
        if self.disable_pve and self.persona_latent_dim != self.persona_prior_dim:
            # English note.
            pass

        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

    @property
    def num_emotions(self) -> int:
        'English documentation.'
        return len(self.emotion_labels)

    @property
    def num_sentiments(self) -> int:
        'English documentation.'
        return len(self.sentiment_labels)

    @property
    def emotion2id(self) -> Dict[str, int]:
        'English documentation.'
        return {name.lower(): i for i, name in enumerate(self.emotion_labels)}

    @property
    def sentiment2id(self) -> Dict[str, int]:
        'English documentation.'
        return {name.lower(): i for i, name in enumerate(self.sentiment_labels)}

    def split_path(self, split: str) -> Path:
        'English documentation.'
        if self.dataset_name == "iemocap":
            return Path(self.iemocap_pickle_file)
        file_map = {"train": self.train_file, "valid": self.valid_file, "test": self.test_file}
        if split not in file_map:
            raise ValueError('English documentation.')
        return Path(self.data_dir) / file_map[split]

    def to_dict(self) -> Dict:
        'English documentation.'
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        'English documentation.'
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


def add_config_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    'English documentation.'
    parser.add_argument("--dataset_name", type=str, default=None, help='English documentation.')
    parser.add_argument("--data_dir", type=str, default=None, help='English documentation.')
    parser.add_argument("--iemocap_pickle_file", type=str, default=None, help='English documentation.')
    parser.add_argument("--iemocap_valid_ratio", type=float, default=None, help='English documentation.')
    parser.add_argument("--roberta_cache_path", type=str, default=None, help='English documentation.')
    parser.add_argument("--local_files_only", action="store_true", help="Load RoBERTa only from local files.")
    parser.add_argument("--output_dir", type=str, default=None, help='English documentation.')
    parser.add_argument("--cache_dir", type=str, default=None, help='English documentation.')
    parser.add_argument("--experiment_name", type=str, default=None, help='English documentation.')
    parser.add_argument("--batch_size", type=int, default=None, help="batch size")
    parser.add_argument("--epochs", type=int, default=None, help='English documentation.')
    parser.add_argument("--dropout", type=float, default=None, help='English documentation.')
    parser.add_argument("--weight_decay", type=float, default=None, help="AdamW weight decay")
    parser.add_argument("--warmup_ratio", type=float, default=None, help='English documentation.')
    parser.add_argument("--label_smoothing", type=float, default=None, help='English documentation.')
    parser.add_argument("--class_weight_power", type=float, default=None, help='English documentation.')
    parser.add_argument("--freeze_roberta_layers", type=int, default=None, help='English documentation.')
    parser.add_argument("--utterance_context_layers", type=int, default=None, help='English documentation.')
    parser.add_argument("--utterance_context_heads", type=int, default=None, help='English documentation.')
    parser.add_argument("--early_stop_patience", type=int, default=None, help='English documentation.')
    parser.add_argument("--max_len", type=int, default=None, help='English documentation.')
    parser.add_argument("--lr", type=float, default=None, help='English documentation.')
    parser.add_argument("--lr_roberta", type=float, default=None, help='English documentation.')
    parser.add_argument("--lr_persona", type=float, default=None, help='English documentation.')
    parser.add_argument("--lambda_e", type=float, default=None, help='English documentation.')
    parser.add_argument("--lambda_s", type=float, default=None, help='English documentation.')
    parser.add_argument("--lambda_p", type=float, default=None, help='English documentation.')
    parser.add_argument("--lambda_struct", type=float, default=None, help='English documentation.')
    parser.add_argument("--lambda_dist", type=float, default=None, help='English documentation.')
    parser.add_argument("--lambda_cons", type=float, default=None, help='English documentation.')
    parser.add_argument("--lambda_kl", type=float, default=None, help='English documentation.')
    parser.add_argument("--film_scale", type=float, default=None, help='English documentation.')
    parser.add_argument("--persona_dropout", type=float, default=None, help='English documentation.')
    parser.add_argument("--emotion_persona_fusion", type=str, default=None, choices=["film", "residual_film", "none"], help='English documentation.')
    parser.add_argument("--persona_residual_scale", type=float, default=None, help='English documentation.')
    parser.add_argument("--fusion_mode", type=str, default=None, choices=["film", "concat", "none"], help='English documentation.')
    parser.add_argument("--no_persona", action="store_true", help='English documentation.')
    parser.add_argument("--no_pve", action="store_true", help='English documentation.')
    parser.add_argument("--no_film", action="store_true", help='English documentation.')
    parser.add_argument("--freeze_persona_encoder", action="store_true", help='English documentation.')
    parser.add_argument("--disable_struct", action="store_true", help='English documentation.')
    parser.add_argument("--disable_dist", action="store_true", help='English documentation.')
    parser.add_argument("--disable_cons", action="store_true", help='English documentation.')
    parser.add_argument("--disable_kl", action="store_true", help='English documentation.')
    parser.add_argument("--fast_dev_run", action="store_true", help="Lightning fast_dev_run")
    parser.add_argument("--limit_train_batches", type=str, default=None, help='English documentation.')
    parser.add_argument("--limit_val_batches", type=str, default=None, help='English documentation.')
    parser.add_argument("--limit_test_batches", type=str, default=None, help='English documentation.')
    parser.add_argument("--num_workers", type=int, default=None, help='English documentation.')
    parser.add_argument("--seed", type=int, default=None, help='English documentation.')
    parser.add_argument("--devices", type=str, default=None, help='English documentation.')
    parser.add_argument("--accelerator", type=str, default=None, help='English documentation.')
    return parser


def parse_batch_limit(value: Optional[str]) -> Optional[int | float]:
    'English documentation.'
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if "." not in text:
        return int(text)
    parsed = float(text)
    if parsed >= 1.0:
        return int(parsed)
    return parsed


def config_from_args(args: argparse.Namespace) -> P2MConfig:
    'English documentation.'
    kwargs = {}
    limit_keys = {"limit_train_batches", "limit_val_batches", "limit_test_batches"}
    for key in P2MConfig.__dataclass_fields__.keys():
        if hasattr(args, key):
            value = getattr(args, key)
            if value is not None:
                kwargs[key] = parse_batch_limit(value) if key in limit_keys else value

    cfg = P2MConfig(**kwargs)
    if getattr(args, "no_persona", False):
        cfg.enable_persona_modulation = False
        cfg.fusion_mode = "none"
    if getattr(args, "no_pve", False):
        cfg.disable_pve = True
    if getattr(args, "no_film", False):
        cfg.fusion_mode = "concat"
    if getattr(args, "freeze_persona_encoder", False):
        cfg.freeze_persona_encoder = True
    if getattr(args, "disable_struct", False):
        cfg.lambda_struct = 0.0
    if getattr(args, "disable_dist", False):
        cfg.lambda_dist = 0.0
    if getattr(args, "disable_cons", False):
        cfg.lambda_cons = 0.0
    if getattr(args, "disable_kl", False):
        cfg.lambda_kl = 0.0
    if getattr(args, "fast_dev_run", False):
        cfg.fast_dev_run = True
    return cfg
