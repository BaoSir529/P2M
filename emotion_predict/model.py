'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from transformers import RobertaModel

from path_utils import ensure_project_root_on_path

ensure_project_root_on_path()

from config import P2MConfig
from persona_modules import PersonaFiLM
from persona_prior import EmotionPersonaMapping
from personaencoder import PersonaEncodingOutput, PersonaVariationalEncoder


@dataclass
class EmotionPredictorOutput:
    'English documentation.'

    emotion_logits: torch.Tensor
    raw_features: torch.Tensor
    fused_features: torch.Tensor


class EmotionClassifierHead(nn.Module):
    'English documentation.'

    def __init__(self, input_dim: int, num_classes: int, dropout: float) -> None:
        'English documentation.'
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.GELU(),
            nn.LayerNorm(input_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(input_dim * 2, input_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        return self.net(features)


class LoadedPersonaTable(nn.Module):
    'English documentation.'

    def __init__(self, state_dict: Dict[str, torch.Tensor], speaker_order: list[str]) -> None:
        'English documentation.'
        super().__init__()
        self.speaker_order = speaker_order
        self.register_buffer("emotion_frequency", state_dict["emotion_frequency"].detach().clone())
        self.register_buffer("valid_speaker_mask", state_dict["valid_speaker_mask"].detach().clone().bool())

    def lookup(self, speaker_ids: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        safe_ids = speaker_ids.clamp(min=0, max=values.size(0) - 1)
        return values[safe_ids]


class LoadedPersonaConnector(nn.Module):
    'English documentation.'

    def __init__(
        self,
        persona_module_path: str | Path,
        feature_dim: int,
        freeze: bool = True,
        fusion_mode: str = "film",
        residual_scale: float = 1.0,
    ) -> None:
        'English documentation.'
        super().__init__()
        path = Path(persona_module_path)
        if not path.exists():
            raise FileNotFoundError('English documentation.')
        payload = torch.load(path, map_location="cpu")
        self.export_config = P2MConfig(**payload["config"])
        self.feature_dim = feature_dim
        self.fusion_mode = fusion_mode
        self.residual_scale = residual_scale
        self.table = LoadedPersonaTable(payload["persona_table"], payload["speaker_order"])
        self.mapping = EmotionPersonaMapping(self.export_config)
        self.mapping.load_state_dict(payload["persona_mapping"], strict=True)

        if "pve" in payload:
            self.pve: Optional[PersonaVariationalEncoder] = PersonaVariationalEncoder(
                in_dim=self.export_config.persona_prior_dim,
                hidden_dim=self.export_config.persona_hidden_dim,
                latent_dim=self.export_config.persona_latent_dim,
                dropout=self.export_config.persona_dropout,
            )
            self.pve.load_state_dict(payload["pve"], strict=True)
            persona_dim = self.export_config.persona_latent_dim
        else:
            self.pve = None
            persona_dim = self.export_config.persona_prior_dim

        self.film = PersonaFiLM(
            persona_dim=persona_dim,
            feature_dim=feature_dim,
            hidden_dim=self.export_config.persona_hidden_dim,
            dropout=self.export_config.persona_dropout,
            scale=self.export_config.film_scale,
        )
        if "film" in payload:
            self.film.load_state_dict(payload["film"], strict=False)

        if freeze:
            self.freeze_parameters()

    def freeze_parameters(self) -> None:
        'English documentation.'
        for param in self.parameters():
            param.requires_grad = False

    def encode_all_speakers(self, sample: bool) -> torch.Tensor:
        'English documentation.'
        prior = self.mapping(self.table.emotion_frequency, self.table.valid_speaker_mask)
        if self.pve is None:
            return prior
        encoded: PersonaEncodingOutput = self.pve(prior, sample=sample)
        return encoded.z

    def forward(self, features: torch.Tensor, speaker_ids: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        if self.fusion_mode == "none":
            return features
        all_persona = self.encode_all_speakers(sample=self.training and any(p.requires_grad for p in self.parameters()))
        utterance_persona = self.table.lookup(speaker_ids, all_persona)
        film_features = self.film(features, utterance_persona)
        if self.fusion_mode == "residual_film":
            return features + self.residual_scale * (film_features - features)
        return film_features


class RobertaEmotionPredictor(nn.Module):
    'English documentation.'

    def __init__(
        self,
        config: P2MConfig,
        tokenizer_len: int,
        persona_module_path: str = "",
        enable_persona_connector: bool = False,
        freeze_persona_connector: bool = True,
    ) -> None:
        'English documentation.'
        super().__init__()
        self.config = config
        self.roberta = RobertaModel.from_pretrained(
            config.roberta_cache_path,
            local_files_only=config.local_files_only,
        )
        self.roberta.resize_token_embeddings(tokenizer_len)
        self._freeze_roberta_layers(config.freeze_roberta_layers)
        self.utterance_context: Optional[nn.TransformerEncoder] = None
        self.utterance_context_norm: Optional[nn.LayerNorm] = None
        if config.utterance_context_layers > 0:
            context_layer = nn.TransformerEncoderLayer(
                d_model=config.feat_dim,
                nhead=config.utterance_context_heads,
                dim_feedforward=config.feat_dim * 2,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.utterance_context = nn.TransformerEncoder(context_layer, num_layers=config.utterance_context_layers)
            self.utterance_context_norm = nn.LayerNorm(config.feat_dim)
        self.persona_connector: Optional[LoadedPersonaConnector] = None
        if enable_persona_connector:
            self.persona_connector = LoadedPersonaConnector(
                persona_module_path=persona_module_path,
                feature_dim=config.feat_dim,
                freeze=freeze_persona_connector,
                fusion_mode=config.emotion_persona_fusion,
                residual_scale=config.persona_residual_scale,
            )
        self.classifier = EmotionClassifierHead(config.feat_dim, config.num_emotions, config.dropout)

    def _freeze_roberta_layers(self, num_freeze: int) -> None:
        'English documentation.'
        if num_freeze <= 0:
            return
        encoder = getattr(self.roberta, "encoder", None)
        if encoder is None or not hasattr(encoder, "layer"):
            return
        for layer in encoder.layer[:num_freeze]:
            for param in layer.parameters():
                param.requires_grad = False

    def _gather_utterance_features(self, token_features: torch.Tensor, clause_indices: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        batch_size, _, hidden_size = token_features.shape
        safe_clause = clause_indices.clamp(min=0, max=token_features.size(1) - 1)
        index = safe_clause.unsqueeze(-1).expand(batch_size, safe_clause.size(1), hidden_size)
        return torch.gather(token_features, dim=1, index=index)

    def forward(
        self,
        roberta_token: torch.Tensor,
        roberta_masks: torch.Tensor,
        roberta_clause: torch.Tensor,
        speaker_ids: torch.Tensor,
        utterance_mask: Optional[torch.Tensor] = None,
    ) -> EmotionPredictorOutput:
        'English documentation.'
        token_features = self.roberta(roberta_token, attention_mask=roberta_masks).last_hidden_state
        raw_features = self._gather_utterance_features(token_features, roberta_clause)
        context_features = raw_features
        if self.utterance_context is not None:
            padding_mask = None if utterance_mask is None else ~utterance_mask.bool()
            context_features = self.utterance_context(raw_features, src_key_padding_mask=padding_mask)
            if self.utterance_context_norm is not None:
                context_features = self.utterance_context_norm(context_features)
        fused_features = context_features
        if self.persona_connector is not None:
            fused_features = self.persona_connector(context_features, speaker_ids)
        emotion_logits = self.classifier(fused_features)
        return EmotionPredictorOutput(
            emotion_logits=emotion_logits,
            raw_features=raw_features,
            fused_features=fused_features,
        )
