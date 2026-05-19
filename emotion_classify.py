'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
from transformers import RobertaModel

from config import P2MConfig
from persona_modules import PersonaConcatFusion, PersonaFiLM
from persona_prior import EmotionPersonaMapping, PersonaPriorCache, PersonaPriorTable
from personaencoder import PersonaEncodingOutput, PersonaVariationalEncoder


@dataclass
class P2MModelOutput:
    'English documentation.'

    emotion_logits: torch.Tensor
    sentiment_logits: Optional[torch.Tensor]
    speaker_logits: Optional[torch.Tensor]
    raw_features: torch.Tensor
    fused_features: torch.Tensor
    all_persona_prior: Optional[torch.Tensor]
    all_persona_z: Optional[torch.Tensor]
    pve_mu: Optional[torch.Tensor]
    pve_logvar: Optional[torch.Tensor]
    valid_speaker_mask: Optional[torch.Tensor]
    delta_m: Optional[torch.Tensor]


class MLPClassifierHead(nn.Module):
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


class TextBackboneWithP2M(nn.Module):
    'English documentation.'

    def __init__(
        self,
        config: P2MConfig,
        tokenizer_len: int,
        num_speakers: int,
        persona_cache: PersonaPriorCache,
    ) -> None:
        'English documentation.'
        super().__init__()
        self.config = config
        self.num_speakers = num_speakers
        self.feature_dim = config.feat_dim
        self.persona_table = PersonaPriorTable(persona_cache, config)
        self.persona_mapping = EmotionPersonaMapping(config)

        self.roberta = RobertaModel.from_pretrained(
            config.roberta_cache_path,
            local_files_only=config.local_files_only,
        )
        self.roberta.resize_token_embeddings(tokenizer_len)
        self._freeze_roberta_layers(config.freeze_roberta_layers)

        self.effective_persona_dim = config.persona_prior_dim if config.disable_pve else config.persona_latent_dim
        self.pve: Optional[PersonaVariationalEncoder]
        if config.disable_pve:
            self.pve = None
        else:
            self.pve = PersonaVariationalEncoder(
                in_dim=config.persona_prior_dim,
                hidden_dim=config.persona_hidden_dim,
                latent_dim=config.persona_latent_dim,
                dropout=config.persona_dropout,
            )
            if config.freeze_persona_encoder:
                for param in self.pve.parameters():
                    param.requires_grad = False

        if config.enable_persona_modulation and config.fusion_mode == "film":
            self.film = PersonaFiLM(
                persona_dim=self.effective_persona_dim,
                feature_dim=config.feat_dim,
                hidden_dim=config.persona_hidden_dim,
                dropout=config.persona_dropout,
                scale=config.film_scale,
            )
            self.concat_fusion = None
        elif config.enable_persona_modulation and config.fusion_mode == "concat":
            self.film = None
            self.concat_fusion = PersonaConcatFusion(
                persona_dim=self.effective_persona_dim,
                feature_dim=config.feat_dim,
                dropout=config.dropout,
            )
        else:
            self.film = None
            self.concat_fusion = None

        self.emotion_classifier = MLPClassifierHead(config.feat_dim, config.num_emotions, config.dropout)
        self.sentiment_classifier = MLPClassifierHead(config.feat_dim, config.num_sentiments, config.dropout)
        self.speaker_classifier = MLPClassifierHead(config.feat_dim, num_speakers, config.dropout)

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
        gather_index = safe_clause.unsqueeze(-1).expand(batch_size, safe_clause.size(1), hidden_size)
        return torch.gather(token_features, dim=1, index=gather_index)

    def _encode_all_persona(self) -> Dict[str, Optional[torch.Tensor]]:
        'English documentation.'
        if not self.config.enable_persona_modulation:
            return {
                "prior": None,
                "z": None,
                "mu": None,
                "logvar": None,
                "valid_mask": None,
                "delta_m": None,
            }

        freq = self.persona_table.emotion_frequency
        valid_mask = self.persona_table.valid_speaker_mask
        prior = self.persona_mapping(freq, valid_mask)

        if self.config.disable_pve:
            z = prior
            mu = None
            logvar = None
        else:
            sample = self.training or not self.config.eval_use_mu
            encoded: PersonaEncodingOutput = self.pve(prior, sample=sample)
            z = encoded.z
            mu = encoded.mu
            logvar = encoded.logvar

        return {
            "prior": prior,
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "valid_mask": valid_mask,
            "delta_m": self.persona_mapping.delta_m,
        }

    def forward(
        self,
        roberta_token: torch.Tensor,
        roberta_masks: torch.Tensor,
        roberta_clause: torch.Tensor,
        speaker_ids: torch.Tensor,
        return_aux: bool = True,
    ) -> P2MModelOutput:
        'English documentation.'
        token_features = self.roberta(roberta_token, attention_mask=roberta_masks).last_hidden_state
        raw_features = self._gather_utterance_features(token_features, roberta_clause)
        persona_state = self._encode_all_persona()

        fused_features = raw_features
        if self.config.enable_persona_modulation and persona_state["z"] is not None:
            utterance_persona = self.persona_table.lookup(speaker_ids, persona_state["z"])
            if self.film is not None:
                fused_features = self.film(raw_features, utterance_persona)
            elif self.concat_fusion is not None:
                fused_features = self.concat_fusion(raw_features, utterance_persona)

        emotion_logits = self.emotion_classifier(fused_features)
        sentiment_logits = self.sentiment_classifier(fused_features) if return_aux else None
        speaker_logits = self.speaker_classifier(fused_features) if return_aux else None
        return P2MModelOutput(
            emotion_logits=emotion_logits,
            sentiment_logits=sentiment_logits,
            speaker_logits=speaker_logits,
            raw_features=raw_features,
            fused_features=fused_features,
            all_persona_prior=persona_state["prior"],
            all_persona_z=persona_state["z"],
            pve_mu=persona_state["mu"],
            pve_logvar=persona_state["logvar"],
            valid_speaker_mask=persona_state["valid_mask"],
            delta_m=persona_state["delta_m"],
        )

    def persona_parameter_count(self) -> int:
        'English documentation.'
        modules = [self.persona_mapping]
        if self.pve is not None:
            modules.append(self.pve)
        if self.film is not None:
            modules.append(self.film)
        if self.concat_fusion is not None:
            modules.append(self.concat_fusion)
        return sum(param.numel() for module in modules for param in module.parameters())

    def export_persona_state(self) -> Dict:
        'English documentation.'
        payload = {
            "persona_mapping": self.persona_mapping.state_dict(),
            "persona_table": self.persona_table.state_dict(),
            "speaker_order": self.persona_table.speaker_order,
            "config": self.config.to_dict(),
        }
        if self.pve is not None:
            payload["pve"] = self.pve.state_dict()
        if self.film is not None:
            payload["film"] = self.film.state_dict()
        if self.concat_fusion is not None:
            payload["concat_fusion"] = self.concat_fusion.state_dict()
        return payload
