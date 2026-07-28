from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification

from p2m.constants import MELD_M0, iemocap_m0
from p2m.data.datamodule import DataInfo


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        return -ctx.scale * gradient, None


class ModalityProjection(nn.Sequential):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )


class GatedFusion(nn.Module):
    def __init__(self, feature_dims: tuple[int, int, int], hidden_dim: int, dropout: float):
        super().__init__()
        self.projections = nn.ModuleList(
            [ModalityProjection(dimension, hidden_dim, dropout) for dimension in feature_dims]
        )
        self.gates = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in feature_dims])

    def _fuse(self, features: tuple[torch.Tensor, ...], modality_mask: torch.Tensor):
        projected = torch.stack(
            [layer(value) for layer, value in zip(self.projections, features)], dim=-2
        )
        logits = torch.cat(
            [gate(projected[..., index, :]) for index, gate in enumerate(self.gates)], dim=-1
        )
        valid = modality_mask.any(dim=-1)
        logits = logits.masked_fill(~modality_mask.bool(), torch.finfo(logits.dtype).min)
        weights = F.softmax(logits, dim=-1) * valid.unsqueeze(-1)
        return (projected * weights.unsqueeze(-1)).sum(dim=-2), weights, valid

    def forward(self, features: tuple[torch.Tensor, ...], modality_mask: torch.Tensor):
        fused, weights, valid = self._fuse(features, modality_mask)
        if not valid.all():
            raise ValueError("Every utterance must have at least one available modality")
        return fused, weights

    def fuse_sequence(self, features: tuple[torch.Tensor, ...], modality_mask: torch.Tensor):
        return self._fuse(features, modality_mask)[:2]


class ClassifierHead(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, dropout: float, deep: bool):
        super().__init__()
        self.network = (
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )
            if deep
            else nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


class PersonaVariationalEncoder(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(5),
            nn.Linear(5, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, hidden_dim),
            nn.GELU(),
        )
        self.mean = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, persona: torch.Tensor, sample: bool):
        hidden = self.encoder(persona)
        mean = self.mean(hidden)
        logvar = self.logvar(hidden).clamp(-10.0, 10.0)
        if sample:
            latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        else:
            latent = mean
        return latent, mean, logvar


class FilmModulation(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features: torch.Tensor, persona: torch.Tensor):
        gamma, beta = self.network(persona).chunk(2, dim=-1)
        return (1.0 + gamma) * features + beta, gamma, beta


@dataclass
class P2MOutput:
    emotion_logits: torch.Tensor
    sentiment_logits: torch.Tensor
    speaker_logits: torch.Tensor
    fused: torch.Tensor
    modulated: torch.Tensor
    gate_weights: torch.Tensor
    persona_prior: torch.Tensor | None = None
    persona_latent: torch.Tensor | None = None
    persona_mean: torch.Tensor | None = None
    persona_logvar: torch.Tensor | None = None
    valid_persona_prior: torch.Tensor | None = None
    valid_persona_latent: torch.Tensor | None = None
    valid_persona_mean: torch.Tensor | None = None
    valid_persona_logvar: torch.Tensor | None = None
    domain_logits: torch.Tensor | None = None
    pair_logits: torch.Tensor | None = None


class P2MModel(nn.Module):
    def __init__(self, data_info: DataInfo, model_config: dict, variant: str = "full"):
        super().__init__()
        if variant not in ("full", "no_persona", "enhanced", "advanced"):
            raise ValueError(f"Unknown variant: {variant}")
        self.variant = variant
        self.data_info = data_info
        hidden_dim = int(model_config["hidden_dim"])
        dropout = float(model_config["dropout"])
        latent_dim = int(model_config["persona_latent_dim"])
        self.enhanced = variant in ("enhanced", "advanced")
        self.advanced = variant == "advanced"
        self.use_speaker_relation = False
        enhanced_config = model_config.get(variant, model_config.get("enhanced", {}))
        if self.advanced:
            text_model_path = enhanced_config["text_model_path"]
            self.use_pretrained_emotion_head = bool(
                enhanced_config.get("pretrained_emotion_head", False)
            )
            if self.use_pretrained_emotion_head:
                sequence_model = AutoModelForSequenceClassification.from_pretrained(
                    text_model_path, local_files_only=True, weights_only=False
                )
                self.text_encoder = sequence_model.base_model
                self.pretrained_emotion_classifier = sequence_model.classifier
                labels = {
                    int(index): str(label).strip().lower()
                    for index, label in sequence_model.config.id2label.items()
                }
                expected = tuple(
                    str(label).strip().lower()
                    for label in (
                        "neutral",
                        "joy",
                        "surprise",
                        "anger",
                        "sadness",
                        "disgust",
                        "fear",
                    )
                )
                label_to_index = {label: index for index, label in labels.items()}
                missing = sorted(set(expected) - set(label_to_index))
                if missing or len(labels) != len(expected):
                    raise ValueError(
                        "pretrained_emotion_head requires exactly the seven MELD "
                        f"emotion labels; missing={missing}, labels={labels}"
                    )
                self.register_buffer(
                    "pretrained_emotion_reorder",
                    torch.tensor(
                        [label_to_index[label] for label in expected],
                        dtype=torch.long,
                    ),
                    persistent=False,
                )
                self.pretrained_emotion_scale = nn.Parameter(
                    torch.tensor(
                        float(enhanced_config.get("pretrained_emotion_scale", 0.25))
                    )
                )
            else:
                self.text_encoder = AutoModel.from_pretrained(
                    text_model_path, local_files_only=True, weights_only=False
                )
            extended_positions = int(
                enhanced_config.get("extend_position_embeddings", 0)
            )
            if extended_positions:
                embeddings = self.text_encoder.embeddings
                old_positions = embeddings.position_embeddings.weight.detach()
                if extended_positions > old_positions.shape[0]:
                    interpolated = F.interpolate(
                        old_positions.T.unsqueeze(0),
                        size=extended_positions,
                        mode="linear",
                        align_corners=True,
                    ).squeeze(0).T
                    embeddings.position_embeddings = nn.Embedding.from_pretrained(
                        interpolated, freeze=False, padding_idx=embeddings.padding_idx
                    )
                    embeddings.register_buffer(
                        "position_ids",
                        torch.arange(extended_positions).expand((1, -1)),
                        persistent=False,
                    )
                    embeddings.register_buffer(
                        "token_type_ids",
                        torch.zeros((1, extended_positions), dtype=torch.long),
                        persistent=False,
                    )
                    self.text_encoder.config.max_position_embeddings = extended_positions
            if bool(enhanced_config.get("gradient_checkpointing", True)):
                # Non-reentrant checkpointing is required by DeBERTa-v3 under the
                # current PyTorch/Transformers combination.  It also avoids the
                # legacy reentrant implementation's duplicated-backward failure
                # while preserving the same activations and gradients.
                self.text_encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={
                        "use_reentrant": bool(
                            enhanced_config.get(
                                "gradient_checkpointing_use_reentrant", False
                            )
                        )
                    }
                )
            freeze_layers = int(enhanced_config.get("freeze_encoder_layers", 0))
            if freeze_layers > 0:
                for parameter in self.text_encoder.embeddings.parameters():
                    parameter.requires_grad_(False)
                for layer in self.text_encoder.encoder.layer[:freeze_layers]:
                    for parameter in layer.parameters():
                        parameter.requires_grad_(False)
                if bool(enhanced_config.get("gradient_checkpointing", True)):
                    self.text_encoder.enable_input_require_grads()
            self.text_pooling = enhanced_config.get("text_pooling", "cls")
            if self.text_pooling == "hybrid":
                self.text_context_scale = nn.Parameter(torch.tensor(0.5))
                self.text_pool_norm = nn.LayerNorm(self.text_encoder.config.hidden_size)
            self.use_audio_logit_prior = bool(
                enhanced_config.get("audio_logit_prior", False)
            )
            if self.use_audio_logit_prior:
                if data_info.feature_dims[1] < 6:
                    raise ValueError("audio_logit_prior requires six trailing audio logits")
                self.audio_logit_norm = nn.LayerNorm(6)
                self.audio_emotion_head = nn.Linear(6, data_info.num_emotions, bias=False)
                nn.init.zeros_(self.audio_emotion_head.weight)
                mapping = {0: 5, 1: 3, 3: 0, 4: 4, 5: 1, 6: 2}
                with torch.no_grad():
                    for emotion_index, audio_index in mapping.items():
                        if emotion_index < data_info.num_emotions:
                            self.audio_emotion_head.weight[emotion_index, audio_index] = 1.0
                self.audio_logit_scale = nn.Parameter(torch.tensor(0.1))
        target_feature_dims = list(data_info.feature_dims)
        if self.advanced:
            target_feature_dims[0] = int(self.text_encoder.config.hidden_size)
        self.fusion = GatedFusion(tuple(target_feature_dims), hidden_dim, dropout)
        self.context_fusion = (
            GatedFusion(data_info.feature_dims, hidden_dim, dropout)
            if tuple(target_feature_dims) != tuple(data_info.feature_dims)
            else None
        )
        self.emotion_head = ClassifierHead(
            hidden_dim, data_info.num_emotions, dropout, self.enhanced
        )
        self.sentiment_head = ClassifierHead(
            hidden_dim, data_info.num_sentiments, dropout, self.enhanced
        )
        self.speaker_head = ClassifierHead(
            hidden_dim, data_info.num_speakers, dropout, self.enhanced
        )
        if self.enhanced:
            context_window = int(enhanced_config.get("context_window", 2))
            self.use_context_encoder = context_window > 0
            sequence_length = 2 * context_window + 1
            self.context_positions = nn.Parameter(torch.zeros(1, sequence_length, hidden_dim))
            nn.init.trunc_normal_(self.context_positions, std=0.02)
            self.context_encoder_type = enhanced_config.get(
                "context_encoder_type", "transformer"
            )
            if self.context_encoder_type == "transformer":
                layer = nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=int(enhanced_config.get("context_heads", 4)),
                    dim_feedforward=int(enhanced_config.get("context_ff_dim", 2 * hidden_dim)),
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.context_encoder = nn.TransformerEncoder(
                    layer, num_layers=int(enhanced_config.get("context_layers", 2))
                )
            elif self.context_encoder_type == "bilstm":
                context_layers = int(enhanced_config.get("context_layers", 2))
                self.context_encoder = nn.LSTM(
                    input_size=hidden_dim,
                    hidden_size=hidden_dim // 2,
                    num_layers=context_layers,
                    dropout=dropout if context_layers > 1 else 0.0,
                    bidirectional=True,
                    batch_first=True,
                )
            else:
                raise ValueError(
                    f"Unknown context_encoder_type: {self.context_encoder_type}"
                )
            self.context_norm = nn.LayerNorm(hidden_dim)
            self.context_scale = nn.Parameter(torch.tensor(0.5))
            counts = data_info.emotion_counts.float().clamp_min(1)
            class_weights = counts.pow(-float(enhanced_config.get("class_weight_power", 0.5)))
            class_weights /= (class_weights * counts).sum() / counts.sum()
            class_weights = class_weights.clamp(max=float(enhanced_config.get("class_weight_cap", 2.5)))
            self.register_buffer("emotion_class_weights", class_weights)
            self.focal_gamma = float(enhanced_config.get("focal_gamma", 1.0))
            self.label_smoothing = float(enhanced_config.get("label_smoothing", 0.03))
            self.logit_adjustment_tau = float(
                enhanced_config.get("logit_adjustment_tau", 0.0)
            )
            class_priors = counts / counts.sum()
            # Derived from the training counts; keeping it out of checkpoints also
            # preserves compatibility with checkpoints produced before logit adjustment.
            self.register_buffer(
                "emotion_log_priors", class_priors.log(), persistent=False
            )
            self.supcon_temperature = float(
                enhanced_config.get("supcon_temperature", 0.1)
            )
            self.use_domain_adversarial = bool(
                enhanced_config.get("domain_adversarial", False)
            )
            if self.use_domain_adversarial:
                self.domain_reversal_scale = float(
                    enhanced_config.get("domain_reversal_scale", 0.1)
                )
                self.num_domains = max(1, (data_info.num_speakers + 1) // 2)
                self.domain_head = ClassifierHead(
                    hidden_dim, self.num_domains, dropout, True
                )
        initial = MELD_M0 if data_info.dataset_name == "meld" else iemocap_m0()
        self.register_buffer("initial_mapping", initial.clone())
        self.register_buffer("persona_distributions", data_info.persona_distributions.clone())
        self.register_buffer("persona_valid_mask", data_info.persona_valid_mask.clone())
        external_priors = (
            data_info.external_persona_priors.clone()
            if data_info.external_persona_priors is not None
            else torch.empty(0, 5)
        )
        # Non-persistent keeps history-based checkpoints backward compatible.
        self.register_buffer(
            "external_persona_priors", external_priors, persistent=False
        )
        self.mapping_residual = nn.Parameter(torch.zeros_like(initial))
        self.pve = PersonaVariationalEncoder(
            int(model_config["persona_hidden_dim"]), latent_dim, dropout
        )
        self.film = FilmModulation(latent_dim, hidden_dim, dropout)
        if self.advanced:
            self.disable_persona = bool(enhanced_config.get("disable_persona", False))
            self.speaker_persona_embedding = nn.Embedding(
                data_info.num_speakers + 1, latent_dim
            )
            self.use_speaker_relation = bool(enhanced_config.get("speaker_relation", False))
            if self.use_speaker_relation:
                self.context_speaker_relation = nn.Embedding(3, hidden_dim, padding_idx=0)
            self.dynamic_persona = nn.Sequential(
                nn.LayerNorm(2 * latent_dim + hidden_dim),
                nn.Linear(2 * latent_dim + hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, latent_dim),
                nn.Tanh(),
            )
            self.dynamic_persona_scale = nn.Parameter(
                torch.tensor(float(enhanced_config.get("dynamic_persona_scale", 0.2)))
            )
            self.use_late_modality_fusion = bool(
                enhanced_config.get("late_modality_fusion", False)
            )
            if self.use_late_modality_fusion:
                self.modality_emotion_heads = nn.ModuleList(
                    [nn.Linear(hidden_dim, data_info.num_emotions) for _ in range(3)]
                )
                self.modality_logit_scales = nn.Parameter(torch.full((3,), -2.0))
            self.use_sentiment_conditioning = bool(
                enhanced_config.get("sentiment_conditioning", False)
            )
            if self.use_sentiment_conditioning:
                self.sentiment_emotion_adapter = nn.Linear(
                    data_info.num_sentiments, data_info.num_emotions, bias=False
                )
                nn.init.zeros_(self.sentiment_emotion_adapter.weight)
                self.sentiment_emotion_scale = nn.Parameter(torch.tensor(0.1))
            self.use_pair_discrimination = bool(
                enhanced_config.get("pair_discrimination", False)
            )
            self.pair_indices = tuple(
                int(value)
                for value in enhanced_config.get("pair_indices", (0, 4))
            )
            if self.use_pair_discrimination:
                if len(self.pair_indices) != 2 or any(
                    index < 0 or index >= data_info.num_emotions
                    for index in self.pair_indices
                ):
                    raise ValueError(
                        "pair_indices must contain two valid emotion indices"
                    )
                # The main gated representation can suppress a weak modality.  The
                # pair specialist therefore also sees each projected modality.
                pair_input_dim = 4 * hidden_dim
                self.pair_head = nn.Sequential(
                    nn.LayerNorm(pair_input_dim),
                    nn.Linear(pair_input_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 2),
                )
                self.pair_logit_scale = float(
                    enhanced_config.get("pair_logit_scale", 0.5)
                )
        elif self.enhanced:
            self.use_speaker_relation = bool(
                enhanced_config.get("speaker_relation", False)
            )
            if self.use_speaker_relation:
                self.context_speaker_relation = nn.Embedding(
                    3, hidden_dim, padding_idx=0
                )
        self.distinctness_threshold = float(model_config["distinctness_threshold"])
        if variant == "no_persona":
            self.mapping_residual.requires_grad_(False)
            for module in (self.pve, self.film):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)

    def persona_table(self):
        if self.external_persona_priors.numel():
            valid_prior = self.external_persona_priors[self.persona_valid_mask]
            global_prior = valid_prior.mean(dim=0, keepdim=True)
            table = torch.where(
                self.persona_valid_mask.unsqueeze(1),
                self.external_persona_priors,
                global_prior.expand_as(self.external_persona_priors),
            )
            return table, global_prior, valid_prior
        traits = self.persona_distributions @ (self.initial_mapping + self.mapping_residual).T
        valid_traits = traits[self.persona_valid_mask]
        mean = valid_traits.mean(dim=0, keepdim=True)
        std = valid_traits.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        valid_prior = torch.sigmoid((valid_traits - mean) / std)
        global_prior = valid_prior.mean(dim=0, keepdim=True)
        normalized = torch.sigmoid((traits - mean) / std)
        table = torch.where(self.persona_valid_mask.unsqueeze(1), normalized, global_prior.expand_as(normalized))
        return table, global_prior, valid_prior

    def persona_prior_from_emotion_distribution(
        self, distributions: torch.Tensor
    ) -> torch.Tensor:
        """Map label-free, predicted emotion distributions to Persona traits."""
        mapping = self.initial_mapping + self.mapping_residual
        training_traits = self.persona_distributions @ mapping.T
        valid_traits = training_traits[self.persona_valid_mask]
        mean = valid_traits.mean(dim=0, keepdim=True)
        std = valid_traits.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        traits = distributions.to(mapping.dtype) @ mapping.T
        return torch.sigmoid((traits - mean) / std)

    def forward(self, batch: dict) -> P2MOutput:
        text_features = batch["text_features"]
        pretrained_emotion_logits = None
        if self.advanced:
            text_output = self.text_encoder(
                input_ids=batch["dialogue_input_ids"],
                attention_mask=batch["dialogue_attention_mask"],
            ).last_hidden_state
            if self.use_pretrained_emotion_head:
                pretrained_emotion_logits = self.pretrained_emotion_classifier(
                    text_output
                ).index_select(1, self.pretrained_emotion_reorder)
            if self.text_pooling in ("mean", "target_mean", "hybrid"):
                mask = batch["dialogue_attention_mask"].unsqueeze(-1).to(text_output.dtype)
                dialogue_mean = (text_output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                if self.text_pooling == "mean":
                    text_features = dialogue_mean
                else:
                    target_mask = batch["dialogue_target_mask"].unsqueeze(-1).to(text_output.dtype)
                    target_mean = (text_output * target_mask).sum(dim=1) / target_mask.sum(dim=1).clamp_min(1)
                    text_features = (
                        target_mean
                        if self.text_pooling == "target_mean"
                        else self.text_pool_norm(
                            target_mean + self.text_context_scale * dialogue_mean
                        )
                    )
            else:
                text_features = text_output[:, 0]
        fused, weights = self.fusion(
            (text_features, batch["audio_features"], batch["visual_features"]),
            batch["modality_mask"],
        )
        if self.enhanced and self.use_context_encoder:
            context_fusion = self.context_fusion or self.fusion
            context_fused, _ = context_fusion.fuse_sequence(
                (
                    batch["context_text_features"],
                    batch["context_audio_features"],
                    batch["context_visual_features"],
                ),
                batch["context_modality_mask"],
            )
            if self.use_speaker_relation:
                context_fused = context_fused + self.context_speaker_relation(
                    batch["context_speaker_relations"]
                )
            context_fused = context_fused + self.context_positions[:, : context_fused.shape[1]]
            if self.context_encoder_type == "transformer":
                contextual = self.context_encoder(
                    context_fused, src_key_padding_mask=~batch["context_mask"].bool()
                )
            else:
                contextual, _ = self.context_encoder(
                    context_fused * batch["context_mask"].unsqueeze(-1)
                )
            center = contextual[:, contextual.shape[1] // 2]
            fused = self.context_norm(fused + self.context_scale * center)
        if self.variant == "no_persona" or (
            self.advanced and self.disable_persona
        ):
            modulated = fused
            persona_values = {}
        else:
            table, global_prior, valid_prior = self.persona_table()
            all_prior = torch.cat([table, global_prior], dim=0)
            all_latent, all_mean, all_logvar = self.pve(all_prior, sample=self.training)
            speaker_ids = batch["speaker_ids"]
            known_valid = (speaker_ids >= 0) & self.persona_valid_mask[speaker_ids.clamp_min(0)]
            lookup = torch.where(known_valid, speaker_ids, torch.full_like(speaker_ids, table.shape[0]))
            utterance_prior = all_prior[lookup]
            utterance_latent = all_latent[lookup]
            utterance_mean = all_mean[lookup]
            utterance_logvar = all_logvar[lookup]
            emotion_override = batch.get("persona_emotion_distribution")
            direct_override = batch.get("persona_prior_override")
            if emotion_override is not None and direct_override is not None:
                raise ValueError(
                    "Use either persona_emotion_distribution or persona_prior_override, not both"
                )
            if emotion_override is not None or direct_override is not None:
                candidate_prior = (
                    self.persona_prior_from_emotion_distribution(emotion_override)
                    if emotion_override is not None
                    else direct_override.to(utterance_prior.dtype)
                )
                if candidate_prior.shape != utterance_prior.shape:
                    raise ValueError(
                        "Persona override must have shape [batch_size, 5]"
                    )
                override_mask = batch.get(
                    "persona_override_mask",
                    torch.ones(
                        utterance_prior.shape[0],
                        dtype=torch.bool,
                        device=utterance_prior.device,
                    ),
                ).bool()
                if override_mask.shape != utterance_prior.shape[:1]:
                    raise ValueError(
                        "persona_override_mask must have shape [batch_size]"
                    )
                utterance_prior = torch.where(
                    override_mask.unsqueeze(1), candidate_prior, utterance_prior
                )
                utterance_latent, utterance_mean, utterance_logvar = self.pve(
                    utterance_prior, sample=self.training
                )
            if self.advanced:
                embedding_lookup = torch.where(
                    known_valid,
                    speaker_ids,
                    torch.full_like(speaker_ids, self.data_info.num_speakers),
                )
                speaker_latent = self.speaker_persona_embedding(embedding_lookup)
                dynamic_delta = self.dynamic_persona(
                    torch.cat([utterance_latent, speaker_latent, fused], dim=-1)
                )
                utterance_latent = (
                    utterance_latent + self.dynamic_persona_scale * dynamic_delta
                )
            modulated, _, _ = self.film(fused, utterance_latent)
            persona_values = {
                "persona_prior": utterance_prior,
                "persona_latent": utterance_latent,
                "persona_mean": utterance_mean,
                "persona_logvar": utterance_logvar,
                "valid_persona_prior": valid_prior,
                "valid_persona_latent": all_latent[:-1][self.persona_valid_mask],
                "valid_persona_mean": all_mean[:-1][self.persona_valid_mask],
                "valid_persona_logvar": all_logvar[:-1][self.persona_valid_mask],
            }
        sentiment_logits = self.sentiment_head(modulated)
        emotion_logits = self.emotion_head(modulated)
        if self.advanced and self.use_pretrained_emotion_head:
            emotion_logits = emotion_logits + self.pretrained_emotion_scale * (
                pretrained_emotion_logits
            )
        pair_logits = None
        if self.advanced and self.use_pair_discrimination:
            pair_modalities = [
                projection(features)
                for projection, features in zip(
                    self.fusion.projections,
                    (text_features, batch["audio_features"], batch["visual_features"]),
                )
            ]
            pair_logits = self.pair_head(
                torch.cat([modulated, *pair_modalities], dim=-1)
            )
            # Only the relative Happy/Excited evidence is injected.  Centering
            # prevents this auxiliary head from changing their joint prior.
            pair_delta = pair_logits - pair_logits.mean(dim=-1, keepdim=True)
            emotion_logits = emotion_logits.clone()
            emotion_logits[:, self.pair_indices[0]] += (
                self.pair_logit_scale * pair_delta[:, 0]
            )
            emotion_logits[:, self.pair_indices[1]] += (
                self.pair_logit_scale * pair_delta[:, 1]
            )
        if self.advanced and self.use_late_modality_fusion:
            projected_modalities = [
                projection(features)
                for projection, features in zip(
                    self.fusion.projections,
                    (text_features, batch["audio_features"], batch["visual_features"]),
                )
            ]
            modality_logits = torch.stack(
                [
                    head(features)
                    for head, features in zip(
                        self.modality_emotion_heads, projected_modalities
                    )
                ],
                dim=1,
            )
            late_weights = torch.sigmoid(self.modality_logit_scales)[None, :, None]
            late_weights = late_weights * batch["modality_mask"].unsqueeze(-1)
            emotion_logits = emotion_logits + (late_weights * modality_logits).sum(dim=1)
        if self.advanced and self.use_sentiment_conditioning:
            emotion_logits = emotion_logits + self.sentiment_emotion_scale * (
                self.sentiment_emotion_adapter(sentiment_logits)
            )
        if self.advanced and self.use_audio_logit_prior:
            audio_prior = self.audio_emotion_head(
                self.audio_logit_norm(batch["audio_features"][:, -6:])
            )
            emotion_logits = emotion_logits + self.audio_logit_scale * audio_prior
        return P2MOutput(
            emotion_logits=emotion_logits,
            sentiment_logits=sentiment_logits,
            speaker_logits=self.speaker_head(modulated),
            fused=fused,
            modulated=modulated,
            gate_weights=weights,
            domain_logits=(
                self.domain_head(
                    _GradientReversal.apply(
                        modulated, self.domain_reversal_scale
                    )
                )
                if self.enhanced and self.use_domain_adversarial
                else None
            ),
            pair_logits=pair_logits,
            **persona_values,
        )

    @staticmethod
    def _off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
        size = matrix.shape[0]
        return matrix[~torch.eye(size, dtype=torch.bool, device=matrix.device)]

    def persona_regularizers(self, output: P2MOutput, batch: dict) -> dict[str, torch.Tensor]:
        zero = output.fused.sum() * 0.0
        if self.variant == "no_persona" or (
            self.advanced and self.disable_persona
        ):
            return {name: zero for name in ("struct", "dist", "cons", "kl")}
        latent = output.valid_persona_latent
        prior = output.valid_persona_prior
        if latent.shape[0] >= 2:
            latent_similarity = F.normalize(latent, dim=-1) @ F.normalize(latent, dim=-1).T
            prior_similarity = F.normalize(prior, dim=-1) @ F.normalize(prior, dim=-1).T
            struct = (self._off_diagonal(latent_similarity) - self._off_diagonal(prior_similarity)).pow(2).mean()
            dist = F.relu(self._off_diagonal(latent_similarity) - self.distinctness_threshold).mean()
        else:
            struct = zero
            dist = zero
        struct = struct + self.mapping_residual.pow(2).sum()
        same_pair = (
            (batch["conversation_ids"][:, None] == batch["conversation_ids"][None, :])
            & (batch["speaker_ids"][:, None] == batch["speaker_ids"][None, :])
            & (batch["speaker_ids"][:, None] >= 0)
        )
        same_pair = torch.triu(same_pair, diagonal=1)
        if same_pair.any():
            distances = torch.cdist(output.modulated, output.modulated, p=2)
            cons = distances[same_pair].mean()
        else:
            cons = zero
        mean = output.valid_persona_mean
        logvar = output.valid_persona_logvar
        kl = -0.5 * (1.0 + logvar - mean.pow(2) - logvar.exp()).sum(dim=-1).mean()
        return {"struct": struct, "dist": dist, "cons": cons, "kl": kl}

    def compute_loss(self, output: P2MOutput, batch: dict, weights: dict) -> tuple[torch.Tensor, dict]:
        emotion_loss = (
            self.class_balanced_focal_loss(output.emotion_logits, batch["emotion_labels"])
            if self.enhanced
            else F.cross_entropy(output.emotion_logits, batch["emotion_labels"])
        )
        losses = {
            "emotion": emotion_loss,
            "sentiment": F.cross_entropy(output.sentiment_logits, batch["sentiment_labels"]),
        }
        if self.enhanced:
            losses["supcon"] = self.supervised_contrastive_loss(
                output.modulated, batch["emotion_labels"]
            )
            losses["soft_f1"] = self.soft_macro_f1_loss(
                output.emotion_logits, batch["emotion_labels"]
            )
        known_speaker = batch["speaker_ids"] >= 0
        losses["speaker"] = (
            F.cross_entropy(output.speaker_logits[known_speaker], batch["speaker_ids"][known_speaker])
            if known_speaker.any()
            else output.fused.sum() * 0.0
        )
        if self.enhanced and self.use_domain_adversarial:
            domain_labels = batch["speaker_ids"] // 2
            known_domain = (domain_labels >= 0) & (domain_labels < self.num_domains)
            losses["domain"] = (
                F.cross_entropy(
                    output.domain_logits[known_domain], domain_labels[known_domain]
                )
                if known_domain.any()
                else output.fused.sum() * 0.0
            )
        if self.advanced and self.use_pair_discrimination:
            pair_mask = (batch["emotion_labels"] == self.pair_indices[0]) | (
                batch["emotion_labels"] == self.pair_indices[1]
            )
            if pair_mask.any():
                pair_targets = (
                    batch["emotion_labels"][pair_mask] == self.pair_indices[1]
                ).long()
                losses["pair"] = F.cross_entropy(
                    output.pair_logits[pair_mask], pair_targets
                )
            else:
                losses["pair"] = output.fused.sum() * 0.0
        losses.update(self.persona_regularizers(output, batch))
        total = sum(float(weights.get(name, 0.0)) * value for name, value in losses.items())
        return total, losses

    def class_balanced_focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted_logits = logits + self.logit_adjustment_tau * self.emotion_log_priors
        log_probabilities = F.log_softmax(adjusted_logits, dim=-1)
        log_target = log_probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        probabilities = log_target.exp()
        nll = -(1.0 - self.label_smoothing) * log_target
        nll -= self.label_smoothing * log_probabilities.mean(dim=-1)
        focal = (1.0 - probabilities).pow(self.focal_gamma)
        return (self.emotion_class_weights[targets] * focal * nll).mean()

    def supervised_contrastive_loss(
        self, features: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Supervised contrastive loss over utterances in the current mini-batch."""
        if features.shape[0] < 2:
            return features.sum() * 0.0
        normalized = F.normalize(features.float(), dim=-1)
        logits = normalized @ normalized.T / self.supcon_temperature
        diagonal = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
        positive = targets[:, None].eq(targets[None, :]) & ~diagonal
        valid = positive.any(dim=1)
        if not valid.any():
            return features.sum() * 0.0
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        exp_logits = logits.exp().masked_fill(diagonal, 0.0)
        log_prob = logits - exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12).log()
        mean_positive_log_prob = (
            (log_prob * positive).sum(dim=1) / positive.sum(dim=1).clamp_min(1)
        )
        return -mean_positive_log_prob[valid].mean().to(features.dtype)

    @staticmethod
    def soft_macro_f1_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Differentiable per-batch macro-F1 surrogate over classes that are present."""
        probabilities = logits.float().softmax(dim=-1)
        one_hot = F.one_hot(targets, num_classes=logits.shape[-1]).float()
        true_positive = (probabilities * one_hot).sum(dim=0)
        false_positive = (probabilities * (1.0 - one_hot)).sum(dim=0)
        false_negative = ((1.0 - probabilities) * one_hot).sum(dim=0)
        soft_f1 = (2.0 * true_positive + 1e-6) / (
            2.0 * true_positive + false_positive + false_negative + 1e-6
        )
        present = one_hot.sum(dim=0) > 0
        return (1.0 - soft_f1[present].mean()).to(logits.dtype)
