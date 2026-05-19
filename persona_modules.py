'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def zero_scalar(reference: torch.Tensor) -> torch.Tensor:
    'English documentation.'
    return reference.new_zeros(())


class PersonaFiLM(nn.Module):
    'English documentation.'

    def __init__(self, persona_dim: int, feature_dim: int, hidden_dim: int = 256, dropout: float = 0.1, scale: float = 0.1):
        'English documentation.'
        super().__init__()
        self.feature_dim = feature_dim
        self.scale = scale
        self.generator = nn.Sequential(
            nn.LayerNorm(persona_dim),
            nn.Linear(persona_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim * 2),
        )

    def forward(self, features: torch.Tensor, persona: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        gamma_beta = self.generator(persona)
        gamma_raw, beta_raw = gamma_beta.chunk(2, dim=-1)
        gamma = 1.0 + self.scale * torch.tanh(gamma_raw)
        beta = self.scale * torch.tanh(beta_raw)
        return gamma * features + beta


class PersonaConcatFusion(nn.Module):
    'English documentation.'

    def __init__(self, persona_dim: int, feature_dim: int, dropout: float = 0.1):
        'English documentation.'
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(feature_dim + persona_dim, feature_dim),
            nn.GELU(),
            nn.LayerNorm(feature_dim),
            nn.Dropout(dropout),
        )

    def forward(self, features: torch.Tensor, persona: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        return self.proj(torch.cat([features, persona], dim=-1))


class PersonaRegularizationLoss:
    'English documentation.'

    @staticmethod
    def prior_structure_alignment(
        z: Optional[torch.Tensor],
        prior: Optional[torch.Tensor],
        delta_m: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor],
        delta_m_l2: float = 1.0,
    ) -> torch.Tensor:
        'English documentation.'
        if z is None or prior is None:
            if delta_m is not None:
                return delta_m.pow(2).sum() * delta_m_l2
            raise ValueError('English documentation.')
        mask = valid_mask.bool() if valid_mask is not None else torch.ones(z.size(0), dtype=torch.bool, device=z.device)
        if int(mask.sum().item()) <= 1:
            base = zero_scalar(z)
        else:
            z_valid = F.normalize(z[mask], dim=-1)
            p_valid = F.normalize(prior[mask], dim=-1)
            cz = z_valid @ z_valid.t()
            cp = p_valid @ p_valid.t()
            off_diag = ~torch.eye(cz.size(0), dtype=torch.bool, device=cz.device)
            base = F.mse_loss(cz[off_diag], cp[off_diag])
        if delta_m is not None:
            base = base + delta_m_l2 * delta_m.pow(2).sum()
        return base

    @staticmethod
    def speaker_distinctness(z: Optional[torch.Tensor], valid_mask: Optional[torch.Tensor], delta: float) -> torch.Tensor:
        'English documentation.'
        if z is None:
            raise ValueError('English documentation.')
        mask = valid_mask.bool() if valid_mask is not None else torch.ones(z.size(0), dtype=torch.bool, device=z.device)
        if int(mask.sum().item()) <= 1:
            return zero_scalar(z)
        z_valid = F.normalize(z[mask], dim=-1)
        cmat = z_valid @ z_valid.t()
        off_diag = ~torch.eye(cmat.size(0), dtype=torch.bool, device=cmat.device)
        return torch.relu(cmat[off_diag] - delta).mean()

    @staticmethod
    def utterance_consistency(features: torch.Tensor, speaker_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        losses = []
        for b in range(features.size(0)):
            valid_indices = torch.where(mask[b])[0]
            if valid_indices.numel() <= 1:
                continue
            speakers = speaker_ids[b, valid_indices]
            feats = features[b, valid_indices]
            for speaker in speakers.unique():
                same = torch.where(speakers == speaker)[0]
                if same.numel() <= 1:
                    continue
                same_feats = feats[same]
                pairwise = torch.pdist(same_feats, p=2)
                if pairwise.numel() > 0:
                    losses.append(pairwise.mean())
        if not losses:
            return zero_scalar(features)
        return torch.stack(losses).mean()

    @staticmethod
    def kl_divergence(mu: Optional[torch.Tensor], logvar: Optional[torch.Tensor], valid_mask: Optional[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        if mu is None or logvar is None:
            return zero_scalar(reference)
        mask = valid_mask.bool() if valid_mask is not None else torch.ones(mu.size(0), dtype=torch.bool, device=mu.device)
        if int(mask.sum().item()) == 0:
            return zero_scalar(mu)
        mu_valid = mu[mask]
        logvar_valid = logvar[mask]
        kl = -0.5 * (1.0 + logvar_valid - mu_valid.pow(2) - logvar_valid.exp()).sum(dim=-1)
        return kl.mean()
