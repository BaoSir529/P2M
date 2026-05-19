'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PersonaEncodingOutput:
    'English documentation.'

    z: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor


class PersonaVariationalEncoder(nn.Module):
    'English documentation.'

    def __init__(self, in_dim: int = 5, hidden_dim: int = 256, latent_dim: int = 128, dropout: float = 0.1) -> None:
        'English documentation.'
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.backbone = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        'English documentation.'
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor, sample: bool) -> torch.Tensor:
        'English documentation.'
        if not sample:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, persona_prior: torch.Tensor, sample: bool = True) -> PersonaEncodingOutput:
        'English documentation.'
        if persona_prior.dim() != 2 or persona_prior.size(-1) != self.in_dim:
            raise ValueError('English documentation.')
        hidden = self.backbone(persona_prior)
        mu = self.mu_head(hidden)
        logvar = self.logvar_head(hidden).clamp(min=-10.0, max=10.0)
        z = self.reparameterize(mu, logvar, sample=sample)
        return PersonaEncodingOutput(z=z, mu=mu, logvar=logvar)
