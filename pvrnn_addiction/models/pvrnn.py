"""
PV-RNN (Predictive-coding-inspired Variational RNN) model components.

This module implements the core components of PV-RNN:
- Prior network: p(z_t | d_{t-1})
- Posterior network: q(z_t | d_{t-1}, a_t)
- Decoder: p(x_t | d_t, z_t)
- Complete PV-RNN layer combining all components

Key Innovation (Adaptive Variables):
Unlike standard VAEs that use a feedforward encoder, PV-RNN maintains
"adaptive variables" (a_t) that are optimized at test time via error
regression. This allows the model to adjust beliefs without retraining.

References:
-----------
Ahmadi, A., & Tani, J. (2019). A novel predictive-coding-inspired variational
    RNN model for online prediction and recognition. Neural Computation,
    31(11), 2128-2166. https://doi.org/10.1162/neco_a_01224

Friston, K. (2009). The free-energy principle: a rough guide to the brain?
    Trends in Cognitive Sciences, 13(7), 293-301.

Kingma, D. P., & Welling, M. (2014). Auto-encoding variational bayes.
    ICLR 2014. [Reparameterization trick]
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .layers import MTRNNCell


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Reparameterization trick for sampling from N(mu, sigma^2).

    z = mu + sigma * epsilon, where epsilon ~ N(0, 1)

    Args:
        mu: Mean of the distribution [batch, z_dim]
        logvar: Log variance of the distribution [batch, z_dim]

    Returns:
        z: Sampled latent [batch, z_dim]
    """
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + std * eps


class PriorNetwork(nn.Module):
    """
    Prior network p(z_t | d_{t-1}).

    Computes parameters of the prior distribution over z from previous deterministic state.

    Args:
        d_dim: Dimension of deterministic state
        z_dim: Dimension of stochastic latent
        hidden_dim: Hidden layer dimension (default: d_dim)
    """

    def __init__(self, d_dim: int, z_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()

        hidden_dim = hidden_dim or d_dim

        self.net = nn.Sequential(
            nn.Linear(d_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mu_layer = nn.Linear(hidden_dim, z_dim)
        self.logvar_layer = nn.Linear(hidden_dim, z_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, d_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute prior parameters.

        Args:
            d_prev: Previous deterministic state [batch, d_dim]

        Returns:
            mu: Prior mean [batch, z_dim]
            logvar: Prior log variance [batch, z_dim]
        """
        h = self.net(d_prev)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        return mu, logvar


class PosteriorNetwork(nn.Module):
    """
    Posterior network q(z_t | d_{t-1}, a_t).

    Computes parameters of the approximate posterior, conditioned on
    previous deterministic state AND the adaptive vector.

    The adaptive vector a_t is the key PV-RNN innovation - it conveys
    information about observations via error regression, not direct input.

    Args:
        d_dim: Dimension of deterministic state
        z_dim: Dimension of stochastic latent
        a_dim: Dimension of adaptive vector (typically equals z_dim)
        hidden_dim: Hidden layer dimension (default: d_dim)
    """

    def __init__(
        self,
        d_dim: int,
        z_dim: int,
        a_dim: int,
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()

        hidden_dim = hidden_dim or d_dim

        # Joint encoding of d_prev and a_t
        self.net = nn.Sequential(
            nn.Linear(d_dim + a_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mu_layer = nn.Linear(hidden_dim, z_dim)
        self.logvar_layer = nn.Linear(hidden_dim, z_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, d_prev: torch.Tensor, a_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute posterior parameters.

        Args:
            d_prev: Previous deterministic state [batch, d_dim]
            a_t: Adaptive vector [batch, a_dim]

        Returns:
            mu: Posterior mean [batch, z_dim]
            logvar: Posterior log variance [batch, z_dim]
        """
        # Concatenate d_prev and a_t
        joint = torch.cat([d_prev, a_t], dim=-1)
        h = self.net(joint)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        return mu, logvar


class Decoder(nn.Module):
    """
    Decoder network p(x_t | d_t, z_t).

    Outputs logits for categorical observations.

    Args:
        d_dim: Dimension of deterministic state
        z_dim: Dimension of stochastic latent
        x_dim: Number of observation categories
        hidden_dim: Hidden layer dimension (default: d_dim)
    """

    def __init__(
        self,
        d_dim: int,
        z_dim: int,
        x_dim: int,
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()

        hidden_dim = hidden_dim or d_dim

        self.net = nn.Sequential(
            nn.Linear(d_dim + z_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, x_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, d_t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """
        Decode to observation logits.

        Args:
            d_t: Current deterministic state [batch, d_dim]
            z_t: Current stochastic latent [batch, z_dim]

        Returns:
            logits: Observation logits [batch, x_dim]
        """
        joint = torch.cat([d_t, z_t], dim=-1)
        return self.net(joint)


@dataclass
class PVRNNLayerResult:
    """Result from a single PV-RNN layer forward pass."""

    d_t: torch.Tensor  # Next deterministic state
    z_t: torch.Tensor  # Sampled stochastic latent
    x_logits: torch.Tensor  # Observation logits
    mu_prior: torch.Tensor  # Prior mean
    logvar_prior: torch.Tensor  # Prior log variance
    mu_post: torch.Tensor  # Posterior mean
    logvar_post: torch.Tensor  # Posterior log variance


class PVRNNLayer(nn.Module):
    """
    Complete PV-RNN layer combining MTRNN, prior, posterior, and decoder.

    Information flow:
        1. Prior: p(z_t | d_{t-1}) - from previous state
        2. Posterior: q(z_t | d_{t-1}, a_t) - incorporates adaptive vector
        3. Sample: z_t ~ q(z_t | d_{t-1}, a_t)
        4. MTRNN: d_t = f(d_{t-1}, z_t) - NO observation input
        5. Decode: x_t ~ p(x_t | d_t, z_t)

    Args:
        d_dim: Dimension of deterministic state
        z_dim: Dimension of stochastic latent
        x_dim: Number of observation categories
        tau: Time constant for MTRNN
        a_dim: Dimension of adaptive vector (default: z_dim)
        d_higher_dim: Optional top-down connection dimension
    """

    def __init__(
        self,
        d_dim: int,
        z_dim: int,
        x_dim: int,
        tau: float,
        a_dim: Optional[int] = None,
        d_higher_dim: Optional[int] = None,
    ):
        super().__init__()

        a_dim = a_dim or z_dim

        self.d_dim = d_dim
        self.z_dim = z_dim
        self.x_dim = x_dim
        self.a_dim = a_dim
        self.tau = tau

        # Component networks
        self.prior = PriorNetwork(d_dim, z_dim)
        self.posterior = PosteriorNetwork(d_dim, z_dim, a_dim)
        self.mtrnn = MTRNNCell(d_dim, z_dim, tau, d_higher_dim)
        self.decoder = Decoder(d_dim, z_dim, x_dim)

    def forward(
        self,
        d_prev: torch.Tensor,
        a_t: torch.Tensor,
        d_higher: Optional[torch.Tensor] = None,
    ) -> PVRNNLayerResult:
        """
        Forward pass through the layer.

        Args:
            d_prev: Previous deterministic state [batch, d_dim]
            a_t: Adaptive vector [batch, a_dim]
            d_higher: Optional top-down input [batch, d_higher_dim]

        Returns:
            PVRNNLayerResult containing all outputs
        """
        # Prior: p(z_t | d_{t-1})
        mu_prior, logvar_prior = self.prior(d_prev)

        # Posterior: q(z_t | d_{t-1}, a_t)
        mu_post, logvar_post = self.posterior(d_prev, a_t)

        # Sample z from posterior
        z_t = reparameterize(mu_post, logvar_post)

        # MTRNN update (no observation input!)
        d_t = self.mtrnn(d_prev, z_t, d_higher)

        # Decode
        x_logits = self.decoder(d_t, z_t)

        return PVRNNLayerResult(
            d_t=d_t,
            z_t=z_t,
            x_logits=x_logits,
            mu_prior=mu_prior,
            logvar_prior=logvar_prior,
            mu_post=mu_post,
            logvar_post=logvar_post,
        )

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initialize deterministic state to zeros."""
        return torch.zeros(batch_size, self.d_dim, device=device)

    def init_adaptive(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initialize adaptive vector to zeros."""
        return torch.zeros(batch_size, self.a_dim, device=device)
