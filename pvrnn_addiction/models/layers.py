"""MTRNN layer with tau-modulated dynamics for PV-RNN.

The Multiple Timescale RNN (MTRNN) provides the deterministic backbone
for PV-RNN, enabling hierarchical temporal abstraction through
layer-specific time constants (τ).

Key Equation:
    d_t = (1 - 1/τ) * d_{t-1} + (1/τ) * tanh(W_d @ d_{t-1} + W_z @ z_t)

The time constant τ controls the "inertia" of each layer:
- Low τ (e.g., 2): Fast dynamics, responds quickly to new inputs
- High τ (e.g., 50): Slow dynamics, integrates over long horizons

This creates a natural timescale separation analogous to cortical hierarchies
where lower areas encode fast sensory changes and higher areas encode
abstract, slowly-varying contexts.

References:
-----------
Yamashita, Y., & Tani, J. (2008). Emergence of functional hierarchy in a
    multiple timescale neural network model: A humanoid robot experiment.
    PLOS Computational Biology, 4(11), e1000220.
    https://doi.org/10.1371/journal.pcbi.1000220

Nishimoto, R., & Tani, J. (2009). Development of hierarchical structures
    for actions and motor imagery: A constructivist view from synthetic
    neuro-robotics study. Psychological Research, 73(4), 545-558.
"""

from typing import Optional

import torch
import torch.nn as nn


class MTRNNCell(nn.Module):
    """
    Multiple Timescale RNN Cell with tau-modulated leaky integration.

    Implements the deterministic dynamics:
        d_t = (1 - 1/τ) * d_{t-1} + (1/τ) * tanh(W_d @ d_{t-1} + W_z @ z_t [+ W_td @ d_higher])

    Key PV-RNN property: NO direct observation input. Information flows via prediction errors.

    Args:
        d_dim: Dimension of deterministic state d
        z_dim: Dimension of stochastic latent z
        tau: Time constant (higher = slower dynamics)
        d_higher_dim: Optional dimension of top-down input from higher layer
    """

    def __init__(
        self,
        d_dim: int,
        z_dim: int,
        tau: float,
        d_higher_dim: Optional[int] = None,
    ):
        super().__init__()

        if tau < 1.0:
            raise ValueError(f"tau must be >= 1.0, got {tau}")

        self.d_dim = d_dim
        self.z_dim = z_dim
        self.tau = tau
        self.d_higher_dim = d_higher_dim

        # Learnable weight matrices
        self.W_d = nn.Linear(d_dim, d_dim, bias=True)
        self.W_z = nn.Linear(z_dim, d_dim, bias=False)

        # Optional top-down connection
        if d_higher_dim is not None:
            self.W_td = nn.Linear(d_higher_dim, d_dim, bias=False)
        else:
            self.W_td = None

        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        nn.init.xavier_uniform_(self.W_d.weight)
        nn.init.zeros_(self.W_d.bias)
        nn.init.xavier_uniform_(self.W_z.weight)

        if self.W_td is not None:
            nn.init.xavier_uniform_(self.W_td.weight)

    def forward(
        self,
        d_prev: torch.Tensor,
        z_t: torch.Tensor,
        d_higher: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute next deterministic state.

        Args:
            d_prev: Previous deterministic state [batch, d_dim]
            z_t: Current stochastic latent [batch, z_dim]
            d_higher: Optional top-down input from higher layer [batch, d_higher_dim]

        Returns:
            d_t: Next deterministic state [batch, d_dim]
        """
        # Pre-activation: W_d @ d_prev + W_z @ z_t
        pre_activation = self.W_d(d_prev) + self.W_z(z_t)

        # Add top-down connection if present
        if d_higher is not None:
            if self.W_td is None:
                raise ValueError("d_higher provided but d_higher_dim was not set")
            pre_activation = pre_activation + self.W_td(d_higher)

        # Tau-modulated leaky integration
        # d_t = (1 - 1/τ) * d_{t-1} + (1/τ) * tanh(pre_activation)
        alpha = 1.0 / self.tau
        d_t = (1.0 - alpha) * d_prev + alpha * torch.tanh(pre_activation)

        return d_t

    def extra_repr(self) -> str:
        return f"d_dim={self.d_dim}, z_dim={self.z_dim}, tau={self.tau}"
