"""Action-conditioned MTRNN cell with γ-gated top-down connections."""

from typing import Optional

import torch
import torch.nn as nn


class ActionConditionedMTRNNCell(nn.Module):
    """
    MTRNN Cell with action conditioning and γ-gated top-down connections.

    Extends MTRNNCell with:
    - Action embedding: u_t = embed(action)
    - γ-gated top-down: γ * W_td @ d_higher

    Implements:
        d_t = (1 - 1/τ) * d_{t-1} + (1/τ) * tanh(W_d @ d_prev + W_z @ z_t + W_u @ u_t [+ γ * W_td @ d_higher])

    Args:
        d_dim: Dimension of deterministic state d
        z_dim: Dimension of stochastic latent z
        tau: Time constant (higher = slower dynamics)
        num_actions: Number of discrete actions
        u_dim: Dimension of action embedding
        d_higher_dim: Optional dimension of top-down input from higher layer
    """

    def __init__(
        self,
        d_dim: int,
        z_dim: int,
        tau: float,
        num_actions: int,
        u_dim: int = 8,
        d_higher_dim: Optional[int] = None,
    ):
        super().__init__()

        if tau < 1.0:
            raise ValueError(f"tau must be >= 1.0, got {tau}")

        self.d_dim = d_dim
        self.z_dim = z_dim
        self.tau = tau
        self.num_actions = num_actions
        self.u_dim = u_dim
        self.d_higher_dim = d_higher_dim

        # Action embedding
        self.action_embed = nn.Embedding(num_actions, u_dim)

        # Learnable weight matrices
        self.W_d = nn.Linear(d_dim, d_dim, bias=True)
        self.W_z = nn.Linear(z_dim, d_dim, bias=False)
        self.W_u = nn.Linear(u_dim, d_dim, bias=False)

        # Optional top-down connection (γ-gated)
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
        nn.init.xavier_uniform_(self.W_u.weight)

        # Small initialization for action embedding
        nn.init.normal_(self.action_embed.weight, mean=0.0, std=0.1)

        if self.W_td is not None:
            nn.init.xavier_uniform_(self.W_td.weight)

    def forward(
        self,
        d_prev: torch.Tensor,
        z_t: torch.Tensor,
        action: torch.Tensor,
        d_higher: Optional[torch.Tensor] = None,
        gamma: float = 1.0,
    ) -> torch.Tensor:
        """
        Compute next deterministic state with action conditioning.

        Args:
            d_prev: Previous deterministic state [batch, d_dim]
            z_t: Current stochastic latent [batch, z_dim]
            action: Action indices [batch] (long tensor)
            d_higher: Optional top-down input from higher layer [batch, d_higher_dim]
            gamma: Executive control parameter, gates top-down influence (0.0 to 1.0)

        Returns:
            d_t: Next deterministic state [batch, d_dim]
        """
        # Action embedding
        u_t = self.action_embed(action)  # [batch, u_dim]

        # Pre-activation: W_d @ d_prev + W_z @ z_t + W_u @ u_t
        pre_activation = self.W_d(d_prev) + self.W_z(z_t) + self.W_u(u_t)

        # Add γ-gated top-down connection if present
        if d_higher is not None:
            if self.W_td is None:
                raise ValueError("d_higher provided but d_higher_dim was not set")
            # γ gates the top-down influence
            pre_activation = pre_activation + gamma * self.W_td(d_higher)

        # Tau-modulated leaky integration
        alpha = 1.0 / self.tau
        d_t = (1.0 - alpha) * d_prev + alpha * torch.tanh(pre_activation)

        return d_t

    def extra_repr(self) -> str:
        return (
            f"d_dim={self.d_dim}, z_dim={self.z_dim}, tau={self.tau}, "
            f"num_actions={self.num_actions}, u_dim={self.u_dim}"
        )
