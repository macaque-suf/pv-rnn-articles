"""Hierarchical 3-layer PV-RNN with action conditioning and γ-gating.

This module implements a 3-layer hierarchical PV-RNN architecture designed
to model addiction-relevant neural systems:

Architecture Mapping to Neuroscience:
- Layer 1 (τ=2):  Dorsolateral Striatum (DLS) - fast stimulus-response
- Layer 2 (τ=10): Dorsomedial Striatum (DMS) - medium action-outcome
- Layer 3 (τ=50): Prefrontal Cortex (PFC) - slow goals/context

The γ parameter gates top-down influence from higher layers, corresponding
to PFC executive control over habitual responding.

Key Features:
- Action conditioning: All layers receive action embeddings
- Top-down connections: Higher layers modulate lower layer dynamics
- Multi-head decoding: Separate heads for position, terminal outcome, and shock
- Cross-episode context: Slow layer (d3) persists across episodes

References:
-----------
Ahmadi, A., & Tani, J. (2019). A novel predictive-coding-inspired variational
    RNN model for online prediction and recognition. Neural Computation,
    31(11), 2128-2166. https://doi.org/10.1162/neco_a_01224

Everitt, B. J., & Robbins, T. W. (2005). Neural systems of reinforcement
    for drug addiction: From actions to habits to compulsion. Nature
    Neuroscience, 8(11), 1481-1489. https://doi.org/10.1038/nn1579

Goldstein, R. Z., & Volkow, N. D. (2011). Dysfunction of the prefrontal
    cortex in addiction: neuroimaging findings and clinical implications.
    Nature Reviews Neuroscience, 12(11), 652-669.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .action_mtrnn import ActionConditionedMTRNNCell
from .pvrnn import Decoder, PriorNetwork, PosteriorNetwork, reparameterize


@dataclass
class ActionConditionedPVRNNLayerResult:
    """Result from a single action-conditioned PV-RNN layer forward pass."""

    d_t: torch.Tensor  # Next deterministic state
    z_t: torch.Tensor  # Sampled stochastic latent
    x_logits: Optional[torch.Tensor]  # Position logits (only Layer 1, 128-way)
    terminal_logits: Optional[torch.Tensor]  # Terminal outcome logits (only Layer 1, 4-way)
    shock_logits: Optional[torch.Tensor]  # Shock prediction logits (only Layer 1, 2-way)
    mu_prior: torch.Tensor  # Prior mean
    logvar_prior: torch.Tensor  # Prior log variance
    mu_post: torch.Tensor  # Posterior mean
    logvar_post: torch.Tensor  # Posterior log variance


class TerminalDecoder(nn.Module):
    """
    Decoder for terminal outcome prediction (4-way).

    Terminal types:
    - 0: drug_delivered (reached R2, drug delivered)
    - 1: natural_delivered (reached R1, natural delivered)
    - 2: drug_withheld (reached R2, drug NOT delivered - extinction evidence)
    - 3: no_reward/timeout (never reached terminal)

    This is a separate head from the position decoder, trained only on
    terminal transitions to avoid class imbalance issues.
    """

    def __init__(self, d_dim: int, z_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_dim + z_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 4),  # 4 terminal types
        )

    def forward(self, d: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Predict terminal outcome.

        Args:
            d: Deterministic state [batch, d_dim]
            z: Stochastic latent [batch, z_dim]

        Returns:
            terminal_logits: [batch, 4] for drug_delivered(0)/natural(1)/drug_withheld(2)/timeout(3)
        """
        combined = torch.cat([d, z], dim=-1)
        return self.net(combined)


class ShockDecoder(nn.Module):
    """
    Decoder for shock prediction (2-way: shock/no_shock).

    This is a factorized head separate from the reward terminal head,
    enabling belief-driven punishment modeling where punishment is an
    additional aversive outcome, not a change in drug's hedonic value.

    Used for emergent punishment: the model learns to predict P(shock|state, action)
    and the controller uses this to compute expected aversive cost.
    """

    def __init__(self, d_dim: int, z_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_dim + z_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),  # 2 classes: shock(0)/no_shock(1)
        )

    def forward(self, d: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Predict shock outcome.

        Args:
            d: Deterministic state [batch, d_dim]
            z: Stochastic latent [batch, z_dim]

        Returns:
            shock_logits: [batch, 2] for shock(0)/no_shock(1)
        """
        combined = torch.cat([d, z], dim=-1)
        return self.net(combined)


class ActionConditionedPVRNNLayer(nn.Module):
    """
    Single PV-RNN layer with action conditioning and γ-gated top-down.

    Combines:
    - PriorNetwork: p(z_t | d_{t-1})
    - PosteriorNetwork: q(z_t | d_{t-1}, a_t)
    - ActionConditionedMTRNNCell: d_t = f(d_{t-1}, z_t, action, d_higher, γ)
    - Decoder (optional): p(x_t | d_t, z_t) for position prediction
    - TerminalDecoder (optional): p(terminal | d_t, z_t) for terminal outcome

    Args:
        d_dim: Dimension of deterministic state
        z_dim: Dimension of stochastic latent
        tau: Time constant
        num_actions: Number of discrete actions
        u_dim: Action embedding dimension
        x_dim: Observation dimension (None if not decoding). If > 128, uses
               two-head architecture with separate position (128-way) and
               terminal (4-way) decoders.
        d_higher_dim: Dimension of top-down input (None if top layer)
    """

    def __init__(
        self,
        d_dim: int,
        z_dim: int,
        tau: float,
        num_actions: int,
        u_dim: int = 8,
        x_dim: Optional[int] = None,
        d_higher_dim: Optional[int] = None,
    ):
        super().__init__()

        self.d_dim = d_dim
        self.z_dim = z_dim
        self.tau = tau
        self.num_actions = num_actions
        self.x_dim = x_dim
        self.d_higher_dim = d_higher_dim
        self.a_dim = z_dim  # Adaptive vector dimension = z_dim

        # Component networks
        self.prior = PriorNetwork(d_dim, z_dim)
        self.posterior = PosteriorNetwork(d_dim, z_dim, z_dim)
        self.mtrnn = ActionConditionedMTRNNCell(
            d_dim=d_dim,
            z_dim=z_dim,
            tau=tau,
            num_actions=num_actions,
            u_dim=u_dim,
            d_higher_dim=d_higher_dim,
        )

        # Decoders only if x_dim is specified
        if x_dim is not None:
            # Three-head architecture: position (128-way) + terminal (4-way) + shock (2-way)
            # Position decoder always uses 128 classes (positions with cue bit)
            self.decoder = Decoder(d_dim, z_dim, 128)
            # Terminal decoder for drug/natural/no_reward prediction
            self.terminal_decoder = TerminalDecoder(d_dim, z_dim)
            # Shock decoder for shock/no_shock prediction (factorized from terminal)
            self.shock_decoder = ShockDecoder(d_dim, z_dim)
        else:
            self.decoder = None
            self.terminal_decoder = None
            self.shock_decoder = None

    def forward(
        self,
        d_prev: torch.Tensor,
        a_t: torch.Tensor,
        action: torch.Tensor,
        d_higher: Optional[torch.Tensor] = None,
        gamma: float = 1.0,
    ) -> ActionConditionedPVRNNLayerResult:
        """
        Forward pass through the layer.

        Args:
            d_prev: Previous deterministic state [batch, d_dim]
            a_t: Adaptive vector [batch, a_dim]
            action: Action indices [batch]
            d_higher: Optional top-down input [batch, d_higher_dim]
            gamma: Executive control parameter for top-down gating

        Returns:
            ActionConditionedPVRNNLayerResult
        """
        # Prior: p(z_t | d_{t-1})
        mu_prior, logvar_prior = self.prior(d_prev)

        # Posterior: q(z_t | d_{t-1}, a_t)
        mu_post, logvar_post = self.posterior(d_prev, a_t)

        # Sample z from posterior
        z_t = reparameterize(mu_post, logvar_post)

        # MTRNN update with action conditioning and γ-gated top-down
        d_t = self.mtrnn(d_prev, z_t, action, d_higher=d_higher, gamma=gamma)

        # Decode if this layer has decoders
        x_logits = self.decoder(d_t, z_t) if self.decoder is not None else None
        terminal_logits = self.terminal_decoder(d_t, z_t) if self.terminal_decoder is not None else None
        shock_logits = self.shock_decoder(d_t, z_t) if self.shock_decoder is not None else None

        return ActionConditionedPVRNNLayerResult(
            d_t=d_t,
            z_t=z_t,
            x_logits=x_logits,
            terminal_logits=terminal_logits,
            shock_logits=shock_logits,
            mu_prior=mu_prior,
            logvar_prior=logvar_prior,
            mu_post=mu_post,
            logvar_post=logvar_post,
        )

    def forward_prior(
        self,
        d_prev: torch.Tensor,
        action: torch.Tensor,
        d_higher: Optional[torch.Tensor] = None,
        gamma: float = 1.0,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass using prior only (for imagination/generation).

        Args:
            d_prev: Previous deterministic state [batch, d_dim]
            action: Action indices [batch]
            d_higher: Optional top-down input [batch, d_higher_dim]
            gamma: Executive control parameter
            deterministic: If True, use prior mean instead of sampling

        Returns:
            d_t: Next deterministic state
            x_logits: Position logits (128-way, or None)
            terminal_logits: Terminal outcome logits (4-way, or None)
            shock_logits: Shock prediction logits (2-way, or None)
        """
        # Get prior distribution
        mu_prior, logvar_prior = self.prior(d_prev)
        # Use mean or sample based on deterministic flag
        z_t = mu_prior if deterministic else reparameterize(mu_prior, logvar_prior)

        # MTRNN update
        d_t = self.mtrnn(d_prev, z_t, action, d_higher=d_higher, gamma=gamma)

        # Decode if available
        x_logits = self.decoder(d_t, z_t) if self.decoder is not None else None
        terminal_logits = self.terminal_decoder(d_t, z_t) if self.terminal_decoder is not None else None
        shock_logits = self.shock_decoder(d_t, z_t) if self.shock_decoder is not None else None

        return d_t, x_logits, terminal_logits, shock_logits


class HierarchicalPVRNN(nn.Module):
    """
    3-layer hierarchical PV-RNN with action conditioning and γ-gated top-down.

    Architecture:
        Layer 3 (top):    τ=50, slow context/goals, no top-down input
        Layer 2 (middle): τ=10, medium action-outcome, receives from L3
        Layer 1 (bottom): τ=2,  fast stimulus-response, receives from L2, decodes to obs

    Information flows:
        - Bottom-up: observations → prediction errors → adaptive vectors → posteriors
        - Top-down: d_higher from Layer N+1 → γ-gated influence on Layer N
        - Actions: condition all layers via action embedding

    Args:
        d_dims: Tuple of (d1, d2, d3) dimensions for each layer
        z_dims: Tuple of (z1, z2, z3) dimensions for each layer
        x_dim: Observation dimension (for Layer 1 decoder)
        taus: Tuple of (τ1, τ2, τ3) time constants
        num_actions: Number of discrete actions
        u_dim: Action embedding dimension (default 8)
    """

    def __init__(
        self,
        d_dims: tuple[int, int, int],
        z_dims: tuple[int, int, int],
        x_dim: int,
        taus: tuple[float, float, float],
        num_actions: int,
        u_dim: int = 8,
    ):
        super().__init__()

        self.d_dims = d_dims
        self.z_dims = z_dims
        self.x_dim = x_dim  # Keep for backward compatibility
        self.pos_dim = 128  # Position observations (0-127 with cue bit)
        self.taus = taus
        self.num_actions = num_actions

        # Create 3 layers
        # Layer 1 (bottom): receives from Layer 2, has decoder
        # Uses three-head architecture: position (128-way) + terminal (4-way) + shock (2-way)
        layer1 = ActionConditionedPVRNNLayer(
            d_dim=d_dims[0],
            z_dim=z_dims[0],
            tau=taus[0],
            num_actions=num_actions,
            u_dim=u_dim,
            x_dim=128,  # Position decoder is always 128-way
            d_higher_dim=d_dims[1],  # Receives from Layer 2
        )

        # Layer 2 (middle): receives from Layer 3, no decoder
        layer2 = ActionConditionedPVRNNLayer(
            d_dim=d_dims[1],
            z_dim=z_dims[1],
            tau=taus[1],
            num_actions=num_actions,
            u_dim=u_dim,
            x_dim=None,  # No decoder
            d_higher_dim=d_dims[2],  # Receives from Layer 3
        )

        # Layer 3 (top): no top-down input, no decoder
        layer3 = ActionConditionedPVRNNLayer(
            d_dim=d_dims[2],
            z_dim=z_dims[2],
            tau=taus[2],
            num_actions=num_actions,
            u_dim=u_dim,
            x_dim=None,  # No decoder
            d_higher_dim=None,  # Top layer - no top-down
        )

        self.layers = nn.ModuleList([layer1, layer2, layer3])

        # Observation encoder for filtering (grounding state on observations)
        # Maps position observation (128-way) to latent corrections for each layer
        total_z_dim = sum(z_dims)
        self.obs_encoder = nn.Sequential(
            nn.Linear(self.pos_dim, 64),
            nn.Tanh(),
            nn.Linear(64, total_z_dim),
        )

        # Direct observation-to-d encoder (simpler filter approach)
        # Maps position observation directly to d1 state for grounding
        self.obs_to_d_encoder = nn.Sequential(
            nn.Linear(self.pos_dim, 64),
            nn.Tanh(),
            nn.Linear(64, d_dims[0]),
        )

        # Learnable mixing coefficient for filter update (how much to trust obs vs prior)
        # Start at 0.3 - moderate trust in observations
        self.filter_eta = nn.Parameter(torch.tensor(0.3))

        # Terminal-to-context encoder for cross-episode context inference
        # Maps terminal observations (4-way: drug_delivered/natural/drug_withheld/timeout)
        # to d3 corrections. This allows the slow context layer to learn from terminal outcomes.
        # Key: drug_withheld (obs=130, idx=2) is distinct extinction evidence from timeout (obs=131, idx=3)
        self.terminal_to_d3_encoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.Tanh(),
            nn.Linear(32, d_dims[2]),
        )

        # Learnable mixing coefficient for terminal update (how much to trust terminal vs prior)
        # Start at 0.2 - moderate update from terminal observations
        self.terminal_eta = nn.Parameter(torch.tensor(0.2))

        # Cue-to-context encoder for cue-triggered renewal (R2 assay)
        # Maps cue state (2-way: cue_off/cue_on) to d3 corrections.
        # This allows cue to act as evidence for context/regime retrieval.
        # NOTE: This encoder needs training on block-structured data where cue
        # differs between acquisition-like vs extinction-like regimes.
        self.cue_to_d3_encoder = nn.Sequential(
            nn.Linear(2, 32),
            nn.Tanh(),
            nn.Linear(32, d_dims[2]),
        )

        # Learnable mixing coefficient for cue update
        # Start at 0.3 - moderate update from cue observations
        self.cue_eta = nn.Parameter(torch.tensor(0.3))

    def forward(
        self,
        d_prev_list: list[torch.Tensor],
        a_t_list: list[torch.Tensor],
        action: torch.Tensor,
        gamma: float = 1.0,
    ) -> list[ActionConditionedPVRNNLayerResult]:
        """
        Forward pass through all 3 layers.

        Processing order: Layer 3 → Layer 2 → Layer 1 (top to bottom)
        This ensures top-down connections have computed values.

        Args:
            d_prev_list: List of [d1_prev, d2_prev, d3_prev]
            a_t_list: List of [a1_t, a2_t, a3_t] adaptive vectors
            action: Action indices [batch]
            gamma: Executive control parameter for top-down gating

        Returns:
            List of [result1, result2, result3]
        """
        results = [None, None, None]

        # Layer 3 (top) - no top-down input
        results[2] = self.layers[2](
            d_prev=d_prev_list[2],
            a_t=a_t_list[2],
            action=action,
            d_higher=None,
            gamma=gamma,
        )

        # Layer 2 (middle) - receives from Layer 3
        results[1] = self.layers[1](
            d_prev=d_prev_list[1],
            a_t=a_t_list[1],
            action=action,
            d_higher=results[2].d_t,
            gamma=gamma,
        )

        # Layer 1 (bottom) - receives from Layer 2
        results[0] = self.layers[0](
            d_prev=d_prev_list[0],
            a_t=a_t_list[0],
            action=action,
            d_higher=results[1].d_t,
            gamma=gamma,
        )

        return results

    def imagine(
        self,
        state: dict,
        action: torch.Tensor,
        horizon: int = 1,
        gamma: float = 1.0,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Imagine future observations using prior only (no posterior/adaptive).

        Used for planning and EFE computation.

        Args:
            state: State dict with "d" key containing [d1, d2, d3]
            action: Action indices [batch]
            horizon: Number of steps to imagine (default 1)
            gamma: Executive control parameter
            deterministic: If True, use prior mean instead of sampling (default True
                          for consistency with K-step training)

        Returns:
            x_logits: Predicted position logits [batch, 128]
            terminal_logits: Predicted terminal outcome logits [batch, 3]
            shock_logits: Predicted shock logits [batch, 2]
        """
        d_list = [d.clone() for d in state["d"]]

        for _ in range(horizon):
            # Layer 3 (top) - prior only
            d3_new, _, _, _ = self.layers[2].forward_prior(
                d_prev=d_list[2],
                action=action,
                d_higher=None,
                gamma=gamma,
                deterministic=deterministic,
            )

            # Layer 2 (middle) - prior only
            d2_new, _, _, _ = self.layers[1].forward_prior(
                d_prev=d_list[1],
                action=action,
                d_higher=d3_new,
                gamma=gamma,
                deterministic=deterministic,
            )

            # Layer 1 (bottom) - prior only, has decoders
            d1_new, x_logits, terminal_logits, shock_logits = self.layers[0].forward_prior(
                d_prev=d_list[0],
                action=action,
                d_higher=d2_new,
                gamma=gamma,
                deterministic=deterministic,
            )

            # Update states for next iteration
            d_list = [d1_new, d2_new, d3_new]

        return x_logits, terminal_logits, shock_logits

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        """
        Initialize state dict with zero tensors for all layers.

        Args:
            batch_size: Batch size
            device: Device to create tensors on

        Returns:
            State dict with "d" key containing [d1, d2, d3]
        """
        return {
            "d": [
                torch.zeros(batch_size, self.d_dims[0], device=device),
                torch.zeros(batch_size, self.d_dims[1], device=device),
                torch.zeros(batch_size, self.d_dims[2], device=device),
            ],
            "z": [
                torch.zeros(batch_size, self.z_dims[0], device=device),
                torch.zeros(batch_size, self.z_dims[1], device=device),
                torch.zeros(batch_size, self.z_dims[2], device=device),
            ],
        }

    def partial_reset_state(
        self,
        state: dict,
        reset_levels: list[int] = [0, 1],
    ) -> dict:
        """
        Partially reset state, keeping specified layers intact.

        For cross-episode context inference (Step A1), reset fast layers
        (d1, d2) but keep slow context layer (d3) intact.

        Args:
            state: Current state dict with "d" and "z" keys
            reset_levels: List of layer indices to reset (0=d1, 1=d2, 2=d3)
                          Default [0, 1] resets d1+d2, keeps d3.

        Returns:
            State dict with specified layers reset to zero
        """
        d_list = state["d"]
        z_list = state["z"]
        device = d_list[0].device
        batch_size = d_list[0].size(0)

        new_d = []
        new_z = []
        for i in range(len(d_list)):
            if i in reset_levels:
                # Reset this layer to zeros
                new_d.append(torch.zeros(batch_size, self.d_dims[i], device=device))
                new_z.append(torch.zeros(batch_size, self.z_dims[i], device=device))
            else:
                # Keep this layer intact
                new_d.append(d_list[i].clone())
                new_z.append(z_list[i].clone())

        return {"d": new_d, "z": new_z}

    def filter_with_terminal(
        self,
        state: dict,
        obs: torch.Tensor,
    ) -> dict:
        """
        Filter step that handles both position and terminal observations.

        For cross-episode context inference (Step A1), terminal observations
        are encoded and used to update the slow context layer (d3), allowing
        the agent to infer "drug unavailable" from drug_withheld outcomes.

        Terminal types (matching GridWorld constants):
        - 128: OBS_DRUG_CONSUMED (drug_delivered)
        - 129: OBS_NATURAL_CONSUMED (natural_delivered)
        - 130: OBS_DRUG_WITHHELD (extinction evidence - reached R2 but no drug)
        - 131: OBS_NO_REWARD (timeout - no information about drug availability)

        Args:
            state: Current state dict with "d" and "z" keys
            obs: Current observation [batch] (integer indices)
                 - 0-127: position observations (with/without cue)
                 - 128-131: terminal observations

        Returns:
            Updated state dict
        """
        batch_size = state["d"][0].shape[0]
        device = state["d"][0].device

        # Ensure obs is a tensor
        if not isinstance(obs, torch.Tensor):
            obs = torch.tensor([obs], device=device)

        # Check if this is a terminal observation (>= 128)
        is_terminal = obs >= 128

        if is_terminal.any():
            # Handle terminal observations - update d3 context layer
            # Convert terminal obs (128, 129, 130, 131) to one-hot (4-way)
            # 0=drug_delivered, 1=natural, 2=drug_withheld, 3=timeout
            terminal_idx = (obs - 128).clamp(0, 3)
            terminal_onehot = torch.zeros(batch_size, 4, device=device)
            terminal_onehot.scatter_(1, terminal_idx.view(-1, 1).long(), 1.0)

            # Encode terminal to d3 correction
            d3_correction = self.terminal_to_d3_encoder(terminal_onehot)

            # Mix with current d3: d3_new = (1-eta)*d3_prior + eta*d3_terminal
            eta = torch.sigmoid(self.terminal_eta)
            d3_new = (1 - eta) * state["d"][2] + eta * d3_correction

            # For terminal obs, don't update d1/d2 (they represent position which is invalid)
            return {
                "d": [state["d"][0], state["d"][1], d3_new],
                "z": state["z"],
            }
        else:
            # Handle position observations - use filter_simple for d1
            # Then propagate context from d3 down (standard dynamics)
            return self.filter_simple(state, obs)

    def filter_with_cue(
        self,
        state: dict,
        cue_present: bool,
    ) -> dict:
        """
        Update d3 context layer based on cue evidence.

        This is used for the R2 "cue-as-context-signal" reinstatement assay.
        The cue acts as evidence that can shift d3 toward a different regime
        (e.g., from "unavailable" back toward "available").

        Unlike filter_with_terminal which updates d3 from outcome evidence,
        this updates d3 from cue evidence - allowing cue to trigger renewal
        without requiring actual drug delivery.

        NOTE: This encoder needs training on block-structured data where cue
        reliably differs between regimes. Without training, the update may
        be weak or in the wrong direction.

        Args:
            state: Current state dict with "d" and "z" keys
            cue_present: Whether cue is present (True=on, False=off)

        Returns:
            Updated state dict with d3 modified by cue evidence
        """
        batch_size = state["d"][0].shape[0]
        device = state["d"][0].device

        # Convert cue to one-hot (2-way: off/on)
        cue_onehot = torch.zeros(batch_size, 2, device=device)
        cue_idx = 1 if cue_present else 0
        cue_onehot[:, cue_idx] = 1.0

        # Encode cue to d3 correction
        d3_correction = self.cue_to_d3_encoder(cue_onehot)

        # Mix with current d3: d3_new = (1-eta)*d3_prior + eta*d3_cue
        eta = torch.sigmoid(self.cue_eta)
        d3_new = (1 - eta) * state["d"][2] + eta * d3_correction

        # Only update d3, keep d1/d2/z unchanged
        return {
            "d": [state["d"][0], state["d"][1], d3_new],
            "z": state["z"],
        }

    def filter(
        self,
        state: dict,
        obs: torch.Tensor,
        action_prev: Optional[torch.Tensor] = None,
        gamma: float = 1.0,
    ) -> dict:
        """
        Filter step: ground latent state on current observation.

        This is the "recognition" / "inference" step that anchors the model's
        internal state to the actual observation, preventing drift during
        real environment interaction.

        For active inference, this should be called at every real environment
        step BEFORE planning/imagination.

        Args:
            state: Current state dict with "d" and "z" keys
            obs: Current observation [batch] (integer indices) or [batch, x_dim] (one-hot)
            action_prev: Previous action [batch] (optional, used for dynamics)
            gamma: Executive control parameter

        Returns:
            Updated state dict with "d" and "z" keys
        """
        batch_size = state["d"][0].shape[0]
        device = state["d"][0].device

        # Convert observation to one-hot if needed (use pos_dim=128 for position obs)
        # Clamp to valid position range (ignore terminal obs for filtering)
        if obs.dim() == 1 or (obs.dim() == 2 and obs.shape[-1] != self.pos_dim):
            obs_clamped = obs.clamp(0, self.pos_dim - 1)  # Clamp terminal to max position
            obs_onehot = torch.zeros(batch_size, self.pos_dim, device=device)
            obs_onehot.scatter_(1, obs_clamped.view(-1, 1).long(), 1.0)
        else:
            obs_onehot = obs.float()

        # Encode observation to latent correction
        z_correction = self.obs_encoder(obs_onehot)  # [batch, sum(z_dims)]

        # Split into per-layer corrections
        z_corrections = torch.split(z_correction, list(self.z_dims), dim=-1)

        # Get current z values (initialize if not present)
        if "z" not in state:
            z_list = [
                torch.zeros(batch_size, self.z_dims[i], device=device)
                for i in range(3)
            ]
        else:
            z_list = state["z"]

        # Update z with convex combination: z_new = (1-eta)*z_prior + eta*z_obs
        eta = torch.sigmoid(self.filter_eta)  # Keep eta in (0, 1)
        new_z = []
        for z_prev, z_obs in zip(z_list, z_corrections):
            z_new = (1 - eta) * z_prev + eta * z_obs
            new_z.append(z_new)

        # Now update d states using prior dynamics with the corrected z
        # This propagates the observation-grounded z through the MTRNN
        d_list = state["d"]

        # Use a dummy action if none provided (stay action = 0)
        if action_prev is None:
            action_prev = torch.zeros(batch_size, dtype=torch.long, device=device)

        # Layer 3 (top) - update d using corrected z
        d3_new = self.layers[2].mtrnn(
            d_prev=d_list[2],
            z_t=new_z[2],
            action=action_prev,
            d_higher=None,
            gamma=gamma,
        )

        # Layer 2 (middle)
        d2_new = self.layers[1].mtrnn(
            d_prev=d_list[1],
            z_t=new_z[1],
            action=action_prev,
            d_higher=d3_new,
            gamma=gamma,
        )

        # Layer 1 (bottom)
        d1_new = self.layers[0].mtrnn(
            d_prev=d_list[0],
            z_t=new_z[0],
            action=action_prev,
            d_higher=d2_new,
            gamma=gamma,
        )

        return {
            "d": [d1_new, d2_new, d3_new],
            "z": new_z,
        }

    def filter_simple(
        self,
        state: dict,
        obs: torch.Tensor,
    ) -> dict:
        """
        Simple filter: directly set d1 based on observation.

        This is a simpler alternative to the full filter() method.
        It directly encodes the observation into the d1 state without
        going through z, which may be more robust with an untrained encoder.

        Args:
            state: Current state dict
            obs: Current observation [batch] (integer indices)

        Returns:
            Updated state dict
        """
        batch_size = state["d"][0].shape[0]
        device = state["d"][0].device

        # Convert observation to one-hot if needed (use pos_dim=128)
        # Clamp to valid position range (ignore terminal obs for filtering)
        if obs.dim() == 1 or (obs.dim() == 2 and obs.shape[-1] != self.pos_dim):
            obs_clamped = obs.clamp(0, self.pos_dim - 1)  # Clamp terminal to max position
            obs_onehot = torch.zeros(batch_size, self.pos_dim, device=device)
            obs_onehot.scatter_(1, obs_clamped.view(-1, 1).long(), 1.0)
        else:
            obs_onehot = obs.float()

        # Directly encode observation to d1 correction
        d1_obs = self.obs_to_d_encoder(obs_onehot)

        # Mix with current d1: d1_new = (1-eta)*d1_prior + eta*d1_obs
        eta = torch.sigmoid(self.filter_eta)
        d1_new = (1 - eta) * state["d"][0] + eta * d1_obs

        # Keep other d states as-is (or could propagate up)
        return {
            "d": [d1_new, state["d"][1], state["d"][2]],
            "z": state.get("z", [
                torch.zeros(batch_size, self.z_dims[i], device=device)
                for i in range(3)
            ]),
        }

    def train_encoder_simple(
        self,
        num_epochs: int = 100,
        lr: float = 0.01,
        verbose: bool = True,
    ) -> dict:
        """
        Train the simple obs_to_d encoder for direct d1 grounding.

        Trains to minimize: obs → encode_d → d1 → decode → cross_entropy(obs)

        Args:
            num_epochs: Number of training epochs
            lr: Learning rate
            verbose: Print progress

        Returns:
            Dict with training metrics
        """
        device = next(self.parameters()).device

        # Freeze everything except obs_to_d_encoder and filter_eta
        for param in self.parameters():
            param.requires_grad = False
        for param in self.obs_to_d_encoder.parameters():
            param.requires_grad = True
        self.filter_eta.requires_grad = True

        optimizer = torch.optim.Adam(
            list(self.obs_to_d_encoder.parameters()) + [self.filter_eta],
            lr=lr,
        )

        # Train on all possible position observations (0 to pos_dim-1)
        all_obs = torch.arange(self.pos_dim, device=device)

        losses = []
        accuracies = []

        for epoch in range(num_epochs):
            optimizer.zero_grad()

            # One-hot encode all observations
            obs_onehot = torch.zeros(self.pos_dim, self.pos_dim, device=device)
            obs_onehot.scatter_(1, all_obs.view(-1, 1), 1.0)

            # Encode to d1
            d1 = self.obs_to_d_encoder(obs_onehot)  # [pos_dim, d_dims[0]]

            # Use zero z for decoding (decoder should work with just d)
            z1 = torch.zeros(self.pos_dim, self.z_dims[0], device=device)

            # Decode back to observations (position decoder is 128-way)
            x_logits = self.layers[0].decoder(d1, z1)

            # Reconstruction loss
            loss = torch.nn.functional.cross_entropy(x_logits, all_obs)
            loss.backward()
            optimizer.step()

            # Compute accuracy
            preds = x_logits.argmax(dim=-1)
            accuracy = (preds == all_obs).float().mean().item()

            losses.append(loss.item())
            accuracies.append(accuracy)

            if verbose and (epoch + 1) % 20 == 0:
                eta = torch.sigmoid(self.filter_eta).item()
                print(f"Epoch {epoch+1:3d}: loss={loss.item():.4f}, acc={accuracy:.1%}, eta={eta:.3f}")

        # Unfreeze all parameters
        for param in self.parameters():
            param.requires_grad = True

        return {
            "final_loss": losses[-1],
            "final_accuracy": accuracies[-1],
            "losses": losses,
            "accuracies": accuracies,
        }

    def decode(self, state: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Decode current state to observation logits (both position and terminal).

        Args:
            state: State dict with "d" and "z" keys

        Returns:
            x_logits: Position logits [batch, 128]
            terminal_logits: Terminal outcome logits [batch, 3]
        """
        d1 = state["d"][0]
        z1 = state["z"][0] if "z" in state else torch.zeros_like(d1[:, :self.z_dims[0]])
        x_logits = self.layers[0].decoder(d1, z1)
        terminal_logits = self.layers[0].terminal_decoder(d1, z1)
        return x_logits, terminal_logits

    def train_encoder(
        self,
        num_epochs: int = 100,
        lr: float = 0.01,
        verbose: bool = True,
    ) -> dict:
        """
        Train the observation encoder to produce z values that reconstruct observations.

        This trains the obs_encoder to minimize reconstruction loss:
        obs → encode → z → decode → obs_logits → cross_entropy(obs)

        The decoder weights are frozen; only the encoder is trained.

        Args:
            num_epochs: Number of training epochs
            lr: Learning rate
            verbose: Print progress

        Returns:
            Dict with training metrics
        """
        device = next(self.parameters()).device

        # Freeze everything except obs_encoder and filter_eta
        for param in self.parameters():
            param.requires_grad = False
        for param in self.obs_encoder.parameters():
            param.requires_grad = True
        self.filter_eta.requires_grad = True

        optimizer = torch.optim.Adam(
            list(self.obs_encoder.parameters()) + [self.filter_eta],
            lr=lr,
        )

        # Train on all possible position observations (0 to pos_dim-1)
        all_obs = torch.arange(self.pos_dim, device=device)

        losses = []
        accuracies = []

        for epoch in range(num_epochs):
            optimizer.zero_grad()

            # One-hot encode all observations
            obs_onehot = torch.zeros(self.pos_dim, self.pos_dim, device=device)
            obs_onehot.scatter_(1, all_obs.view(-1, 1), 1.0)

            # Encode to z
            z_all = self.obs_encoder(obs_onehot)  # [pos_dim, sum(z_dims)]
            z_splits = torch.split(z_all, list(self.z_dims), dim=-1)

            # Need d state for decoder - use zeros (initial state)
            d1 = torch.zeros(self.pos_dim, self.d_dims[0], device=device)

            # Decode back to observations (position decoder is 128-way)
            x_logits = self.layers[0].decoder(d1, z_splits[0])

            # Reconstruction loss
            loss = torch.nn.functional.cross_entropy(x_logits, all_obs)
            loss.backward()
            optimizer.step()

            # Compute accuracy
            preds = x_logits.argmax(dim=-1)
            accuracy = (preds == all_obs).float().mean().item()

            losses.append(loss.item())
            accuracies.append(accuracy)

            if verbose and (epoch + 1) % 20 == 0:
                eta = torch.sigmoid(self.filter_eta).item()
                print(f"Epoch {epoch+1:3d}: loss={loss.item():.4f}, acc={accuracy:.1%}, eta={eta:.3f}")

        # Unfreeze all parameters
        for param in self.parameters():
            param.requires_grad = True

        return {
            "final_loss": losses[-1],
            "final_accuracy": accuracies[-1],
            "losses": losses,
            "accuracies": accuracies,
        }

    def init_adaptive(self, batch_size: int, device: torch.device) -> list[torch.Tensor]:
        """
        Initialize adaptive vectors with zeros for all layers.

        Args:
            batch_size: Batch size
            device: Device to create tensors on

        Returns:
            List of [a1, a2, a3] zero tensors
        """
        return [
            torch.zeros(batch_size, self.z_dims[0], device=device),
            torch.zeros(batch_size, self.z_dims[1], device=device),
            torch.zeros(batch_size, self.z_dims[2], device=device),
        ]
