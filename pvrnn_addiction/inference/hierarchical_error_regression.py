"""Hierarchical error regression for 3-layer PV-RNN."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.hierarchical_pvrnn import HierarchicalPVRNN
from ..utils.losses import kl_divergence_gaussian


class HierarchicalErrorRegression:
    """
    Error regression for 3-layer hierarchical PV-RNN.

    Features:
    - Per-layer meta-prior weights (w)
    - λ (lambda) precision-weighting for reconstruction loss
    - Timescale-based update frequencies (L1 every step, L2 every 2, L3 every 5)
    - Persistent optimizer for warm-start
    - In-place window shifting via torch.roll

    Args:
        model: HierarchicalPVRNN model
        window_size: Size of sliding window for adaptive vectors
        w_values: Tuple of (w1, w2, w3) meta-prior weights per layer
        lr: Learning rate for adaptive vector optimization
        num_iters: Number of optimization iterations per step
        lambda_obs: Observation precision (scales reconstruction loss)
        update_frequencies: Tuple of (f1, f2, f3) - update layer i every f_i steps
    """

    def __init__(
        self,
        model: HierarchicalPVRNN,
        window_size: int,
        w_values: tuple[float, float, float],
        lr: float = 0.01,
        num_iters: int = 3,
        lambda_obs: float = 1.0,
        update_frequencies: tuple[int, int, int] = (1, 2, 5),
    ):
        self.model = model
        self.window_size = window_size
        self.w_values = w_values
        self.lr = lr
        self.num_iters = num_iters
        self.lambda_obs = lambda_obs
        self.update_frequencies = update_frequencies

        # Freeze model weights
        for param in self.model.parameters():
            param.requires_grad_(False)

        # State (initialized in reset())
        self._a_windows: Optional[nn.ParameterList] = None
        self._d_states: Optional[list[torch.Tensor]] = None
        self._obs_buffer: list[torch.Tensor] = []
        self._action_buffer: list[torch.Tensor] = []
        self._optimizer: Optional[torch.optim.Adam] = None
        self._step_count: int = 0

        # Tracked losses
        self._last_recon_loss: float = 0.0
        self._last_kl_losses: list[float] = [0.0, 0.0, 0.0]

    def reset(self, batch_size: int = 1):
        """
        Reset all state to initial values.

        Args:
            batch_size: Batch size for state tensors
        """
        device = next(self.model.parameters()).device

        # Initialize adaptive vector windows as Parameters (for in-place shifting)
        self._a_windows = nn.ParameterList([
            nn.Parameter(torch.zeros(
                self.window_size, self.model.z_dims[i], device=device
            ), requires_grad=True)
            for i in range(3)
        ])

        # Initialize deterministic states
        self._d_states = [
            torch.zeros(batch_size, self.model.d_dims[i], device=device)
            for i in range(3)
        ]

        # Clear buffers
        self._obs_buffer = []
        self._action_buffer = []
        self._step_count = 0

        # Create persistent optimizer
        self._optimizer = torch.optim.Adam(self._a_windows.parameters(), lr=self.lr)

        # Reset tracked losses
        self._last_recon_loss = 0.0
        self._last_kl_losses = [0.0, 0.0, 0.0]

    def get_adaptive_windows(self) -> list[torch.Tensor]:
        """
        Get current adaptive vector windows (detached).

        Returns:
            List of [a1_window, a2_window, a3_window] tensors
        """
        if self._a_windows is None:
            raise RuntimeError("Must call reset() before accessing windows")
        return [w.detach().clone() for w in self._a_windows]

    def step(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """
        Process one observation and return prediction.

        Args:
            obs: Observed category indices [batch]
            action: Action indices [batch]

        Returns:
            x_logits: Predicted observation logits [batch, x_dim]
        """
        _, x_logits = self._step_internal(obs, action)
        return x_logits

    def step_with_timing(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> list[int]:
        """
        Process observation and return which layers were updated.

        Args:
            obs: Observed category indices [batch]
            action: Action indices [batch]

        Returns:
            layers_updated: List of layer indices that were updated
        """
        layers_updated, _ = self._step_internal(obs, action)
        return layers_updated

    def _step_internal(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[list[int], torch.Tensor]:
        """
        Internal step implementation.

        Returns:
            layers_updated: List of updated layer indices
            x_logits: Predicted observation logits
        """
        if self._a_windows is None or self._d_states is None:
            raise RuntimeError("Must call reset() before step()")

        device = obs.device

        # Add to buffers
        self._obs_buffer.append(obs.clone())
        self._action_buffer.append(action.clone())
        if len(self._obs_buffer) > self.window_size:
            self._obs_buffer = self._obs_buffer[-self.window_size:]
            self._action_buffer = self._action_buffer[-self.window_size:]

        # Shift windows in-place using torch.roll
        for i in range(3):
            self._a_windows[i].data = torch.roll(self._a_windows[i].data, -1, dims=0)
            self._a_windows[i].data[-1] = 0.0  # New slot initialized to zero

        # Determine which layers to update based on frequency
        self._step_count += 1
        layers_to_update = []
        for i in range(3):
            if self._step_count % self.update_frequencies[i] == 0:
                layers_to_update.append(i)

        # Optimize if we have enough observations
        if len(self._obs_buffer) >= 2:
            self._optimize_step(layers_to_update)

        # Forward pass to get prediction (no grad)
        with torch.no_grad():
            # Get current adaptive vectors
            a_current = [self._a_windows[i][-1:] for i in range(3)]

            # Forward through model
            results = self.model(self._d_states, a_current, action)

            # Update states
            self._d_states = [r.d_t.clone() for r in results]

            x_logits = results[0].x_logits

        return layers_to_update, x_logits

    def _optimize_step(self, layers_to_update: list[int]):
        """
        Run optimization step on specified layers.

        Args:
            layers_to_update: Which layers to optimize
        """
        if len(layers_to_update) == 0:
            return

        effective_size = min(len(self._obs_buffer), self.window_size)
        device = self._obs_buffer[0].device

        # Stack observations and actions
        obs_tensor = torch.cat(self._obs_buffer[-effective_size:], dim=0)
        action_tensor = torch.cat(self._action_buffer[-effective_size:], dim=0)

        with torch.enable_grad():
            for _ in range(self.num_iters):
                self._optimizer.zero_grad()

                loss, recon_loss, kl_losses = self._compute_window_loss(
                    obs_tensor, action_tensor, effective_size, layers_to_update
                )

                loss.backward()
                self._optimizer.step()

        # Track losses
        self._last_recon_loss = recon_loss.item()
        self._last_kl_losses = [kl.item() for kl in kl_losses]

    def _compute_window_loss(
        self,
        obs_tensor: torch.Tensor,
        action_tensor: torch.Tensor,
        effective_size: int,
        layers_to_update: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """
        Compute loss over the window.

        Returns:
            total_loss, recon_loss, kl_losses
        """
        device = obs_tensor.device

        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        recon_loss_total = torch.tensor(0.0, device=device)
        kl_losses = [torch.tensor(0.0, device=device) for _ in range(3)]

        # Initialize states
        d_states = [d.detach().clone() for d in self._d_states]

        for k in range(effective_size):
            # Get adaptive vectors for this timestep
            a_k = [self._a_windows[i][-(effective_size - k)] for i in range(3)]
            a_k = [a.unsqueeze(0) for a in a_k]  # Add batch dim

            # Get action for this timestep
            action_k = action_tensor[k:k+1] if len(action_tensor.shape) == 1 else action_tensor[k]

            # Forward through model
            results = self.model(d_states, a_k, action_k)

            # Reconstruction loss (only from Layer 1)
            target = obs_tensor[k:k+1] if len(obs_tensor.shape) == 1 else obs_tensor[k]
            recon = F.cross_entropy(results[0].x_logits, target)
            recon_loss_total = recon_loss_total + recon

            # KL losses per layer (only for layers being updated)
            for i in range(3):
                kl = kl_divergence_gaussian(
                    results[i].mu_post,
                    results[i].logvar_post,
                    results[i].mu_prior,
                    results[i].logvar_prior,
                ).mean()
                kl_losses[i] = kl_losses[i] + kl

            # Update states
            d_states = [r.d_t for r in results]

        # Combine losses
        # λ-weighted reconstruction + w-weighted KL per layer
        total_loss = self.lambda_obs * recon_loss_total
        for i in layers_to_update:
            total_loss = total_loss + self.w_values[i] * kl_losses[i]

        return total_loss, recon_loss_total, kl_losses

    def compute_current_loss(self) -> float:
        """
        Compute current loss on the buffer.

        Returns:
            Total loss value
        """
        if len(self._obs_buffer) < 2:
            return 0.0

        effective_size = min(len(self._obs_buffer), self.window_size)
        obs_tensor = torch.cat(self._obs_buffer[-effective_size:], dim=0)
        action_tensor = torch.cat(self._action_buffer[-effective_size:], dim=0)

        with torch.no_grad():
            loss, _, _ = self._compute_window_loss(
                obs_tensor, action_tensor, effective_size, [0, 1, 2]
            )

        return loss.item()

    def get_per_layer_kl(self) -> list[float]:
        """
        Get last computed KL divergence per layer.

        Returns:
            List of [kl1, kl2, kl3] values
        """
        return self._last_kl_losses.copy()

    def get_recon_loss(self) -> float:
        """
        Get last computed reconstruction loss.

        Returns:
            Reconstruction loss value
        """
        return self._last_recon_loss

    def _get_optimizer_state(self) -> Optional[dict]:
        """Get optimizer state dict (for testing)."""
        if self._optimizer is None:
            return None
        return self._optimizer.state_dict()

    def _get_window_parameters(self) -> list[nn.Parameter]:
        """Get window parameter objects (for testing)."""
        if self._a_windows is None:
            return []
        return list(self._a_windows)

    def _optimize_from_scratch(self):
        """Optimize from zeros (for testing warm-start comparison)."""
        if len(self._obs_buffer) < 2:
            return

        # Reset windows to zeros
        for i in range(3):
            self._a_windows[i].data.zero_()

        # Reset optimizer
        self._optimizer = torch.optim.Adam(self._a_windows.parameters(), lr=self.lr)

        # Run optimization
        effective_size = min(len(self._obs_buffer), self.window_size)
        obs_tensor = torch.cat(self._obs_buffer[-effective_size:], dim=0)
        action_tensor = torch.cat(self._action_buffer[-effective_size:], dim=0)

        with torch.enable_grad():
            for _ in range(self.num_iters):
                self._optimizer.zero_grad()
                loss, _, _ = self._compute_window_loss(
                    obs_tensor, action_tensor, effective_size, [0, 1, 2]
                )
                loss.backward()
                self._optimizer.step()

    def get_current_state(self) -> dict:
        """
        Get current state dictionary.

        Returns:
            State dict with "d" key containing [d1, d2, d3]
        """
        if self._d_states is None:
            raise RuntimeError("Must call reset() before get_current_state()")
        return {"d": [d.detach().clone() for d in self._d_states]}
