"""Hierarchical PV-RNN Trainer for 3-layer action-conditioned model."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.hierarchical_pvrnn import HierarchicalPVRNN
from ..utils.losses import kl_divergence_gaussian, linear_beta_schedule


class InverseDynamicsHead(nn.Module):
    """
    Inverse dynamics head: predicts action from (d_t, d_{t+1}).

    This forces the latent transitions to encode action information,
    preventing training collapse where actions are ignored.
    """

    def __init__(self, d_dim: int, num_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, d_t: torch.Tensor, d_next: torch.Tensor) -> torch.Tensor:
        """
        Predict action that caused transition from d_t to d_next.

        Args:
            d_t: Current state [batch, d_dim]
            d_next: Next state [batch, d_dim]

        Returns:
            action_logits: [batch, num_actions]
        """
        combined = torch.cat([d_t, d_next], dim=-1)
        return self.net(combined)


class HierarchicalPVRNNTrainer:
    """
    Trainer for 3-layer hierarchical action-conditioned PV-RNN.

    Supports:
    - Per-layer KL tracking with layer-specific w values
    - Action-conditioned forward pass
    - Truncated BPTT with configurable window
    - KL annealing warmup
    - Inverse dynamics auxiliary loss (action prediction)
    - Two-head architecture: position (128-way) and terminal (3-way) decoders
    - Terminal masking to stop loss at episode boundaries and reset hidden state

    Args:
        model: HierarchicalPVRNN model (with two-head architecture)
        observations: Training observations [num_seq, seq_len] (cell indices 0-130)
            Position observations: 0-127 (with cue bit 64)
            Terminal observations: 128=drug, 129=natural, 130=no_reward
        actions: Training actions [num_seq, seq_len] (action indices)
        w_values: Per-layer meta-prior weights (w1, w2, w3)
        lr: Learning rate for network weights
        lr_a: Learning rate for adaptive vectors
        bptt_window: Window size for truncated BPTT (None = full sequence)
        kl_warmup_epochs: Epochs for KL annealing warmup
        inverse_dynamics_weight: Weight for action prediction loss (0 = disabled)
        prior_recon_weight: Weight for prior reconstruction loss (0 = disabled)
            This trains the decoder to reconstruct from prior states, not just
            posterior states. Critical for imagination to work properly.
        terminal_weight: Weight for terminal head loss (default 10.0).
            Terminal head gets fewer examples, so upweight to balance.
        terminal_mask: Optional bool tensor [num_seq, seq_len] indicating terminal
            observations. If provided, hidden state is reset after terminal.
    """

    def __init__(
        self,
        model: HierarchicalPVRNN,
        observations: torch.Tensor,
        actions: torch.Tensor,
        w_values: tuple[float, float, float] = (0.01, 0.025, 0.05),
        lr: float = 0.001,
        lr_a: float = 0.01,
        bptt_window: Optional[int] = None,
        kl_warmup_epochs: int = 100,
        inverse_dynamics_weight: float = 0.1,
        prior_recon_weight: float = 0.0,
        terminal_weight: float = 10.0,
        terminal_mask: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,  # Deprecated, kept for backward compatibility
        batch_size: int = 32,  # Process sequences in batches for parallelism
    ):
        self.model = model
        self.observations = observations
        self.actions = actions
        self.w_values = w_values
        self.lr = lr
        self.lr_a = lr_a
        self.bptt_window = bptt_window
        self.kl_warmup_epochs = kl_warmup_epochs
        self.inverse_dynamics_weight = inverse_dynamics_weight
        self.prior_recon_weight = prior_recon_weight
        self.terminal_weight = terminal_weight  # Weight for terminal head loss
        self.batch_size = batch_size  # Batch size for parallel sequence processing

        self.num_sequences = observations.shape[0]
        self.seq_length = observations.shape[1]

        # Get device
        self.device = next(model.parameters()).device

        # Move data to device
        self.observations = self.observations.to(self.device)
        self.actions = self.actions.to(self.device)

        # Terminal mask for stopping loss at episode boundaries
        self.terminal_mask = None
        if terminal_mask is not None:
            self.terminal_mask = terminal_mask.to(self.device)

        # Create adaptive vectors per layer per sequence
        # a_train[layer][seq] = [seq_len, z_dim]
        self.a_train = nn.ModuleList()
        for layer_idx, layer in enumerate(model.layers):
            z_dim = layer.z_dim
            layer_a = nn.ParameterList([
                nn.Parameter(torch.zeros(self.seq_length, z_dim, device=self.device))
                for _ in range(self.num_sequences)
            ])
            self.a_train.append(layer_a)

        # Inverse dynamics head for action prediction (regularizer)
        # Uses bottom layer d_dim since that's where action effects are most direct
        if inverse_dynamics_weight > 0:
            self.inverse_dynamics = InverseDynamicsHead(
                d_dim=model.d_dims[0],
                num_actions=model.num_actions,
            ).to(self.device)
        else:
            self.inverse_dynamics = None

        # Optimizer for network weights (include inverse dynamics if present)
        params = list(model.parameters())
        if self.inverse_dynamics is not None:
            params += list(self.inverse_dynamics.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr)

        # Optimizer for adaptive vectors
        self.optimizer_a = torch.optim.Adam(self.a_train.parameters(), lr=lr_a)

        # Epoch counter
        self.current_epoch = 0

    def train_epoch(self) -> dict:
        """
        Train for one epoch.

        Returns:
            Metrics dict with total_loss, recon_loss, kl_loss, kl_layer_0/1/2,
            and optionally inv_dyn_loss, inv_dyn_acc if inverse dynamics is enabled
        """
        self.model.train()
        if self.inverse_dynamics is not None:
            self.inverse_dynamics.train()

        # KL annealing factor
        beta = linear_beta_schedule(self.current_epoch, self.kl_warmup_epochs)

        total_loss = 0.0
        total_recon = 0.0
        total_pos_recon = 0.0  # Position head loss
        total_term_recon = 0.0  # Terminal head loss
        total_kl = 0.0
        total_inv_dyn = 0.0
        total_prior_recon = 0.0
        total_inv_dyn_correct = 0
        total_inv_dyn_count = 0
        total_term_correct = 0  # Terminal prediction accuracy
        total_term_count = 0
        total_pos_count = 0
        kl_per_layer = [0.0, 0.0, 0.0]

        # Process each sequence
        for seq_idx in range(self.num_sequences):
            obs_seq = self.observations[seq_idx]  # [seq_len]
            act_seq = self.actions[seq_idx]  # [seq_len]

            # Get adaptive vectors for this sequence (all layers)
            a_seq = [self.a_train[l][seq_idx] for l in range(3)]  # List of [seq_len, z_dim]

            # Determine window bounds
            if self.bptt_window is None:
                windows = [(0, self.seq_length)]
            else:
                windows = []
                stride = self.bptt_window // 2
                for start in range(0, self.seq_length - self.bptt_window + 1, stride):
                    windows.append((start, start + self.bptt_window))
                if not windows:
                    windows = [(0, min(self.bptt_window, self.seq_length))]

            for window_start, window_end in windows:
                self.optimizer.zero_grad()
                self.optimizer_a.zero_grad()

                # Initialize state
                state = self.model.init_state(1, self.device)

                # Run up to window start without gradients
                if window_start > 0:
                    with torch.no_grad():
                        for t in range(window_start):
                            # a_t should be [batch=1, z_dim] for each layer
                            a_t = [a_seq[l][t:t+1] for l in range(3)]
                            action = act_seq[t:t+1]
                            results = self.model(state["d"], a_t, action)
                            state = {"d": [r.d_t for r in results]}

                # Process window with gradients
                window_loss = torch.tensor(0.0, device=self.device)
                window_recon = torch.tensor(0.0, device=self.device)
                window_pos_recon = torch.tensor(0.0, device=self.device)
                window_term_recon = torch.tensor(0.0, device=self.device)
                window_kl = torch.tensor(0.0, device=self.device)
                window_inv_dyn = torch.tensor(0.0, device=self.device)
                window_prior_recon = torch.tensor(0.0, device=self.device)
                window_inv_dyn_correct = 0
                window_inv_dyn_count = 0
                window_term_correct = 0
                window_term_count = 0
                window_pos_count = 0
                window_kl_layers = [
                    torch.tensor(0.0, device=self.device) for _ in range(3)
                ]

                for t in range(window_start, window_end):
                    # Store previous d states for inverse dynamics and prior recon
                    d_prev_list = [d.clone() for d in state["d"]]
                    d1_prev = d_prev_list[0]

                    # a_t should be [batch=1, z_dim] for each layer
                    a_t = [a_seq[l][t:t+1] for l in range(3)]
                    action = act_seq[t:t+1]

                    results = self.model(state["d"], a_t, action)

                    # Reconstruction loss from bottom layer (two-head architecture)
                    target = obs_seq[t:t+1]
                    target_val = target.item()

                    # Check if this is a terminal observation
                    is_terminal = target_val >= 128

                    # Two-head loss computation
                    if is_terminal:
                        # Terminal head: predict drug(0)/natural(1)/no_reward(2)
                        terminal_target = (target - 128).clamp(0, 2)  # Convert 128/129/130 to 0/1/2
                        recon = F.cross_entropy(results[0].terminal_logits, terminal_target)
                        window_term_recon = window_term_recon + recon
                        window_term_count += 1
                        # Track accuracy
                        pred_terminal = results[0].terminal_logits.argmax(dim=-1)
                        window_term_correct += (pred_terminal == terminal_target).sum().item()
                        # Apply terminal weight to upweight rare terminal examples
                        recon = recon * self.terminal_weight
                    else:
                        # Position head: predict position (0-127)
                        recon = F.cross_entropy(results[0].x_logits, target)
                        window_pos_recon = window_pos_recon + recon
                        window_pos_count += 1

                    # Per-layer KL
                    kl_terms = []
                    for l, result in enumerate(results):
                        kl_l = kl_divergence_gaussian(
                            result.mu_post, result.logvar_post,
                            result.mu_prior, result.logvar_prior
                        ).mean()
                        kl_terms.append(kl_l)
                        window_kl_layers[l] = window_kl_layers[l] + kl_l

                    # Total KL weighted by per-layer w
                    kl_total = sum(
                        self.w_values[l] * kl_terms[l] for l in range(3)
                    )

                    # Inverse dynamics loss: predict action from (d_t, d_{t+1})
                    inv_dyn_loss = torch.tensor(0.0, device=self.device)
                    if self.inverse_dynamics is not None:
                        d1_next = results[0].d_t
                        action_logits = self.inverse_dynamics(d1_prev, d1_next)
                        inv_dyn_loss = F.cross_entropy(action_logits, action)
                        window_inv_dyn = window_inv_dyn + inv_dyn_loss

                        # Track accuracy
                        pred_action = action_logits.argmax(dim=-1)
                        window_inv_dyn_correct += (pred_action == action).sum().item()
                        window_inv_dyn_count += 1

                    # Prior reconstruction loss: decode from prior states
                    # This teaches the decoder to work with imagination/prior path
                    prior_recon_loss = torch.tensor(0.0, device=self.device)
                    if self.prior_recon_weight > 0:
                        # Compute prior state from d_prev + action (same as imagination)
                        # forward_prior returns (d_new, x_logits, terminal_logits)
                        d3_prior, _, _ = self.model.layers[2].forward_prior(d_prev_list[2], action)
                        d2_prior, _, _ = self.model.layers[1].forward_prior(d_prev_list[1], action, d3_prior)
                        d1_prior, x_logits_prior, terminal_logits_prior = self.model.layers[0].forward_prior(d_prev_list[0], action, d2_prior)

                        # Reconstruction loss against actual observation (two-head)
                        if is_terminal:
                            terminal_target = (target - 128).clamp(0, 2)
                            prior_recon_loss = F.cross_entropy(terminal_logits_prior, terminal_target)
                            prior_recon_loss = prior_recon_loss * self.terminal_weight
                        else:
                            prior_recon_loss = F.cross_entropy(x_logits_prior, target)
                        window_prior_recon = window_prior_recon + prior_recon_loss

                    window_loss = window_loss + recon + beta * kl_total + self.inverse_dynamics_weight * inv_dyn_loss + self.prior_recon_weight * prior_recon_loss
                    window_recon = window_recon + recon
                    window_kl = window_kl + kl_total

                    # Update state - reset if terminal observation encountered
                    if is_terminal:
                        # Reset hidden state after terminal (episode boundary)
                        state = self.model.init_state(1, self.device)
                    else:
                        state = {"d": [r.d_t for r in results]}

                # Average over window
                window_len = window_end - window_start
                window_loss = window_loss / window_len
                window_recon = window_recon / window_len
                window_kl = window_kl / window_len
                window_inv_dyn = window_inv_dyn / window_len if window_len > 0 else window_inv_dyn
                window_prior_recon = window_prior_recon / window_len if window_len > 0 else window_prior_recon
                window_kl_layers = [k / window_len for k in window_kl_layers]

                # Backward and step
                window_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(self.a_train.parameters(), 1.0)
                if self.inverse_dynamics is not None:
                    torch.nn.utils.clip_grad_norm_(self.inverse_dynamics.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer_a.step()

                total_loss += window_loss.item()
                total_recon += window_recon.item()
                total_pos_recon += window_pos_recon.item()
                total_term_recon += window_term_recon.item()
                total_kl += window_kl.item()
                total_inv_dyn += window_inv_dyn.item()
                total_prior_recon += window_prior_recon.item()
                total_inv_dyn_correct += window_inv_dyn_correct
                total_inv_dyn_count += window_inv_dyn_count
                total_term_correct += window_term_correct
                total_term_count += window_term_count
                total_pos_count += window_pos_count
                for l in range(3):
                    kl_per_layer[l] += window_kl_layers[l].item()

        # Average over sequences and windows
        num_items = self.num_sequences * len(windows)
        total_loss /= num_items
        total_recon /= num_items
        total_kl /= num_items
        total_inv_dyn /= num_items
        total_prior_recon /= num_items
        kl_per_layer = [k / num_items for k in kl_per_layer]

        self.current_epoch += 1

        metrics = {
            "total_loss": total_loss,
            "recon_loss": total_recon,
            "kl_loss": total_kl,
            "kl_layer_0": kl_per_layer[0],
            "kl_layer_1": kl_per_layer[1],
            "kl_layer_2": kl_per_layer[2],
        }

        # Add position head metrics
        if total_pos_count > 0:
            metrics["pos_recon_loss"] = total_pos_recon / total_pos_count
            metrics["pos_count"] = total_pos_count

        # Add terminal head metrics
        if total_term_count > 0:
            metrics["term_recon_loss"] = total_term_recon / total_term_count
            metrics["term_acc"] = total_term_correct / total_term_count
            metrics["term_count"] = total_term_count

        # Add inverse dynamics metrics if enabled
        if self.inverse_dynamics is not None:
            metrics["inv_dyn_loss"] = total_inv_dyn
            metrics["inv_dyn_acc"] = total_inv_dyn_correct / max(total_inv_dyn_count, 1)

        # Add prior reconstruction metrics if enabled
        if self.prior_recon_weight > 0:
            metrics["prior_recon_loss"] = total_prior_recon

        return metrics

    def train_epoch_batched(self) -> dict:
        """
        Train for one epoch using batched processing for parallelism.

        Processes sequences in batches of size self.batch_size, giving
        significant speedup on GPU and multi-core CPU.

        Returns:
            Metrics dict with total_loss, recon_loss, kl_loss, etc.
        """
        self.model.train()
        if self.inverse_dynamics is not None:
            self.inverse_dynamics.train()

        # KL annealing factor
        beta = linear_beta_schedule(self.current_epoch, self.kl_warmup_epochs)

        # Accumulators
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        total_prior_recon = 0.0
        total_inv_dyn = 0.0
        total_inv_dyn_correct = 0
        total_inv_dyn_count = 0
        total_term_correct = 0
        total_term_count = 0
        total_pos_count = 0
        kl_per_layer = [0.0, 0.0, 0.0]
        num_batches = 0

        # Process sequences in batches
        for batch_start in range(0, self.num_sequences, self.batch_size):
            batch_end = min(batch_start + self.batch_size, self.num_sequences)
            batch_indices = list(range(batch_start, batch_end))
            current_batch_size = len(batch_indices)

            # Stack observations and actions for this batch
            obs_batch = self.observations[batch_start:batch_end]  # [batch, seq_len]
            act_batch = self.actions[batch_start:batch_end]       # [batch, seq_len]

            # Stack adaptive vectors for this batch: [batch, seq_len, z_dim] per layer
            a_batch = []
            for layer_idx in range(3):
                layer_a = torch.stack([
                    self.a_train[layer_idx][i] for i in batch_indices
                ])
                a_batch.append(layer_a)

            self.optimizer.zero_grad()
            self.optimizer_a.zero_grad()

            # Initialize states for batch
            state = self.model.init_state(current_batch_size, self.device)
            init_state_template = self.model.init_state(current_batch_size, self.device)

            # Accumulators for this batch
            batch_loss = torch.tensor(0.0, device=self.device)
            batch_recon = torch.tensor(0.0, device=self.device)
            batch_kl = torch.tensor(0.0, device=self.device)
            batch_prior_recon = torch.tensor(0.0, device=self.device)
            batch_inv_dyn = torch.tensor(0.0, device=self.device)
            batch_kl_layers = [torch.tensor(0.0, device=self.device) for _ in range(3)]
            batch_inv_dyn_correct = 0
            batch_inv_dyn_count = 0
            batch_term_correct = 0
            batch_term_count = 0
            batch_pos_count = 0

            for t in range(self.seq_length):
                # Store previous d states
                d_prev_list = [d.clone() for d in state["d"]]

                # Get adaptive vectors at timestep t: [batch, z_dim] per layer
                a_t = [a_batch[l][:, t, :] for l in range(3)]

                # Get actions at timestep t: [batch]
                actions_t = act_batch[:, t]

                # Forward pass
                results = self.model(state["d"], a_t, actions_t)

                # Get targets: [batch]
                targets = obs_batch[:, t]

                # Identify terminal observations
                terminal_mask = targets >= 128  # [batch]
                position_mask = ~terminal_mask

                # Reconstruction loss - handle terminal and position separately
                recon_loss = torch.tensor(0.0, device=self.device)

                # Position observations (< 128)
                if position_mask.any():
                    pos_targets = targets[position_mask]
                    pos_logits = results[0].x_logits[position_mask]
                    pos_loss = F.cross_entropy(pos_logits, pos_targets, reduction='sum')
                    recon_loss = recon_loss + pos_loss
                    batch_pos_count += position_mask.sum().item()

                # Terminal observations (>= 128)
                if terminal_mask.any():
                    term_targets = (targets[terminal_mask] - 128).clamp(0, 2)
                    term_logits = results[0].terminal_logits[terminal_mask]
                    term_loss = F.cross_entropy(term_logits, term_targets, reduction='sum')
                    recon_loss = recon_loss + term_loss * self.terminal_weight
                    batch_term_count += terminal_mask.sum().item()
                    # Track accuracy
                    pred_term = term_logits.argmax(dim=-1)
                    batch_term_correct += (pred_term == term_targets).sum().item()

                # Per-layer KL
                kl_total = torch.tensor(0.0, device=self.device)
                for l, result in enumerate(results):
                    kl_l = kl_divergence_gaussian(
                        result.mu_post, result.logvar_post,
                        result.mu_prior, result.logvar_prior
                    ).sum()  # Sum over batch
                    kl_total = kl_total + self.w_values[l] * kl_l
                    batch_kl_layers[l] = batch_kl_layers[l] + kl_l

                # Inverse dynamics loss
                inv_dyn_loss = torch.tensor(0.0, device=self.device)
                if self.inverse_dynamics is not None:
                    d1_next = results[0].d_t
                    action_logits = self.inverse_dynamics(d_prev_list[0], d1_next)
                    inv_dyn_loss = F.cross_entropy(action_logits, actions_t, reduction='sum')
                    batch_inv_dyn = batch_inv_dyn + inv_dyn_loss
                    pred_action = action_logits.argmax(dim=-1)
                    batch_inv_dyn_correct += (pred_action == actions_t).sum().item()
                    batch_inv_dyn_count += current_batch_size

                # Prior reconstruction loss
                prior_recon_loss = torch.tensor(0.0, device=self.device)
                if self.prior_recon_weight > 0:
                    # Compute prior states
                    d3_prior, _, _ = self.model.layers[2].forward_prior(d_prev_list[2], actions_t)
                    d2_prior, _, _ = self.model.layers[1].forward_prior(d_prev_list[1], actions_t, d3_prior)
                    d1_prior, x_logits_prior, terminal_logits_prior = self.model.layers[0].forward_prior(
                        d_prev_list[0], actions_t, d2_prior
                    )

                    # Position prior recon
                    if position_mask.any():
                        pos_targets = targets[position_mask]
                        pos_prior_logits = x_logits_prior[position_mask]
                        prior_recon_loss = prior_recon_loss + F.cross_entropy(
                            pos_prior_logits, pos_targets, reduction='sum'
                        )

                    # Terminal prior recon
                    if terminal_mask.any():
                        term_targets = (targets[terminal_mask] - 128).clamp(0, 2)
                        term_prior_logits = terminal_logits_prior[terminal_mask]
                        prior_recon_loss = prior_recon_loss + F.cross_entropy(
                            term_prior_logits, term_targets, reduction='sum'
                        ) * self.terminal_weight

                    batch_prior_recon = batch_prior_recon + prior_recon_loss

                # Accumulate losses
                batch_loss = batch_loss + recon_loss + beta * kl_total
                batch_loss = batch_loss + self.inverse_dynamics_weight * inv_dyn_loss
                batch_loss = batch_loss + self.prior_recon_weight * prior_recon_loss
                batch_recon = batch_recon + recon_loss
                batch_kl = batch_kl + kl_total

                # Update state with terminal resets
                new_d = [r.d_t for r in results]

                # Reset states for sequences that hit terminal
                if terminal_mask.any():
                    for i in range(3):
                        new_d[i] = torch.where(
                            terminal_mask.unsqueeze(-1).expand_as(new_d[i]),
                            init_state_template["d"][i],
                            new_d[i]
                        )

                state = {"d": new_d}

            # Normalize by sequence length and batch size
            num_timesteps = self.seq_length * current_batch_size
            batch_loss = batch_loss / num_timesteps
            batch_recon = batch_recon / num_timesteps
            batch_kl = batch_kl / num_timesteps
            batch_prior_recon = batch_prior_recon / num_timesteps
            batch_kl_layers = [k / num_timesteps for k in batch_kl_layers]

            # Backward and step
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(self.a_train.parameters(), 1.0)
            if self.inverse_dynamics is not None:
                torch.nn.utils.clip_grad_norm_(self.inverse_dynamics.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer_a.step()

            # Accumulate totals
            total_loss += batch_loss.item()
            total_recon += batch_recon.item()
            total_kl += batch_kl.item()
            total_prior_recon += batch_prior_recon.item()
            total_inv_dyn += batch_inv_dyn.item() / max(num_timesteps, 1)
            total_inv_dyn_correct += batch_inv_dyn_correct
            total_inv_dyn_count += batch_inv_dyn_count
            total_term_correct += batch_term_correct
            total_term_count += batch_term_count
            total_pos_count += batch_pos_count
            for l in range(3):
                kl_per_layer[l] += batch_kl_layers[l].item()
            num_batches += 1

        # Average over batches
        total_loss /= num_batches
        total_recon /= num_batches
        total_kl /= num_batches
        total_prior_recon /= num_batches
        total_inv_dyn /= num_batches
        kl_per_layer = [k / num_batches for k in kl_per_layer]

        self.current_epoch += 1

        metrics = {
            "total_loss": total_loss,
            "recon_loss": total_recon,
            "kl_loss": total_kl,
            "kl_layer_0": kl_per_layer[0],
            "kl_layer_1": kl_per_layer[1],
            "kl_layer_2": kl_per_layer[2],
        }

        if total_pos_count > 0:
            metrics["pos_count"] = total_pos_count

        if total_term_count > 0:
            metrics["term_acc"] = total_term_correct / total_term_count
            metrics["term_count"] = total_term_count

        if self.inverse_dynamics is not None:
            metrics["inv_dyn_loss"] = total_inv_dyn
            metrics["inv_dyn_acc"] = total_inv_dyn_correct / max(total_inv_dyn_count, 1)

        if self.prior_recon_weight > 0:
            metrics["prior_recon_loss"] = total_prior_recon

        return metrics

    def _compute_batch_gradients(
        self,
        batch_indices: list[int],
        beta: float,
    ) -> tuple[dict[str, torch.Tensor], dict]:
        """
        Compute gradients for a single batch without applying them.

        Returns:
            Tuple of (gradients_dict, metrics_dict)
        """
        current_batch_size = len(batch_indices)
        batch_start = batch_indices[0]
        batch_end = batch_indices[-1] + 1

        # Stack observations and actions for this batch
        obs_batch = self.observations[batch_start:batch_end]
        act_batch = self.actions[batch_start:batch_end]

        # Stack adaptive vectors
        a_batch = []
        for layer_idx in range(3):
            layer_a = torch.stack([
                self.a_train[layer_idx][i] for i in batch_indices
            ])
            a_batch.append(layer_a)

        # Initialize states
        state = self.model.init_state(current_batch_size, self.device)
        init_state_template = self.model.init_state(current_batch_size, self.device)

        # Accumulators
        batch_loss = torch.tensor(0.0, device=self.device)
        batch_recon = torch.tensor(0.0, device=self.device)
        batch_kl = torch.tensor(0.0, device=self.device)
        batch_prior_recon = torch.tensor(0.0, device=self.device)
        batch_inv_dyn = torch.tensor(0.0, device=self.device)
        batch_kl_layers = [torch.tensor(0.0, device=self.device) for _ in range(3)]
        batch_inv_dyn_correct = 0
        batch_inv_dyn_count = 0
        batch_term_correct = 0
        batch_term_count = 0
        batch_pos_count = 0

        for t in range(self.seq_length):
            d_prev_list = [d.clone() for d in state["d"]]
            a_t = [a_batch[l][:, t, :] for l in range(3)]
            actions_t = act_batch[:, t]

            results = self.model(state["d"], a_t, actions_t)
            targets = obs_batch[:, t]

            terminal_mask = targets >= 128
            position_mask = ~terminal_mask

            recon_loss = torch.tensor(0.0, device=self.device)

            if position_mask.any():
                pos_targets = targets[position_mask]
                pos_logits = results[0].x_logits[position_mask]
                pos_loss = F.cross_entropy(pos_logits, pos_targets, reduction='sum')
                recon_loss = recon_loss + pos_loss
                batch_pos_count += position_mask.sum().item()

            if terminal_mask.any():
                term_targets = (targets[terminal_mask] - 128).clamp(0, 2)
                term_logits = results[0].terminal_logits[terminal_mask]
                term_loss = F.cross_entropy(term_logits, term_targets, reduction='sum')
                recon_loss = recon_loss + term_loss * self.terminal_weight
                batch_term_count += terminal_mask.sum().item()
                pred_term = term_logits.argmax(dim=-1)
                batch_term_correct += (pred_term == term_targets).sum().item()

            kl_total = torch.tensor(0.0, device=self.device)
            for l, result in enumerate(results):
                kl_l = kl_divergence_gaussian(
                    result.mu_post, result.logvar_post,
                    result.mu_prior, result.logvar_prior
                ).sum()
                kl_total = kl_total + self.w_values[l] * kl_l
                batch_kl_layers[l] = batch_kl_layers[l] + kl_l

            inv_dyn_loss = torch.tensor(0.0, device=self.device)
            if self.inverse_dynamics is not None:
                d1_next = results[0].d_t
                action_logits = self.inverse_dynamics(d_prev_list[0], d1_next)
                inv_dyn_loss = F.cross_entropy(action_logits, actions_t, reduction='sum')
                batch_inv_dyn = batch_inv_dyn + inv_dyn_loss
                pred_action = action_logits.argmax(dim=-1)
                batch_inv_dyn_correct += (pred_action == actions_t).sum().item()
                batch_inv_dyn_count += current_batch_size

            prior_recon_loss = torch.tensor(0.0, device=self.device)
            if self.prior_recon_weight > 0:
                d3_prior, _, _ = self.model.layers[2].forward_prior(d_prev_list[2], actions_t)
                d2_prior, _, _ = self.model.layers[1].forward_prior(d_prev_list[1], actions_t, d3_prior)
                d1_prior, x_logits_prior, terminal_logits_prior = self.model.layers[0].forward_prior(
                    d_prev_list[0], actions_t, d2_prior
                )

                if position_mask.any():
                    pos_targets = targets[position_mask]
                    pos_prior_logits = x_logits_prior[position_mask]
                    prior_recon_loss = prior_recon_loss + F.cross_entropy(
                        pos_prior_logits, pos_targets, reduction='sum'
                    )

                if terminal_mask.any():
                    term_targets = (targets[terminal_mask] - 128).clamp(0, 2)
                    term_prior_logits = terminal_logits_prior[terminal_mask]
                    prior_recon_loss = prior_recon_loss + F.cross_entropy(
                        term_prior_logits, term_targets, reduction='sum'
                    ) * self.terminal_weight

                batch_prior_recon = batch_prior_recon + prior_recon_loss

            batch_loss = batch_loss + recon_loss + beta * kl_total
            batch_loss = batch_loss + self.inverse_dynamics_weight * inv_dyn_loss
            batch_loss = batch_loss + self.prior_recon_weight * prior_recon_loss
            batch_recon = batch_recon + recon_loss
            batch_kl = batch_kl + kl_total

            # Update state with terminal resets
            new_d = [r.d_t for r in results]
            if terminal_mask.any():
                for i in range(3):
                    new_d[i] = torch.where(
                        terminal_mask.unsqueeze(-1).expand_as(new_d[i]),
                        init_state_template["d"][i],
                        new_d[i]
                    )
            state = {"d": new_d}

        # Normalize
        num_timesteps = self.seq_length * current_batch_size
        batch_loss = batch_loss / num_timesteps

        # Compute gradients
        batch_loss.backward()

        # Extract gradients
        gradients = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                gradients[f"model.{name}"] = param.grad.clone()
        for name, param in self.a_train.named_parameters():
            if param.grad is not None:
                gradients[f"a_train.{name}"] = param.grad.clone()
        if self.inverse_dynamics is not None:
            for name, param in self.inverse_dynamics.named_parameters():
                if param.grad is not None:
                    gradients[f"inv_dyn.{name}"] = param.grad.clone()

        metrics = {
            "batch_loss": batch_loss.item(),
            "batch_recon": (batch_recon / num_timesteps).item(),
            "batch_kl": (batch_kl / num_timesteps).item(),
            "batch_prior_recon": (batch_prior_recon / num_timesteps).item(),
            "batch_kl_layers": [(k / num_timesteps).item() for k in batch_kl_layers],
            "batch_inv_dyn_correct": batch_inv_dyn_correct,
            "batch_inv_dyn_count": batch_inv_dyn_count,
            "batch_term_correct": batch_term_correct,
            "batch_term_count": batch_term_count,
            "batch_pos_count": batch_pos_count,
        }

        return gradients, metrics

    def train_epoch_parallel(self, num_workers: int = 4) -> dict:
        """
        Train for one epoch using parallel gradient accumulation.

        Splits batches across multiple threads, computes gradients in parallel,
        then accumulates and applies them in a single optimizer step per super-batch.

        NOTE: Due to Python's GIL, this may not provide speedup over train_epoch_batched()
        for CPU training. The batched method is recommended for most cases. This method
        may be useful for GPU training or as a foundation for multiprocessing.

        Args:
            num_workers: Number of parallel workers (threads)

        Returns:
            Metrics dict with total_loss, recon_loss, kl_loss, etc.
        """
        from concurrent.futures import ThreadPoolExecutor
        import copy

        self.model.train()
        if self.inverse_dynamics is not None:
            self.inverse_dynamics.train()

        beta = linear_beta_schedule(self.current_epoch, self.kl_warmup_epochs)

        # Create list of all batches
        all_batches = []
        for batch_start in range(0, self.num_sequences, self.batch_size):
            batch_end = min(batch_start + self.batch_size, self.num_sequences)
            all_batches.append(list(range(batch_start, batch_end)))

        # Accumulators
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        total_prior_recon = 0.0
        total_inv_dyn_correct = 0
        total_inv_dyn_count = 0
        total_term_correct = 0
        total_term_count = 0
        total_pos_count = 0
        kl_per_layer = [0.0, 0.0, 0.0]
        num_batches_processed = 0

        # Process batches in groups of num_workers
        for group_start in range(0, len(all_batches), num_workers):
            group_batches = all_batches[group_start:group_start + num_workers]

            # Accumulate gradients from parallel batch processing
            accumulated_grads = {}
            group_metrics = []

            # Zero gradients before accumulation
            self.optimizer.zero_grad()
            self.optimizer_a.zero_grad()

            def process_batch(batch_indices):
                """Worker function to compute gradients for one batch."""
                return self._compute_batch_gradients(batch_indices, beta)

            # Use ThreadPoolExecutor for parallel execution
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                # Submit all batches in this group
                futures = []
                for batch_indices in group_batches:
                    # Zero grads before each batch computation
                    self.model.zero_grad()
                    if self.inverse_dynamics is not None:
                        self.inverse_dynamics.zero_grad()
                    for layer_a in self.a_train:
                        for param in layer_a:
                            if param.grad is not None:
                                param.grad.zero_()

                    future = executor.submit(process_batch, batch_indices)
                    futures.append(future)

                # Collect results
                for future in futures:
                    grads, metrics = future.result()
                    group_metrics.append(metrics)

                    # Accumulate gradients
                    for name, grad in grads.items():
                        if name not in accumulated_grads:
                            accumulated_grads[name] = grad.clone()
                        else:
                            accumulated_grads[name] += grad

            # Average gradients over group size
            num_in_group = len(group_batches)
            for name in accumulated_grads:
                accumulated_grads[name] /= num_in_group

            # Apply accumulated gradients
            for name, param in self.model.named_parameters():
                key = f"model.{name}"
                if key in accumulated_grads:
                    param.grad = accumulated_grads[key]

            for name, param in self.a_train.named_parameters():
                key = f"a_train.{name}"
                if key in accumulated_grads:
                    param.grad = accumulated_grads[key]

            if self.inverse_dynamics is not None:
                for name, param in self.inverse_dynamics.named_parameters():
                    key = f"inv_dyn.{name}"
                    if key in accumulated_grads:
                        param.grad = accumulated_grads[key]

            # Clip and step
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(self.a_train.parameters(), 1.0)
            if self.inverse_dynamics is not None:
                torch.nn.utils.clip_grad_norm_(self.inverse_dynamics.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer_a.step()

            # Aggregate metrics from group
            for m in group_metrics:
                total_loss += m["batch_loss"]
                total_recon += m["batch_recon"]
                total_kl += m["batch_kl"]
                total_prior_recon += m["batch_prior_recon"]
                total_inv_dyn_correct += m["batch_inv_dyn_correct"]
                total_inv_dyn_count += m["batch_inv_dyn_count"]
                total_term_correct += m["batch_term_correct"]
                total_term_count += m["batch_term_count"]
                total_pos_count += m["batch_pos_count"]
                for l in range(3):
                    kl_per_layer[l] += m["batch_kl_layers"][l]
                num_batches_processed += 1

        # Average over all batches
        total_loss /= num_batches_processed
        total_recon /= num_batches_processed
        total_kl /= num_batches_processed
        total_prior_recon /= num_batches_processed
        kl_per_layer = [k / num_batches_processed for k in kl_per_layer]

        self.current_epoch += 1

        metrics = {
            "total_loss": total_loss,
            "recon_loss": total_recon,
            "kl_loss": total_kl,
            "kl_layer_0": kl_per_layer[0],
            "kl_layer_1": kl_per_layer[1],
            "kl_layer_2": kl_per_layer[2],
        }

        if total_pos_count > 0:
            metrics["pos_count"] = total_pos_count

        if total_term_count > 0:
            metrics["term_acc"] = total_term_correct / total_term_count
            metrics["term_count"] = total_term_count

        if self.inverse_dynamics is not None:
            metrics["inv_dyn_acc"] = total_inv_dyn_correct / max(total_inv_dyn_count, 1)

        if self.prior_recon_weight > 0:
            metrics["prior_recon_loss"] = total_prior_recon

        return metrics

    def train(
        self,
        num_epochs: int,
        patience: int = 50,
        min_improvement: float = 0.01,
        verbose: bool = False,
    ) -> dict:
        """
        Full training loop with early stopping.

        Args:
            num_epochs: Maximum epochs to train
            patience: Early stopping patience
            min_improvement: Minimum improvement threshold
            verbose: Print progress

        Returns:
            Final metrics dict
        """
        best_loss = float("inf")
        no_improve_count = 0
        metrics_history = []

        for epoch in range(num_epochs):
            metrics = self.train_epoch()
            metrics_history.append(metrics)

            if verbose and (epoch + 1) % 10 == 0:
                msg = (f"Epoch {epoch+1:4d}: loss={metrics['total_loss']:.4f}, "
                       f"recon={metrics['recon_loss']:.4f}, kl={metrics['kl_loss']:.4f}")
                # Add terminal head accuracy if present
                if "term_acc" in metrics:
                    msg += f", term_acc={metrics['term_acc']:.1%}"
                # Add inverse dynamics metrics if present
                if "inv_dyn_acc" in metrics:
                    msg += f", inv_dyn_acc={metrics['inv_dyn_acc']:.1%}"
                print(msg)

            if metrics["total_loss"] < best_loss - min_improvement:
                best_loss = metrics["total_loss"]
                no_improve_count = 0
            else:
                no_improve_count += 1

            if no_improve_count >= patience:
                if verbose:
                    print(f"Converged at epoch {epoch+1}")
                break

        result = {
            "final_loss": metrics_history[-1]["total_loss"],
            "final_recon_loss": metrics_history[-1]["recon_loss"],
            "converged": no_improve_count >= patience,
            "epochs_trained": len(metrics_history),
            "metrics_history": metrics_history,
        }

        # Add final inverse dynamics accuracy if present
        if "inv_dyn_acc" in metrics_history[-1]:
            result["final_inv_dyn_acc"] = metrics_history[-1]["inv_dyn_acc"]

        return result

    def _forward_prior_deterministic(
        self,
        layer_idx: int,
        d_prev: torch.Tensor,
        action: torch.Tensor,
        d_higher: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass using prior mean (deterministic, no sampling).

        This reduces variance in K-step rollouts by using the prior mean
        instead of sampling z from the prior distribution.

        Returns:
            d_t: Next deterministic state
            x_logits: Position logits (layer 0 only)
            terminal_logits: Terminal logits (layer 0 only)
        """
        layer = self.model.layers[layer_idx]

        # Get prior mean (no sampling)
        mu_prior, _ = layer.prior(d_prev)
        z_t = mu_prior  # Deterministic: use mean

        # MTRNN update
        d_t = layer.mtrnn(d_prev, z_t, action, d_higher=d_higher)

        # Decode if layer 0
        x_logits = None
        terminal_logits = None
        if layer.decoder is not None:
            x_logits = layer.decoder(d_t, z_t)
        if layer.terminal_decoder is not None:
            terminal_logits = layer.terminal_decoder(d_t, z_t)

        return d_t, x_logits, terminal_logits

    def compute_position_consistency_loss(
        self,
        obs_batch: torch.Tensor,
        act_batch: torch.Tensor,
        num_samples: int = 8,
    ) -> torch.Tensor:
        """
        Compute consistency loss for position predictions across cue states.

        This enforces that position predictions should be cue-invariant
        (cue doesn't change grid dynamics). For each position, we compare
        predictions with cue=0 vs cue=1 and penalize differences.

        Aligned with feedback.md:
        - Cue still affects latent state via filtering (point 1)
        - But position predictions should be invariant to cue (physical truth)

        Args:
            obs_batch: Observations [batch, seq_len]
            act_batch: Actions [batch, seq_len]
            num_samples: Number of position samples per batch

        Returns:
            consistency_loss: KL divergence between cue=0 and cue=1 position predictions
        """
        batch_size = obs_batch.shape[0]

        # Sample random positions from the batch (excluding terminals)
        flat_obs = obs_batch.flatten()
        position_mask = flat_obs < 128
        position_obs = flat_obs[position_mask]

        if len(position_obs) < num_samples:
            return torch.tensor(0.0, device=self.device)

        # Sample positions (extract base position without cue)
        sample_indices = torch.randperm(len(position_obs))[:num_samples]
        sampled_obs = position_obs[sample_indices]
        base_positions = sampled_obs % 64  # Remove cue bit

        # Create cue=0 and cue=1 versions
        obs_cue0 = base_positions  # 0-63
        obs_cue1 = base_positions + 64  # 64-127

        # Sample random actions for imagination
        actions = torch.randint(0, 4, (num_samples,), device=self.device)

        # Filter states for cue=0
        state_cue0 = self.model.init_state(num_samples, self.device)
        state_cue0 = self.model.filter_simple(state_cue0, obs_cue0)

        # Filter states for cue=1
        state_cue1 = self.model.init_state(num_samples, self.device)
        state_cue1 = self.model.filter_simple(state_cue1, obs_cue1)

        # Imagine one step for both cue conditions
        x_logits_cue0, _, _ = self.model.imagine(state_cue0, actions, horizon=1, deterministic=True)
        x_logits_cue1, _, _ = self.model.imagine(state_cue1, actions, horizon=1, deterministic=True)

        # Compute position probabilities
        pos_probs_cue0 = F.softmax(x_logits_cue0, dim=-1)
        pos_probs_cue1 = F.softmax(x_logits_cue1, dim=-1)

        # Symmetric KL divergence (Jensen-Shannon style)
        kl_01 = F.kl_div(
            pos_probs_cue0.log(),
            pos_probs_cue1,
            reduction='batchmean'
        )
        kl_10 = F.kl_div(
            pos_probs_cue1.log(),
            pos_probs_cue0,
            reduction='batchmean'
        )

        consistency_loss = (kl_01 + kl_10) / 2

        return consistency_loss

    def compute_kstep_prior_loss(
        self,
        obs_batch: torch.Tensor,
        act_batch: torch.Tensor,
        k: int,
        start_t: int,
        gamma: float = 0.9,
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute K-step prior rollout loss starting from filtered state.

        This is the key method for addressing exposure bias. It:
        1. Starts from a filtered state (same as agent uses at runtime)
        2. Unrolls K steps using only forward_prior (deterministic z)
        3. Each step uses the prior-derived d as input (not posterior d)
        4. Computes loss at each step with geometric discount

        Args:
            obs_batch: Observations [batch, seq_len]
            act_batch: Actions [batch, seq_len]
            k: Number of rollout steps
            start_t: Starting timestep for rollout
            gamma: Geometric discount factor (default 0.9)

        Returns:
            total_loss: Sum of discounted losses over K steps
            metrics: Dict with step_losses, step_accuracies
        """
        batch_size = obs_batch.shape[0]
        seq_len = obs_batch.shape[1]

        # Ensure we have enough steps for K-step rollout
        if start_t + k > seq_len:
            k = seq_len - start_t

        # Step 1: Initialize state and filter with observation at start_t
        state = self.model.init_state(batch_size, self.device)
        obs_at_start = obs_batch[:, start_t]
        state = self.model.filter_simple(state, obs_at_start)

        # Get d states from filtered state
        d_list = [d.clone() for d in state["d"]]

        # Step 2: Unroll K steps using prior (deterministic z)
        total_loss = torch.tensor(0.0, device=self.device)
        step_losses = []
        step_accuracies = []

        for step in range(k):
            t = start_t + step + 1  # Target timestep
            if t >= seq_len:
                break

            # Get action for this step
            action_t = act_batch[:, start_t + step]

            # Forward prior through all layers (deterministic z)
            d3_new, _, _ = self._forward_prior_deterministic(2, d_list[2], action_t, None)
            d2_new, _, _ = self._forward_prior_deterministic(1, d_list[1], action_t, d3_new)
            d1_new, x_logits, terminal_logits = self._forward_prior_deterministic(
                0, d_list[0], action_t, d2_new
            )

            # Get target observation
            target = obs_batch[:, t]

            # Compute loss (two-head architecture)
            terminal_mask = target >= 128
            position_mask = ~terminal_mask
            step_loss = torch.tensor(0.0, device=self.device)
            correct = 0
            total = batch_size

            # Position loss
            if position_mask.any():
                pos_targets = target[position_mask]
                pos_logits = x_logits[position_mask]
                pos_loss = F.cross_entropy(pos_logits, pos_targets, reduction='sum')
                step_loss = step_loss + pos_loss
                # Accuracy
                pred_pos = pos_logits.argmax(dim=-1)
                correct += (pred_pos == pos_targets).sum().item()

            # Terminal loss
            if terminal_mask.any():
                term_targets = (target[terminal_mask] - 128).clamp(0, 2)
                term_logits = terminal_logits[terminal_mask]
                term_loss = F.cross_entropy(term_logits, term_targets, reduction='sum')
                step_loss = step_loss + term_loss * self.terminal_weight
                # Accuracy
                pred_term = term_logits.argmax(dim=-1)
                correct += (pred_term == term_targets).sum().item()

            # Normalize by batch size
            step_loss = step_loss / batch_size

            # Apply geometric discount
            discount = gamma ** step
            total_loss = total_loss + discount * step_loss

            step_losses.append(step_loss.item())
            step_accuracies.append(correct / total)

            # Update d_list for next step (use prior-derived states)
            d_list = [d1_new, d2_new, d3_new]

        metrics = {
            "step_losses": step_losses,
            "step_accuracies": step_accuracies,
            "k": len(step_losses),
        }

        return total_loss, metrics

    def train_epoch_kstep(
        self,
        k: int = 3,
        kstep_weight: float = 0.3,
        gamma: float = 0.9,
        kstep_frequency: float = 0.5,
        consistency_weight: float = 0.0,
        consistency_frequency: float = 0.5,
    ) -> dict:
        """
        Train for one epoch with K-step prior rollout loss and consistency loss.

        Combines standard batched training with K-step rollout loss to
        address exposure bias. The K-step loss teaches the model to
        handle imagination rollouts by training on them.

        Additionally, consistency loss enforces cue-invariant position predictions
        (aligned with feedback.md: cue affects terminal predictions, not position).

        Args:
            k: Number of rollout steps (default 3)
            kstep_weight: Weight for K-step loss relative to recon (default 0.3)
            gamma: Geometric discount for K-step losses (default 0.9)
            kstep_frequency: Fraction of batches to apply K-step loss (default 0.5)
            consistency_weight: Weight for position consistency loss (default 0.0)
            consistency_frequency: Fraction of batches to apply consistency loss (default 0.5)

        Returns:
            Metrics dict with total_loss, recon_loss, kl_loss, kstep_loss, consistency_loss, etc.
        """
        self.model.train()
        if self.inverse_dynamics is not None:
            self.inverse_dynamics.train()

        # KL annealing factor
        beta = linear_beta_schedule(self.current_epoch, self.kl_warmup_epochs)

        # Accumulators
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        total_kstep = 0.0
        total_consistency = 0.0
        total_term_correct = 0
        total_term_count = 0
        total_pos_count = 0
        kl_per_layer = [0.0, 0.0, 0.0]
        num_batches = 0
        kstep_batches = 0

        # Process sequences in batches
        for batch_start in range(0, self.num_sequences, self.batch_size):
            batch_end = min(batch_start + self.batch_size, self.num_sequences)
            batch_indices = list(range(batch_start, batch_end))
            current_batch_size = len(batch_indices)

            obs_batch = self.observations[batch_start:batch_end]
            act_batch = self.actions[batch_start:batch_end]

            # Stack adaptive vectors
            a_batch = []
            for layer_idx in range(3):
                layer_a = torch.stack([
                    self.a_train[layer_idx][i] for i in batch_indices
                ])
                a_batch.append(layer_a)

            self.optimizer.zero_grad()
            self.optimizer_a.zero_grad()

            # Initialize states
            state = self.model.init_state(current_batch_size, self.device)
            init_state_template = self.model.init_state(current_batch_size, self.device)

            # Standard batched loss computation
            batch_loss = torch.tensor(0.0, device=self.device)
            batch_recon = torch.tensor(0.0, device=self.device)
            batch_kl = torch.tensor(0.0, device=self.device)
            batch_kl_layers = [torch.tensor(0.0, device=self.device) for _ in range(3)]
            batch_term_correct = 0
            batch_term_count = 0
            batch_pos_count = 0

            for t in range(self.seq_length):
                a_t = [a_batch[l][:, t, :] for l in range(3)]
                actions_t = act_batch[:, t]

                results = self.model(state["d"], a_t, actions_t)
                targets = obs_batch[:, t]

                terminal_mask = targets >= 128
                position_mask = ~terminal_mask

                recon_loss = torch.tensor(0.0, device=self.device)

                if position_mask.any():
                    pos_targets = targets[position_mask]
                    pos_logits = results[0].x_logits[position_mask]
                    pos_loss = F.cross_entropy(pos_logits, pos_targets, reduction='sum')
                    recon_loss = recon_loss + pos_loss
                    batch_pos_count += position_mask.sum().item()

                if terminal_mask.any():
                    term_targets = (targets[terminal_mask] - 128).clamp(0, 2)
                    term_logits = results[0].terminal_logits[terminal_mask]
                    term_loss = F.cross_entropy(term_logits, term_targets, reduction='sum')
                    recon_loss = recon_loss + term_loss * self.terminal_weight
                    batch_term_count += terminal_mask.sum().item()
                    pred_term = term_logits.argmax(dim=-1)
                    batch_term_correct += (pred_term == term_targets).sum().item()

                kl_total = torch.tensor(0.0, device=self.device)
                for l, result in enumerate(results):
                    kl_l = kl_divergence_gaussian(
                        result.mu_post, result.logvar_post,
                        result.mu_prior, result.logvar_prior
                    ).sum()
                    kl_total = kl_total + self.w_values[l] * kl_l
                    batch_kl_layers[l] = batch_kl_layers[l] + kl_l

                batch_loss = batch_loss + recon_loss + beta * kl_total
                batch_recon = batch_recon + recon_loss
                batch_kl = batch_kl + kl_total

                # Update state with terminal resets
                new_d = [r.d_t for r in results]
                if terminal_mask.any():
                    for i in range(3):
                        new_d[i] = torch.where(
                            terminal_mask.unsqueeze(-1).expand_as(new_d[i]),
                            init_state_template["d"][i],
                            new_d[i]
                        )
                state = {"d": new_d}

            # Normalize by timesteps
            num_timesteps = self.seq_length * current_batch_size
            batch_loss = batch_loss / num_timesteps
            batch_recon = batch_recon / num_timesteps
            batch_kl = batch_kl / num_timesteps
            batch_kl_layers = [kl / num_timesteps for kl in batch_kl_layers]

            # Add K-step loss for subset of batches
            kstep_loss = torch.tensor(0.0, device=self.device)
            if torch.rand(1).item() < kstep_frequency:
                # Random starting point (ensure room for K steps)
                max_start = self.seq_length - k - 1
                if max_start > 0:
                    start_t = torch.randint(0, max_start, (1,)).item()
                    kstep_loss, _ = self.compute_kstep_prior_loss(
                        obs_batch, act_batch, k=k, start_t=start_t, gamma=gamma
                    )
                    batch_loss = batch_loss + kstep_weight * kstep_loss
                    kstep_batches += 1
                    total_kstep += kstep_loss.item()

            # Add position consistency loss for subset of batches
            consistency_loss = torch.tensor(0.0, device=self.device)
            if consistency_weight > 0 and torch.rand(1).item() < consistency_frequency:
                consistency_loss = self.compute_position_consistency_loss(
                    obs_batch, act_batch, num_samples=8
                )
                batch_loss = batch_loss + consistency_weight * consistency_loss
                total_consistency += consistency_loss.item()

            # Backward and step
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(self.a_train.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer_a.step()

            # Accumulate totals
            total_loss += batch_loss.item()
            total_recon += batch_recon.item()
            total_kl += batch_kl.item()
            total_term_correct += batch_term_correct
            total_term_count += batch_term_count
            total_pos_count += batch_pos_count
            for l in range(3):
                kl_per_layer[l] += batch_kl_layers[l].item()
            num_batches += 1

        # Average over batches
        total_loss /= num_batches
        total_recon /= num_batches
        total_kl /= num_batches
        total_kstep /= max(kstep_batches, 1)
        total_consistency /= num_batches  # Average over all batches (0 if not applied)
        kl_per_layer = [kl / num_batches for kl in kl_per_layer]

        self.current_epoch += 1

        metrics = {
            "total_loss": total_loss,
            "recon_loss": total_recon,
            "kl_loss": total_kl,
            "kstep_loss": total_kstep,
            "consistency_loss": total_consistency,
            "kl_layer_0": kl_per_layer[0],
            "kl_layer_1": kl_per_layer[1],
            "kl_layer_2": kl_per_layer[2],
        }

        if total_pos_count > 0:
            metrics["pos_count"] = total_pos_count

        if total_term_count > 0:
            metrics["term_acc"] = total_term_correct / total_term_count
            metrics["term_count"] = total_term_count

        return metrics

    def measure_kstep_accuracy(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        k_values: list[int] = [1, 3, 5],
    ) -> dict:
        """
        Measure K-step prediction accuracy for a single sequence.

        For each K value, starts from filtered state at multiple points
        and measures how accurately the model predicts K steps ahead.

        Args:
            obs_seq: Single observation sequence [seq_len]
            act_seq: Single action sequence [seq_len]
            k_values: List of K values to measure

        Returns:
            Dict with k{K}_acc for each K value
        """
        self.model.eval()
        seq_len = obs_seq.shape[0]
        obs_seq = obs_seq.to(self.device)
        act_seq = act_seq.to(self.device)

        results = {}

        with torch.no_grad():
            for k in k_values:
                correct = 0
                total = 0

                # Sample multiple starting points
                num_samples = min(10, seq_len - k - 1)
                if num_samples <= 0:
                    results[f"k{k}_acc"] = 0.0
                    continue

                for _ in range(num_samples):
                    start_t = torch.randint(0, seq_len - k - 1, (1,)).item()

                    # Filter at start
                    state = self.model.init_state(1, self.device)
                    state = self.model.filter_simple(state, obs_seq[start_t:start_t+1])
                    d_list = [d.clone() for d in state["d"]]

                    # Rollout K steps
                    for step in range(k):
                        t = start_t + step
                        action_t = act_seq[t:t+1]

                        d3_new, _, _ = self._forward_prior_deterministic(2, d_list[2], action_t, None)
                        d2_new, _, _ = self._forward_prior_deterministic(1, d_list[1], action_t, d3_new)
                        d1_new, x_logits, terminal_logits = self._forward_prior_deterministic(
                            0, d_list[0], action_t, d2_new
                        )
                        d_list = [d1_new, d2_new, d3_new]

                    # Check prediction at step K
                    target = obs_seq[start_t + k].item()

                    if target >= 128:
                        # Terminal
                        pred = terminal_logits.argmax(dim=-1).item()
                        if pred == (target - 128):
                            correct += 1
                    else:
                        # Position
                        pred = x_logits.argmax(dim=-1).item()
                        if pred == target:
                            correct += 1
                    total += 1

                results[f"k{k}_acc"] = correct / max(total, 1)

        self.model.train()
        return results

    def generate_diagnostic_report(self, num_sequences: int = 10) -> dict:
        """
        Generate diagnostic report with K-step accuracies and reach rate.

        Args:
            num_sequences: Number of sequences to evaluate

        Returns:
            Dict with k1_acc, k3_acc, k5_acc, reach_rate
        """
        self.model.eval()

        # Measure K-step accuracy on multiple sequences
        k1_accs, k3_accs, k5_accs = [], [], []

        num_to_eval = min(num_sequences, self.num_sequences)
        for i in range(num_to_eval):
            obs_seq = self.observations[i]
            act_seq = self.actions[i]
            accs = self.measure_kstep_accuracy(obs_seq, act_seq, k_values=[1, 3, 5])
            k1_accs.append(accs["k1_acc"])
            k3_accs.append(accs["k3_acc"])
            k5_accs.append(accs["k5_acc"])

        # Simple reach rate estimate using greedy rollout
        # (This is a simplified version - full reach rate requires environment)
        reach_rate = 0.0  # Placeholder - would need env integration

        report = {
            "k1_acc": sum(k1_accs) / len(k1_accs) if k1_accs else 0.0,
            "k3_acc": sum(k3_accs) / len(k3_accs) if k3_accs else 0.0,
            "k5_acc": sum(k5_accs) / len(k5_accs) if k5_accs else 0.0,
            "reach_rate": reach_rate,
        }

        self.model.train()
        return report

    def compute_cross_episode_kstep_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        episode_boundaries: torch.Tensor,
        k: int,
        start_t: int,
        gamma: float = 0.9,
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute K-step prior rollout loss that SPANS episode boundaries.

        From answers.md section 3D:
        - Start from a filtered state (including cue)
        - Roll forward K steps THROUGH terminal transitions and partial resets
        - At episode boundaries: reset d1/d2, keep d3 (context persistence)
        - Penalize prediction error at future terminals

        This is critical for emergent cue→d3 learning because the model must
        pay for not tracking regime across episode boundaries.

        Args:
            obs_seq: Single observation sequence [seq_len]
            act_seq: Single action sequence [seq_len]
            episode_boundaries: Bool tensor [seq_len] marking episode ends
            k: Number of rollout steps
            start_t: Starting timestep
            gamma: Geometric discount factor

        Returns:
            total_loss: Sum of discounted losses over K steps
            metrics: Dict with step_losses, step_accuracies, boundaries_crossed
        """
        seq_len = obs_seq.shape[0]

        if start_t + k > seq_len:
            k = seq_len - start_t

        # Initialize and filter at start
        state = self.model.init_state(1, self.device)
        obs_at_start = obs_seq[start_t:start_t+1].to(self.device)
        state = self.model.filter_simple(state, obs_at_start)
        d_list = [d.clone() for d in state["d"]]

        total_loss = torch.tensor(0.0, device=self.device)
        step_losses = []
        step_accuracies = []
        boundaries_crossed = 0

        for step in range(k):
            t = start_t + step
            t_next = t + 1
            if t_next >= seq_len:
                break

            action_t = act_seq[t:t+1].to(self.device)
            is_boundary = episode_boundaries[t].item() if t < len(episode_boundaries) else False

            # At episode boundary: partial reset (d1/d2 reset, d3 persists)
            if is_boundary and step > 0:
                init_state = self.model.init_state(1, self.device)
                d_list[0] = init_state["d"][0].clone()
                d_list[1] = init_state["d"][1].clone()
                # d_list[2] (d3) preserved - KEY for context learning
                boundaries_crossed += 1

                # Apply cue update to d3 from next observation (if it has cue info)
                next_obs_val = obs_seq[t_next].item()
                if next_obs_val < 128 and hasattr(self.model, 'filter_with_cue'):
                    cue_present = next_obs_val >= 64
                    state_with_cue = self.model.filter_with_cue({"d": d_list}, cue_present)
                    d_list = [d.clone() for d in state_with_cue["d"]]

            # Forward prior through all layers
            d3_new, _, _ = self._forward_prior_deterministic(2, d_list[2], action_t, None)
            d2_new, _, _ = self._forward_prior_deterministic(1, d_list[1], action_t, d3_new)
            d1_new, x_logits, terminal_logits = self._forward_prior_deterministic(
                0, d_list[0], action_t, d2_new
            )

            # Get target
            target = obs_seq[t_next:t_next+1].to(self.device)
            target_val = target.item()

            # Compute loss
            terminal_mask = target_val >= 128
            step_loss = torch.tensor(0.0, device=self.device)
            correct = 0

            if terminal_mask:
                term_target = (target - 128).clamp(0, 2)
                step_loss = F.cross_entropy(terminal_logits, term_target)
                pred = terminal_logits.argmax(dim=-1)
                correct = (pred == term_target).sum().item()
            else:
                step_loss = F.cross_entropy(x_logits, target)
                pred = x_logits.argmax(dim=-1)
                correct = (pred == target).sum().item()

            # Apply geometric discount
            discount = gamma ** step
            total_loss = total_loss + discount * step_loss

            step_losses.append(step_loss.item())
            step_accuracies.append(correct)

            # Update d_list
            d_list = [d1_new, d2_new, d3_new]

        metrics = {
            "step_losses": step_losses,
            "step_accuracies": step_accuracies,
            "boundaries_crossed": boundaries_crossed,
            "k": len(step_losses),
        }

        return total_loss, metrics

    def train_epoch_cross_episode(
        self,
        episode_boundaries: torch.Tensor,
        k: int = 5,
        kstep_weight: float = 0.3,
        gamma: float = 0.9,
        kstep_frequency: float = 0.3,
        consistency_weight: float = 0.1,
    ) -> dict:
        """
        Train for one epoch with cross-episode K-step losses.

        From answers.md section 3D: K-step losses that span episode boundaries
        are critical for emergent context learning. The model must pay for not
        tracking regime, which forces d3 to encode context that persists.

        Args:
            episode_boundaries: Bool tensor [num_seq, seq_len] marking episode ends
            k: Number of rollout steps (default 5 to span boundaries)
            kstep_weight: Weight for K-step loss
            gamma: Geometric discount
            kstep_frequency: Fraction of sequences to apply K-step loss
            consistency_weight: Weight for position consistency loss

        Returns:
            Metrics dict
        """
        self.model.train()

        beta = linear_beta_schedule(self.current_epoch, self.kl_warmup_epochs)
        episode_boundaries = episode_boundaries.to(self.device)

        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        total_kstep = 0.0
        total_consistency = 0.0
        total_boundaries_crossed = 0
        kl_per_layer = [0.0, 0.0, 0.0]
        num_batches = 0
        kstep_batches = 0

        for seq_idx in range(self.num_sequences):
            obs_seq = self.observations[seq_idx]
            act_seq = self.actions[seq_idx]
            boundary_seq = episode_boundaries[seq_idx]

            # Get adaptive vectors
            a_seq = [self.a_train[l][seq_idx] for l in range(3)]

            self.optimizer.zero_grad()
            self.optimizer_a.zero_grad()

            # Initialize state
            state = self.model.init_state(1, self.device)
            init_state_template = self.model.init_state(1, self.device)

            seq_loss = torch.tensor(0.0, device=self.device)
            seq_recon = torch.tensor(0.0, device=self.device)
            seq_kl = torch.tensor(0.0, device=self.device)
            seq_kl_layers = [torch.tensor(0.0, device=self.device) for _ in range(3)]

            for t in range(self.seq_length):
                a_t = [a_seq[l][t:t+1] for l in range(3)]
                action = act_seq[t:t+1]

                results = self.model(state["d"], a_t, action)
                target = obs_seq[t:t+1]
                target_val = target.item()
                is_terminal = target_val >= 128
                is_boundary = boundary_seq[t].item()

                # Reconstruction loss
                if is_terminal:
                    term_target = (target - 128).clamp(0, 2)
                    recon = F.cross_entropy(results[0].terminal_logits, term_target)
                    recon = recon * self.terminal_weight
                else:
                    recon = F.cross_entropy(results[0].x_logits, target)

                # Per-layer KL
                kl_total = torch.tensor(0.0, device=self.device)
                for l, result in enumerate(results):
                    kl_l = kl_divergence_gaussian(
                        result.mu_post, result.logvar_post,
                        result.mu_prior, result.logvar_prior
                    ).mean()
                    kl_total = kl_total + self.w_values[l] * kl_l
                    seq_kl_layers[l] = seq_kl_layers[l] + kl_l

                seq_loss = seq_loss + recon + beta * kl_total
                seq_recon = seq_recon + recon
                seq_kl = seq_kl + kl_total

                # Update state
                if is_boundary:
                    # Partial reset: d1/d2 reset, d3 persists
                    new_d = [r.d_t for r in results]
                    state = {"d": [
                        init_state_template["d"][0].clone(),
                        init_state_template["d"][1].clone(),
                        new_d[2],  # d3 persists!
                    ]}
                else:
                    state = {"d": [r.d_t for r in results]}

            # Normalize
            seq_loss = seq_loss / self.seq_length
            seq_recon = seq_recon / self.seq_length
            seq_kl = seq_kl / self.seq_length
            seq_kl_layers = [kl / self.seq_length for kl in seq_kl_layers]

            # Cross-episode K-step loss (randomly sample start points)
            kstep_loss = torch.tensor(0.0, device=self.device)
            boundaries_crossed = 0
            if torch.rand(1).item() < kstep_frequency:
                # Find good start points near boundaries
                boundary_indices = (boundary_seq == True).nonzero(as_tuple=True)[0]
                if len(boundary_indices) > 0:
                    # Start 2 steps before a boundary to span it
                    for bidx in boundary_indices[:3]:  # Max 3 boundary crossings
                        start_t = max(0, bidx.item() - 2)
                        if start_t + k < self.seq_length:
                            kstep_l, metrics = self.compute_cross_episode_kstep_loss(
                                obs_seq, act_seq, boundary_seq, k=k, start_t=start_t, gamma=gamma
                            )
                            kstep_loss = kstep_loss + kstep_l
                            boundaries_crossed += metrics["boundaries_crossed"]

                seq_loss = seq_loss + kstep_weight * kstep_loss
                total_kstep += kstep_loss.item()
                total_boundaries_crossed += boundaries_crossed
                kstep_batches += 1

            # Position consistency loss
            if consistency_weight > 0:
                consistency_loss = self.compute_position_consistency_loss(
                    self.observations[seq_idx:seq_idx+1],
                    self.actions[seq_idx:seq_idx+1],
                    num_samples=8,
                )
                seq_loss = seq_loss + consistency_weight * consistency_loss
                total_consistency += consistency_loss.item()

            # Backward and step
            seq_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(self.a_train.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer_a.step()

            total_loss += seq_loss.item()
            total_recon += seq_recon.item()
            total_kl += seq_kl.item()
            for l in range(3):
                kl_per_layer[l] += seq_kl_layers[l].item()
            num_batches += 1

        # Average
        total_loss /= num_batches
        total_recon /= num_batches
        total_kl /= num_batches
        total_kstep /= max(kstep_batches, 1)
        total_consistency /= num_batches
        kl_per_layer = [kl / num_batches for kl in kl_per_layer]

        self.current_epoch += 1

        return {
            "total_loss": total_loss,
            "recon_loss": total_recon,
            "kl_loss": total_kl,
            "kstep_loss": total_kstep,
            "consistency_loss": total_consistency,
            "boundaries_crossed": total_boundaries_crossed,
            "kl_layer_0": kl_per_layer[0],
            "kl_layer_1": kl_per_layer[1],
            "kl_layer_2": kl_per_layer[2],
        }
