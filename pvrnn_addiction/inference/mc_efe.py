"""Batched Monte Carlo Expected Free Energy computation.

Uses the HierarchicalPVRNN's imagine() method to compute EFE for all actions
in a single batched forward pass.

Supports two modes:
1. Sparse outcomes: {none, R1, R2} - simple but requires longer horizon
2. Dense positions: 64-cell distribution with distance-based preferences (recommended)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.hierarchical_pvrnn import HierarchicalPVRNN
from ..constructs.module import ConstructModule


def compute_cell_preferences(
    grid_size: int = 8,
    r1_pos: tuple[int, int] = (3, 4),
    r2_pos: tuple[int, int] = (6, 7),
    c_r1: float = 1.0,
    c_r2: float = 5.0,
    alpha: float = 0.3,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Compute soft preference distribution over grid cells based on distance to rewards.

    Uses the formula:
        logit(i) = log(exp(C_R1 - α*d1(i)) + exp(C_R2 - α*d2(i)) + ε)
        p_pref(cell) = softmax(logit)

    This creates a gradient toward rewards, enabling goal-directed behavior
    even with horizon=1.

    Args:
        grid_size: Size of grid (default 8)
        r1_pos: (row, col) position of R1 reward
        r2_pos: (row, col) position of R2 reward
        c_r1: Preference value for R1 (natural reward)
        c_r2: Preference value for R2 (drug reward)
        alpha: Distance decay parameter (higher = steeper gradient)
        device: Torch device

    Returns:
        p_pref: Preference distribution over cells [num_cells]
    """
    if device is None:
        device = torch.device("cpu")

    num_cells = grid_size * grid_size
    logits = torch.zeros(num_cells, device=device)

    for cell_idx in range(num_cells):
        row = cell_idx // grid_size
        col = cell_idx % grid_size

        # Manhattan distances to rewards
        d1 = abs(row - r1_pos[0]) + abs(col - r1_pos[1])
        d2 = abs(row - r2_pos[0]) + abs(col - r2_pos[1])

        # Log-sum-exp of distance-decayed preferences
        term1 = c_r1 - alpha * d1
        term2 = c_r2 - alpha * d2

        # logit = log(exp(term1) + exp(term2) + eps)
        max_term = max(term1, term2)
        logits[cell_idx] = max_term + torch.log(
            torch.exp(torch.tensor(term1 - max_term, device=device)) +
            torch.exp(torch.tensor(term2 - max_term, device=device)) +
            torch.tensor(1e-10, device=device)
        )

    # Softmax to get preference distribution
    p_pref = F.softmax(logits, dim=0)

    return p_pref


class OutcomeClassifier(nn.Module):
    """
    Rule-based outcome classifier for GridWorld.

    Maps observation logits to outcome distribution [none, R1, R2].
    Uses known cell indices for reward locations.

    Args:
        grid_size: Size of grid (default 8)
        r1_cell: Cell index for R1 reward (default 28 = (3,4))
        r2_cell: Cell index for R2 reward (default 55 = (6,7))
    """

    def __init__(
        self,
        grid_size: int = 8,
        r1_cell: int = 28,
        r2_cell: int = 55,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.r1_cell = r1_cell
        self.r2_cell = r2_cell

    def forward(self, obs_logits: torch.Tensor) -> torch.Tensor:
        """
        Classify observation logits to outcome distribution.

        Args:
            obs_logits: Observation logits [batch, num_cells]

        Returns:
            outcome_dist: Distribution over [none, R1, R2] with shape [batch, 3]
        """
        # Convert logits to probabilities
        obs_probs = F.softmax(obs_logits, dim=-1)

        # Extract probabilities for reward cells
        p_r1 = obs_probs[:, self.r1_cell]  # [batch]
        p_r2 = obs_probs[:, self.r2_cell]  # [batch]

        # Probability of "none" is 1 - p_r1 - p_r2 (clamped for stability)
        p_none = torch.clamp(1.0 - p_r1 - p_r2, min=0.0)

        # Stack into outcome distribution
        outcome_dist = torch.stack([p_none, p_r1, p_r2], dim=-1)

        # Renormalize for numerical stability
        outcome_dist = outcome_dist / outcome_dist.sum(dim=-1, keepdim=True).clamp(min=1e-10)

        return outcome_dist


class BatchedMonteCarloEFE:
    """
    Batched Monte Carlo EFE computation using HierarchicalPVRNN imagination.

    Computes Expected Free Energy for all actions in a single batched forward pass:
    - Expands state to (num_actions × num_samples) batch
    - Uses model.imagine() for batched rollout
    - Computes outcome distribution via rule-based classifier
    - Computes risk (KL to preferences) and ambiguity (entropy)

    Extensions:
    - λ_cue modulation: When cue is present and λ_cue > 1.0, amplifies drug-related
      risk component, modeling cue-triggered wanting.
    - Punishment support: Can apply punishment to effective drug preference.
    - Debug logging: Track EFE component magnitudes for scale sanity checks.

    Args:
        model: HierarchicalPVRNN model
        constructs: ConstructModule with preferences
        num_samples: Number of MC samples per action
        num_actions: Number of discrete actions
        horizon: Planning horizon (default 1)
        eps: Numerical stability constant
        debug: Enable debug logging for EFE components
    """

    # Outcome indices for λ_cue modulation
    OUTCOME_NONE = 0
    OUTCOME_R1 = 1  # Natural reward
    OUTCOME_R2 = 2  # Drug reward

    def __init__(
        self,
        model: HierarchicalPVRNN,
        constructs: ConstructModule,
        num_samples: int = 8,
        num_actions: int = 4,
        horizon: int = 1,
        eps: float = 1e-10,
        debug: bool = False,
    ):
        self.model = model
        self.constructs = constructs
        self.num_samples = num_samples
        self.num_actions = num_actions
        self.horizon = horizon
        self.eps = eps
        self.debug = debug

        self.batch_size = num_actions * num_samples

        # Create outcome classifier
        self.classifier = OutcomeClassifier()

        # Cue and punishment state (for PIT/reinstatement assays)
        self.cue_present = False
        self.punishment_value = 0.0  # Added to C_drug when active

        # Debug logging: track EFE component magnitudes
        self._debug_log: list[dict] = []
        self._debug_max_entries = 1000  # Limit memory usage

        # Cache preference tensor
        self._update_preferences()

    def get_debug_log(self) -> list[dict]:
        """Get debug log entries for scale sanity checking."""
        return self._debug_log.copy()

    def clear_debug_log(self) -> None:
        """Clear debug log entries."""
        self._debug_log = []

    def get_debug_summary(self) -> dict:
        """Get summary statistics from debug log.

        Returns dict with:
        - base_kl: mean, std, min, max
        - lambda_cue_term: mean, std, min, max (when cue was present)
        - amplified_risk: mean, std, min, max
        - efe: mean, std, min, max
        """
        if not self._debug_log:
            return {}

        import numpy as np

        def stats(values):
            if not values:
                return {"mean": 0, "std": 0, "min": 0, "max": 0}
            return {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }

        base_kls = [e["base_kl_mean"] for e in self._debug_log if "base_kl_mean" in e]
        lambda_terms = [e["lambda_cue_term_mean"] for e in self._debug_log
                        if "lambda_cue_term_mean" in e and e.get("cue_present")]
        amp_risks = [e["amplified_risk_mean"] for e in self._debug_log
                     if "amplified_risk_mean" in e]
        efes = [e["efe_mean"] for e in self._debug_log if "efe_mean" in e]

        return {
            "n_entries": len(self._debug_log),
            "base_kl": stats(base_kls),
            "lambda_cue_term": stats(lambda_terms),
            "amplified_risk": stats(amp_risks),
            "efe": stats(efes),
        }

    def _update_preferences(self):
        """Update cached preference tensor from constructs."""
        device = next(self.model.parameters()).device
        # Outcomes: [none, R1 (natural), R2 (drug)]
        self.C = self.constructs.get_preference_tensor(
            outcomes=["none", "R1", "R2"],
            normalize=True,
            device=device,
        )

    def set_cue_present(self, present: bool) -> None:
        """Set whether drug-associated cue is present (for PIT/Reinstatement assay)."""
        self.cue_present = present

    def set_punishment(self, value: float) -> None:
        """Set punishment value to apply to drug preference (for punishment assay).

        Args:
            value: Punishment value (typically negative, e.g., -2.0)
        """
        self.punishment_value = value

    def get_effective_preferences(self) -> torch.Tensor:
        """Get preferences with punishment applied if active.

        Returns:
            C tensor with potentially modified drug preference
        """
        if self.punishment_value == 0.0:
            return self.C

        device = self.C.device
        # Outcomes: [none, R1, R2] - R2 is drug
        effective_drug = self.constructs.C.drug + self.punishment_value

        # Build effective preference tensor
        C_effective = torch.tensor(
            [0.0, self.constructs.C.natural, effective_drug],
            device=device,
        )
        # Normalize
        C_effective = F.softmax(C_effective, dim=0)
        return C_effective

    def compute_efe(self, state: dict) -> torch.Tensor:
        """
        Compute EFE for all actions.

        Args:
            state: Current state dict with "d" key containing [d1, d2, d3]

        Returns:
            efe_per_action: EFE for each action [num_actions]
        """
        efe, _, _ = self.compute_efe_components(state)
        return efe

    def compute_efe_components(
        self, state: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute EFE and its components (risk, ambiguity) for all actions.

        Args:
            state: Current state dict

        Returns:
            efe: EFE per action [num_actions]
            risk: Risk per action [num_actions]
            ambiguity: Ambiguity per action [num_actions]
        """
        device = next(self.model.parameters()).device

        # Expand state for batched computation
        # state["d"] is list of [1, d_dim] tensors
        expanded_state = {
            "d": [d.expand(self.batch_size, -1).clone() for d in state["d"]]
        }

        # Create action tensor: [0,0,...,0, 1,1,...,1, 2,2,...,2, 3,3,...,3]
        actions = torch.arange(self.num_actions, device=device).repeat_interleave(
            self.num_samples
        )

        # Batched imagination
        with torch.no_grad():
            obs_logits = self.model.imagine(expanded_state, actions, horizon=self.horizon)

        # Classify to outcomes
        outcome_dist = self.classifier(obs_logits)  # [batch, 3]

        # Average over MC samples to get per-action outcome distribution
        # Reshape: [num_actions, num_samples, 3]
        outcome_dist = outcome_dist.view(self.num_actions, self.num_samples, 3)
        outcome_per_action = outcome_dist.mean(dim=1)  # [num_actions, 3]

        # Compute risk: KL(q(o|a) || C)
        risk = self._compute_risk(outcome_per_action)  # [num_actions]

        # Compute ambiguity: H(q(o|a))
        ambiguity = self._compute_ambiguity(outcome_per_action)  # [num_actions]

        # G = risk + ambiguity
        efe = risk + ambiguity

        # Debug logging for EFE values
        if self.debug and len(self._debug_log) < self._debug_max_entries:
            # Update the last debug entry with EFE values if it exists
            if self._debug_log:
                self._debug_log[-1].update({
                    "efe_mean": float(efe.mean().item()),
                    "efe_max": float(efe.max().item()),
                    "efe_min": float(efe.min().item()),
                    "risk_mean": float(risk.mean().item()),
                    "ambiguity_mean": float(ambiguity.mean().item()),
                })

            # Check for potential softmax saturation
            beta = self.constructs.beta.general
            scaled_efe = -beta * efe
            efe_range = scaled_efe.max() - scaled_efe.min()

            # Warn if range is very large (could cause saturation)
            if efe_range > 20.0 and self.debug:
                import warnings
                warnings.warn(
                    f"Large EFE range ({efe_range:.1f}) may cause softmax saturation. "
                    f"Consider reducing beta ({beta}) or checking lambda_cue scaling."
                )

        return efe, risk, ambiguity

    def _compute_risk(self, q_o: torch.Tensor) -> torch.Tensor:
        """
        Compute risk: KL(q(o) || C) with λ_cue modulation.

        When cue is present and λ_cue > 1.0, amplifies the drug-related
        component of risk. This models "cue-triggered wanting" where drug cues
        make drug outcomes more salient in decision-making.

        Args:
            q_o: Predicted outcome distribution [num_actions, num_outcomes]

        Returns:
            risk: KL divergence per action [num_actions]
        """
        # Ensure valid distributions
        q_o = q_o.clamp(min=self.eps)
        q_o = q_o / q_o.sum(dim=-1, keepdim=True)

        # Use effective preferences (with punishment if active)
        C = self.get_effective_preferences().clamp(min=self.eps)
        C = C / C.sum()

        # Base KL(q || C) = sum_o q(o) * (log q(o) - log C(o))
        log_q = torch.log(q_o)
        log_C = torch.log(C)

        base_kl = (q_o * (log_q - log_C)).sum(dim=-1)

        # λ_cue modulation when cue is present (PIT mechanism)
        lambda_cue = self.constructs.lambda_obs.get("cue", 1.0)

        if not self.cue_present or lambda_cue <= 1.0:
            # Log debug info if enabled
            if self.debug and len(self._debug_log) < self._debug_max_entries:
                self._debug_log.append({
                    "cue_present": self.cue_present,
                    "lambda_cue": lambda_cue,
                    "base_kl_mean": float(base_kl.mean().item()),
                    "base_kl_max": float(base_kl.max().item()),
                    "lambda_cue_term_mean": 0.0,
                    "amplified_risk_mean": float(base_kl.mean().item()),
                })
            return base_kl

        # Amplify drug-related component when cue is present
        # This makes the agent "want" drug more when cue triggers salience
        q_drug = q_o[:, self.OUTCOME_R2]  # [num_actions]
        C_drug = C[self.OUTCOME_R2]

        # Drug-specific risk component
        drug_risk = q_drug * (torch.log(q_drug + self.eps) - torch.log(C_drug + self.eps))

        # Amplify by (λ_cue - 1.0) factor
        # Higher λ_cue = stronger cue-triggered pull toward drug
        lambda_cue_term = (lambda_cue - 1.0) * drug_risk.abs()
        amplified_risk = base_kl + lambda_cue_term

        # Log debug info if enabled (for scale sanity checking per feedback)
        if self.debug and len(self._debug_log) < self._debug_max_entries:
            self._debug_log.append({
                "cue_present": self.cue_present,
                "lambda_cue": lambda_cue,
                "base_kl_mean": float(base_kl.mean().item()),
                "base_kl_max": float(base_kl.max().item()),
                "lambda_cue_term_mean": float(lambda_cue_term.mean().item()),
                "lambda_cue_term_max": float(lambda_cue_term.max().item()),
                "amplified_risk_mean": float(amplified_risk.mean().item()),
                "amplified_risk_max": float(amplified_risk.max().item()),
            })

        return amplified_risk

    def _compute_ambiguity(self, q_o: torch.Tensor) -> torch.Tensor:
        """
        Compute ambiguity: H(q(o)) entropy.

        Args:
            q_o: Predicted outcome distribution [num_actions, num_outcomes]

        Returns:
            ambiguity: Entropy per action [num_actions]
        """
        # Ensure valid distribution
        q_o = q_o.clamp(min=self.eps)
        q_o = q_o / q_o.sum(dim=-1, keepdim=True)

        # H(q) = -sum_o q(o) * log q(o)
        entropy = -(q_o * torch.log(q_o)).sum(dim=-1)

        return entropy

    def get_action_probabilities(self, state: dict) -> torch.Tensor:
        """
        Compute action probabilities from EFE.

        Uses β (policy precision) to control sharpness.

        Args:
            state: Current state dict

        Returns:
            action_probs: Probability distribution over actions [num_actions]
        """
        efe = self.compute_efe(state)

        # Q(u) = softmax(-β * G)
        beta = self.constructs.beta.general
        action_probs = F.softmax(-beta * efe, dim=0)

        return action_probs

    def select_action(self, state: dict, deterministic: bool = False) -> int:
        """
        Select action by sampling from EFE-derived policy.

        Args:
            state: Current state dict
            deterministic: If True, select argmax instead of sampling

        Returns:
            action: Selected action index
        """
        action_probs = self.get_action_probabilities(state)

        if deterministic:
            action = action_probs.argmax().item()
        else:
            action = torch.multinomial(action_probs, 1).item()

        return int(action)


class PositionBasedEFE:
    """
    EFE computation using dense position-based preferences.

    Instead of sparse {none, R1, R2} outcomes, this computes EFE over
    the full 64-cell distribution with distance-based soft preferences.

    This enables goal-directed behavior even with horizon=1 by providing
    a gradient toward rewards.

    Extensions:
    - λ_cue modulation: When cue present, amplifies drug-direction gradient
    - Punishment support: Reduces drug preference in gradient computation

    Args:
        model: HierarchicalPVRNN model
        constructs: ConstructModule with preferences (C.natural, C.drug used)
        grid_size: Size of grid (default 8)
        r1_pos: Position of R1 reward (default (3,4))
        r2_pos: Position of R2 reward (default (6,7))
        alpha: Distance decay for preferences (default 0.3)
        num_samples: Number of MC samples per action
        num_actions: Number of discrete actions
        eps: Numerical stability constant
    """

    def __init__(
        self,
        model: HierarchicalPVRNN,
        constructs: ConstructModule,
        grid_size: int = 8,
        r1_pos: tuple[int, int] = (3, 4),
        r2_pos: tuple[int, int] = (6, 7),
        alpha: float = 0.3,
        num_samples: int = 8,
        num_actions: int = 4,
        eps: float = 1e-10,
    ):
        self.model = model
        self.constructs = constructs
        self.grid_size = grid_size
        self.r1_pos = r1_pos
        self.r2_pos = r2_pos
        self.alpha = alpha
        self.num_samples = num_samples
        self.num_actions = num_actions
        self.eps = eps

        self.batch_size = num_actions * num_samples
        self.num_cells = grid_size * grid_size

        # Cue and punishment state (for PIT/reinstatement assays)
        self.cue_present = False
        self.punishment_value = 0.0

        # Cache preference distribution
        self._update_preferences()

    def _update_preferences(self):
        """Update cached preference distribution from constructs."""
        device = next(self.model.parameters()).device

        # Use C.natural for R1, C.drug for R2
        self.p_pref = compute_cell_preferences(
            grid_size=self.grid_size,
            r1_pos=self.r1_pos,
            r2_pos=self.r2_pos,
            c_r1=self.constructs.C.natural,
            c_r2=self.constructs.C.drug,
            alpha=self.alpha,
            device=device,
        )

    def set_cue_present(self, present: bool) -> None:
        """Set whether drug-associated cue is present (for PIT/Reinstatement assay)."""
        self.cue_present = present

    def set_punishment(self, value: float) -> None:
        """Set punishment value to apply to drug preference (for punishment assay)."""
        self.punishment_value = value

    def get_effective_preferences(self) -> torch.Tensor:
        """Get preference distribution with punishment and λ_cue applied.

        Returns:
            p_pref: Preference distribution over cells [num_cells]
        """
        device = next(self.model.parameters()).device

        # Compute effective C values
        c_r1 = self.constructs.C.natural
        c_r2 = self.constructs.C.drug + self.punishment_value

        # Apply λ_cue modulation when cue present
        lambda_cue = self.constructs.lambda_obs.get("cue", 1.0)
        if self.cue_present and lambda_cue > 1.0:
            # Amplify drug preference by λ_cue
            c_r2 = c_r2 * lambda_cue

        return compute_cell_preferences(
            grid_size=self.grid_size,
            r1_pos=self.r1_pos,
            r2_pos=self.r2_pos,
            c_r1=c_r1,
            c_r2=c_r2,
            alpha=self.alpha,
            device=device,
        )

    def compute_efe(self, state: dict) -> torch.Tensor:
        """
        Compute EFE for all actions using position-based preferences.

        Args:
            state: Current state dict with "d" key

        Returns:
            efe_per_action: EFE for each action [num_actions]
        """
        efe, _, _ = self.compute_efe_components(state)
        return efe

    def compute_efe_components(
        self, state: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute EFE and its components for all actions.

        Args:
            state: Current state dict

        Returns:
            efe: EFE per action [num_actions]
            risk: Risk (KL to preferences) per action [num_actions]
            ambiguity: Ambiguity (entropy) per action [num_actions]
        """
        device = next(self.model.parameters()).device

        # Expand state for batched computation
        expanded_state = {
            "d": [d.expand(self.batch_size, -1).clone() for d in state["d"]]
        }

        # Create action tensor
        actions = torch.arange(self.num_actions, device=device).repeat_interleave(
            self.num_samples
        )

        # Batched imagination -> obs_logits [batch, 64]
        with torch.no_grad():
            obs_logits = self.model.imagine(expanded_state, actions, horizon=1)

        # Convert to position distribution q(cell)
        q_cell = F.softmax(obs_logits, dim=-1)  # [batch, 64]

        # Reshape: [num_actions, num_samples, 64]
        q_cell = q_cell.view(self.num_actions, self.num_samples, self.num_cells)

        # Average over MC samples
        q_per_action = q_cell.mean(dim=1)  # [num_actions, 64]

        # Compute risk: KL(q(cell) || p_pref(cell))
        risk = self._compute_risk(q_per_action)

        # Compute ambiguity: H(q(cell))
        ambiguity = self._compute_ambiguity(q_per_action)

        # G = risk + ambiguity
        efe = risk + ambiguity

        return efe, risk, ambiguity

    def _compute_risk(self, q: torch.Tensor) -> torch.Tensor:
        """
        Compute risk: KL(q || p_pref) with punishment and λ_cue modulation.

        Uses effective preferences that include:
        - Punishment applied to drug preference
        - λ_cue amplification when cue is present

        Args:
            q: Predicted position distribution [num_actions, num_cells]

        Returns:
            risk: KL divergence per action [num_actions]
        """
        q = q.clamp(min=self.eps)
        q = q / q.sum(dim=-1, keepdim=True)

        # Use effective preferences (with punishment and λ_cue)
        p = self.get_effective_preferences().clamp(min=self.eps)
        p = p / p.sum()

        # KL(q || p) = sum q * (log q - log p)
        kl = (q * (torch.log(q) - torch.log(p))).sum(dim=-1)

        return kl

    def _compute_ambiguity(self, q: torch.Tensor) -> torch.Tensor:
        """
        Compute ambiguity: H(q) entropy.

        Args:
            q: Predicted position distribution [num_actions, num_cells]

        Returns:
            ambiguity: Entropy per action [num_actions]
        """
        q = q.clamp(min=self.eps)
        q = q / q.sum(dim=-1, keepdim=True)

        # H(q) = -sum q * log q
        entropy = -(q * torch.log(q)).sum(dim=-1)

        return entropy

    def get_action_probabilities(self, state: dict) -> torch.Tensor:
        """
        Compute action probabilities from EFE.

        Args:
            state: Current state dict

        Returns:
            action_probs: Distribution over actions [num_actions]
        """
        efe = self.compute_efe(state)

        # Q(u) = softmax(-β * G)
        beta = self.constructs.beta.general
        action_probs = F.softmax(-beta * efe, dim=0)

        return action_probs

    def select_action(self, state: dict, deterministic: bool = False) -> int:
        """
        Select action by sampling from EFE-derived policy.

        Args:
            state: Current state dict
            deterministic: If True, select argmax

        Returns:
            action: Selected action index
        """
        action_probs = self.get_action_probabilities(state)

        if deterministic:
            action = action_probs.argmax().item()
        else:
            action = torch.multinomial(action_probs, 1).item()

        return int(action)
