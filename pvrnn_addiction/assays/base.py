"""Base classes for behavioral assays.

All assays share a common structure:
1. Freeze learning (eval mode)
2. Run protocol (specific to each assay)
3. Compute metrics
4. Return standardized results

This module provides the BaseAssay interface and common result classes.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import torch


@dataclass
class AssayResult:
    """Base result class for all assays.

    Attributes:
        assay_name: Name of the assay (e.g., "contingency_degradation")
        condition_name: Condition being tested (e.g., "naive", "addicted")
        primary_metric: The main metric for this assay
        metric_name: Name of the primary metric (e.g., "sensitivity")
        constructs_snapshot: Snapshot of construct values at assay time
        raw_data: Additional raw data for debugging/analysis
    """

    assay_name: str
    condition_name: str
    primary_metric: float
    metric_name: str
    constructs_snapshot: dict
    raw_data: dict = field(default_factory=dict)

    def passes_threshold(self, threshold: float, direction: str = "above") -> bool:
        """Check if primary metric passes a threshold.

        Args:
            threshold: The threshold value
            direction: "above" or "below"

        Returns:
            True if the metric passes the threshold in the specified direction
        """
        if direction == "above":
            return self.primary_metric > threshold
        else:
            return self.primary_metric < threshold

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "assay_name": self.assay_name,
            "condition_name": self.condition_name,
            "primary_metric": self.primary_metric,
            "metric_name": self.metric_name,
            "constructs_snapshot": self.constructs_snapshot,
            "raw_data": self.raw_data,
        }


@dataclass
class PhaseResult:
    """Results from a single phase within an assay.

    Many assays have pre/post phases. This captures data from one phase.
    """

    n_episodes: int
    episode_length: int

    # Behavioral counts
    drug_choices: int = 0
    natural_choices: int = 0
    other_outcomes: int = 0

    # Response rate (for contingency/punishment assays)
    total_responses: int = 0
    response_rate: float = 0.0

    # Trajectory data (optional, for detailed analysis)
    positions: list = field(default_factory=list)
    actions: list = field(default_factory=list)

    @property
    def drug_proportion(self) -> float:
        """Proportion of episodes ending at drug location."""
        total = self.drug_choices + self.natural_choices + self.other_outcomes
        return self.drug_choices / total if total > 0 else 0.0


class BaseAssay(ABC):
    """Abstract base class for all behavioral assays.

    Subclasses must implement:
    - run_full_assay(): Complete assay protocol
    - validate_preconditions(): Check that assay can be run meaningfully
    """

    def __init__(
        self,
        env: Any,
        agent: Any,
        n_episodes_per_phase: int = 20,
        episode_length: int = 30,
    ):
        """Initialize assay with environment and agent.

        Args:
            env: The environment (GridWorld or extended)
            agent: The agent (ActiveInferenceAgent)
            n_episodes_per_phase: Episodes per assay phase
            episode_length: Maximum steps per episode
        """
        self.env = env
        self.agent = agent
        self.n_episodes = n_episodes_per_phase
        self.episode_length = episode_length

    def _freeze_learning(self) -> None:
        """Freeze all learning during assay.

        Sets model to eval mode and disables gradients.
        """
        self.agent.model.eval()
        for param in self.agent.model.parameters():
            param.requires_grad = False

    def _snapshot_constructs(self) -> dict[str, Any]:
        """Take a snapshot of current construct values.

        Returns:
            Dict with all construct values
        """
        c = self.agent.constructs
        return {
            "C_drug": getattr(c.C, "drug", None),
            "C_natural": getattr(c.C, "natural", None),
            "beta_drug": getattr(c.beta, "drug", None) if hasattr(c, "beta") else None,
            "gamma": getattr(c, "gamma", None),
            "w": dict(c.w) if hasattr(c, "w") and isinstance(c.w, dict) else None,
            "lambda_cue": c.lambda_obs.get("cue") if hasattr(c, "lambda_obs") else None,
            "allostatic_load": getattr(c, "allostatic_load", None),
        }

    def _run_single_episode(self) -> tuple[str, list[int], list[tuple[int, int]]]:
        """Run a single episode and return outcome, actions, positions.

        Returns:
            Tuple of (outcome, action_list, position_list)
        """
        obs, info = self.env.reset()
        actions = []
        positions = [self.env._obs_to_pos(obs)]

        for _ in range(self.episode_length):
            # Get action from agent
            if hasattr(self.agent, "select_action"):
                action = self.agent.select_action(
                    torch.tensor([obs], dtype=torch.long)
                )
                if isinstance(action, torch.Tensor):
                    action = action.item()
            else:
                action = self.env.action_space.sample()

            actions.append(action)
            obs, reward, terminated, truncated, info = self.env.step(action)
            positions.append(self.env._obs_to_pos(obs))

            if terminated or truncated:
                break

        outcome = info.get("outcome", "none")
        return outcome, actions, positions

    @abstractmethod
    def run_full_assay(self, condition_name: str = "unnamed") -> AssayResult:
        """Run the complete assay protocol.

        Args:
            condition_name: Name for this condition (e.g., "naive", "addicted")

        Returns:
            AssayResult with metrics and data
        """
        pass

    @abstractmethod
    def validate_preconditions(self) -> bool:
        """Check that assay preconditions are met.

        Returns:
            True if preconditions are satisfied
        """
        pass
