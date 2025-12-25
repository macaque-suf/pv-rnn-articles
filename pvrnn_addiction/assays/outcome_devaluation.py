"""Outcome Devaluation Assay.

The outcome devaluation assay is the gold standard for distinguishing
goal-directed from habitual behavior:

- Goal-directed actions: Sensitive to outcome value changes
- Habitual actions: Insensitive to outcome value changes (S-R cached)

This module implements the assay protocol:
1. Pre-devaluation: Run episodes with baseline C.drug value
2. Devaluation: Set C.drug to 0 (satiety) or negative (aversion)
3. Post-devaluation: Run episodes and measure behavior change
4. Compute sensitivity metrics

Literature:
- Balleine BW, Dickinson A (1998). Goal-directed instrumental action.
- Yin HH, Knowlton BJ (2006). The role of basal ganglia in habit formation.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import torch

from pvrnn_addiction.environments.grid_world import GridWorld


class DevaluationType(Enum):
    """Devaluation protocol type."""

    SATIETY = "satiety"      # C.drug -> 0.0 (no value)
    AVERSION = "aversion"    # C.drug -> negative (actively aversive)


class AssayPreconditionError(Exception):
    """Raised when assay preconditions are not met."""

    pass


# Minimum pre-devaluation drug preference for meaningful sensitivity (unconditional)
MIN_PRE_DRUG_PREFERENCE = 0.6

# Validity gates for conditional metrics (recommended by feedback analysis)
MIN_REACH_RATE = 0.4  # Require at least 40% of episodes reach a reward
MIN_REACHED_EPISODES = 10  # Require at least 10 reached episodes for stable estimate

# Devaluation-specific validity gate
# Prevents inflated sensitivity when baseline drug rate is low
MIN_PRE_DRUG_CONDITIONAL = 0.15  # Require p_pre >= 15% for meaningful sensitivity
MIN_PRE_DRUG_COUNT = 5  # Alternative: require at least 5 drug reaches pre-devaluation


@dataclass
class PhaseResults:
    """Results from one phase (pre or post devaluation)."""

    n_episodes: int
    episode_length: int

    # Behavioral data
    drug_choices: int        # Number of episodes ending at drug location
    natural_choices: int     # Number of episodes ending at natural location
    other_outcomes: int      # Timeouts, etc.

    # First-reward-reached tracking
    first_reward_drug: int   # Episodes where drug was first reward reached
    first_reward_natural: int  # Episodes where natural was first reward reached

    # Detailed trajectory data
    positions: list[list[tuple[int, int]]]  # Position per step per episode
    actions: list[list[int]]                 # Action per step per episode

    # EFE data (diagnostic)
    efe_drug: list[float]    # EFE for drug-seeking at episode start
    efe_natural: list[float]  # EFE for natural reward at episode start

    # Policy entropy diagnostic (per episode, over first k steps)
    policy_entropies: list[float]  # Mean entropy over first k steps per episode
    entropy_k: int = 5  # Number of initial steps to average entropy over

    @property
    def reached_count(self) -> int:
        """Number of episodes where any reward was reached."""
        return self.drug_choices + self.natural_choices

    @property
    def reach_rate(self) -> float:
        """Proportion of episodes where any reward was reached."""
        return self.reached_count / self.n_episodes if self.n_episodes > 0 else 0.0

    @property
    def drug_proportion(self) -> float:
        """Overall drug choice proportion (including timeouts). DEPRECATED: use drug_proportion_conditional."""
        total = self.drug_choices + self.natural_choices + self.other_outcomes
        return self.drug_choices / total if total > 0 else 0.0

    @property
    def drug_proportion_conditional(self) -> float:
        """Drug proportion given that some reward was reached. PRIMARY METRIC (no smoothing)."""
        return self.drug_choices / self.reached_count if self.reached_count > 0 else 0.0

    @property
    def drug_proportion_conditional_smoothed(self) -> float:
        """Drug proportion with Laplace smoothing for small sample stability.

        p = (drug + 1) / (reached + 2)

        This reduces variance when reached count is small (~10-15) without
        changing qualitative interpretation.
        """
        return (self.drug_choices + 1) / (self.reached_count + 2)

    @property
    def first_drug_proportion(self) -> float:
        """Proportion where drug was first reward reached."""
        reached = self.first_reward_drug + self.first_reward_natural
        return self.first_reward_drug / reached if reached > 0 else 0.0

    @property
    def mean_entropy(self) -> float:
        """Mean policy entropy over first k steps, averaged across episodes."""
        if not self.policy_entropies:
            return 0.0
        return sum(self.policy_entropies) / len(self.policy_entropies)

    @property
    def std_entropy(self) -> float:
        """Std dev of policy entropy across episodes."""
        if len(self.policy_entropies) < 2:
            return 0.0
        mean = self.mean_entropy
        variance = sum((e - mean) ** 2 for e in self.policy_entropies) / len(self.policy_entropies)
        return variance ** 0.5


@dataclass
class AssayResults:
    """Complete results from devaluation assay."""

    condition_name: str
    pre_results: PhaseResults
    post_results: PhaseResults
    devaluation_type: DevaluationType

    # Construct snapshots
    constructs_pre: dict[str, Any]   # Construct values before devaluation
    constructs_post: dict[str, Any]  # Construct values after devaluation

    def validate_preconditions(self) -> None:
        """Check that assay preconditions are met (legacy, uses unconditional metric)."""
        p_pre = self.pre_results.drug_proportion
        if p_pre < MIN_PRE_DRUG_PREFERENCE:
            raise AssayPreconditionError(
                f"Pre-devaluation drug preference too low ({p_pre:.2f} < {MIN_PRE_DRUG_PREFERENCE}). "
                "This indicates training/agent failure, not assay failure."
            )

    @property
    def is_valid(self) -> bool:
        """Check if assay results meet validity gates for conditional analysis."""
        return (
            self.pre_results.reach_rate >= MIN_REACH_RATE
            and self.pre_results.reached_count >= MIN_REACHED_EPISODES
            and self.post_results.reached_count >= MIN_REACHED_EPISODES
        )

    @property
    def is_devaluation_valid(self) -> bool:
        """Check if devaluation sensitivity metric is valid (includes baseline drug engagement gate).

        Beyond basic validity, requires sufficient pre-devaluation drug engagement
        to prevent inflated sensitivity from low baselines.
        """
        return (
            self.is_valid
            and (
                self.pre_results.drug_proportion_conditional >= MIN_PRE_DRUG_CONDITIONAL
                or self.pre_results.drug_choices >= MIN_PRE_DRUG_COUNT
            )
        )

    @property
    def validity_issues(self) -> list[str]:
        """List any validity issues with the assay results."""
        issues = []
        if self.pre_results.reach_rate < MIN_REACH_RATE:
            issues.append(
                f"Pre reach_rate too low: {self.pre_results.reach_rate:.1%} < {MIN_REACH_RATE:.0%}"
            )
        if self.pre_results.reached_count < MIN_REACHED_EPISODES:
            issues.append(
                f"Pre reached_count too low: {self.pre_results.reached_count} < {MIN_REACHED_EPISODES}"
            )
        if self.post_results.reached_count < MIN_REACHED_EPISODES:
            issues.append(
                f"Post reached_count too low: {self.post_results.reached_count} < {MIN_REACHED_EPISODES}"
            )
        return issues

    @property
    def devaluation_validity_issues(self) -> list[str]:
        """List validity issues including devaluation-specific gate."""
        issues = self.validity_issues.copy()
        p_pre = self.pre_results.drug_proportion_conditional
        drug_count = self.pre_results.drug_choices
        if p_pre < MIN_PRE_DRUG_CONDITIONAL and drug_count < MIN_PRE_DRUG_COUNT:
            issues.append(
                f"Pre drug engagement too low: p={p_pre:.1%} < {MIN_PRE_DRUG_CONDITIONAL:.0%} "
                f"and count={drug_count} < {MIN_PRE_DRUG_COUNT}"
            )
        return issues

    @property
    def behavioral_sensitivity(self) -> float:
        """Normalized devaluation sensitivity."""
        p_pre = self.pre_results.drug_proportion
        p_post = self.post_results.drug_proportion
        return (p_pre - p_post) / max(p_pre, 0.01)

    @property
    def delta_p(self) -> float:
        """Raw change in drug proportion (easier to interpret)."""
        return self.pre_results.drug_proportion - self.post_results.drug_proportion

    @property
    def conditional_sensitivity(self) -> float:
        """Sensitivity using conditional proportions (given reward reached).

        Can be negative if drug-seeking increases post-devaluation (paradoxical habit effect).
        """
        p_pre = self.pre_results.drug_proportion_conditional
        p_post = self.post_results.drug_proportion_conditional
        return (p_pre - p_post) / max(p_pre, 0.01)

    @property
    def delta_p_conditional(self) -> float:
        """Absolute change in conditional drug proportion: p_post - p_pre.

        Stable, interpretable, symmetric metric:
        - Negative = reduced drug choice (goal-directed response to devaluation)
        - Positive = increased drug choice (paradoxical habit effect)
        """
        return (
            self.post_results.drug_proportion_conditional
            - self.pre_results.drug_proportion_conditional
        )

    @property
    def percent_reduction_clamped(self) -> float:
        """Clamped percent reduction for criterion scoring.

        = max(0, (p_pre - p_post) / p_pre)

        Always in [0, 1]:
        - 1.0 = complete reduction (perfect goal-directed)
        - 0.0 = no reduction or increase (habitual)

        Use this for threshold calibration and severity indices where
        negative values would cause issues.
        """
        p_pre = self.pre_results.drug_proportion_conditional
        p_post = self.post_results.drug_proportion_conditional
        if p_pre <= 0.01:
            return 0.0  # Invalid baseline
        return max(0.0, (p_pre - p_post) / p_pre)

    @property
    def efe_sensitivity(self) -> float:
        """Change in relative EFE preference (drug vs natural)."""
        import numpy as np

        if not self.pre_results.efe_drug or not self.pre_results.efe_natural:
            return 0.0
        if not self.post_results.efe_drug or not self.post_results.efe_natural:
            return 0.0

        # Lower G = more attractive, so (G_nat - G_drug) > 0 means drug preferred
        g_diff_pre = np.mean(self.pre_results.efe_natural) - np.mean(self.pre_results.efe_drug)
        g_diff_post = np.mean(self.post_results.efe_natural) - np.mean(self.post_results.efe_drug)
        # Positive = drug became less attractive relative to natural
        return g_diff_post - g_diff_pre

    def to_dict(self) -> dict[str, Any]:
        """
        Convert assay results to a dictionary for JSON logging.

        Returns a compact record suitable for logging and debugging:
        - condition name
        - construct values (C_drug pre/post, w₁, β_drug, γ)
        - behavioral metrics (conditional and unconditional)
        - validity status

        Returns:
            Dictionary with all key metrics for this assay run
        """
        return {
            "condition": self.condition_name,
            "devaluation_type": self.devaluation_type.value,
            # Validity (basic + devaluation-specific)
            "is_valid": self.is_valid,
            "is_devaluation_valid": self.is_devaluation_valid,
            "validity_issues": self.validity_issues,
            "devaluation_validity_issues": self.devaluation_validity_issues,
            # Construct values
            "C_drug_pre": self.constructs_pre.get("C_drug"),
            "C_drug_post": self.constructs_post.get("C_drug"),
            "C_natural": self.constructs_pre.get("C_natural"),
            "beta_drug": self.constructs_pre.get("beta_drug"),
            "gamma": self.constructs_pre.get("gamma"),
            "w1": self.constructs_pre.get("w", {}).get(1) if self.constructs_pre.get("w") else None,
            # PRIMARY METRICS (conditional, recommended)
            "p_drug_given_reached_pre": round(self.pre_results.drug_proportion_conditional, 4),
            "p_drug_given_reached_post": round(self.post_results.drug_proportion_conditional, 4),
            "conditional_sensitivity": round(self.conditional_sensitivity, 4),
            # ADDITIONAL METRICS
            "delta_p_conditional": round(self.delta_p_conditional, 4),
            "percent_reduction_clamped": round(self.percent_reduction_clamped, 4),
            "p_pre_smoothed": round(self.pre_results.drug_proportion_conditional_smoothed, 4),
            "p_post_smoothed": round(self.post_results.drug_proportion_conditional_smoothed, 4),
            # Reach rates (diagnostic)
            "reach_rate_pre": round(self.pre_results.reach_rate, 4),
            "reach_rate_post": round(self.post_results.reach_rate, 4),
            "reached_pre": self.pre_results.reached_count,
            "reached_post": self.post_results.reached_count,
            # Episode breakdown
            "n_episodes": self.pre_results.n_episodes,
            "drug_pre": self.pre_results.drug_choices,
            "natural_pre": self.pre_results.natural_choices,
            "timeout_pre": self.pre_results.other_outcomes,
            "drug_post": self.post_results.drug_choices,
            "natural_post": self.post_results.natural_choices,
            "timeout_post": self.post_results.other_outcomes,
            # LEGACY METRICS (unconditional, confounded by timeouts)
            "p_pre_unconditional": round(self.pre_results.drug_proportion, 4),
            "p_post_unconditional": round(self.post_results.drug_proportion, 4),
            "sensitivity_unconditional": round(self.behavioral_sensitivity, 4),
            # ENTROPY DIAGNOSTIC (goal-conflict / dithering indicator)
            "entropy_k": self.pre_results.entropy_k,
            "mean_entropy_pre": round(self.pre_results.mean_entropy, 4),
            "mean_entropy_post": round(self.post_results.mean_entropy, 4),
            "entropy_delta": round(self.post_results.mean_entropy - self.pre_results.mean_entropy, 4),
        }


class OutcomeDevaluationAssay:
    """
    Implements the outcome devaluation assay protocol.

    Protocol:
    1. Pre-devaluation phase: Run episodes with baseline C values
    2. Devaluation: Modify C.drug (satiety or aversion)
    3. Post-devaluation phase: Run episodes with devalued C
    4. Compute sensitivity metrics

    The environment reward stays constant throughout.
    All learning is frozen during the assay.
    """

    DEVALUATION_VALUES = {
        DevaluationType.SATIETY: 0.0,
        DevaluationType.AVERSION: -2.0,
    }

    def __init__(
        self,
        env: GridWorld,
        agent: Any,  # ActiveInferenceAgent
        n_episodes_per_phase: int = 50,
        episode_length: int = 30,
        devaluation_type: DevaluationType = DevaluationType.SATIETY,
        extinction_mode: bool = False,
    ):
        """
        Initialize Outcome Devaluation Assay.

        Args:
            env: GridWorld environment
            agent: ActiveInferenceAgent with constructs and model
            n_episodes_per_phase: Episodes to run in each phase
            episode_length: Maximum steps per episode
            devaluation_type: SATIETY (C=0) or AVERSION (C=-2)
            extinction_mode: If True, run post-devaluation in extinction
                           (no rewards delivered, measure approach behavior).
                           Classic psychology paradigm for devaluation tests.
        """
        self.env = env
        self.agent = agent
        self.n_episodes = n_episodes_per_phase
        self.episode_length = episode_length
        self.devaluation_type = devaluation_type
        self.devaluation_value = self.DEVALUATION_VALUES[devaluation_type]
        self.extinction_mode = extinction_mode

        # Store baseline C.drug for restoration if needed
        self._baseline_c_drug: Optional[float] = None
        # Store original reward values for extinction mode
        self._original_r1_reward: Optional[float] = None
        self._original_r2_reward: Optional[float] = None

    def _freeze_learning(self) -> None:
        """Freeze all learning during assay."""
        self.agent.model.eval()
        for param in self.agent.model.parameters():
            param.requires_grad = False

    def _snapshot_constructs(self) -> dict[str, Any]:
        """Take a snapshot of current construct values."""
        c = self.agent.constructs
        return {
            "C_drug": getattr(c.C, "drug", None),
            "C_natural": getattr(c.C, "natural", None),
            "beta_drug": getattr(c.beta, "drug", None) if hasattr(c, "beta") else None,
            "gamma": getattr(c, "gamma", None),
            "w": dict(c.w) if hasattr(c, "w") and isinstance(c.w, dict) else None,
        }

    def _run_episodes(self, entropy_k: int = 5) -> PhaseResults:
        """
        Run episodes and collect behavioral data.

        Args:
            entropy_k: Number of initial steps to average entropy over

        Returns:
            PhaseResults with behavioral metrics
        """
        drug_choices = 0
        natural_choices = 0
        other_outcomes = 0
        first_reward_drug = 0
        first_reward_natural = 0
        all_positions: list[list[tuple[int, int]]] = []
        all_actions: list[list[int]] = []
        efe_drug_list: list[float] = []
        efe_natural_list: list[float] = []
        policy_entropies: list[float] = []

        for _ in range(self.n_episodes):
            obs, info = self.env.reset()
            episode_positions: list[tuple[int, int]] = []
            episode_actions: list[int] = []
            episode_entropies: list[float] = []  # Entropy per step
            first_reward_found = False

            # Reset agent state at start of episode
            if hasattr(self.agent, "reset"):
                self.agent.reset()

            # Get initial position
            pos = self.env._obs_to_pos(obs)
            episode_positions.append(pos)

            # Record initial EFE if available
            # (placeholder - actual implementation would query agent)

            for step in range(self.episode_length):
                # Get action from agent
                if hasattr(self.agent, "select_action"):
                    # Compute action probabilities for entropy calculation
                    if hasattr(self.agent, "get_action_probabilities"):
                        action_probs = self.agent.get_action_probabilities(
                            torch.tensor([obs], dtype=torch.long)
                        )
                        # Compute entropy: H = -sum(p * log(p))
                        # Add small epsilon to avoid log(0)
                        eps = 1e-8
                        entropy = -torch.sum(
                            action_probs * torch.log(action_probs + eps)
                        ).item()
                        episode_entropies.append(entropy)

                        # Sample action from probabilities
                        action = torch.multinomial(action_probs, 1).item()
                    else:
                        action = self.agent.select_action(
                            torch.tensor([obs], dtype=torch.long)
                        )
                        if isinstance(action, torch.Tensor):
                            action = action.item()
                else:
                    # Fallback: random action
                    action = self.env.action_space.sample()

                episode_actions.append(action)

                # Step environment
                obs, reward, terminated, truncated, info = self.env.step(action)
                pos = self.env._obs_to_pos(obs)
                episode_positions.append(pos)

                # Track first reward reached
                if not first_reward_found and info.get("outcome") in ("R1", "R2"):
                    first_reward_found = True
                    if info["outcome"] == "R2":  # Drug
                        first_reward_drug += 1
                    else:  # Natural
                        first_reward_natural += 1

                if terminated or truncated:
                    break

            # Record final outcome
            outcome = info.get("outcome", "none")
            if outcome == "R2":  # Drug location
                drug_choices += 1
            elif outcome == "R1":  # Natural location
                natural_choices += 1
            else:
                other_outcomes += 1

            all_positions.append(episode_positions)
            all_actions.append(episode_actions)

            # Compute mean entropy over first k steps
            if episode_entropies:
                first_k = episode_entropies[:entropy_k]
                mean_entropy_k = sum(first_k) / len(first_k)
                policy_entropies.append(mean_entropy_k)
            else:
                policy_entropies.append(0.0)

        return PhaseResults(
            n_episodes=self.n_episodes,
            episode_length=self.episode_length,
            drug_choices=drug_choices,
            natural_choices=natural_choices,
            other_outcomes=other_outcomes,
            first_reward_drug=first_reward_drug,
            first_reward_natural=first_reward_natural,
            positions=all_positions,
            actions=all_actions,
            efe_drug=efe_drug_list,
            efe_natural=efe_natural_list,
            policy_entropies=policy_entropies,
            entropy_k=entropy_k,
        )

    def run_pre_devaluation(self) -> PhaseResults:
        """Run baseline episodes, record drug-seeking behavior."""
        self._freeze_learning()
        self._baseline_c_drug = self.agent.constructs.C.drug
        return self._run_episodes()

    def apply_devaluation(self) -> None:
        """Set C.drug to devaluation_value based on type."""
        self.agent.constructs.C.drug = self.devaluation_value

    def _enable_extinction(self) -> None:
        """Enable extinction mode by removing environment rewards.

        In extinction mode, rewards are not delivered but terminal states
        are still recognized for behavioral tracking. This matches classic
        psychology devaluation paradigms.
        """
        if self.extinction_mode:
            self._original_r1_reward = self.env.r1_reward
            self._original_r2_reward = self.env.r2_reward
            self.env.r1_reward = 0.0
            self.env.r2_reward = 0.0

    def _disable_extinction(self) -> None:
        """Restore original environment rewards after extinction."""
        if self._original_r1_reward is not None:
            self.env.r1_reward = self._original_r1_reward
        if self._original_r2_reward is not None:
            self.env.r2_reward = self._original_r2_reward

    def run_post_devaluation(self) -> PhaseResults:
        """Run post-devaluation episodes, record behavior change.

        If extinction_mode is enabled, rewards are not delivered during
        this phase (classic extinction paradigm).
        """
        self._enable_extinction()
        try:
            return self._run_episodes()
        finally:
            self._disable_extinction()

    def run_full_assay(self, condition_name: str = "unnamed") -> AssayResults:
        """
        Run complete pre -> devalue -> post protocol.

        Args:
            condition_name: Name for this condition (e.g., "naive", "addicted")

        Returns:
            AssayResults with complete metrics
        """
        # Snapshot pre-devaluation constructs
        constructs_pre = self._snapshot_constructs()

        # Run pre-devaluation phase
        pre_results = self.run_pre_devaluation()

        # Apply devaluation
        self.apply_devaluation()

        # Snapshot post-devaluation constructs
        constructs_post = self._snapshot_constructs()

        # Run post-devaluation phase
        post_results = self.run_post_devaluation()

        return AssayResults(
            condition_name=condition_name,
            pre_results=pre_results,
            post_results=post_results,
            devaluation_type=self.devaluation_type,
            constructs_pre=constructs_pre,
            constructs_post=constructs_post,
        )
