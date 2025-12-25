"""ConstructModule: The 5 neurocomputational constructs for addiction dynamics.

Constructs:
- C (Preferences): Hedonic value/liking (C_drug, C_natural, C_withdrawal)
- λ (Outcome Precision): Salience/confidence (λ_cue, λ_reward)
- β (Policy Precision): Wanting/compulsion (β_drug, β_general)
- w (Prior Strength): Habit/automaticity (w₁, w₂, w₃ per layer)
- γ (PFC Influence): Executive control/goal coupling

Default values derived from neuroscience literature (see References below).

Literature Grounding:
---------------------
These constructs map to key neuroscience concepts:

**C (Preferences) - "Liking"**
- Maps to hedonic impact, mediated by opioid "hotspots" in NAc/VP
- Berridge & Robinson 2016: "Liking" is NOT dependent on dopamine
- Tolerance erodes C_drug (reduced hedonic response)

**β (Policy Precision) - "Wanting"**
- Maps to incentive salience, mediated by mesolimbic dopamine
- Berridge & Robinson 2016: Dopamine mediates "wanting" not "liking"
- Sensitization increases β_drug (enhanced motivation/craving)

**w (Prior Strength) - Habit vs Goal-Directed**
- w₁ (Layer 1): DLS - habitual control, stimulus-response
- w₂ (Layer 2): DMS - goal-directed control, action-outcome
- Corbit et al. 2012: DLS dominates over DMS after ~8 weeks training

**γ (PFC Influence) - Executive Control**
- Maps to prefrontal cortex top-down control
- Goldstein & Volkow 2011: PFC hypofunction in addiction
- Lower γ = reduced ability to override habitual/compulsive behavior

**λ (Outcome Precision) - Cue Salience**
- λ_cue: Attention capture by drug-associated cues
- Used in PIT (Pavlovian-Instrumental Transfer) and reinstatement assays

References:
-----------
Berridge, K. C., & Robinson, T. E. (2016). Liking, wanting, and the
    incentive-sensitization theory of addiction. American Psychologist,
    71(8), 670-679. https://doi.org/10.1037/amp0000059

Corbit, L. H., Nie, H., & Janak, P. H. (2012). Habitual alcohol seeking:
    Time course and the contribution of subregions of the dorsal striatum.
    Biological Psychiatry, 72(5), 389-395.

Goldstein, R. Z., & Volkow, N. D. (2011). Dysfunction of the prefrontal
    cortex in addiction: neuroimaging findings and clinical implications.
    Nature Reviews Neuroscience, 12(11), 652-669.

Solomon, R. L., & Corbit, J. D. (1974). An opponent-process theory of
    motivation: I. Temporal dynamics of affect. Psychological Review,
    81(2), 119-145. [For opponent-process withdrawal dynamics]
"""

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class Preferences:
    """
    Preferences (C) - Hedonic value/liking.

    Maps outcomes to subjective value:
    - drug: Initial hedonic value of drug reward (eroded by tolerance)
    - natural: Value of natural rewards (baseline reference)
    - withdrawal: Aversive value of withdrawal state

    Default Values (from Berridge & Robinson, 2016):
    - drug=5.0: Drug initially 5× more rewarding than natural reward.
                This ratio reflects the supranormal hedonic impact of drugs
                compared to natural rewards in naive subjects.
    - natural=1.0: Baseline/reference value (normalized)
    - withdrawal=-3.0: Aversive state. The magnitude reflects opponent-process
                dynamics (Solomon & Corbit, 1974) where withdrawal creates
                negative hedonic states roughly proportional to drug hedonia.

    Note: C_drug decreases with tolerance (neural adaptation in opioid hotspots).
    Anhedonia (C_natural decrease) can emerge with chronic drug exposure.
    """

    drug: float = 5.0      # Initial hedonic value (tolerance erodes this)
    natural: float = 1.0   # Normalized baseline reference
    withdrawal: float = -3.0  # Aversive state (opponent process)


@dataclass
class PolicyPrecision:
    """
    Policy Precision (β) - Wanting/compulsion.

    Controls how sharply the agent commits to actions:
    - drug: Precision for drug-seeking actions (sensitizes with exposure)
    - general: Precision for other actions (stable)

    Literature: Berridge & Robinson's incentive sensitization theory
    - β_drug increases with repeated drug exposure (sensitization)
    - This creates "wanting" that persists even as "liking" (C_drug) decreases
    - Higher β = more compulsive/narrow action selection

    Default Values:
    - drug=1.0: Baseline (increases to ~3.0+ after 100 exposures)
    - general=1.0: Stable baseline for non-drug actions
    """

    drug: float = 1.0      # Sensitizes with exposure (wanting ↑)
    general: float = 1.0   # Stable baseline


@dataclass
class ConstructModule:
    """
    Container for all 5 neurocomputational constructs.

    Constructs are independent - modifying one does not affect others.
    Default values derived from neuroscience literature (see module docstring).

    Attributes:
        C: Preferences (hedonic value/liking)
        lambda_obs: Outcome precision (salience/confidence)
        beta: Policy precision (wanting/compulsion)
        w: Prior strength per layer (habit/automaticity)
        gamma: Executive control (PFC influence)

    Allostatic Extensions (Koob & Le Moal, 2001):
        allostatic_load: Cumulative dysregulation from chronic use
        w_baseline: Allostatic baseline for w recovery (shifts with load)
        C_drug_initial: Original C.drug value for reference
        C_withdrawal_initial: Original C.withdrawal value for reference
    """

    C: Preferences = field(default_factory=Preferences)
    lambda_obs: dict = field(default_factory=lambda: {"cue": 1.0, "reward": 1.0})
    beta: PolicyPrecision = field(default_factory=PolicyPrecision)
    # w values: Layer 1 (DLS) < Layer 2 (DMS) < Layer 3 (PFC) initially
    # This hierarchy flips during addiction as w1 increases fastest
    # Literature: Corbit et al. 2012 - DLS acquires habitual control
    w: dict = field(default_factory=lambda: {1: 0.01, 2: 0.025, 3: 0.05})
    # γ = 1.0: Full PFC influence (executive control intact)
    # Decreases with chronic drug use (PFC hypofunction)
    # Literature: Goldstein & Volkow 2011
    gamma: float = 1.0

    # Allostatic extensions (Koob & Le Moal, 2001: opponent-process dysregulation)
    allostatic_load: float = 0.0
    w_baseline: dict = field(default_factory=lambda: {1: 0.01, 2: 0.025, 3: 0.05})
    C_drug_initial: float = 5.0
    C_withdrawal_initial: float = -3.0

    def get_preference_tensor(
        self,
        outcomes: list[str],
        normalize: bool = False,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Create preference tensor for EFE computation.

        Args:
            outcomes: List of outcome names (e.g., ["none", "natural", "drug", "withdrawal"])
            normalize: If True, apply softmax to create valid distribution
            device: Device for tensor

        Returns:
            Tensor of preference values [num_outcomes]
        """
        # Map outcome names to preference values
        outcome_map = {
            "none": 0.0,  # Neutral outcome
            "natural": self.C.natural,
            "drug": self.C.drug,
            "withdrawal": self.C.withdrawal,
            "R1": self.C.natural,  # Reward location 1 (natural reward)
            "R2": self.C.drug,     # Reward location 2 (drug reward)
        }

        values = [outcome_map.get(o, 0.0) for o in outcomes]
        tensor = torch.tensor(values, dtype=torch.float32, device=device)

        if normalize:
            # Softmax to create valid probability distribution
            tensor = torch.softmax(tensor, dim=0)

        return tensor

    def get_w_tensor(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Create w tensor for all layers.

        Returns:
            Tensor of w values [num_layers] ordered by layer (1, 2, 3)
        """
        values = [self.w[1], self.w[2], self.w[3]]
        return torch.tensor(values, dtype=torch.float32, device=device)

    def to_dict(self) -> dict:
        """
        Convert to dictionary for serialization.

        Returns:
            Dict representation of all constructs
        """
        return {
            "C": {
                "drug": self.C.drug,
                "natural": self.C.natural,
                "withdrawal": self.C.withdrawal,
            },
            "lambda_obs": self.lambda_obs.copy(),
            "beta": {
                "drug": self.beta.drug,
                "general": self.beta.general,
            },
            "w": self.w.copy(),
            "gamma": self.gamma,
            # Allostatic extensions
            "allostatic_load": self.allostatic_load,
            "w_baseline": self.w_baseline.copy(),
            "C_drug_initial": self.C_drug_initial,
            "C_withdrawal_initial": self.C_withdrawal_initial,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ConstructModule":
        """
        Create from dictionary.

        Args:
            d: Dict with construct values

        Returns:
            ConstructModule instance
        """
        C = Preferences(
            drug=d["C"]["drug"],
            natural=d["C"]["natural"],
            withdrawal=d["C"]["withdrawal"],
        )
        beta = PolicyPrecision(
            drug=d["beta"]["drug"],
            general=d["beta"]["general"],
        )

        # Handle w keys as integers (JSON may stringify them)
        w = {int(k): v for k, v in d["w"].items()}

        # Allostatic extensions (with defaults for backward compatibility)
        w_baseline = {int(k): v for k, v in d.get("w_baseline", {1: 0.01, 2: 0.025, 3: 0.05}).items()}

        return cls(
            C=C,
            lambda_obs=d["lambda_obs"].copy(),
            beta=beta,
            w=w,
            gamma=d["gamma"],
            allostatic_load=d.get("allostatic_load", 0.0),
            w_baseline=w_baseline,
            C_drug_initial=d.get("C_drug_initial", 5.0),
            C_withdrawal_initial=d.get("C_withdrawal_initial", -3.0),
        )
