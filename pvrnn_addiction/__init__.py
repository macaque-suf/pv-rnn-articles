"""
PV-RNN Addiction Model

A hierarchical predictive-coding model for studying addiction-like behavior.
Companion code for "Wanting Without Liking: Modeling Addiction as a
Prediction Machine Gone Wrong"
"""

from .models.hierarchical_pvrnn import HierarchicalPVRNN
from .environments.grid_world import GridWorld
from .inference.hierarchical_error_regression import HierarchicalErrorRegression
from .inference.mc_efe import MonteCarloEFE
from .training.hierarchical_trainer import HierarchicalTrainer
from .assays.outcome_devaluation import OutcomeDevaluationAssay

__version__ = "0.1.0"
__author__ = "Your Name"

__all__ = [
    "HierarchicalPVRNN",
    "GridWorld",
    "HierarchicalErrorRegression",
    "MonteCarloEFE",
    "HierarchicalTrainer",
    "OutcomeDevaluationAssay",
]
