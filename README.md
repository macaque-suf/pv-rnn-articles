# PV-RNN Addiction Model: Companion Code

This repository contains the code accompanying the article **"Prediction Error, Predictive Coding, and Addiction: Why Minds Stop Updating (PV-RNN Explained)"**

## Overview

This implementation demonstrates how a hierarchical PV-RNN (Predictive-coding-inspired Variational RNN) can model addiction-like behavior through:

- **Hierarchical timescales**: Fast (τ=2), medium (τ=10), and slow (τ=50) layers
- **Meta-prior (w)**: Controls how strongly beliefs resist updating
- **Error regression**: Test-time belief adjustment via gradient descent on adaptive variables
- **Expected Free Energy (EFE)**: Action selection balancing risk and ambiguity

## Key Finding

After simulated chronic drug exposure, agents show **increased drug-seeking after devaluation** (+17% vs -99% for naive agents). The "confidence dial" (w) gets stuck high in the fast layer, blocking belief updates even when consequences arrive.

## Installation

```bash
git clone https://github.com/yourusername/pvrnn-addiction.git
cd pvrnn-addiction
pip install -e .
```

### Requirements

- Python 3.10+
- PyTorch 2.0+
- NumPy
- Matplotlib

## Quick Start

### 1. Train a PV-RNN World Model

```python
from pvrnn_addiction import HierarchicalPVRNN, GridWorld, HierarchicalTrainer

# Create environment
env = GridWorld(size=8)

# Create model with hierarchical timescales
model = HierarchicalPVRNN(
    obs_dim=env.obs_dim,
    action_dim=env.action_dim,
    d_layers=[64, 32, 16],      # Hidden dimensions per layer
    z_layers=[8, 4, 2],         # Latent dimensions per layer
    tau_layers=[2, 10, 50],     # Time constants
    w_layers=[0.3, 0.3, 0.3],   # Meta-prior (belief rigidity)
)

# Train
trainer = HierarchicalTrainer(model, env)
trainer.train(num_episodes=1000)
```

### 2. Run the Devaluation Assay

```python
from pvrnn_addiction import DevaluationAssay

# Create chronic agent (high w in fast layer)
chronic_model = model.clone()
chronic_model.set_layer_w(layer=0, w=0.9)  # Fast layer becomes rigid

# Run assay
assay = DevaluationAssay(env, chronic_model)
results = assay.run(
    pre_episodes=100,
    post_episodes=100,
    devalue_target='drug'
)

print(f"Drug preference change: {results['preference_change']:.1%}")
# Expected for chronic: +17% (paradoxical increase)
```

### 3. Visualize Belief Trajectories

```python
from examples.plot_belief_trajectories import plot_w_comparison

# Compare low-w vs high-w agents responding to reward removal
plot_w_comparison(
    model=model,
    w_values=[0.1, 0.3, 0.6, 0.9],
    save_path='belief_trajectories.png'
)
```

## Repository Structure

```
pvrnn-addiction/
├── pvrnn_addiction/
│   ├── models/
│   │   ├── hierarchical_pvrnn.py    # Core PV-RNN model
│   │   └── layers.py                # MTRNN layer with tau
│   ├── environments/
│   │   └── grid_world.py            # Gridworld environment
│   ├── inference/
│   │   ├── error_regression.py      # Test-time belief updating
│   │   └── mc_efe.py                # Expected Free Energy computation
│   ├── training/
│   │   └── trainer.py               # Training loop
│   └── assays/
│       └── outcome_devaluation.py   # Devaluation assay
├── examples/
│   ├── train_pvrnn.py               # Basic training example
│   ├── run_devaluation.py           # Devaluation assay example
│   └── generate_figures.py          # Reproduce article figures
├── figures/                          # Pre-generated figures
└── README.md
```

## Key Parameters

| Parameter        | Symbol | Description                           | Typical Values |
| ---------------- | ------ | ------------------------------------- | -------------- |
| Time constant    | τ      | Layer inertia (higher = slower)       | 2, 10, 50      |
| Meta-prior       | w      | Belief rigidity (higher = more rigid) | 0.1 - 0.9      |
| Policy precision | β      | Action sharpness (higher = exploit)   | 0.5 - 5.0      |
| KL weight        | -      | Training regularization               | 0.001 - 0.1    |

## Reproducing Article Figures

```bash
cd examples
python generate_figures.py --all
```

This generates:

- `fig1_devaluation_paradox.png` - The headline finding
- `fig2_timescale_separation.png` - Autocorrelation by layer
- `fig3_belief_trajectories.png` - w effect on belief updating
- `fig5_efe_components.png` - Risk vs ambiguity breakdown
- ... and more

## How It Works

### The Prediction Loop

```
1. Model predicts next state: x̂_{t+1}
2. Environment provides actual state: x_{t+1}
3. Prediction error: e = x_{t+1} - x̂_{t+1}
4. Beliefs update (if w allows): Δbelief ∝ e / w
```

### Why Addiction Emerges

1. **Chronic exposure** → High w in fast layer (Layer 1)
2. **High w** → Errors don't propagate → Beliefs don't update
3. **Rigid beliefs** → Drug-seeking persists after devaluation
4. **Low ambiguity** on familiar path → EFE favors drug even when devalued

The slow layers (2, 3) can still evaluate outcomes correctly. But their evaluations don't reach the fast stimulus-response layer. The canyon is too deep.

## Citation

If you use this code, please cite:

```bibtex
@article{pvrnn_addiction_2025,
  title={Prediction Error, Predictive Coding, and Addiction: Why Minds Stop Updating},
  author={Zeneil Ambekar},
  journal={AI Advances},
  year={2025}
}
```

## References

- Ahmadi & Tani (2019). "A Novel Predictive-Coding-Inspired Variational RNN Model for Online Prediction and Recognition"
- Friston (2009). "The free-energy principle: a rough guide to the brain?"
- Everitt & Robbins (2005). "Neural systems of reinforcement for drug addiction"
- Berridge (2016). "From prediction error to incentive salience"

## License

MIT License - see LICENSE file for details.
