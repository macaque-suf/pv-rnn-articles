"""ELBO loss with separate w (meta-prior) and beta (KL annealing)."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def kl_divergence_gaussian(
    mu_q: torch.Tensor,
    logvar_q: torch.Tensor,
    mu_p: torch.Tensor,
    logvar_p: torch.Tensor,
) -> torch.Tensor:
    """
    Compute KL divergence KL(q || p) between two diagonal Gaussians.

    KL(N(mu_q, sigma_q^2) || N(mu_p, sigma_p^2)) =
        0.5 * sum[ log(sigma_p^2/sigma_q^2) + (sigma_q^2 + (mu_q - mu_p)^2) / sigma_p^2 - 1 ]

    Args:
        mu_q: Mean of q [batch, z_dim]
        logvar_q: Log variance of q [batch, z_dim]
        mu_p: Mean of p [batch, z_dim]
        logvar_p: Log variance of p [batch, z_dim]

    Returns:
        kl: KL divergence per sample [batch]
    """
    # var_q = exp(logvar_q), var_p = exp(logvar_p)
    # log(var_p / var_q) = logvar_p - logvar_q
    kl_per_dim = 0.5 * (
        logvar_p
        - logvar_q
        + (torch.exp(logvar_q) + (mu_q - mu_p) ** 2) / torch.exp(logvar_p)
        - 1.0
    )

    # Sum over latent dimensions
    kl = kl_per_dim.sum(dim=-1)
    return kl


@dataclass
class ELBOResult:
    """Result from ELBO computation with component losses."""

    loss_total: torch.Tensor  # Combined loss for backprop
    loss_recon: torch.Tensor  # Reconstruction loss (NLL)
    loss_kl: torch.Tensor  # Raw KL divergence (before weighting)
    loss_kl_weighted: torch.Tensor  # Weighted KL: beta * w * kl


def compute_elbo(
    x_logits: torch.Tensor,
    x_target: torch.Tensor,
    mu_q: torch.Tensor,
    logvar_q: torch.Tensor,
    mu_p: torch.Tensor,
    logvar_p: torch.Tensor,
    w: float,
    beta: float,
    reduction: str = "mean",
) -> ELBOResult:
    """
    Compute ELBO loss with separate w and beta.

    ELBO = E_q[log p(x|z)] - KL(q(z|x) || p(z))

    We minimize negative ELBO:
        loss = reconstruction_loss + beta * w * KL

    Where:
        - w: Meta-prior weight (conceptual, controls deterministic vs stochastic)
        - beta: KL annealing factor (optimization trick, starts at 0, increases to 1)

    Args:
        x_logits: Decoder output logits [batch, x_dim]
        x_target: Target observation indices [batch]
        mu_q: Posterior mean [batch, z_dim]
        logvar_q: Posterior log variance [batch, z_dim]
        mu_p: Prior mean [batch, z_dim]
        logvar_p: Prior log variance [batch, z_dim]
        w: Meta-prior weight
        beta: KL annealing factor (0 to 1)
        reduction: 'mean' or 'sum' over batch

    Returns:
        ELBOResult with component losses
    """
    # Reconstruction loss (cross-entropy for categorical)
    loss_recon_per_sample = F.cross_entropy(x_logits, x_target, reduction="none")

    # KL divergence
    loss_kl_per_sample = kl_divergence_gaussian(mu_q, logvar_q, mu_p, logvar_p)

    # Weighted KL
    loss_kl_weighted_per_sample = beta * w * loss_kl_per_sample

    # Total loss
    loss_total_per_sample = loss_recon_per_sample + loss_kl_weighted_per_sample

    # Apply reduction
    if reduction == "mean":
        loss_total = loss_total_per_sample.mean()
        loss_recon = loss_recon_per_sample.mean()
        loss_kl = loss_kl_per_sample.mean()
        loss_kl_weighted = loss_kl_weighted_per_sample.mean()
    elif reduction == "sum":
        loss_total = loss_total_per_sample.sum()
        loss_recon = loss_recon_per_sample.sum()
        loss_kl = loss_kl_per_sample.sum()
        loss_kl_weighted = loss_kl_weighted_per_sample.sum()
    else:
        raise ValueError(f"Unknown reduction: {reduction}")

    return ELBOResult(
        loss_total=loss_total,
        loss_recon=loss_recon,
        loss_kl=loss_kl,
        loss_kl_weighted=loss_kl_weighted,
    )


def linear_beta_schedule(epoch: int, warmup_epochs: int) -> float:
    """
    Linear KL annealing schedule.

    Beta increases linearly from 0 to 1 over warmup_epochs.

    Args:
        epoch: Current epoch
        warmup_epochs: Number of epochs for warmup

    Returns:
        beta: Annealing factor (0 to 1)
    """
    if warmup_epochs <= 0:
        return 1.0
    return min(1.0, epoch / warmup_epochs)


def sigmoid_beta_schedule(
    epoch: int, warmup_epochs: int, steepness: float = 10.0
) -> float:
    """
    Sigmoid KL annealing schedule.

    Provides smooth S-curve transition from ~0 to ~1.

    Args:
        epoch: Current epoch
        warmup_epochs: Midpoint epoch (where beta ≈ 0.5)
        steepness: Controls steepness of transition

    Returns:
        beta: Annealing factor (0 to 1)
    """
    if warmup_epochs <= 0:
        return 1.0

    # Sigmoid centered at warmup_epochs/2
    x = steepness * (epoch / warmup_epochs - 0.5)
    return 1.0 / (1.0 + math.exp(-x))
