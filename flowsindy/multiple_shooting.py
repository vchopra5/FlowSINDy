from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from .gauss_newton import (
    DEFAULT_CONTINUATION_SCHEDULE,
    solve_fixed_states_gauss_newton,
    solve_multiple_shooting_gauss_newton,
    solve_single_shooting_gauss_newton,
)
from .integration import (
    autonomous_rk4_rollout,
    evaluate_rollout_at_times,
    rk4_advance_with_sensitivities,
    single_shooting_rollout_with_sensitivities,
)
from .neural_ode import FLOW_DTYPE, SineVelocityField

DENSE_ROLLOUT_POINTS = 513
DEFAULT_REGULARIZATION_GRID = (1e-7, 1e-4, 0.03)

# Ablation variant identifiers
ABLATION_FULL = "FlowSINDy (Full)"
ABLATION_FIXED_STATES = "Fixed shooting states (z = y)"
ABLATION_SINGLE_SHOOTING = "Single shooting"
ABLATION_FIXED_BETA_1000 = "Fixed Beta (beta = 1000)"
ABLATION_FIXED_BETA_100 = "Fixed Beta (beta = 100)"
ABLATION_FIXED_BETA_10 = "Fixed Beta (beta = 10)"
ABLATION_FIXED_BETA_1 = "Fixed Beta (beta = 1)"
ABLATION_NO_REG = "No regularization (lambda = 0)"

ALL_ABLATION_VARIANTS = (
    ABLATION_FULL,
    ABLATION_FIXED_STATES,
    ABLATION_SINGLE_SHOOTING,
    ABLATION_FIXED_BETA_1000,
    ABLATION_FIXED_BETA_100,
    ABLATION_FIXED_BETA_10,
    ABLATION_FIXED_BETA_1,
    ABLATION_NO_REG,
)

_FIXED_BETA_BY_VARIANT = {
    ABLATION_FIXED_BETA_1000: 1000.0,
    ABLATION_FIXED_BETA_100: 100.0,
    ABLATION_FIXED_BETA_10: 10.0,
    ABLATION_FIXED_BETA_1: 1.0,
}


def _normalize_batch(
    batch: Sequence[dict[str, Any]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize batched trajectories to zero mean, unit scale, and ``[0, 1]`` time."""
    def to_tensor(arr: Any) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr), dtype=FLOW_DTYPE, device=device)

    x_fit = to_tensor([(c["x_fit"] - c["mean"]) / c["scale"] for c in batch])
    t_fit = to_tensor([(c["t_fit"] - c["t0"]) / c["span"] for c in batch])
    x_val = to_tensor([(c["x_val"] - c["mean"]) / c["scale"] for c in batch])
    t_val = to_tensor([(c["t_val"] - c["t0"]) / c["span"] for c in batch])
    return x_fit, t_fit, x_val, t_val


def _select_best_rollout(
    field: SineVelocityField,
    theta: torch.Tensor,
    initial_states: torch.Tensor,
    t_val: torch.Tensor,
    x_val: torch.Tensor,
    num_regs: int,
    batch_size: int,
    dense_points: int = DENSE_ROLLOUT_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the regularization weight with lowest autonomous rollout MSE on ``(t_val, x_val)``."""
    with torch.no_grad():
        z_roll, v_roll = autonomous_rk4_rollout(field, theta, initial_states, dense_points - 1)
        val_pred = evaluate_rollout_at_times(z_roll, v_roll, t_val.repeat(num_regs, 1))
        val_mse = (val_pred - x_val.repeat(num_regs, 1, 1)).square().mean((1, 2))
        safe_mse = torch.where(torch.isfinite(val_mse), val_mse, torch.full_like(val_mse, 1e30))
        best_choice = (
            safe_mse.reshape(num_regs, batch_size).argmin(0) * batch_size
            + torch.arange(batch_size, device=theta.device)
        )
    return z_roll[best_choice].cpu().numpy(), v_roll[best_choice].cpu().numpy()


def fit_multiple_shooting_batch(
    batch: Sequence[dict[str, Any]],
    device: torch.device | str | None = None,
    *,
    hidden_width: int = 32,
    reg_grid: Sequence[float] = DEFAULT_REGULARIZATION_GRID,
    num_iterations: int = 36,
    continuation_betas: tuple[float, ...] = DEFAULT_CONTINUATION_SCHEDULE,
    fixed_beta: float | None = None,
    dense_points: int = DENSE_ROLLOUT_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit FlowSINDy's learnable multiple-shooting Sine Neural ODE on a batch of trajectories.

    Args:
        batch: Sequence of trajectory dicts with keys ``t_fit``, ``x_fit``, ``t_val``, ``x_val``,
            ``mean``, ``scale``, ``t0``, and ``span`` (all sharing the same ``n_fit`` and ``dim``).
        device: Torch device (defaults to CUDA if available, else CPU).
        hidden_width: Number of sine hidden units (default: 32).
        reg_grid: Prior weight-decay candidates ``lambda`` selected by validation rollout.
        num_iterations: Number of damped Gauss-Newton iterations (default: 36).
        continuation_betas: Defect penalty continuation schedule ``beta``.
        fixed_beta: Optional constant defect penalty ``beta`` (overrides ``continuation_betas``).
        dense_points: Number of uniform points in the returned autonomous rollout (default: 513).

    Returns:
        z_rollout_norm: Selected autonomous rollout states in normalized coordinates ``(B, 513, d)``.
        v_rollout_norm: Selected autonomous rollout velocities in normalized coordinates ``(B, 513, d)``.
    """
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    y_fit, t_fit, y_val, t_val = _normalize_batch(batch, dev)
    batch_size, num_points, state_dim = y_fit.shape
    num_substeps = 6 if num_points < 50 else 2

    field = SineVelocityField(state_dim, hidden_width=hidden_width, device=dev, dtype=FLOW_DTYPE)
    num_params = field.num_params
    num_regs = len(reg_grid)
    total_batch = num_regs * batch_size

    reg_weights = torch.as_tensor(reg_grid, dtype=FLOW_DTYPE, device=dev).repeat_interleave(batch_size)
    y_rep = y_fit.repeat(num_regs, 1, 1)
    dt = t_fit.diff(dim=1).repeat(num_regs, 1) * 10.0

    prior_theta = field.initial_parameters()
    init_theta = prior_theta[None].repeat(total_batch, 1)
    state_eye = field.state_identity
    interval_idx = torch.arange(num_points - 1, device=dev)

    def linearize(
        theta: torch.Tensor, states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_next, step_jac = rk4_advance_with_sensitivities(
            field, states[:, :-1], theta, dt, num_substeps
        )
        defect = (pred_next - states[:, 1:]).flatten(1)
        jac_theta = step_jac[..., :num_params].flatten(1, 2)

        jac_states = y_rep.new_zeros((total_batch, num_points - 1, state_dim, num_points, state_dim))
        jac_states[:, interval_idx, :, interval_idx, :] = step_jac[..., num_params:].transpose(0, 1)
        jac_states[:, interval_idx, :, interval_idx + 1, :] = -state_eye
        return defect, jac_theta, jac_states.reshape(
            total_batch, (num_points - 1) * state_dim, num_points * state_dim
        )

    opt_theta, opt_states = solve_multiple_shooting_gauss_newton(
        init_theta,
        y_rep,
        prior_theta,
        reg_weights,
        linearize,
        num_iterations=num_iterations,
        continuation_betas=continuation_betas,
        fixed_beta=fixed_beta,
    )
    return _select_best_rollout(
        field, opt_theta, opt_states[:, 0], t_val, y_val, num_regs, batch_size, dense_points
    )


def fit_ablation_variant_batch(
    batch: Sequence[dict[str, Any]],
    variant: str,
    device: torch.device | str | None = None,
    *,
    hidden_width: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit any of the 8 FlowSINDy ablation variants on a normalized trajectory batch."""
    if variant not in ALL_ABLATION_VARIANTS:
        raise ValueError(f"Unknown ablation variant '{variant}'. Expected one of {ALL_ABLATION_VARIANTS}.")

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )

    if variant == ABLATION_FULL:
        return fit_multiple_shooting_batch(batch, dev, hidden_width=hidden_width)
    if variant == ABLATION_NO_REG:
        return fit_multiple_shooting_batch(batch, dev, hidden_width=hidden_width, reg_grid=(0.0,))
    if variant in _FIXED_BETA_BY_VARIANT:
        return fit_multiple_shooting_batch(
            batch, dev, hidden_width=hidden_width, fixed_beta=_FIXED_BETA_BY_VARIANT[variant]
        )

    # Single-shooting or fixed-state variants
    y_fit, t_fit, y_val, t_val = _normalize_batch(batch, dev)
    batch_size, num_points, state_dim = y_fit.shape
    num_substeps = 6 if num_points < 50 else 2

    field = SineVelocityField(state_dim, hidden_width=hidden_width, device=dev, dtype=FLOW_DTYPE)
    num_params = field.num_params
    reg_grid = DEFAULT_REGULARIZATION_GRID
    num_regs = len(reg_grid)
    total_batch = num_regs * batch_size

    reg_weights = torch.as_tensor(reg_grid, dtype=FLOW_DTYPE, device=dev).repeat_interleave(batch_size)
    y_rep = y_fit.repeat(num_regs, 1, 1)
    dt = t_fit.diff(dim=1).repeat(num_regs, 1) * 10.0
    prior_theta = field.initial_parameters()
    init_theta = prior_theta[None].repeat(total_batch, 1)

    if variant == ABLATION_FIXED_STATES:
        def linearize_fixed(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pred_next, step_jac = rk4_advance_with_sensitivities(
                field, y_rep[:, :-1], theta, dt, num_substeps
            )
            residual = (pred_next - y_rep[:, 1:]).flatten(1)
            jac_theta = step_jac[..., :num_params].flatten(1, 2)
            return residual, jac_theta

        opt_theta = solve_fixed_states_gauss_newton(
            init_theta, prior_theta, reg_weights, linearize_fixed
        )
        return _select_best_rollout(
            field, opt_theta, y_rep[:, 0], t_val, y_val, num_regs, batch_size
        )

    # Variant: Strict Single Shooting
    def linearize_single(
        theta: torch.Tensor, z0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        traj, sens = single_shooting_rollout_with_sensitivities(
            field, theta, z0, dt, num_substeps
        )
        residual = (traj - y_rep).flatten(1)
        jacobian = sens.reshape(total_batch, num_points * state_dim, num_params + state_dim)
        return residual, jacobian

    opt_theta, opt_z0 = solve_single_shooting_gauss_newton(
        init_theta, y_rep[:, 0, :], prior_theta, reg_weights, linearize_single
    )
    return _select_best_rollout(
        field, opt_theta, opt_z0, t_val, y_val, num_regs, batch_size
    )
