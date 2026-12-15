from __future__ import annotations

from typing import Callable

import torch

DEFAULT_CONTINUATION_SCHEDULE = (1.0, 10.0, 100.0, 1000.0)


def solve_multiple_shooting_gauss_newton(
    initial_theta: torch.Tensor,
    observed_states: torch.Tensor,
    prior_theta: torch.Tensor,
    reg_weights: torch.Tensor,
    linearize_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    num_iterations: int = 36,
    continuation_betas: tuple[float, ...] = DEFAULT_CONTINUATION_SCHEDULE,
    fixed_beta: float | None = None,
    initial_damping: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    theta = initial_theta.clone()
    states = observed_states.clone()
    damping = observed_states.new_full((len(theta),), initial_damping)

    def objective(
        w: torch.Tensor, z: torch.Tensor, defect: torch.Tensor, beta: float
    ) -> torch.Tensor:
        data_term = (z - observed_states).square().sum((1, 2))
        prior_term = reg_weights * (w - prior_theta).square().sum(1)
        defect_term = beta * defect.square().sum(1)
        return data_term + prior_term + defect_term

    residual, jac_theta, jac_states = linearize_fn(theta, states)
    residual_eye = torch.eye(jac_theta.shape[1], dtype=theta.dtype, device=theta.device)
    steps_per_stage = max(1, num_iterations // len(continuation_betas))

    for step_idx in range(num_iterations):
        stage_idx = min(step_idx // steps_per_stage, len(continuation_betas) - 1)
        beta = fixed_beta if fixed_beta is not None else continuation_betas[stage_idx]

        # Diagonal blocks for parameter and state Levenberg-Marquardt trust regions
        diag_theta = (reg_weights + damping).clamp_min(1e-12)[:, None, None]
        diag_states = (1.0 + damping)[:, None, None]

        grad_theta_scaled = (reg_weights[:, None] * (theta - prior_theta))[:, :, None] / diag_theta
        grad_states_scaled = (states - observed_states).flatten(1)[:, :, None] / diag_states

        # Schur complement matrix M in residual space:
        # M = A D_theta^{-1} A^T + H D_z^{-1} H^T + beta^{-1} I
        schur_matrix = (
            (jac_theta @ jac_theta.transpose(-2, -1)) / diag_theta
            + (jac_states @ jac_states.transpose(-2, -1)) / diag_states
            + residual_eye / beta
        )
        rhs = (
            residual[:, :, None]
            - jac_theta @ grad_theta_scaled
            - jac_states @ grad_states_scaled
        )
        dual_step = torch.linalg.solve_ex(schur_matrix, rhs).result

        cand_theta = theta - (
            grad_theta_scaled + jac_theta.transpose(-2, -1) @ dual_step / diag_theta
        ).squeeze(-1)
        cand_states = states - (
            grad_states_scaled + jac_states.transpose(-2, -1) @ dual_step / diag_states
        ).reshape_as(states)

        cand_res, cand_jac_theta, cand_jac_states = linearize_fn(cand_theta, cand_states)
        accepted = (
            torch.isfinite(cand_theta).all(1)
            & torch.isfinite(cand_states).all((1, 2))
            & torch.isfinite(cand_res).all(1)
            & (objective(cand_theta, cand_states, cand_res, beta) < objective(theta, states, residual, beta))
            & torch.isfinite(cand_jac_theta).all((1, 2))
            & torch.isfinite(cand_jac_states).all((1, 2))
        )

        damping = (damping * torch.where(accepted, 0.35, 8.0)).clamp(1e-10, 1e6)
        theta = torch.where(accepted[:, None], cand_theta, theta)
        states = torch.where(accepted[:, None, None], cand_states, states)
        residual = torch.where(accepted[:, None], cand_res, residual)
        jac_theta = torch.where(accepted[:, None, None], cand_jac_theta, jac_theta)
        jac_states = torch.where(accepted[:, None, None], cand_jac_states, jac_states)

    return theta, states


def solve_fixed_states_gauss_newton(
    initial_theta: torch.Tensor,
    prior_theta: torch.Tensor,
    reg_weights: torch.Tensor,
    linearize_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    *,
    num_iterations: int = 36,
    initial_damping: float = 0.01,
) -> torch.Tensor:
    """Optimize ``theta`` with shooting states pinned directly to noisy observations (``z = y``)."""
    theta = initial_theta.clone()
    batch_size, num_params = theta.shape
    damping = theta.new_full((batch_size,), initial_damping)
    param_eye = torch.eye(num_params, dtype=theta.dtype, device=theta.device)

    def objective(w: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return r.square().sum(1) + reg_weights * (w - prior_theta).square().sum(1)

    residual, jac_theta = linearize_fn(theta)
    for _ in range(num_iterations):
        jac_t = jac_theta.transpose(-2, -1)
        hessian = jac_t @ jac_theta + (reg_weights + damping)[:, None, None] * param_eye
        grad = (jac_t @ residual[:, :, None]).squeeze(-1) + reg_weights[:, None] * (theta - prior_theta)
        delta = torch.linalg.solve_ex(hessian, grad[:, :, None]).result.squeeze(-1)

        cand_theta = theta - delta
        cand_res, cand_jac = linearize_fn(cand_theta)
        accepted = (
            torch.isfinite(cand_theta).all(1)
            & torch.isfinite(cand_res).all(1)
            & torch.isfinite(cand_jac).all((1, 2))
            & (objective(cand_theta, cand_res) < objective(theta, residual))
        )

        damping = (damping * torch.where(accepted, 0.35, 8.0)).clamp(1e-10, 1e6)
        theta = torch.where(accepted[:, None], cand_theta, theta)
        residual = torch.where(accepted[:, None], cand_res, residual)
        jac_theta = torch.where(accepted[:, None, None], cand_jac, jac_theta)

    return theta


def solve_single_shooting_gauss_newton(
    initial_theta: torch.Tensor,
    initial_z0: torch.Tensor,
    prior_theta: torch.Tensor,
    reg_weights: torch.Tensor,
    linearize_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    *,
    num_iterations: int = 36,
    initial_damping: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Jointly optimize ``(theta, z_0)`` for strict single-trajectory rollout (no interior states)."""
    theta = initial_theta.clone()
    z0 = initial_z0.clone()
    batch_size, num_params = theta.shape
    state_dim = z0.shape[1]
    damping = theta.new_full((batch_size,), initial_damping)
    joint_eye = torch.eye(num_params + state_dim, dtype=theta.dtype, device=theta.device)

    def objective(w: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return r.square().sum(1) + reg_weights * (w - prior_theta).square().sum(1)

    residual, jacobian = linearize_fn(theta, z0)
    for _ in range(num_iterations):
        jac_t = jacobian.transpose(-2, -1)
        hessian = jac_t @ jacobian
        diag_reg = torch.cat(
            [
                (reg_weights + damping)[:, None].expand(batch_size, num_params),
                damping[:, None].expand(batch_size, state_dim),
            ],
            dim=1,
        )
        hessian = hessian + torch.diag_embed(diag_reg) + 1e-12 * joint_eye

        grad = (jac_t @ residual[:, :, None]).squeeze(-1)
        grad_theta = grad[:, :num_params] + reg_weights[:, None] * (theta - prior_theta)
        grad_z0 = grad[:, num_params:]
        rhs = torch.cat([grad_theta, grad_z0], dim=1)[:, :, None]
        delta = torch.linalg.solve_ex(hessian, rhs).result.squeeze(-1)

        cand_theta = theta - delta[:, :num_params]
        cand_z0 = z0 - delta[:, num_params:]
        cand_res, cand_jac = linearize_fn(cand_theta, cand_z0)
        accepted = (
            torch.isfinite(cand_theta).all(1)
            & torch.isfinite(cand_z0).all(1)
            & torch.isfinite(cand_res).all(1)
            & torch.isfinite(cand_jac).all((1, 2))
            & (objective(cand_theta, cand_res) < objective(theta, residual))
        )

        damping = (damping * torch.where(accepted, 0.35, 8.0)).clamp(1e-10, 1e6)
        theta = torch.where(accepted[:, None], cand_theta, theta)
        z0 = torch.where(accepted[:, None], cand_z0, z0)
        residual = torch.where(accepted[:, None], cand_res, residual)
        jacobian = torch.where(accepted[:, None, None], cand_jac, jacobian)

    return theta, z0
