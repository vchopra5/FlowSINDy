from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .neural_ode import FLOW_DTYPE, SineVelocityField


def rk4_advance_with_sensitivities(
    field: SineVelocityField,
    state: torch.Tensor,
    theta: torch.Tensor,
    dt: torch.Tensor,
    num_substeps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = field.unpack_parameters(theta)
    sensitivity = state.new_zeros((*state.shape, field.num_params + field.state_dim))
    sensitivity[..., field.num_params :] = field.state_identity

    step_h = dt[..., None] / num_substeps
    step_h_jac = step_h[..., None]

    x = state
    for _ in range(num_substeps):
        k1, s1 = field.forward_with_sensitivities(x, weights, sensitivity)
        k2, s2 = field.forward_with_sensitivities(
            x + 0.5 * step_h * k1, weights, sensitivity + 0.5 * step_h_jac * s1
        )
        k3, s3 = field.forward_with_sensitivities(
            x + 0.5 * step_h * k2, weights, sensitivity + 0.5 * step_h_jac * s2
        )
        k4, s4 = field.forward_with_sensitivities(
            x + step_h * k3, weights, sensitivity + step_h_jac * s3
        )
        x = x + step_h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        sensitivity = sensitivity + step_h_jac * (s1 + 2.0 * s2 + 2.0 * s3 + s4) / 6.0

    return x, sensitivity


def autonomous_rk4_rollout(
    field: SineVelocityField,
    theta: torch.Tensor,
    initial_state: torch.Tensor,
    num_steps: int = 512,
    time_scale: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = field.unpack_parameters(theta)
    x = initial_state[:, None]
    step_h = time_scale / num_steps
    states = [x]
    velocities = []

    for _ in range(num_steps):
        k1 = field.forward_with_sensitivities(x, weights)
        k2 = field.forward_with_sensitivities(x + 0.5 * step_h * k1, weights)
        k3 = field.forward_with_sensitivities(x + 0.5 * step_h * k2, weights)
        k4 = field.forward_with_sensitivities(x + step_h * k3, weights)
        x = (x + step_h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0).clamp(-30.0, 30.0)
        states.append(x)
        velocities.append(k1)

    velocities.append(field.forward_with_sensitivities(x, weights))
    return torch.cat(states, dim=1), torch.cat(velocities, dim=1) * time_scale


def single_shooting_rollout_with_sensitivities(
    field: SineVelocityField,
    theta: torch.Tensor,
    initial_state: torch.Tensor,
    dt: torch.Tensor,
    num_substeps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, num_intervals = dt.shape
    d, m = field.state_dim, field.num_params

    z_cur = initial_state
    sens_cur = initial_state.new_zeros((batch_size, d, m + d))
    sens_cur[:, :, m:] = field.state_identity

    states = [z_cur]
    sensitivities = [sens_cur]

    for i in range(num_intervals):
        z_next, step_jac = rk4_advance_with_sensitivities(
            field, z_cur[:, None, :], theta, dt[:, i : i + 1], num_substeps
        )
        z_cur = z_next[:, 0, :]
        jac_i = step_jac[:, 0, :, :]
        jac_theta = jac_i[:, :, :m]
        jac_state = jac_i[:, :, m:]

        sens_next = jac_state @ sens_cur
        sens_next[:, :, :m] = sens_next[:, :, :m] + jac_theta
        sens_cur = sens_next

        states.append(z_cur)
        sensitivities.append(sens_cur)

    return torch.stack(states, dim=1), torch.stack(sensitivities, dim=1)


def verify_single_shooting_jacobian(device: torch.device | str) -> None:
    for dim in (1, 2, 3):
        field = SineVelocityField(dim, hidden_width=8, device=device, dtype=FLOW_DTYPE)
        rng = np.random.default_rng(100 + dim)
        theta = torch.as_tensor(rng.normal(0.0, 0.2, (2, field.num_params)), dtype=FLOW_DTYPE, device=device)
        z0 = torch.as_tensor(rng.normal(0.0, 0.5, (2, dim)), dtype=FLOW_DTYPE, device=device)
        dt = torch.as_tensor(rng.uniform(0.05, 0.4, (2, 5)), dtype=FLOW_DTYPE, device=device)

        _, sens = single_shooting_rollout_with_sensitivities(field, theta, z0, dt, num_substeps=4)
        analytic_jac = sens.reshape(2, 6 * dim, field.num_params + dim)

        eps = 1e-7
        fd_columns = []
        for k in range(field.num_params):
            delta_p = torch.zeros_like(theta)
            delta_p[:, k] = eps
            z_pos, _ = single_shooting_rollout_with_sensitivities(field, theta + delta_p, z0, dt, num_substeps=4)
            z_neg, _ = single_shooting_rollout_with_sensitivities(field, theta - delta_p, z0, dt, num_substeps=4)
            fd_columns.append(((z_pos - z_neg) / (2.0 * eps)).reshape(2, 6 * dim))
        for k in range(dim):
            delta_z = torch.zeros_like(z0)
            delta_z[:, k] = eps
            z_pos, _ = single_shooting_rollout_with_sensitivities(field, theta, z0 + delta_z, dt, num_substeps=4)
            z_neg, _ = single_shooting_rollout_with_sensitivities(field, theta, z0 - delta_z, dt, num_substeps=4)
            fd_columns.append(((z_pos - z_neg) / (2.0 * eps)).reshape(2, 6 * dim))

        fd_jac = torch.stack(fd_columns, dim=-1)
        rel_err = float((analytic_jac - fd_jac).norm() / fd_jac.norm().clamp_min(1e-12))
        if rel_err > 1e-6:
            raise AssertionError(
                f"Single-shooting Jacobian mismatch for dim={dim}: rel_err={rel_err:.3e}"
            )


def cubic_hermite_weights(
    query_times: torch.Tensor, num_grid_steps: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    step_h = 1.0 / num_grid_steps
    scaled_pos = query_times.clamp(0.0, 1.0) * num_grid_steps
    left_idx = scaled_pos.long().clamp(0, num_grid_steps - 1)
    local_s = (scaled_pos - left_idx.float())[..., None]
    s2 = local_s * local_s
    s3 = s2 * local_s
    return (
        left_idx,
        2.0 * s3 - 3.0 * s2 + 1.0,
        (s3 - 2.0 * s2 + local_s) * step_h,
        -2.0 * s3 + 3.0 * s2,
        (s3 - s2) * step_h,
    )


def evaluate_rollout_at_times(
    states: torch.Tensor, velocities: torch.Tensor, query_times: torch.Tensor
) -> torch.Tensor:
    batch_ix = torch.arange(len(states), device=states.device)[:, None]
    k, h00, h10, h01, h11 = cubic_hermite_weights(query_times, states.shape[1] - 1)
    return (
        h00 * states[batch_ix, k]
        + h10 * velocities[batch_ix, k]
        + h01 * states[batch_ix, k + 1]
        + h11 * velocities[batch_ix, k + 1]
    )


def dictionary_rk4_step(
    state: np.ndarray,
    dt: np.ndarray,
    coefficients: np.ndarray,
    library_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    def rhs(x: np.ndarray) -> np.ndarray:
        return (library_fn(x)[..., None, :] @ coefficients).squeeze(-2)

    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    return state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
