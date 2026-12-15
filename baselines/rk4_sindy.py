"""Forward-and-backward dictionary RK4-SINDy baseline.

Reference:
    Goyal, P., & Benner, P. (2022). Discovery of nonlinear dynamical systems using a
    Runge-Kutta inspired dictionary-based sparse regression approach.
    Proceedings of the Royal Society A, 478(2262), 20210883.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares

from flowsindy.integration import dictionary_rk4_step
from flowsindy.sparse_regression import (
    COMPLEXITY_PENALTY,
    EQUATION_RIDGES,
    THRESHOLDS,
    validation_rollout_errors,
)

RK4_SUBSTEPS: int = 8
DIVERGENCE_PENALTY: float = 1000.0


def fit_rk4_sindy(
    case: dict[str, Any],
    library_fn: Callable[[np.ndarray], np.ndarray],
    *,
    num_substeps: int = RK4_SUBSTEPS,
    divergence_penalty: float = DIVERGENCE_PENALTY,
    max_nfev: int = 100,
) -> np.ndarray:
    """Fit direct forward+backward RK4-SINDy with scale-normalized nonlinear least squares."""
    t_fit, x_fit = case["t_fit"], case["x_fit"]
    intervals = np.diff(t_fit)

    # Bidirectional one-step RK4 transitions from pinned observations y_i <-> y_{i+1}
    starts = np.concatenate((x_fit[:-1], x_fit[1:]))[None]
    targets = np.concatenate((x_fit[1:], x_fit[:-1]))
    dt = np.concatenate((intervals, -intervals))[None, :, None] / num_substeps

    scale = case["scale"]
    escape_limit = 100.0 * np.maximum(np.abs(x_fit).max(axis=0), scale)
    basis_rms = np.sqrt(np.mean(library_fn(x_fit) ** 2, axis=0)).clip(1e-6)
    to_physical = (scale[None, :] / basis_rms[:, None]) / case["span"]
    jac_energy = float(2.0 * np.sum((intervals / case["span"]) ** 2))

    def optimize_support(
        init_coeffs: np.ndarray, active_mask: np.ndarray, ridge_alpha: float
    ) -> np.ndarray:
        reg_weight = math.sqrt(ridge_alpha * jac_energy)

        def data_residual_batch(param_batch: np.ndarray) -> np.ndarray:
            scaled = np.zeros((len(param_batch), *init_coeffs.shape))
            scaled[:, active_mask] = param_batch
            physical = (scaled * to_physical)[:, None]
            state = starts
            escaped = np.zeros((len(param_batch), starts.shape[1]), dtype=bool)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                for _ in range(num_substeps):
                    state = dictionary_rk4_step(state, dt, physical, library_fn)
                    escaped |= (~np.isfinite(state) | (np.abs(state) > escape_limit)).any(axis=-1)
                    state[escaped] = 0.0
                error = (state - targets) / scale
            return np.where(escaped[..., None], divergence_penalty, error).reshape(
                len(param_batch), -1
            )

        def residual(values: np.ndarray) -> np.ndarray:
            r_data = data_residual_batch(values[None])[0]
            return np.concatenate((r_data, reg_weight * values))

        def jacobian(values: np.ndarray) -> np.ndarray:
            fd_step = np.sqrt(np.finfo(float).eps) * np.maximum(np.abs(values), 1.0)
            trials = np.concatenate((values[None], values[None] + np.diag(fd_step)))
            errors = data_residual_batch(trials)
            jac_data = ((errors[1:] - errors[0]) / fd_step[:, None]).T
            return np.vstack((jac_data, reg_weight * np.eye(len(values))))

        solved = np.zeros_like(init_coeffs)
        if active_mask.any():
            start_vec = init_coeffs[active_mask]
            if np.max(np.abs(data_residual_batch(start_vec[None])[0])) >= divergence_penalty / 2.0:
                start_vec = np.zeros_like(start_vec)
            solved[active_mask] = least_squares(
                residual, start_vec, jac=jacobian, max_nfev=max_nfev
            ).x
        return solved

    zero_coeffs = np.zeros_like(to_physical)
    full_support = np.ones_like(zero_coeffs, dtype=bool)
    candidates = [np.zeros_like(to_physical)]

    for ridge_alpha in EQUATION_RIDGES:
        dense_coeffs = optimize_support(zero_coeffs, full_support, ridge_alpha)
        for cutoff in THRESHOLDS:
            coeffs, active = dense_coeffs, full_support
            while True:
                keep = active & (np.abs(coeffs) >= cutoff)
                if np.array_equal(keep, active):
                    break
                coeffs, active = optimize_support(coeffs, keep, ridge_alpha), keep
            candidates.append(coeffs * to_physical)

    models = np.stack(candidates)
    errors = validation_rollout_errors(
        t_fit, x_fit, case["t_val"], case["x_val"], scale, models, library_fn
    )
    scores = errors.mean(axis=1) + COMPLEXITY_PENALTY * np.count_nonzero(models, axis=(1, 2))
    return models[int(np.argmin(scores))]
