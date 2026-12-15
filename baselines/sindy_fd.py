"""Classical SINDy baseline using 2nd-order uneven-grid finite differences.

Reference:
    Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016).
    Discovering governing equations from data by sparse identification of
    nonlinear dynamical systems. PNAS, 113(15), 3932-3937.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from flowsindy.sparse_regression import select_sparse_equation


def fit_sindy_finite_differences(
    case: dict[str, Any],
    library_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Estimate derivatives via 2nd-order uneven-grid Lagrange finite differences + STLSQ."""
    t_fit = case["t_fit"]
    x_fit = case["x_fit"]
    with np.errstate(all="ignore"):
        dx_fd = np.gradient(x_fit, t_fit, axis=0, edge_order=2)
        return select_sparse_equation(case, library_fn, library_fn(x_fit), dx_fd)
