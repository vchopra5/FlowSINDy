"""MDBench evaluation metrics for symbolic equation discovery (arXiv:2509.20529).

Metrics computed per ODE fit:
  - ``derivative_nmse``: Normalized mean-squared derivative error on the held-out final
    20% clean trajectory ``t in (8.0, 10.0]``.
  - ``full_equation``: 1 iff exact active term support matches across all coordinates
    AND all nonzero coefficients lie within +-5% relative tolerance (``rtol=0.05``).
  - ``partial_equation``: 1 iff symmetric support difference is 1 term AND all shared
    nonzero coefficients lie within +-5% relative tolerance.
  - ``exact_terms`` / ``term_f1``: Exact active-support match and harmonic F1 score.
  - ``complexity`` / ``fitness``: SymPy expression-tree node count and MDBench fitness.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.dataset import build_case_library  # noqa: E402
from flowsindy.sparse_regression import default_symbolic_terms  # noqa: E402


def derivative_nmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized mean-squared error ``sum((y_pred - y_true)^2) / (sum(y_true^2) + 1e-10)``."""
    return float(np.sum((y_true - y_pred) ** 2) / (np.sum(y_true**2) + 1e-10))


def mdbench_fitness(nmse_val: float, complexity: int) -> float:
    """MDBench composite accuracy-parsimony fitness score."""
    return float(1.0 / (1.0 + nmse_val) + np.exp(-complexity / 200.0))


def symbolic_equation_metrics(
    coefficients: np.ndarray,
    spec: tuple[tuple[sp.Symbol, ...], np.ndarray, list[sp.Expr]],
    nmse_error: float,
) -> dict[str, Any]:
    """Compute SymPy expression complexity, MDBench fitness, and exact +-5% recovery."""
    symbols, truth, extra_terms = spec
    terms = (*default_symbolic_terms(symbols), *extra_terms)
    equations = [
        sp.Add(
            *(
                sp.Float(float(value)) * term
                for value, term in zip(column, terms)
                if value != 0
            )
        )
        for column in coefficients.T
    ]
    complexity = sum(sum(1 for _ in sp.preorder_traversal(eq)) for eq in equations)
    recovered = np.array_equal(coefficients != 0, truth != 0) and np.allclose(
        coefficients, truth, rtol=0.05, atol=0.0
    )
    return dict(
        complexity=complexity,
        fitness=float(mdbench_fitness(nmse_error, complexity)),
        full_equation=int(recovered),
        equations=" | ".join(map(str, equations)),
    )


def is_partial_recovery(
    equations_str: str,
    spec: tuple[tuple[sp.Symbol, ...], np.ndarray, list[sp.Expr]],
) -> bool:
    """Return True iff discovered ODE differs by 1 term and all shared terms are within +-5%."""
    symbols, truth_coefficients, extra_terms = spec
    terms = (*default_symbolic_terms(symbols), *extra_terms)
    differences = 0

    for equation, column in zip(equations_str.split(" | "), truth_coefficients.T, strict=True):
        target = dict(zip(terms, column))
        actual: dict[sp.Expr, float] = {}
        for term in sp.Add.make_args(sp.sympify(equation)):
            coeff, feature = term.as_independent(*symbols)
            if coeff != 0:
                if not coeff.is_real:
                    return False
                actual[feature] = float(coeff)

        expected = {feat for feat, val in target.items() if val != 0}
        differences += len(expected ^ actual.keys())
        if differences > 1 or any(
            not np.isclose(actual[feat], target[feat], rtol=0.05, atol=0.0)
            for feat in expected & actual.keys()
        ):
            return False
    return differences == 1


def score_case(
    case: dict[str, Any],
    coefficients: np.ndarray | None,
    spec: tuple[tuple[sp.Symbol, ...], np.ndarray, list[sp.Expr]],
    method_name: str,
    *,
    completed: int = 1,
    error_msg: str = "",
) -> dict[str, Any]:
    """Evaluate a discovered coefficient matrix against ground truth and held-out test slopes."""
    library_fn = build_case_library(case, {case["name"]: spec})
    truth = spec[1]

    if coefficients is None or not completed or not np.isfinite(coefficients).all():
        coefficients = np.zeros_like(truth)
        completed = 0

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pred_du = library_fn(case["u_test"]) @ coefficients
        err = (
            derivative_nmse(case["du_test"], pred_du)
            if (completed and np.isfinite(pred_du).all())
            else 1e6
        )
    if not np.isfinite(err):
        err = 1e6

    found_support = coefficients != 0
    true_support = truth != 0
    exact_support = int(np.array_equal(found_support, true_support))
    denom = int(np.count_nonzero(found_support) + np.count_nonzero(true_support))
    term_f1 = float(2 * np.count_nonzero(found_support & true_support) / denom) if denom > 0 else 1.0

    eq_meta = symbolic_equation_metrics(coefficients, spec, err)
    if not completed:
        eq_meta.update(full_equation=0, fitness=0.0)
        exact_support = 0

    partial_eq = int(
        bool(completed)
        and not bool(eq_meta["full_equation"])
        and is_partial_recovery(eq_meta["equations"], spec)
    )

    return dict(
        n_obs=case["n_obs"],
        snr=case["snr_tag"],
        condition=case["condition"],
        system=case["name"],
        dim=case["dim"],
        method=method_name,
        derivative_nmse=float(err),
        full_equation=int(eq_meta["full_equation"]),
        partial_equation=partial_eq,
        exact_terms=exact_support,
        term_f1=term_f1,
        complexity=int(eq_meta["complexity"]),
        fitness=float(eq_meta["fitness"]),
        completed=int(completed),
        error=error_msg,
        equations=eq_meta["equations"],
    )


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write a sequence of uniform dictionary records to a UTF-8 CSV file."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
