from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import sympy as sp
import torch
from scipy.integrate import solve_ivp

from .integration import dictionary_rk4_step
from .multiple_shooting import DEFAULT_REGULARIZATION_GRID, fit_multiple_shooting_batch

THRESHOLDS: tuple[float, ...] = (0.01, 0.035, 0.08, 0.16, 0.30)
EQUATION_RIDGES: tuple[float, ...] = (1e-7, 1e-3)
COMPLEXITY_PENALTY: float = 0.00015


# ---------------------------------------------------------------------------
# Candidate Basis Library Builders
# ---------------------------------------------------------------------------
def build_default_library_np(x: np.ndarray) -> np.ndarray:
    """Evaluate degree-2 polynomial + ``sin(x)`` + ``cos(x)`` library in NumPy."""
    dim = x.shape[-1]
    parts = [np.ones_like(x[..., :1]), x]
    for i in range(dim):
        for j in range(i, dim):
            parts.append(x[..., i : i + 1] * x[..., j : j + 1])
    parts.append(np.sin(x))
    parts.append(np.cos(x))
    return np.concatenate(parts, axis=-1)


def build_default_library_torch(x: torch.Tensor) -> torch.Tensor:
    """Evaluate degree-2 polynomial + ``sin(x)`` + ``cos(x)`` library in PyTorch."""
    dim = x.shape[-1]
    parts = [torch.ones_like(x[..., :1]), x]
    for i in range(dim):
        for j in range(i, dim):
            parts.append(x[..., i : i + 1] * x[..., j : j + 1])
    parts.append(torch.sin(x))
    parts.append(torch.cos(x))
    return torch.cat(parts, dim=-1)


def default_symbolic_terms(symbols: Sequence[sp.Symbol]) -> tuple[sp.Expr, ...]:
    """Return SymPy expressions matching ``build_default_library_np`` column order."""
    quad_terms = tuple(u * v for i, u in enumerate(symbols) for v in symbols[i:])
    trig_terms = tuple(fn(x) for fn in (sp.sin, sp.cos) for x in symbols)
    return (sp.S.One, *symbols, *quad_terms, *trig_terms)


def compile_symbolic_term(expr: sp.Expr, symbols: Sequence[sp.Symbol]) -> Callable[[Any, Any], Any]:
    """Compile an arbitrary SymPy expression into a safe NumPy/PyTorch evaluator ``f(x, mod)``."""
    if expr in symbols:
        idx = list(symbols).index(expr)
        return lambda x, _: x[..., idx]
    if expr.is_number:
        val = float(expr)
        return lambda x, _: val
    if expr.is_Add or expr.is_Mul:
        children = [compile_symbolic_term(child, symbols) for child in expr.args]
        if expr.is_Add:
            return lambda x, mod: sum(term(x, mod) for term in children)

        def product_fn(x: Any, mod: Any) -> Any:
            acc = 1.0
            for term in children:
                acc = acc * term(x, mod)
            return acc

        return product_fn

    if expr.is_Pow and expr.exp.is_Number:
        base_fn, power = compile_symbolic_term(expr.base, symbols), float(expr.exp)

        def power_fn(x: Any, mod: Any) -> Any:
            val = x[..., 0] * 0 + base_fn(x, mod)
            if not power.is_integer():
                val = mod.clip(val, 1e-7, None)
            elif power < 0:
                val = mod.where(abs(val) < 1e-7, mod.where(val < 0, -1e-7, 1e-7), val)
            return val**power

        return power_fn

    arg_fn = compile_symbolic_term(expr.args[0], symbols)
    if expr.func == sp.log:
        return lambda x, mod: mod.log(mod.clip(arg_fn(x, mod), 1e-7, None))
    if expr.func == sp.exp:
        return lambda x, mod: mod.exp(mod.clip(arg_fn(x, mod), -50, 50))
    if expr.func == sp.cot:
        def cot_fn(x: Any, mod: Any) -> Any:
            v = mod.tan(arg_fn(x, mod))
            v = mod.where(abs(v) < 1e-7, mod.where(v < 0, -1e-7, 1e-7), v)
            return 1.0 / v

        return cot_fn
    if expr.func == sp.Abs:
        return lambda x, mod: abs(arg_fn(x, mod))
    if expr.func in (sp.sin, sp.cos):
        return lambda x, mod: getattr(mod, expr.func.__name__)(arg_fn(x, mod))
    raise ValueError(f"Unsupported symbolic library term: {expr}")


def build_augmented_library(
    extra_compiled_terms: Sequence[Callable[[Any, Any], Any]], module: Any = np
) -> Callable[[Any], Any]:
    """Append compiled extra terms to the default degree-2 polynomial + sin/cos library."""
    base_fn = build_default_library_torch if module is torch else build_default_library_np
    if not extra_compiled_terms:
        return base_fn
    cat_fn = torch.cat if module is torch else np.concatenate
    return lambda x: cat_fn(
        (base_fn(x), module.stack([fn(x, module) for fn in extra_compiled_terms], -1)), -1
    )


# ---------------------------------------------------------------------------
# Sequential Thresholded Least Squares (STLSQ) & Rollout Model Selection
# ---------------------------------------------------------------------------
def stlsq_ridge_allow_empty(
    features: np.ndarray,
    derivatives: np.ndarray,
    threshold: float,
    *,
    ridge_alpha: float = 1e-7,
) -> np.ndarray:
    """Column-normalized STLSQ ridge solver allowing coordinates to prune cleanly to ``0``."""
    feat_norm = np.sqrt(np.mean(features * features, axis=0)).clip(1e-12)
    deriv_norm = np.sqrt(np.mean(derivatives * derivatives, axis=0)).clip(1e-12)
    norm_a = features / feat_norm
    norm_b = derivatives / deriv_norm

    num_terms = norm_a.shape[1]
    eye = np.eye(num_terms)
    gram = norm_a.T @ norm_a
    rhs = norm_a.T @ norm_b
    reg = ridge_alpha * len(norm_a)

    coefficients = np.zeros((num_terms, norm_b.shape[1]))
    for col_idx in range(norm_b.shape[1]):
        active = np.arange(num_terms)
        for _ in range(num_terms + 1):
            sub_gram = gram[np.ix_(active, active)]
            weights = np.linalg.solve(
                sub_gram + reg * eye[: len(active), : len(active)], rhs[active, col_idx]
            )
            keep = np.abs(weights) >= threshold
            if not keep.any():
                # Unconstrained empty-equation parity: allow dx_j/dt = 0
                break
            if keep.all():
                coefficients[active, col_idx] = weights
                break
            active = active[keep]

    return coefficients / feat_norm[:, None] * deriv_norm


def validation_rollout_errors(
    t_fit: np.ndarray,
    x_fit: np.ndarray,
    t_val: np.ndarray,
    x_val: np.ndarray,
    scale: np.ndarray,
    candidate_models: np.ndarray,
    library_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Evaluate short- and multi-stride RK4 rollout errors against held-out validation points."""
    insert_idx = np.searchsorted(t_fit, t_val)
    stride = max(1, 2 * (len(t_fit) // max(len(t_val), 1)))
    total_error: np.ndarray | float = 0.0

    for offset in (1, stride):
        left = np.clip(insert_idx - offset, 0, len(t_fit) - 1)
        step = (t_val - t_fit[left])[None, :, None] / 8.0
        state = np.broadcast_to(x_fit[left], (len(candidate_models), *x_val.shape)).copy()
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(8):
                state = dictionary_rk4_step(state, step, candidate_models[:, None], library_fn)
            errors = np.mean(((state - x_val) / scale) ** 2, axis=2)
        total_error = total_error + 0.5 * np.where(
            np.isfinite(errors).all(axis=1, keepdims=True), errors, 1e9
        )
    return np.asarray(total_error)


def select_sparse_equation(
    case: dict[str, Any],
    library_fn: Callable[[np.ndarray], np.ndarray],
    features: np.ndarray,
    derivatives: np.ndarray,
    *,
    ridges: Sequence[float] = EQUATION_RIDGES,
    thresholds: Sequence[float] = THRESHOLDS,
    complexity_penalty: float = COMPLEXITY_PENALTY,
) -> np.ndarray:
    """Fit STLSQ grid across ``(ridges x thresholds)`` and select best equation via RK4 rollouts."""
    grid_models = [
        stlsq_ridge_allow_empty(features, derivatives, th, ridge_alpha=r)
        for r in ridges
        for th in thresholds
    ]
    zero_model = np.zeros_like(grid_models[0])
    candidates = np.stack([*grid_models, zero_model])

    errors = validation_rollout_errors(
        case["t_fit"], case["x_fit"], case["t_val"], case["x_val"], case["scale"], candidates, library_fn
    )
    scores = errors.mean(axis=1) + complexity_penalty * np.count_nonzero(candidates, axis=(1, 2))
    return candidates[int(scores.argmin())]


# User Facing Estimator
class FlowSINDy:
    """Discover sparse symbolic ODEs from noisy, irregularly sampled trajectories.

    Example:
        >>> import numpy as np
        >>> from flowsindy import FlowSINDy
        >>> model = FlowSINDy()
        >>> model.fit(t_obs, x_obs)
        >>> model.print_equations()
    """

    def __init__(
        self,
        *,
        hidden_width: int = 32,
        reg_grid: Sequence[float] = DEFAULT_REGULARIZATION_GRID,
        ridges: Sequence[float] = EQUATION_RIDGES,
        thresholds: Sequence[float] = THRESHOLDS,
        complexity_penalty: float = COMPLEXITY_PENALTY,
        val_fraction: float = 0.2,
        val_seed: int = 5000,
        extra_terms: Sequence[str | sp.Expr] = (),
        variable_names: Sequence[str] | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.hidden_width = hidden_width
        self.reg_grid = tuple(reg_grid)
        self.ridges = tuple(ridges)
        self.thresholds = tuple(thresholds)
        self.complexity_penalty = complexity_penalty
        self.val_fraction = val_fraction
        self.val_seed = val_seed
        self.extra_terms = tuple(extra_terms)
        self.variable_names = tuple(variable_names) if variable_names is not None else None
        self.device = device

        self.coefficients_: np.ndarray | None = None
        self.symbols_: tuple[sp.Symbol, ...] | None = None
        self.feature_terms_: tuple[sp.Expr, ...] | None = None
        self.library_fn_: Callable[[np.ndarray], np.ndarray] | None = None
        self.rollout_times_: np.ndarray | None = None
        self.rollout_states_: np.ndarray | None = None
        self.rollout_velocities_: np.ndarray | None = None

    def fit(
        self,
        t: np.ndarray,
        x: np.ndarray,
        *,
        t_val: np.ndarray | None = None,
        x_val: np.ndarray | None = None,
    ) -> "FlowSINDy":
        t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, None]
        if len(t_arr) != len(x_arr):
            raise ValueError(f"Timestamp length ({len(t_arr)}) must match state length ({len(x_arr)}).")
        if len(t_arr) < 8:
            raise ValueError("FlowSINDy requires at least 8 timestamps to form fit and validation splits.")

        order = np.argsort(t_arr)
        t_arr, x_arr = t_arr[order], x_arr[order]
        if np.any(np.diff(t_arr) <= 0):
            raise ValueError("Observation timestamps `t` must be strictly increasing.")

        if t_val is None or x_val is None:
            n_obs = len(t_arr)
            n_val = min(max(4, int(n_obs * self.val_fraction)), n_obs - 4)
            rng = np.random.default_rng(self.val_seed)
            hold_ix = np.sort(rng.choice(np.arange(1, n_obs - 1), size=n_val, replace=False))
            fit_ix = np.setdiff1d(np.arange(n_obs), hold_ix)
            t_fit, x_fit = t_arr[fit_ix], x_arr[fit_ix]
            t_v, x_v = t_arr[hold_ix], x_arr[hold_ix]
        else:
            t_fit, x_fit = t_arr, x_arr
            t_v = np.asarray(t_val, dtype=np.float64).reshape(-1)
            x_v = np.asarray(x_val, dtype=np.float64)
            if x_v.ndim == 1:
                x_v = x_v[:, None]

        dim = x_fit.shape[1]
        names = (
            self.variable_names
            if self.variable_names is not None
            else tuple(f"x_{i}" for i in range(dim))
        )
        if len(names) != dim:
            raise ValueError(f"`variable_names` length ({len(names)}) must match state dim ({dim}).")

        symbols = tuple(sp.Symbol(name) for name in names)
        sym_map = {name: sym for name, sym in zip(names, symbols)}
        parsed_extra = tuple(
            sp.sympify(term, locals=sym_map) if isinstance(term, str) else term
            for term in self.extra_terms
        )
        compiled_extra = [compile_symbolic_term(term, symbols) for term in parsed_extra]
        library_fn = build_augmented_library(compiled_extra, np)

        case = dict(
            t0=float(t_fit[0]),
            span=float(t_fit[-1] - t_fit[0]),
            t_fit=t_fit,
            x_fit=x_fit,
            t_val=t_v,
            x_val=x_v,
            mean=x_fit.mean(axis=0),
            scale=np.maximum(x_fit.std(axis=0), 1e-5),
        )

        z_roll_norm, v_roll_norm = fit_multiple_shooting_batch(
            [case],
            device=self.device,
            hidden_width=self.hidden_width,
            reg_grid=self.reg_grid,
        )
        x_roll_phys = z_roll_norm[0] * case["scale"] + case["mean"]
        dx_roll_phys = v_roll_norm[0] * (case["scale"] / case["span"])

        with np.errstate(all="ignore"):
            coef = select_sparse_equation(
                case,
                library_fn,
                library_fn(x_roll_phys),
                dx_roll_phys,
                ridges=self.ridges,
                thresholds=self.thresholds,
                complexity_penalty=self.complexity_penalty,
            )

        self.coefficients_ = coef
        self.symbols_ = symbols
        self.feature_terms_ = (*default_symbolic_terms(symbols), *parsed_extra)
        self.library_fn_ = library_fn
        self.rollout_times_ = np.linspace(case["t0"], case["t0"] + case["span"], len(x_roll_phys))
        self.rollout_states_ = x_roll_phys
        self.rollout_velocities_ = dx_roll_phys
        return self

    def equations(self, precision: int = 4) -> list[str]:
        """Format discovered sparse symbolic differential equations as human-readable strings."""
        if self.coefficients_ is None or self.feature_terms_ is None or self.symbols_ is None:
            raise RuntimeError("Call `fit(t, x)` before requesting `equations()`.")

        formatted = []
        for coord_idx, sym in enumerate(self.symbols_):
            col = self.coefficients_[:, coord_idx]
            terms_str = []
            for weight, term in zip(col, self.feature_terms_):
                if weight == 0:
                    continue
                sign = "-" if weight < 0 else "+"
                mag = f"{abs(float(weight)):.{precision}f}"
                piece = mag if term == sp.S.One else f"{mag}*{term}"
                terms_str.append((sign, piece))
            if not terms_str:
                rhs_str = "0"
            else:
                first_sign, first_piece = terms_str[0]
                rhs_str = f"-{first_piece}" if first_sign == "-" else first_piece
                for sign, piece in terms_str[1:]:
                    rhs_str += f" {sign} {piece}"
            formatted.append(f"d({sym})/dt = {rhs_str}")
        return formatted

    def print_equations(self, precision: int = 4) -> None:
        """Print the discovered ODE system to stdout."""
        for line in self.equations(precision=precision):
            print(line)

    def predict_derivative(self, x: np.ndarray) -> np.ndarray:
        """Evaluate discovered RHS ``dx/dt = Theta(x) @ Xi`` at query states ``x``."""
        if self.coefficients_ is None or self.library_fn_ is None:
            raise RuntimeError("Call `fit(t, x)` before calling `predict_derivative(x)`.")
        x_arr = np.asarray(x, dtype=np.float64)
        single = x_arr.ndim == 1
        if single:
            x_arr = x_arr[None, :]
        dx = self.library_fn_(x_arr) @ self.coefficients_
        return dx[0] if single else dx

    def simulate(
        self,
        x0: np.ndarray,
        t_eval: np.ndarray,
        *,
        method: str = "LSODA",
        rtol: float = 1e-7,
        atol: float = 1e-9,
    ) -> np.ndarray:
        """Integrate the discovered symbolic ODE from ``x0`` across ``t_eval``."""
        if self.coefficients_ is None:
            raise RuntimeError("Call `fit(t, x)` before calling `simulate(x0, t_eval)`.")
        t_arr = np.asarray(t_eval, dtype=np.float64).reshape(-1)
        y0 = np.asarray(x0, dtype=np.float64).reshape(-1)
        sol = solve_ivp(
            lambda _t, state: self.predict_derivative(state),
            (float(t_arr[0]), float(t_arr[-1])),
            y0=y0,
            t_eval=t_arr,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"Symbolic ODE simulation failed: {sol.message}")
        return sol.y.T
