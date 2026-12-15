"""Continuously irregular MDBench 63-ODE dataset loader and LSODA trajectory generator.

Unlike uniform-grid subsampling, interior observation timestamps t_1 < ... < t_{N-2}
are sampled directly in continuous float64 time from Uniform(0, T_TRAIN) (with endpoints
0.0 and T_TRAIN = 8.0) and integrated via adaptive LSODA at exact observation instants.
"""

from __future__ import annotations

import runpy
import subprocess
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flowsindy.sparse_regression import (  # noqa: E402
    build_augmented_library,
    compile_symbolic_term,
    default_symbolic_terms,
)

MDBENCH_RAW_URL = "https://raw.githubusercontent.com/gryaklab/mdbench/main"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_MDBENCH_CACHE = DEFAULT_RESULTS_DIR / "mdbench_cache"

OBSERVATION_COUNTS: tuple[int, ...] = (120, 70, 20)
SNR_LEVELS: tuple[int | None, ...] = (None, 40, 30, 20, 5)
T_TRAIN: float = 8.0  # First 80% of MDBench's [0, 10] horizon (final 20% held out for testing)
MIN_DT: float = 1e-6


def condition_label(n_obs: int, snr: int | None) -> str:
    """Format human-readable condition string, e.g. ``'Irregular 120 · SNR 40'``."""
    tag = "Clean" if snr is None else f"SNR {snr}"
    return f"Irregular {n_obs} · {tag}"


def snr_label(snr: int | None) -> str:
    """Format compact SNR tag, e.g. ``'Clean'`` or ``'40dB'``."""
    return "Clean" if snr is None else f"{snr}dB"


def ensure_mdbench_data(cache_dir: Path = DEFAULT_MDBENCH_CACHE) -> Path:
    """Ensure MDBench's 63 Strogatz ODE definitions and clean reference trajectories exist."""
    source_dir = cache_dir / "source"
    data_dir = cache_dir / "data" / "ode"
    source_dir.mkdir(parents=True, exist_ok=True)

    upstream_files = (
        "scripts/generate_ode.py",
        "scripts/strogatz_ode.py",
        "mdbench/data_loader.py",
        "mdbench/metrics.py",
    )
    for rel_path in upstream_files:
        dst = source_dir / Path(rel_path).name
        if not dst.exists():
            req = urllib.request.Request(
                f"{MDBENCH_RAW_URL}/{rel_path}", headers={"User-Agent": "python"}
            )
            dst.write_bytes(urllib.request.urlopen(req, timeout=20).read())

    if not data_dir.exists() or len(list(data_dir.iterdir())) < 63:
        subprocess.run(
            [sys.executable, str(source_dir / "generate_ode.py"), "--save_dir", str(data_dir)],
            check=True,
        )
    return data_dir


def parse_symbolic_specification(
    eq_spec: dict[str, Any],
) -> tuple[tuple[sp.Symbol, ...], np.ndarray, list[sp.Expr]]:
    """Parse ground-truth SymPy symbols, coefficient matrix, and extra non-polynomial terms."""
    symbols = sp.symbols(f"x_0:{eq_spec['dim']}")
    parameters = sp.symbols(f"c_0:{len(eq_spec['consts'][0])}")
    constants = [sp.Rational(str(val)) for val in eq_spec["consts"][0]]
    equations = [
        sp.expand(sp.sympify(expr).subs(dict(zip(parameters, constants))))
        for expr in eq_spec["eq"].split("|")
    ]

    coord_terms = []
    for eq in equations:
        coeffs: dict[sp.Expr, sp.Expr] = defaultdict(lambda: sp.S.Zero)
        for term in sp.Add.make_args(eq):
            coeff, feature = term.as_independent(*symbols)
            coeffs[feature] += coeff
        coord_terms.append({feat: val for feat, val in coeffs.items() if val != 0})

    base_terms = default_symbolic_terms(symbols)
    extra_terms = sorted(
        set().union(*(set(part) for part in coord_terms)) - set(base_terms), key=str
    )
    true_coefficients = np.array(
        [[float(part.get(term, 0)) for part in coord_terms] for term in (*base_terms, *extra_terms)]
    )
    return symbols, true_coefficients, extra_terms


def build_case_library(
    case: dict[str, Any],
    specs: dict[str, tuple[tuple[sp.Symbol, ...], np.ndarray, list[sp.Expr]]],
) -> Callable[[np.ndarray], np.ndarray]:
    """Build the NumPy candidate basis library ``Theta(x)`` for a benchmark ODE case."""
    symbols, _, extra_terms = specs[case["name"]]
    compiled_extra = [compile_symbolic_term(term, symbols) for term in extra_terms]
    return build_augmented_library(compiled_extra, np)


def load_strogatz_definitions(
    cache_dir: Path = DEFAULT_MDBENCH_CACHE,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, tuple[tuple[sp.Symbol, ...], np.ndarray, list[sp.Expr]]],
]:
    """Load all 63 Strogatz ODE definitions and their parsed symbolic specifications."""
    ensure_mdbench_data(cache_dir)
    raw_equations = runpy.run_path(str(cache_dir / "source" / "strogatz_ode.py"))["equations"]
    eq_defs: dict[str, dict[str, Any]] = {}
    specs: dict[str, tuple[tuple[sp.Symbol, ...], np.ndarray, list[sp.Expr]]] = {}
    for eq_dict in raw_equations:
        key = eq_dict["name"].lower().replace(" ", "-")
        eq_defs[key] = eq_dict
        specs[key] = parse_symbolic_specification(eq_dict)
    return eq_defs, specs


def _compile_ode_rhs(eq_dict: dict[str, Any]) -> Callable[[float, np.ndarray], np.ndarray]:
    """Compile a Strogatz ODE specification into a float64 ``rhs(t, x)`` function for LSODA."""
    dim = eq_dict["dim"]
    consts = eq_dict["consts"][0]
    const_syms = sp.symbols([f"c_{i}" for i in range(len(consts))])
    var_syms = sp.symbols([f"x_{i}" for i in range(dim)])
    subs_map = dict(zip(const_syms, consts))
    exprs = [sp.sympify(part).subs(subs_map) for part in eq_dict["eq"].split("|")]
    funcs = [sp.lambdify(var_syms, expr, "numpy") for expr in exprs]

    def rhs(_t: float, x: np.ndarray) -> np.ndarray:
        return np.array([float(f(*x)) for f in funcs], dtype=np.float64)

    return rhs


def build_irregular_trajectories(
    cache_path: Path,
    eq_defs: dict[str, dict[str, Any]],
    counts: Sequence[int] = OBSERVATION_COUNTS,
    *,
    force_regenerate: bool = False,
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    """Integrate all ODEs directly at continuous ``Uniform(0, T_TRAIN)`` timestamps via LSODA."""
    cached_arrays: dict[str, np.ndarray] = {}
    if cache_path.exists() and not force_regenerate:
        loaded = np.load(cache_path, allow_pickle=False)
        cached_arrays = {k: loaded[k] for k in loaded.files}
        expected_keys = {
            f"{name}__{n}__{field}"
            for name in eq_defs
            for n in counts
            for field in ("t", "u")
        }
        if expected_keys.issubset(set(cached_arrays)):
            return {
                (name, n): (cached_arrays[f"{name}__{n}__t"], cached_arrays[f"{name}__{n}__u"])
                for name in sorted(eq_defs)
                for n in counts
            }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(cached_arrays) if not force_regenerate else {}
    trajectories: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    for idx, name in enumerate(sorted(eq_defs)):
        eq_dict = eq_defs[name]
        rhs = None
        y0 = np.asarray(eq_dict["init"][0], dtype=np.float64)
        for n in counts:
            key_t, key_u = f"{name}__{n}__t", f"{name}__{n}__u"
            if key_t in payload and key_u in payload:
                trajectories[(name, n)] = (payload[key_t], payload[key_u])
                continue

            if rhs is None:
                rhs = _compile_ode_rhs(eq_dict)
            rng_t = np.random.default_rng([20261214, idx, n])
            while True:
                inner = np.sort(rng_t.uniform(0.0, T_TRAIN, size=n - 2))
                t_obs = np.r_[0.0, inner, T_TRAIN]
                if np.min(np.diff(t_obs)) >= MIN_DT:
                    break

            sol = solve_ivp(
                rhs,
                (0.0, T_TRAIN),
                y0=y0,
                t_eval=t_obs,
                method="LSODA",
                rtol=1e-8,
                atol=1e-10,
                first_step=1e-6,
                min_step=1e-10,
            )
            if not sol.success or sol.y.shape != (eq_dict["dim"], n):
                raise RuntimeError(f"ODE integration failed for {name} (N={n}): {sol.message}")

            u_clean = sol.y.T.astype(np.float64)
            if not np.isfinite(u_clean).all():
                raise RuntimeError(f"Non-finite states encountered in {name} (N={n})")

            payload[key_t] = t_obs
            payload[key_u] = u_clean
            trajectories[(name, n)] = (t_obs, u_clean)

    np.savez(cache_path, **payload)
    return trajectories


def build_cases(
    eq_defs: dict[str, dict[str, Any]],
    trajectories: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]],
    n_obs: int,
    snr: int | None,
    *,
    draw: int = 0,
    cache_dir: Path = DEFAULT_MDBENCH_CACHE,
) -> list[dict[str, Any]]:
    """Construct irregular fit/validation splits and held-out test sets across all 63 ODEs."""
    data_dir = cache_dir / "data" / "ode"
    cases: list[dict[str, Any]] = []

    for idx, name in enumerate(sorted(eq_defs)):
        t_obs, u_clean_obs = trajectories[(name, n_obs)]
        diffs = np.diff(t_obs)
        if np.allclose(diffs, diffs[0], rtol=1e-3, atol=1e-6):
            raise AssertionError(f"Uniform grid detected in {name}; expected continuous irregular times.")

        # Final 20% clean test trajectory t in (8.0, 10.0] from MDBench reference
        with np.load(data_dir / name / f"{name}.npz") as ref_npz:
            t_ref = ref_npz["t"].astype(np.float64)
            u_ref = ref_npz["u"].astype(np.float64)
            du_ref = ref_npz["du"].astype(np.float64)
        n_test = int(len(t_ref) * 0.2)
        u_test = u_ref[-n_test:]
        du_test = du_ref[-n_test:]

        if snr is None:
            u_obs = u_clean_obs.copy()
        else:
            # MDBench multiplicative Gaussian sensor noise: sigma = 10^(-SNR / 20)
            rng_noise = np.random.default_rng([31415, draw, idx, n_obs])
            eps = rng_noise.standard_normal(u_clean_obs.shape)
            u_obs = u_clean_obs * (1.0 + (10.0 ** (-float(snr) / 20.0)) * eps)

        n_val = max(4, n_obs // 5)
        rng_val = np.random.default_rng([5000, draw, idx, n_obs])
        hold_ix = np.sort(rng_val.choice(np.arange(1, n_obs - 1), size=n_val, replace=False))
        fit_ix = np.setdiff1d(np.arange(n_obs), hold_ix)

        t_fit, x_fit = t_obs[fit_ix], u_obs[fit_ix]
        t_val, x_val = t_obs[hold_ix], u_obs[hold_ix]

        cases.append(
            dict(
                name=name,
                dim=u_clean_obs.shape[-1],
                seed=73 + idx + 1000 * draw,
                draw=draw,
                n_obs=n_obs,
                noise=snr,
                condition=condition_label(n_obs, snr),
                snr_tag=snr_label(snr),
                t0=float(t_fit[0]),
                span=float(t_fit[-1] - t_fit[0]),
                t_fit=t_fit,
                x_fit=x_fit,
                t_val=t_val,
                x_val=x_val,
                mean=x_fit.mean(axis=0),
                scale=np.maximum(x_fit.std(axis=0), 1e-5),
                u_test=u_test,
                du_test=du_test,
            )
        )
    return cases
