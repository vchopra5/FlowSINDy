"""Continuously Irregular MDBench 63-ODE Benchmark (4,725 Fits Across 5 Models).

Compares FlowSINDy against RK4-SINDy, SINDy (Finite Differences),
DeepMoD, and Neural SINDy (Nov 2026) across:
  - Sample counts: N in {120, 70, 20} strictly irregular Uniform(0, 8.0) observations
  - Noise levels : Clean, 40 dB (1%), 30 dB (3.16%), 20 dB (10%), 5 dB (56.2%)
  - Systems      : All 63 Strogatz nonlinear dynamical systems from MDBench

Usage (from FlowSINDy repository root):
  # Instant verification & summary table from saved results/all_scores.csv:
  python experiments/benchmark.py

  # Fast 4-system smoke test (~1-2 min):
  python experiments/benchmark.py --smoke

  # Replicate full 4,725-fit benchmark from scratch:
  python experiments/benchmark.py --recompute --regenerate-trajectories --workers 16
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.deepmod import fit_deepmod, init_deepmod_worker  # noqa: E402
from baselines.neural_sindy import readout_neural_sindy, train_neural_sindy_batch  # noqa: E402
from baselines.rk4_sindy import fit_rk4_sindy  # noqa: E402
from baselines.sindy_fd import fit_sindy_finite_differences  # noqa: E402
from experiments.dataset import (  # noqa: E402
    DEFAULT_MDBENCH_CACHE,
    DEFAULT_RESULTS_DIR,
    OBSERVATION_COUNTS,
    SNR_LEVELS,
    build_case_library,
    build_cases,
    build_irregular_trajectories,
    load_strogatz_definitions,
    snr_label,
)
from experiments.metrics import score_case, write_csv  # noqa: E402
from flowsindy.multiple_shooting import fit_multiple_shooting_batch  # noqa: E402
from flowsindy.sparse_regression import select_sparse_equation  # noqa: E402

MODEL_FLOWSINDY = "FlowSINDy"
MODEL_RK4 = "RK4-SINDy"
MODEL_FD = "SINDy (Finite Differences)"
MODEL_DEEPMOD = "DeepMoD"
MODEL_NSINDY = "Neural SINDy (Nov 2026)"
ALL_MODELS: tuple[str, ...] = (MODEL_FLOWSINDY, MODEL_RK4, MODEL_FD, MODEL_DEEPMOD, MODEL_NSINDY)


# ---------------------------------------------------------------------------
# Multiprocessing Worker Entry Points
# ---------------------------------------------------------------------------
def _flowsindy_readout_worker(job: tuple[dict[str, Any], np.ndarray, np.ndarray, Any]) -> dict[str, Any]:
    case, z_roll_norm, v_roll_norm, spec = job
    library_fn = build_case_library(case, {case["name"]: spec})
    with np.errstate(all="ignore"):
        x_phys = z_roll_norm * case["scale"] + case["mean"]
        dx_phys = v_roll_norm * (case["scale"] / case["span"])
        coef = select_sparse_equation(case, library_fn, library_fn(x_phys), dx_phys)
    return score_case(case, coef, spec, MODEL_FLOWSINDY)


def _rk4_sindy_worker(job: tuple[dict[str, Any], Any]) -> dict[str, Any]:
    case, spec = job
    library_fn = build_case_library(case, {case["name"]: spec})
    with np.errstate(all="ignore"):
        coef = fit_rk4_sindy(case, library_fn)
    return score_case(case, coef, spec, MODEL_RK4)


def _sindy_fd_worker(job: tuple[dict[str, Any], Any]) -> dict[str, Any]:
    case, spec = job
    library_fn = build_case_library(case, {case["name"]: spec})
    coef = fit_sindy_finite_differences(case, library_fn)
    return score_case(case, coef, spec, MODEL_FD)


def _deepmod_worker(job: tuple[dict[str, Any], Any, int]) -> dict[str, Any]:
    case, spec, max_steps = job
    library_fn = build_case_library(case, {case["name"]: spec})
    coef, completed, err_msg = fit_deepmod(case, spec, library_fn, max_iterations=max_steps)
    return score_case(case, coef, spec, MODEL_DEEPMOD, completed=completed, error_msg=err_msg)


def _neural_sindy_readout_worker(
    job: tuple[dict[str, Any], np.ndarray, np.ndarray, Any]
) -> dict[str, Any]:
    case, state_norm, rate_norm, spec = job
    library_fn = build_case_library(case, {case["name"]: spec})
    x_phys = state_norm * case["scale"] + case["mean"]
    dx_phys = rate_norm * case["scale"] / case["span"]
    with np.errstate(all="ignore"):
        coef, _ = readout_neural_sindy(case, library_fn, x_phys, dx_phys)
    ok = int(coef is not None and np.isfinite(coef).all())
    return score_case(case, coef, spec, MODEL_NSINDY, completed=ok)


# ---------------------------------------------------------------------------
# Benchmark Execution & Summary Reporting
# ---------------------------------------------------------------------------
def _load_existing_scores(
    scores_csv: Path,
    models_to_run: Sequence[str],
    observations: Sequence[int],
    *,
    recompute: bool,
) -> list[dict[str, Any]]:
    if not scores_csv.exists():
        return []

    rows: list[dict[str, Any]] = []
    obs_set = set(observations)
    with scores_csv.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if recompute and row["method"] in models_to_run and int(row["n_obs"]) in obs_set:
                continue
            row["n_obs"] = int(row["n_obs"])
            row["dim"] = int(row["dim"])
            row["derivative_nmse"] = float(row["derivative_nmse"])
            row["full_equation"] = int(row["full_equation"])
            row["partial_equation"] = int(row["partial_equation"])
            row["exact_terms"] = int(row["exact_terms"])
            row["term_f1"] = float(row["term_f1"])
            row["complexity"] = int(row["complexity"])
            row["fitness"] = float(row["fitness"])
            row["completed"] = int(row["completed"])
            rows.append(row)
    return rows


def run_benchmark_models(
    cases_by_n: dict[int, list[dict[str, Any]]],
    specs: dict[str, Any],
    out_dir: Path,
    models_to_run: Sequence[str],
    *,
    workers: int = 16,
    deepmod_steps: int = 1200,
    nsindy_epochs: int = 1000,
    recompute: bool = False,
) -> list[dict[str, Any]]:
    """Run all pending ``(N, SNR, ODE, Model)`` fits with incremental CSV checkpointing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    scores_csv = out_dir / "all_scores.csv"
    existing_rows = _load_existing_scores(
        scores_csv, models_to_run, list(cases_by_n.keys()), recompute=recompute
    )
    done = {(int(r["n_obs"]), r["snr"], r["system"], r["method"]) for r in existing_rows}
    all_rows = list(existing_rows)
    all_cases = [c for n in cases_by_n for c in cases_by_n[n]]

    # 1. FlowSINDy
    if MODEL_FLOWSINDY in models_to_run:
        pending = [c for c in all_cases if (c["n_obs"], c["snr_tag"], c["name"], MODEL_FLOWSINDY) not in done]
        if pending:
            t0 = time.perf_counter()
            by_key: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
            for c in pending:
                by_key[(c["n_obs"], c["dim"])].append(c)
            with ProcessPoolExecutor(max_workers=min(workers, 12)) as pool:
                for (n_obs, dim), group in sorted(by_key.items()):
                    batch_size = 256 if n_obs < 50 else 48
                    for start in range(0, len(group), batch_size):
                        sub = group[start : start + batch_size]
                        z_roll, v_roll = fit_multiple_shooting_batch(sub, device)
                        jobs = [(c, z_roll[i], v_roll[i], specs[c["name"]]) for i, c in enumerate(sub)]
                        for row in pool.map(_flowsindy_readout_worker, jobs, chunksize=8):
                            all_rows.append(row)
                            done.add((row["n_obs"], row["snr"], row["system"], row["method"]))
                    write_csv(scores_csv, all_rows)
                    print(
                        f"[{MODEL_FLOWSINDY}] N={n_obs} dim={dim} done "
                        f"({len(group)} cases, {time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    # 2. Neural SINDy (Nov 2026)
    if MODEL_NSINDY in models_to_run:
        pending = [c for c in all_cases if (c["n_obs"], c["snr_tag"], c["name"], MODEL_NSINDY) not in done]
        if pending:
            t0 = time.perf_counter()
            by_key = defaultdict(list)
            for c in pending:
                by_key[(c["n_obs"], c["dim"])].append(c)
            with ProcessPoolExecutor(max_workers=min(workers, 12)) as pool:
                for (n_obs, dim), group in sorted(by_key.items()):
                    batch_size = 64
                    for start in range(0, len(group), batch_size):
                        sub = group[start : start + batch_size]
                        states, slopes = train_neural_sindy_batch(sub, device, nsindy_epochs)
                        jobs = [(c, states[i], slopes[i], specs[c["name"]]) for i, c in enumerate(sub)]
                        for row in pool.map(_neural_sindy_readout_worker, jobs, chunksize=8):
                            all_rows.append(row)
                            done.add((row["n_obs"], row["snr"], row["system"], row["method"]))
                    write_csv(scores_csv, all_rows)
                    print(
                        f"[{MODEL_NSINDY}] N={n_obs} dim={dim} done "
                        f"({len(group)} cases, {time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    # 3. RK4-SINDy
    if MODEL_RK4 in models_to_run:
        pending = [c for c in all_cases if (c["n_obs"], c["snr_tag"], c["name"], MODEL_RK4) not in done]
        if pending:
            t0 = time.perf_counter()
            jobs_rk4 = [(c, specs[c["name"]]) for c in pending]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for idx, row in enumerate(pool.map(_rk4_sindy_worker, jobs_rk4, chunksize=2), 1):
                    all_rows.append(row)
                    done.add((row["n_obs"], row["snr"], row["system"], row["method"]))
                    if idx % 25 == 0 or idx == len(jobs_rk4):
                        write_csv(scores_csv, all_rows)
                        print(
                            f"[{MODEL_RK4}] {idx}/{len(jobs_rk4)} scored ({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )

    # 4. DeepMoD (Official PhIMaL/DeePyMoD)
    if MODEL_DEEPMOD in models_to_run:
        pending = [c for c in all_cases if (c["n_obs"], c["snr_tag"], c["name"], MODEL_DEEPMOD) not in done]
        if pending:
            t0 = time.perf_counter()
            jobs_dm = [(c, specs[c["name"]], deepmod_steps) for c in pending]
            with ProcessPoolExecutor(max_workers=workers, initializer=init_deepmod_worker) as pool:
                for idx, row in enumerate(pool.map(_deepmod_worker, jobs_dm, chunksize=1), 1):
                    all_rows.append(row)
                    done.add((row["n_obs"], row["snr"], row["system"], row["method"]))
                    if idx % 25 == 0 or idx == len(jobs_dm):
                        write_csv(scores_csv, all_rows)
                        print(
                            f"[{MODEL_DEEPMOD}] {idx}/{len(jobs_dm)} scored ({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )

    # 5. SINDy (Finite Differences)
    if MODEL_FD in models_to_run:
        pending = [c for c in all_cases if (c["n_obs"], c["snr_tag"], c["name"], MODEL_FD) not in done]
        if pending:
            t0 = time.perf_counter()
            jobs_fd = [(c, specs[c["name"]]) for c in pending]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for idx, row in enumerate(pool.map(_sindy_fd_worker, jobs_fd, chunksize=8), 1):
                    all_rows.append(row)
                    done.add((row["n_obs"], row["snr"], row["system"], row["method"]))
                    if idx % 105 == 0 or idx == len(jobs_fd):
                        write_csv(scores_csv, all_rows)
                        print(
                            f"[{MODEL_FD}] {idx}/{len(jobs_fd)} scored ({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )

    write_csv(scores_csv, all_rows)
    return all_rows


def summarize_results(
    rows: Sequence[dict[str, Any]],
    out_dir: Path,
    observations: Sequence[int] = OBSERVATION_COUNTS,
) -> list[dict[str, Any]]:
    """Aggregate median/IQR Derivative NMSE, full/partial equations recovered, and Term F1."""
    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["n_obs"]), row["snr"], row["method"])].append(row)

    snr_order = [snr_label(s) for s in SNR_LEVELS]
    summary: list[dict[str, Any]] = []

    for n_obs in observations:
        for snr_tag in snr_order:
            for method in ALL_MODELS:
                grp = grouped.get((n_obs, snr_tag, method), [])
                if not grp:
                    continue
                nmses = np.array([float(r["derivative_nmse"]) for r in grp], dtype=np.float64)
                full_rec = sum(int(r["full_equation"]) for r in grp)
                part_rec = sum(int(r["partial_equation"]) for r in grp)
                exact_sup = sum(int(r["exact_terms"]) for r in grp)
                mean_f1 = float(np.mean([float(r["term_f1"]) for r in grp]))
                mean_fit = float(np.mean([float(r["fitness"]) for r in grp]))
                comp_cnt = sum(int(r["completed"]) for r in grp)

                summary.append(
                    dict(
                        n_obs=n_obs,
                        snr=snr_tag,
                        method=method,
                        n_systems=len(grp),
                        median_derivative_nmse=float(np.median(nmses)),
                        q25_derivative_nmse=float(np.percentile(nmses, 25)),
                        q75_derivative_nmse=float(np.percentile(nmses, 75)),
                        equations_recovered=full_rec,
                        recovery_rate_pct=round(100.0 * full_rec / len(grp), 2),
                        partial_recovered=part_rec,
                        exact_support=exact_sup,
                        mean_term_f1=round(mean_f1, 4),
                        mean_mdbench_fitness=round(mean_fit, 4),
                        completed=comp_cnt,
                    )
                )

    write_csv(out_dir / "summary.csv", summary)

    print("\n" + "=" * 112)
    print(
        f"{'N':>4} | {'Noise':<6} | {'Model':<26} | {'Med. Deriv NMSE':>15} | "
        f"{'Recovered (/N_sys)':>18} | {'Partial':>7} | {'Term F1':>7}"
    )
    print("-" * 112)
    for s in summary:
        rec_str = f"{s['equations_recovered']}/{s['n_systems']} ({s['recovery_rate_pct']:5.1f}%)"
        print(
            f"{s['n_obs']:>4} | {s['snr']:<6} | {s['method']:<26} | "
            f"{s['median_derivative_nmse']:>15.6f} | {rec_str:>18} | "
            f"{s['partial_recovered']:>7} | {s['mean_term_f1']:>7.3f}"
        )
    print("=" * 112, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_DIR, help="Output directory (default: results/)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_MDBENCH_CACHE, help="MDBench reference ODE cache")
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel CPU workers")
    parser.add_argument("--observations", type=int, nargs="+", default=list(OBSERVATION_COUNTS), help="Sample counts N")
    parser.add_argument("--smoke", action="store_true", help="Fast 4-system smoke test (1 per state dimension)")
    parser.add_argument("--recompute", action="store_true", help="Recompute selected --models from scratch")
    parser.add_argument(
        "--regenerate-trajectories",
        action="store_true",
        help="Re-integrate continuous irregular trajectories via LSODA instead of loading cached npz",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=list(ALL_MODELS),
        help="Subset of models to evaluate",
    )
    args = parser.parse_args()

    out_dir = args.output / "smoke" if args.smoke else args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = tuple(args.observations)

    eq_defs, specs = load_strogatz_definitions(args.cache_dir)
    if args.smoke:
        picked = {}
        for target_dim in (1, 2, 3, 4):
            name = next(k for k in sorted(eq_defs) if eq_defs[k]["dim"] == target_dim)
            picked[name] = eq_defs[name]
        eq_defs = picked

    traj_cache = (
        out_dir / "smoke_trajectories.npz"
        if args.smoke
        else args.output / "irregular_trajectories.npz"
    )
    print(
        f"Loading/generating strictly irregular continuous-time trajectories ({len(eq_defs)} ODEs)...",
        flush=True,
    )
    trajectories = build_irregular_trajectories(
        traj_cache,
        eq_defs,
        counts,
        force_regenerate=(args.regenerate_trajectories or args.smoke),
    )

    snr_list = (None, 40, 5) if args.smoke else SNR_LEVELS
    cases_by_n = {
        n: [c for snr in snr_list for c in build_cases(eq_defs, trajectories, n, snr, cache_dir=args.cache_dir)]
        for n in counts
    }

    rows = run_benchmark_models(
        cases_by_n,
        specs,
        out_dir,
        models_to_run=tuple(args.models),
        workers=min(args.workers, 4) if args.smoke else args.workers,
        deepmod_steps=300 if args.smoke else 1200,
        nsindy_epochs=200 if args.smoke else 1000,
        recompute=(args.recompute or args.smoke),
    )
    summarize_results(rows, out_dir, observations=counts)


if __name__ == "__main__":
    main()
