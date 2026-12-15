"""Ablation study for FlowSINDy on continuously irregular MDBench 63-ODE splits (N=120).

Evaluates 8 controlled variants across Clean, 40 dB, 30 dB, 20 dB, and 5 dB noise:
  1. FlowSINDy (Full)             : Learnable shooting states z_{0:n-1}, continuation
                                    beta=(1, 10, 100, 1000), validation-selected lambda
  2. Fixed shooting states (z = y): Shooting states pinned to noisy observations
  3. Single shooting              : Strict single rollout from z_0 across [t_0, t_{n-1}]
  4. Fixed Beta (beta = 1000)     : Constant high continuity penalty (no homotopy warmup)
  5. Fixed Beta (beta = 100)      : Constant medium-high continuity penalty
  6. Fixed Beta (beta = 10)       : Constant medium-low continuity penalty
  7. Fixed Beta (beta = 1)        : Constant loose continuity penalty (no tightening)
  8. No regularization (lambda=0) : Learnable shooting states + homotopy without weight prior

Usage (from FlowSINDy repository root):
  # Instant verification & summary table from saved results/ablation_scores.csv:
  python experiments/ablations.py

  # Recompute all 2,520 ablation fits from scratch:
  python experiments/ablations.py --recompute --workers 12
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

from experiments.dataset import (  # noqa: E402
    DEFAULT_MDBENCH_CACHE,
    DEFAULT_RESULTS_DIR,
    SNR_LEVELS,
    build_case_library,
    build_cases,
    build_irregular_trajectories,
    load_strogatz_definitions,
    snr_label,
)
from experiments.metrics import score_case, write_csv  # noqa: E402
from flowsindy.integration import verify_single_shooting_jacobian  # noqa: E402
from flowsindy.multiple_shooting import (  # noqa: E402
    ALL_ABLATION_VARIANTS,
    fit_ablation_variant_batch,
)
from flowsindy.sparse_regression import select_sparse_equation  # noqa: E402

ABLATION_COUNTS: tuple[int, ...] = (120,)


def _ablation_readout_worker(
    job: tuple[dict[str, Any], np.ndarray, np.ndarray, Any, str]
) -> dict[str, Any]:
    case, z_roll_norm, v_roll_norm, spec, variant_name = job
    library_fn = build_case_library(case, {case["name"]: spec})
    with np.errstate(all="ignore"):
        x_phys = z_roll_norm * case["scale"] + case["mean"]
        dx_phys = v_roll_norm * (case["scale"] / case["span"])
        coef = select_sparse_equation(case, library_fn, library_fn(x_phys), dx_phys)
    return score_case(case, coef, spec, variant_name)


def summarize_ablations(
    rows: Sequence[dict[str, Any]],
    out_dir: Path,
    counts: Sequence[int] = ABLATION_COUNTS,
    snrs: Sequence[int | None] = SNR_LEVELS,
) -> list[dict[str, Any]]:
    """Aggregate per-variant median/IQR Derivative NMSE, recovered equations, and Term F1."""
    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["n_obs"]), row["snr"], row["method"])].append(row)

    summary: list[dict[str, Any]] = []
    for n_obs in counts:
        for snr in snrs:
            stag = snr_label(snr)
            for variant in ALL_ABLATION_VARIANTS:
                grp = grouped.get((n_obs, stag, variant), [])
                if not grp:
                    continue
                nmses = np.array([float(r["derivative_nmse"]) for r in grp], dtype=np.float64)
                full_rec = sum(int(r["full_equation"]) for r in grp)
                part_rec = sum(int(r["partial_equation"]) for r in grp)
                exact_sup = sum(int(r["exact_terms"]) for r in grp)
                mean_f1 = float(np.mean([float(r["term_f1"]) for r in grp]))
                mean_fit = float(np.mean([float(r["fitness"]) for r in grp]))

                summary.append(
                    dict(
                        n_obs=n_obs,
                        snr=stag,
                        variant=variant,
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
                    )
                )

    write_csv(out_dir / "ablation_summary.csv", summary)

    print("\n" + "=" * 116)
    print(
        f"{'N':>4} | {'Noise':<6} | {'Ablation Variant':<32} | {'Med. Deriv NMSE':>15} | "
        f"{'Recovered (/63)':>17} | {'Partial':>7} | {'Term F1':>7}"
    )
    print("-" * 116)
    for s in summary:
        rec_str = f"{s['equations_recovered']}/{s['n_systems']} ({s['recovery_rate_pct']:5.1f}%)"
        print(
            f"{s['n_obs']:>4} | {s['snr']:<6} | {s['variant']:<32} | "
            f"{s['median_derivative_nmse']:>15.6f} | {rec_str:>17} | "
            f"{s['partial_recovered']:>7} | {s['mean_term_f1']:>7.3f}"
        )
    print("=" * 116, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_DIR, help="Output directory (default: results/)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_MDBENCH_CACHE, help="MDBench reference ODE cache")
    parser.add_argument("--workers", type=int, default=12, help="Number of parallel CPU workers")
    parser.add_argument("--observations", type=int, nargs="+", default=list(ABLATION_COUNTS), help="Sample counts N")
    parser.add_argument("--smoke", action="store_true", help="Fast 4-system smoke test across Clean & 40 dB")
    parser.add_argument("--recompute", action="store_true", help="Recompute all ablation variants from scratch")
    args = parser.parse_args()

    counts = tuple(args.observations)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.output / "smoke" if args.smoke else args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Verifying analytical single-shooting chain-rule sensitivities...", flush=True)
    verify_single_shooting_jacobian(device)
    print("Jacobian check passed (< 1e-6 relative error vs central finite differences).", flush=True)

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
    trajectories = build_irregular_trajectories(
        traj_cache, eq_defs, counts, force_regenerate=args.smoke
    )

    snr_list = (None, 40) if args.smoke else SNR_LEVELS
    scores_path = out_dir / "ablation_scores.csv"
    existing_rows: list[dict[str, Any]] = []
    if scores_path.exists() and not (args.recompute or args.smoke):
        with scores_path.open("r", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if int(row["n_obs"]) not in counts:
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
                existing_rows.append(row)

    done = {(r["n_obs"], r["snr"], r["system"], r["method"]) for r in existing_rows}
    all_rows = list(existing_rows)

    all_cases = [
        c
        for n_obs in counts
        for snr in snr_list
        for c in build_cases(eq_defs, trajectories, n_obs, snr, cache_dir=args.cache_dir)
    ]

    t0 = time.perf_counter()
    workers = min(args.workers, 4) if args.smoke else args.workers
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for variant in ALL_ABLATION_VARIANTS:
            pending = [
                c for c in all_cases if (c["n_obs"], c["snr_tag"], c["name"], variant) not in done
            ]
            if not pending:
                continue

            by_key: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
            for c in pending:
                by_key[(c["n_obs"], c["dim"])].append(c)

            vt0 = time.perf_counter()
            jobs = []
            for (n_obs, _dim), grp in sorted(by_key.items()):
                batch_size = 256 if n_obs < 50 else 32
                for start in range(0, len(grp), batch_size):
                    sub = grp[start : start + batch_size]
                    z_roll, v_roll = fit_ablation_variant_batch(sub, variant, device)
                    for i, c in enumerate(sub):
                        jobs.append((c, z_roll[i], v_roll[i], specs[c["name"]], variant))

            for row in pool.map(_ablation_readout_worker, jobs, chunksize=max(1, len(jobs) // workers)):
                all_rows.append(row)
                done.add((row["n_obs"], row["snr"], row["system"], row["method"]))
            write_csv(scores_path, all_rows)
            print(
                f"[{variant}] {len(jobs)}/{len(jobs)} new fits scored ({time.perf_counter() - vt0:.1f}s)",
                flush=True,
            )

    write_csv(scores_path, all_rows)
    print(f"Total ablation rows saved: {len(all_rows)} ({time.perf_counter() - t0:.1f}s).", flush=True)
    summarize_ablations(all_rows, out_dir, counts=counts, snrs=snr_list)


if __name__ == "__main__":
    main()
