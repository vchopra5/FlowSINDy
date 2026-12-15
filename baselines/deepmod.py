"""DeepMoD baseline using the upstream PhIMaL/DeePyMoD trainer.

Reference:
    Both, G.-J., Choudhury, S., Sens, P., & Kusters, R. (2021).
    DeepMoD: Deep learning for model discovery in noisy data.
    Journal of Computational Physics, 428, 109985.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

from flowsindy.sparse_regression import build_augmented_library, compile_symbolic_term

_VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
if (_VENDOR_DIR / "deepymod").exists() and str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

from deepymod import DeepMoD, Library  # noqa: E402
from deepymod.model.constraint import Ridge  # noqa: E402
from deepymod.model.func_approx import NN  # noqa: E402
from deepymod.model.sparse_estimators import Threshold  # noqa: E402
from deepymod.training.sparsity_scheduler import TrainTestPeriodic  # noqa: E402

_TRAIN_DEEPYMOD = importlib.import_module("deepymod.training.training")


class _SilentLogger:
    """Suppress TensorBoard disk logging while preserving scheduler checkpoint directory."""

    def __init__(self, exp_id: str | None, log_dir: str | None) -> None:
        self.log_dir = log_dir

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def close(self, model: Any) -> None:
        pass


class _FullBatch(tuple):
    """Single-batch container compatible with DeePyMoD's DataLoader interface."""

    device = torch.device("cpu")


class _MDBenchDeepMoDLibrary(Library):
    """Normalized autograd candidate library for DeePyMoD."""

    def __init__(
        self,
        case: dict[str, Any],
        spec: tuple[Any, np.ndarray, list[Any]],
        library_np_fn: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        super().__init__()
        symbols, _, extra_terms = spec
        compiled_extra = [compile_symbolic_term(term, symbols) for term in extra_terms]
        self.design_torch = build_augmented_library(compiled_extra, torch)
        self.mean = torch.as_tensor(case["mean"], dtype=torch.float32)
        self.scale = torch.as_tensor(case["scale"], dtype=torch.float32)

        raw_features = library_np_fn(case["x_fit"])
        self.feature_scale = torch.as_tensor(
            np.sqrt(np.mean(raw_features**2, axis=0)).clip(1e-8), dtype=torch.float32
        )

    def library(
        self, inputs: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        prediction, coordinates = inputs
        features = self.design_torch(prediction * self.scale + self.mean) / self.feature_scale
        derivatives = [
            torch.autograd.grad(component.sum(), coordinates, create_graph=True)[0]
            for component in prediction.unbind(-1)
        ]
        return derivatives, [features] * prediction.shape[-1]


def init_deepmod_worker() -> None:
    """Configure single-threaded PyTorch and silence convergence warnings in worker processes."""
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*torch.qr is deprecated.*")
    _TRAIN_DEEPYMOD.Logger = _SilentLogger


def fit_deepmod(
    case: dict[str, Any],
    spec: tuple[Any, np.ndarray, list[Any]],
    library_np_fn: Callable[[np.ndarray], np.ndarray],
    *,
    max_iterations: int = 1200,
) -> tuple[np.ndarray, int, str]:
    """Fit DeepMoD on a single trajectory case and return ``(coefficients, completed, error_msg)``."""
    _TRAIN_DEEPYMOD.Logger = _SilentLogger
    torch.manual_seed(int(case["seed"]))

    fit_time = torch.tensor(
        (case["t_fit"] - case["t0"])[:, None] / case["span"], dtype=torch.float32
    )
    val_time = torch.tensor(
        (case["t_val"] - case["t0"])[:, None] / case["span"], dtype=torch.float32
    )
    fit_state = torch.tensor(
        (case["x_fit"] - case["mean"]) / case["scale"], dtype=torch.float32
    )
    val_state = torch.tensor(
        (case["x_val"] - case["mean"]) / case["scale"], dtype=torch.float32
    )

    feature_library = _MDBenchDeepMoDLibrary(case, spec, library_np_fn)
    network = NN(1, [30] * 4, case["dim"])
    model = DeepMoD(network, feature_library, Threshold(0.5), Ridge())
    optimizer = torch.optim.Adam(
        model.parameters(), betas=(0.99, 0.99), amsgrad=True, lr=0.001
    )

    error_msg = ""
    completed = 1
    try:
        with tempfile.TemporaryDirectory(prefix="deepymod-") as folder:
            _TRAIN_DEEPYMOD.train(
                model,
                _FullBatch(((fit_time, fit_state),)),
                _FullBatch(((val_time, val_state),)),
                optimizer,
                TrainTestPeriodic(periodicity=50, patience=200, delta=1e-5),
                log_dir=folder + os.sep,
                max_iterations=max_iterations,
                write_iterations=50,
                patience=100,
                delta=1e-3,
            )
        _, derivatives, features = model(fit_time)
        model.constraint.sparsity_masks = model.sparse_estimator(features, derivatives)

        # Allow individual coordinates to prune cleanly to 0 when all features fall below 0.5
        if any(not bool(mask.any()) for mask in model.constraint.sparsity_masks):
            coef_cols = []
            for mask, dt, theta in zip(model.constraint.sparsity_masks, derivatives, features):
                if not bool(mask.any()):
                    coef_cols.append(torch.zeros((theta.shape[1], 1), dtype=torch.float32))
                else:
                    sub = theta[:, mask]
                    col_norm = torch.norm(sub, dim=0)
                    reg = torch.diag(np.sqrt(1e-3) * col_norm)
                    aug_x = torch.cat((sub, reg), dim=0)
                    aug_y = torch.cat((dt, torch.zeros((sub.shape[1], 1))), dim=0)
                    q_mat, r_mat = torch.linalg.qr(aug_x, mode="reduced")
                    c_sub = torch.linalg.solve_triangular(r_mat, q_mat.T @ aug_y, upper=True)
                    col = torch.zeros((theta.shape[1], 1), dtype=torch.float32)
                    col[mask] = c_sub
                    coef_cols.append(col)
            scaled = torch.cat(coef_cols, dim=1)
        else:
            model.constraint((derivatives, features))
            scaled = torch.cat(model.constraint_coeffs(scaled=False, sparse=True), dim=1)

        coef = scaled.detach().numpy() / feature_library.feature_scale.numpy()[:, None]
        coef = coef * case["scale"][None, :] / case["span"]
        if not np.isfinite(coef).all():
            raise FloatingPointError("Nonfinite DeepMoD coefficients")
    except Exception as exc:  # noqa: BLE001
        error_msg = f"{type(exc).__name__}: {exc}"
        coef = np.zeros_like(spec[1])
        completed = 0

    return coef, completed, error_msg
