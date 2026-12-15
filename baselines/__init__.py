"""Baseline equation discovery methods compared against FlowSINDy."""

from .deepmod import fit_deepmod, init_deepmod_worker
from .neural_sindy import (
    ReLUVelocityField,
    enumerate_stlsq_path,
    readout_neural_sindy,
    train_neural_sindy_batch,
)
from .rk4_sindy import fit_rk4_sindy
from .sindy_fd import fit_sindy_finite_differences

__all__ = [
    "ReLUVelocityField",
    "enumerate_stlsq_path",
    "fit_deepmod",
    "fit_rk4_sindy",
    "fit_sindy_finite_differences",
    "init_deepmod_worker",
    "readout_neural_sindy",
    "train_neural_sindy_batch",
]
