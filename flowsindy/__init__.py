"""FlowSINDy: Learnable Multiple-Shooting Sine Neural ODE for Sparse Equation Discovery."""

from .gauss_newton import (
    DEFAULT_CONTINUATION_SCHEDULE,
    solve_fixed_states_gauss_newton,
    solve_multiple_shooting_gauss_newton,
    solve_single_shooting_gauss_newton,
)
from .integration import (
    autonomous_rk4_rollout,
    cubic_hermite_weights,
    dictionary_rk4_step,
    evaluate_rollout_at_times,
    rk4_advance_with_sensitivities,
    single_shooting_rollout_with_sensitivities,
    verify_single_shooting_jacobian,
)
from .multiple_shooting import (
    ALL_ABLATION_VARIANTS,
    DEFAULT_REGULARIZATION_GRID,
    DENSE_ROLLOUT_POINTS,
    fit_ablation_variant_batch,
    fit_multiple_shooting_batch,
)
from .neural_ode import FLOW_DTYPE, SineVelocityField
from .sparse_regression import (
    COMPLEXITY_PENALTY,
    EQUATION_RIDGES,
    THRESHOLDS,
    FlowSINDy,
    build_augmented_library,
    build_default_library_np,
    build_default_library_torch,
    compile_symbolic_term,
    default_symbolic_terms,
    select_sparse_equation,
    stlsq_ridge_allow_empty,
    validation_rollout_errors,
)

__all__ = [
    "ALL_ABLATION_VARIANTS",
    "COMPLEXITY_PENALTY",
    "DEFAULT_CONTINUATION_SCHEDULE",
    "DEFAULT_REGULARIZATION_GRID",
    "DENSE_ROLLOUT_POINTS",
    "EQUATION_RIDGES",
    "FLOW_DTYPE",
    "FlowSINDy",
    "SineVelocityField",
    "THRESHOLDS",
    "autonomous_rk4_rollout",
    "build_augmented_library",
    "build_default_library_np",
    "build_default_library_torch",
    "compile_symbolic_term",
    "cubic_hermite_weights",
    "default_symbolic_terms",
    "dictionary_rk4_step",
    "evaluate_rollout_at_times",
    "fit_ablation_variant_batch",
    "fit_multiple_shooting_batch",
    "rk4_advance_with_sensitivities",
    "select_sparse_equation",
    "single_shooting_rollout_with_sensitivities",
    "solve_fixed_states_gauss_newton",
    "solve_multiple_shooting_gauss_newton",
    "solve_single_shooting_gauss_newton",
    "stlsq_ridge_allow_empty",
    "validation_rollout_errors",
    "verify_single_shooting_jacobian",
]
