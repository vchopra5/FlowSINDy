"""Neural SINDy baseline (Jeon, Lee, & Byun, Nonlinear Dynamics, Nov 2026).

Reference:
    Jeon, M. J., Lee, D., & Byun, J. H. (2026).
    Neural SINDy: robust discovery of governing equations using neural ODEs
    and sparse identification. Nonlinear Dynamics (DOI: 10.1007/s11071-026-13122-2).
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import torch

from flowsindy.sparse_regression import validation_rollout_errors


class ReLUVelocityField(torch.nn.Module):
    """Batched 2-hidden-layer ReLU MLP ``dim -> 256 -> 256 -> dim`` for one-step RK4 Neural ODE."""

    def __init__(
        self, seeds: Sequence[int], state_dim: int, device: torch.device, width: int = 256
    ) -> None:
        super().__init__()
        generators = [torch.Generator().manual_seed(int(seed)) for seed in seeds]
        self.weights = torch.nn.ParameterList()
        self.biases = torch.nn.ParameterList()

        for n_in, n_out in ((state_dim, width), (width, width), (width, state_dim)):
            bound = n_in**-0.5
            weight_batch = torch.stack(
                [torch.empty(n_in, n_out).uniform_(-bound, bound, generator=g) for g in generators]
            ).to(device)
            bias_batch = torch.stack(
                [torch.empty(1, n_out).uniform_(-bound, bound, generator=g) for g in generators]
            ).to(device)
            self.weights.append(torch.nn.Parameter(weight_batch))
            self.biases.append(torch.nn.Parameter(bias_batch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for weights, bias in zip(self.weights[:-1], self.biases[:-1]):
            x = (torch.bmm(x, weights) + bias).relu()
        return torch.bmm(x, self.weights[-1]) + self.biases[-1]


def _rk4_step(field: ReLUVelocityField, state: torch.Tensor, dt: torch.Tensor | float) -> torch.Tensor:
    k1 = field(state)
    k2 = field(state + dt * k1 / 2.0)
    k3 = field(state + dt * k2 / 2.0)
    k4 = field(state + dt * k3)
    return state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def train_neural_sindy_batch(
    cases: Sequence[dict[str, Any]],
    device: torch.device | str | None = None,
    epochs: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Train batched ReLU Neural ODEs for ``epochs`` AdamW steps on irregular ``dt_i`` transitions."""
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    model = ReLUVelocityField([case["seed"] for case in cases], cases[0]["dim"], dev)
    times = np.stack([(case["t_fit"] - case["t0"]) / case["span"] for case in cases])
    t = torch.tensor(times, dtype=torch.float32, device=dev)
    obs = torch.tensor(
        np.stack([(case["x_fit"] - case["mean"]) / case["scale"] for case in cases]),
        dtype=torch.float32,
        device=dev,
    )
    dt = t.diff(dim=1)[..., None]

    on_cuda = dev.type == "cuda"
    lr = torch.zeros((), device=dev) if on_cuda else 0.001
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, fused=on_cuda, capturable=on_cuda
    )

    def update() -> None:
        optimizer.zero_grad(set_to_none=True)
        estimated = _rk4_step(model, obs[:, :-1], dt)
        loss = (estimated - obs[:, 1:]).square().mean(dim=(1, 2)).sum()
        loss.backward()
        optimizer.step()

    if on_cuda:
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            update()
            for opt_state in optimizer.state.values():
                for buf in opt_state.values():
                    buf.zero_()
        torch.cuda.current_stream().wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update()
        lr.fill_(0.001)
        for _ in range(epochs):
            graph.replay()
    else:
        for _ in range(epochs):
            update()

    with torch.no_grad():
        is_clean = np.array([c["noise"] is None for c in cases])
        if is_clean.all():
            states = obs
        else:
            # Roll out once from z_0 across [0, 1] and sample at observed timestamps
            state = obs[:, :1]
            path = [state]
            for _ in range(512):
                state = _rk4_step(model, state, 1.0 / 512.0)
                path.append(state)
            dense = torch.cat(path, dim=1)
            index = (t * 512.0).clamp(0.0, 512.0)
            left = index.long().clamp(max=511)
            batch_ix = torch.arange(len(cases), device=dev)[:, None]
            interp_states = dense[batch_ix, left] + (index - left)[..., None] * (
                dense[batch_ix, left + 1] - dense[batch_ix, left]
            )
            states = torch.where(
                torch.as_tensor(is_clean, device=dev)[:, None, None], obs, interp_states
            )
        slopes = model(states)
        return states.cpu().numpy(), slopes.cpu().numpy()


def enumerate_stlsq_path(features: np.ndarray, derivatives: np.ndarray) -> np.ndarray:
    """Enumerate all discrete threshold breakpoints along the unregularized STLSQ path."""
    lstsq_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    threshold = 0.0
    seen_signatures: set[bytes] = set()
    models = []

    while True:
        coefficients = np.zeros((features.shape[1], derivatives.shape[1]))
        next_threshold = np.inf
        for axis in range(derivatives.shape[1]):
            active = np.arange(features.shape[1])
            while active.size:
                key = (axis, tuple(active))
                if key not in lstsq_cache:
                    lstsq_cache[key] = np.linalg.lstsq(
                        features[:, active], derivatives[:, axis], rcond=None
                    )[0]
                weights = lstsq_cache[key]
                kept = np.abs(weights) > threshold
                if kept.any():
                    next_threshold = min(next_threshold, float(np.min(np.abs(weights[kept]))))
                if kept.all():
                    coefficients[active, axis] = weights
                    break
                active = active[kept]

        signature = (coefficients != 0).tobytes()
        if signature not in seen_signatures:
            models.append(coefficients)
            seen_signatures.add(signature)
        if not np.isfinite(next_threshold):
            return np.stack(models)
        threshold = next_threshold


def readout_neural_sindy(
    case: dict[str, Any],
    library_fn: Callable[[np.ndarray], np.ndarray],
    states_phys: np.ndarray,
    slopes_phys: np.ndarray,
) -> tuple[np.ndarray | None, int]:
    """Select best sparse equation across full and first-point-omitted STLSQ breakpoint paths."""
    features = library_fn(states_phys)
    if not np.isfinite(features).all() or not np.isfinite(slopes_phys).all():
        return None, 0

    candidates = np.concatenate(
        [enumerate_stlsq_path(features[start_ix:], slopes_phys[start_ix:]) for start_ix in (0, 1)]
    )
    errors = validation_rollout_errors(
        case["t_fit"], case["x_fit"], case["t_val"], case["x_val"], case["scale"], candidates, library_fn
    ).mean(axis=1)
    return candidates[int(np.argmin(errors))], len(candidates)
