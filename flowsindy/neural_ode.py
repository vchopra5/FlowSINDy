from __future__ import annotations

import numpy as np
import torch

FLOW_DTYPE = torch.float64


class SineVelocityField:
    """1-hidden-layer sine velocity field with analytical parameter & state sensitivities.

    Args:
        state_dim: Number of state coordinates d.
        hidden_width: Number of sine hidden units W (default: 32).
        device: Torch device used for identity buffers and parameter initialization.
        dtype: Floating-point precision (default: ``torch.float64`` for Gauss-Newton).
    """

    def __init__(
        self,
        state_dim: int,
        hidden_width: int = 32,
        device: torch.device | str | None = None,
        dtype: torch.dtype = FLOW_DTYPE,
    ) -> None:
        self.state_dim = int(state_dim)
        self.hidden_width = int(hidden_width)
        self.dtype = dtype
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )

        # Augmented affine input [1, z] has dimension k = 1 + d.
        self.affine_dim = 1 + self.state_dim
        self.num_output_params = (self.affine_dim + self.hidden_width) * self.state_dim
        self.num_hidden_params = (self.state_dim + 1) * self.hidden_width
        self.num_params = self.num_output_params + self.num_hidden_params
        self.state_identity = torch.eye(self.state_dim, dtype=self.dtype, device=self.device)

    def to(self, device: torch.device | str) -> "SineVelocityField":
        self.device = torch.device(device)
        self.state_identity = torch.eye(self.state_dim, dtype=self.dtype, device=self.device)
        return self

    def initial_parameters(self, seed: int = 763) -> torch.Tensor:
        """Create deterministic initial parameter vector theta_0 (zero velocity at t=0)."""
        rng = np.random.default_rng(seed)
        hidden_weights = rng.normal(
            0.0, 0.7 / np.sqrt(self.state_dim), (self.state_dim, self.hidden_width)
        ).flatten()
        hidden_phase = rng.uniform(-np.pi, np.pi, self.hidden_width)
        flat_init = np.r_[np.zeros(self.num_output_params), hidden_weights, hidden_phase]
        return torch.as_tensor(flat_init, dtype=self.dtype, device=self.device)

    def unpack_parameters(self, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            output_weights: ``(B, 1 + d + W, d)`` linear + sine readout weights.
            hidden_weights: ``(B, 1 + d, W)`` affine input weights into ``sin(...)``.
        """
        batch_size = len(theta)
        output_weights = theta[:, : self.num_output_params].reshape(
            batch_size, self.affine_dim + self.hidden_width, self.state_dim
        )
        hidden_weights = theta[:, self.num_output_params :].reshape(
            batch_size, self.state_dim + 1, self.hidden_width
        )
        return output_weights, hidden_weights

    def forward_with_sensitivities(
        self,
        state: torch.Tensor,
        unpacked_weights: tuple[torch.Tensor, torch.Tensor],
        sensitivity: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Evaluate velocity ``f_theta(z)`` and optionally propagate sensitivity ``dS/dt``.
        """
        output_weights, hidden_weights = unpacked_weights
        clamped_state = state.clamp(-30.0, 30.0)
        affine_input = torch.cat([torch.ones_like(clamped_state[..., :1]), clamped_state], dim=-1)

        pre_activation = affine_input @ hidden_weights
        sine_scale = 0.5 / np.sqrt(self.hidden_width)
        basis_features = torch.cat([affine_input, pre_activation.sin() * sine_scale], dim=-1)
        velocity = basis_features @ output_weights

        if sensitivity is None:
            return velocity

        # Jacobian df/dz = C_lin^T + (C_sin^T * cos(pre_activation) * scale) @ W_hidden^T
        state_jacobian = output_weights[:, 1 : 1 + self.state_dim].transpose(-2, -1)[:, None]
        output_param_jac = (
            basis_features[:, :, None, :, None] * self.state_identity[:, None, :]
        ).flatten(3)

        hidden_gain = (
            output_weights[:, self.affine_dim :].transpose(-2, -1)[:, None]
            * pre_activation.cos()[:, :, None, :]
            * sine_scale
        )
        state_jacobian = state_jacobian + hidden_gain @ hidden_weights[:, 1:].transpose(-2, -1)[:, None]

        hidden_param_jac = (
            affine_input[:, :, None, :, None] * hidden_gain[:, :, :, None, :]
        ).flatten(3)
        param_jacobian = torch.cat([output_param_jac, hidden_param_jac], dim=-1)

        sensitivity_rate = state_jacobian @ sensitivity
        sensitivity_rate[..., : self.num_params] += param_jacobian
        return velocity, sensitivity_rate
