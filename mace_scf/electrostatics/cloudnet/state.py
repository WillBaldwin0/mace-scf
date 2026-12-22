"""Independent cloud variables, graph context and simplex constraints."""
from dataclasses import dataclass
import torch


class CloudConvergenceError(RuntimeError):
    pass


class CloudSaddleError(CloudConvergenceError):
    def __init__(self, curvature):
        self.curvature = curvature
        super().__init__(f"Cloud response is not a strict face minimum (curvature={curvature:.3e})")


@dataclass
class CloudContext:
    positions: torch.Tensor
    features: torch.Tensor
    nuclear_charges: torch.Tensor
    local_energy: torch.Tensor
    n_alpha: int
    n_beta: int
    name: str
    cutoff: float

    def detached(self):
        return CloudContext(
            self.positions.detach(), self.features.detach(),
            self.nuclear_charges.detach(), self.local_energy.detach(),
            self.n_alpha, self.n_beta, self.name, self.cutoff,
        )


def expand_state(x, n_alpha, n_beta, restricted):
    expected = n_alpha if restricted else n_alpha + n_beta
    if restricted and n_alpha != n_beta:
        raise ValueError("Restricted states require equal spin counts")
    if x.ndim != 2 or x.shape[0] != expected:
        raise ValueError(f"Expected {expected} independent cloud rows, got {tuple(x.shape)}")
    return torch.cat((x, x), dim=0) if restricted else x


def project_simplex(x):
    if x.numel() == 0:
        return x
    sorted_x = torch.sort(x, dim=-1, descending=True).values
    count = torch.arange(1, x.shape[-1] + 1, dtype=x.dtype, device=x.device)
    shifted_sum = sorted_x.cumsum(-1) - 1
    positive = sorted_x - shifted_sum / count > 0
    rho = positive.sum(-1, keepdim=True).clamp(min=1)
    threshold = shifted_sum.gather(-1, rho - 1) / rho.to(x.dtype)
    return torch.clamp(x - threshold, min=0)


def feasibility(x):
    if x.shape[0] == 0:
        return x.new_zeros(())
    return torch.maximum((x.sum(-1) - 1).abs().max(), (-x).clamp(min=0).max())


def tangent_basis(x, active_tolerance):
    """Orthonormal Helmert columns on each positive row face."""
    columns = []
    for row in range(x.shape[0]):
        indices = torch.nonzero(x[row] > active_tolerance).flatten()
        if len(indices) == 0:
            raise CloudConvergenceError("A simplex row has no active coefficients")
        for j in range(1, len(indices)):
            column = torch.zeros_like(x)
            scale = (j * (j + 1)) ** -0.5
            column[row, indices[:j]] = scale
            column[row, indices[j]] = -j * scale
            columns.append(column.reshape(-1))
    return torch.stack(columns, dim=1) if columns else x.new_zeros((x.numel(), 0))
