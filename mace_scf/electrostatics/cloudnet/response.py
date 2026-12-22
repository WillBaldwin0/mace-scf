"""First-order active-face response and the partial-force training bridge.

The bridge follows ML-DFT's rks_response.py (_PartialForceBridge), reference
checkout 8373881. The response here is a constrained cloud Hessian, not an
orbital occupation response. Higher derivatives through this attachment are
intentionally unsupported.
"""
import torch
from torch.autograd.function import once_differentiable
from .state import CloudConvergenceError, CloudSaddleError, tangent_basis
from .minimization import state_gradient


class _AttachStationary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, hessian, atol, rtol):
        ctx.save_for_backward(hessian)
        ctx.atol, ctx.rtol = atol, rtol
        return torch.zeros_like(residual)

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        hessian, = ctx.saved_tensors
        adjoint = torch.linalg.solve(hessian.T, incoming)
        error = torch.linalg.vector_norm(hessian.T @ adjoint - incoming)
        if not torch.isfinite(adjoint).all() or error > ctx.atol + ctx.rtol * torch.linalg.vector_norm(incoming):
            raise CloudConvergenceError("Implicit response residual check failed")
        return -adjoint, None, None, None


def attach_response(energy_fn, root, options, attach=True):
    root = root.detach()
    trial = root.clone().requires_grad_(True)
    gradient = state_gradient(energy_fn(trial), trial)
    for row in range(len(root)):
        active = root[row] > options.active_tolerance
        if ((root[row] > 0) & ~active).any():
            raise CloudConvergenceError("Ambiguous active face: a positive weight is below active_tolerance")
        if (~active).any():
            slack = gradient[row, ~active] - gradient[row, active].mean()
            if (slack <= options.margin_tolerance).any():
                raise CloudConvergenceError("Unstable active face: inactive KKT margin is too small")
    basis = tangent_basis(root, options.active_tolerance)
    dimension = basis.shape[1]
    if dimension == 0:
        return root, dict(response_dimension=0, minimum_curvature=None)
    y = root.new_zeros(dimension, requires_grad=True)
    state = root + (basis @ y).reshape_as(root)
    g = state_gradient(energy_fn(state), y, create_graph=True)
    if not g.requires_grad:
        raise CloudConvergenceError("Singular cloud response")
    hessian = torch.stack([state_gradient(g[i], y) for i in range(dimension)]).detach()
    if not torch.allclose(hessian, hessian.T, atol=options.atol, rtol=options.rtol):
        raise CloudConvergenceError("Cloud Hessian is not symmetric")
    if not torch.isfinite(hessian).all():
        raise CloudConvergenceError("Nonfinite cloud Hessian")
    minimum = float(torch.linalg.eigvalsh(hessian).min())
    if minimum < -options.curvature_tolerance:
        raise CloudSaddleError(minimum)
    if minimum <= options.curvature_tolerance:
        raise CloudConvergenceError(f"Singular cloud response (curvature={minimum:.3e})")
    if not attach:
        return root, dict(response_dimension=dimension, minimum_curvature=minimum)
    live_y = _AttachStationary.apply(g, hessian, options.atol, options.rtol)
    return root + (basis @ live_y).reshape_as(root), dict(response_dimension=dimension, minimum_curvature=minimum)


class _PartialForceBridge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, force, trials, *live_states):
        ctx.save_for_backward(force, *trials)
        return force.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        force, *trials = ctx.saved_tensors
        with torch.enable_grad():
            gradients = torch.autograd.grad(force, trials, incoming, retain_graph=True, allow_unused=True) if force.requires_grad else (None,) * len(trials)
        return incoming, None, *gradients


def partial_force_bridge(force, trials, live_states):
    return _PartialForceBridge.apply(force, tuple(trials), *live_states)
