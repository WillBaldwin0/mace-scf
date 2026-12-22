"""Training solver dispatch: detached PGD/NCG or differentiable unrolled PGD."""
from dataclasses import dataclass, field
import torch
from .state import CloudConvergenceError, feasibility, project_simplex


@dataclass
class CloudSolveResult:
    state: torch.Tensor
    steps: int
    residual: float
    feasibility: float
    energies: list
    step_sizes: list
    active_set_changes: int
    method: str = "pgd"
    counters: dict = field(default_factory=dict)
    solve_seconds: float = 0.


def state_gradient(energy, state, create_graph=False):
    if not energy.requires_grad:
        return torch.zeros_like(state)
    gradient, = torch.autograd.grad(energy, state, create_graph=create_graph, retain_graph=True, allow_unused=True)
    return torch.zeros_like(state) if gradient is None else gradient


def minimize(energy_fn, initial, options, unrolled=False):
    """Line-search decisions are held fixed in each piecewise-smooth derivative."""
    if options.method == "ncg":
        if unrolled:
            raise ValueError("Nonlinear CG is detached and cannot be used for unrolled training")
        if initial.numel() == 0:
            return CloudSolveResult(initial.detach().clone(), 0, 0., 0.,
                                    [float(energy_fn(initial).detach())], [], 0, "ncg")
        # Local import avoids a cycle through the shared state_gradient helper.
        from .optimizers import OptimizerOptions, optimize
        settings = OptimizerOptions(tolerance=options.tolerance, max_steps=options.max_steps,
                                    step_size=options.step_size, wall_limit=options.wall_limit,
                                    max_backtracks=options.max_backtracks, probe_step=options.probe_step,
                                    feasibility_tolerance=options.feasibility_tolerance, armijo=options.armijo)
        with torch.enable_grad():
            raw = optimize(energy_fn, initial, "ncg", True, settings)
        feasible = float(feasibility(raw.state))
        if raw.status != "stationary":
            error = CloudConvergenceError(f"Cloud ncg solve failed: {raw.status}; steps={raw.steps}; residual={raw.residual:.3e}")
            error.cloud_diagnostics = dict(method="ncg", status=raw.status, steps=raw.steps,
                                           residual=raw.residual, counters=raw.counters)
            raise error
        return CloudSolveResult(raw.state, raw.steps, raw.residual, feasible,
                                [r['energy'] for r in raw.trace],
                                [r['alpha'] for r in raw.trace if 'alpha' in r],
                                sum(r.get('active_set_changed', False) for r in raw.trace),
                                "ncg", raw.counters, raw.elapsed)
    with torch.enable_grad():
        x = initial.detach().clone().requires_grad_(True)
        energies, stepsizes, changes = [], [], 0
        limit = options.steps if unrolled else options.max_steps
        for iteration in range(limit + 1):
            energy = energy_fn(x)
            gradient = state_gradient(energy, x, create_graph=unrolled)
            residual_tensor = (x - project_simplex(x - options.probe_step * gradient)) / options.probe_step
            residual = float(residual_tensor.detach().abs().max()) if x.numel() else 0.0
            feasible = float(feasibility(x).detach())
            energies.append(float(energy.detach()))
            if not torch.isfinite(energy) or not torch.isfinite(gradient).all():
                raise CloudConvergenceError("Nonfinite cloud energy or gradient")
            if not unrolled and residual <= options.tolerance and feasible <= options.feasibility_tolerance:
                return CloudSolveResult(x.detach(), iteration, residual, feasible, energies, stepsizes, changes)
            if iteration == limit:
                if unrolled:
                    return CloudSolveResult(x, iteration, residual, feasible, energies, stepsizes, changes)
                raise CloudConvergenceError(f"Cloud solve exhausted {limit} steps; residual={residual:.3e}, feasibility={feasible:.3e}")
            step = options.step_size
            for _ in range(options.max_backtracks):
                candidate = project_simplex(x - step * gradient)
                candidate_energy = energy_fn(candidate)
                bound = energy + options.armijo * (gradient * (candidate - x)).sum()
                slack = 10 * torch.finfo(x.dtype).eps * max(1.0, abs(float(energy.detach())))
                if torch.isfinite(candidate_energy) and float(candidate_energy.detach()) <= float(bound.detach()) + slack:
                    break
                step *= 0.5
            else:
                raise CloudConvergenceError("Cloud line search failed")
            changes += int(not torch.equal(candidate.detach() > 0, x.detach() > 0))
            stepsizes.append(step)
            x = candidate if unrolled else candidate.detach().requires_grad_(True)
    raise AssertionError("Unreachable")
