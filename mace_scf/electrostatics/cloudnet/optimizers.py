"""Detached cloud minimizers; constrained NCG is also used by implicit training.

Both domains preserve row sums. ``nonnegative=False`` removes ALL bounds on
the weights; it does not change spin pairing or introduce a regularizer.
"""
from dataclasses import dataclass, field
import math
import time

import torch

from .minimization import state_gradient
from .state import project_simplex, tangent_basis


@dataclass
class OptimizerOptions:
    tolerance: float = 1e-7
    max_steps: int = 20000
    step_size: float = 1.0
    wall_limit: float = 180.0
    weight_limit: float = 1e6
    energy_limit: float = 1e12
    hybrid_start: int = 200
    max_backtracks: int = 40
    active_tolerance: float = 1e-9
    probe_step: float = 1.0
    feasibility_tolerance: float = 1e-9
    armijo: float = 1e-4


@dataclass
class OptimizerResult:
    state: torch.Tensor
    status: str
    steps: int
    energy: float
    residual: float
    elapsed: float
    counters: dict
    trace: list = field(default_factory=list)
    message: str = ""


class OptimizerStop(RuntimeError):
    pass


def synchronize(x):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)


class RowDomain:
    def __init__(self, nonnegative=True):
        self.nonnegative = nonnegative

    def project(self, x):
        if self.nonnegative:
            return project_simplex(x)
        return x + (1 - x.sum(-1, keepdim=True)) / x.shape[-1]

    def mask(self, x, tolerance=0.):
        return x > tolerance if self.nonnegative else torch.ones_like(x, dtype=torch.bool)

    def tangent(self, g, mask):
        count = mask.sum(-1, keepdim=True).clamp(min=1)
        mean = (g * mask).sum(-1, keepdim=True) / count
        centered = torch.where(mask, g - mean, 0.)
        # Remove residual roundoff in the zero-row-sum direction as well.
        return torch.where(mask, centered - centered.sum(-1, keepdim=True) / count, 0.)

    def residual(self, x, g, probe_step=1.0):
        return float((x - self.project(x - probe_step * g)).abs().max()) / probe_step if x.numel() else 0.

    def feasibility(self, x):
        row_error = float((x.sum(-1) - 1).abs().max())
        return max(row_error, float((-x).clamp(min=0).max())) if self.nonnegative else row_error

    def basis(self, x, tolerance=1e-9):
        return tangent_basis(x if self.nonnegative else torch.ones_like(x), tolerance)

    def boundary(self, x, d):
        negative = d < 0
        if not self.nonnegative or not negative.any():
            return math.inf
        return max(0., float((-x[negative] / d[negative]).min()))

    def along(self, x, d, alpha, boundary=False):
        trial = x + alpha * d
        if not self.nonnegative:
            return self.project(trial)
        # A feasible straight-line step; preserve exact zeros at a bound hit.
        threshold = 16 * torch.finfo(x.dtype).eps * max(1., float(x.abs().max()))
        if boundary:
            trial = torch.where(trial <= threshold, 0., trial)
        trial = trial.clamp(min=0)
        return trial / trial.sum(-1, keepdim=True)

    def release_needed(self, x, g, mask):
        return self.nonnegative and bool(((~mask) & (self.project(x - g) > 1e-10)).any())


class Oracle:
    def __init__(self, fn, initial, options):
        self.fn, self.options = fn, options
        synchronize(initial)
        self.start = time.perf_counter()
        self.counts = dict(energy_calls=0, gradient_calls=0, hessian_calls=0,
                           projected_steps=0, newton_steps=0, cg_steps=0,
                           cg_restarts=0, line_fallbacks=0, nonpositive_hessians=0)

    def check_time(self):
        if time.perf_counter() - self.start > self.options.wall_limit:
            raise OptimizerStop('time_limit')

    def value(self, x):
        self.check_time()
        if not torch.isfinite(x).all():
            raise OptimizerStop('nonfinite_state')
        if float(x.detach().abs().max()) > self.options.weight_limit:
            raise OptimizerStop('weight_limit')
        self.counts['energy_calls'] += 1
        return self.fn(x)

    def fg(self, x):
        x = x.detach().requires_grad_()
        e = self.value(x)
        self.counts['gradient_calls'] += 1
        g = state_gradient(e, x).detach()
        if not torch.isfinite(e) or not torch.isfinite(g).all():
            raise OptimizerStop('nonfinite_energy_or_gradient')
        return float(e.detach()), g

    def check_energy(self, f):
        if not math.isfinite(f):
            raise OptimizerStop('nonfinite_energy')
        if abs(f) > self.options.energy_limit:
            raise OptimizerStop('energy_limit')


def projected_update(oracle, domain, x, f, g, step):
    """The existing Armijo rule, generalized to the affine row domain."""
    alpha = step
    slack = 10 * torch.finfo(x.dtype).eps * max(1., abs(f))
    for _ in range(oracle.options.max_backtracks):
        candidate = domain.project(x - alpha * g).detach()
        value = float(oracle.value(candidate).detach())
        if math.isfinite(value) and value <= f + oracle.options.armijo * float((g * (candidate - x)).sum()) + slack:
            return candidate, alpha
        alpha *= .5
    raise OptimizerStop('line_search_failed')


def wolfe_update(oracle, domain, x, f, g, d):
    """Strong Wolfe (c2=0.1), with a feasible bound-hit exception.

    Bisection zoom and expansion use the true straight-line derivative. If
    only an Armijo point is found, return it and explicitly restart CG.
    """
    mask = domain.mask(x)
    derivative = float((domain.tangent(g, mask) * d).sum())
    if derivative >= 0:
        raise OptimizerStop('non_descent_direction')
    cap = domain.boundary(x, d)
    if cap <= 1e-16:
        return None
    slack = 10 * torch.finfo(x.dtype).eps * max(1., abs(f))
    best = None

    def evaluate(alpha):
        nonlocal best
        at_bound = math.isfinite(cap) and alpha >= cap * (1 - 1e-12)
        trial = domain.along(x, d, alpha, at_bound).detach()
        value, gradient = oracle.fg(trial)
        armijo = value <= f + oracle.options.armijo * alpha * derivative + slack
        slope = float((domain.tangent(gradient, mask) * d).sum())
        record = (trial, alpha, gradient, value, at_bound)
        if armijo and (best is None or value < best[3]):
            best = record
        accepted = armijo and (abs(slope) <= -.1 * derivative or (at_bound and slope < 0))
        return record, slope, armijo, accepted

    def zoom(lo, hi, flo):
        for _ in range(40):
            alpha = .5 * (lo + hi)
            record, slope, armijo, accepted = evaluate(alpha)
            if accepted:
                return (*record, False)
            value = record[3]
            if not armijo or value > flo + slack:
                hi = alpha
            else:
                if slope * (hi - lo) >= 0:
                    hi = lo
                lo, flo = alpha, value
            if abs(hi - lo) < 1e-14 * max(1., abs(alpha)):
                break
        return (*best, True) if best is not None else None

    previous, previous_value = 0., f
    alpha = min(1., cap)
    for iteration in range(30):
        record, slope, armijo, accepted = evaluate(alpha)
        value = record[3]
        if not armijo or (iteration and value > previous_value + slack):
            return zoom(previous, alpha, previous_value)
        if accepted:
            return (*record, False)
        if slope >= 0:
            return zoom(alpha, previous, value)
        if alpha >= cap:
            break
        previous, previous_value = alpha, value
        alpha = min(2 * alpha, cap)
    return (*best, True) if best is not None else None


def reduced_hessian(oracle, domain, x):
    basis = domain.basis(x, oracle.options.active_tolerance)
    if basis.shape[1] == 0:
        return basis, x.new_empty((0, 0))
    y = x.new_zeros(basis.shape[1], requires_grad=True)
    oracle.counts['hessian_calls'] += 1
    h = torch.autograd.functional.hessian(lambda y: oracle.value(x + (basis @ y).reshape_as(x)), y)
    oracle.check_time()
    return basis, h.detach()


def optimize(energy_fn, initial, method='ncg', nonnegative=True, options=None):
    """Detached PGD, restarted Polak–Ribiere+ CG, or safeguarded face Newton."""
    if method not in ('pgd', 'ncg', 'hybrid'):
        raise ValueError(method)
    options = options or OptimizerOptions()
    domain = RowDomain(nonnegative)
    oracle = Oracle(energy_fn, initial, options)
    x = domain.project(initial.detach().clone())
    trace = []
    steps, status, message = 0, 'iteration_limit', ''
    f, residual = math.nan, math.inf
    previous_g = previous_d = previous_mask = None
    conjugate_steps = 0
    next_newton = options.hybrid_start
    try:
        for iteration in range(options.max_steps + 1):
            f, g = oracle.fg(x)
            oracle.check_energy(f)
            residual = domain.residual(x, g, options.probe_step)
            row = dict(step=iteration, energy=f, residual=residual,
                       min_weight=float(x.min()), max_weight=float(x.max()))
            trace.append(row)
            if residual <= options.tolerance and domain.feasibility(x) <= options.feasibility_tolerance:
                status = 'stationary'
                break
            if iteration == options.max_steps:
                break
            mask = domain.mask(x)
            release = domain.release_needed(x, g, mask)
            candidate = None
            if method == 'ncg' and not release:
                gt = domain.tangent(g, mask)
                same_face = previous_mask is not None and torch.equal(mask, previous_mask)
                dimension = int(mask.sum()) - x.shape[0]
                if same_face and previous_g is not None and conjugate_steps < max(1, dimension):
                    beta = max(0., float((gt * (gt - previous_g)).sum() / previous_g.square().sum().clamp(min=1e-300)))
                    direction = -gt + beta * previous_d
                else:
                    direction = -gt
                    conjugate_steps = 0
                    oracle.counts['cg_restarts'] += 1
                if float((gt * direction).sum()) >= -.01 * float(gt.square().sum()):
                    direction = -gt
                    conjugate_steps = 0
                    oracle.counts['cg_restarts'] += 1
                update = wolfe_update(oracle, domain, x, f, g, direction)
                if update is not None:
                    candidate, alpha, _, _, bound, fallback = update
                    row.update(kind='ncg', alpha=alpha, boundary=bound, fallback=fallback)
                    oracle.counts['cg_steps'] += 1
                    previous_g, previous_d, previous_mask = gt, direction, mask
                    conjugate_steps += 1
                    if bound or fallback:
                        previous_g = None
                        oracle.counts['line_fallbacks'] += int(fallback)
            if method == 'hybrid' and iteration >= next_newton and not release:
                basis, h = reduced_hessian(oracle, domain, x)
                if h.numel() and torch.isfinite(h).all():
                    factor, info = torch.linalg.cholesky_ex(h)
                    if int(info) == 0:
                        rhs = -(basis.T @ domain.tangent(g, mask).reshape(-1))
                        direction = (basis @ torch.cholesky_solve(rhs[:, None], factor).squeeze(1)).reshape_as(x)
                        update = wolfe_update(oracle, domain, x, f, g, direction)
                        if update is not None:
                            candidate, alpha, _, _, bound, fallback = update
                            row.update(kind='newton', alpha=alpha, boundary=bound, fallback=fallback)
                            oracle.counts['newton_steps'] += 1
                    else:
                        oracle.counts['nonpositive_hessians'] += 1
                        next_newton = iteration + 20
            if candidate is None:
                candidate, alpha = projected_update(oracle, domain, x, f, g, options.step_size)
                row.update(kind='projected', alpha=alpha, release=release)
                oracle.counts['projected_steps'] += 1
                previous_g = previous_d = previous_mask = None
                conjugate_steps = 0
            row['active_set_changed'] = not torch.equal(domain.mask(candidate), mask)
            steps += 1
            x = candidate.detach()
    except OptimizerStop as error:
        status, message = str(error), str(error)
        if not trace or trace[-1]['step'] != steps:
            f, residual = math.nan, math.nan
    synchronize(x)
    return OptimizerResult(x, status, steps, f, residual, time.perf_counter() - oracle.start,
                           oracle.counts, trace, message)


def nonlinear_conjugate_gradient(energy_fn, initial, *, nonnegative=True, options=None):
    return optimize(energy_fn, initial, 'ncg', nonnegative, options)


def inspect_stationary(energy_fn, x, nonnegative=True, wall_limit=180.):
    """Check residual, inactive KKT margins and full reduced curvature."""
    domain = RowDomain(nonnegative)
    oracle = Oracle(energy_fn, x, OptimizerOptions(wall_limit=wall_limit))
    energy, g = oracle.fg(x)
    mask = domain.mask(x, 1e-9)
    margins = []
    if nonnegative:
        for row in range(len(x)):
            if (~mask[row]).any():
                margins.extend((g[row, ~mask[row]] - g[row, mask[row]].mean()).tolist())
    basis, h = reduced_hessian(oracle, domain, x)
    eigen = torch.linalg.eigvalsh(h) if h.numel() else x.new_empty(0)
    result = dict(energy=energy, residual=domain.residual(x, g), feasibility=domain.feasibility(x),
                  dimension=basis.shape[1], min_inactive_margin=min(margins) if margins else None,
                  ambiguous_positive=bool(((x > 0) & (x <= 1e-9)).any()) if nonnegative else False,
                  minimum_curvature=float(eigen.min()) if len(eigen) else None,
                  maximum_curvature=float(eigen.max()) if len(eigen) else None)
    synchronize(x)
    result['elapsed'] = time.perf_counter() - oracle.start
    return result
