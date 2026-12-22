"""Converged self-consistent solves with bounded, recorded saddle restarts."""
from copy import deepcopy
from .initialization import perturb_rows
from .minimization import minimize
from .response import attach_response
from .state import CloudSaddleError, CloudConvergenceError


def converge(energy_fn, initial, positions, solve_options, response_options, rng):
    state = initial
    restarts, attempts = [], []
    for attempt in range(solve_options.max_saddle_restarts + 1):
        result = minimize(energy_fn, state, solve_options)
        attempts.append(dict(steps=result.steps, residual=result.residual,
                             feasibility=result.feasibility, energies=result.energies,
                             step_sizes=result.step_sizes, active_set_changes=result.active_set_changes,
                             method=result.method, counters=result.counters, solve_seconds=result.solve_seconds))
        try:
            _, face = attach_response(energy_fn, result.state, response_options, attach=False)
            return result, dict(**face, restart_count=len(restarts), saddle_restarts=restarts,
                                solve_attempts=attempts, total_steps=sum(a['steps'] for a in attempts))
        except CloudSaddleError as error:
            if attempt == solve_options.max_saddle_restarts:
                failure = CloudConvergenceError(f"Saddle restart budget exhausted after {attempt} restarts; curvature={error.curvature:.3e}")
                failure.cloud_diagnostics = dict(saddle_restarts=restarts, solve_attempts=attempts,
                                                 final_state=result.state.cpu().tolist())
                raise failure from error
            before = deepcopy(rng.bit_generator.state)
            original = result.state.cpu().numpy()
            weights, draw = perturb_rows(original, positions.detach().cpu().numpy(), rng, solve_options.restart_perturbation)
            restarts.append(dict(curvature=error.curvature, from_state=original.tolist(),
                                 weights=weights.tolist(), perturbation=draw, rng_before=before,
                                 rng_after=deepcopy(rng.bit_generator.state)))
            state = initial.new_tensor(weights)
    raise AssertionError('Unreachable')
