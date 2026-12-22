"""Initialization, solve orchestration and finite-system observables."""
import json
import torch
from .initialization import initialize_restricted, validate_pairs
from .minimization import minimize
from .relaxation import converge
from .response import attach_response, partial_force_bridge


class CloudRunner:
    def __init__(self, options):
        self.options = options

    def initial_states(self, model, contexts, data):
        options = self.options.solve
        rng = model.initialization_rng(options.seed)
        offset, states, records = 0, [], []
        for i, context in enumerate(contexts):
            start, end = data["ptr"][i:i+2]
            size = int(data["cloud_pair_size"][i])
            if not options.restricted:
                if len(context.positions) != 1:
                    raise ValueError("Multi-atom unrestricted initialization is deferred")
                state = context.positions.new_ones((context.n_alpha + context.n_beta, 1))
                record = dict(mode="isolated_unrestricted")
            elif bool(data["cloud_has_pairs"][i]):
                array = data["cloud_pair_values"][offset:offset+size].detach().cpu().numpy()
                state = context.positions.new_tensor(validate_pairs(array, len(context.positions), context.n_alpha, context.n_beta))
                record = dict(mode="explicit", weights=state.detach().cpu().tolist())
                saved = data.get("cloud_initialization_record", ["null"] * len(contexts))[i]
                record["preprocessing"] = json.loads(saved)
            else:
                if options.initialization == "explicit":
                    raise ValueError("Explicit initialization requested but cloud_initial_pairs is absent")
                state, record = initialize_restricted(context.positions.detach().cpu().numpy(), context.nuclear_charges.detach().cpu().numpy(), data["cloud_oxidation"][start:end].detach().cpu().numpy(), float(data["total_charge"][i]), rng, options.initialization, context.n_alpha - context.n_beta, options.perturbation)
                state = context.positions.new_tensor(state)
            offset += size
            states.append(state)
            records.append(record)
        return states, records

    def evaluate(self, model, data, training=False, compute_force=True):
        with torch.enable_grad():
            contexts = model.local_part(data, compute_force=compute_force)
            initial, records = self.initial_states(model, contexts, data)
            unrolled = self.options.mode == "unrolled"
            energies, densities, dipoles, trials, live_states, results, responses, terms = [], [], [], [], [], [], [], []
            spins = []
            for context, x0 in zip(contexts, initial):
                solve_context = context if unrolled else context.detached()
                energy_fn = lambda x, c=solve_context: model.energy_at_state(c, x, self.options.solve.restricted)[0]
                if unrolled:
                    result = minimize(energy_fn, x0, self.options.solve, unrolled=True)
                    response = dict(restart_count=0, total_steps=result.steps)
                else:
                    if self.options.solve.method == "ncg":
                        energy_fn = model.cloud_energy.inner_energy(solve_context, self.options.solve.restricted)
                    try:
                        result, response = converge(energy_fn, x0, context.positions, self.options.solve, self.options.response, model.initialization_rng(self.options.solve.seed))
                    except RuntimeError as error:
                        error.add_note(f"Cloud graph {context.name}; solver={self.options.solve.method}")
                        raise
                results.append(result)
                live = result.state
                if training and not unrolled:
                    try:
                        live, face = attach_response(lambda x, c=context: model.energy_at_state(c, x, self.options.solve.restricted)[0], result.state, self.options.response)
                        response.update(face)
                    except RuntimeError as error:
                        error.add_note(f"Cloud graph {context.name}; positions={context.positions.detach().cpu().tolist()}; initial={x0.detach().cpu().tolist()}; final={result.state.cpu().tolist()}; steps={result.steps}; residual={result.residual}")
                        raise
                responses.append(response)
                live_states.append(live)
                # Envelope energy/force graph is partial at the solved state.
                trial = live if unrolled else result.state.detach().requires_grad_(training)
                trials.append(trial)
                energy, components = model.energy_at_state(context, trial, self.options.solve.restricted)
                energies.append(energy)
                terms.append(components)
                observables = model.build_observables(context, live, self.options.solve.restricted)
                densities.append(observables["density_coefficients"])
                dipoles.append(observables["dipole"])
                spins.append(observables["spin_density"])
            energy = torch.stack(energies)
            forces = None
            if compute_force:
                derivative, = torch.autograd.grad(energy.sum(), data["positions"], create_graph=training, retain_graph=True, allow_unused=True)
                forces = torch.zeros_like(data["positions"]) if derivative is None else -derivative
                if training and not unrolled:
                    forces = partial_force_bridge(forces, trials, live_states)
            output = dict(energy=energy, forces=forces, density_coefficients=torch.cat(densities), dipole=torch.stack(dipoles), stress=None, virials=None, displacement=None)
            output["spin_density"] = torch.cat(spins)
            output["cloud_diagnostics"] = [dict(method=r.method, steps=r.steps, residual=r.residual, feasibility=r.feasibility, energies=r.energies, step_sizes=r.step_sizes, active_set_changes=r.active_set_changes, counters=r.counters, solve_seconds=r.solve_seconds, initialization=rec, **response) for r, rec, response in zip(results, records, responses)]
            output["cloud_states"] = [state.detach() for state in live_states]
            output["cloud_terms"] = {key: torch.stack([t[key] for t in terms]) for key in terms[0]}
            return output
