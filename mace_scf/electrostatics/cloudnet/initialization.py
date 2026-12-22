"""Restricted cloud initialization, shared by preprocessing and runtime."""
from copy import deepcopy
import networkx as nx
import numpy as np


def effective_charges(numbers, mapping):
    mapping = {int(k): float(v) for k, v in mapping.items()}
    charges = np.asarray([mapping[int(z)] for z in numbers], dtype=float)
    if not np.isfinite(charges).all() or np.any(charges < 0) or np.any(charges != np.rint(charges)):
        raise ValueError("Effective nuclear charges must be nonnegative integers")
    if np.any(charges.astype(int) % 2 != np.asarray(numbers, dtype=int) % 2):
        raise ValueError("Effective nuclear charges must preserve species parity")
    return charges


def spin_counts(nuclear_charges, total_charge, spin_difference=0):
    n = float(np.sum(nuclear_charges)) - float(total_charge)
    d = float(spin_difference)
    counts = np.asarray([(n + d) / 2, (n - d) / 2])
    if not np.isfinite(counts).all() or np.any(counts < 0) or not np.allclose(counts, np.rint(counts), atol=1e-10, rtol=0):
        raise ValueError("Charge and spin require nonnegative integer model counts")
    return tuple(int(v) for v in np.rint(counts))


def validate_pairs(weights, n_atoms, n_alpha, n_beta, tolerance=1e-10):
    if n_alpha != n_beta:
        raise ValueError("Restricted initialization requires N_alpha == N_beta")
    weights = np.asarray(weights, dtype=float).reshape((n_alpha, n_atoms))
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Initial pair weights must be finite and nonnegative")
    if not np.allclose(weights.sum(axis=1), 1, atol=tolerance, rtol=0):
        raise ValueError("Every initial pair row must sum to one")
    return weights


def perturb_rows(weights, positions, rng, amplitude=1e-3, adjacency=None):
    """Transfer small independent fractions along one-hop initialization edges.

    Draw independently per row and occupied source site. Random fractions are
    needed even when a source has exactly one neighbour. The original support
    determines eligible edges; transfers never propagate within this call.
    """
    if not np.isfinite(amplitude) or not 0 <= amplitude < 1:
        raise ValueError("Perturbation amplitude must lie in [0, 1)")
    weights = np.asarray(weights, dtype=float)
    positions = np.asarray(positions, dtype=float)
    cutoff = 6.0 if adjacency is None else None
    if adjacency is None:
        adjacency = np.sum((positions[:, None] - positions[None, :]) ** 2, axis=-1) <= 36.0
        np.fill_diagonal(adjacency, False)
    result, records = weights.copy(), []
    for row_index, row in enumerate(weights):
        transfers = []
        for source in np.flatnonzero(row > 0):
            neighbours = np.flatnonzero(adjacency[source])
            if not len(neighbours) or amplitude == 0:
                continue
            fraction = float(rng.uniform(0, amplitude))
            draw = rng.exponential(size=len(neighbours))
            distribution = draw / draw.sum()
            amount = row[source] * fraction
            result[row_index, source] -= amount
            result[row_index, neighbours] += amount * distribution
            transfers.append(dict(source=int(source), neighbours=neighbours.tolist(), fraction=fraction, distribution=distribution.tolist()))
        records.append(transfers)
    return result, dict(amplitude=amplitude, graph_cutoff_A=cutoff, transfers=records)


def initialize_restricted(positions, nuclear_charges, oxidation_states, total_charge,
                         rng=None, mode="shared", spin_difference=0, perturbation=1e-3):
    """6 Å fragments and randomized minimum-cost perfect matching.

    Random relabeling and edge insertion resolve ties without perturbing costs.
    No claim of uniform sampling over optimal matchings is made.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    before = deepcopy(rng.bit_generator.state)
    positions = np.asarray(positions, dtype=float)
    z = np.asarray(nuclear_charges, dtype=float)
    oxidation = np.asarray(oxidation_states, dtype=float)
    n_atoms = len(z)
    if positions.shape != (n_atoms, 3) or oxidation.shape != (n_atoms,):
        raise ValueError("Invalid initialization geometry or oxidation shape")
    if not np.isfinite(positions).all() or not np.isfinite(oxidation).all():
        raise ValueError("Nonfinite initialization inputs")
    if not np.allclose(oxidation, np.rint(oxidation), atol=1e-10, rtol=0):
        raise ValueError("Oxidation states must be integers")
    if abs(float(oxidation.sum()) - float(total_charge)) > 1e-10:
        raise ValueError("Oxidation states do not sum to total_charge")
    k = z - oxidation
    if np.any(k < 0) or not np.allclose(k, np.rint(k), atol=1e-10, rtol=0):
        raise ValueError("Initial electron counts must be nonnegative integers")
    k = np.rint(k).astype(int)
    na, nb = spin_counts(z, total_charge, spin_difference)
    if na != nb:
        raise ValueError("Restricted initialization requires zero spin difference")
    if mode not in ("shared", "localized"):
        raise ValueError("Automatic initialization must be shared or localized")
    r2 = np.sum((positions[:, None] - positions[None, :]) ** 2, axis=-1)
    graph = nx.Graph()
    graph.add_nodes_from(range(n_atoms))
    graph.add_edges_from((i, j) for i in range(n_atoms) for j in range(i + 1, n_atoms) if r2[i, j] <= 36.0)
    components = [sorted(c) for c in nx.connected_components(graph)]
    rows = []
    records = []
    for i, count in enumerate(k):
        for _ in range(count // 2):
            row = np.zeros(n_atoms)
            row[i] = 1
            rows.append(row)
    for component in components:
        if k[component].sum() % 2:
            raise ValueError(f"Odd electron count in 6 Å fragment {component}")
        odd = [i for i in component if k[i] % 2]
        if not odd:
            records.append(dict(atoms=component, pairs=[], endpoints=[], cost_A2=0.0))
            continue
        order = rng.permutation(odd).tolist()
        matching_graph = nx.Graph()
        matching_graph.add_nodes_from(range(len(order)))
        edges = [(i, j) for i in range(len(order)) for j in range(i + 1, len(order))]
        for index in rng.permutation(len(edges)):
            i, j = edges[index]
            matching_graph.add_edge(i, j, weight=float(r2[order[i], order[j]]))
        matching = nx.min_weight_matching(matching_graph, weight="weight")
        pairs = sorted(tuple(sorted((order[i], order[j]))) for i, j in matching)
        if len(pairs) * 2 != len(odd) or sorted(i for pair in pairs for i in pair) != sorted(odd):
            raise RuntimeError("Minimum-cost matching did not cover all odd sites")
        endpoints = []
        for i, j in pairs:
            row = np.zeros(n_atoms)
            if mode == "shared":
                row[i] = row[j] = 0.5
                endpoints.append(None)
            else:
                endpoint = (i, j)[int(rng.integers(2))]
                row[endpoint] = 1
                endpoints.append(endpoint)
            rows.append(row)
        records.append(dict(atoms=component, pairs=pairs, endpoints=endpoints,
                            cost_A2=float(sum(r2[i, j] for i, j in pairs))))
    weights = np.asarray(rows, dtype=float).reshape((na, n_atoms))
    unperturbed = weights.copy()
    weights, perturbation_record = perturb_rows(weights, positions, rng, perturbation)
    perturbation_record["graph_cutoff_A"] = 6.0
    validate_pairs(weights, n_atoms, na, nb)
    return weights, dict(mode=mode, n_alpha=na, n_beta=nb, fragments=records,
                         unperturbed_weights=unperturbed.tolist(), weights=weights.tolist(), perturbation=perturbation_record,
                         initial_populations=(2 * weights.sum(0)).tolist(),
                         rng_before=before, rng_after=deepcopy(rng.bit_generator.state))
