"""Local MACE features and a modular nonperiodic cloud energy.

Solving and differentiation policy live in CloudRunner and CloudWrapper.
"""
from copy import deepcopy
import numpy as np
import torch
from e3nn import o3
from mace.tools.scatter import scatter_sum
from mace.modules.utils import get_edge_vectors_and_lengths
from graph_longrange.utils import permute_to_e3nn_convention
from ..localsources import _LocalSourceModelBase
from .options import CloudModelOptions
from .energy import CloudEnergy
from .density import cloud_density
from .state import CloudContext, expand_state
from .initialization import effective_charges, spin_counts


class CloudMACE(_LocalSourceModelBase):
    def __init__(self, cloud_options, atomic_multipoles_smearing_width=1.0, **local_options):
        super().__init__()
        self.cloud_options = CloudModelOptions.from_dict(cloud_options)
        if local_options["num_interactions"] != 2:
            raise ValueError("CloudMACE v1 uses both layers of a two-layer local MACE")
        local_options["hidden_irreps"] = o3.Irreps(local_options["hidden_irreps"])
        self._init_local_model(**local_options)
        scalar_indices = []
        for (mul, irrep), section in zip(self.hidden_irreps, self.hidden_irreps.slices()):
            if irrep == o3.Irrep("0e"):
                scalar_indices.extend(range(section.start, section.stop))
        self.register_buffer("scalar_indices", torch.tensor(scalar_indices, dtype=torch.long))
        charges = effective_charges(local_options["atomic_numbers"], self.cloud_options.effective_nuclear_charges)
        self.register_buffer("effective_charges", torch.tensor(charges, dtype=torch.get_default_dtype()))
        self.cloud_energy = CloudEnergy(2 * len(scalar_indices), self.cloud_options, atomic_multipoles_smearing_width)
        self._cloud_rng = np.random.default_rng(0)
        self._cloud_rng_seed = None

    def get_extra_state(self):
        return dict(rng=deepcopy(self._cloud_rng.bit_generator.state), seed=self._cloud_rng_seed)

    def set_extra_state(self, state):
        self._cloud_rng = np.random.default_rng()
        self._cloud_rng.bit_generator.state = deepcopy(state["rng"])
        self._cloud_rng_seed = state["seed"]

    def initialization_rng(self, seed):
        if self._cloud_rng_seed != seed:
            self._cloud_rng = np.random.default_rng(seed)
            self._cloud_rng_seed = seed
        return self._cloud_rng

    def local_part(self, data, compute_force=False):
        if data["pbc"].any():
            raise ValueError("CloudMACE v1 is nonperiodic")
        positions = data["positions"]
        positions.requires_grad_(compute_force)
        heads = data["head"][data["batch"]] if "head" in data else torch.zeros_like(data["batch"])
        node_attrs = data["node_attrs"]
        e0 = self.atomic_energies_fn(node_attrs).gather(1, heads[:, None]).squeeze(-1)
        node_feats = self.node_embedding(node_attrs)
        vectors, lengths = get_edge_vectors_and_lengths(positions, data["edge_index"], data["shifts"])
        edge_attrs = self.spherical_harmonics(permute_to_e3nn_convention(vectors))
        edge_feats, _ = self.radial_embedding(lengths, node_attrs, data["edge_index"], self.atomic_numbers)
        energies, features = [e0], []
        for interaction, product, readout in zip(self.interactions, self.products, self.readouts):
            node_feats, sc = interaction(node_attrs=node_attrs, node_feats=node_feats, edge_attrs=edge_attrs, edge_feats=edge_feats, edge_index=data["edge_index"])
            node_feats = product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)
            features.append(node_feats[:, self.scalar_indices])
            energies.append(readout(node_feats, heads).gather(1, heads[:, None]).squeeze(-1))
        local_energy = scatter_sum(sum(energies), data["batch"], dim=0, dim_size=len(data["ptr"]) - 1)
        h = torch.cat(features, -1)
        z = node_attrs @ self.effective_charges
        contexts = []
        for graph, (start, end) in enumerate(zip(data["ptr"][:-1], data["ptr"][1:])):
            zs = z[start:end]
            na, nb = spin_counts(zs.detach().cpu().numpy(), float(data["total_charge"][graph]), float(data["cloud_spin_difference"][graph]))
            supplied = data["cloud_counts"][graph]
            if (supplied >= 0).any() and not torch.equal(supplied, supplied.new_tensor([na, nb])):
                raise ValueError("Preprocessed cloud counts disagree with the model charge convention")
            contexts.append(CloudContext(positions[start:end], h[start:end], zs, local_energy[graph], na, nb, str(graph), float(self.r_max)))
        return contexts

    def energy_at_state(self, context, state, restricted=True):
        return self.cloud_energy(context, state, restricted)

    def build_observables(self, context, state, restricted=True):
        return cloud_density(context, expand_state(state, context.n_alpha, context.n_beta, restricted))

    def forward(self, *args, **kwargs):
        raise RuntimeError("Use CloudWrapper for training or CloudRunner for explicit prediction policy")
