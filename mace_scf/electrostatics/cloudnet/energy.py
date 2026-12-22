"""Compose replaceable cloud functionals and an electrostatic backend."""
from torch import nn
from .electrostatics import GaussianElectrostatics
from .functionals import CloudFunctionals
from .state import expand_state


class CloudEnergy(nn.Module):
    def __init__(self, feature_dim, options, sigma=1.0, electrostatics=None, functionals=None):
        super().__init__()
        self.electrostatics = electrostatics if electrostatics is not None else GaussianElectrostatics(sigma, options.electron_self_interaction)
        self.functionals = functionals if functionals is not None else CloudFunctionals(feature_dim, options)

    def forward(self, context, x, restricted=True):
        w = expand_state(x, context.n_alpha, context.n_beta, restricted)
        terms = self.functionals(context, w)
        terms.update(local=context.local_energy, coulomb=self.electrostatics(context.positions, context.nuclear_charges, w))
        return sum(terms.values()), terms

    def inner_energy(self, context, restricted=True):
        """Fixed-geometry objective, omitting only the cloud-independent MACE energy."""
        frozen = context.detached()
        coulomb = self.electrostatics.fixed_geometry(frozen.positions, frozen.nuclear_charges)

        def energy(x):
            w = expand_state(x, frozen.n_alpha, frozen.n_beta, restricted)
            return sum(self.functionals(frozen, w).values()) + coulomb(w)
        return energy
