"""Finite Gaussian Coulomb adapter with explicit self-energy bookkeeping."""
import torch
from graph_longrange.realspace_electrostatics import RealSpaceAnalyticalEnergy


class GaussianElectrostatics(torch.nn.Module):
    def __init__(self, sigma=1.0, electron_self_interaction=False):
        super().__init__()
        if sigma <= 0:
            raise ValueError("Gaussian width must be positive")
        self.electron_self_interaction = electron_self_interaction
        self.backend = RealSpaceAnalyticalEnergy(density_max_l=0, density_smearing_width=sigma, include_self_interaction=True, dtype=torch.get_default_dtype())

    def forward(self, positions, nuclear_charges, w):
        m = len(positions)
        q = nuclear_charges - w.sum(0)
        full = self.backend(q[:, None], positions, torch.zeros(m, dtype=torch.long, device=q.device)).sum()
        nuclear_self = self.backend(nuclear_charges[:, None], positions, torch.arange(m, device=q.device)).sum()
        electron_self = q.new_zeros(())
        if not self.electron_self_interaction and len(w):
            electron_self = self.backend(w.reshape(-1, 1), positions.repeat(len(w), 1), torch.arange(len(w), device=q.device).repeat_interleave(m)).sum()
        return full - nuclear_self - electron_self

    def fixed_geometry(self, positions, nuclear_charges):
        """Cache the same backend's quadratic form for a detached inner solve.

        This callable has weight derivatives only. Reported energies, forces and
        implicit parameter/position response must use the live forward method.
        """
        positions, nuclear_charges = positions.detach(), nuclear_charges.detach()
        q = positions.new_zeros(len(positions), requires_grad=True)
        batch = torch.zeros(len(positions), dtype=torch.long, device=positions.device)
        kernel = torch.autograd.functional.hessian(
            lambda charge: self.backend(charge[:, None], positions, batch).sum(), q).detach()
        nuclear_self = .5 * (nuclear_charges.square() * kernel.diag()).sum()

        def energy(w):
            charge = nuclear_charges - w.sum(0)
            value = .5 * charge @ kernel @ charge - nuclear_self
            if not self.electron_self_interaction:
                value = value - .5 * torch.einsum('pi,ij,pj->', w, kernel, w)
            return value
        return energy
