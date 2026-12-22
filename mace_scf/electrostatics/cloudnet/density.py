"""Monopole observables in the same Cartesian convention as input positions."""


def cloud_density(context, w):
    charges = context.nuclear_charges - w.sum(0)
    spin = w[:context.n_alpha].sum(0) - w[context.n_alpha:].sum(0)
    return {"density_coefficients": charges[:, None], "dipole": (charges[:, None] * context.positions).sum(0), "spin_density": spin}
