"""Exchange-symmetric smooth cloud functionals, independent of electrostatics."""
import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, outputs, width=64):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs))


class CloudFunctionals(nn.Module):
    def __init__(self, feature_dim, options):
        super().__init__()
        self.options = options
        self.pool_dim = 3 if options.pooling == "fixed" else options.pool_channels
        self.pool_map = None if options.pooling == "fixed" else mlp(1, self.pool_dim - 1, 16)
        self.atomic = mlp(feature_dim + 2 * self.pool_dim, 1, options.head_width)
        if options.whole_cloud:
            self.cloud_map = mlp(feature_dim + 1 + 2 * self.pool_dim, 16, options.head_width)
            self.cloud_energy = mlp(16, 1, options.head_width)
        if options.spreading:
            self.pair_map = mlp(2 * feature_dim + 1, 1, options.head_width)

    def phi(self, w):
        w = w.unsqueeze(-1)
        return torch.cat((w, w.square(), w.pow(3)), -1) if self.pool_map is None else torch.cat((w, w * self.pool_map(w)), -1)

    def forward(self, context, w):
        h, r, na = context.features, context.positions, context.n_alpha
        mapped = self.phi(w)
        pools = (mapped[:na].sum(0), mapped[na:].sum(0))
        atomic = 0.5 * (self.atomic(torch.cat((h, *pools), -1)).sum() + self.atomic(torch.cat((h, *pools[::-1]), -1)).sum())
        whole = atomic.new_zeros(())
        if self.options.whole_cloud:
            for start, end, spin in ((0, na, 0), (na, len(w), 1)):
                ws, ms = w[start:end], mapped[start:end]
                args = torch.cat((h.expand(len(ws), -1, -1), ws.unsqueeze(-1), pools[spin].unsqueeze(0) - ms, pools[1-spin].expand(len(ws), -1, -1)), -1)
                xi = (ws.unsqueeze(-1) * self.cloud_map(args)).sum(1)
                whole = whole + self.cloud_energy(xi).sum()
        # Relative coordinates avoid cancellation under translations.
        displacement = r[:, None, :] - r[None, :, :]
        distance2 = displacement.square().sum(-1)
        compactness = 0.5 * self.options.compactness * torch.einsum('ai,aj,ij->', w, w, distance2)
        spreading = atomic.new_zeros(())
        if self.options.spreading:
            i, j = torch.triu_indices(len(r), len(r), 1, device=r.device)
            x = distance2[i, j].sqrt() / context.cutoff
            cutoff = torch.where(x < 1, 1 - 10*x**3 + 15*x**4 - 6*x**5, torch.zeros_like(x))
            args = torch.cat((h[i] + h[j], (h[i] - h[j]).square(), x.unsqueeze(-1)), -1)
            coupling = cutoff * F.softplus(self.pair_map(args).squeeze(-1))
            smooth = (w + self.options.spreading_epsilon).sqrt() - self.options.spreading_epsilon**0.5
            spreading = -2 * (coupling * (smooth[:, i] * smooth[:, j]).sum(0)).sum()
        return dict(atomic_functional=atomic, whole_cloud=whole, compactness=compactness, spreading=spreading)
