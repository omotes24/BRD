"""The distance between images and the score (Section 4).

An image is a point (v, tau) of the upper half space.  Its distance to a training image for one break B is hyperbolic
(Eq. 7):

    cosh rho_B(x, x') = 1 + (|v - v'|^2 + (tau_B - tau_B')^2) / (2 tau_B tau_B')

and the three breaks are combined by rho^2 = mean of rho_B^2 (Eq. 9).  With the training images in the order of their
distance, rho_(1) <= rho_(2) <= ..., the score is

    S(x) = - sum_k w_k rho_(k)(x),    w_k = (1/k) / (1 + 1/2 + ... + 1/N)                            (Eqs. 10 and 11)

A larger score means more in-distribution.  Nothing is trained, and nothing is tuned.
"""

import numpy as np
import torch
from scipy.stats import rankdata


def rho2(l2, tau, tau_bank):
    """squared hyperbolic distances [n, N] from squared distances of the positions l2 [n, N] and widths [n], [N]"""
    a, b = tau[:, None], tau_bank[None, :]
    return torch.acosh(1 + (l2 + (a - b) ** 2) / (2 * a * b)).pow(2)


def rank_weights(N, device):
    w = 1 / torch.arange(1, N + 1, device=device).float()
    return w / w.sum()


class Bank:
    """The training images that are kept: positions v [N, D] and widths tau [N, breaks].

    bank = Bank(v, tau, device);  bank.score(v, tau) -> {"BRD": ..., "position": ..., "width": ...}, each [n]

    BRD        the score S(x)
    position   without a ruler: - sum_k w_k log |v - v_(k)|
    width      without the training images: the mean over the breaks of log tau_B(x)
    """

    def __init__(self, v, tau, device, chunk=5000):
        self.device, self.N = device, len(v)
        self.center = v[:: max(1, self.N // 2000)].float().mean(0).to(device)  # subtracted for accuracy only
        self.tau = tau.to(device).clamp_min(1e-6)
        self.w = rank_weights(self.N, device)
        fits = v.numel() < 4.5e8
        self.v = [self._centered(c) if fits else c for c in v.split(chunk)]
        self.fits = fits

    def _centered(self, v):
        return v.to(self.device).float() - self.center

    def l2(self, v):
        """squared distances |v - v_i|^2 of n images to all training images, [n, N]"""
        q = self._centered(v)
        out = []
        for c in self.v:
            b = c if self.fits else self._centered(c)
            out.append((q**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * q @ b.T)
        return torch.cat(out, 1).clamp_min(1e-9)

    def distance(self, l2, tau, breaks=None):
        """rho [n, N] (Eq. 9)"""
        breaks = range(self.tau.shape[1]) if breaks is None else breaks
        return (sum(rho2(l2, tau[:, j], self.tau[:, j]) for j in breaks) / len(breaks)).sqrt()

    def nearest_first(self, d):
        """- sum_k w_k d_(k)"""
        return -(d.sort(1)[0] @ self.w)

    @torch.no_grad()
    def score(self, v, tau, breaks=None, batch=200):
        breaks = list(range(self.tau.shape[1])) if breaks is None else list(breaks)
        out = {"BRD": [], "position": [], "width": []}
        for a in range(0, len(v), batch):
            l2, t = self.l2(v[a : a + batch]), tau[a : a + batch].to(self.device).clamp_min(1e-6)
            out["BRD"].append(self.nearest_first(self.distance(l2, t, breaks)))
            out["position"].append(self.nearest_first(0.5 * l2.log()))
            out["width"].append(t[:, breaks].log().mean(1))
        return {k: torch.cat(s).float().cpu().numpy() for k, s in out.items()}


def auroc(s_id, s_ood):
    """AUROC (%) of the in-distribution images against the others; ties count one half"""
    r, n, m = rankdata(np.concatenate([s_id, s_ood])), len(s_id), len(s_ood)
    return 100 * float((r[:n].sum() - n * (n + 1) / 2) / (n * m))


def fpr95(s_id, s_ood):
    """share (%) of the other images that pass at the threshold that keeps 95 % of the in-distribution images"""
    return 100 * float((np.asarray(s_ood) >= np.quantile(s_id, 0.05)).mean())
