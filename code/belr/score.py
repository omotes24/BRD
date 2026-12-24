"""The score (Section 4): how far an image lies from the training images, and which way, both measured by the breaks.

How far.  For one part of the position and one break B an image is a point (v, tau_B) of the upper half space.  Its distance
to a training image is hyperbolic (Eq. 7):

    cosh rho_B(x, x') = (|v - v'|^2 + tau_B^2 + tau_B'^2) / (2 tau_B tau_B')

rho^2 is the mean of rho_B^2 over the breaks, over the four parts, and over the two images x and T(x), where T(x) is compared
with the transposed training image (Eq. 9).  With the training images in the order of their distance, rho_(1) <= rho_(2) <= ...

    rhobar(x) = sum_k w_k rho_(k)(x),    w_k = (1/k) / (1 + 1/2 + ... + 1/N)                                 (Eqs. 10, 11)

The number of training images within the distance rho grows like exp(d rho), as the volume of a hyperbolic ball does; d is
read off the training images: log 10 over the mean growth of the distance from their nearest neighbour to the tenth.
So - d rhobar(x) is a log density.

Which way.  The strengths z of the training images and those of their transposed versions are taken as two normal
distributions with one covariance, that of the training images (Eq. 12).  Both terms are logarithms of densities, so they are added
as they are:

    S(x) = - d rhobar(x) + log p(z(x) | whole) - log p(z(x) | transposed)                                           (Eq. 13)

A larger score means more in-distribution.  Nothing is trained, no coefficient is set by hand.
"""

import math

import numpy as np
import torch
from scipy.stats import rankdata


def rank_weights(N, device):
    w = 1 / torch.arange(1, N + 1, device=device).float()
    return w / w.sum()


def add_rho2(total, product, a, b, c, d):
    """total + sum over the breaks of rho_B^2, all [n, N], for one part of the position.

    product  v v'      a [n, breaks] = (|v|^2 + tau^2) / 2     c [n, breaks] = 1 / tau        b and d: the same of the training images
    """
    for j in range(a.shape[1]):
        cosh = (a[:, j, None] + b[None, :, j] - product) * (c[:, j, None] * d[None, :, j])
        total = total + torch.acosh(cosh.clamp_min(1)).pow(2)
    return total


class Bank:
    """The training images that are kept.

    bank = Bank(training, device)     training: Reading of these images, read with training=True
    bank.score(reading)               {"BELR": S, "far": - d rhobar, "way": the log ratio, "position", "width"}, each [n]

    position    without a ruler: - sum_k w_k log |v - v_(k)|
    width       without the training images: the mean over the breaks of log |v - v_B|, of the whole position
    versions, breaks: which of them the distance is made of (for the experiments; the score uses all)
    """

    formula = staticmethod(add_rho2)

    def __init__(self, training, device, versions=(0, 1), breaks=None, compiled=False):
        self.device, self.N, self.ends = device, len(training), np.cumsum([0] + training.columns)
        self.breaks = list(range(training.tau.shape[1])) if breaks is None else list(breaks)
        self.versions = [i for i in versions if (training.v, training.v_T)[i] is not None]
        # a break that does not move a part has no width there (S8 in a stage with one block in the encoder)
        moved = training.tau[:1000].amax(0) > 1e-3
        self.moved = {p: [j for j in self.breaks if moved[j, p]] for p in range(len(training.columns))}
        self.moved = {p: breaks for p, breaks in self.moved.items() if breaks}
        self.count = len(self.versions) * sum(len(j) for j in self.moved.values())
        self.w, self.add = rank_weights(self.N, device), torch.compile(self.formula) if compiled else self.formula
        self.center = {}  # subtracted for accuracy only
        self.bank = self._factors(training)
        self.d = self._growth(training)
        self.way = None if training.z_T is None else self._direction(training)

    def _factors(self, r):
        """for every version and part: the numbers that add_rho2 needs; lengths are divided by the root of the number of columns"""
        out = []
        for i in self.versions:
            for p, breaks in self.moved.items():
                x = (r.v, r.v_T)[i][:, self.ends[p] : self.ends[p + 1]].to(self.device).float()
                if (i, p) not in self.center:
                    self.center[i, p] = x[:: max(1, self.N // 2000)].mean(0)
                unit = x.shape[1] ** -0.5
                x, tau = (x - self.center[i, p]) * unit, r.tau[:, breaks, p].to(self.device).clamp_min(1e-6) * unit
                out.append((x.half(), (x.pow(2).sum(1, keepdim=True) + tau**2) / 2, 1 / tau))
        return out

    @torch.no_grad()
    def distance(self, r):
        """rho [n, N] (Eq. 9)"""
        total = torch.zeros(len(r), self.N, device=self.device)
        for (x, a, c), (y, b, d) in zip(self._factors(r), self.bank):
            total = self.add(total, x @ y.T, a, b, c, d)
        return (total / self.count).sqrt()

    @torch.no_grad()
    def gap(self, r):
        """|v - v'| [n, N], without a ruler"""
        l2 = torch.zeros(len(r), self.N, device=self.device)
        for p, (x, a, c), (y, b, d) in zip(self.moved, self._factors(r), self.bank):  # the parts of x itself come first
            half = (a - 0.5 / c**2)[:, :1] + (b - 0.5 / d**2)[:, 0]
            l2 += 2 * int(self.ends[p + 1] - self.ends[p]) * (half - x @ y.T)
        return l2.clamp_min(1e-9).sqrt()

    def _growth(self, training, n=1000, last=10):
        """d (Section 4.2): from n training images, each without itself"""
        own, near = np.sort(np.random.RandomState(0).choice(self.N, min(n, self.N), replace=False)), []
        for i in range(0, len(own), 50):
            rho = self.distance(training[own[i : i + 50]])
            rho[torch.arange(len(rho)), torch.from_numpy(own[i : i + 50]).to(self.device)] = math.inf
            near.append(rho.topk(last, 1, largest=False).values)
        near = torch.cat(near)
        return math.log(last) / float((near[:, -1] - near[:, 0]).mean())

    def _direction(self, training):
        """g and c with log p(z | whole) - log p(z | transposed) = c - z g"""
        z = training.z.double().to(self.device)
        mean, shift = z.mean(0), training.z_T.double().to(self.device).mean(0) - z.mean(0)
        g = torch.linalg.solve(torch.atleast_2d(torch.cov(z.T)), shift)
        return g, mean @ g + shift @ g / 2

    def nearest_first(self, rho):
        """sum_k w_k rho_(k) (Eq. 11)"""
        return rho.sort(1)[0] @ self.w

    def far(self, r):
        return -self.d * self.nearest_first(self.distance(r)).double()

    def which_way(self, r):
        if self.way is None:
            return torch.zeros(len(r), device=self.device).double()
        g, c = self.way
        return c - r.z.to(self.device).double() @ g

    @torch.no_grad()
    def score(self, r, batch=200):
        out = {}
        for i in range(0, len(r), batch):
            q = r[i : i + batch]
            s = {"far": self.far(q), "way": self.which_way(q)}
            s["position"] = -self.nearest_first(self.gap(q).log())
            s["width"] = q.width[:, self.breaks].clamp_min(1e-6).log().mean(1)
            for k, x in {"BELR": s["far"] + s["way"], **s}.items():
                out.setdefault(k, []).append(x.cpu())
        return {k: torch.cat(x).numpy() for k, x in out.items()}


def auroc(s_id, s_ood):
    """AUROC (%) of the in-distribution images against the others; ties count one half"""
    r, n, m = rankdata(np.concatenate([s_id, s_ood])), len(s_id), len(s_ood)
    return 100 * float((r[:n].sum() - n * (n + 1) / 2) / (n * m))


def fpr95(s_id, s_ood):
    """share (%) of the other images that pass at the threshold that keeps 95 % of the in-distribution images"""
    return 100 * float((np.asarray(s_ood) >= np.quantile(s_id, 0.05)).mean())
