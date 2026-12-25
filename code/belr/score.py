"""The score (Section 4): how far an image lies from the training images, and which way, both measured by the breaks.

The width without breaking (Section 3.4).  How far a break moves an image is nearly a linear function of its position.  Least squares over
the training images and their broken versions gives this function,

    v_B - v  ~  M_B (v - mean) + b_B                                                                                    (Eq. 6)

with the ridge out of RIDGES that has the smallest leave-one-out error over the same images, for every break on its own.  The width of an
image that is judged is the length of the right side; that of a training image comes from the function without this image, which has a closed
form.  tau of a part is the geometric mean over the breaks.  So an image that is judged goes through the network once, as it is.

How far.  In one part of the position an image is a point (v, tau) of the upper half space.  Its distance to a training image is hyperbolic:

    cosh rho(x, x') = (|v - v'|^2 + tau^2 + tau'^2) / (2 tau tau')                                                         (Eq. 8)

rho^2 is averaged over the four parts.  The training images, in a random order, are cut into groups of m = 1, 2, 4, ..., N, and

    rhobar(x) = mean over m of the mean over the groups of the smallest rho(x, x') in a group                               (Eq. 10)

The number of training images within the distance rho grows like exp(d rho), as the volume of a hyperbolic ball does; d is read off the
training images: log 10 over the mean growth of the distance from their nearest neighbour to the tenth.  So - d rhobar(x) is a log density.

Which way.  The strengths z of the training images and those of their transposed versions are taken as two normal distributions with
one covariance, that of the training images (Eq. 11).  Both terms are logarithms of densities, so they are added as they are:

    S(x) = - d rhobar(x) + log p(z(x) | whole) - log p(z(x) | transposed)                                                  (Eq. 12)

A larger score means more in-distribution.  Everything comes in closed form from the training images; no coefficient is set by hand.
"""

import itertools
import math

import numpy as np
import torch
from scipy.stats import rankdata

RIDGES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)  # times the mean over the coordinates of the sum of their squares
CHUNK = 5000


class Effect:
    """What the breaks do to an image, as a linear function of its position.

    effect = Effect(training, device)     training: Reading of the training images, with their broken versions
    effect.tau                            widths of the training images [N, parts], each from the function without that image
    effect.of(reading)                    widths [n, parts] of other images
    effect.whole(reading)                 log width of the whole position [n]: geometric mean over the breaks
    effect.ridge, effect.unexplained      for every break: the ridge, and the share of the squared displacement that the function leaves
                                          (leave-one-out)

    Lengths are divided by the root of the number of columns of the part.
    """

    def __init__(self, training, device, ridges=RIDGES):
        self.device, self.columns, self.ends = device, list(training.columns), np.cumsum([0] + list(training.columns))
        self.share = torch.tensor(self.columns, device=device) / sum(self.columns)
        N, D = training.v.shape
        self.mean = sum(c.to(device).float().sum(0) for c in training.v.split(CHUNK)) / N
        x = torch.cat([(c.to(device).float() - self.mean).half() for c in training.v.split(CHUNK)])
        p, squares, self.basis = self._principal(x, N, D)
        if self.dual:
            self.basis = self.basis.half()
        unit = float(squares.sum()) / D
        shrink = {r: 1 / (squares + r * unit) for r in ridges}
        own = {r: torch.cat([(c * c * s).sum(1) for c in p.split(CHUNK)]).add(1 / N).clamp_max(0.999) for r, s in shrink.items()}
        self.ridge, self.unexplained, self.maps, lengths = [], [], [], []
        for b in range(training.broken.shape[1]):
            error, total, squared, pieces = dict.fromkeys(ridges, 0.0), 0.0, {r: [] for r in ridges}, []
            for part in self.parts():
                of_part = {r: torch.zeros(N, device=device) for r in ridges}
                for some in self._some(part):
                    y = [q[:, b, some].to(device).float() for q in training.broken.split(CHUNK)]
                    y = torch.cat([q - c[:, some].float() - self.mean[some] for q, c in zip(y, x.split(CHUNK))])
                    total += float(y.pow(2).sum())
                    b_B = y.mean(0)
                    y -= b_B
                    a = p.T @ y
                    for r, s in shrink.items():
                        m, square = a * s[:, None], []
                        for q, c, h in zip(y.split(CHUNK), p.split(CHUNK), own[r].split(CHUNK)):
                            left = (q - c @ m) / (1 - h)[:, None]
                            error[r] += float(left.pow(2).sum())
                            square.append((q - left + b_B).pow(2).sum(1))
                        of_part[r] += torch.cat(square)
                    pieces.append((a.cpu() if self.dual else a, b_B))
                for r in ridges:
                    squared[r].append(of_part[r] / (part.stop - part.start))
            r = min(error, key=error.get)
            self.ridge.append(r)
            self.unexplained.append(error[r] / max(total, 1e-30))
            self.maps += self._maps(pieces, shrink[r][:, None])
            lengths.append(torch.stack(squared[r], 1))
        if not self.dual:
            self.basis = None
        lengths = torch.stack(lengths, 1)
        # a break that does not move a part has no width there (S8 in a stage with one block in the encoder)
        self.moved = (lengths.median(0)[0] > 1e-9).float()
        self.tau = self.mean_width(lengths)

    def _some(self, part):
        """the columns of a part; in smaller pieces where there are more columns than images"""
        step = CHUNK if self.dual else part.stop - part.start
        return [slice(c, min(c + step, part.stop)) for c in range(part.start, part.stop, step)]

    def _maps(self, pieces, s):
        """one break, for every part: the matrix and the shift; where there are more columns than images, the quadratic form that gives the
        squared length from the coordinates along the axes"""
        if not self.dual:
            return [((self.basis @ (a * s)).half(), b_B) for a, b_B in pieces]
        out, pieces = [], iter(pieces)
        for part in self.parts():
            G, g, one = 0.0, 0.0, 0.0
            for _ in self._some(part):
                a, b_B = next(pieces)
                m = a.to(self.device) * s
                G, g, one = G + m @ m.T, g + m @ b_B, one + b_B @ b_B
            out.append((G, g, one))
        return out

    def _principal(self, x, N, D):
        """the images along the principal axes [N, axes], the sum of squares along every axis, the axes [D, axes]"""
        self.dual = N <= D
        if self.dual:
            product = torch.cat([c.float() @ x.float().T for c in x.split(CHUNK)])
            squares, u = torch.linalg.eigh(product)
            keep = squares > 1e-6 * squares.max()
            squares, u = squares[keep], u[:, keep]
            axes = torch.cat([c.float().T @ u for c in x.split(D // 8 + 1, 1)]) / squares.sqrt()
            return u * squares.sqrt(), squares, axes
        scatter = torch.zeros(D, D, device=x.device)
        for c in x.split(CHUNK):
            scatter += c.float().T @ c.float()
        squares, axes = torch.linalg.eigh(scatter)
        del scatter
        return torch.cat([c.float() @ axes for c in x.split(CHUNK)]), squares.clamp_min(0), axes

    def parts(self):
        return [slice(int(a), int(b)) for a, b in zip(self.ends, self.ends[1:])]

    def mean_width(self, squares):
        """geometric mean over the breaks, from the mean squares [n, breaks, parts]"""
        return (squares.clamp_min(1e-12).log() * self.moved).sum(1).div(2 * self.moved.sum(0)).exp()

    def squares(self, r):
        """mean squares [n, breaks, parts] of the displacements that the function gives for the images of a reading"""
        x = r.v.to(self.device).float() - self.mean
        if self.dual:
            x = sum(c @ axes.float() for c, axes in zip(x.split(CHUNK, 1), self.basis.split(CHUNK)))
            lengths = [((x @ G * x).sum(1) + 2 * x @ g + one).clamp_min(0) / n for (G, g, one), n in zip(self.maps, itertools.cycle(self.columns))]
        else:
            x = x.half()
            lengths = [((x @ m).float() + b_B).pow(2).mean(1) for m, b_B in self.maps]
        return torch.stack(lengths, 1).view(len(x), -1, len(self.columns))

    def of(self, r):
        return self.mean_width(self.squares(r))

    def whole(self, r):
        return (self.squares(r) @ self.share).clamp_min(1e-12).log().mean(1) / 2


class Measured:
    """In the place of Effect: the widths measured by breaking every image, also those that are judged (their readings need measure=True)."""

    def __init__(self, training, device):
        self.device, self.mean = device, (sum(c.float().sum(0) for c in training.v.split(CHUNK)) / len(training)).to(device)
        self.scale, self.D = torch.tensor(training.columns).float().rsqrt(), sum(training.columns)
        lengths = torch.cat([training[i : i + CHUNK].measured() for i in range(0, len(training), CHUNK)])
        self.moved = (lengths.median(0)[0] > 1e-3).float()
        self.tau = self.of_lengths(lengths).to(device)

    def of_lengths(self, lengths):
        """geometric mean over the breaks, of lengths [n, breaks, parts]"""
        scale, moved = self.scale.to(lengths.device), self.moved.to(lengths.device)
        return ((lengths * scale).clamp_min(1e-6).log() * moved).sum(1).div(moved.sum(0)).exp()

    def of(self, r):
        return self.of_lengths(r.measured()).to(self.device)

    def whole(self, r):
        return r.width.to(self.device) - math.log(self.D) / 2


def add_rho2(total, product, a, b, c, d):
    """total + rho^2 [n, N] of one part.  product: v v';  a [n, 1] = (|v|^2 + tau^2) / 2, c [n, 1] = 1 / tau;  b, d [1, N]: the same of the
    training images"""
    return total + torch.acosh(((a + b - product) * (c * d)).clamp_min(1)).pow(2)


def nested_minima(rho):
    """mean over m = 1, 2, 4, ... of the mean over groups of m columns of the smallest value in a group (Eq. 10)"""
    total, sizes = rho.mean(1), 1
    while rho.shape[1] > 1:
        if rho.shape[1] % 2:
            rho = torch.cat([rho, rho[:, -1:]], 1)
        rho = torch.minimum(rho[:, ::2], rho[:, 1::2])
        total, sizes = total + rho.mean(1), sizes + 1
    return total / sizes


class Bank:
    """The training images that are kept.

    bank = Bank(training, device)     training: Reading of these images, read with training=True
    bank.score(reading)               {"BELR": S, "far": - d rhobar, "way": the log ratio, "position", "width"}, each [n]

    position    without a ruler: - the nested minima of log |v - v'|
    width       without the positions of the training images: log width of the whole position
    effect      gives the widths; another one can be passed for the experiments: .mean, .tau [N, parts], .of(reading) and .whole(reading)
    """

    formula = staticmethod(add_rho2)

    def __init__(self, training, device, effect=None, compiled=False, seed=0):
        order = torch.from_numpy(np.random.RandomState(seed).permutation(len(training)))  # the groups are random
        self.effect = effect or Effect(training, device)
        self.device, self.N, self.columns, self.order = device, len(training), list(training.columns), order
        self.ends, self.add = np.cumsum([0] + self.columns), torch.compile(self.formula) if compiled else self.formula
        self.average = torch.compile(nested_minima) if compiled else nested_minima
        self.tau = self.effect.tau[order.to(device)]
        self.bank = self._factors((training.v[c] for c in order.split(CHUNK)), self.tau)
        self.bank = [(x, half.T, one.T) for x, half, one in self.bank]
        self.d = self._growth()
        self.way = None if training.z_T is None else self._direction(training)

    def _factors(self, chunks, tau):
        """for every part: v / sqrt(columns) in half precision, (|v|^2 + tau^2) / 2 and 1 / tau"""
        out = [[] for _ in self.columns]
        for v in chunks:
            v = v.to(self.device).float() - self.effect.mean
            for p, q in enumerate(out):
                x = v[:, self.ends[p] : self.ends[p + 1]] * self.columns[p] ** -0.5
                q.append((x.half(), x.pow(2).sum(1, keepdim=True)))
        out = [[torch.cat(c) for c in zip(*q)] for q in out]
        return [(x, (l2 + tau[:, p, None] ** 2) / 2, 1 / tau[:, p, None]) for p, (x, l2) in enumerate(out)]

    def _distance(self, factors):
        total = torch.zeros(len(factors[0][0]), self.N, device=self.device)
        for (x, a, c), (y, b, d) in zip(factors, self.bank):
            total = self.add(total, x @ y.T, a, b, c, d)
        return (total / len(self.columns)).sqrt()

    @torch.no_grad()
    def distance(self, r):
        """rho [n, N] (Eq. 8, averaged over the parts), the training images in the order bank.order"""
        return self._distance(self._factors([r.v], self.effect.of(r)))

    @torch.no_grad()
    def among(self, i):
        """rho of the training images i to all of them, each infinitely far from itself"""
        rho = self._distance([(x[i], b[0, i, None], d[0, i, None]) for x, b, d in self.bank])
        rho[torch.arange(len(i)), i] = math.inf
        return rho

    def _gap(self, factors):
        l2 = torch.zeros(len(factors[0][0]), self.N, device=self.device)
        for p, ((x, a, c), (y, b, d)) in enumerate(zip(factors, self.bank)):
            l2 += 2 * self.columns[p] * (a - 0.5 / c**2 + b - 0.5 / d**2 - x @ y.T)
        return l2.clamp_min(1e-9).sqrt()

    @torch.no_grad()
    def gap(self, r):
        """|v - v'| [n, N], without a ruler; the training images in the order bank.order"""
        return self._gap(self._factors([r.v], torch.ones(len(r), len(self.columns), device=self.device)))

    def _growth(self, n=1000, last=10):
        """d (Section 4.2): from n training images, each without itself"""
        some = torch.arange(min(n, self.N), device=self.device).split(50)  # the first ones: their order is random
        near = torch.cat([self.among(i).topk(last, 1, largest=False).values for i in some])
        return math.log(last) / float((near[:, -1] - near[:, 0]).mean())

    def _direction(self, training):
        """g and c with log p(z | whole) - log p(z | transposed) = c - z g"""
        z = training.z.double().to(self.device)
        mean, shift = z.mean(0), training.z_T.double().to(self.device).mean(0) - z.mean(0)
        g = torch.linalg.solve(torch.atleast_2d(torch.cov(z.T)), shift)
        return g, mean @ g + shift @ g / 2

    def far(self, r):
        return -self.d * self.average(self.distance(r)).double()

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
            s["position"], s["width"] = -self.average(self.gap(q).log()), self.effect.whole(q)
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
