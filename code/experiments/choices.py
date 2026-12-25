"""The choices of BELR, replaced one at a time (a table of the appendix).

    python experiments/choices.py --model edmc10     -> choices/<model>.json: {choice: {alternative: [mean AUROC, mean FPR95]}}

numbers of a channel   'u, w' (BELR) | 'u' | 'w' | 'm, s', divided by the size of the image's maps (root mean square of
                       sqrt(m^2 + s^2) over the channels) | 'u, w with p' (the largest distance p in the place of s)
parts                  'encoder and decoder, u and w' (BELR) | 'encoder and decoder' | 'u and w' | 'one' | 'every block, u and w'
blocks                 of the position: '8 x 8' (BELR) | 'and the first at 16 x 16 of the decoder' | 'and the first two'
breaks                 'T, UD, HS, S16, S8' (BELR) | some of them | 'R, UD, HS, S16, S8' (R: turned by 90 degrees)
width                  'from the position' (BELR) | 'measured' (every image is broken)
ridge                  'leave-one-out' (BELR) | '0.001' | '1': the same number for every model
breaks together        'geometric mean' (BELR) | 'quadratic mean' | 'five rulers' (rho^2 is also averaged over the breaks)
distance               'hyperbolic' (BELR) | 'Fisher-Rao' | 'Jeffreys' | 'Bhattacharyya', of two normal distributions with the positions as
                       means and the widths as standard deviations
neighbours             'nested minima' (BELR) | '1/k' (the k-th nearest training image has this weight) | 'nearest' | 'nearest 10' |
                       'nearest 100' | 'all alike'
way, images            the broken side: 'T' (BELR) | 'R' | 'UD' | 'PJ' (the 8 x 8 patches shuffled)
way, number            of a block: 'log p' (BELR) | 'log s' | 'w' | 'u', the mean over its channels
way, blocks            'all' (BELR) | 'the 8 x 8 stage' | 'before the 8 x 8 stage'
way, covariance        'whole' (BELR) | 'both' (the mean of the two) | 'separate' (one for each side) | 'diagonal'
weight of the way      '0' | '0.25' | '0.5' | '1' (BELR) | '2' | '4' | 'only'

Development images, 10,000 training images, noise seed 0.
"""

import argparse

from common import *

MOVED, ONLY_STRENGTHS = [*BREAKS, "R"], ["PJ"]
VERSIONS = ["image", *MOVED, *ONLY_STRENGTHS]
PARTS = ["encoder and decoder, u and w", "encoder and decoder", "u and w", "one", "every block, u and w"]
DISTANCES = {  # squared, from l = |v - v'|^2 and the widths a, b
    "Fisher-Rao": lambda l, a, b: 2 * torch.acosh(1 + (l / 2 + (a - b) ** 2) / (2 * a * b)) ** 2,
    "Jeffreys": lambda l, a, b: ((a**2 + l) / b**2 + (b**2 + l) / a**2 - 2).clamp_min(0) / 2,
    "Bhattacharyya": lambda l, a, b: l / (4 * (a**2 + b**2)) + 0.5 * ((a**2 + b**2) / (2 * a * b)).log(),
}


class Longer(Versions):
    """reads two more blocks; u and w of every channel, with s and with p; the mean of log p, log s, w and u of every block"""

    def _attach(self):
        self.end, self.last = self.last, self.last + 1
        super()._attach()

    def _after(self, b):
        def hook(module, inputs, out):
            if self.resolution[b] > 1:
                (m, p), s = mean_and_peak(output(out)), spread(output(out))
                u, w = coordinates(m, s)
                self.z.append(torch.stack([p.log().mean(1), s.log().mean(1), w.mean(1), u.mean(1)], 1))
                if b in self.half or b >= self.end:
                    self.v.append(torch.cat([u, w, *coordinates(m, p)], 1).half())
            if b == self.last:
                raise Stop()
            if b in self.edits:
                return on_maps(out, self._edit(b), lambda h: h)

        return hook

    @torch.no_grad()
    def everything(self, images, versions, moved, transform="none", batch=100):
        """v [n, 1 + moved, columns] of the image and of the first versions after it, z [n, versions, 4, blocks], on the CPU"""
        v, z = [], []
        for i in range(0, len(images), batch):
            x = TRANSFORMS[transform](to_tensor(images[i : i + batch], self.device))
            n, self.edits, self.v, self.z = len(x), {}, [], []
            for j, (_, _, place, change) in enumerate(versions):
                if place:
                    self.edits.setdefault(self.places[place], []).append((slice(j * n, (j + 1) * n), change))
            inputs = torch.cat([change(x) if change else x for _, change, _, _ in versions])
            try:
                self.den(inputs + self.sigma * self.noise_image(tuple(x.shape[1:])), self.sigma)
            except Stop:
                pass
            v.append(torch.cat(self.v, 1).view(len(versions), n, -1)[: 1 + moved].transpose(0, 1).cpu())
            z.append(torch.stack(self.z, 2).view(len(versions), n, 4, -1).transpose(0, 1).cpu())
        return torch.cat(v), torch.cat(z)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key = device_of(a.gpu), a.model
net = reader(key, device, kind=Longer)
grid = (64 if key == "in64" else 32) // 8
versions = net.of_the_paper(training=True) + [
    ("R", lambda x: torch.rot90(x, 1, (2, 3)), None, None),
    ("PJ", lambda x: jigsaw(x, grid), None, None),
]
batch = {"in64": 25, "dpceleba": 50}.get(key, 100)
of_train = net.everything(take(CONFIG[key]["train"], some_kept(key)), versions, len(MOVED), batch=batch)
of_paper = lambda x, t: net.everything(x, net.of_the_paper(), len(BREAKS), t, batch)
of_sets = {n: of_paper(take(x, i), t) for n, x, i, t in rows("development", key)}
log(key, "read", tuple(of_train[0].shape))

blocks = net.stage + [net.end, net.last]  # in the order of the columns: u, then w, of every block; then the two with p
strengths = [b for b in range(net.end + 1) if net.resolution[b] > 1]
begin = dict(zip(blocks, np.cumsum([0] + [4 * net.channels[b] for b in blocks])))


def columns_of(more, parts, with_p=False):
    """the parts of the position: lists of the columns of the stored positions"""
    use = net.stage + [net.end, net.last][:more]
    u = {b: [2 * with_p * net.channels[b] + c for c in range(begin[b], begin[b] + net.channels[b])] for b in use}
    w = {b: [c + net.channels[b] for c in u[b]] for b in use}
    sides = [[b for b in use if net.half.get(b, 1) == h] for h in (0, 1)]
    of = lambda numbers, group: [c for b in group for c in numbers[b]]
    return {
        "encoder and decoder, u and w": [of(q, g) for g in sides for q in (u, w)],
        "encoder and decoder": [of(u, g) + of(w, g) for g in sides],
        "u and w": [of(u, use), of(w, use)],
        "one": [of(u, use) + of(w, use)],
        "every block, u and w": [q[b] for b in use for q in (u, w)],
    }[parts]


def reading(f, numbers="u, w", parts=PARTS[0], breaks=BREAKS, more=0, way="T", number=0, where="all"):
    v, z = f
    groups = columns_of(more, parts, numbers == "u, w with p")
    if numbers in ("u", "w"):
        groups = groups[numbers == "w" :: 2]
    which = [0, *(VERSIONS.index(b) for b in (breaks if v is of_train[0] else BREAKS))]
    p = [v[:, which][:, :, g].float() for g in groups]
    if numbers == "m, s":  # back from u and w, in the parts (side, u) and (side, w)
        for i in range(0, len(p), 2):
            u, w = p[i], p[i + 1]
            p[i], p[i + 1] = w.exp() * torch.tanh(u), w.exp() / torch.cosh(u)
        size = torch.cat([q**2 for q in p], 2).sum(2, keepdim=True).div(sum(q.shape[2] for q in p[::2])).sqrt()
        p = [q / size for q in p]
    chosen = {
        "all": slice(0, len(strengths)),
        "the 8 x 8 stage": [i for i, b in enumerate(strengths) if b in net.stage],
        "before the 8 x 8 stage": [i for i, b in enumerate(strengths) if b < net.first],
    }[where]
    z = [z[:, j, number, : len(strengths)][:, chosen] for j in (0, VERSIONS.index(way) if v is of_train[0] else 0)]
    p = torch.cat(p, 2)
    return Reading(p[:, 0], z[0], [len(g) for g in groups], broken=p[:, 1:], z_T=z[1])


class Quadratic(Effect):
    def mean_width(self, squares):
        return (squares * self.moved).sum(1).div(self.moved.sum(0)).clamp_min(1e-12).sqrt()


class Apart:
    """in the place of Effect: a ruler for every break; the position is there once for each of them (repeated)"""

    def __init__(self, training, device):
        self.columns, k = training.columns[: len(PAIRS[0])], len(BREAKS)
        one = lambda b: Reading(self.once(training), training.z, self.columns, broken=training.broken[:, b : b + 1])
        self.effects = [Effect(one(b), device) for b in range(k)]
        mean = self.effects[0].mean.split(self.columns)
        self.mean = torch.cat([mean[p] for parts in PAIRS for p in parts])
        self.tau = self.chosen([e.tau for e in self.effects])

    def once(self, r):
        return r.v[:, : sum(self.columns)]  # T, the first break, moves every part

    def chosen(self, tau):
        return torch.cat([t[:, parts] for t, parts in zip(tau, PAIRS)], 1).clamp_min(1e-6)

    def of(self, r):
        r = Reading(self.once(r), r.z, self.columns)
        return self.chosen([e.of(r) for e in self.effects])

    def whole(self, r):
        return self.of(r)[:, 0]


moved = reading(of_train)[:1000].measured().median(0)[0] > 1e-3
PAIRS = [[p for p, m in enumerate(of_break) if m] for of_break in moved.tolist()]  # for every break the parts that it moves


def repeated(r):
    v = r.v.split(r.columns, 1)
    parts = [p for of_break in PAIRS for p in of_break]
    return Reading(torch.cat([v[p] for p in parts], 1), r.z, [r.columns[p] for p in parts], broken=r.broken, z_T=r.z_T)


def other(f):
    def add(total, product, a, b, c, d):
        s, t = 1 / c, 1 / d
        return total + f((2 * (a + b - product) - s**2 - t**2).clamp_min(1e-9), s, t)

    return type("Other", (Bank,), dict(formula=staticmethod(add)))


scores, out = {}, {}


def add(choice, name, values):
    """values: set -> scores"""
    s = {n: {"s": np.asarray(x)} for n, x in values.items()}
    out.setdefault(choice, {})[name] = summary(s, ID_SET[key])["s"][:2]


def try_(choice, name, kind=Bank, effect=Effect, change=lambda r: r, **options):
    training = change(reading(of_train, **options))
    bank = kind(training, device, effect=effect(training, device))
    s = {n: bank.score(change(reading(f, **options))) for n, f in of_sets.items()}
    add(choice, name, {n: x["BELR"] for n, x in s.items()})
    add(choice, f"{name}, far", {n: x["far"] for n, x in s.items()})
    log(choice, name, [round(x, 2) for x in out[choice][name]])
    save(out, f"choices/{key}.json")
    return bank, s


bank, s = try_("numbers", "u, w")
for w in (0, 0.25, 0.5, 1, 2, 4):
    add("weight of the way", str(w), {n: x["far"] + w * x["way"] for n, x in s.items()})
add("weight of the way", "only", {n: x["way"] for n, x in s.items()})
weights = 1 / torch.arange(1, bank.N + 1, device=device).float()
first = lambda k: lambda rho: rho[:, :k].mean(1)
averages = {"1/k": lambda rho: rho @ weights / weights.sum()}
averages.update({"nearest": first(1), "nearest 10": first(10), "nearest 100": first(100), "all alike": first(None)})
for name, average in averages.items():
    values = {}
    for n, f in of_sets.items():
        r = reading(f)
        rho = torch.cat([average(bank.distance(r[i : i + 200]).sort(1)[0]).cpu() for i in range(0, len(r), 200)])
        values[n] = s[n]["way"] - bank.d * rho.double().numpy()
    add("neighbours", name, values)
for name in ("both", "separate", "diagonal"):
    t = reading(of_train)
    z, z_T = t.z.double(), t.z_T.double()
    m, m_T, C, C_T = z.mean(0), z_T.mean(0), torch.cov(z.T), torch.cov(z_T.T)
    if name == "both":
        C = C_T = (C + C_T) / 2
    if name == "diagonal":
        C = C_T = torch.diag(C.diagonal())
    normal = torch.distributions.MultivariateNormal
    p0, p1 = normal(m, C), normal(m_T, C_T)
    ratio = lambda q: (p0.log_prob(q.z.double()) - p1.log_prob(q.z.double())).numpy()
    add("way, covariance", name, {n: s[n]["far"] + ratio(reading(f)) for n, f in of_sets.items()})
for name in ("u", "w", "m, s", "u, w with p"):
    try_("numbers", name, numbers=name)
for name in PARTS[1:]:
    try_("parts", name, parts=name)
try_("width", "measured", effect=Measured)
for ridge in (0.001, 1.0):
    try_("ridge", f"{ridge:g}", effect=lambda r, device: Effect(r, device, ridges=(ridge,)))
try_("breaks together", "quadratic mean", effect=Quadratic)
try_("breaks together", "five rulers", effect=Apart, change=repeated)
for name, f in DISTANCES.items():
    try_("distance", name, kind=other(f))
of_the_image, of_a_map = tuple(OF_THE_INPUT), ("S16", "S8")
one_less = [tuple(b for b in BREAKS if b != c) for c in BREAKS]
for b in [of_the_image, of_a_map, ("T", "UD"), ("HS", *of_a_map), ("T", *of_a_map), ("R", "UD", "HS", *of_a_map), *one_less]:
    try_("breaks", ", ".join(b), breaks=b)
for more, name in ((1, "and the first at 16 x 16 of the decoder"), (2, "and the first two")):
    try_("blocks", name, more=more)
for name in ("R", "UD", "PJ"):
    try_("way, images", name, way=name)
for number, name in ((1, "log s"), (2, "w"), (3, "u")):
    try_("way, number", name, number=number)
for name in ("the 8 x 8 stage", "before the 8 x 8 stage"):
    try_("way, blocks", name, where=name)
save(out, f"choices/{key}.json")
