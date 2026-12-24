"""The choices of BELR, replaced one at a time (a table of the appendix).

    python experiments/choices.py --model edmc10     -> choices/<model>.json: {choice: {alternative: [mean AUROC, mean FPR95]}}

numbers of a channel   'u, w' (BELR) | 'u' | 'w' | 'm, p' and 'm', divided by the size of the image's maps (root mean square of
                       sqrt(m^2 + p^2) over the channels)
parts                  'encoder and decoder, u and w' (BELR) | 'encoder and decoder' | 'u and w' | 'one' | 'every block, u and w'
images                 'x and T(x)' (BELR) | 'x'
distance               'hyperbolic' (BELR) | 'Fisher-Rao' | 'Jeffreys' | 'Bhattacharyya', of two normal distributions with the positions as
                       means and the widths as standard deviations
breaks                 of the distance: 'T, S16, S8' (BELR) | two of them | one of them | 'R, S16, S8' (R: turned by 90 degrees)
blocks                 of the position: '8 x 8' (BELR) | 'and the first at 16 x 16 of the decoder' | 'and the first two'
neighbours             weights '1/k' (BELR) | 'nearest' | 'nearest 10' | 'nearest 100' | 'all alike'
way, images            the broken side: 'T' (BELR) | 'R' | 'UD' (upside down) | 'PJ' (the 8 x 8 patches shuffled)
way, number            of a block: 'log p' (BELR) | 'w' | 'u', the mean over its channels
way, blocks            'all' (BELR) | 'the 8 x 8 stage' | 'before the 8 x 8 stage'
way, covariance        'whole' (BELR) | 'both' (the mean of the two) | 'separate' (one for each side) | 'diagonal'
weight of the way      '0' | '0.25' | '0.5' | '1' (BELR) | '2' | '4' | 'only'

Development images, 10,000 training images, noise seed 0.
"""

import argparse

from common import *

SHUFFLED, OTHERS = ["T", "S16", "S8", "R"], ["UD", "PJ"]
VERSIONS = ["image", *SHUFFLED, *OTHERS]
PARTS = ["encoder and decoder, u and w", "encoder and decoder", "u and w", "one", "every block, u and w"]
DISTANCES = {  # squared, from l = |v - v'|^2 and the widths a, b
    "Fisher-Rao": lambda l, a, b: 2 * torch.acosh(1 + (l / 2 + (a - b) ** 2) / (2 * a * b)) ** 2,
    "Jeffreys": lambda l, a, b: ((a**2 + l) / b**2 + (b**2 + l) / a**2 - 2).clamp_min(0) / 2,
    "Bhattacharyya": lambda l, a, b: l / (4 * (a**2 + b**2)) + 0.5 * ((a**2 + b**2) / (2 * a * b)).log(),
}


class Longer(Versions):
    """reads two more blocks; u and w of every channel, the mean of log p, w and u of every block"""

    def _attach(self):
        self.end, self.last = self.last, self.last + 1
        super()._attach()

    def _after(self, b):
        def hook(module, inputs, out):
            if self.resolution[b] > 1:
                m, p = mean_and_peak(output(out))
                u, w = coordinates(m, p)
                self.z.append(torch.stack([p.log().mean(1), w.mean(1), u.mean(1)], 1))
                if b in self.half or b >= self.end:
                    self.v.append(torch.cat([u, w], 1).half())
            if b == self.last:
                raise Stop()
            if b in self.edits:
                return on_maps(out, self._edit(b), lambda h: h)

        return hook

    def _edit(self, b):
        def edit(h):
            h = h.clone()
            for rows_, change in self.edits[b]:
                h[rows_] = change(h[rows_]).clone()
            return h

        return edit

    @torch.no_grad()
    def everything(self, images, versions, transform="none", batch=100):
        """v [n, versions, columns], z [n, versions, 3, blocks], on the CPU"""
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
            v.append(torch.cat(self.v, 1).view(len(versions), n, -1)[: 1 + len(SHUFFLED)].transpose(0, 1).cpu())
            z.append(torch.stack(self.z, 2).view(len(versions), n, 3, -1).transpose(0, 1).cpu())
        return torch.cat(v), torch.cat(z)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key = device_of(a.gpu), a.model
net = reader(key, device, kind=Longer)
grid = (64 if key == "in64" else 32) // 8
versions = net.of_the_paper() + [
    ("R", lambda x: torch.rot90(x, 1, (2, 3)), None, None),
    ("UD", TRANSFORMS["vflip"], None, None),
    ("PJ", lambda x: jigsaw(x, grid), None, None),
]
batch = {"in64": 30, "dpceleba": 50}.get(key, 100)
of_train = net.everything(take(CONFIG[key]["train"], some_kept(key)), versions, batch=batch)
of_sets = {n: net.everything(take(x, i), versions, t, batch) for n, x, i, t in rows("development", key)}
log(key, "read", tuple(of_train[0].shape))

blocks = net.stage + [net.end, net.last]  # in the order of the columns: u, then w, of every block
strengths = [b for b in range(net.end + 1) if net.resolution[b] > 1]
begin = dict(zip(blocks, np.cumsum([0] + [2 * net.channels[b] for b in blocks])))


def columns_of(more, parts):
    """the parts of the position: lists of the columns of the stored positions"""
    use = net.stage + [net.end, net.last][:more]
    u = {b: list(range(begin[b], begin[b] + net.channels[b])) for b in use}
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


def reading(f, numbers="u, w", parts=PARTS[0], breaks=("T", "S16", "S8"), more=0, way="T", number=0, where="all"):
    v, z = f
    groups = columns_of(more, parts)
    if numbers in ("u", "w"):
        groups = groups[numbers == "w" :: 2]
    which = [0, 1, *(VERSIONS.index(b) for b in breaks)]
    p = [v[:, which][:, :, g].float() for g in groups]
    if numbers in ("m, p", "m"):  # back from u and w, in the parts (side, u) and (side, w)
        for i in range(0, len(p), 2):
            u, w = p[i], p[i + 1]
            p[i], p[i + 1] = w.exp() * torch.tanh(u), w.exp() / torch.cosh(u)
        size = torch.cat([q**2 for q in p], 2).sum(2, keepdim=True).div(sum(q.shape[2] for q in p[::2])).sqrt()
        p = [q / size / q.shape[2] ** 0.5 for q in (p if numbers == "m, p" else p[::2])]
    tau = torch.stack([(q[:, 2:] - q[:, :1]).norm(dim=2) for q in p], 2)
    chosen = {
        "all": slice(0, len(strengths)),
        "the 8 x 8 stage": [i for i, b in enumerate(strengths) if b in net.stage],
        "before the 8 x 8 stage": [i for i, b in enumerate(strengths) if b < net.first],
    }[where]
    z = [z[:, j, number, : len(strengths)][:, chosen] for j in (0, VERSIONS.index(way))]
    return Reading(torch.cat([q[:, 0] for q in p], 1), torch.cat([q[:, 1] for q in p], 1), tau, *z, [q.shape[2] for q in p])


def other(f):
    def add(total, product, a, b, c, d):
        for j in range(a.shape[1]):
            s, t = 1 / c[:, j, None], 1 / d[None, :, j]
            total = total + f((2 * (a[:, j, None] + b[None, :, j] - product) - s**2 - t**2).clamp_min(1e-9), s, t)
        return total

    return type("Other", (Bank,), dict(formula=staticmethod(add)))


scores, out = {}, {}


def add(choice, name, values):
    """values: set -> scores"""
    s = {n: {"s": np.asarray(x)} for n, x in values.items()}
    out.setdefault(choice, {})[name] = summary(s, ID_SET[key])["s"][:2]


def try_(choice, name, kind=Bank, versions=(0, 1), **options):
    bank = kind(reading(of_train, **options), device, versions=versions)
    s = {n: bank.score(reading(f, **options)) for n, f in of_sets.items()}
    add(choice, name, {n: x["BELR"] for n, x in s.items()})
    add(choice, f"{name}, far", {n: x["far"] for n, x in s.items()})
    log(choice, name, [round(x, 2) for x in out[choice][name]])
    return bank, s


bank, s = try_("numbers", "u, w")
for w in (0, 0.25, 0.5, 1, 2, 4):
    add("weight of the way", str(w), {n: x["far"] + w * x["way"] for n, x in s.items()})
add("weight of the way", "only", {n: x["way"] for n, x in s.items()})
for name, k in {"nearest": 1, "nearest 10": 10, "nearest 100": 100, "all alike": None}.items():
    values = {}
    for n, f in of_sets.items():
        r = reading(f)
        rho = torch.cat([bank.distance(r[i : i + 200]).sort(1)[0][:, :k].mean(1).cpu() for i in range(0, len(r), 200)])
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
for name in ("u", "w", "m, p", "m"):
    try_("numbers", name, numbers=name)
for name in PARTS[1:]:
    try_("parts", name, parts=name)
try_("images", "x", versions=(0,))
for name, f in DISTANCES.items():
    try_("distance", name, kind=other(f))
for b in (("T", "S16"), ("T", "S8"), ("S16", "S8"), ("T",), ("S16",), ("S8",), ("R", "S16", "S8")):
    try_("breaks", ", ".join(b), breaks=b)
for more, name in ((1, "and the first at 16 x 16 of the decoder"), (2, "and the first two")):
    try_("blocks", name, more=more)
for name in ("R", "UD", "PJ"):
    try_("way, images", name, way=name)
for number, name in ((1, "w"), (2, "u")):
    try_("way, number", name, number=number)
for name in ("the 8 x 8 stage", "before the 8 x 8 stage"):
    try_("way, blocks", name, where=name)
save(out, f"choices/{key}.json")
