"""The choices of BRD, replaced one at a time (a table of the appendix).

    python experiments/choices.py --model edmc10     -> choices/<model>.json: {choice: {alternative: [mean AUROC, mean FPR95]}}

numbers of a channel   'u, w' (BRD) | 'u' | 'w' | 'm, p' and 'm', divided by the size of the image's maps (root mean square of
                       sqrt(m^2 + p^2) over the channels)
distance               'hyperbolic' (BRD) | 'Fisher-Rao' | 'Jeffreys' | 'Bhattacharyya', of two normal distributions with the positions as
                       means and the widths as standard deviations
breaks                 'T, S16, S8' (BRD) | 'T, S16' | 'T, S8' | 'R, S16, S8' (R: turned by 90 degrees)
blocks                 'to the first at 16 x 16' (BRD) | 'two more'
exponents              'b, c': - sum_k w_k log(r_(k) / tau_(k)^b) + c log tau(x), r^2 = |v - v'|^2 + (tau - tau')^2, with one width per image,
                       the geometric mean of its three widths; 56 pairs of b and c (Section 6.7)

Development images, 10,000 training images, noise seed 0, weights 1/k.
"""

import argparse

from common import *

DISTANCES = {  # squared, from l = |v - v'|^2 and the widths a, b
    "hyperbolic": lambda l, a, b: torch.acosh(1 + (l + (a - b) ** 2) / (2 * a * b)) ** 2,
    "Fisher-Rao": lambda l, a, b: 2 * torch.acosh(1 + (l / 2 + (a - b) ** 2) / (2 * a * b)) ** 2,
    "Jeffreys": lambda l, a, b: ((a**2 + l) / b**2 + (b**2 + l) / a**2 - 2).clamp_min(0) / 2,
    "Bhattacharyya": lambda l, a, b: l / (4 * (a**2 + b**2)) + 0.5 * ((a**2 + b**2) / (2 * a * b)).log(),
}
NUMBERS = ("u, w", "u", "w", "m, p", "m")
# exponents of the width of the training image, and of the width of the input
EXPONENTS = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5), (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3)
T, S16, S8, R = 1, 2, 3, 4  # places of the versions


class Longer(Versions):
    """reads two more blocks, and gives (u, w) of every channel"""

    def _attach(self):
        self.end, self.last = self.last, self.last + 2
        self.read = [b for b in range(self.first, self.last + 1) if self.resolution[b] >= 8]
        super()._attach()

    def numbers(self, x, versions):
        """u, w [n, versions, channels] of all blocks that are read; channels up to the first block at 16 x 16: self.short"""
        v, u, w, i = self.run(x, versions).transpose(0, 1), [], [], 0
        for b in self.read:
            c = self.channels[b]
            u.append(v[:, :, i : i + c])
            w.append(v[:, :, i + c : i + 2 * c])
            i += 2 * c
        self.short = sum(self.channels[b] for b in self.read if b <= self.end)
        return torch.cat(u, 2), torch.cat(w, 2)


def described(u, w, how):
    if how == "u, w":
        return torch.cat([u, w], 2)
    if how in ("u", "w"):
        return u if how == "u" else w
    size = (2 * w).exp().mean(2, keepdim=True).sqrt() * w.shape[2] ** 0.5
    m, p = w.exp() * torch.tanh(u) / size, w.exp() / torch.cosh(u) / size
    return torch.cat([m, p], 2) if how == "m, p" else m


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key = device_of(a.gpu), a.model
net = reader(key, device, kind=Longer)
versions, batch = net.of_the_paper() + [("R", lambda x: torch.rot90(x, 1, (2, 3)), None, None)], {
    "in64": 40,
    "dpceleba": 60,
}.get(key, 120)


@torch.no_grad()
def features_of(images, transform="none"):
    """for every description: positions [n, D] and widths [n, 4] (T, S16, S8, R)"""
    out = {}
    for i in range(0, len(images), batch):
        u, w = net.numbers(TRANSFORMS[transform](to_tensor(images[i : i + batch], device)), versions)
        s = net.short
        for how in NUMBERS + ("longer",):
            f = torch.cat([u, w], 2) if how == "longer" else described(u[:, :, :s], w[:, :, :s], how)
            width = (f[:, 1:] - f[:, :1]).norm(dim=2)
            out.setdefault(how, []).append((f[:, 0].half().cpu(), width.cpu()))
    return {how: tuple(torch.cat(x) for x in zip(*parts)) for how, parts in out.items()}


of_train = features_of(take(CONFIG[key]["train"], some_kept(key)))
of_sets = {n: features_of(take(images, i), t) for n, images, i, t in rows("development", key)}
log(key, "read")
scores = {n: {} for n in of_sets}


def score(how, alternatives):
    """alternatives: name -> (distance, breaks)"""
    v, tau = of_train[how]
    bank = Bank(v, tau, device)
    for n in of_sets:
        q, t = of_sets[n][how]
        t, s = t.to(device).clamp_min(1e-6), {}
        for i in range(0, len(q), 200):
            l2 = bank.l2(q[i : i + 200])
            for name, (distance, breaks) in alternatives.items():
                f = DISTANCES[distance]
                rho = (
                    sum(f(l2, t[i : i + 200, j - 1, None], bank.tau[None, :, j - 1]) for j in breaks) / len(breaks)
                ).sqrt()
                s.setdefault(name, []).append(bank.nearest_first(rho).cpu())
        scores[n].update({k: torch.cat(x).numpy() for k, x in s.items()})


def score_exponents():
    v, tau = of_train["u, w"]
    bank = Bank(v, tau, device)
    of_bank = bank.tau[:, :3].log().mean(1)
    for n in of_sets:
        q, t = of_sets[n]["u, w"]
        own, s = t.to(device)[:, :3].clamp_min(1e-6).log().mean(1), {}
        for i in range(0, len(q), 200):
            w = own[i : i + 200]
            log_r = 0.5 * (bank.l2(q[i : i + 200]) + (w.exp()[:, None] - of_bank.exp()[None]) ** 2).log()
            for b in EXPONENTS[0]:
                position = bank.nearest_first(log_r - b * of_bank[None])
                for c in EXPONENTS[1]:
                    s.setdefault(("exponents", f"{b}, {c}"), []).append((position + c * w).cpu())
        scores[n].update({k: torch.cat(x).numpy() for k, x in s.items()})


three = (T, S16, S8)
score("u, w", {**{("distance", d): (d, three) for d in DISTANCES}, ("breaks", "T, S16, S8"): ("hyperbolic", three)})
others = {"T, S16": (T, S16), "T, S8": (T, S8), "R, S16, S8": (R, S16, S8)}
score("u, w", {("breaks", k): ("hyperbolic", b) for k, b in others.items()})
for how in NUMBERS:
    score(how, {("numbers", how): ("hyperbolic", three)})
score("longer", {("blocks", "two more"): ("hyperbolic", three)})
score_exponents()
out = {}
for (choice, name), r in summary(scores, ID_SET[key]).items():
    out.setdefault(choice, {})[name] = r[:2]
out["blocks"]["to the first at 16 x 16"] = out["breaks"]["T, S16, S8"]
save(out, f"choices/{key}.json")
print({c: {k: round(v[0], 2) for k, v in r.items()} for c, r in out.items() if c != "exponents"})
