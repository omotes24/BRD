"""The same positions with other rulers (Table 1).

    python experiments/rulers.py --model edmc10 --seeds 0,1,2     -> rulers/<model>_s<seed>.npz: '<set>|<ruler>' and '<set>|<ruler>, way'
    python experiments/rulers.py --summary                        -> rulers.json: {ruler: {model: {set: [AUROC, FPR95]}}}

Evaluation images; reads the features of scripts/extract.py (evaluation: --measure).  A ruler changes the distance rho of an image to a training
image; the average over the training images (nested minima), and the way from the growth of the distance to a log density (d), are the same for
all of them: the score is - d rhobar, and with ', way' the second term of BELR is added.

    none            rho = log |v - v'|
    std             the same, every coordinate divided by its standard deviation over the training images
    covariance      minus the Mahalanobis distance to the mean of the training images; covariance + 0.1 (trace / D) I
    crowd one       rho = log (|v - v'| / the distance of the training image to its 10th neighbour)
    crowd two       the formula of BELR with that distance, of x and of the training image, in place of the width
    unit length     as 'none', the vectors v at length 1
    length          the formula of BELR with |v - mean| in place of the width
    contrast        the formula of BELR with the standard deviation of the pixels, scaled to the median width, in place of the width
    another image's     x gets the widths of a training image drawn at random
    exchanged           the widths of the training images are dealt out to other training images
    measured            the widths that are measured by breaking x itself
    BELR                the widths that follow from the position
"""

import argparse
import copy

from common import *


def contrast(name, indices):
    out = []
    for a in range(0, len(indices), 2000):
        x = take(name, indices[a : a + 2000]).astype(np.float32) / 127.5 - 1
        out.append(x.reshape(len(x), -1).std(1))
    return torch.from_numpy(np.concatenate(out)).clamp_min(1e-3)


class LogGap(Bank):
    """rho = log |v - v'|, minus a number for every training image where they are given (of_train, in the order of the images)"""

    def __init__(self, training, device, of_train=None):
        self.of_train = of_train
        super().__init__(training, device, effect=Measured(training, device))

    def _distance(self, factors):
        rho = self._gap(factors).log()
        return rho if self.of_train is None else rho - self.of_train.to(rho)[self.order.to(rho.device)]


def changed(r, v=None, lengths=None):
    """the same images with another position (then in one part), and with other lengths [n, parts] in the place of the widths"""
    columns = r.columns if v is None else [v.shape[1]]
    lengths = torch.ones(len(r), len(columns)) if lengths is None else lengths
    return Reading(r.v if v is None else v, r.z, columns, z_T=r.z_T, tau=lengths[:, None])


@torch.no_grad()
def scores_of(key, seed, device):
    training = stored("bank", seed, key, "bank")
    sets = {n: (stored("evaluation", seed, key, n), images, i) for n, images, i, _ in rows("evaluation", key)}
    N, out = len(training), {}

    def add(ruler, bank, get=lambda r, n: r):
        """scores with a bank; get(reading, set) -> the reading that it gets"""
        for n, (r, *_) in sets.items():
            r, far, way = get(r, n), [], []
            for a in range(0, len(r), 125):
                far.append(bank.far(r[a : a + 125]).cpu())
                way.append(bank.which_way(r[a : a + 125]).cpu())
            far = torch.cat(far)
            out[f"{n}|{ruler}"], out[f"{n}|{ruler}, way"] = far.numpy(), (far + torch.cat(way)).numpy()

    def logs(ruler, change, of_train=None):
        add(ruler, LogGap(change(training, "bank"), device, of_train), change)

    logs("none", lambda r, n: changed(r))
    v = training.v.to(device).float()
    mean, std = v.mean(0), v.std(0).clamp_min(1e-6)
    logs("std", lambda r, n: changed(r, ((r.v.to(device).float() - mean) / std).cpu()))
    logs("unit length", lambda r, n: changed(r, torch.nn.functional.normalize(r.v.to(device).float()).cpu()))
    covariance = torch.zeros(v.shape[1], v.shape[1], device=device)
    for c in v.split(5000):
        covariance += (c - mean).T @ (c - mean) / N
    covariance += 0.1 * covariance.diagonal().mean() * torch.eye(len(covariance), device=device)
    factor = torch.linalg.cholesky(covariance)
    for n, (r, *_) in sets.items():
        z = torch.linalg.solve_triangular(factor, (r.v.to(device).float() - mean).T, upper=False).norm(dim=0)
        out[f"{n}|covariance"] = -z.cpu().double().numpy()
    del v, covariance, factor

    def neighbour(r, k):
        """distance to the k-th nearest training image, in every part [n, parts]"""
        ends, near = np.cumsum([0] + r.columns), []
        for p in range(len(r.columns)):
            part = lambda q: q.v[:, ends[p] : ends[p + 1]].to(device).float() - mean[ends[p] : ends[p + 1]]
            bank = part(training)
            near.append(torch.cat([torch.cdist(q, bank).topk(k, 1, largest=False)[0][:, -1] for q in part(r).split(500)]))
        return torch.stack(near, 1).clamp_min(1e-6).cpu()

    def lengths(ruler, get):
        """the formula of BELR with other lengths; get(reading, set) -> [n, parts]"""
        r = changed(training, lengths=get(training, "bank"))
        add(ruler, Bank(r, device, effect=Measured(r, device)), lambda r, n: changed(r, lengths=get(r, n)))

    crowd = {n: neighbour(r, 10) for n, (r, *_) in sets.items()}
    crowd["bank"] = neighbour(training, 11)  # the image itself is the first
    whole = LogGap(changed(training), device)
    near = torch.cat([whole.gap(training[a : a + 200]).topk(11, 1, largest=False)[0][:, -1] for a in range(0, N, 200)])
    del whole
    logs("crowd one", lambda r, n: changed(r), of_train=near.log())
    lengths("crowd two", lambda r, n: crowd[n])
    lengths("length", lambda r, n: torch.stack([c.norm(dim=1) for c in (r.v.float() - mean.cpu()).split(r.columns, 1)], 1))

    bank = Bank(training, device)
    add("BELR", bank)
    effect, root = bank.effect, torch.tensor(training.columns).sqrt()
    pixels = {n: contrast(images, i) for n, (_, images, i) in sets.items()}
    pixels["bank"] = contrast(CONFIG[key]["train"], kept(len(array(CONFIG[key]["train"]))))
    scale = effect.tau.median(0)[0].cpu() * root  # the median width of every part
    lengths("contrast", lambda r, n: (pixels[n] / pixels["bank"].median())[:, None] * scale)
    for n, (r, *_) in sets.items():
        s = bank.score(r)
        out[f"{n}|way"], out[f"{n}|width"], out[f"{n}|measured width"] = s["way"], s["width"], r.width.numpy()

    draw, dealt = np.random.RandomState(seed + 9), np.random.RandomState(seed).permutation(N)
    bank.effect = copy.copy(effect)
    bank.effect.of = lambda r: effect.tau[torch.from_numpy(draw.randint(0, N, len(r))).to(device)]
    add("another image's", bank)
    other = copy.copy(effect)
    other.tau = effect.tau[torch.from_numpy(dealt).to(device)]
    add("exchanged", Bank(training, device, effect=other))
    add("measured", Bank(training, device, effect=Measured(training, device)))
    os.makedirs(f"{OUT}/rulers", exist_ok=True)
    np.savez(f"{OUT}/rulers/{key}_s{seed}.npz", **out)
    log(key, seed, "scored")


def summarize():
    out = {}
    for key in KEYS:
        files = sorted(f for f in os.listdir(f"{OUT}/rulers") if f.startswith(f"{key}_s"))
        z = [np.load(f"{OUT}/rulers/{f}") for f in files]
        for k in z[0].files:
            name, ruler = k.split("|")
            if name != ID_SET[key]:
                pairs = [(s[f"{ID_SET[key]}|{ruler}"], s[k]) for s in z]
                value = [float(np.mean([f(x, y) for x, y in pairs])) for f in (auroc, fpr95)]
                out.setdefault(ruler, {}).setdefault(key, {})[name] = value
    save(out, "rulers.json")
    for ruler, r in out.items():
        a = [np.mean([x[0] for x in r[k].values()]) for k in KEYS]
        print(f"{ruler:30s} {np.mean(a):6.2f}   " + "  ".join(f"{x:6.2f}" for x in a))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=KEYS)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.model:
        for seed in a.seeds.split(","):
            scores_of(a.model, int(seed), device_of(a.gpu))
            torch.cuda.empty_cache()
    if a.summary:
        summarize()
