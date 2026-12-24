"""The same positions with other rulers (Table 1).

    python experiments/rulers.py --model edmc10 --seeds 0,1,2     -> rulers/<model>_s<seed>.npz: '<set>|<ruler>' and '<set>|<ruler>, way'
    python experiments/rulers.py --summary                        -> rulers.json: {ruler: {model: {set: [AUROC, FPR95]}}}

Evaluation images; reads the features of scripts/extract.py.  A ruler changes the distance rho of an image to a training image; the weights
of the training images (1/k), and the way from the growth of the distance to a log density (d), are the same for all of them: the score is
- d sum_k w_k rho_(k), and with ', way' the second term of BELR is added.  Only the position of x is compared, not that of T(x); 'BELR' is the
method with both.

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
    of the training image, of the input     rho = log (|v - v'| / one of the two widths)
    both            the widths of x and of the training image
"""

import argparse

from common import *


def contrast(name, indices):
    out = []
    for a in range(0, len(indices), 2000):
        x = take(name, indices[a : a + 2000]).astype(np.float32) / 127.5 - 1
        out.append(x.reshape(len(x), -1).std(1))
    return torch.from_numpy(np.concatenate(out)).clamp_min(1e-3)


class LogGap(Bank):
    """rho = log |v - v'|, minus log widths of the training images where they are given"""

    of_train = None

    def distance(self, r):
        rho = self.gap(r).log()
        return rho if self.of_train is None else rho - self.of_train


def changed(r, v=None, tau=None):
    """the position of x alone, with another position (then in one part) or other lengths [n, breaks, parts] in place of the widths"""
    if v is not None:
        return Reading(v, None, r.width[:, :, None], r.z, r.z_T, [v.shape[1]])
    return Reading(r.v, None, r.tau if tau is None else tau, r.z, r.z_T, r.columns)


@torch.no_grad()
def score(key, seed, device):
    training = stored("bank", seed, key, "bank")
    sets = {n: (stored("evaluation", seed, key, n), images, i) for n, images, i, _ in rows("evaluation", key)}
    N, out = len(training), {}

    def add(ruler, bank, get, more=None):
        """scores with a bank; get(set) -> Reading; more(set) is added to the score"""
        for n in sets:
            r, far, way = get(n), [], []
            for a in range(0, len(r), 125):
                far.append(bank.far(r[a : a + 125]).cpu())
                way.append(bank.which_way(r[a : a + 125]).cpu())
            far = torch.cat(far) + (0 if more is None else more(n))
            out[f"{n}|{ruler}"], out[f"{n}|{ruler}, way"] = far.numpy(), (far + torch.cat(way)).numpy()

    def of_set(f):
        return lambda n: f(sets[n][0], n)

    def logs(ruler, change, more=None, of_train=None):
        bank = LogGap(change(training, "bank"), device)
        if of_train is not None:
            bank.of_train = of_train.to(device).float()
            bank.d = bank._growth(change(training, "bank"))
        add(ruler, bank, of_set(change), more and (lambda n: more(bank, n)))
        return bank

    same = lambda r, n: changed(r)
    logs("none", same)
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
        """distance to the k-th nearest training image, in every part [n, 1, parts]"""
        ends, near = np.cumsum([0] + r.columns), []
        for p in range(len(r.columns)):
            part = lambda q: q.v[:, ends[p] : ends[p + 1]].to(device).float() - mean[ends[p] : ends[p + 1]]
            bank = part(training)
            near.append(torch.cat([torch.cdist(q, bank).topk(k, 1, largest=False)[0][:, -1] for q in part(r).split(500)]))
        return torch.stack(near, 1)[:, None].clamp_min(1e-6).cpu()

    def lengths(ruler, get):
        """the formula of BELR with other lengths; get(reading, set) -> [n, breaks, parts]"""
        bank = Bank(changed(training, tau=get(training, "bank")), device)
        add(ruler, bank, of_set(lambda r, n: changed(r, tau=get(r, n))))

    crowd = {n: neighbour(r, 10) for n, (r, *_) in sets.items()}
    crowd["bank"] = neighbour(training, 11)  # the image itself is the first
    whole = LogGap(changed(training), device)
    near = torch.cat([whole.gap(changed(training[a : a + 200])).topk(11, 1, largest=False)[0][:, -1] for a in range(0, N, 200)])
    del whole
    logs("crowd one", same, of_train=near.log())
    lengths("crowd two", lambda r, n: crowd[n])
    centered = lambda r: torch.stack([c.norm(dim=1) for c in (r.v.float() - mean.cpu()).split(r.columns, 1)], 1)[:, None]
    lengths("length", lambda r, n: centered(r))
    moved = (training.tau[:1000].amax(0) > 1e-3).float()  # breaks that move a part
    scale = (training.tau.clamp_min(1e-6).log() * moved).sum(1).div(moved.sum(0)).exp().median(0)[0]  # the median width of every part
    pixels = {n: contrast(images, i) for n, (_, images, i) in sets.items()}
    pixels["bank"] = contrast(CONFIG[key]["train"], kept(len(array(CONFIG[key]["train"]))))
    lengths("contrast", lambda r, n: (pixels[n] / pixels["bank"].median())[:, None, None] * scale)

    draw, dealt = np.random.RandomState(seed + 9), np.random.RandomState(seed).permutation(N)
    bank = Bank(changed(training), device)
    add("both", bank, of_set(same))
    add("another image's", bank, of_set(lambda r, n: changed(r, tau=training.tau[draw.randint(0, N, len(r))])))
    add("exchanged", Bank(changed(training, tau=training.tau[dealt]), device), of_set(same))
    of_train = training.width.log().mean(1)
    logs("of the training image", same, of_train=of_train)
    logs("of the input", same, more=lambda bank, n: bank.d * sets[n][0].width.log().mean(1).double())
    bank = Bank(training, device)
    for n, (r, *_) in sets.items():
        s = bank.score(r)
        out[f"{n}|BELR"], out[f"{n}|BELR, way"], out[f"{n}|way"], out[f"{n}|width"] = s["far"], s["BELR"], s["way"], s["width"]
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
        print(f"{ruler:30s} {np.mean(a):5.1f}   " + "  ".join(f"{x:5.1f}" for x in a))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=KEYS)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.model:
        for seed in a.seeds.split(","):
            score(a.model, int(seed), device_of(a.gpu))
    if a.summary:
        summarize()
