"""The same positions with other rulers (Table 1).

    python experiments/rulers.py --model edmc10 --seeds 0,1,2     -> rulers/<model>_s<seed>.npz: '<set>|<ruler>', one score per image
    python experiments/rulers.py --summary                        -> rulers.json: {ruler: {model: {set: [AUROC, FPR95]}}}

Evaluation images; reads the features of scripts/extract.py.  The weights of the training images (1/k) are the same for all rulers.

    none            - sum_k w_k log |v - v_(k)|
    std             every coordinate divided by its standard deviation over the training images
    covariance      Mahalanobis distance to the mean of the training images; covariance + 0.1 (trace / D) I
    crowd one       |v - v_i| divided by the distance of the training image i to its 10th neighbour
    crowd two       the formula of BRD with that distance, of x and of the training image, in place of the width
    unit length     the vectors v at length 1, then as 'none'
    length          the formula of BRD with |v - mean| in place of the width
    contrast        the formula of BRD with the standard deviation of the pixels, scaled to the median width, in place of the width
    another image's     x gets the widths of a training image drawn at random
    exchanged           the widths of the training images are dealt out to other training images
    of the training image, of the input     |v - v_i| divided by one of the two widths
    BRD, width      as in brd/score.py
"""

import argparse

from common import *


def contrast(name, indices):
    out = []
    for a in range(0, len(indices), 2000):
        x = take(name, indices[a : a + 2000]).astype(np.float32) / 127.5 - 1
        out.append(x.reshape(len(x), -1).std(1))
    return torch.from_numpy(np.concatenate(out)).clamp_min(1e-3)


@torch.no_grad()
def score(key, seed, device):
    v, tau = features("bank", seed, key, "bank")
    bank = Bank(v, tau, device)
    N, D, train = bank.N, v.shape[1], CONFIG[key]["train"]
    mean = sum(c.to(device).double().sum(0) for c in v.split(5000)) / N
    var = sum(((c.to(device).double() - mean) ** 2).sum(0) for c in v.split(5000)) / N
    std, mean = var.clamp_min(1e-12).sqrt().float(), mean.float()
    covariance = torch.zeros(D, D, device=device)
    for c in v.split(5000):
        b = c.to(device).float() - mean
        covariance += b.T @ b / N
    covariance += 0.1 * covariance.diagonal().mean() * torch.eye(D, device=device)
    factor = torch.linalg.cholesky(covariance)
    del covariance

    def squared(q, change):
        """squared distances to all training images, after the same change of both"""
        q, out = change(q.to(device).float()), []
        for c in v.split(5000):
            b = change(c.to(device).float())
            out.append((q**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * q @ b.T)
        return torch.cat(out, 1).clamp_min(1e-9)

    def neighbour(q, k):
        """distance to the k-th nearest training image"""
        near = [bank.l2(b).topk(k, 1, largest=False)[0][:, -1].clamp_min(1e-6).sqrt() for b in q.split(500)]
        return torch.cat(near)

    unit = lambda x: x / x.norm(dim=1, keepdim=True)
    crowd = neighbour(v, 11)  # the image itself is the first
    lengths = torch.cat([(c.to(device).float() - mean).norm(dim=1) for c in v.split(5000)])
    of_train = bank.tau.log().mean(1)  # log of the geometric mean of the three widths
    pixels = contrast(train, kept(len(array(train)))).to(device)
    scale = of_train.exp().median() / pixels.median()
    dealt = torch.from_numpy(np.random.RandomState(seed).permutation(N)).to(device)
    draw = np.random.RandomState(seed + 9)
    first = bank.nearest_first
    out = {}
    for name, images, indices, _ in rows("evaluation", key):
        q, t = features("evaluation", seed, key, name)
        t, near, x = t.to(device).clamp_min(1e-6), neighbour(q, 10), contrast(images, indices).to(device)
        s = {}
        for a in range(0, len(q), 125):
            p, w = q[a : a + 125], t[a : a + 125]
            l2, own = bank.l2(p), w.log().mean(1)
            centered = p.to(device).float() - mean
            stranger = bank.tau[torch.from_numpy(draw.randint(0, N, len(p))).to(device)]
            exchanged = (sum(rho2(l2, w[:, j], bank.tau[dealt, j]) for j in range(3)) / 3).sqrt()
            values = {
                "none": first(0.5 * l2.log()),
                "std": first(0.5 * squared(p, lambda z: (z - mean) / std).log()),
                "covariance": -torch.linalg.solve_triangular(factor, centered.T, upper=False).norm(dim=0),
                "crowd one": first(0.5 * l2.log() - crowd.log()[None]),
                "crowd two": first(rho2(l2, near[a : a + 125], crowd).sqrt()),
                "unit length": first(0.5 * squared(p, unit).log()),
                "length": first(rho2(l2, centered.norm(dim=1), lengths).sqrt()),
                "contrast": first(rho2(l2, x[a : a + 125] * scale, pixels * scale).sqrt()),
                "another image's": first(bank.distance(l2, stranger)),
                "exchanged": first(exchanged),
                "of the training image": first(0.5 * l2.log() - of_train[None]),
                "of the input": first(0.5 * l2.log()) + own,
                "BRD": first(bank.distance(l2, w)),
                "width": own,
            }
            for k, value in values.items():
                s.setdefault(k, []).append(value.float().cpu().numpy())
        out.update({f"{name}|{k}": np.concatenate(z) for k, z in s.items()})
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
        print(f"{ruler:24s} {np.mean(a):5.1f}   " + "  ".join(f"{x:5.1f}" for x in a))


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
