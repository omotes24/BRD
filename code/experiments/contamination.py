"""Out-of-distribution images among the training images that are kept (Section 6.3 and a table of the appendix).

    python experiments/contamination.py --model edmc10       -> contamination/<model>.json:
                                                                {share: {'clean' | 'mixed': {set: {score: AUROC}}}}

For every out-of-distribution set, 500 other images of the same set are added to 9,500 (share 0.05) or 4,500 (0.1) of the training
images.  They are drawn from the development images, so none of them is evaluated.  The 2,000 evaluation images of the set are
compared with those of the in-distribution set.  Noise seed 0.  The generative model does not change.

Reads the features of the split evaluation (scripts/extract.py); the mixed images are read here, as training images; CFS-kNN is computed here.
The function that gives the widths is fitted to the training images with the mixed ones among them.
    'of the input', 'of the training image'     log |v - v'| minus the logarithm of one of the two widths alone
"""

import argparse

from common import *
from cfs import CFS


@torch.no_grad()
def scores(training, r):
    bank = Bank(training, device)
    share = torch.tensor(bank.columns, device=device) / sum(bank.columns)
    out, of_train = bank.score(r), (bank.tau.pow(2) @ share).log() / 2
    mean = lambda q: nested_minima(bank.gap(q).log() - of_train).cpu()
    other = torch.cat([mean(r[a : a + 200]) for a in range(0, len(r), 200)])
    out["of the input"], out["of the training image"] = out["position"] + out["width"], -other.numpy()
    return out


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key, id_set, out = device_of(a.gpu), a.model, ID_SET[a.model], {}

sets = {n: (images, indices) for n, images, indices, _ in rows("evaluation", key)}
others = {n: indices for n, _, indices, _ in rows("development", key) if n != id_set}
training = stored("bank", 0, key, "bank")
evaluated = {n: stored("evaluation", 0, key, n) for n in sets}
draw = {n: np.sort(np.random.RandomState(0).permutation(len(i))[:500]) for n, i in others.items()}
assert not any(set(np.asarray(others[n])[draw[n]]) & set(sets[n][1]) for n in others)
mixed = {n: take(sets[n][0], np.asarray(others[n])[draw[n]]) for n in others}
net = reader(key, device)
mixed_readings = {n: read_images(net, x, batch=CONFIG[key]["batch"], training=True) for n, x in mixed.items()}
del net
log(key, "read")

cfs = CFS(key, device)
train = CONFIG[key]["train"]
z_train = cfs.features(take(train, kept(len(array(train)))), 17)
z = {n: cfs.features(take(*sets[n]), 100 + i) for i, n in enumerate(sets)}
z_mixed = {n: cfs.features(x, 200 + i) for i, (n, x) in enumerate(mixed.items())}
log(key, "features of CFS")

for share, n_clean in ((0.05, 9500), (0.1, 4500)):
    keep = np.sort(np.random.RandomState(0).permutation(len(training))[:n_clean])
    clean = training[torch.from_numpy(keep)]
    out[str(share)] = {"clean": {}, "mixed": {}}
    for name in others:
        for case in ("clean", "mixed"):
            kept_, z_ = [clean], [z_train[keep]]
            if case == "mixed":
                kept_.append(mixed_readings[name])
                z_.append(z_mixed[name])
            kept_, near = Reading.cat(kept_), cfs.fit(torch.cat(z_))
            s_id, s_ood = scores(kept_, evaluated[id_set]), scores(kept_, evaluated[name])
            s_id["CFS-kNN"], s_ood["CFS-kNN"] = near.score(z[id_set])["CFS-kNN"], near.score(z[name])["CFS-kNN"]
            out[str(share)][case][name] = {k: auroc(s_id[k], s_ood[k]) for k in s_id}
    means = {
        c: {k: round(float(np.mean([r[k] for r in q.values()])), 1) for k in s_id} for c, q in out[str(share)].items()
    }
    log(key, share, means)
    save(out, f"contamination/{key}.json")
