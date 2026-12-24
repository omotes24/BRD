"""Out-of-distribution images among the training images that are kept (Table 4, Section 6.6).

    python experiments/contamination.py --model edmc10       -> contamination/<model>.json:
                                                                {share: {'clean' | 'mixed': {set: {score: AUROC}}}}

For every out-of-distribution set, 500 other images of the same set are added to 9,500 (share 0.05) or 4,500 (0.1) of the training
images.  They are drawn from the development images, so none of them is evaluated.  The 2,000 evaluation images of the set are
compared with those of the in-distribution set.  Noise seed 0.  The generative model does not change.

Reads the features of the splits bank, evaluation and development (scripts/extract.py); CFS-kNN is computed here.
"""

import argparse

from common import *
from cfs import CFS


@torch.no_grad()
def scores(bank, v, tau, batch=200):
    out, of_train = {}, bank.tau.log().mean(1)
    for a in range(0, len(v), batch):
        l2, t = bank.l2(v[a : a + batch]), tau[a : a + batch].to(bank.device).clamp_min(1e-6)
        position, first = 0.5 * l2.log(), bank.nearest_first
        values = {
            "BRD": first(bank.distance(l2, t)),
            "position": first(position),
            "of the input": first(position) + t.log().mean(1),
            "of the training image": first(position - of_train[None]),
        }
        for k, s in values.items():
            out.setdefault(k, []).append(s.cpu().numpy())
    return {k: np.concatenate(s) for k, s in out.items()}


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key, id_set, out = device_of(a.gpu), a.model, ID_SET[a.model], {}

sets = {n: (images, indices) for n, images, indices, _ in rows("evaluation", key)}
others = {n: indices for n, _, indices, _ in rows("development", key) if n != id_set}
v, tau = features("bank", 0, key, "bank")
evaluated = {n: features("evaluation", 0, key, n) for n in sets}
draw = {n: np.sort(np.random.RandomState(0).permutation(len(i))[:500]) for n, i in others.items()}
assert not any(set(np.asarray(others[n])[draw[n]]) & set(sets[n][1]) for n in others)

cfs = CFS(key, device)
train = CONFIG[key]["train"]
z_train = cfs.features(take(train, kept(len(array(train)))), 17)
z = {n: cfs.features(take(*sets[n]), 100 + i) for i, n in enumerate(sets)}
z_mixed = {n: cfs.features(take(sets[n][0], np.asarray(others[n])[draw[n]]), 200 + i) for i, n in enumerate(others)}
log(key, "features of CFS")

for share, n_clean in ((0.05, 9500), (0.1, 4500)):
    keep = np.sort(np.random.RandomState(0).permutation(len(v))[:n_clean])
    out[str(share)] = {"clean": {}, "mixed": {}}
    for name in others:
        w, t = features("development", 0, key, name)
        for case in ("clean", "mixed"):
            parts = [(v[keep], tau[keep], z_train[keep])]
            if case == "mixed":
                parts.append((w[draw[name]], t[draw[name]], z_mixed[name]))
            v_, tau_, z_ = (torch.cat(x) for x in zip(*parts))
            bank, near = Bank(v_, tau_, device), cfs.fit(z_)
            s_id, s_ood = scores(bank, *evaluated[id_set]), scores(bank, *evaluated[name])
            s_id["CFS-kNN"], s_ood["CFS-kNN"] = near.score(z[id_set])["CFS-kNN"], near.score(z[name])["CFS-kNN"]
            out[str(share)][case][name] = {k: auroc(s_id[k], s_ood[k]) for k in s_id}
    means = {
        c: {k: round(float(np.mean([r[k] for r in q.values()])), 1) for k in s_id} for c, q in out[str(share)].items()
    }
    log(key, share, means)
    save(out, f"contamination/{key}.json")
