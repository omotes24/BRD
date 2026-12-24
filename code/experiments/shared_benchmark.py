"""One diffusion model for three in-distribution data sets, as in the papers of DiffPath, GEPC and CFS (a table of the appendix).

    python experiments/shared_benchmark.py --model edmc10       -> shared_benchmark/<model>.json     (also: dpceleba)

In-distribution: CIFAR-10, SVHN, CelebA, each with 50,000 of its own training images; out-of-distribution: the other two, CIFAR-100 and
Textures; all test images.  {score: {'mean': of the 12 pairs, 'without textures': of 9, 'pairs': {'id | set': [AUROC, FPR95]}}},
the mean of the noise seeds 0, 1, 2.
"""

import argparse

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=("edmc10", "dpceleba"))
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key, pairs = device_of(a.gpu), a.model, {}
sets = {n: np.arange(len(array(n))) for n, *_ in split("shared_benchmark", key)}
for seed in [int(s) for s in a.seeds.split(",")]:
    net = reader(key, device, seed=seed)
    get = lambda name, indices, training=False: read(net, name, indices, batch=CONFIG[key]["batch"], training=training)
    images = {n: get(n, i) for n, i in sets.items()}
    log(key, seed, "test images")
    for data_set in ("cifar10", "svhn", "celeba"):
        train, s_id = f"{data_set}_train", f"{data_set}_test"
        bank = Bank(get(train, kept(len(array(train))), True), device)
        scores = {n: bank.score(f) for n, f in images.items()}
        for n in sets:
            for m in scores[n] if n != s_id else ():
                value = [f(scores[s_id][m], scores[n][m]) for f in (auroc, fpr95)]
                pairs.setdefault(m, {}).setdefault(f"{s_id} | {n}", []).append(value)
        del bank
        torch.cuda.empty_cache()
        log(key, seed, data_set)
out = {}
for m, r in pairs.items():
    r = {pair: np.mean(v, 0).tolist() for pair, v in r.items()}
    of = lambda keep: float(np.mean([v[0] for pair, v in r.items() if keep(pair)]))
    out[m] = {"mean": of(lambda q: True), "without textures": of(lambda q: "textures" not in q), "pairs": r}
save(out, f"shared_benchmark/{key}.json")
print({m: round(r["mean"], 1) for m, r in out.items()})
