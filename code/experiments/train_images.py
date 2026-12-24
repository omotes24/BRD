"""BRD with fewer training images (a table of the appendix).

    python experiments/train_images.py        -> train_images.json: {number: {model: [mean AUROC, mean FPR95]}}

Five random subsets of 50, 100, 500, 1,000 and 5,000 of the training images that are kept, and all of them; evaluation images, noise
seed 0.  Reads the features of scripts/extract.py.
"""

import argparse

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--gpu", type=int, default=0)
device, out = device_of(p.parse_args().gpu), {}
for key in KEYS:
    bank, scores = stored_bank(0, key, device), {}
    subsets = {
        n: [np.random.RandomState(100 + r).permutation(bank.N)[:n] for r in range(5)]
        for n in (50, 100, 500, 1000, 5000)
    }
    subsets["all"] = [np.arange(bank.N)]
    for name, *_ in rows("evaluation", key):
        v, tau = features("evaluation", 0, key, name)
        s = {(n, r): [] for n in subsets for r in range(len(subsets[n]))}
        for a in range(0, len(v), 200):
            rho = bank.distance(bank.l2(v[a : a + 200]), tau[a : a + 200].to(device))
            for n, r in s:
                chosen = torch.from_numpy(np.sort(subsets[n][r])).to(device)
                s[n, r].append(-(rho[:, chosen].sort(1)[0] @ rank_weights(len(chosen), device)))
        scores[name] = {k: torch.cat(x).cpu().numpy() for k, x in s.items()}
    result = summary(scores, ID_SET[key])
    for n in subsets:
        out.setdefault(str(n), {})[key] = np.mean([result[n, r][:2] for r in range(len(subsets[n]))], 0).tolist()
    log(key, {n: round(r[key][0], 1) for n, r in out.items()})
save(out, "train_images.json")
