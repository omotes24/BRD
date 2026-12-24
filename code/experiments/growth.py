"""How the distance to the r-th nearest training image grows with r (Section 4.2, a figure of the appendix).

    python experiments/growth.py        -> growth.json: {model: {'d': d, 'rank': [r, ...], 'distance': [mean rho_(r), ...], 'fit': slope,
                                                                 'terms': rank correlation}}

1,000 of the training images that are kept, each without itself; noise seed 0.  If the number of training images within the distance rho
grows like exp(d rho), the mean distance is a straight line over log r with the slope 1 / d.  'fit': d from the least-squares line over all
ranks up to 1,000, for comparison with the value from the ranks 1 and 10 that the score uses.  'terms': rank correlation of the two terms
of the score over the in-distribution test images (evaluation, mean of the noise seeds 0, 1, 2; reads the scores of scripts/score.py).
"""

import argparse

from common import *
from scipy.stats import spearmanr

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--gpu", type=int, default=0)
device, out = device_of(p.parse_args().gpu), {}
for key in KEYS:
    training = stored("bank", 0, key, "bank")
    bank = Bank(training, device)
    own, total = np.sort(np.random.RandomState(0).choice(bank.N, 1000, replace=False)), 0
    for i in range(0, len(own), 50):
        rho = bank.distance(training[own[i : i + 50]])
        rho[torch.arange(len(rho)), torch.from_numpy(own[i : i + 50]).to(device)] = float("inf")
        total = total + rho.sort(1)[0][:, :-1].double().sum(0)
    mean = (total / len(own)).cpu().numpy()
    rank = [int(r) for r in dict.fromkeys(np.round(np.logspace(0, np.log10(bank.N - 1), 40)))]
    use = np.arange(1, 1001)
    fit = 1 / np.polyfit(np.log(use), mean[use - 1], 1)[0]
    scores = [np.load(f"{RUNS}/scores/evaluation/{key}_s{s}.npz") for s in range(3)]
    terms = [spearmanr(z[f"{ID_SET[key]}|far"], z[f"{ID_SET[key]}|way"])[0] for z in scores]
    out[key] = dict(d=bank.d, rank=rank, distance=[float(mean[r - 1]) for r in rank], fit=float(fit), terms=float(np.mean(terms)))
    log(key, f"d {bank.d:.1f}, from the ranks 1 to 1,000: {fit:.1f}")
save(out, "growth.json")
