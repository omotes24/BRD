"""BELR with fewer training images (a table of the appendix).

    python experiments/train_images.py --model edmc10        -> train_images/<model>.json: {number: {score: [mean AUROC, mean FPR95]}}

Five random subsets of 50, 100, 500, 1,000, 5,000 and 10,000 of the training images that are kept, and all of them; the distance, d, and the
two normal distributions of the strengths all come from the subset.  Evaluation images, noise seed 0.  Reads the features of
scripts/extract.py.
"""

import argparse

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key, out = device_of(a.gpu), a.model, {}
training = stored("bank", 0, key, "bank")
sets = {name: stored("evaluation", 0, key, name) for name, *_ in rows("evaluation", key)}
for n in (50, 100, 500, 1000, 5000, 10000, len(training)):
    if str(n) in out:
        continue
    results = []
    for r in range(5 if n < len(training) else 1):
        chosen = np.sort(np.random.RandomState(100 + r).permutation(len(training))[:n])
        bank = Bank(training[torch.from_numpy(chosen)], device)
        results.append(summary({name: bank.score(q) for name, q in sets.items()}, ID_SET[key]))
        del bank
        torch.cuda.empty_cache()
    out[str(n)] = {k: np.mean([x[k][:2] for x in results], 0).tolist() for k in results[0]}
    log(key, n, {k: round(v[0], 1) for k, v in out[str(n)].items()})
    save(out, f"train_images/{key}.json")
