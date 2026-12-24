"""AUROC and FPR95 from the stored scores of a split: per pair, per in-distribution data set, and the mean of the five.

    python scripts/evaluate.py --split evaluation --json results.json [--also <folder>=<prefix>]

The mean of a data set is over its natural out-of-distribution sets (not the upside-down images, not the synthetic sets), after
the mean over the noise seeds.  The 95 % intervals come from 2,000 resamples of the images, the same for all scores.
--also adds the scores of other detectors: a folder of files <model>_s<seed>.npz with keys '<set>|<score>'.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from belr import data
from belr.score import auroc, fpr95

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--split", required=True)
p.add_argument("--json", required=True)
p.add_argument("--models", default=",".join(data.KEYS))
p.add_argument("--also", action="append", default=[], metavar="FOLDER=PREFIX")
p.add_argument("--out", default=f"{data.ROOT}/runs")
p.add_argument("--resamples", type=int, default=2000)
p.add_argument("--device", default="cuda:0")
a = p.parse_args()

device, keys = torch.device(a.device), a.models.split(",")
folders = [(f"{a.out}/scores/{a.split}", "")] + [tuple(x.rsplit("=", 1)) for x in a.also]
generator = torch.Generator(device=device)
generator.manual_seed(20261223)
natural = lambda name: "__" not in name and "synth" not in name


def resample(n):
    """how often every image is drawn, [resamples, n]"""
    draws = torch.randint(0, n, (a.resamples, n), device=device, generator=generator)
    return torch.zeros(a.resamples, n, device=device).scatter_add_(1, draws, torch.ones_like(draws).float())


def load(key):
    """score -> set -> [scores of seed 0, of seed 1, ...]"""
    s = {}
    for folder, prefix in folders:
        for f in sorted(f for f in os.listdir(folder) if f.startswith(f"{key}_s") and f.endswith(".npz")):
            z = np.load(f"{folder}/{f}")
            for k in z.files:
                name, score = k.split("|")
                s.setdefault(prefix + score, {}).setdefault(name, []).append(z[k])
    return s


pairs, draws = {}, {}  # pairs[score][model][set] = [AUROC, FPR95];  draws[score][model, set] = AUROC of every resample
for key in keys:
    s, (first, *others) = load(key), [row[0] for row in data.split(a.split, key)]
    for name in sorted(n for n in others if not n.endswith("__hflip")):  # the mirrored images are not part of any table
        c_id, c_ood = resample(len(s["BELR"][first][0])), resample(len(s["BELR"][name][0]))
        for score, sets in s.items():
            if name not in sets:
                continue
            both = list(zip(sets[first], sets[name]))
            value = [float(np.mean([f(x, y) for x, y in both])) for f in (auroc, fpr95)]
            pairs.setdefault(score, {}).setdefault(key, {})[name] = value
            total = 0
            for x, y in both:
                x, y = (torch.from_numpy(z.astype(np.float64)).to(device) for z in (x, y))
                won = (x[:, None] > y[None]).float() + 0.5 * (x[:, None] == y[None]).float()
                total = total + ((c_id @ won) * c_ood).sum(1).double() / (len(x) * len(y))
            draws.setdefault(score, {})[key, name] = (100 * total / len(both)).cpu().numpy()

out = {}
for score, by_key in pairs.items():
    if len(by_key) < len(keys):
        continue
    mean = lambda i: [float(np.mean([v[i] for n, v in by_key[k].items() if natural(n)])) for k in keys]
    b = np.mean([np.mean([draws[score][k, n] for n in by_key[k] if natural(n)], 0) for k in keys], 0)
    flipped = [v[0] for k in keys for n, v in by_key[k].items() if n.endswith("__vflip")]
    out[score] = dict(
        auroc=float(np.mean(mean(0))),
        interval=[float(q) for q in np.percentile(b, [2.5, 97.5])],
        fpr95=float(np.mean(mean(1))),
        upside_down=float(np.mean(flipped)) if flipped else None,
        auroc_per_id=dict(zip(keys, mean(0))),
        fpr95_per_id=dict(zip(keys, mean(1))),
        pairs=by_key,
        resamples=b,
    )
for r in out.values():
    d = out["BELR"]["resamples"] - r["resamples"]
    r["BELR_minus_this"] = [out["BELR"]["auroc"] - r["auroc"]] + [float(q) for q in np.percentile(d, [2.5, 97.5])]
for r in out.values():
    r.pop("resamples")
json.dump(out, open(a.json, "w"), indent=1)
for score, r in sorted(out.items(), key=lambda q: -q[1]["auroc"]):
    each = "  ".join(f"{v:5.1f}" for v in r["auroc_per_id"].values())
    print(
        f"{score:20s} {r['auroc']:6.2f} [{r['interval'][0]:.2f}, {r['interval'][1]:.2f}]  FPR95 {r['fpr95']:5.1f}   {each}"
    )
