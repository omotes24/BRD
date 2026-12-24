"""Scores of every image of a split, for BELR and for its parts.  Larger = more in-distribution.

    python scripts/score.py --model edmc10 --split evaluation --seeds 0,1,2

Reads the features of scripts/extract.py (bank and split) -> <out>/scores/<split>/<model>_s<seed>.npz with the keys '<set>|<score>':

    BELR                             the score of the paper (Eq. 13)
    far, way                         its two terms
    position                         no ruler: - sum_k w_k log |v - v_(k)|
    width                            no training image: the mean over the breaks of log |v - v_B|
    T, S16, S8, T+S16, T+S8, S16+S8  BELR with the distance of these breaks alone;  '<breaks>, far': this distance alone
    one part                         BELR with one width for the whole position
    x alone                          BELR without the position of T(x)
    nearest, nearest 10, nearest 100, all alike   BELR with other weights: the nearest k training images, or all, alike
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from belr import data
from belr.network import BREAKS, Reading
from belr.score import Bank

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=data.KEYS)
p.add_argument("--split", required=True)
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--only", action="store_true", help="BELR and its two terms alone")
p.add_argument("--out", default=f"{data.ROOT}/runs")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()
device, start = torch.device(a.device), time.time()
WEIGHTS = {"nearest": 1, "nearest 10": 10, "nearest 100": 100, "all alike": None}


def joined(r):
    """one part: the whole position with one width"""
    return Reading(r.v, r.v_T, r.width[:, :, None], r.z, r.z_T, [sum(r.columns)])


def with_weights(training, bank, sets, batch=200):
    """the score with the mean over the nearest k training images; d as before"""
    out = {}
    for name, r in sets.items():
        for i in range(0, len(r), batch):
            q = r[i : i + batch]
            rho, way = bank.distance(q).sort(1)[0], bank.which_way(q)
            for k, n in WEIGHTS.items():
                out.setdefault(f"{name}|{k}", []).append((way - bank.d * rho[:, :n].mean(1)).cpu())
    return {k: torch.cat(s).numpy() for k, s in out.items()}


for seed in [int(s) for s in a.seeds.split(",")]:
    file = f"{a.out}/scores/{a.split}/{a.model}_s{seed}.npz"
    if os.path.exists(file):
        continue
    folder = f"{a.out}/features/%s/s{seed}/{a.model}"
    training = Reading.load(f"{folder % 'bank'}/bank.npz")
    sets = {name: Reading.load(f"{folder % a.split}/{name}.npz") for name, *_ in data.split(a.split, a.model)}
    scores = {}

    def add(score, bank, r=lambda q: q):
        for name, q in sets.items():
            s = bank.score(r(q))
            scores[f"{name}|{score}"], scores[f"{name}|{score}, far"] = s["BELR"], s["far"]
        return s

    bank = Bank(training, device)
    for name, q in sets.items():
        scores.update({f"{name}|{k}": s for k, s in bank.score(q).items()})
    print(f"{a.model} seed {seed}: N {bank.N}, d {bank.d:.1f}, {time.time() - start:.0f}s", flush=True)
    if not a.only:
        scores.update(with_weights(training, bank, sets))
        del bank
        for j, name in enumerate(BREAKS):
            add(name, Bank(training, device, breaks=[j]))
            add("+".join(b for b in BREAKS if b != name), Bank(training, device, breaks=[i for i in range(3) if i != j]))
        add("x alone", Bank(training, device, versions=[0]))
        add("one part", Bank(joined(training), device), joined)
    os.makedirs(os.path.dirname(file), exist_ok=True)
    np.savez(file, **scores)
    print(f"{a.model} seed {seed}: {len(scores) // len(sets)} scores of {len(sets)} sets, {time.time() - start:.0f}s", flush=True)
    bank = None
    torch.cuda.empty_cache()
