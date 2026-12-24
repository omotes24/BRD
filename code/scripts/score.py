"""Scores of every image of a split, for BRD and for its parts.  Larger = more in-distribution.

    python scripts/score.py --model edmc10 --split evaluation --seeds 0,1,2

Reads the features of scripts/extract.py (bank and split) -> <out>/scores/<split>/<model>_s<seed>.npz with the keys '<set>|<score>':

    BRD                              the score of the paper (Eq. 11)
    position                         no ruler: - sum_k w_k log |v - v_(k)|
    width                            no training image: the mean of log tau_B(x) over the breaks
    T, S16, S8, T+S16, T+S8, S16+S8  BRD with these breaks alone
    nearest, nearest 10, nearest 100, all alike   BRD with other weights: the nearest k training images, or all, alike
    nearest position                 - |v - v_(1)|
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brd import data
from brd.score import Bank

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=data.KEYS)
p.add_argument("--split", required=True)
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--out", default=f"{data.ROOT}/runs")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()

SOME = {"T": [0], "S16": [1], "S8": [2], "T+S16": [0, 1], "T+S8": [0, 2], "S16+S8": [1, 2]}
device, start = torch.device(a.device), time.time()


@torch.no_grad()
def variants(bank, v, tau, batch=200):
    out = {}

    def add(name, s):
        out.setdefault(name, []).append(s.float().cpu())

    for i in range(0, len(v), batch):
        l2, t = bank.l2(v[i : i + batch]), tau[i : i + batch].to(device)
        for name, breaks in SOME.items():
            add(name, bank.nearest_first(bank.distance(l2, t, breaks)))
        rho = bank.distance(l2, t).sort(1)[0]
        add("nearest", -rho[:, 0])
        add("nearest 10", -rho[:, :10].mean(1))
        add("nearest 100", -rho[:, :100].mean(1))
        add("all alike", -rho.mean(1))
        add("nearest position", -l2.min(1)[0].sqrt())
    return {k: torch.cat(s).numpy() for k, s in out.items()}


for seed in [int(s) for s in a.seeds.split(",")]:
    file = f"{a.out}/scores/{a.split}/{a.model}_s{seed}.npz"
    if os.path.exists(file):
        continue
    folder = f"{a.out}/features/%s/s{seed}/{a.model}"
    b = np.load(f"{folder % 'bank'}/bank.npz")
    bank, scores = Bank(torch.from_numpy(b["v"]), torch.from_numpy(b["tau"]), device), {}
    for name, *_ in data.split(a.split, a.model):
        f = np.load(f"{folder % a.split}/{name}.npz")
        v, tau = torch.from_numpy(f["v"]), torch.from_numpy(f["tau"])
        for k, s in {**bank.score(v, tau), **variants(bank, v, tau)}.items():
            scores[f"{name}|{k}"] = s
    os.makedirs(os.path.dirname(file), exist_ok=True)
    np.savez(file, **scores)
    print(f"{a.model} seed {seed}: {bank.N} training images kept, {time.time() - start:.0f}s", flush=True)
    del bank
    torch.cuda.empty_cache()
