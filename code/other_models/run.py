"""BELR with another generative model (Table 3 and tables of the appendix).

    python other_models/run.py --model adm_imagenet --seeds 0,1,2
        -> $BELR_ROOT/runs/other_models/<model>.json: {score: {'pairs': {set: [AUROC, FPR95]}, <group>: [mean AUROC, mean FPR95]}}
    python other_models/run.py --model uvit --times 16 --kept 10000      -> <model>_x16.json

--times: times the noise of the rule; --kept: that many of the training images.  Groups: 'near' and 'far' for the sets of OpenOOD, 'mean',
and for adm_imagenet 'mean' over the four sets of OpenOOD without enlarged images.  Lists of images: splits/other_models/.
Scores of the images: <model>_s<seed>.npz with the keys '<set>|<score>'.
"""

import argparse
import gc
import json
import os
import time

import numpy as np
import torch
from generators import GROUPS, MODELS, lists, load, tensor

from belr import data
from belr.network import Reading
from belr.score import Bank, auroc, fpr95

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=list(MODELS))
p.add_argument("--seeds", default="0")
p.add_argument("--times", type=float, default=1)
p.add_argument("--kept", type=int, default=0)
p.add_argument("--device", default="cuda:0")
a = p.parse_args()

device, start, folder = torch.device(a.device), time.time(), f"{data.ROOT}/runs/other_models"
(train, _, batch), rows = MODELS[a.model], lists(a.model)
os.makedirs(folder, exist_ok=True)
net = load(a.model, device)
net.sigma, name = a.times * net.sigma, a.model + ("" if a.times == 1 else f"_x{a.times:g}")


def read(array, indices, transform="none", training=False):
    images, parts = data.array(array), []
    for i in range(0, len(indices), batch):
        x = tensor(np.stack([images[int(j)] for j in indices[i : i + batch]]), device)
        parts.append(net(data.TRANSFORMS[transform](x), training).stored())
    return Reading.cat(parts)


kept = data.kept(len(data.array(train)))
if a.kept:
    kept = kept[np.sort(np.random.RandomState(0).permutation(len(kept))[: a.kept])]
values, first, seeds = {}, rows[0][0], [int(s) for s in a.seeds.split(",")]
for seed in seeds:
    net.seed = seed
    training, readings = read(train, kept, training=True), {n: read(images, i, t) for n, images, i, t in rows}
    print(a.model, "seed", seed, "sigma", net.sigma, "D", net.D, f"read {time.time() - start:.0f}s", flush=True)
    if seed == seeds[-1]:
        net = None  # the memory of the GPU is needed for the function that gives the widths (DiT: 64,512 coordinates)
        gc.collect()
        torch.cuda.empty_cache()
    bank = Bank(training, device)
    print("training images", bank.N, "ridges", bank.effect.ridge, "unexplained", np.round(bank.effect.unexplained, 3), flush=True)
    scores = {n: bank.score(r, batch=100) for n, r in readings.items()}
    np.savez(f"{folder}/{name}_s{seed}.npz", **{f"{n}|{k}": x for n, s in scores.items() for k, x in s.items()})
    for n in list(scores)[1:]:
        for k, x in scores[n].items():
            values.setdefault(k, {}).setdefault(n, []).append([auroc(scores[first][k], x), fpr95(scores[first][k], x)])
    del bank
    torch.cuda.empty_cache()
out = {}
for k, r in values.items():
    pairs = {n: np.mean(v, 0).tolist() for n, v in r.items()}
    groups = {g: [n for n in names if n in pairs] for g, names in GROUPS.items()}
    if a.model in ("adm_imagenet", "edm2_512", "dit"):
        groups["mean"] = groups["near"] + groups["far"]
    else:
        groups = {"mean": list(pairs)}
    out[k] = {
        "pairs": pairs,
        **{g: np.mean([pairs[n] for n in names], 0).tolist() for g, names in groups.items() if names},
    }
json.dump(out, open(f"{folder}/{name}.json", "w"), indent=1)
for k, r in out.items():
    print(f"{k:9s}", {g: [round(x, 1) for x in v] for g, v in r.items() if g != "pairs"}, f"{time.time() - start:.0f}s")
