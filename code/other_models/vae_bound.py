"""The likelihood bound of the VAEs as a detector (Table 3): the mean over 8 samples of the latent; larger = more in-distribution.

python other_models/vae_bound.py --data cifar10        -> $BELR_ROOT/runs/other_models/vae_<data>_bound.json: {set: [AUROC, FPR95]}
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from generators import SETS, lists, tensor

from belr import data
from belr.score import auroc, fpr95

sys.path.insert(0, f"{data.CODE}/train")
from vae import load_vae

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data", required=True, choices=SETS)
p.add_argument("--device", default="cuda:0")
a = p.parse_args()
device, scores = torch.device(a.device), {}
net = load_vae(f"{data.CKPT}/vae_{a.data}/final.pt", device)
with torch.no_grad():
    for name, images, indices, _ in lists(f"vae_{a.data}"):
        x, generator, bounds = data.array(images), torch.Generator().manual_seed(0), []
        for i in range(0, len(indices), 250):
            batch = tensor(np.stack([x[int(j)] for j in indices[i : i + 250]]), device)
            bounds.append(torch.stack([net.bound(batch, generator) for _ in range(8)]).mean(0).double().cpu().numpy())
        scores[name] = np.concatenate(bounds)
first, *others = scores
out = {n: [auroc(scores[first], scores[n]), fpr95(scores[first], scores[n])] for n in others}
os.makedirs(f"{data.ROOT}/runs/other_models", exist_ok=True)
json.dump(out, open(f"{data.ROOT}/runs/other_models/vae_{a.data}_bound.json", "w"), indent=1)
print(a.data, "mean", np.round(np.mean(list(out.values()), 0), 1), {n: round(v[0], 1) for n, v in out.items()})
