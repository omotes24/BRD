"""Positions and widths of the training images that are kept (--split bank) or of the image sets of a split.

    python scripts/extract.py --model edmc10 --split bank       --seeds 0,1,2
    python scripts/extract.py --model edmc10 --split evaluation --seeds 0,1,2

-> <out>/features/<split>/s<seed>/<model>/<set>.npz: v [n, D] float16, tau [n, 3] float32 (T, S16, S8), indices
Files that exist are kept.  <out>: $BRD_ROOT/runs
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brd import data

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=data.KEYS)
p.add_argument("--split", required=True, help="bank, or a folder of splits/")
p.add_argument("--seeds", default="0,1,2", help="noise seeds")
p.add_argument("--out", default=f"{data.ROOT}/runs")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()

device, config, start = torch.device(a.device), data.CONFIG[a.model], time.time()
torch.backends.cudnn.benchmark = True
net = data.reader(a.model, device)
layout = [len(net.names), [net.names[net.first], net.first + 1], [net.names[net.last], net.last + 1], net.D]
assert layout == [config[k] for k in ("blocks", "first", "last", "D")], layout

if a.split == "bank":
    rows = [["bank", config["train"], data.kept(len(data.array(config["train"]))), "none"]]
else:
    rows = data.split(a.split, a.model)
for seed in [int(s) for s in a.seeds.split(",")]:
    net.seed = seed
    folder = f"{a.out}/features/{a.split}/s{seed}/{a.model}"
    os.makedirs(folder, exist_ok=True)
    for name, images, indices, transform in rows:
        file = f"{folder}/{name}.npz"
        if os.path.exists(file):
            continue
        v, tau = data.read(net, images, indices, transform, config["batch"])
        np.savez(file + ".tmp.npz", v=v.numpy(), tau=tau.numpy(), indices=np.asarray(indices))
        os.replace(file + ".tmp.npz", file)
        print(f"{a.model} seed {seed} {name}: {len(v)} images, {time.time() - start:.0f}s", flush=True)
