"""Positions and strengths of the training images that are kept, with the positions of their broken versions (--split bank), or of the image
sets of a split.

    python scripts/extract.py --model edmc10 --split bank       --seeds 0,1,2
    python scripts/extract.py --model edmc10 --split evaluation --seeds 0,1,2

-> <out>/features/<split>/s<seed>/<model>/<set>.npz: a Reading (belr/network.py) and the indices of the images
Files that exist are kept.  <out>: $BELR_ROOT/runs.  --measure: also breaks the images of the split and stores the measured widths; BELR does
not use them, the experiments of Sections 5 and 6.2 do.  --plain: without compiling the blocks (the same numbers up to rounding).
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from belr import data

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=data.KEYS)
p.add_argument("--split", required=True, help="bank, or a folder of splits/")
p.add_argument("--seeds", default="0,1,2", help="noise seeds")
p.add_argument("--out", default=f"{data.ROOT}/runs")
p.add_argument("--measure", action="store_true")
p.add_argument("--plain", action="store_true")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()

device, config, start = torch.device(a.device), data.CONFIG[a.model], time.time()
torch.backends.cudnn.benchmark = True
net = data.reader(a.model, device, compiled=not a.plain)
layout = [len(net.names), [net.names[net.first], net.first + 1], [net.names[net.last], net.last + 1], net.columns]
assert layout == [config[k] for k in ("blocks", "first", "last", "columns")], layout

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
        reading = data.read(net, images, indices, transform, config["batch"], a.split == "bank", a.measure)
        reading.save(file + ".tmp.npz", indices=np.asarray(indices))
        os.replace(file + ".tmp.npz", file)
        print(f"{a.model} seed {seed} {name}: {len(reading)} images, {time.time() - start:.0f}s", flush=True)
