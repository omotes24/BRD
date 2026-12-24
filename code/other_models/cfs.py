"""CFS and CFS-kNN with another generative model (Table 3).

    python other_models/cfs.py --model adm_imagenet --seeds 0,1,2      -> $BELR_ROOT/runs/other_models/<model>_cfs.json
    python other_models/cfs.py --model adm_imagenet --times 16         the noise of BELR at 16 times its rule -> <model>_cfs_x16.json

U-Nets: the two blocks of the official rule (prior_detectors/cfs.py).  U-ViT: the three blocks of the official transfer; DiT: three
blocks at the same relative depths; the descriptors are the mean and the standard deviation of every channel over the patch tokens.
"""

import argparse
import importlib.util
import json
import os
import time
import zlib

import numpy as np
import torch
from generators import GROUPS, MODELS, convolutional, dit, lists, load, nearest_step, tensor, uvit

from belr import data
from belr.network import output
from belr.score import auroc, fpr95

# prior_detectors/cfs.py has the name of this file
spec = importlib.util.spec_from_file_location("official_cfs", f"{data.CODE}/prior_detectors/cfs.py")
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
SIGMA, FLOOR = official.SIGMA, official.FLOOR


class UNetCFS(official.CFS):
    def __init__(self, name, device, sigma):
        self.device, self.sigma, self.train = device, sigma, MODELS[name][0]
        self.den, self.net, _ = convolutional(name, device, fp16=False)
        self.modules = dict(self.net.named_modules())
        self.blocks = self.choose_blocks()[0]

    def tensor(self, images):
        return tensor(images, self.device)


class TokenCFS(UNetCFS):
    def __init__(self, name, device, sigma):
        self.device, self.sigma, self.train = device, sigma, MODELS[name][0]
        self.tokens = {}
        if name == "uvit":
            self.run, net = uvit(device)
            blocks, self.extra = [net.in_blocks[2], net.mid_block, net.out_blocks[2]], 1
        else:
            self.run, net, levels = dit(device, fp16=False)
            self.sigma = float(levels[nearest_step(levels, sigma)])  # the level of a step of the schedule
            blocks, self.extra = [net.transformer_blocks[i] for i in (5, 14, 20)], 0
        self.blocks = range(len(blocks))
        for i, block in enumerate(blocks):
            block.register_forward_hook(lambda m, a, o, i=i: self.tokens.__setitem__(i, output(o)))

    def capture(self, x, names, generator):
        self.run(x + self.sigma * torch.randn(x.shape, generator=generator, device=self.device), self.sigma)
        return {i: t[:, self.extra :].transpose(1, 2)[..., None] for i, t in self.tokens.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=[m for m in MODELS if not m.startswith("vae")])
    p.add_argument("--seeds", default="0")
    p.add_argument("--times", type=float, default=0, help="0: the published noise level")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    device, start, rows = torch.device(a.device), time.time(), lists(a.model)
    sigma = a.times * load(a.model, device).sigma if a.times else SIGMA
    cfs = (TokenCFS if a.model in ("dit", "uvit") else UNetCFS)(a.model, device, sigma)
    batch = {"adm_imagenet": 8, "adm_lsun": 8, "edm2_512": 16, "dit": 16}.get(a.model, 100)
    print(a.model, "sigma", sigma, "blocks", list(cfs.blocks), flush=True)
    train = data.array(cfs.train)
    kept, values, first = data.kept(len(train)), {}, rows[0][0]
    for seed in [int(s) for s in a.seeds.split(",")]:
        noise_of = lambda name: 1000003 * seed + zlib.crc32(name.encode())
        stacked = lambda name, indices: np.stack([data.array(name)[int(i)] for i in indices])
        chunks = [
            cfs.features(stacked(cfs.train, c), noise_of("bank") + j, batch=batch)
            for j, c in enumerate(np.array_split(kept, 10))
        ]
        cfs.fit(torch.cat(chunks))
        scores = {n: cfs.score(cfs.features(stacked(images, i), noise_of(n), t, batch)) for n, images, i, t in rows}
        for n in list(scores)[1:]:
            for k, x in scores[n].items():
                values.setdefault(k, {}).setdefault(n, []).append(
                    [auroc(scores[first][k], x), fpr95(scores[first][k], x)]
                )
        print("seed", seed, f"{time.time() - start:.0f}s", flush=True)
    out = {}
    for k, r in values.items():
        pairs = {n: np.mean(v, 0).tolist() for n, v in r.items()}
        groups = {g: [n for n in names if n in pairs] for g, names in GROUPS.items()}
        groups = {g: names for g, names in groups.items() if names} or {"mean": list(pairs)}
        out[k] = {"pairs": pairs, **{g: np.mean([pairs[n] for n in names], 0).tolist() for g, names in groups.items()}}
    file = f"{data.ROOT}/runs/other_models/{a.model}_cfs{f'_x{a.times:g}' if a.times else ''}.json"
    os.makedirs(os.path.dirname(file), exist_ok=True)
    json.dump(out, open(file, "w"), indent=1)
    print({k: {g: [round(x, 1) for x in v] for g, v in r.items() if g != "pairs"} for k, r in out.items()})
