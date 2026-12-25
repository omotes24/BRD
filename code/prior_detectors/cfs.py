"""CFS (Rouzoumka et al., 2026, "Backbone-Equated Diffusion OOD via Sparse Internal Snapshots"), with its published settings.

    python prior_detectors/cfs.py --model edmc10 --split evaluation --seeds 0,1,2
        -> <out>/scores_cfs/<split>/<model>_s<seed>.npz with the keys '<set>|CFS' and '<set>|CFS-kNN'
        --images 10000: this many training images in place of 50,000, drawn at random -> <out>/scores_cfs/<split>_10000/
    python prior_detectors/cfs.py --model edmc10 --blocks      the ranking behind configs/cfs.json

One pass at log-SNR lambda = 7, i.e. sigma = exp(-lambda / 2) = 0.030, with fresh noise for every image and in fp32.  Two blocks are
read, one of the encoder and one of the decoder; a block gives the mean and the standard deviation of every channel.

    CFS       the mean over the two blocks of the mean of (z - mean)^2 / variance of the training images
    CFS-kNN   the mean distance to the 10 nearest training images, every coordinate standardized

The two blocks are those of the official rule, which looks at 32 training images only: of the blocks of each side in the official order
the first four are compared, and the one whose descriptors vary most between the images is taken.
"""

import argparse
import json
import math
import os
import re
import sys
import zlib

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from belr import data
from belr.network import output

SIGMA, FLOOR, BATCH = math.exp(-3.5), 1e-6, 125
CANDIDATES = [
    r"(^|\.)(enc|dec)\.\d+x\d+_block\d+$",
    r"^(input_blocks|output_blocks)\.\d+\.0$",
    r"^(down_blocks|up_blocks)\.\d+\.resnets\.\d+$",
]


def describe(h):
    """map [n, C, H, W] -> mean and standard deviation of every channel [n, 2 C]"""
    h = h.float()
    return torch.cat([h.mean((2, 3)), h.var((2, 3), unbiased=False).clamp_min(FLOOR).sqrt()], 1)


class CFS:
    def __init__(self, key, device, sigma=SIGMA, blocks=None):
        self.device, self.sigma, self.train = device, sigma, data.CONFIG[key]["train"]
        self.den, self.net = data.network(key, device, fp16=False)
        self.blocks = blocks or json.load(open(f"{CODE}/configs/cfs.json"))[key]
        self.modules = dict(self.net.named_modules())

    def tensor(self, images):
        return data.to_tensor(images, self.device)

    @torch.no_grad()
    def capture(self, x, names, generator):
        maps = {}
        handles = [
            self.modules[n].register_forward_hook(lambda m, i, o, n=n: maps.__setitem__(n, output(o))) for n in names
        ]
        self.den(x + self.sigma * torch.randn(x.shape, generator=generator, device=self.device), self.sigma)
        for handle in handles:
            handle.remove()
        return maps

    def features(self, images, seed, transform="none", batch=BATCH):
        """descriptors [n, D] (float64) of uint8 images; seed: of the generator of their noise"""
        generator, z = torch.Generator(device=self.device).manual_seed(seed), []
        for a in range(0, len(images), batch):
            x = data.TRANSFORMS[transform](self.tensor(images[a : a + batch]))
            maps = self.capture(x, self.blocks, generator)
            parts = [describe(maps[n]) for n in self.blocks]
            self.widths = [part.shape[1] for part in parts]
            z.append(torch.cat(parts, 1).double())
        return torch.cat(z)

    def fit(self, z):
        """the descriptors of the training images that are kept"""
        self.mean, self.var = z.mean(0), z.var(0, unbiased=False).clamp_min(FLOOR)
        self.std = z.std(0, unbiased=False).clamp_min(FLOOR)
        self.bank = ((z - self.mean) / self.std).float()
        return self

    def score(self, z):
        """larger = more in-distribution"""
        d = ((z - self.mean) ** 2 / self.var).split(self.widths, 1)
        diagonal = -torch.stack([part.mean(1) for part in d]).mean(0)
        s = ((z - self.mean) / self.std).float()
        nearest = [torch.cdist(q, self.bank).topk(10, 1, largest=False)[0].mean(1) for q in s.split(500)]
        return {"CFS": diagonal.cpu().numpy(), "CFS-kNN": -torch.cat(nearest).cpu().numpy()}

    def choose_blocks(self, seed=0):
        """the official rule; -> [encoder block, decoder block] and the four candidates of each side with their values"""
        train = data.array(self.train)
        kept = data.kept(len(train))
        probe = np.sort(np.random.RandomState(seed).choice(len(kept), 32, replace=False))
        x = self.tensor(np.stack([train[int(i)] for i in kept[probe]]))
        generator = torch.Generator(device=self.device).manual_seed(1000003 * seed + 17)
        pattern = next(p for p in CANDIDATES if any(re.search(p, n) for n in self.modules))
        names = [n for n in self.modules if re.search(pattern, n)]
        size = {n: h.shape[2] for n, h in self.capture(x[:2], names, generator).items()}
        chosen, ranking = [], {}
        for side, word in (
            ("encoder", r"(^|\.)(enc|input_blocks|down_blocks)\."),
            ("decoder", r"(^|\.)(dec|output_blocks|up_blocks)\."),
        ):
            mine = [n for n in names if n in size and re.search(word, n)]
            edge = min(size[n] for n in mine) if side == "encoder" else max(size[n] for n in mine)
            inner = [n for n in mine if size[n] != edge] or mine
            levels = sorted({size[n] for n in inner}, reverse=side == "decoder")
            order = [n for level in levels for n in reversed([m for m in inner if size[m] == level])]
            order += [n for n in mine if n not in order]
            value = {
                n: float(describe(self.capture(x, [n], generator)[n]).var(0, unbiased=False).mean()) for n in order[:4]
            }
            ranking[side] = sorted(value.items(), key=lambda q: -q[1])
            chosen.append(ranking[side][0][0])
        return chosen, ranking


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=data.KEYS)
    p.add_argument("--split")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--images", type=int, default=50000, help="training images that are kept")
    p.add_argument("--blocks", action="store_true")
    p.add_argument("--out", default=f"{data.ROOT}/runs")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    cfs = CFS(a.model, torch.device(a.device))
    if a.blocks:
        print(json.dumps(cfs.choose_blocks(), indent=1))
        sys.exit()
    train = data.array(data.CONFIG[a.model]["train"])
    kept, folder = data.kept(len(train), a.images), a.split + ("" if a.images == 50000 else f"_{a.images}")
    for seed in [int(s) for s in a.seeds.split(",")]:
        file = f"{a.out}/scores_cfs/{folder}/{a.model}_s{seed}.npz"
        if os.path.exists(file):
            continue
        noise_of = lambda name: 1000003 * seed + zlib.crc32(name.encode())
        cfs.fit(cfs.features(np.stack([train[int(i)] for i in kept]), noise_of("bank")))
        scores = {}
        for name, images, indices, transform in data.split(a.split, a.model):
            x = data.array(images)
            z = cfs.features(np.stack([x[int(i)] for i in indices]), noise_of(name), transform)
            scores.update({f"{name}|{k}": s for k, s in cfs.score(z).items()})
        os.makedirs(os.path.dirname(file), exist_ok=True)
        np.savez(file, **scores)
        print(a.model, "seed", seed, "done", flush=True)
