"""What the experiments share: the image lists, a reader for any versions of an image, and small helpers.

The experiments on development images use 1,000 images of each natural set and 10,000 of the training images, noise seed 0.  Those on
evaluation images start from the features and scores that scripts/extract.py, scripts/score.py and prior_detectors/cfs.py have written.
"""

import json
import os
import sys
import time

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [CODE, f"{CODE}/prior_detectors"]
from brd import data
from brd.data import (
    CONFIG,
    KEYS,
    ROOT,
    TRANSFORMS,
    array,
    kept,
    noise_level,
    read,
    read_images,
    reader,
    split,
    to_tensor,
)
from brd.network import Reader, Stop, coordinates, on_maps, output, shared_noise
from brd.score import Bank, auroc, fpr95, rank_weights, rho2

RUNS = f"{ROOT}/runs"
OUT = f"{RUNS}/experiments"
ID_SET = {key: c["id_set"] for key, c in CONFIG.items()}
BATCH = {"edmc10": 100, "l6svhn": 100, "dpceleba": 50, "in64": 24, "fmnist": 100}  # images for ten versions each
start = time.time()


def log(*what):
    print(*what, f"{time.time() - start:.0f}s", flush=True)


def save(result, file):
    os.makedirs(os.path.dirname(f"{OUT}/{file}"), exist_ok=True)
    with open(f"{OUT}/{file}", "w") as f:
        json.dump(result, f)


def device_of(gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True
    return device


def sigma_of(key):
    return noise_level(CONFIG[key]["noise"])


def natural(name):
    """not the upside-down or mirrored images, not the synthetic sets"""
    return "__" not in name and "synth" not in name


def rows(split_name, key, most=None):
    """[set, array, indices, transform] of the natural sets of a split, the first `most` images of each"""
    return [
        [n, a, i[:most] if i else list(range(len(array(a))))[:most], t]
        for n, a, i, t in split(split_name, key)
        if natural(n)
    ]


def take(name, indices):
    """images of an array, uint8"""
    images = array(name)
    return np.stack([images[int(i)] for i in indices])


def some_kept(key, n=10000):
    """n of the training images that are kept, the same in every experiment on development images"""
    return np.sort(np.random.RandomState(0).permutation(kept(len(array(CONFIG[key]["train"]))))[:n])


def features(split_name, seed, key, name):
    """stored positions and widths"""
    f = np.load(f"{RUNS}/features/{split_name}/s{seed}/{key}/{name}.npz")
    return torch.from_numpy(f["v"]), torch.from_numpy(f["tau"])


def stored_bank(seed, key, device):
    return Bank(*features("bank", seed, key, "bank"), device)


def summary(scores, id_set):
    """scores[set][score] -> {score: [mean AUROC, mean FPR95, {set: AUROC}]}"""
    out, others = {}, [n for n in scores if n != id_set]
    for k in scores[id_set]:
        a = {n: auroc(scores[id_set][k], scores[n][k]) for n in others}
        f = [fpr95(scores[id_set][k], scores[n][k]) for n in others]
        out[k] = [float(np.mean(list(a.values()))), float(np.mean(f)), a]
    return out


def relative_width(s, s_id):
    """ratio of the median widths, from the scores 'width' (log)"""
    return float(np.exp(np.median(s) - np.median(s_id)))


def jigsaw(x, patch, seed=0, share=1.0):
    """images [n, C, H, W] whose patches (patch x patch pixels) change places, the same way in every image; share < 1: only this share of
    the patches, among themselves"""
    n, C, H, W = x.shape
    k = H // patch
    z = x.view(n, C, k, patch, k, patch).permute(0, 1, 2, 4, 3, 5).reshape(n, C, k * k, patch * patch)
    m, order = int(round(share * k * k)), np.arange(k * k)
    if m >= 2:
        chosen = np.random.RandomState(seed + 500).permutation(k * k)[:m]
        order[chosen] = order[np.roll(chosen, 1)]  # a cycle: every chosen patch moves
    z = z[:, :, torch.from_numpy(order).to(x.device)]
    return z.reshape(n, C, k, k, patch, patch).permute(0, 1, 2, 4, 3, 5).reshape(n, C, H, W)


class Versions(Reader):
    """Any number of versions of an image, or of a map inside the network, in one batch.

    v = net.run(x, versions)          [versions, n, D]
    A version is (name, change of the input or None, place or None, change of the map or None); places: "into" = the map that enters the
    stage (where S16 shuffles), "first" = the first map of the stage (where S8 shuffles).
    """

    def _attach(self):
        modules = dict(self.net.named_modules())
        self.places, self.edits = {"into": self.into, "first": self.first}, {}
        for b in range(self.last + 1):
            modules[self.names[b]].register_forward_hook(self._after(b))

    def _after(self, b):
        def hook(module, inputs, out):
            if b in self.read:
                self.v.append(torch.cat(coordinates(output(out)), 1))
            if b == self.last:
                raise Stop()
            if b in self.edits:

                def edit(h):
                    h = h.clone()
                    for rows_, change in self.edits[b]:
                        h[rows_] = change(h[rows_]).clone()  # a change may return a view of the map
                    return h

                return on_maps(out, edit, lambda h: h)

        return hook

    @torch.no_grad()
    def run(self, x, versions):
        n, self.edits, self.v = len(x), {}, []
        for j, (_, _, place, change) in enumerate(versions):
            if place:
                self.edits.setdefault(self.places[place], []).append((slice(j * n, (j + 1) * n), change))
        inputs = torch.cat([change(x) if change else x for _, change, _, _ in versions])
        try:
            self.den(inputs + self.sigma * shared_noise(x.shape[1:], self.seed, self.device), self.sigma)
        except Stop:
            pass
        v, self.v, self.edits = torch.cat(self.v, 1), [], {}
        return v.view(len(versions), n, -1)

    def shuffled(self, seed):
        return lambda h: self.shuffle(h, seed)

    def of_the_paper(self):
        """the image and its three broken versions"""
        s = self.shuffled(self.seed)
        return [
            ("image", None, None, None),
            ("T", TRANSFORMS["transp"], None, None),
            ("S16", None, "into", s),
            ("S8", None, "first", s),
        ]


def apart(v, a, b):
    """how far versions a and b of every image lie from one another"""
    return (v[a] - v[b]).norm(dim=1)


def read_versions(net, images, versions, transform="none", change=None, batch=100):
    """positions of the first version (float16) and distances of the others from it; change: applied to all images beforehand"""
    v, tau = [], []
    for a in range(0, len(images), batch):
        x = TRANSFORMS[transform](to_tensor(images[a : a + batch], net.device))
        p = net.run(change(x) if change else x, versions)
        v.append(p[0].half().cpu())
        tau.append(torch.stack([apart(p, j, 0) for j in range(1, len(versions))], 1).cpu())
    return torch.cat(v), torch.cat(tau)
