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
from belr import data
from belr.data import (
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
from belr.network import BREAKS, OF_THE_INPUT, Reader, Reading, Stop, coordinates, mean_and_peak, on_maps, output, shared_noise, spread
from belr.score import Bank, Effect, Measured, auroc, fpr95, nested_minima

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
    return [[n, a, i[:most], t] for n, a, i, t in split(split_name, key) if natural(n)]


def take(name, indices):
    """images of an array, uint8"""
    images = array(name)
    return np.stack([images[int(i)] for i in indices])


def some_kept(key, n=10000):
    """n of the training images that are kept, the same in every experiment on development images"""
    return np.sort(np.random.RandomState(0).permutation(kept(len(array(CONFIG[key]["train"]))))[:n])


def stored(split_name, seed, key, name):
    """a Reading that scripts/extract.py has written"""
    return Reading.load(f"{RUNS}/features/{split_name}/s{seed}/{key}/{name}.npz")


def summary(scores, id_set):
    """scores[set][score] -> {score: [mean AUROC, mean FPR95, {set: AUROC}]}"""
    out, others = {}, [n for n in scores if n != id_set]
    for k in scores[id_set]:
        a = {n: auroc(scores[id_set][k], scores[n][k]) for n in others}
        f = [fpr95(scores[id_set][k], scores[n][k]) for n in others]
        out[k] = [float(np.mean(list(a.values()))), float(np.mean(f)), a]
    return out


def relative_width(s, s_id):
    """ratio of the median widths, from their logarithms"""
    return float(np.exp(np.median(s) - np.median(s_id)))


def score(bank, reading):
    """the scores of BELR, and 'measured width', the logarithm of the width that was measured by breaking the image itself (measure=True)"""
    return {**bank.score(reading), "measured width": reading.width.numpy()}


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
    """Any number of versions of an image, or of a map inside the network, in one batch; all of them go through the whole pass.

    v, z = net.run(x, versions)          positions [versions, n, D], the columns in the order of PARTS, and strengths [versions, n, blocks]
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
            if self.resolution[b] > 1:
                m, p = mean_and_peak(output(out))
                self.z.append(p.log().mean(1))
                if b in self.half:
                    for part, c in enumerate(coordinates(m, spread(output(out))), 2 * self.half[b]):
                        self.v[part].append(c)
            if b == self.last:
                raise Stop()
            if b in self.edits:
                return on_maps(out, self._edit(b), lambda h: h)

        return hook

    def _edit(self, b):
        done = {}  # a map and its copy for the skip connection are changed alike

        def edit(h):
            if id(h) not in done:
                new = h.clone()
                for rows_, change in self.edits[b]:
                    new[rows_] = change(h[rows_]).clone()  # a change may return a view of the map
                done[id(h)] = new
            return done[id(h)]

        return edit

    @torch.no_grad()
    def run(self, x, versions):
        n, self.edits, self.v, self.z = len(x), {}, [[] for _ in self.columns], []
        for j, (_, _, place, change) in enumerate(versions):
            if place:
                self.edits.setdefault(self.places[place], []).append((slice(j * n, (j + 1) * n), change))
        inputs = torch.cat([change(x) if change else x for _, change, _, _ in versions])
        noise = self.sigma * self.noise_image(tuple(x.shape[1:])) if self.noise else 0
        try:
            self.den(inputs + noise, self.sigma)
        except Stop:
            pass
        v, z = torch.cat([torch.cat(c, 1) for c in self.v], 1), torch.stack(self.z, 1)
        self.v, self.z, self.edits = None, None, {}
        return v.view(len(versions), n, -1), z.view(len(versions), n, -1)

    def shuffled(self, seed):
        """a change of a map: its places in another order, the same for all images; seed None: a new order for every image"""
        if seed is None:
            return lambda h: self.shuffle_each(h.shape[-1] * h.shape[-2], len(h))(h)
        return lambda h: self.shuffle(h, seed)

    def of_the_paper(self, training=False):
        """the image and its broken versions, in the order of BREAKS"""
        s = self.shuffled(None if training else self.seed)
        of_the_input = [(b, f, None, None) for b, f in OF_THE_INPUT.items()]
        return [("image", None, None, None), *of_the_input, ("S16", None, "into", s), ("S8", None, "first", s)]

    def apart(self, a, b):
        """how far two versions of every image lie from one another, in every part: [n, parts]"""
        return torch.stack([c.norm(dim=1) for c in (a - b).split(self.columns, 1)], 1)
