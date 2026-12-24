"""Configurations, image arrays and image lists.

$BRD_ROOT/data/npy/<name>.npy   images, uint8, [N, H, W, 3] or [N, H, W]  (data_prep/)
$BRD_ROOT/ckpt/                 checkpoints, under the file names of configs/models.json
$BRD_ROOT/runs/                 what the scripts write
splits/<split>/<key>.json       image lists: rows [set, array, indices, transform]; the first row is the in-distribution set
"""

import json
import math
import os
from statistics import NormalDist

import numpy as np
import torch

from . import models
from .network import Reader

CODE, ROOT = models.CODE, models.ROOT
NPY = f"{ROOT}/data/npy"
CKPT = f"{ROOT}/ckpt"
CONFIG = json.load(open(f"{CODE}/configs/models.json"))
KEYS = list(CONFIG)
QUANTILE = 1e-3

TRANSFORMS = {
    "none": lambda x: x,
    "vflip": lambda x: x.flip(2),  # upside down
    "hflip": lambda x: x.flip(3),  # mirrored
    "transp": lambda x: x.transpose(2, 3),
}


def noise_level(spec, q=QUANTILE):
    """sigma of the pass: the level below which a share q of the noise levels of the network's training lies.

    lognormal   log sigma normal with mean and std (EDM, EDM2)
    vp          t uniform on [0, 1], beta(t) from b0 to b1 (VP-SDE)
    cosine      step t uniform on 1..steps, cosine schedule (iDDPM)
    linear      t uniform on [0, 1], x_t = (1 - t) x + t eps (flow matching): sigma = t / (1 - t)
    """
    kind = spec["schedule"]
    if kind == "lognormal":
        return math.exp(spec["mean"] + spec["std"] * NormalDist().inv_cdf(q))
    if kind == "vp":
        return math.sqrt(math.expm1(0.5 * (spec["b1"] - spec["b0"]) * q * q + spec["b0"] * q))
    if kind == "cosine":
        steps = spec["steps"]
        f = lambda u: math.cos((u + 0.008) / 1.008 * math.pi / 2) ** 2
        abar = f(round(q * steps) / steps) / f(0.0)
        return math.sqrt((1 - abar) / abar)
    if kind == "linear":
        return q / (1 - q)
    raise ValueError(kind)


def array(name):
    return np.load(name if name.startswith("/") else f"{NPY}/{name}.npy", mmap_mode="r")


def split(name, key):
    return json.load(open(f"{CODE}/splits/{name}/{key}.json"))


def to_tensor(images, device):
    """uint8 [n, H, W, 3] or [n, H, W] -> float [n, C, H, W] in [-1, 1]"""
    x = torch.from_numpy(np.array(images)).to(device)
    x = x[..., None] if x.ndim == 3 else x
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1.0


def kept(n_train, n=50000):
    """the training images that are kept: all of them, or n drawn at random (seed 0) where there are more"""
    return np.sort(np.random.RandomState(0).choice(n_train, n, replace=False)) if n < n_train else np.arange(n_train)


def network(key, device, checkpoint=None, fp16=True):
    """den, net of one of the five models (models.py)"""
    c = CONFIG[key]
    return models.load(c["kind"], checkpoint or f"{CKPT}/{c['checkpoint']}", device, fp16=fp16)


def reader(key, device, seed=0, sigma=None, checkpoint=None, kind=Reader, **options):
    """the Reader of one of the five models; sigma: another noise level than that of the rule"""
    c = CONFIG[key]
    den, net = network(key, device, checkpoint)
    sample = to_tensor(array(c["train"])[:2], device)
    return kind(den, net, sample, noise_level(c["noise"]) if sigma is None else sigma, seed, **options)


@torch.no_grad()
def read_images(net, images, transform="none", batch=200):
    """positions (float16) and widths (float32), on the CPU, of images in memory"""
    v, tau = [], []
    for a in range(0, len(images), batch):
        p, t = net(TRANSFORMS[transform](to_tensor(images[a : a + batch], net.device)))
        v.append(p.half().cpu())
        tau.append(t.cpu())
    return torch.cat(v), torch.cat(tau)


def read(net, name, indices, transform="none", batch=200):
    """the same for images of an array"""
    images, out = array(name), []
    for a in range(0, len(indices), batch):
        part = np.stack([images[int(i)] for i in indices[a : a + batch]])
        out.append(read_images(net, part, transform, batch))
    return tuple(torch.cat(x) for x in zip(*out))
