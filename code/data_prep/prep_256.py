"""The 256 x 256 arrays for ADM (ImageNet, LSUN) and the lists of files for the latent models.

    python data_prep/prep_256.py imagenet     -> i256_<set>_paths.txt, j256_<set>.npy, u256_<set>.npy, each with <name>_paths.txt
    python data_prep/prep_256.py lsun         -> l256_<category>_val.npy, l256_bedroom_bank.npy

i256   2,000 images of each out-of-distribution set, drawn with a fixed seed (lists only)
j256   images whose shorter side is at least 256, so that none is enlarged: 3,500 validation and 10,000 training images of ImageNet, 2,000 of
       each out-of-distribution set (SSB-hard has none)
u256   the complete test lists of OpenOOD v1.5; smaller images are enlarged
l256   LSUN: the 300 validation images of a category; 10,000 of the first 100,000 training images of the bedrooms.  Before: lsun_stream.py
"""

import io
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sources
from prep_64 import crop, write
from sources import NPY, RAW

SETS = ["ssb_hard", "ninco", "inaturalist", "textures", "openimage_o"]
ROOMS = ["bedroom", "classroom", "conference_room", "dining_room", "kitchen", "living_room", "restaurant"]


def one(path):
    with Image.open(path) as image:
        return crop(image, 256)


def shorter_side(path):
    with Image.open(path) as image:
        return min(image.size)


def large(paths, order, n):
    """the first n files, in the given order, whose shorter side is at least 256"""
    out = []
    with Pool() as pool:
        for i in range(0, len(order), 4096):
            block = [paths[j] for j in order[i : i + 4096]]
            out += [p for p, s in zip(block, pool.map(shorter_side, block, chunksize=64)) if s >= 256]
            if len(out) >= n:
                break
    return out[:n]


def imagenet():
    permuted = lambda paths, seed: np.random.RandomState(seed).permutation(len(paths))
    test = {name: sources.openood(name) for name in ["imagenet", *SETS]}
    for k, name in enumerate(SETS):
        chosen = np.random.RandomState(100 + k).choice(len(test[name]), 2000, replace=False)
        with open(f"{NPY}/i256_{name}_paths.txt", "w") as f:
            f.write("".join(test[name][i] + "\n" for i in chosen))
        if name != "ssb_hard":
            write(f"j256_{name}", large(test[name], permuted(test[name], 100 + k), 2000), one)
    write("j256_imagenet_val", large(test["imagenet"], permuted(test["imagenet"], 1), 3500), one)
    places = sources.files_of(sources.PLACES365)
    write("j256_places365", large(places, permuted(places, 105), 2000), one)
    train = [f"{sources.IMAGENET_TRAIN}/{'/'.join(p.split('/')[-2:])}" for p in sources.listed("train_imagenet")]
    write("j256_imagenet_train10", sorted(large(train, permuted(train, 0), 110000)[100000:]), one)
    # two classes of NINCO have other names in the list: the files of the official release
    test["ninco"] = sources.files_of(sources.NINCO)
    for name, paths in test.items():
        write(f"u256_{name}", paths, one)


def room(data):
    """guided-diffusion, datasets/lsun_bedroom.py: box to a shorter side of 256 (as they are), central square"""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    scale = 256 / min(image.size)
    a = np.array(image.resize(tuple(int(round(scale * x)) for x in image.size), resample=Image.BOX))
    y, x = (a.shape[0] - 256) // 2, (a.shape[1] - 256) // 2
    return a[y : y + 256, x : x + 256]


def lsun():
    def files(name):
        z = np.load(f"{RAW}/lsun/{name}.npz")
        return [z["blob"][a:b].tobytes() for a, b in zip(z["off"][:-1], z["off"][1:])]

    with Pool() as pool:
        for name in ROOMS:
            np.save(f"{NPY}/l256_{name}_val.npy", np.stack(pool.map(room, files(f"{name}_val"))))
        train = files("bedroom_train")
        assert len(train) == 100000
        chosen = np.random.RandomState(20261119).permutation(len(train))[:10000]
        np.save(f"{NPY}/l256_bedroom_bank.npy", np.stack(pool.map(room, [train[i] for i in chosen], chunksize=64)))


if __name__ == "__main__":
    dict(imagenet=imagenet, lsun=lsun)[sys.argv[1]]()
