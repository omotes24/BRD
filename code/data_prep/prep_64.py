"""The 64 x 64 arrays (ImageNet-64), with the preprocessing of EDM2 and ADM, and the lists of their source files.

    python data_prep/prep_64.py      -> in64_<set>.npy, in64_<set>_paths.txt

in64_imagenet_train10: the first 10 images of every class; in64_places365: 10,000 of the validation images (seed 0); in64_celeba_test: the
central 140 x 140 pixels.
"""

import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sources
from sources import NPY


def crop(image, size):
    """box halvings while the shorter side is at least 2 x size, bicubic to size, central square (guided-diffusion, EDM2)"""
    image = image.convert("RGB")
    while min(*image.size) >= 2 * size:
        image = image.resize(tuple(x // 2 for x in image.size), resample=Image.BOX)
    scale = size / min(*image.size)
    image = image.resize(tuple(round(x * scale) for x in image.size), resample=Image.BICUBIC)
    a = np.asarray(image)
    y, x = (a.shape[0] - size) // 2, (a.shape[1] - size) // 2
    return a[y : y + size, x : x + size]


def celeba_square(image):
    left, top = round((178 - 140) / 2), round((218 - 140) / 2)
    return image.convert("RGB").crop((left, top, left + 140, top + 140))


def one(path):
    with Image.open(path) as image:
        return crop(celeba_square(image) if "celeba" in path else image, 64)


def write(name, paths, function=one):
    file = f"{NPY}/{name}.npy"
    if not os.path.exists(file):
        shape = (len(paths), *function(paths[0]).shape)
        out = np.lib.format.open_memmap(file + ".part", "w+", np.uint8, shape)
        with Pool() as pool:
            for i, x in enumerate(pool.imap(function, paths, chunksize=64)):
                out[i] = x
        out.flush()
        os.replace(file + ".part", file)
        with open(f"{NPY}/{name}_paths.txt", "w") as f:
            f.write("\n".join(paths) + "\n")
    print(name, len(paths), flush=True)


if __name__ == "__main__":
    for name in ("imagenet", "ssb_hard", "ninco", "inaturalist", "openimage_o", "textures"):
        write("in64_imagenet_test" if name == "imagenet" else f"in64_{name}", sources.openood(name))
    labels = [int(line.rsplit(" ", 1)[1]) for line in open(f"{sources.LISTS}/test_imagenet.txt")]
    np.save(f"{NPY}/in64_imagenet_test_y.npy", np.array(labels))
    places = sources.files_of(sources.PLACES365)
    chosen = sorted(np.random.RandomState(0).choice(len(places), 10000, replace=False))
    write("in64_places365", [places[i] for i in chosen])
    partition = [line.split() for line in open(f"{sources.RAW}/list_eval_partition.txt")]
    write("in64_celeba_test", [f"{sources.CELEBA}/{f}" for f, part in partition if part == "2"])
    train = []
    for c in sorted(os.listdir(sources.IMAGENET_TRAIN)):
        train += [f"{sources.IMAGENET_TRAIN}/{c}/{f}" for f in sorted(os.listdir(f"{sources.IMAGENET_TRAIN}/{c}"))[:10]]
    write("in64_imagenet_train10", train)
