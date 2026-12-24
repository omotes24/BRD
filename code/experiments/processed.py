"""Processed images of CIFAR-10 and sets from other sources as out-of-distribution images of the CIFAR-10 model (a table of the appendix).

    python experiments/processed.py      -> processed.json: {row: {score: AUROC, 'relative width': ratio}}

The 1,000 in-distribution images of the development split, processed by the 15 corruptions of CIFAR-10-C (5 severities each) or by the 15
changes of CHANGES below; CIFAR-10.1 v6 (2,000 images); the split other_sources.  All against the in-distribution images of the evaluation
split.  Noise seed 0.  CIFAR-10-C is expected in $BELR_ROOT/data/npy/CIFAR-10-C/<corruption>.npy.
"""

import argparse
import io
import zlib

from PIL import Image, ImageFilter

from common import *
from cfs import CFS

CORRUPTIONS = """gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness contrast
elastic_transform pixelate jpeg_compression""".split()


def each(change):
    return lambda x: np.stack([np.asarray(change(Image.fromarray(a))) for a in x])


def rounded(x):
    return np.clip(x, 0, 255).round().astype(np.uint8)


def jpeg(quality):
    def change(image):
        file = io.BytesIO()
        image.save(file, "JPEG", quality=quality)
        return Image.open(file)

    return each(change)


def resized(size):
    return each(lambda im: im.resize((size, size), Image.BICUBIC).resize(im.size, Image.BICUBIC))


def blur(radius):
    return each(lambda im: im.filter(ImageFilter.GaussianBlur(radius)))


def brighter(b):
    return lambda x: rounded(x.astype(np.float32) + b)


def contrast(c):
    def change(x):
        mean = x.astype(np.float32).mean((1, 2, 3), keepdims=True)
        return rounded(mean + c * (x - mean))

    return change


def noise(std):
    return lambda x: rounded(x + np.random.RandomState(0).randn(*x.shape) * std)


def grey(x):
    luminance = (x.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)).round().astype(np.uint8)
    return np.repeat(luminance[..., None], 3, -1)


CHANGES = {
    **{f"JPEG {q}": jpeg(q) for q in (95, 75, 50)},
    **{f"blur {r}": blur(r) for r in (0.5, 1)},
    **{f"resized to {n} and back": resized(n) for n in (24, 16, 64)},
    **{f"brightness {b:+d}": brighter(b) for b in (30, -30)},
    **{f"contrast {c}": contrast(c) for c in (0.75, 0.5)},
    **{f"noise {s}": noise(s) for s in (5, 10)},
    "grey": grey,
}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    device, key = device_of(p.parse_args().gpu), "edmc10"
    test = np.asarray(split("development", key)[0][2])
    plain = take("cifar10_test", test)
    sets = {name: change(plain) for name, change in CHANGES.items()}
    for c in CORRUPTIONS:
        for severity in range(1, 6):
            sets[f"CIFAR-10-C, {c}, {severity}"] = take(f"CIFAR-10-C/{c}", (severity - 1) * 10000 + test)
    sets["CIFAR-10.1"] = np.asarray(array("cifar10.1_v6_data"))
    sets.update({n: take(images, indices) for n, images, indices, _ in rows("other_sources", key)})

    net, bank = reader(key, device), Bank(stored("bank", 0, key, "bank"), device)
    cfs, train = CFS(key, device), CONFIG[key]["train"]
    cfs.fit(cfs.features(take(train, kept(len(array(train)))), zlib.crc32(b"bank")))

    def score(x, name):
        return {
            **bank.score(read_images(net, x)),
            **cfs.score(cfs.features(x, 100 + zlib.crc32(name.encode()) % 9973)),
        }

    s_id, out = score(take(*split("evaluation", key)[0][1:3]), "in-distribution"), {}
    for name, x in sets.items():
        s = score(x, name)
        out[name] = {
            **{m: auroc(s_id[m], s[m]) for m in s},
            "relative width": relative_width(s["width"], s_id["width"]),
        }
        log(name, {m: round(v, 1) for m, v in out[name].items()})
    save(out, "processed.json")
