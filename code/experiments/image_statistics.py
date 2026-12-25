"""What the width is not: exchanged models, and simple statistics of an image (Sections 5.1 and 5.2, two tables of the appendix).

    python experiments/image_statistics.py      -> image_statistics.json   (CPU; reads the scores of the evaluation split, noise seed 0)

exchanged    the images of CIFAR-10, SVHN and CelebA in each of the three models: width relative to the model's own images, AUROC
             (all widths here are the measured ones: extract the evaluation split with --measure)
matched      AUROC of the width and of BELR when as many images of both sets are taken from each of 20 bins of a statistic
correlation  rank correlation of the statistic with the width inside a set

Statistics: contrast (standard deviation of the pixels), length of the PNG file, mean difference of neighbouring pixels, energy of the
high frequencies (log).
"""

import io
from concurrent.futures import ProcessPoolExecutor

from PIL import Image
from scipy.stats import spearmanr

from common import *

NAMES = ["contrast", "png", "variation", "high frequencies"]


def statistics_of(x):
    file = io.BytesIO()
    Image.fromarray(x.squeeze()).save(file, "PNG", compress_level=9)
    g = x.astype(np.float64).reshape(x.shape[0], x.shape[1], -1).mean(2)
    power = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    i, j = np.indices(power.shape) - len(g) // 2
    high = power[np.hypot(i, j) > len(g) / 4].sum()
    variation = np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    return [float(x.astype(np.float64).std()), file.tell(), float(variation), float(np.log(high + 1e-3))]


def matched(x, y, bins=20):
    """indices of equally many images of both sets from every bin of the statistic (quantiles of both together)"""
    edges = np.quantile(np.concatenate([x, y]), np.linspace(0, 1, bins + 1)[1:-1])
    bx, by, draw, i, j = np.digitize(x, edges), np.digitize(y, edges), np.random.RandomState(0), [], []
    for b in range(bins):
        ix, iy = np.where(bx == b)[0], np.where(by == b)[0]
        m = min(len(ix), len(iy))
        i.append(draw.permutation(ix)[:m])
        j.append(draw.permutation(iy)[:m])
    return np.concatenate(i), np.concatenate(j)


if __name__ == "__main__":
    z = {key: np.load(f"{RUNS}/scores/evaluation/{key}_s0.npz") for key in KEYS}
    out = dict(exchanged={}, matched={}, correlation={})
    for key in KEYS[:3]:
        widths = {n: z[key][f"{n}|measured width"] for n in ("cifar10_test", "svhn_test", "celeba_test")}
        own = widths[ID_SET[key]]
        out["exchanged"][key] = {n: [relative_width(w, own), auroc(own, w)] for n, w in widths.items() if w is not own}
    with ProcessPoolExecutor() as pool:
        for key in KEYS:
            sets = {}
            for name, images, indices, _ in rows("evaluation", key):
                s = np.array(list(pool.map(statistics_of, take(images, indices), chunksize=100)))
                sets[name] = (s, z[key][f"{name}|measured width"], z[key][f"{name}|BELR"])
            s, w, _ = sets[ID_SET[key]]
            out["correlation"][key] = dict(zip(NAMES, (float(spearmanr(s[:, k], w)[0]) for k in range(4))))
            out["matched"][key] = {}
            for name, (s2, w2, b2) in sets.items():
                if name == ID_SET[key]:
                    continue
                s, w, b = sets[ID_SET[key]]
                r = {"none": [len(w), auroc(w, w2), auroc(b, b2)]}
                for k, statistic in enumerate(NAMES):
                    i, j = matched(s[:, k], s2[:, k])
                    enough = len(i) >= 50
                    r[statistic] = [
                        len(i),
                        auroc(w[i], w2[j]) if enough else None,
                        auroc(b[i], b2[j]) if enough else None,
                    ]
                out["matched"][key][name] = r
            log(key)
    save(out, "image_statistics.json")
