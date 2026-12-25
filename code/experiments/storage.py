"""Traces of how a file was stored (Fig. 2, Section 6.5, and the table of ImageNet-64 without the traces in the appendix).

    python experiments/storage.py --prepare                 the images -> runs/experiments/storage/images/<set>.npy [n, 2, 64, 64, 3]
    python experiments/storage.py --same                    -> storage/same_s<seed>.json     (BELR, its parts, CFS)
    python experiments/storage.py --same --times 16         -> storage/same_x16_s<seed>.json     (BELR and its parts)
    python experiments/storage.py --example                 -> storage/example.json, storage/example_scores.npz     (Fig. 2)
    python experiments/storage.py --files                   -> storage/files.json      (how strongly the training images were compressed)
    python experiments/storage.py --inside                  -> storage/inside.json     (Proposition 1, measured on both kinds of images)
    python experiments/storage.py --cifar10                 -> storage/cifar10.json    (the CIFAR-10 model with large photographs)

Every image exists twice: [:, 0] made from the distributed file as usual, [:, 1] cut to a square, shrunk to 256 x 256, saved as JPEG
(quality 75, like the files of Places365), and then made as usual.  --same: test images, out-of-distribution images and the 50,000
training images that are kept, all of the second kind; the main comparison has the same images of the first kind.  The network is the same.

Images: those of the evaluation split of in64, and 2,000 images each of SUN and of Places at their original sizes (sources.py).  Needs the
lists <array>_paths.txt that data_prep/prep_64.py writes.
"""

import argparse
import io
import zlib
from multiprocessing import Pool

from PIL import Image

from common import *
from cfs import CFS

sys.path.insert(0, f"{CODE}/data_prep")
import sources
from prep_64 import celeba_square, crop
from prep_data import resize_cc

KEY, ID, IMAGES = "in64", "in64_imagenet_test", f"{OUT}/storage/images"


def as_jpeg(image, cropped=True, size=256, quality=75):
    """saved as a JPEG of size x size: the central square, or (cropped=False) the whole image squeezed, as the files of Places365 are"""
    if cropped:
        w, h = image.size
        m = min(w, h)
        image = image.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    file = io.BytesIO()
    image.resize((size, size), Image.BICUBIC).save(file, "JPEG", quality=quality)
    return Image.open(file)


def both(path):
    with Image.open(path) as image:
        image = celeba_square(image) if "celeba" in path else image.convert("RGB")
        return np.stack([crop(image, 64), crop(as_jpeg(image), 64)])


def photographs(name):
    """the files of SUN or of Places that are not among the unused sets"""
    used = set(open(f"{data.NPY}/af64_sun_paths.txt").read().split("\n"))
    return [
        p for p in sources.files_of(dict(sun=sources.SUN, places_large=sources.PLACES_LARGE)[name]) if p not in used
    ]


def large_photographs(name, n=2000):
    paths = photographs(name)
    return [paths[i] for i in np.random.RandomState(20261224 + len(name)).choice(len(paths), n, replace=False)]


def prepare():
    train = CONFIG[KEY]["train"]
    os.makedirs(IMAGES, exist_ok=True)
    for name, images, indices in [("bank", train, kept(len(array(train))))] + [r[:3] for r in rows("evaluation", KEY)]:
        paths = open(f"{data.NPY}/{images}_paths.txt").read().split("\n")
        with Pool() as pool:
            pairs = np.stack(pool.map(both, [paths[int(i)] for i in indices], chunksize=20))
        assert (pairs[:, 0] == take(images, indices)).all(axis=(1, 2, 3)).mean() > 0.99, name
        np.save(f"{IMAGES}/{name}.npy", pairs)
        log(name, len(pairs))
    for name in ("sun", "places_large"):
        with Pool() as pool:
            np.save(f"{IMAGES}/{name}.npy", np.stack(pool.map(both, large_photographs(name), chunksize=20)))
        log(name)


def same(seed, times, device):
    """all images of the second kind; those of the first kind are the images of the main comparison"""
    names = [r[0] for r in rows("evaluation", KEY)] + ["sun", "places_large"]
    images = {n: np.load(f"{IMAGES}/{n}.npy", mmap_mode="r")[:, 1] for n in ["bank", *names]}
    net = reader(KEY, device, seed=seed, sigma=times * sigma_of(KEY))
    bank = Bank(read_images(net, images["bank"], batch=50, training=True), device)
    scores = {n: bank.score(read_images(net, images[n], batch=50)) for n in names}
    log("BELR")
    del net, bank
    torch.cuda.empty_cache()
    if times == 1:
        cfs = CFS(KEY, device)
        cfs.fit(cfs.features(images["bank"], 1000 * seed + 17, batch=50))
        for n in names:
            scores[n].update(cfs.score(cfs.features(images[n], 1000 * seed + zlib.crc32(n.encode()) % 997, batch=50)))
    s_id = scores[ID]
    values = lambda s: {m: [auroc(s_id[m], s[m]), fpr95(s_id[m], s[m])] for m in s_id}
    out = {"same": {n: values(scores[n]) for n in names if n != ID}}
    save(out, f"storage/same_{'' if times == 1 else f'x{times:g}_'}s{seed}.json")
    log({n: round(r["BELR"][0], 1) for n, r in out["same"].items()})


def example(seeds, device):
    """the test images of ImageNet-64 made as usual against the same images saved as JPEG first: AUROC of every score, ratio of the widths,
    and which training image is nearest (of the same class? with a width below 0.7 times the median?)"""
    images = np.load(f"{IMAGES}/{ID}.npy", mmap_mode="r")
    y = array(f"{ID}_y")[np.asarray(split("evaluation", KEY)[0][2])]
    train = CONFIG[KEY]["train"]
    folder = [p.split("/")[-2] for p in open(f"{data.NPY}/{train}_paths.txt").read().split("\n")[:-1]]
    classes = np.unique(folder, return_inverse=True)[1][kept(len(folder))]
    out = {"auroc": {}, "nearest training image": {}, "relative width": [], "relative measured width": [], "short training images": []}
    for seed in seeds:
        net, training = reader(KEY, device, seed=seed), stored("bank", seed, KEY, "bank")
        bank, width = Bank(training, device), torch.cat([training[a : a + 5000].width for a in range(0, len(training), 5000)]).numpy()
        width, order = np.exp(width - np.median(width)), bank.order.numpy()
        out["short training images"].append(float((width < 0.7).mean()))
        scores = {}
        for j, kind in enumerate(("usual", "jpeg")):
            r = read_images(net, images[:, j], batch=50, measure=True)
            s, by_position, by_rho, near = score(bank, r), [], [], []
            for a in range(0, len(r), 200):
                gap = bank.gap(r[a : a + 200])
                near.append(gap.min(1)[0].cpu())
                by_position.append(gap.argmin(1).cpu())
                by_rho.append(bank.distance(r[a : a + 200]).argmin(1).cpu())
            s["nearest position"] = -torch.cat(near).numpy()
            for name, i in (("position", order[torch.cat(by_position)]), ("BELR", order[torch.cat(by_rho)])):
                r = {"same class": float((classes[i] == y).mean()), "short": float((width[i] < 0.7).mean())}
                r["distinct"] = len(np.unique(i))
                out["nearest training image"].setdefault(f"{kind}, {name}", []).append(r)
            scores[kind] = s
        del net, bank, training
        torch.cuda.empty_cache()
        cfs = CFS(KEY, device)
        cfs.fit(cfs.features(take(train, kept(len(folder))), 1000003 * seed + zlib.crc32(b"bank")))
        for j, kind in enumerate(("usual", "jpeg")):
            z = cfs.features(images[:, j], 1000 * seed + zlib.crc32(kind.encode()) % 997, batch=50)
            scores[kind].update(cfs.score(z))
        del cfs
        for m in scores["usual"]:
            out["auroc"].setdefault(m, []).append(auroc(scores["usual"][m], scores["jpeg"][m]))
        out["relative width"].append(relative_width(scores["jpeg"]["width"], scores["usual"]["width"]))
        out["relative measured width"].append(relative_width(scores["jpeg"]["measured width"], scores["usual"]["measured width"]))
        if seed == seeds[0]:
            np.savez_compressed(
                f"{OUT}/storage/example_scores.npz", **{f"{k}|{m}": x for k, s in scores.items() for m, x in s.items()}
            )
        log(seed, {m: round(x[-1], 1) for m, x in out["auroc"].items()}, round(out["relative width"][-1], 3))
        save(out, "storage/example.json")


def files():
    """how strongly the files of the training images with a width below 0.7 times the median, and of the others, are compressed"""
    training = stored("bank", 0, KEY, "bank")
    width = torch.cat([training[a : a + 2500].width for a in range(0, len(training), 2500)]).numpy()
    short, indices = np.exp(width - np.median(width)) < 0.7, kept(len(width))
    paths, out = open(f"{data.NPY}/{CONFIG[KEY]['train']}_paths.txt").read().split("\n"), {}
    for name, chosen in (("short", short), ("others", ~short)):
        bits = []
        for i in indices[chosen]:
            with Image.open(paths[i]) as image:
                bits.append(8 * os.path.getsize(paths[i]) / (image.width * image.height))
        out[name] = {"images": len(bits), "bits per pixel": float(np.median(bits))}
    save(out, "storage/files.json")
    log(out)


def inside(device):
    """the two lengths of Proposition 1 for S16 and S8, four shuffles: from the image to its shuffled versions (width), and between two
    shuffled versions (floor); medians over 1,000 images, and the median of the ratio of their squares"""
    images, net, out = np.load(f"{IMAGES}/{ID}.npy", mmap_mode="r"), reader(KEY, device, kind=Versions), {}
    seeds = [net.seed, 1001, 1002, 1003]
    versions = [("image", None, None, None)]
    versions += [
        (f"{b} {s}", None, place, net.shuffled(s)) for b, place in (("S16", "into"), ("S8", "first")) for s in seeds
    ]
    groups = {"S16": range(1, 5), "S8": range(5, 9)}
    for j, kind in enumerate(("usual", "jpeg")):
        width2, floor2 = {b: [] for b in groups}, {b: [] for b in groups}
        for a in range(0, 1000, 20):
            v, _ = net.run(to_tensor(images[a : a + 20, j], device), versions)
            for b, g in groups.items():
                width2[b].append(torch.stack([(v[k] - v[0]).pow(2).sum(1) for k in g]).mean(0).cpu())
                floor2[b].append(torch.stack([(v[k] - v[m]).pow(2).sum(1) for k in g for m in g if k < m]).mean(0).cpu())
        out[kind] = {}
        for b in groups:
            w2, f2 = torch.cat(width2[b]).numpy(), torch.cat(floor2[b]).numpy()
            out[kind][b] = {
                "width": float(np.median(np.sqrt(w2))),
                "floor": float(np.median(np.sqrt(f2))),
                "ratio": float(np.median(w2 / f2)),
            }
    save(out, "storage/inside.json")
    log(out)


def cifar10(device):
    """1,000 photographs each of Places and SUN, shrunk to 32 x 32 from the distributed file and from a 256 x 256 JPEG of it, against 1,000
    in-distribution images of the evaluation split"""
    key = "edmc10"
    net, bank, out = reader(key, device), Bank(stored("bank", 0, key, "bank"), device), {}
    _, images, indices, _ = split("evaluation", key)[0]
    s_id = bank.score(read(net, images, indices[:1000]))
    draw = np.random.RandomState(20261224)
    for name in ("places_large", "sun"):
        paths = photographs(name)
        paths = [paths[i] for i in draw.choice(len(paths), 1000, replace=False)]
        for kind, change in (("usual", lambda x: x), ("jpeg", lambda x: as_jpeg(x.convert("RGB"), cropped=False))):
            x = np.stack([resize_cc(change(Image.open(p))) for p in paths])
            s = bank.score(read_images(net, x))
            out[f"{name}, {kind}"] = {
                **{m: auroc(s_id[m], s[m]) for m in s},
                "relative width": relative_width(s["width"], s_id["width"]),
            }
    save(out, "storage/cifar10.json")
    log({n: round(r["BELR"], 1) for n, r in out.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("prepare", "same", "example", "files", "inside", "cifar10"):
        p.add_argument(f"--{name}", action="store_true")
    p.add_argument("--seeds", default="0,1,2", help="noise seeds for --same and --example")
    p.add_argument("--times", type=float, default=1, help="times the noise of the rule")
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    if a.prepare:
        prepare()
    device, seeds = device_of(a.gpu), [int(s) for s in a.seeds.split(",")]
    for seed in seeds if a.same else ():
        same(seed, a.times, device)
    if a.example:
        example(seeds, device)
    if a.files:
        files()
    if a.inside:
        inside(device)
    if a.cifar10:
        cifar10(device)
