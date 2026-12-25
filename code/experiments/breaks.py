"""Other ways of breaking an image (Section 6.2 and a table of the appendix).

    python experiments/breaks.py --model edmc10      -> breaks/<model>.json: {break: {'far' | 'way' | 'BELR' | 'width': [mean AUROC, mean FPR95],
                                                          'relative length': r}}
    python experiments/breaks.py --summary           the means over the five models, and the rank correlation of 'far' with r

Each break alone: the distance with its widths ('far'), the log ratio of the strengths of the training images and of those of their broken
versions ('way'), the sum of both ('BELR'), and the width ('width').  As in BELR, only the training images are broken; a random order is a new
one for every image.  r = median measured width over the training images / median distance of a training image to its nearest training image,
which needs no other images.  A part of the position that a break does not move (the encoder of l6svhn, whose stage has one block there,
under the changes of the first map) is left out.  Development images, 10,000 training images, noise seed 0.

changes of the image                                      changes of the first map of the 8 x 8 stage (S16: of the map that enters it)
    T    rows and columns exchanged                           S16, S8   places shuffled
    R    turned by 90 degrees                                 T8        rows and columns exchanged
    UD   upside down                                          LR8       mirrored
    LR   mirrored                                             HS8       shifted by half its size
    HS   shifted by half its size                             CH8       channels shuffled
    PJ   the 8 x 8 patches shuffled                           NO8       noise added, half the standard deviation of the map
    LO   the pixels inside each of the 8 x 8 patches shuffled NEG8      sign changed
    C    colour channels exchanged
    NEG  brightness inverted
"""

import argparse

from scipy.stats import spearmanr

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", choices=KEYS)
p.add_argument("--summary", action="store_true")
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()

KEEP_THE_VALUES = ["T", "R", "UD", "LR", "HS", "PJ", "S16", "S8", "T8", "LR8", "HS8"]


def in_patches(x, change, k=8):
    """change of the patches z [n, C, k k, pixels of a patch]"""
    n, C, H, W = x.shape
    c = H // k
    z = x.view(n, C, k, c, k, c).permute(0, 1, 2, 4, 3, 5).reshape(n, C, k * k, c * c)
    return change(z).reshape(n, C, k, k, c, c).permute(0, 1, 2, 4, 3, 5).reshape(n, C, H, W)


def versions_of(net):
    d, draw = net.device, np.random.RandomState(0)
    half = lambda h: torch.roll(h, (h.shape[2] // 2, h.shape[3] // 2), (2, 3))
    transposed, mirrored, places = TRANSFORMS["transp"], TRANSFORMS["hflip"], net.shuffled(None)

    def mixed(z, dim):
        """another order along dim, a new one for every image"""
        shape = [len(z)] + [1] * (z.ndim - 1)
        shape[dim] = z.shape[dim]
        order = torch.from_numpy(draw.rand(len(z), z.shape[dim]).argsort(1)).to(d).view(shape)
        return z.gather(dim, order.expand(z.shape))

    def noisy(h):
        scale = 0.5 * h.float().std((1, 2, 3), keepdim=True).to(h.dtype)
        return h + scale * shared_noise(h.shape[1:], 7, d).to(h.dtype)

    of_the_image = {
        "T": transposed,
        "R": lambda x: torch.rot90(x, 1, (2, 3)),
        "UD": TRANSFORMS["vflip"],
        "LR": mirrored,
        "HS": half,
        "PJ": lambda x: in_patches(x, lambda z: mixed(z, 2)),
        "LO": lambda x: in_patches(x, lambda z: mixed(z, 3)),
        "NEG": lambda x: -x,
        "C": lambda x: x[:, [1, 2, 0]] if x.shape[1] == 3 else x,
    }
    of_the_map = {
        "S16": ("into", places),
        "S8": ("first", places),
        "T8": ("first", transposed),
        "LR8": ("first", mirrored),
        "HS8": ("first", half),
        "CH8": ("first", lambda h: mixed(h, 1)),
        "NO8": ("first", noisy),
        "NEG8": ("first", lambda h: -h),
    }
    versions = [("image", None, None, None)] + [(n, f, None, None) for n, f in of_the_image.items()]
    return versions + [(n, None, place, f) for n, (place, f) in of_the_map.items()]


def of_parts(r, chosen):
    """the reading with some of the parts of the position"""
    if all(chosen):
        return r
    columns = torch.cat([torch.full((n,), c) for n, c in zip(r.columns, chosen)])
    broken = None if r.broken is None else r.broken[:, :, columns]
    return Reading(r.v[:, columns], r.z, [n for n, c in zip(r.columns, chosen) if c], broken=broken, z_T=r.z_T)


def features_of(net, images, versions, transform="none", batch=50):
    """positions [n, versions, D] and strengths [n, versions, blocks]"""
    v, z = [], []
    for i in range(0, len(images), batch):
        p, s = net.run(TRANSFORMS[transform](to_tensor(images[i : i + batch], net.device)), versions)
        v.append(p.transpose(0, 1).half().cpu())
        z.append(s.transpose(0, 1).cpu())
    return torch.cat(v), torch.cat(z)


if a.model:
    device, key = device_of(a.gpu), a.model
    net = reader(key, device, kind=Versions)
    versions, batch = versions_of(net), {"in64": 12, "dpceleba": 25}.get(key, 50)
    names = [v[0] for v in versions[1:]]
    v, z = features_of(net, take(CONFIG[key]["train"], some_kept(key)), versions, batch=batch)
    log(key, "training images")
    of_sets = {n: features_of(net, take(x, i), versions[:1], t, 200) for n, x, i, t in rows("development", key)}
    of_sets = {n: Reading(p[:, 0], s[:, 0], net.columns) for n, (p, s) in of_sets.items()}
    log(key, "development images")
    out, nearest = {}, None
    for j, b in enumerate(names, start=1):
        if b == "C" and key == "fmnist":
            continue  # grey images
        training = Reading(v[:, 0], z[:, 0], net.columns, broken=v[:, j : j + 1], z_T=z[:, j])
        chosen = [bool(x) for x in training[:1000].measured()[:, 0].median(0)[0] > 1e-3]
        training = of_parts(training, chosen)
        bank = Bank(training, device)
        if nearest is None:
            near = [bank.gap(training[i : i + 200]).topk(2, 1, largest=False)[0][:, 1] for i in range(0, len(training), 200)]
            nearest = float(torch.cat(near).median())  # the image itself is the first
        r = summary({n: bank.score(of_parts(q, chosen)) for n, q in of_sets.items()}, ID_SET[key])
        out[b] = {k: r[k][:2] for k in ("far", "way", "BELR", "width")}
        out[b]["relative length"] = float(training.width.exp().median()) / nearest
        out[b]["unexplained"] = bank.effect.unexplained[0]
        log(b, {k: round(x[0], 1) for k, x in out[b].items() if isinstance(x, list)}, round(out[b]["unexplained"], 3))
        save(out, f"breaks/{key}.json")
if a.summary:
    r = {key: json.load(open(f"{OUT}/breaks/{key}.json")) for key in KEYS}
    of = lambda x: x[0] if isinstance(x, list) else x
    mean = lambda b, k: float(np.mean([of(r[key][b][k]) for key in KEYS if b in r[key]]))
    for b in sorted(r[KEYS[0]], key=lambda b: -mean(b, "far")):
        print(f"{b:5s}", "  ".join(f"{k} {mean(b, k):5.2f}" for k in ("far", "way", "BELR", "width", "relative length")))
    each = [[mean(b, k) for b in KEEP_THE_VALUES] for k in ("relative length", "far")]
    print("rank correlation over the breaks that keep the values:", round(spearmanr(*each)[0], 2))
