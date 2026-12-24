"""Other ways of breaking an image (Section 6.7 and two tables of the appendix).

    python experiments/breaks.py --model edmc10      -> breaks/<model>.json: {break: {'BRD' | 'width': [mean AUROC, mean FPR95],
                                                          'relative length': r}}
    python experiments/breaks.py --summary           the means over the five models, and the rank correlation of the AUROC with r

BRD with the width taken from one break alone; r = median length of the break over the training images / median distance of a training image
to its nearest training image, which needs no other images.  Development images, 10,000 training images, noise seed 0.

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


def order(n, seed, device):
    return torch.from_numpy(np.random.RandomState(seed).permutation(n)).to(device)


def in_patches(x, change, k=8):
    """change of the patches z [n, C, k k, pixels of a patch]"""
    n, C, H, W = x.shape
    c = H // k
    z = x.view(n, C, k, c, k, c).permute(0, 1, 2, 4, 3, 5).reshape(n, C, k * k, c * c)
    return change(z).reshape(n, C, k, k, c, c).permute(0, 1, 2, 4, 3, 5).reshape(n, C, H, W)


def versions_of(net):
    d = net.device
    half = lambda h: torch.roll(h, (h.shape[2] // 2, h.shape[3] // 2), (2, 3))
    transposed, mirrored, places = TRANSFORMS["transp"], TRANSFORMS["hflip"], net.shuffled(0)

    def noisy(h):
        scale = 0.5 * h.float().std((1, 2, 3), keepdim=True).to(h.dtype)
        return h + scale * shared_noise(h.shape[1:], 7, d).to(h.dtype)

    of_the_image = {
        "T": transposed,
        "R": lambda x: torch.rot90(x, 1, (2, 3)),
        "UD": TRANSFORMS["vflip"],
        "LR": mirrored,
        "HS": half,
        "PJ": lambda x: in_patches(x, lambda z: z[:, :, order(64, 0, d)]),
        "LO": lambda x: in_patches(x, lambda z: z[..., order(z.shape[-1], 1, d)]),
        "NEG": lambda x: -x,
        "C": lambda x: x[:, [1, 2, 0]] if x.shape[1] == 3 else x,
    }
    of_the_map = {
        "S16": ("into", places),
        "S8": ("first", places),
        "T8": ("first", transposed),
        "LR8": ("first", mirrored),
        "HS8": ("first", half),
        "CH8": ("first", lambda h: h[:, order(h.shape[1], 0, d)]),
        "NO8": ("first", noisy),
        "NEG8": ("first", lambda h: -h),
    }
    versions = [("image", None, None, None)] + [(n, f, None, None) for n, f in of_the_image.items()]
    return versions + [(n, None, place, f) for n, (place, f) in of_the_map.items()]


if a.model:
    device, key = device_of(a.gpu), a.model
    net = reader(key, device, kind=Versions)
    versions, batch = versions_of(net), {"in64": 12, "dpceleba": 25}.get(key, 50)
    names = [v[0] for v in versions[1:]]
    v, tau = read_versions(net, take(CONFIG[key]["train"], some_kept(key)), versions, batch=batch)
    log(key, "training images")
    bank = Bank(v, tau, device)
    near = [bank.l2(q).topk(2, 1, largest=False)[0][:, 1].sqrt() for q in v.split(200)]  # the image itself is the first
    nearest, scores = float(torch.cat(near).median()), {}
    for name, images, indices, transform in rows("development", key):
        q, t = read_versions(net, take(images, indices), versions, transform, batch=batch)
        s, t = {}, t.to(device).clamp_min(1e-6)
        for i in range(0, len(q), 200):
            l2 = bank.l2(q[i : i + 200])
            for j, b in enumerate(names):
                s.setdefault(f"BRD {b}", []).append(bank.nearest_first(bank.distance(l2, t[i : i + 200], [j])).cpu())
        scores[name] = {k: torch.cat(x).numpy() for k, x in s.items()}
        scores[name].update({f"width {b}": t[:, j].log().cpu().numpy() for j, b in enumerate(names)})
        log(name)
    result, out = summary(scores, ID_SET[key]), {}
    for j, b in enumerate(names):
        if b == "C" and net.net is not None and key == "fmnist":
            continue  # grey images
        out[b] = {k: result[f"{k} {b}"][:2] for k in ("BRD", "width")}
        out[b]["relative length"] = float(tau[:, j].median()) / nearest
    save(out, f"breaks/{key}.json")
    print({b: round(r["BRD"][0], 1) for b, r in out.items()})
if a.summary:
    r = {key: json.load(open(f"{OUT}/breaks/{key}.json")) for key in KEYS}
    mean = lambda b, k: float(
        np.mean([r[key][b][k][0] if k != "relative length" else r[key][b][k] for key in KEYS if b in r[key]])
    )
    for b in sorted(r[KEYS[0]], key=lambda b: -mean(b, "BRD")):
        each = "  ".join(f"{r[key][b]['BRD'][0]:5.1f}" if b in r[key] else "    -" for key in KEYS)
        print(
            f"{b:5s} BRD {mean(b, 'BRD'):5.1f}  width {mean(b, 'width'):5.1f}  relative length {mean(b, 'relative length'):.2f}   {each}"
        )
    of = lambda k: [mean(b, k) for b in KEEP_THE_VALUES]
    print(
        "rank correlation over the breaks that keep the values:",
        round(spearmanr(of("relative length"), of("BRD"))[0], 2),
    )
