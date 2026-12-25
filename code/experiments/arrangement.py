"""How the width of an image falls when its arrangement is taken away, and on which side the image then lies (Fig. 1b, Fig. 5, Section 5.2,
Appendix "振れ幅の中身").

    python experiments/arrangement.py --model edmc10          -> arrangement/<model>.npz: '<set>|<quantity>', one number per image
    python experiments/arrangement.py --summary               -> arrangement.json, from the five files

Development images.  Besides the natural sets, the in-distribution images are read with a growing share of their 8 x 8 patches in other
places ('dose <share>'), with patches of other sizes in other places ('patch <pixels>'), with less contrast ('contrast <factor>'; for
FashionMNIST also with the background left black: 'garment <factor>'), and with rows and columns exchanged ('transposed').

Quantities: T, UD, HS, S16, S8 (the measured widths of the whole position), for the two shuffles the two sides of Proposition 1, from four
shuffles of the same map, the width that follows from the position of the unbroken image, and the second term of the score:
    '<break> A'   mean squared distance of the shuffled versions from the image
    '<break> B'   mean squared distance of two shuffled versions from one another
    'predicted'   log width, from the function fitted to the training images of scripts/extract.py (bank, noise seed 0)
    'way'         log p(z | whole) - log p(z | transposed), with the same training images
"""

import argparse

from scipy.stats import spearmanr

from common import *

SHARES, SHUFFLES = (0.125, 0.25, 0.5, 0.75, 1.0), 4


def measure(key, device):
    net, batch, out = reader(key, device, kind=Versions), BATCH[key], {}
    bank = Bank(stored("bank", 0, key, "bank"), device)
    versions, group = net.of_the_paper(), {b: [1 + BREAKS.index(b)] for b in ("S16", "S8")}
    for name, place in (("S16", "into"), ("S8", "first")):
        for k in range(1, SHUFFLES):
            group[name].append(len(versions))
            versions.append((f"{name} {k}", None, place, net.shuffled(1000 + k)))

    def add(name, values):
        out.setdefault(name, []).append(values.float().cpu().numpy())

    def one(name, images, transform="none", change=None):
        for a in range(0, len(images), batch):
            x = TRANSFORMS[transform](to_tensor(images[a : a + batch], device))
            v, z = net.run(change(x) if change else x, versions)
            apart = lambda i, j: (v[i] - v[j]).pow(2).sum(1)
            for j, b in enumerate(BREAKS, start=1):
                add(f"{name}|{b}", apart(j, 0).sqrt())
            for b, g in group.items():
                add(f"{name}|{b} A", torch.stack([apart(j, 0) for j in g]).mean(0))
                add(f"{name}|{b} B", torch.stack([apart(i, j) for i in g for j in g if i < j]).mean(0))
            image = Reading(v[0], z[0], net.columns)
            add(f"{name}|way", bank.which_way(image))
            add(f"{name}|predicted", bank.effect.whole(image))
        log(key, name, len(images))

    sets = rows("development", key, 1000)
    for name, images, indices, transform in sets:
        one(name, take(images, indices), transform)
    x_id, side = take(sets[0][1], sets[0][2]), 64 if key == "in64" else 32
    one("transposed", x_id, "transp")
    for share in SHARES:
        one(f"dose {share}", x_id, change=lambda x: jigsaw(x, side // 8, share=share))
    for patch in [c for c in (1, 2, 4, 8, 16, 32) if c < side]:
        one(f"patch {patch}", x_id, change=lambda x: jigsaw(x, patch))
    for c in (0.25, 0.5, 0.75):
        mean = lambda x: x.mean((1, 2, 3), keepdim=True)
        one(f"contrast {c}", x_id, change=lambda x: mean(x) + c * (x - mean(x)))
        if key == "fmnist":
            one(f"garment {c}", x_id, change=lambda x: -1 + c * (x + 1))
    os.makedirs(f"{OUT}/arrangement", exist_ok=True)
    np.savez(f"{OUT}/arrangement/{key}.npz", **{k: np.concatenate(v) for k, v in out.items()})


def summarize(z, id_set):
    """medians over the images of a set; the unit of all lengths is that of the in-distribution images

    dose, ood          width (S8, from the four shuffles), with a share of the patches in other places, and of the out-of-distribution sets
    patch, contrast    the same for patches of other sizes in other places, and with less contrast
    equal              the share of the patches at which the in-distribution images have the width of that set
    floor, ood_floor   length of the chance part (Prop. 1): distance of two shuffled versions from one another (S8)
    ratio, ratio16     squared width over squared chance part (S8, S16); 1 where the arrangement means nothing
    way                the second term of the score, of all sets
    predicted          the width that follows from the position, of all sets
    agreement          rank correlation of the predicted with the measured width (geometric mean over the breaks) inside every set
    """
    sets = list(dict.fromkeys(k.split("|")[0] for k in z.files))
    ours = ("dose", "patch", "contrast", "garment", "bank", "transposed")
    ood = [s for s in sets if s != id_set and not s.startswith(ours)]
    length = lambda s, part: float(np.median(np.sqrt(z[f"{s}|S8 {part}"])))
    ratio = lambda s, b: float(np.median(z[f"{s}|{b} A"] / z[f"{s}|{b} B"]))
    all_moved = [id_set, *ood, "dose 1.0"]
    doses = {"0.0": id_set, **{s.split()[1]: s for s in sets if s.startswith("dose")}}
    dose = {share: length(s, "A") / length(id_set, "A") for share, s in doses.items()}
    shares, widths = [float(s) for s in dose], list(dose.values())
    of_ood = {s: length(s, "A") / length(id_set, "A") for s in ood}
    equal = {
        s: float(np.interp(-w, [-x for x in widths], shares)) if w > min(widths) else 1.0 for s, w in of_ood.items()
    }
    return dict(
        dose=dose,
        ood=of_ood,
        equal=equal,
        floor={s: length(s, "B") / length(id_set, "A") for s in doses.values()},
        ood_floor={s: length(s, "B") / length(id_set, "A") for s in ood},
        ratio={s: ratio(s, "S8") for s in all_moved},
        ratio16={s: ratio(s, "S16") for s in all_moved},
        patch={s: length(s, "A") / length(id_set, "A") for s in sets if s.startswith("patch")},
        contrast={s: length(s, "A") / length(id_set, "A") for s in sets if s.startswith(("contrast", "garment"))},
        way={s: float(np.median(z[f"{s}|way"])) for s in sets},
        predicted={s: float(np.exp(np.median(z[f"{s}|predicted"]) - np.median(z[f"{id_set}|predicted"]))) for s in sets},
        agreement={s: float(spearmanr(z[f"{s}|predicted"], sum(np.log(z[f"{s}|{b}"]) for b in BREAKS))[0]) for s in sets},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=KEYS)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.model:
        measure(a.model, device_of(a.gpu))
    if a.summary:
        save({k: summarize(np.load(f"{OUT}/arrangement/{k}.npz"), ID_SET[k]) for k in KEYS}, "arrangement.json")
