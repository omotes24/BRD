"""Prints the tables of the paper from the result files of this folder.

    python results/tables.py              all tables
    python results/tables.py main rulers  some of them: main pairs rulers other_models contamination shared sources exchanged shuffled
                                          matched storage choices train_images breaks processed unused noise stage

AUROC in %, FPR95 in %.  The numbers in brackets are those of the tables of the paper.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["edmc10", "l6svhn", "dpceleba", "in64", "fmnist"]
HEAD = ["CIFAR-10", "SVHN", "CelebA", "ImageNet-64", "FashionMNIST"]
FOUR = ["in64_ninco", "in64_inaturalist", "in64_textures", "in64_openimage_o"]


def load(name):
    with open(f"{HERE}/{name}.json") as f:
        return json.load(f)


def mean(values):
    return float(np.mean(list(values)))


def natural(name):
    return "__" not in name and "synth" not in name


def show(title, head, rows, digits=1):
    print(f"\n{title}")
    text = [[""] + head] + [[n] + [f"{x:.{digits}f}" if isinstance(x, float) else str(x) for x in v] for n, *v in rows]
    widths = [max(len(r[i]) for r in text if i < len(r)) for i in range(max(map(len, text)))]
    for r in text:
        print("  " + r[0].ljust(widths[0]) + "".join("  " + x.rjust(w) for x, w in zip(r[1:], widths[1:])))


def main():
    m, c, t = load("main"), load("comparison_500"), load("time_per_image")
    row = lambda n, v: [n, *v["auroc_per_id"].values(), v["auroc"], v["upside_down"], v["fpr95"]]
    head = HEAD + ["mean", "upside down", "FPR95"]
    show(
        "Comparison with prior detectors (2), 2,000 images per set",
        head,
        [row(n, m[n]) for n in ("CFS", "CFS-kNN", "BRD")],
    )
    names = ("NLL", "IC (PNG)", "IC (JPEG2000)", "TT", "MSMA-type", "DiffPath", "GEPC", "EigenScore", "BRD")
    show("The same (2), 500 images per set", head, [row(n, c[n]) for n in names])
    b = m["BRD"]
    print(f"\n  BRD {b['auroc']:.1f}, 95 % interval {b['interval'][0]:.2f} to {b['interval'][1]:.2f};", end=" ")
    d = m["CFS-kNN"]["BRD_minus_this"]
    print(f"BRD - CFS-kNN {d[0]:.1f} [{d[1]:.1f}, {d[2]:.1f}];", end=" ")
    print(f"{mean(t[k]['BRD']['smallest'] for k in KEYS):.2f} ms per image on a {t['GPU']}")


def pairs():
    m = load("main")
    for key, name in zip(KEYS, HEAD):
        rows = [
            [s, *[x for d in ("CFS", "CFS-kNN", "position", "width", "BRD") for x in m[d]["pairs"][key][s]]]
            for s in m["BRD"]["pairs"][key]
            if "hflip" not in s
        ]
        head = [x for d in ("CFS", "CFS-kNN", "position", "width", "BRD") for x in (d, "FPR95")]
        show(f"Every pair (A19), in-distribution {name}", head, rows)


def rulers():
    r, out = load("rulers"), []
    for n in r:
        a, f = ([mean(v[i] for v in r[n][k].values()) for k in KEYS] for i in (0, 1))
        out.append([n, *a, mean(a), mean(f)])
    show("The same positions with other rulers (1)", HEAD + ["mean", "FPR95"], out)


def other_models():
    r, out, head = load("other_models"), [], ["CFS", "CFS-kNN", "position", "width", "BRD"]
    groups = {"adm_imagenet, SSB-hard enlarged": ("near", "far"), "edm2_512": ("near", "far"), "dit": ("near", "far")}
    lists = {n: v for n, v in r.items() if "fewer" not in n}
    for kind in ("flow", "vae"):
        four = [v for n, v in lists.items() if n.startswith(kind)]
        lists[f"{kind}, mean of four"] = {
            d: {"mean": np.mean([v[d]["mean"] for v in four], 0).tolist()} for d in four[0]
        }
    for n, v in lists.items():
        v = {**v, "CFS": v.get("CFS", v.get("likelihood bound"))}  # VAE: the likelihood bound in the column of CFS
        for g in groups.get(n, ("mean",)):
            a = [v[d][g] if v.get(d) else ["-", "-"] for d in head]
            out.append([f"{n}, {g}" if g != "mean" else n, *[x[0] for x in a], a[0][1], a[1][1], a[4][1]])
    show("Other generative models (3, A9); VAE: CFS = likelihood bound", head + ["FPR95 CFS", "CFS-kNN", "BRD"], out)
    out = []
    for n, v in r.items():
        if "fewer" in n:
            for g in ("near", "far") if "near" in v["1"]["BRD"] else ("mean",):
                out.append(
                    [f"{n.split(',')[0]}, {g}", *[v[m][d][g][0] for m in ("1", "16") for d in ("position", "BRD")]]
                )
    show("With 16 times the noise of the rule (A10)", ["position", "BRD", "position x16", "BRD x16"], out)


def contamination():
    r, out = load("contamination"), []
    for d in ("position", "CFS-kNN", "of the input", "of the training image", "BRD"):
        at = lambda share, case: mean(mean(v[d] for v in r[k][share][case].values()) for k in KEYS)
        out.append([d, at("0.05", "clean"), at("0.05", "mixed"), at("0.1", "mixed")])
    show("Out-of-distribution images among the training images that are kept (4)", ["0 %", "5 %", "10 %"], out)


def shared():
    r = load("shared_benchmark")
    out = [[f"{m}, {d}", v["mean"], v["without textures"]] for m in r for d, v in r[m].items()]
    show("One model for three in-distribution data sets (A2)", ["mean of 12", "without Textures"], out)


def sources():
    r = load("noise_x16")["other_sources"]["in64"]
    out = [[n, f"{r['relative width'][n]:.2f}", v[0]] for n, v in sorted(r["BRD"].items(), key=lambda x: x[1][0])]
    show(
        "ImageNet-64 model, images from other sources, 16 times the noise (A3)", ["relative width", "AUROC of BRD"], out
    )


def exchanged():
    r, out = load("image_statistics")["exchanged"], []
    for k in KEYS[:3]:
        out.append(
            [
                k,
                *[
                    f"{r[k][s][0]:.2f} ({r[k][s][1]:.1f})" if s in r[k] else "1.00"
                    for s in ("cifar10_test", "svhn_test", "celeba_test")
                ],
            ]
        )
    show(
        "The same images in three models: relative width (AUROC of the width) (A4)", ["CIFAR-10", "SVHN", "CelebA"], out
    )


def shuffled():
    r, out = load("shuffle_all"), []
    for d in ("width S8", "width"):
        for grid, case in (("8", "natural"), ("8", "shuffled"), ("16", "shuffled")):
            a = [r[k][grid][case][d][0] for k in KEYS]
            out.append([f"{d}, {case}" + (f", {grid} x {grid} patches" if case == "shuffled" else ""), *a, mean(a)])
    show("All images with shuffled patches (A5)", HEAD + ["mean"], out)


def matched():
    r, out = load("image_statistics")["matched"], []
    for s in ("none", "contrast", "png", "variation", "high frequencies"):
        a = [mean(v[s][2] for v in r[k].values() if v[s][2] is not None) for k in KEYS]
        out.append([s, *a, mean(a)])
    show("BRD after matching a statistic of the images (A6)", HEAD + ["mean"], out)


def storage():
    m, n, s = load("main"), load("noise_x16")["evaluation"]["in64"], load("storage")
    again = lambda f, x, d: mean(s[f][i]["same"][x][d][0] for i in "012")
    names = ["in64_ssb_hard", "in64_places365", "in64_celeba_test"] + FOUR
    row = lambda x: [m[d]["pairs"]["in64"][x][0] for d in ("CFS", "CFS-kNN", "position", "BRD")] + [n["BRD"][x][0]]
    row2 = lambda x: [again("same", x, d) for d in ("CFS", "CFS-kNN", "position", "BRD")] + [
        again("same_x16", x, "BRD")
    ]
    out = [[x, *row(x), *row2(x)] for x in names]
    average = lambda some, title: [title, *np.mean([r[1:] for r in out if r[0] in some], 0).tolist()]
    out += [average(FOUR, "the four sets without traces"), average(names, "all seven")]
    head = ["CFS", "CFS-kNN", "position", "BRD", "BRD x16"]
    show("ImageNet-64: distributed files | all images stored as the same JPEG (A7)", head + head, out)


def choices():
    r = load("choices")
    out = [
        [f"{c}: {a}", mean(r[k][c][a][0] for k in KEYS), mean(r[k][c][a][1] for k in KEYS)]
        for c in r[KEYS[0]]
        for a in r[KEYS[0]][c]
    ]
    best = max((x for x in out if x[0].startswith("exponents")), key=lambda x: x[1])
    show(
        "The choices of BRD, replaced one at a time (A11)",
        ["AUROC", "FPR95"],
        [x for x in out if "exponents" not in x[0]],
    )
    print(
        f"\n  two free exponents of the widths, best of {sum('exponents' in x[0] for x in out)}: {best[0]}: {best[1]:.1f}"
    )


def train_images():
    r = load("train_images")
    out = [
        [n, *[v[k][0] for k in KEYS], mean(v[k][0] for k in KEYS), mean(v[k][1] for k in KEYS)] for n, v in r.items()
    ]
    show("Number of training images (A12)", HEAD + ["mean", "FPR95"], out)


def breaks():
    r, out = load("breaks"), []
    for b in r[KEYS[0]]:
        a = [r[k][b]["BRD"][0] if b in r[k] else "-" for k in KEYS]
        out.append([b, *a, mean(x for x in a if x != "-"), mean(r[k][b]["relative length"] for k in KEYS if b in r[k])])
    show("One break alone (A13)", HEAD + ["mean", "relative length"], out)


def processed():
    r, m, head = load("processed"), load("main"), ["CFS-kNN", "position", "BRD"]
    kinds = dict.fromkeys(n.split(", ")[1] for n in r if n.startswith("CIFAR-10-C"))
    of = lambda c: [mean(v[d] for n, v in r.items() if n.startswith(f"CIFAR-10-C, {c}, ")) for d in head]
    out = [[c, *of(c)] for c in kinds]
    out += [["mean of the 15", *np.mean([x[1:] for x in out], 0).tolist()]]
    out += [[n, *[r[n][d] for d in head]] for n in ("CIFAR-10.1", "stl10_test")]
    out += [["cifar100_test", *[m[d]["pairs"]["edmc10"]["cifar100_test"][0] for d in head]]]
    show("Processed images of CIFAR-10 and images from other sources (A14)", head, out)


def unused():
    r, head = load("unused_sets"), ["CFS", "CFS-kNN", "position", "BRD"]
    out = [
        [f"{k}, {s}", *[x for d in head for x in r[d]["pairs"][k][s]]] for k in KEYS[:4] for s in r["BRD"]["pairs"][k]
    ]
    out += [["mean", *[x for d in head for x in (r[d]["auroc"], r[d]["fpr95"])]]]
    show("Sets that were not used while the method was made (A15)", [x for d in head for x in (d, "FPR95")], out)


def noise():
    r, out = load("settings")["noise_level"], []
    for m in r[KEYS[0]]:
        a, f = ([r[k][m]["BRD"][i] for k in KEYS] for i in (0, 1))
        out.append([f"{m} x", *a, mean(a), mean(f)])
    show("The noise level, development images (A16)", HEAD + ["mean", "FPR95"], out)
    r, m, out = load("noise_x16")["evaluation"], load("main"), []
    for d in ("BRD", "position"):
        out.append([f"{d}, rule", *m[d]["auroc_per_id"].values(), m[d]["auroc"], m[d]["fpr95"]])
    for d in ("BRD", "position"):
        a, f = ([mean(v[i] for v in r[k][d].values()) for k in KEYS] for i in (0, 1))
        out.append([f"{d}, 16 x", *a, mean(a), mean(f)])
    show("16 times the noise, evaluation images (A17)", HEAD + ["mean", "FPR95"], out)


def stage():
    r = load("settings")["stage"]
    out = [[f"{s} x {s}", *[r[k][s]["BRD"][0] if s in r[k] else "-" for k in KEYS]] for s in ("4", "8", "16", "32")]
    show("The stage that is read and shuffled (A18)", HEAD, out)


TABLES = [main, pairs, rulers, other_models, contamination, shared, sources, exchanged, shuffled, matched, storage]
TABLES += [choices, train_images, breaks, processed, unused, noise, stage]
if __name__ == "__main__":
    wanted = sys.argv[1:] or [f.__name__ for f in TABLES]
    for f in TABLES:
        if f.__name__ in wanted:
            f()
