"""Prints the tables of the paper from the result files of this folder.

    python results/tables.py              all tables
    python results/tables.py main rulers  some of them: main times pairs rulers strength other_models times16 contamination shared sources
                                          exchanged shuffled matched storage choices train_images breaks processed unused noise stage
                                          width_from_position

AUROC in %, FPR95 in %.  The numbers in brackets are those of the tables of the paper.  'far' and 'way' are the two terms of BELR: the
distance to the training images alone, and the log ratio of the strengths alone.  'measured': BELR with widths that are measured by breaking
the images that are judged as well.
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
    own = ("position", "width", "far", "way", "measured")
    show("Comparison with prior detectors (2) and the parts of BELR, 2,000 images per set", head, [row(n, m[n]) for n in ("CFS", "CFS-kNN", *own, "BELR")])
    names = ("NLL", "IC (PNG)", "IC (JPEG2000)", "TT", "MSMA-type", "DiffPath", "GEPC", "EigenScore", "BELR")
    show("The same (2), 500 images per set", head, [row(n, c[n]) for n in names])
    b = m["BELR"]
    print(f"\n  BELR {b['auroc']:.2f}, 95 % interval {b['interval'][0]:.2f} to {b['interval'][1]:.2f};", end=" ")
    d = m["CFS-kNN"]["BELR_minus_this"]
    print(f"BELR - CFS-kNN {d[0]:.1f} [{d[1]:.1f}, {d[2]:.1f}]")
    ms = lambda d: mean(t[k][d]["smallest"] for k in KEYS)
    print("  ms per image on a", t["GPU"] + ":", ", ".join(f"{d} {ms(d):.2f}" for d in t[KEYS[0]]))


def times():
    t = load("time_per_image")
    out = [[d, *[t[k][d]["smallest"] for k in KEYS], mean(t[k][d]["smallest"] for k in KEYS)] for d in t[KEYS[0]]]
    show(f"Milliseconds per image on a {t['GPU']} (2, A2)", HEAD + ["mean"], out, 3)


def width_from_position():
    r, out = load("width_from_position"), []
    for k, name in zip(KEYS, HEAD):
        first = next(iter(r[k]["agreement"]))
        others = [n for n in r[k]["agreement"] if n != first]
        middle = lambda i: float(np.median([r[k]["relative"][n][i] for n in others]))
        row = [mean(r[k]["unexplained"]), r[k]["agreement"][first], float(np.median([r[k]["agreement"][n] for n in others]))]
        out.append([name, *row, middle(0), middle(1)])
    head = ["share left", "agreement ID", "agreement OOD", "OOD, measured", "OOD, from the position"]
    show("The width from the position (appendix on Eq. 6): share of the squared displacement that is left, rank correlation, width", head, out, 2)


def pairs():
    m, names = load("main"), ("CFS", "CFS-kNN", "position", "far", "way", "BELR")
    for key, name in zip(KEYS, HEAD):
        rows = [[s, *[x for d in names for x in m[d]["pairs"][key][s]]] for s in m["BELR"]["pairs"][key]]
        show(f"Every pair (A21), in-distribution {name}", [x for d in names for x in (d, "FPR95")], rows)


def rulers():
    r, out = load("rulers"), []
    of = lambda n: [mean(v[0] for v in r[n][k].values()) for k in KEYS]
    for n in r:
        if not n.endswith(", way"):
            out.append([n, *of(n), mean(of(n)), mean(of(f"{n}, way")) if f"{n}, way" in r else "-"])
    show("The same positions with other rulers (1)", HEAD + ["mean", "+ way"], out)


def strength():
    r, out = load("strength"), []
    percent = lambda x: 100 * (np.exp(x) - 1)
    for k, name in zip(KEYS, HEAD):
        last, c = [percent(v[-1]) for v in r[k]["sets"].values()], r[k]["cosine"]
        out.append([name, float(percent(r[k]["transposed"][0])), float(percent(r[k]["transposed"][-1])), min(last), max(last)])
        out[-1] += [f"{x:.2f}" for x in (mean(c[s] for s in r[k]["sets"]), c["contrast"], c["patches"])]
    head = ["transposed, first", "transposed, last", "OOD, last, from", "to", "cosine, OOD", "half contrast", "patches moved"]
    show("Strength of the first and the last block (Fig. 7): change in %", head, out)


def groups(name):
    if name.startswith("adm_imagenet"):
        return {"four sets": ("ninco", "inaturalist", "textures", "openimage_o"), "far": ("inaturalist", "textures", "openimage_o")}
    if name.startswith(("edm2_512", "dit")):
        return {"near": ("ssb_hard", "ninco"), "far": ("inaturalist", "textures", "openimage_o")}
    return {"mean": None}


def model_value(r, detector, sets, i=0):
    if detector not in r:
        return "-"
    return mean(v[i] for s, v in r[detector]["pairs"].items() if sets is None or s in sets)


def other_models():
    r, out, head = load("other_models"), [], ["CFS", "CFS-kNN", "position", "far", "way", "BELR"]
    for n in r:
        if n == "adm_imagenet, 16 times the noise" or "times" not in n:
            v = {**r[n], "CFS": r[n].get("CFS", r[n].get("likelihood bound"))}  # VAE: the likelihood bound in the column of CFS
            v = {d: x for d, x in v.items() if x}
            for g, sets in groups(n).items():
                out.append([f"{n}, {g}", *[model_value(v, d, sets) for d in head], *[model_value(v, d, sets, 1) for d in ("CFS", "CFS-kNN", "BELR")]])
    show("Other generative models (3, A11); VAE: CFS = likelihood bound", head + ["FPR95 CFS", "CFS-kNN", "BELR"], out)


def times16():
    r, out = load("other_models"), []
    for n in r:
        more = f"{n}, 16 times the noise"
        if more in r:
            for g, sets in groups(n).items():
                out.append([f"{n}, {g}", *[model_value(r[m], d, sets) for m in (n, more) for d in ("position", "BELR")]])
    show("With 16 times the noise of the rule (A12)", ["position", "BELR", "position x16", "BELR x16"], out)


def contamination():
    r, out = load("contamination"), []
    for d in ("CFS-kNN", "position", "of the input", "of the training image", "far", "way", "BELR"):
        at = lambda share, case: mean(mean(v[d] for v in r[k][share][case].values()) for k in KEYS)
        out.append([d, at("0.05", "clean"), at("0.05", "mixed"), at("0.1", "mixed")])
    show("Out-of-distribution images among the training images that are kept (A9)", ["0 %", "5 %", "10 %"], out)


def shared():
    r = load("shared_benchmark")
    out = [[f"{m}, {d}", v["mean"], v["without textures"]] for m in r for d, v in r[m].items()]
    show("One model for three in-distribution data sets (A3)", ["mean of 12", "without Textures"], out)


def sources():
    r = load("noise_x16")["other_sources"]["in64"]
    out = [[n, f"{r['relative width'][n]:.2f}", v[0]] for n, v in sorted(r["BELR"].items(), key=lambda x: x[1][0])]
    show(
        "ImageNet-64 model, images from other sources, 16 times the noise (A4)", ["relative width", "AUROC of BELR"], out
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
        "The same images in three models: relative width (AUROC of the width) (A5)", ["CIFAR-10", "SVHN", "CelebA"], out
    )


def shuffled():
    r, out = load("shuffle_all"), []
    for d in ("width S8", "measured width", "way"):
        for grid, case in (("8", "natural"), ("8", "shuffled"), ("16", "shuffled")):
            a = [r[k][grid][case][d][0] for k in KEYS]
            out.append([f"{d}, {case}" + (f", {grid} x {grid} patches" if case == "shuffled" else ""), *a, mean(a)])
    show("All images with shuffled patches (A6)", HEAD + ["mean"], out)


def matched():
    r, out = load("image_statistics")["matched"], []
    for s in ("none", "contrast", "png", "variation", "high frequencies"):
        a = [mean(v[s][2] for v in r[k].values() if v[s][2] is not None) for k in KEYS]
        out.append([s, *a, mean(a)])
    show("BELR after matching a statistic of the images (A7)", HEAD + ["mean"], out)


def storage():
    m, n, s = load("main"), load("noise_x16")["evaluation"]["in64"], load("storage")
    again = lambda f, x, d: mean(s[f][i]["same"][x][d][0] for i in "012")
    names = ["in64_ssb_hard", "in64_places365", "in64_celeba_test"] + FOUR
    row = lambda x: [m[d]["pairs"]["in64"][x][0] for d in ("CFS", "CFS-kNN", "position", "BELR")] + [n["BELR"][x][0]]
    row2 = lambda x: [again("same", x, d) for d in ("CFS", "CFS-kNN", "position", "BELR")] + [
        again("same_x16", x, "BELR")
    ]
    out = [[x, *row(x), *row2(x)] for x in names]
    average = lambda some, title: [title, *np.mean([r[1:] for r in out if r[0] in some], 0).tolist()]
    out += [average(FOUR, "the four sets without traces"), average(names, "all seven")]
    head = ["CFS", "CFS-kNN", "position", "BELR", "BELR x16"]
    show("ImageNet-64: distributed files | all images stored as the same JPEG (A8)", head + head, out)


def choices():
    r = load("choices")
    out = [[f"{c}: {a}", *[mean(r[k][c][a][i] for k in KEYS) for i in (0, 1)]] for c in r[KEYS[0]] for a in r[KEYS[0]][c]]
    show("The choices of BELR, replaced one at a time (A13)", ["AUROC", "FPR95"], out, 2)


def train_images():
    r, out = load("train_images"), []
    for n in ("50", "100", "500", "1000", "5000", "10000", "all"):
        v = [r[k][n if n in r[k] else max(r[k], key=int)]["BELR"] for k in KEYS]
        out.append([n, *[x[0] for x in v], mean(x[0] for x in v), mean(x[1] for x in v)])
    show("Number of training images (A14)", HEAD + ["mean", "FPR95"], out)


def breaks():
    r, out = load("breaks"), []
    for b in r[KEYS[0]]:
        there = [k for k in KEYS if b in r[k]]
        far = [r[k][b]["far"][0] if b in r[k] else "-" for k in KEYS]
        of = lambda q: mean(r[k][b][q] if q == "relative length" else r[k][b][q][0] for k in there)
        out.append([b, *far, of("far"), of("way"), of("BELR"), f"{of('relative length'):.2f}"])
    show("One break alone (A15): the distance, the way, both", HEAD + ["far", "way", "both", "relative length"], out)


def processed():
    r, m, head = load("processed"), load("main"), ["CFS-kNN", "position", "BELR"]
    kinds = dict.fromkeys(n.split(", ")[1] for n in r if n.startswith("CIFAR-10-C"))
    of = lambda c: [mean(v[d] for n, v in r.items() if n.startswith(f"CIFAR-10-C, {c}, ")) for d in head]
    out = [[c, *of(c)] for c in kinds]
    out += [["mean of the 15", *np.mean([x[1:] for x in out], 0).tolist()]]
    out += [[n, *[r[n][d] for d in head]] for n in ("CIFAR-10.1", "stl10_test")]
    out += [["cifar100_test", *[m[d]["pairs"]["edmc10"]["cifar100_test"][0] for d in head]]]
    show("Processed images of CIFAR-10 and images from other sources (A16)", head, out)


def unused():
    r, head = load("unused_sets"), ["CFS", "CFS-kNN", "position", "BELR"]
    out = [
        [f"{k}, {s}", *[x for d in head for x in r[d]["pairs"][k][s]]] for k in KEYS[:4] for s in r["BELR"]["pairs"][k]
    ]
    out += [["mean", *[x for d in head for x in (r[d]["auroc"], r[d]["fpr95"])]]]
    show("Sets that were not used while the method was made (A17)", [x for d in head for x in (d, "FPR95")], out)


def noise():
    r, out = load("settings")["noise_level"], []
    for m in r[KEYS[0]]:
        a, f = ([r[k][m]["BELR"][i] for k in KEYS] for i in (0, 1))
        out.append([f"{m} x", *a, mean(a), mean(f)])
    show("The noise level, development images (A18)", HEAD + ["mean", "FPR95"], out)
    r, m, out = load("noise_x16")["evaluation"], load("main"), []
    for d in ("BELR", "position"):
        out.append([f"{d}, rule", *m[d]["auroc_per_id"].values(), m[d]["auroc"], m[d]["fpr95"]])
    for d in ("BELR", "position"):
        a, f = ([mean(v[i] for v in r[k][d].values()) for k in KEYS] for i in (0, 1))
        out.append([f"{d}, 16 x", *a, mean(a), mean(f)])
    show("16 times the noise, evaluation images (A19)", HEAD + ["mean", "FPR95"], out)


def stage():
    r = load("settings")["stage"]
    out = [[f"{s} x {s}", *[r[k][s]["BELR"][0] if s in r[k] else "-" for k in KEYS]] for s in ("4", "8", "16", "32")]
    show("The stage that is read and shuffled (A20)", HEAD, out)


TABLES = [main, times, pairs, rulers, strength, other_models, times16, contamination, shared, sources, exchanged, shuffled, matched, storage]
TABLES += [choices, train_images, breaks, processed, unused, noise, stage, width_from_position]
if __name__ == "__main__":
    wanted = sys.argv[1:] or [f.__name__ for f in TABLES]
    for f in TABLES:
        if f.__name__ in wanted:
            f()
