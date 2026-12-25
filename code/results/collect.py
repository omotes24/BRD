"""Gathers what the scripts have written under $BELR_ROOT/runs into the files of this folder.

    python results/collect.py [folder]        default: this folder; files whose parts are not all there are left out
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from belr.data import KEYS, ROOT

X, OTHER = f"{ROOT}/runs/experiments", f"{ROOT}/runs/other_models"
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
SNAPSHOTS = ["init"] + [f"snapshot_{m}M" for m in (1, 2, 4, 6, 8, 10)]


def load(file):
    with open(file) as f:
        return json.load(f)


def per_model(folder, name="{}", keys=KEYS):
    return lambda: {k: load(f"{X}/{folder}/{name.format(k)}.json") for k in keys}


def learning():
    out = {}
    for n in ("c000", "c050", "j100"):
        out[n] = {s: load(f"{X}/learning/{n}_{s}.json") for s in SNAPSHOTS if s != "init" or n == "c000"}
    return out


def noise():
    of = lambda kind, keys: {k: load(f"{X}/noise/{kind}_{k}_x16.json") for k in keys}
    return dict(evaluation=of("evaluation", KEYS), other_sources=of("other_sources", ["in64"]), cfs=of("cfs", ["edmc10", "in64"]))


def storage():
    out = {n: load(f"{X}/storage/{n}.json") for n in ("example", "files", "inside", "cifar10")}
    for n, prefix in (("same", "same_"), ("same_x16", "same_x16_")):
        out[n] = {str(s): load(f"{X}/storage/{prefix}s{s}.json") for s in range(3)}
    return out


def other_models():
    """BELR and its parts from run.py, CFS from cfs.py, the bound of the VAE from vae_bound.py; '<model>, 16 times the noise'"""
    out = {}
    for f in sorted(os.listdir(OTHER)):
        if f.endswith(".json") and "_cfs" not in f and "_bound" not in f:
            name = f[:-5]
            model, x16 = (name[:-4], True) if name.endswith("_x16") else (name, False)
            r, more = load(f"{OTHER}/{f}"), [f"{model}_cfs_x16"] if x16 else [f"{model}_cfs", f"{model}_bound"]
            for g in more:
                for d, v in (load(f"{OTHER}/{g}.json") if os.path.exists(f"{OTHER}/{g}.json") else {}).items():
                    r[d] = {"pairs": {n: v["pairs"][n] for n in r["BELR"]["pairs"]}}
            out[model + (", 16 times the noise" if x16 else "")] = r
    return out


FILES = {
    "arrangement": lambda: load(f"{X}/arrangement.json"),
    "breaks": per_model("breaks"),
    "choices": per_model("choices"),
    "classes": lambda: load(f"{X}/classes.json"),
    "contamination": per_model("contamination"),
    "digits": lambda: load(f"{X}/digits.json"),
    "dinov2": lambda: load(f"{X}/dinov2.json"),
    "growth": lambda: load(f"{X}/growth.json"),
    "image_statistics": lambda: load(f"{X}/image_statistics.json"),
    "kinds": lambda: {str(s): load(f"{X}/kinds_s{s}.json") for s in range(3)},
    "learning": learning,
    "noise_x16": noise,
    "other_models": other_models,
    "processed": lambda: load(f"{X}/processed.json"),
    "rulers": lambda: load(f"{X}/rulers.json"),
    "settings": lambda: dict(noise_level=per_model("noise_level")(), stage=per_model("stage")()),
    "shared_benchmark": per_model("shared_benchmark", keys=["edmc10", "dpceleba"]),
    "shuffle_all": lambda: {k: {g: load(f"{X}/shuffle_all/{k}_{g}.json") for g in ("8", "16")} for k in KEYS},
    "similarity": lambda: {"1": load(f"{X}/similarity.json"), "16": load(f"{X}/similarity_x16.json")},
    "storage": storage,
    "strength": per_model("strength"),
    "time_per_image": lambda: {"GPU": "NVIDIA GeForce RTX 2080 Ti", **per_model("time_per_image")()},
    "train_images": per_model("train_images"),
    "width_from_position": per_model("width_from_position"),
}
for name, get in FILES.items():
    try:
        r = get()
    except FileNotFoundError as e:
        print(f"{name}: missing {e.filename.replace(ROOT, '$BELR_ROOT')}")
        continue
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(r, f, indent=1)
print("written to", OUT)
