"""Where the original files of the data sets are.

What the scripts can download goes to $BELR_ROOT/data/raw by itself.  The data sets below have to be obtained by hand: put the folders, or
links to them, under $BELR_ROOT/data/raw with these names.
"""

import os

ROOT = os.environ.get("BELR_ROOT", os.path.expanduser("~/belr_work"))
DATA = f"{ROOT}/data"
RAW, NPY = f"{DATA}/raw", f"{DATA}/npy"
os.makedirs(RAW, exist_ok=True)
os.makedirs(NPY, exist_ok=True)

LISTS = f"{RAW}/openood_lists"  # the folder imagenet/ of benchmark_imglist.zip of OpenOOD v1.5 (test_imagenet.txt, test_ninco.txt, ...)
CIFAR100 = f"{RAW}/cifar-100-python"  # the python version of the data set
TEXTURES = f"{RAW}/texture"  # Describable Textures: images/<class>/*.jpg, as distributed by OpenOOD
IMAGENET_VAL = f"{RAW}/imagenet/val"  # ILSVRC2012_val_*.JPEG
IMAGENET_TRAIN = f"{RAW}/imagenet/train"  # <class>/*.JPEG
SSB_HARD = f"{RAW}/ssb_hard"  # <class>/*.JPEG
NINCO = f"{RAW}/NINCO_OOD_classes"  # the official release: <class>/*
INATURALIST = f"{RAW}/inaturalist"  # images/*.jpg (the subset of Huang and Li, 2021)
OPENIMAGE_O = f"{RAW}/openimage_o"  # images/*.jpg
PLACES365 = f"{RAW}/places365_val_256"  # the 36,500 validation images at 256 x 256
CELEBA = f"{RAW}/celeba/img_align_celeba"  # downloaded by prep_data.py
SUN = f"{RAW}/sun"  # images/*.jpg (the subset of Huang and Li, 2021)
PLACES_LARGE = f"{RAW}/places"  # images/*.jpg (the subset of Huang and Li, 2021)
IMAGENET_O = f"{RAW}/imagenet-o"  # <class>/*.JPEG


def files_of(folder):
    """all files below a folder, sorted"""
    return sorted(os.path.join(d, f) for d, _, names in os.walk(folder) for f in names)


def listed(name):
    """the paths of a list of OpenOOD v1.5"""
    return [line.rsplit(" ", 1)[0] for line in open(f"{LISTS}/{name}.txt").read().strip().split("\n")]


def openood(name):
    """the files of a test set in the order of its list; files are found by class folder and name"""
    folder = dict(ssb_hard=SSB_HARD, ninco=NINCO, inaturalist=INATURALIST, openimage_o=OPENIMAGE_O, textures=TEXTURES)
    if name == "imagenet":
        return [f"{IMAGENET_VAL}/{os.path.basename(p)}" for p in listed("test_imagenet")]
    where = {}
    for path in files_of(folder[name]):
        # OpenOOD replaced spaces by underscores
        where.setdefault("/".join(path.split("/")[-2:]).replace(" ", "_"), path)
    return [where["/".join(p.split("/")[-2:])] for p in listed(f"test_{name}")]
