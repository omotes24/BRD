"""The sets that were not used while the method was made (split unused_sets), 500 images each.

    python data_prep/prep_unused.py      -> af32_<set>.npy (32 x 32), af64_<set>.npy (64 x 64), <name>_paths.txt

iNaturalist, OpenImage-O, NINCO and SSB-hard: from the 2,000 images of each that prep_256.py draws (i256_<set>_paths.txt).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sources
from prep_64 import one as shrink_to_64, write
from prep_data import _load_cc as shrink_to_32

drawn = lambda name: open(f"{sources.NPY}/i256_{name}_paths.txt").read().split("\n")[:-1]
if __name__ == "__main__":
    sets = {name: drawn(name) for name in ("inaturalist", "openimage_o", "ninco", "ssb_hard")}
    sets.update(sun=sources.files_of(sources.SUN), imagenet_o=sources.files_of(sources.IMAGENET_O))
    for k, (name, paths) in enumerate(sets.items()):
        chosen = np.sort(np.random.RandomState(20261204 + k).choice(len(paths), 500, replace=False))
        write(f"af32_{name}", [paths[i] for i in chosen], shrink_to_32)
        if name in ("sun", "imagenet_o"):
            write(f"af64_{name}", [paths[i] for i in chosen], shrink_to_64)
