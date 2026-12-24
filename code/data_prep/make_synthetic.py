"""The synthetic sets: 5,000 images of uniform noise and 5,000 of one colour each, in colour and in grey (g32_*), 32 x 32.

    python data_prep/make_synthetic.py      -> synth_noise.npy, synth_const.npy, g32_synth_noise.npy, g32_synth_const.npy
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sources import NPY

draw = np.random.RandomState(0)  # one stream for the four sets, in this order
for prefix, channels in (("", (3,)), ("g32_", ())):
    shape = (5000, 32, 32, *channels)
    np.save(f"{NPY}/{prefix}synth_noise.npy", draw.randint(0, 256, shape).astype(np.uint8))
    colour = draw.randint(0, 256, (5000, 1, 1, *channels)).astype(np.uint8)
    np.save(f"{NPY}/{prefix}synth_const.npy", np.ascontiguousarray(np.broadcast_to(colour, shape)))
