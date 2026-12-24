# make_g32.py -- the 32x32 grey-scale arrays of the FashionMNIST tier: the 28x28 arrays written by prep_gray.py (g_<name>, uint8 [N, 28, 28]),
#   zero-padded by 2 pixels on every side (uint8 [N, 32, 32]).  The arrays used for the paper are equal to this padding of those arrays.
#   The synthetic sets (synth_noise, synth_const and their grey-scale versions g32_synth_*) are in data/synthetic.npz.
import os
import numpy as np

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sources import NPY as OUT

for src, dst in [
    ('g_fmnist_train', 'g32_fmnist_train'),
    ('g_fmnist_test', 'g32_fmnist_test'),
    ('g_mnist_test', 'g32_mnist_test'),
    ('g_kmnist_test', 'g32_kmnist_test'),
    ('g_omniglot_eval', 'g32_omniglot_eval'),
    ('g_notmnist', 'g32_notmnist'),
]:
    x = np.load(f'{OUT}/{src}.npy')
    assert x.dtype == np.uint8 and x.shape[1:] == (28, 28), (src, x.shape)
    np.save(f'{OUT}/{dst}.npy', np.pad(x, ((0, 0), (2, 2), (2, 2))))
    print(dst, x.shape[0], flush=True)
