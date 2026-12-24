"""Latents of the images for the two latent diffusion models.

    python data_prep/prep_latents.py dit         -> latent_dit_<set>.npy [n, 4, 32, 32]    (VAE of facebook/DiT-XL-2-256; 256 x 256 images)
    python data_prep/prep_latents.py edm2        -> latent_edm2_<set>.npy [n, 4, 64, 64]   (stabilityai/sd-vae-ft-mse; 512 x 512 images)

<set>: train (the files of j256_imagenet_train10) and the sets of splits/other_models/openood_1000.json (dit) or openood_2000.json (edm2),
in the order of the lists.  The mean of the encoder's Gaussian is used, scaled as each model expects it.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_64 import crop
from sources import NPY

SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits", "other_models")
MEAN, STD = [5.81, 3.25, 0.12, -2.15], [4.17, 4.62, 3.71, 3.28]  # of the raw latents (EDM2: training/encoders.py)


def image_512(path):
    with Image.open(path) as image:
        return crop(image, 512)


@torch.no_grad()
def encode(vae, x, edm2):
    x = torch.from_numpy(np.ascontiguousarray(x)).to(vae.device).permute(0, 3, 1, 2).float() / 127.5 - 1
    if not edm2:
        return vae.encode(x).latent_dist.mean.float() * float(vae.config.scaling_factor)
    mean, std = (torch.tensor(v, device=vae.device).view(1, 4, 1, 1) for v in (MEAN, STD))
    return (vae.encode((x + 1) / 2).latent_dist.mean.float() - mean) * 0.5 / std


if __name__ == "__main__":
    from diffusers import AutoencoderKL

    edm2 = sys.argv[1] == "edm2"
    source = dict(pretrained_model_name_or_path="stabilityai/sd-vae-ft-mse")
    if not edm2:
        source = dict(pretrained_model_name_or_path="facebook/DiT-XL-2-256", subfolder="vae")
    vae = AutoencoderKL.from_pretrained(**source).to("cuda").eval()
    rows = json.load(open(f"{SPLITS}/openood_{2000 if edm2 else 1000}.json"))
    for name, images, indices, _ in [["train", "j256_imagenet_train10", range(10000), "none"]] + rows:
        out = []
        if edm2:
            paths = open(f"{NPY}/{images}_paths.txt").read().split("\n")
            with Pool() as pool:
                for i, x in enumerate(pool.imap(image_512, [paths[i] for i in indices], chunksize=4)):
                    out.append(encode(vae, x[None], edm2).cpu().numpy())
        else:
            x = np.load(f"{NPY}/{images}.npy", mmap_mode="r")
            for a in range(0, len(indices), 16):
                out.append(encode(vae, np.stack([x[i] for i in indices[a : a + 16]]), edm2).cpu().numpy())
        np.save(f"{NPY}/latent_{sys.argv[1]}_{name}.npy", np.concatenate(out))
        print(name, len(indices), flush=True)
