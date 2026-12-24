"""The networks of the paper as denoisers D(y, sigma) = E[x | y], y = x + sigma * eps, pixels in [-1, 1].

    den, net = load(kind, checkpoint, device)

den(y, sigma) runs the network under fp16 autocast (fp16=False: fp32).  net is the torch module; the blocks that BELR
reads are sub-modules of it (network.py).

kind    model                                                         third-party code, not included
------  ------------------------------------------------------------  ---------------------------------------------
edm     CIFAR-10: EDM, VP, DDPM++ (pickle of the EDM code)            edm: torch_utils, dnnlib, training
vpsde   SVHN: VP-SDE model, continuous time (diffusers UNet2DModel)   diffusers
iddpm   CelebA: iDDPM model released with DiffPath                    improved-diffusion: improved_diffusion
edm2    ImageNet-64: EDM2-XS, unconditional (pickle of EDM2)          edm2: torch_utils, dnnlib, training
own     FashionMNIST: U-Net with EDM preconditioning, trained by us   edm (SongUNet); train/unet.py

The third-party code is looked for in $BELR_ROOT/ext/<name>, and otherwise on PYTHONPATH.  EDM and EDM2 both define
torch_utils and dnnlib: load the two kinds in separate processes.
"""

import os
import pickle
import sys

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("BELR_ROOT", os.path.expanduser("~/belr_work"))


def third_party(name):
    path = f"{ROOT}/ext/{name}"
    if os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)


class Denoiser:
    """den(y, sigma) with one noise level for the batch or one per image"""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, y, sigma):
        if not torch.is_tensor(sigma):
            sigma = torch.full([len(y)], float(sigma), device=y.device)
        elif sigma.ndim == 0:
            sigma = sigma.expand(len(y))
        return self.fn(y, sigma)


def edm_precond(unet, sigma_data, fp16):
    """EDM preconditioning (Karras et al., 2022) around the raw network F(c_in y, c_noise)"""

    def fn(y, sigma):
        s = sigma.reshape(-1, 1, 1, 1).float()
        c_skip = sigma_data**2 / (s**2 + sigma_data**2)
        c_out = s * sigma_data / (s**2 + sigma_data**2).sqrt()
        c_in = 1 / (sigma_data**2 + s**2).sqrt()
        c_noise = s.log() / 4
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            out = unet(c_in * y, c_noise.flatten(), class_labels=None, augment_labels=None)
        return c_skip * y + c_out * out.float()

    return fn


def load_edm(path, device, fp16=True):
    third_party("edm")
    with open(path, "rb") as f:
        net = pickle.load(f)["ema"].to(device).eval().requires_grad_(False)
    return Denoiser(edm_precond(net.model, float(net.sigma_data), fp16)), net


def load_edm2(path, device, fp16=True):
    third_party("edm2")
    with open(path, "rb") as f:
        net = pickle.load(f)["ema"].to(device).eval().requires_grad_(False)
    return Denoiser(lambda y, sigma: net(y, sigma, None, force_fp32=not fp16).to(torch.float32)), net


def load_iddpm(path, device, fp16=True, steps=4000):
    """improved-diffusion checkpoint (eps prediction, learned variance, cosine schedule).  The network gets sqrt(abar_t) y
    at the step t whose noise level sqrt((1 - abar_t) / abar_t) is nearest to sigma."""
    third_party("improved-diffusion")
    from improved_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

    args = model_and_diffusion_defaults()
    args.update(image_size=32, num_channels=128, num_res_blocks=3, learn_sigma=True)
    args.update(diffusion_steps=steps, noise_schedule="cosine", dropout=0.3)
    net, diffusion = create_model_and_diffusion(**args)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.to(device).eval().requires_grad_(False)
    abar = torch.tensor(np.asarray(diffusion.alphas_cumprod), dtype=torch.float64, device=device)
    log_sigma = 0.5 * (torch.log1p(-abar) - torch.log(abar))

    def fn(y, sigma):
        t = (log_sigma[None, :] - sigma.double().log()[:, None]).abs().argmin(1)
        a_t = abar[t].sqrt().float().view(-1, 1, 1, 1)
        s_t = log_sigma[t].exp().float().view(-1, 1, 1, 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            out = net(a_t * y, t.float() * (1000.0 / steps))
        return y - s_t * out[:, : y.shape[1]].float()

    return Denoiser(fn), net


def load_vpsde(path, device, fp16=True, b0=0.1, b1=20.0):
    """VP-SDE model of SVHN released with Kamkari et al. (2024); beta(t) from b0 to b1, t in [0, 1]; the output is -eps."""
    from diffusers import UNet2DModel

    net = UNet2DModel(
        sample_size=32,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=[128, 128, 256, 256, 512, 512],
        down_block_types=("DownBlock2D",) * 4 + ("AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D") + ("UpBlock2D",) * 4,
    )
    state = torch.load(path, map_location="cpu", weights_only=False)["module_state_dict"]
    prefix = "score_network.score_network."
    net.load_state_dict({k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)})
    net.to(device).eval().requires_grad_(False)

    def fn(y, sigma):
        s2 = sigma.double() ** 2
        t = (-b0 + torch.sqrt(b0**2 + 2 * (b1 - b0) * torch.log1p(s2))) / (b1 - b0)
        alpha = (1 / (1 + s2)).sqrt().float().view(-1, 1, 1, 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            out = net(alpha * y, t.float()).sample
        return y + sigma.view(-1, 1, 1, 1).float() * out.float()

    return Denoiser(fn), net


def load_own(path, device, fp16=True):
    """A network of train/diffusion.py (FashionMNIST, and the CIFAR-10 networks of Section 5.3): its EMA weights"""
    third_party("edm")
    sys.path.insert(0, f"{CODE}/train")
    from unet import EDMNet

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    net = EDMNet(checkpoint["cfg"]).to(device)
    net.load_state_dict(checkpoint["ema"])
    net.eval().requires_grad_(False)
    if not fp16:
        net.fp16 = False
    return Denoiser(lambda y, sigma: net(y, sigma)), net


LOADERS = dict(edm=load_edm, edm2=load_edm2, iddpm=load_iddpm, vpsde=load_vpsde, own=load_own)


def load(kind, path, device, fp16=True):
    return LOADERS[kind](path, device, fp16=fp16)
