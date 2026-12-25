"""The other generative models of the paper (Section 6.4), each as a reader of images.

    net = load(name, device);  reading = net(x);  net(x, training=True) for the training images          (belr/network.py)

name            model                                                         files, third-party code (not included)
--------------  ------------------------------------------------------------  --------------------------------------------------
adm_imagenet    ADM, ImageNet 256 x 256, unconditional                        256x256_diffusion_uncond.pt; guided-diffusion
adm_lsun        ADM, LSUN bedroom 256 x 256                                   lsun_bedroom.pt; guided-diffusion
edm2_512        EDM2-XS, ImageNet 512 x 512, unconditional, latents           edm2-img512-xs-uncond-2147483-0.045.pkl; edm2
dit             DiT-XL/2, ImageNet 256 x 256, class "none", latents           facebook/DiT-XL-2-256; diffusers
uvit            U-ViT-S/2, CIFAR-10                                           cifar10_uvit_small.pth; U-ViT
flow_<data>     flow matching: cifar10, svhn, celeba, fashionmnist            train/flow_matching.py; edm
vae_<data>      VAE: the same four data sets                                  train/vae.py; edm

Checkpoints: $BELR_ROOT/ckpt/<file>; for our networks $BELR_ROOT/ckpt/fm_<data>/final.pt and vae_<data>/final.pt.

Convolutional networks are read as in the main experiments (belr/network.py).  The transformers have one resolution: all blocks are read.
Their blocks do not know the places of the tokens, except through the position code that is added at the entrance: the places are broken by
shuffling the patches against this code (break S); so there are four breaks, T, UD and HS of the input, and S.  U-ViT has skip connections
like a U-Net, so its blocks have two sides; DiT has none: its position has two parts, u and w.
"""

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from belr import data
from belr.data import CKPT
from belr.models import load_edm2, third_party
from belr.network import OF_THE_INPUT, Reader, Reading, Stop, coordinates, mean_and_peak, output, shared_noise, spread

SETS = ("cifar10", "svhn", "celeba", "fashionmnist")
TRAIN = dict(zip(SETS, ("cifar10_train", "svhn_train", "celeba_train", "g32_fmnist_train")))
# name -> training images, image lists (splits/other_models), images per batch
MODELS = {
    "adm_imagenet": ("j256_imagenet_train10", "adm_imagenet", 4),
    "adm_lsun": ("l256_bedroom_bank", "adm_lsun", 4),
    "edm2_512": ("latent_edm2_train", "openood_2000", 16),
    "dit": ("latent_dit_train", "openood_1000", 16),
    "uvit": ("cifar10_train", "cifar10", 125),
    **{f"flow_{d}": (TRAIN[d], d, 125) for d in SETS},
    **{f"vae_{d}": (TRAIN[d], d, 125) for d in SETS},
}
GROUPS = {"near": ("ssb_hard", "ninco"), "far": ("inaturalist", "textures", "openimage_o")}


def linear_schedule(steps=1000, first=1e-4, last=0.02):
    """noise levels sigma_t = sqrt((1 - abar_t) / abar_t) of the linear schedule; 0.1 % of the steps lie at or below sigma_0"""
    abar = np.cumprod(1 - np.linspace(first, last, steps, dtype=np.float64))
    return np.sqrt((1 - abar) / abar)


def nearest_step(levels, sigma):
    return int(np.abs(np.log(levels) - math.log(sigma)).argmin())


def load_adm(file, device, fp16=True):
    """Dhariwal and Nichol (2021).  den(y, sigma): the step whose noise level is nearest to sigma"""
    third_party("guided-diffusion")
    from guided_diffusion.script_util import create_model

    net = create_model(
        image_size=256,
        num_channels=256,
        num_res_blocks=2,
        channel_mult="",
        learn_sigma=True,
        class_cond=False,
        use_checkpoint=False,
        attention_resolutions="32,16,8",
        num_heads=4,
        num_head_channels=64,
        num_heads_upsample=-1,
        use_scale_shift_norm=True,
        dropout=0.0,
        resblock_updown=True,
        use_fp16=fp16,
        use_new_attention_order=False,
    )
    net.load_state_dict(torch.load(f"{CKPT}/{file}", map_location="cpu"))
    net.to(device).eval()
    if fp16:
        net.convert_to_fp16()
    levels = linear_schedule()

    def den(y, sigma):
        t = nearest_step(levels, float(torch.as_tensor(sigma).flatten()[0]))
        s = float(levels[t])
        steps = torch.full((len(y),), t, device=y.device, dtype=torch.long)
        return y - s * net(y / math.sqrt(1 + s * s), steps)[:, :3].float()

    return den, net, float(levels[0])


class TokenReader:
    """Reader for a transformer: one pass for an image that is judged, five for a training image, the breaks in the order T, UD, HS, S.  S brings
    the patches of every image in an order of their own"""

    def __init__(self, run, sides, get_code, set_code, extra, sigma, device, seed=0):
        """run(y, sigma): a pass; sides: lists of blocks whose outputs are tokens [n, extra + patches, C], every side with parts of its own;
        the position code: get_code, set_code"""
        self.run, self.get_code, self.set_code, self.extra = run, get_code, set_code, extra
        self.sigma, self.device, self.seed, self.draws = sigma, device, seed, {}
        self.sides, self.last = len(sides), sum(len(s) for s in sides) - 1
        for i, (h, block) in enumerate((h, block) for h, side in enumerate(sides) for block in side):
            block.register_forward_hook(self._after(i, h))

    def _after(self, i, side):
        def hook(module, inputs, out):
            h = output(out)[:, self.extra :].transpose(1, 2)[..., None]
            m, p = mean_and_peak(h)
            self.z.append(p.log().mean(1))
            for part, c in enumerate(coordinates(m, spread(h)), 2 * side):
                self.v[part].append(c)
            if i == self.last:
                raise Stop()

        return hook

    def one_pass(self, y):
        """the parts of the position, and the strengths"""
        self.v, self.z = [[] for _ in range(2 * self.sides)], []
        try:
            self.run(y, self.sigma)
        except Stop:
            pass
        return [torch.cat(c, 1) for c in self.v], torch.stack(self.z, 1)

    @torch.no_grad()
    def __call__(self, x, training=False):
        eps = self.sigma * shared_noise(x.shape[1:], self.seed, self.device)
        v, z = self.one_pass(x + eps)
        self.columns = [c.shape[1] for c in v]
        self.D, reading = sum(self.columns), Reading(torch.cat(v, 1), z, [c.shape[1] for c in v])
        if training:
            broken = [self.one_pass(f(x) + eps) for f in OF_THE_INPUT.values()]
            reading.z_T = broken[0][1]
            code = self.get_code().clone()
            draw = self.draws.setdefault(self.seed, np.random.RandomState(self.seed))
            order = torch.from_numpy(draw.rand(len(x), code.shape[1] - self.extra).argsort(1)).to(self.device)
            self.set_code(torch.cat([code[:, : self.extra].expand(len(x), -1, -1), code[0, self.extra :][order]], 1))
            try:
                broken.append(self.one_pass(x + eps))
            finally:
                self.set_code(code)
            reading.broken = torch.stack([torch.cat(v, 1) for v, _ in broken], 1)
        return reading


def dit(device, fp16=True):
    """Peebles and Xie (2023), the weights of diffusers.  -> run(y, sigma), network, noise levels of the steps"""
    from diffusers import DDPMScheduler, DiTTransformer2DModel

    name = "facebook/DiT-XL-2-256"
    net = DiTTransformer2DModel.from_pretrained(name, subfolder="transformer").to(device).eval().requires_grad_(False)
    abar = DDPMScheduler.from_pretrained(name, subfolder="scheduler").alphas_cumprod.double().numpy()
    levels = np.sqrt((1 - abar) / abar)

    def run(y, sigma):
        t = nearest_step(levels, sigma)
        steps = torch.full((len(y),), t, device=device, dtype=torch.long)
        nothing = torch.full((len(y),), 1000, device=device, dtype=torch.long)  # the class "none"
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            net(y / math.sqrt(1 + float(levels[t]) ** 2), timestep=steps, class_labels=nothing)

    return run, net, levels


def uvit(device):
    """Bao et al. (2023), continuous time: the noise levels of the VP-SDE.  -> run(y, sigma), network"""
    third_party("U-ViT")
    from libs.uvit import UViT

    net = UViT(
        img_size=32,
        patch_size=2,
        embed_dim=512,
        depth=12,
        num_heads=8,
        mlp_ratio=4,
        qkv_bias=False,
        mlp_time_embed=False,
        num_classes=-1,
    )
    net.load_state_dict(torch.load(f"{CKPT}/cifar10_uvit_small.pth", map_location="cpu", weights_only=True))
    net.to(device).eval().requires_grad_(False)
    b0, b1 = 0.1, 20.0

    def run(y, sigma):
        t = (-b0 + math.sqrt(b0**2 + 2 * (b1 - b0) * math.log1p(sigma**2))) / (b1 - b0)
        net(y / math.sqrt(1 + sigma**2), torch.full((len(y),), 999 * t, device=device))

    return run, net


def convolutional(name, device, fp16=True):
    """den, net, sigma of the rule"""
    if name.startswith("adm"):
        return load_adm("256x256_diffusion_uncond.pt" if name == "adm_imagenet" else "lsun_bedroom.pt", device, fp16)
    if name == "edm2_512":
        den, net = load_edm2(f"{CKPT}/edm2-img512-xs-uncond-2147483-0.045.pkl", device, fp16)
        return den, net, data.noise_level(dict(schedule="lognormal", mean=-0.4, std=1.0))
    sys.path.insert(0, f"{data.CODE}/train")
    kind, data_set = name.split("_")
    if kind == "flow":
        import flow_matching

        return *flow_matching.load(f"{CKPT}/fm_{data_set}/final.pt", device, fp16), data.noise_level(
            dict(schedule="linear")
        )
    import vae

    return *vae.load(f"{CKPT}/vae_{data_set}/final.pt", device, fp16), 0.0


def tensor(images, device):
    """uint8 images -> [-1, 1]; latents as they are"""
    return data.to_tensor(images, device) if images.dtype == np.uint8 else torch.from_numpy(np.array(images)).to(device)


def load(name, device, seed=0):
    if name == "dit":
        run, net, levels = dit(device)
        get, put = lambda: net.pos_embed.pos_embed, lambda c: setattr(net.pos_embed, "pos_embed", c)
        return TokenReader(run, [net.transformer_blocks], get, put, 0, float(levels[0]), device, seed)
    if name == "uvit":
        run, net = uvit(device)
        get, put = lambda: net.pos_embed.data, lambda c: setattr(net.pos_embed, "data", c)
        sides = [[*net.in_blocks], [net.mid_block, *net.out_blocks]]  # before and after the skip connections turn back
        return TokenReader(run, sides, get, put, 1, data.noise_level(dict(schedule="vp", b0=0.1, b1=20.0)), device, seed)
    den, net, sigma = convolutional(name, device)
    reader = Reader(den, net, tensor(data.array(MODELS[name][0])[:2], device), sigma, seed)
    reader.noise = sigma > 0
    return reader


def lists(name):
    """[set, array, indices, transform] of the evaluation images; latents exist in the order of the lists (data_prep/prep_latents.py)"""
    latents = {"edm2_512": "latent_edm2", "dit": "latent_dit"}.get(name)
    rows = [r for r in data.split("other_models", MODELS[name][1]) if "__" not in r[0] and "synth" not in r[0]]
    return [[n, f"{latents}_{n}", range(len(i)), t] if latents else [n, a, i, t] for n, a, i, t in rows]
