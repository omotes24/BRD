"""A variational autoencoder from the blocks of the U-Net of unet.py, without skip connections, on an array of images.

The latent is 4 x 4 x 32 with a diagonal Gaussian; the decoder is a Gaussian with one variance for all pixels, the mean square error
(sigma-VAE; Rybkin et al., 2021).  Loss: D / 2 log(mse) + KL.

    python train/vae.py --data cifar10_train    --out vae_cifar10 --mirrored
    python train/vae.py --data svhn_train       --out vae_svhn
    python train/vae.py --data celeba_train     --out vae_celeba --mirrored
    python train/vae.py --data g32_fmnist_train --out vae_fashionmnist

-> $BELR_ROOT/ckpt/<out>/final.pt.  load(path, device) returns the network with the interface of belr/models.py: den(y, sigma) sends the
image through the encoder (mean of the latent) and the decoder; BELR adds no noise here (sigma = 0).
"""

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch
from torch.nn.functional import silu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from belr.models import third_party

third_party("edm")
from training.networks import Conv2d, GroupNorm, UNetBlock  # noqa: E402  (of the EDM code)

ROOT = os.environ.get("BELR_ROOT", os.path.expanduser("~/belr_work"))
CHANNELS, MULTIPLIERS, BLOCKS, ATTENTION = 96, [1, 2, 2, 2], 2, 16
XAVIER = "xavier_uniform"


class VAE(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.fp16 = dict(cfg), True
        res, ch, latent, embedding = cfg["res"], cfg["ch"], cfg.get("zc", 32), 4 * CHANNELS

        def block(c_in, c_out, **kwargs):
            return UNetBlock(
                c_in,
                c_out,
                emb_channels=embedding,
                num_heads=1,
                dropout=cfg.get("dropout", 0.0),
                skip_scale=2**-0.5,
                eps=1e-6,
                resample_filter=[1, 1],
                resample_proj=True,
                adaptive_scale=False,
                init=dict(init_mode=XAVIER),
                init_zero=dict(init_mode=XAVIER, init_weight=1e-5),
                init_attn=dict(init_mode=XAVIER, init_weight=2**-0.5),
                **kwargs,
            )

        self.emb = torch.nn.Parameter(torch.zeros(1, embedding))
        self.enc, self.dec, c = torch.nn.ModuleDict(), torch.nn.ModuleDict(), ch
        for level, m in enumerate(MULTIPLIERS):
            r = res >> level
            if level == 0:
                self.enc[f"{r}x{r}_conv"] = Conv2d(c, CHANNELS, kernel=3, init_mode=XAVIER)
                c = CHANNELS
            else:
                self.enc[f"{r}x{r}_down"] = block(c, c, down=True)
            for i in range(BLOCKS):
                self.enc[f"{r}x{r}_block{i}"] = block(c, CHANNELS * m, attention=r == ATTENTION)
                c = CHANNELS * m
        self.znorm = GroupNorm(c, eps=1e-6)
        self.zout = Conv2d(c, 2 * latent, kernel=1, init_mode=XAVIER, init_weight=1e-1)
        self.zin = Conv2d(latent, c, kernel=1, init_mode=XAVIER)
        for level, m in reversed(list(enumerate(MULTIPLIERS))):
            r = res >> level
            if level == len(MULTIPLIERS) - 1:
                self.dec[f"{r}x{r}_in0"] = block(c, c, attention=True)
                self.dec[f"{r}x{r}_in1"] = block(c, c)
            else:
                self.dec[f"{r}x{r}_up"] = block(c, c, up=True)
            for i in range(BLOCKS + 1):
                self.dec[f"{r}x{r}_block{i}"] = block(c, CHANNELS * m, attention=i == BLOCKS and r == ATTENTION)
                c = CHANNELS * m
        self.onorm = GroupNorm(c, eps=1e-6)
        self.oconv = Conv2d(c, ch, kernel=3, init_mode=XAVIER, init_weight=1e-5)
        self.register_buffer("mse", torch.ones(()))

    def encode(self, x):
        """mean and log variance of the latent"""
        e = silu(self.emb).expand(len(x), -1)
        for name, layer in self.enc.items():
            x = layer(x) if "conv" in name else layer(x, e)
        mean, log_var = self.zout(silu(self.znorm(x))).float().chunk(2, 1)
        return mean, log_var.clamp(-20, 10)

    def decode(self, z):
        e, x = silu(self.emb).expand(len(z), -1), self.zin(z)
        for layer in self.dec.values():
            x = layer(x, e)
        return self.oconv(silu(self.onorm(x))).float()

    def forward(self, x, generator=None):
        """reconstruction from a sample of the latent, KL divergence of every image in nats"""
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            mean, log_var = self.encode(x)
            eps = torch.randn_like(mean) if generator is None else torch.randn(mean.shape, generator=generator).to(mean)
            r = self.decode(mean + (0.5 * log_var).exp() * eps)
        return r, 0.5 * (mean**2 + log_var.exp() - 1 - log_var).flatten(1).sum(1)

    def bound(self, x, generator=None):
        """the lower bound of the log likelihood (ELBO) of every image, from one sample of the latent"""
        r, kl = self(x, generator)
        error = (r - x).square().flatten(1).sum(1) / (2 * self.mse)
        return -(0.5 * x[0].numel() * torch.log(2 * math.pi * self.mse) + error + kl)


def load_vae(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    net = VAE(checkpoint["cfg"]).to(device)
    net.load_state_dict(checkpoint["ema"])
    return net.eval().requires_grad_(False)


def load(path, device, fp16=True):
    net = load_vae(path, device)

    def den(y, sigma):
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            return net.decode(net.encode(y)[0])

    return den, net


def train(a, batch=48, lr=2e-4, warm=0.1e6, half_life=0.2e6):
    device = torch.device(a.device)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    out = f"{ROOT}/ckpt/{a.out}"
    os.makedirs(out, exist_ok=True)
    images = np.load(f"{ROOT}/data/npy/{a.data}.npy")
    images = torch.from_numpy(images[..., None] if images.ndim == 3 else images).to(device)
    cfg = dict(res=images.shape[1], ch=images.shape[3], zc=32, dropout=0.0, data=a.data, mirrored=a.mirrored)
    D = cfg["res"] ** 2 * cfg["ch"]
    net = VAE(cfg).to(device).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    scaler, seen, step, start = torch.amp.GradScaler("cuda"), 0, 0, time.time()
    while seen < a.million * 1e6:
        x = images[torch.randint(0, len(images), (batch,), device=device)].permute(0, 3, 1, 2).float() / 127.5 - 1
        if a.mirrored:
            x = torch.where(torch.rand(batch, 1, 1, 1, device=device) < 0.5, x.flip(3), x)
        r, kl = net(x)
        mse = (r - x).square().mean()
        loss = (0.5 * D * torch.log(mse) + kl.mean()) / D
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        for group in optimizer.param_groups:
            group["lr"] = lr * min(seen / warm, 1.0)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        seen, step = seen + batch, step + 1
        with torch.no_grad():
            beta = 0.5 ** (batch / min(half_life, seen * 0.05))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - beta)
            if step > 200:
                ema.mse.lerp_(mse.detach().float(), 1 - 0.5 ** (batch / half_life))
            else:
                ema.mse.copy_(mse.detach().float())
        if step % 1000 == 0:
            print(
                f"{seen / 1e6:.3f} million images, mse {float(mse):.5f}, KL {float(kl.mean()):.1f} nats, {(time.time() - start) / 3600:.2f} h",
                flush=True,
            )
            if not math.isfinite(float(loss)):
                sys.exit("the loss is not finite")
    torch.save(dict(cfg=cfg, ema=ema.state_dict(), net=net.state_dict(), images=seen), f"{out}/final.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mirrored", action="store_true")
    p.add_argument("--million", type=float, default=2.048, help="images shown to the network, in millions")
    p.add_argument("--device", default="cuda:0")
    train(p.parse_args())
