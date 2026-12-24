"""Flow matching (Lipman et al., 2023; Liu et al., 2023) on an array of images, with the U-Net of unet.py.

    x_t = (1 - t) x + t eps,  t uniform on (0, 1),  the network predicts the velocity eps - x

    python train/flow_matching.py --data cifar10_train    --out fm_cifar10 --mirrored
    python train/flow_matching.py --data svhn_train       --out fm_svhn
    python train/flow_matching.py --data celeba_train     --out fm_celeba --mirrored
    python train/flow_matching.py --data g32_fmnist_train --out fm_fashionmnist

-> $BELR_ROOT/ckpt/<out>/final.pt.  load(path, device) returns the network as a denoiser (belr/models.py).
"""

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet import song_unet

ROOT = os.environ.get("BELR_ROOT", os.path.expanduser("~/belr_work"))


class FlowNet(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.fp16 = dict(cfg), True
        self.unet = song_unet(cfg)

    def forward(self, x_t, t):
        """the velocity"""
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            v = self.unet(x_t, 1000.0 * t.flatten().float(), class_labels=None, augment_labels=None)
        return v.float()


def load(path, device, fp16=True):
    """den(x + sigma eps, sigma): t = sigma / (1 + sigma), x_t = (1 - t) (x + sigma eps), denoised image x_t - t v"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    net = FlowNet(checkpoint["cfg"]).to(device)
    net.load_state_dict(checkpoint["ema"])
    net.eval().requires_grad_(False)
    net.fp16 = fp16

    def den(y, sigma):
        s = sigma.expand(len(y)) if torch.is_tensor(sigma) else torch.full([len(y)], float(sigma), device=y.device)
        t = s / (1 + s)
        x_t = (1 - t).view(-1, 1, 1, 1) * y
        return x_t - t.view(-1, 1, 1, 1) * net(x_t, t)

    return den, net


def train(a, batch=128, lr=2e-4, warm=0.5e6, half_life=0.5e6):
    device = torch.device(a.device)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    out = f"{ROOT}/ckpt/{a.out}"
    os.makedirs(out, exist_ok=True)
    images = np.load(f"{ROOT}/data/npy/{a.data}.npy")
    images = torch.from_numpy(images[..., None] if images.ndim == 3 else images).to(device)
    cfg = dict(arch="s", res=images.shape[1], ch=images.shape[3], dropout=0.13, data=a.data, mirrored=a.mirrored)
    net = FlowNet(cfg).to(device).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    scaler, seen, step, start, total = torch.amp.GradScaler("cuda"), 0, 0, time.time(), 0.0
    while seen < a.million * 1e6:
        x = images[torch.randint(0, len(images), (batch,), device=device)].permute(0, 3, 1, 2).float() / 127.5 - 1
        if a.mirrored:
            x = torch.where(torch.rand(batch, 1, 1, 1, device=device) < 0.5, x.flip(3), x)
        t, eps = torch.rand(batch, device=device), torch.randn_like(x)
        s = t.view(-1, 1, 1, 1)
        loss = (net((1 - s) * x + s * eps, t) - (eps - x)).square().mean()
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
        total += float(loss.detach())
        if step % 2000 == 0:
            print(
                f"{seen / 1e6:.3f} million images, loss {total / 2000:.4f}, {(time.time() - start) / 3600:.2f} h",
                flush=True,
            )
            if not math.isfinite(total):
                sys.exit("the loss is not finite")
            total = 0.0
    torch.save(dict(cfg=cfg, ema=ema.state_dict(), net=net.state_dict(), images=seen), f"{out}/final.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mirrored", action="store_true")
    p.add_argument("--million", type=float, default=4.096, help="images shown to the network, in millions")
    p.add_argument("--device", default="cuda:0")
    train(p.parse_args())
