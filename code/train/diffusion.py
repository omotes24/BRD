"""Trains an unconditional diffusion model (EDM; Karras et al., 2022) on an array of images.

FashionMNIST (all experiments with FashionMNIST as in-distribution data):
    python train/diffusion.py --data g32_fmnist_train --out fmnist_s --batch 128 --lr 2.5e-4 --warm 0.2 --million 10
The CIFAR-10 networks of Section 5.3 (Fig. 6 and Fig. A3 of the paper):
    python train/diffusion.py --data cifar10_train --out c000 --batch 128 --lr 2.5e-4 --warm 0.2 --million 10 --snapshots 1,2,4,6,8,10
    ... --out c050 --transposed 0.5        half of the images, drawn anew each time, with rows and columns exchanged
    ... --out j100 --patches 4             the 4 x 4 patches of every image in a new random order each time

-> $BELR_ROOT/ckpt/<out>/final.pt and snapshot_<n>M.pt: dict(cfg, ema, net, images, train_idx); BELR reads the EMA weights.
5,000 images drawn with a fixed seed are kept out of the training.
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
from unet import EDMNet

ROOT = os.environ.get("BELR_ROOT", os.path.expanduser("~/belr_work"))

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data", required=True, help="name of the array under $BELR_ROOT/data/npy")
p.add_argument("--out", required=True, help="folder under $BELR_ROOT/ckpt")
p.add_argument("--arch", default="s")
p.add_argument("--held_out", type=int, default=5000)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=2.5e-4)
p.add_argument("--warm", type=float, default=0.2, help="images until the full learning rate, in millions")
p.add_argument("--million", type=float, default=10.0, help="images shown to the network, in millions")
p.add_argument("--snapshots", default="", help="save the network after these numbers of images, in millions")
p.add_argument("--dropout", type=float, default=0.13)
p.add_argument("--ema", type=float, default=0.5, help="half-life of the average of the weights, in millions of images")
p.add_argument("--transposed", type=float, default=0.0)
p.add_argument("--patches", type=int, default=0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda:0")
a = p.parse_args()

device = torch.device(a.device)
torch.manual_seed(a.seed)
torch.backends.cudnn.benchmark = True
out = f"{ROOT}/ckpt/{a.out}"
os.makedirs(out, exist_ok=True)

images = np.load(f"{ROOT}/data/npy/{a.data}.npy")
images = images[..., None] if images.ndim == 3 else images
order = np.random.RandomState(1234).permutation(len(images))
train_idx = np.sort(order[a.held_out :])
images = torch.from_numpy(images[train_idx]).to(device)
cfg = dict(
    arch=a.arch, res=images.shape[1], ch=images.shape[3], dropout=a.dropout, fp16=True, sigma_data=0.5, args=vars(a)
)
net = EDMNet(cfg).to(device).train()
ema = copy.deepcopy(net).eval().requires_grad_(False)
optimizer = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8)
scaler = torch.amp.GradScaler("cuda")


def save(name):
    state = dict(cfg=cfg, ema=ema.state_dict(), net=net.state_dict(), images=seen, train_idx=train_idx)
    torch.save(state, f"{out}/{name}.pt.tmp")
    os.replace(f"{out}/{name}.pt.tmp", f"{out}/{name}.pt")


def reorder_patches(x, c):
    """the c x c patches of every image in an order of its own"""
    n, C, H, W = x.shape
    k = H // c
    z = x.view(n, C, k, c, k, c).permute(0, 2, 4, 1, 3, 5).reshape(n, k * k, C * c * c)
    o = torch.rand(n, k * k, device=x.device).argsort(1)
    z = z.gather(1, o[:, :, None].expand(-1, -1, z.shape[2]))
    return z.view(n, k, k, C, c, c).permute(0, 3, 1, 4, 2, 5).reshape(n, C, H, W)


seen, step, start, total = 0, 0, time.time(), 0.0
snapshots = sorted(float(s) for s in a.snapshots.split(",") if s)
while seen < a.million * 1e6:
    x = images[torch.randint(0, len(images), (a.batch,), device=device)].permute(0, 3, 1, 2).float() / 127.5 - 1
    if a.transposed:
        x = torch.where(torch.rand(a.batch, 1, 1, 1, device=device) < a.transposed, x.transpose(2, 3), x)
    if a.patches:
        x = reorder_patches(x, a.patches)
    sigma = (torch.randn(a.batch, device=device) * 1.2 - 1.2).exp()
    weight = (sigma**2 + 0.25) / (sigma * 0.5) ** 2
    d = net(x + torch.randn_like(x) * sigma.view(-1, 1, 1, 1), sigma)
    loss = (weight.view(-1, 1, 1, 1) * (d - x).square()).mean()
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    for group in optimizer.param_groups:
        group["lr"] = a.lr * min(seen / (a.warm * 1e6), 1.0)
    scaler.unscale_(optimizer)
    for q in net.parameters():
        if q.grad is not None:
            torch.nan_to_num(q.grad, nan=0, posinf=1e5, neginf=-1e5, out=q.grad)
    scaler.step(optimizer)
    scaler.update()
    seen, step = seen + a.batch, step + 1
    beta = 0.5 ** (a.batch / min(a.ema * 1e6, seen * 0.05))
    with torch.no_grad():
        for average, weights in zip(ema.parameters(), net.parameters()):
            average.lerp_(weights, 1 - beta)
    total += float(loss.detach())
    if step % 500 == 0:
        print(
            f"{seen / 1e6:.3f} million images, loss {total / 500:.4f}, {(time.time() - start) / 3600:.2f} h", flush=True
        )
        if not math.isfinite(total):
            sys.exit("the loss is not finite")
        total = 0.0
    if snapshots and seen >= snapshots[0] * 1e6:
        save(f"snapshot_{snapshots.pop(0):g}M")
save("final")
