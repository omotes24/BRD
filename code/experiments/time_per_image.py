"""Time per image of BELR, CFS and CFS-kNN, from the uint8 image to the score, all in half precision (Table 2, Section 6.3).

    python experiments/time_per_image.py --model edmc10       -> time_per_image/<model>.json: {detector: {'median' | 'smallest': milliseconds}}

In one session, in turn, 9 rounds; training images as inputs.  The machine was shared, so Table 2 gives the smallest value of the 9 rounds, as
the mean over the five models.  Every detector is treated alike: the small operations of its blocks are fused (torch.compile), and its pass
stops after the last block that it reads.  'one pass': the position of the image alone, without the broken versions, for comparison.
--plain: without fusing.  Needs the features of the training images that are kept (scripts/extract.py --split bank).
"""

import argparse

from common import *
from cfs import CFS, describe

from belr.network import compile_block, list_blocks

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--images", type=int, default=4000)
p.add_argument("--rounds", type=int, default=9)
p.add_argument("--plain", action="store_true")
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key, compiled = device_of(a.gpu), a.model, not a.plain
batch, train = CONFIG[key]["batch"], CONFIG[key]["train"]
images = take(train, kept(len(array(train)))[: a.images])
two = to_tensor(images[:2], device)

net, plain = reader(key, device, compiled=compiled), reader(key, device, breaks=(), compiled=compiled)
training = stored("bank", 0, key, "bank")
bank, center = Bank(training, device, compiled=compiled), training.v[::25].float().mean(0).to(device)
positions = (training.v.to(device).float() - center).half()
squares = positions.float().pow(2).sum(1)

cfs = CFS(key, device)
cfs.den, cfs.net = data.network(key, device, fp16=True)
cfs.modules = dict(cfs.net.named_modules())
cfs.fit(cfs.features(take(train, kept(len(array(train)))), 17))
generator, maps = torch.Generator(device=device).manual_seed(0), {}


def pieces(name):
    """the block, or its parts where a map that CFS reads comes out inside it"""
    inside, module = any(b.startswith(name + ".") for b in cfs.blocks), cfs.modules[name]
    if not inside and not isinstance(module, torch.nn.ModuleList):
        return [name]
    return [q for child, _ in module.named_children() for q in pieces(f"{name}.{child}")]


def keep(name):
    def hook(module, inputs, out):
        maps[name] = describe(output(out))
        if len(maps) == len(cfs.blocks):
            raise Stop()

    return hook


if compiled:
    for block in list_blocks(cfs.den, cfs.net, two)[0]:
        for name in pieces(block):
            compile_block(cfs.modules[name])
for name in cfs.blocks:
    cfs.modules[name].register_forward_hook(keep(name))


def belr(x):
    r = net(to_tensor(x, device))
    return (bank.far(r) + bank.which_way(r)).cpu()


def one_pass(x):
    v = plain(to_tensor(x, device)).v - center
    l2 = v.pow(2).sum(1)[:, None] + squares - 2 * (v.half() @ positions.T).float()
    return bank.nearest_first(0.5 * l2.clamp_min(1e-9).log()).cpu()


def standardized(x):
    maps.clear()
    x = to_tensor(x, device)
    try:
        cfs.den(x + cfs.sigma * torch.randn(x.shape, generator=generator, device=device), cfs.sigma)
    except Stop:
        pass
    return (torch.cat([maps[n] for n in cfs.blocks], 1) - cfs.mean) / cfs.std


def cfs_diagonal(x):
    return -torch.stack([part.mean(1) for part in (standardized(x) ** 2).split(cfs.widths, 1)]).mean(0).cpu()


def cfs_knn(x):
    return -torch.cdist(standardized(x).float(), cfs.bank).topk(10, 1, largest=False)[0].mean(1).cpu()


detectors, seconds = {"BELR": belr, "one pass": one_pass, "CFS": cfs_diagonal, "CFS-kNN": cfs_knn}, {}
with torch.no_grad():
    for name, f in detectors.items():
        for _ in range(3):
            f(images[:batch])
        log(name, "ready")
    for _ in range(a.rounds):
        for name, f in detectors.items():
            torch.cuda.synchronize()
            begin = time.perf_counter()
            for i in range(0, len(images), batch):
                f(images[i : i + batch])
            seconds.setdefault(name, []).append(time.perf_counter() - begin)
per_image = lambda s: 1000 * float(s) / len(images)
out = {name: {"median": per_image(np.median(s)), "smallest": per_image(min(s))} for name, s in seconds.items()}
save(out, f"time_per_image/{'plain_' if a.plain else ''}{key}.json")
print(key, torch.cuda.get_device_name(device), {k: [round(v[q], 3) for q in v] for k, v in out.items()}, "ms")
