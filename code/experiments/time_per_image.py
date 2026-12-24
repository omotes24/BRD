"""Time per image of BRD, CFS and CFS-kNN, from the uint8 image to the score, all under fp16 autocast (Table 2, Section 6.3).

    python experiments/time_per_image.py --model edmc10       -> time_per_image/<model>.json: {detector: {'median' | 'smallest': milliseconds}}

In one session, in turn, 9 rounds; training images as inputs.  The GPU was shared, so Table 2 gives the smallest value of the 9 rounds, as
the mean over the five models.  'one pass': the position alone, without the broken versions, for comparison.  Needs the features of the
training images that are kept (scripts/extract.py --split bank).
"""

import argparse

from common import *
from cfs import CFS, describe

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--images", type=int, default=2000)
p.add_argument("--rounds", type=int, default=9)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key = device_of(a.gpu), a.model
batch, train = CONFIG[key]["batch"], CONFIG[key]["train"]
images = take(train, kept(len(array(train)))[: a.images])
net, plain, bank = reader(key, device), reader(key, device, breaks=()), stored_bank(0, key, device)
if not bank.fits:
    bank.v, bank.fits = [bank._centered(c) for c in bank.v], True

cfs = CFS(key, device)
cfs.den, cfs.net = data.network(key, device, fp16=True)
cfs.modules = dict(cfs.net.named_modules())
cfs.fit(cfs.features(take(train, kept(len(array(train)))), 17))


def brd(x):
    v, tau = net(to_tensor(x, device))
    return bank.nearest_first(bank.distance(bank.l2(v), tau.clamp_min(1e-6))).cpu()


def one_pass(x):
    v, _ = plain(to_tensor(x, device))
    return bank.nearest_first(0.5 * bank.l2(v).log()).cpu()


def standardized(x):
    maps = cfs.capture(to_tensor(x, device), cfs.blocks, None)
    return (torch.cat([describe(maps[n]) for n in cfs.blocks], 1) - cfs.mean) / cfs.std


def cfs_diagonal(x):
    return -torch.stack([part.mean(1) for part in (standardized(x) ** 2).split(cfs.widths, 1)]).mean(0).cpu()


def cfs_knn(x):
    return -torch.cdist(standardized(x).float(), cfs.bank).topk(10, 1, largest=False)[0].mean(1).cpu()


detectors, seconds = {"BRD": brd, "one pass": one_pass, "CFS": cfs_diagonal, "CFS-kNN": cfs_knn}, {}
with torch.no_grad():
    for f in detectors.values():
        f(images[:batch])
    for _ in range(a.rounds):
        for name, f in detectors.items():
            torch.cuda.synchronize()
            begin = time.perf_counter()
            for i in range(0, len(images), batch):
                f(images[i : i + batch])
            seconds.setdefault(name, []).append(time.perf_counter() - begin)
per_image = lambda s: 1000 * float(s) / len(images)
out = {name: {"median": per_image(np.median(s)), "smallest": per_image(min(s))} for name, s in seconds.items()}
save(out, f"time_per_image/{key}.json")
print(key, torch.cuda.get_device_name(device), {k: round(v["smallest"], 2) for k, v in out.items()}, "ms")
