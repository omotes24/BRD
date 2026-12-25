"""More noise than the rule gives (Section 6.5): the evaluation images, the images of other sources, and CFS with the same noise.

    python experiments/noise.py --model in64 --times 16 --split evaluation          -> noise/evaluation_in64_x16.json
    python experiments/noise.py --model in64 --times 16 --split other_sources       -> noise/other_sources_in64_x16.json
    python experiments/noise.py --model in64 --times 16 --split evaluation --cfs    -> noise/cfs_in64_x16.json

The training images that are kept are read at the same noise.  Noise seeds 0, 1, 2.
{score: {set: [AUROC, FPR95]}, 'relative width': {set: ratio of the medians of the measured widths}}
"""

import argparse
import zlib

from common import *
from cfs import CFS

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--times", type=float, default=16)
p.add_argument("--split", default="evaluation")
p.add_argument("--cfs", action="store_true")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()

device, key, id_set = device_of(a.gpu), a.model, ID_SET[a.model]
sigma, train = a.times * sigma_of(key), CONFIG[key]["train"]
images, sets, values, widths = kept(len(array(train))), rows(a.split, key), {}, {}
for seed in [int(s) for s in a.seeds.split(",")]:
    if a.cfs:
        cfs = CFS(key, device, sigma)
        noise_of = lambda name: 1000 * seed + zlib.crc32(name.encode()) % 997
        cfs.fit(cfs.features(take(train, images), noise_of("bank")))
        scores = {n: cfs.score(cfs.features(take(x, i), noise_of(n))) for n, x, i, _ in sets}
        del cfs
    else:
        net = reader(key, device, seed=seed, sigma=sigma)
        bank = Bank(read(net, train, images, batch=CONFIG[key]["batch"], training=True), device)
        scores = {n: score(bank, read(net, x, i, batch=CONFIG[key]["batch"], measure=True)) for n, x, i, _ in sets}
        del net, bank
        for n, s in scores.items():
            widths.setdefault(n, []).append(relative_width(s["measured width"], scores[id_set]["measured width"]))
    torch.cuda.empty_cache()
    for n, s in scores.items():
        for k in s if n != id_set else ():
            values.setdefault(k, {}).setdefault(n, []).append(
                [auroc(scores[id_set][k], s[k]), fpr95(scores[id_set][k], s[k])]
            )
    log(key, "seed", seed, {k: round(float(np.mean([v[-1][0] for v in r.values()])), 1) for k, r in values.items()})
out = {k: {n: np.mean(v, 0).tolist() for n, v in r.items()} for k, r in values.items()}
if widths:
    out["relative width"] = {n: float(np.mean(w)) for n, w in widths.items()}
save(out, f"noise/{'cfs' if a.cfs else a.split}_{key}_x{a.times:g}.json")
