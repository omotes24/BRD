"""What BELR reacts to as the noise grows (Fig. 8): other kinds of things, other sources, other storage.  CIFAR-10 model.

    python experiments/kinds.py --times 1,4,16,64 --seed 0      -> kinds_s0.json: {times: {set: {score: AUROC, 'relative width': ratio}}}

Against the in-distribution images of the development split:
    cifar100_test   other kinds from the same source                stl10   the same kinds from another source
    jpeg75          the in-distribution images saved as JPEG        cifar10.1   the same kinds from the same source, chosen anew
Fig. 8 shows the mean of the seeds 0, 1, 2.  10,000 training images, read at the same noise.
"""

import argparse
import io

from PIL import Image

from common import *


def jpeg(images, quality=75):
    out = []
    for x in images:
        file = io.BytesIO()
        Image.fromarray(x).save(file, "JPEG", quality=quality)
        out.append(np.asarray(Image.open(file)))
    return np.stack(out)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--times", default="1,4,16,64")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()

device, key, out = device_of(a.gpu), "edmc10", {}
sets = {n: take(images, indices) for n, images, indices, _ in rows("development", key, 1000)}
sets["jpeg75"] = jpeg(sets["cifar10_test"])
_, images, indices, _ = next(r for r in split("other_sources", key) if r[0] == "stl10_test")
sets["stl10"], sets["cifar10.1"] = take(images, indices), np.asarray(array("cifar10.1_v6_data"))
train = take(CONFIG[key]["train"], some_kept(key))
for times in a.times.split(","):
    net = reader(key, device, seed=a.seed, sigma=float(times) * sigma_of(key))
    bank = Bank(read_images(net, train, training=True), device)
    scores = {n: bank.score(read_images(net, x)) for n, x in sets.items()}
    s_id = scores.pop("cifar10_test")
    out[times] = {
        n: {**{k: auroc(s_id[k], s[k]) for k in s}, "relative width": relative_width(s["width"], s_id["width"])}
        for n, s in scores.items()
    }
    log(times, {n: round(r["BELR"], 1) for n, r in out[times].items()})
    save(out, f"kinds_s{a.seed}.json")
    del net, bank
    torch.cuda.empty_cache()
