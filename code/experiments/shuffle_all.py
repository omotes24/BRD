"""The control for the arrangement: all images, also the training images, with their patches in the same other order (Section 5.2,
Table "すべての画像の小片を入れ替えたとき").

    python experiments/shuffle_all.py --model edmc10 --grid 8       -> shuffle_all/<model>_8.json, with the natural images beside them
    python experiments/shuffle_all.py --model edmc10 --grid 16      -> shuffle_all/<model>_16.json

What separates the sets by colour, contrast or the texture inside a patch is still there; the arrangement is not.  Development images,
10,000 training images.  {'natural' | 'shuffled': {score: [mean AUROC, mean FPR95, {set: AUROC}]}}, with the measured width, also of every
break alone ('width T', 'width S16', 'width S8').
"""

import argparse

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--grid", type=int, default=8, choices=(8, 16), help="patches per side")
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()

device, key, out = device_of(a.gpu), a.model, {}
net, batch = reader(key, device), CONFIG[key]["batch"]
patch = (64 if key == "in64" else 32) // a.grid
cases = {"natural": None, "shuffled": lambda x: jigsaw(x, patch)}
for case in ("natural", "shuffled") if a.grid == 8 else ("shuffled",):
    get = lambda images, transform="none", **what: read_images(net, images, transform, batch, change=cases[case], **what)
    bank, scores = Bank(get(take(CONFIG[key]["train"], some_kept(key)), training=True), device), {}
    for name, images, indices, transform in rows("development", key, 1000):
        r = get(take(images, indices), transform, measure=True)
        scores[name] = score(bank, r)
        for j, b in enumerate(net.breaks):
            scores[name][f"width {b}"] = r.tau[:, j].norm(dim=1).clamp_min(1e-6).log().numpy()
    out[case] = summary(scores, ID_SET[key])
    log(key, case, {k: round(s[0], 1) for k, s in out[case].items()})
    save(out, f"shuffle_all/{key}_{a.grid}.json")
