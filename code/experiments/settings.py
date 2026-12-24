"""The noise level and the stage that is read (two tables of the appendix).  Development images, 10,000 training images, noise seed 0.

    python experiments/settings.py --model edmc10 --noise 0,0.5,1,2,4,16,64    -> noise_level/<model>.json (0: no noise is added)
    python experiments/settings.py --model edmc10 --stages 4,8,16,32           -> stage/<model>.json

A stage of r x r: the positions are read in the blocks at r x r, the pass goes on to the first decoder block at 2r x 2r, and the two shuffles
are at the entrance and after the first block of that stage.  {setting: {score: [mean AUROC, mean FPR95, {set: AUROC}]}}
"""

import argparse

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--noise")
p.add_argument("--stages")
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key = device_of(a.gpu), a.model
sets, train = rows("development", key, 1000), take(CONFIG[key]["train"], some_kept(key))


def evaluate(net):
    get = lambda x, t="none", training=False: read_images(net, x, t, CONFIG[key]["batch"], training)
    bank = Bank(get(train, training=True), device)
    return summary({n: bank.score(get(take(images, i), t)) for n, images, i, t in sets}, ID_SET[key])


if a.noise:
    net, out = reader(key, device), {}
    rule = net.sigma
    for times in a.noise.split(","):
        net.noise, net.sigma = float(times) > 0, rule * (float(times) or 1)
        out[times] = evaluate(net)
        log(key, "noise", times, {k: round(v[0], 1) for k, v in out[times].items()})
        save(out, f"noise_level/{key}.json")
if a.stages:
    out = {}
    for stage in a.stages.split(","):
        try:
            net = reader(key, device, stage=int(stage))
        except (StopIteration, ValueError):
            continue  # the network has no such stage
        out[stage] = evaluate(net)
        log(key, "stage", stage, {k: round(v[0], 1) for k, v in out[stage].items()})
        save(out, f"stage/{key}.json")
        del net
        torch.cuda.empty_cache()
