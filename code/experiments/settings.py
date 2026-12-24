"""The noise level and the stage that is read (two tables of the appendix).  Development images, 10,000 training images, noise seed 0.

    python experiments/settings.py --model edmc10 --noise 0,0.5,1,2,4,16,64    -> noise_level/<model>.json (0: no noise is added)
    python experiments/settings.py --model edmc10 --stages 4,8,16,32           -> stage/<model>.json

A stage of r x r: read from the first block at r x r to the first decoder block at 2r x 2r; the two shuffles are at the entrance and after
the first block of that stage.  {setting: {score: [mean AUROC, mean FPR95, {set: AUROC}]}}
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


def evaluate(get):
    bank = Bank(*get(train, "none"), device)
    scores = {n: bank.score(*get(take(images, indices), t)) for n, images, indices, t in sets}
    return summary(scores, ID_SET[key])


if a.noise:
    net, out = reader(key, device), {}
    rule = net.sigma
    for times in a.noise.split(","):
        net.noise, net.sigma = float(times) > 0, rule * (float(times) or 1)
        out[times] = evaluate(lambda x, t: read_images(net, x, t, CONFIG[key]["batch"]))
        log(key, "noise", times, {k: round(v[0], 1) for k, v in out[times].items()})
        save(out, f"noise_level/{key}.json")
if a.stages:
    out, batch = {}, {"in64": 40, "dpceleba": 60}.get(key, 125)
    for stage in a.stages.split(","):
        try:
            net = reader(key, device, kind=Versions, stage=int(stage))
        except (StopIteration, ValueError):
            continue  # the network has no such stage
        out[stage] = evaluate(lambda x, t: read_versions(net, x, net.of_the_paper(), t, batch=batch))
        log(key, "stage", stage, {k: round(v[0], 1) for k, v in out[stage].items()})
        save(out, f"stage/{key}.json")
