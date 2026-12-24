"""Which way the strengths of the blocks move when the arrangement is broken, and where other images lie (Fig. 7, Section 5.4).

    python experiments/strength.py --model edmc10      -> strength/<model>.json

'transposed'   change of the mean strength of every block when the rows and columns of the training images are exchanged
'sets'         mean strength of an out-of-distribution set minus that of the in-distribution test images (evaluation images, not broken)
'cosine'       between the two, in the metric of the covariance of the training images
'image'        the same for the in-distribution test images with half the contrast ('contrast'), and for those with all of their 8 x 8 patches in
               other places ('patches'), against the same images as they are (development images)
A strength is a mean of logarithms: a change of -0.1 means that the block responds about 10 % less.  Noise seed 0.
"""

import argparse

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key = device_of(a.gpu), a.model
net, training = reader(key, device), stored("bank", 0, key, "bank")
strengths = [b for b in range(net.last + 1) if net.resolution[b] > 1]
z = training.z.double().numpy()
moved, metric = training.z_T.double().numpy().mean(0) - z.mean(0), np.linalg.inv(np.cov(z.T))
cosine = lambda s: float(moved @ metric @ s / np.sqrt((moved @ metric @ moved) * (s @ metric @ s)))
mean = lambda name: stored("evaluation", 0, key, name).z.double().numpy().mean(0)
names = [r[0] for r in rows("evaluation", key)]
sets = {n: mean(n) - mean(names[0]) for n in names[1:]}
_, array_, indices, _ = rows("development", key, 1000)[0]
images, side = take(array_, indices), 64 if key == "in64" else 32
changes = {
    "as they are": lambda x: x,
    "contrast": lambda x: x.mean((1, 2, 3), keepdim=True) + 0.5 * (x - x.mean((1, 2, 3), keepdim=True)),
    "patches": lambda x: jigsaw(x, side // 8),
}
of = {n: [] for n in changes}
for i in range(0, len(images), BATCH[key]):
    x = to_tensor(images[i : i + BATCH[key]], device)
    for n, change in changes.items():
        of[n].append(net(change(x)).z.double().cpu().numpy())
of = {n: np.concatenate(s).mean(0) for n, s in of.items()}
more = {n: of[n] - of["as they are"] for n in ("contrast", "patches")}
out = dict(
    blocks=[net.names[b] for b in strengths],
    resolution=[net.resolution[b] for b in strengths],
    stage=[b in net.stage for b in strengths],
    spread=z.std(0).tolist(),
    transposed=moved.tolist(),
    sets={n: s.tolist() for n, s in sets.items()},
    image={n: s.tolist() for n, s in more.items()},
    cosine={n: cosine(s) for n, s in {**sets, **more}.items()},
)
log(key, {n: round(c, 2) for n, c in out["cosine"].items()})
save(out, f"strength/{key}.json")
