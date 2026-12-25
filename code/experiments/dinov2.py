"""A network that has seen every kind of image: DINOv2 ViT-B/14 in the place of the generative model (Section 7).  ImageNet as the
in-distribution data set, the lists of splits/other_models/adm_imagenet.json, the 10,000 training images of j256_imagenet_train10.

    python experiments/dinov2.py        -> dinov2.json: {score: [mean AUROC, mean FPR95, {set: AUROC}]}, 'relative width' (measured)

Read: every channel of the patch tokens after each of the 12 blocks; no noise.  Breaks: those of the image (T, UD, HS), and the patch tokens
shuffled before the position code is added.  The position has two parts, u and w.
"""

import argparse

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--gpu", type=int, default=0)
device, ID = device_of(p.parse_args().gpu), "imagenet"
net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device).eval().requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
draw, order, maps = np.random.RandomState(0), None, []



def look(module, inputs, out):
    h = output(out)[:, 1:].transpose(1, 2)[..., None]
    maps.append((*mean_and_peak(h), spread(h)))


for block in net.blocks:
    block.register_forward_hook(look)
net.patch_embed.register_forward_hook(lambda m, i, o: o if order is None else o.gather(1, order.expand(-1, -1, o.shape[2])))


@torch.no_grad()
def one_pass(x, shuffle=False):
    """u and w of all channels, and the strength of every block; shuffle: the patches of every image in an order of their own"""
    global order
    order = torch.from_numpy(draw.rand(len(x), 256).argsort(1)).to(device)[..., None] if shuffle else None
    maps.clear()
    with torch.autocast("cuda", dtype=torch.float16):
        net.forward_features(x)
    u, w = zip(*(coordinates(m, s) for m, _, s in maps))
    return torch.cat(u + w, 1), torch.stack([p.log().mean(1) for _, p, _ in maps], 1)


def features_of(name, indices, batch=50):
    parts = []
    for a in range(0, len(indices), batch):
        x = to_tensor(take(name, indices[a : a + batch]), device)[:, :, 16:240, 16:240]
        x = (x * 0.5 + 0.5 - MEAN) / STD
        (v, z), *broken = one_pass(x), *(one_pass(f(x)) for f in OF_THE_INPUT.values()), one_pass(x, shuffle=True)
        columns, z_T = [v.shape[1] // 2] * 2, broken[0][1]
        parts.append(Reading(v, z, columns, broken=torch.stack([b for b, _ in broken], 1), z_T=z_T).stored())
    return Reading.cat(parts)


bank = Bank(features_of("j256_imagenet_train10", np.arange(10000)), device)
log("training images", bank.N)
scores = {n: score(bank, features_of(images, i)) for n, images, i, _ in split("other_models", "adm_imagenet")}
out = summary(scores, ID)
print({k: round(v[0], 1) for k, v in out.items()})
out["relative width"] = {n: relative_width(s["measured width"], scores[ID]["measured width"]) for n, s in scores.items()}
save(out, "dinov2.json")
