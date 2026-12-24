"""A network that has seen every kind of image: DINOv2 ViT-B/14 in the place of the generative model (Section 7).  ImageNet as the
in-distribution data set, the lists of splits/other_models/adm_imagenet.json, the 10,000 training images of j256_imagenet_train10.

    python experiments/dinov2.py        -> dinov2.json: {score: [mean AUROC, mean FPR95, {set: AUROC}]}, 'relative width'

Read: every channel of the patch tokens after each of the 12 blocks; no noise.  Breaks: the image with rows and columns exchanged, and the
patch tokens shuffled before the position code is added.  The position has two parts, u and w.
"""

import argparse

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--gpu", type=int, default=0)
device, ID = device_of(p.parse_args().gpu), "imagenet"
net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device).eval().requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
order, shuffled, maps = torch.from_numpy(np.random.RandomState(0).permutation(256)).to(device), False, []

for block in net.blocks:
    block.register_forward_hook(lambda m, i, o: maps.append(mean_and_peak(output(o)[:, 1:].transpose(1, 2)[..., None])))
net.patch_embed.register_forward_hook(lambda m, i, o: o[:, order] if shuffled else o)


@torch.no_grad()
def one_pass(x, shuffle=False):
    """u and w of all channels, and the strength of every block"""
    global shuffled
    shuffled = shuffle
    maps.clear()
    with torch.autocast("cuda", dtype=torch.float16):
        net.forward_features(x)
    u, w = zip(*(coordinates(m, p) for m, p in maps))
    return torch.cat(u, 1), torch.cat(w, 1), torch.stack([p.log().mean(1) for _, p in maps], 1)


def features_of(name, indices, batch=50):
    parts = []
    for a in range(0, len(indices), batch):
        x = to_tensor(take(name, indices[a : a + batch]), device)[:, :, 16:240, 16:240]
        x = (x * 0.5 + 0.5 - MEAN) / STD
        image, turned, broken = one_pass(x), one_pass(x.transpose(2, 3)), one_pass(x, True)
        tau = [torch.stack([(p - q).norm(dim=1) for p, q in zip(image[:2], b[:2])], 1) for b in (turned, broken)]
        v, v_T = torch.cat(image[:2], 1), torch.cat(turned[:2], 1)
        columns = [image[0].shape[1]] * 2
        parts.append(Reading(v, v_T, torch.stack(tau, 1), image[2], turned[2], columns).stored())
    return Reading.cat(parts)


bank = Bank(features_of("j256_imagenet_train10", np.arange(10000)), device)
log("training images", bank.N)
scores = {n: bank.score(features_of(images, i)) for n, images, i, _ in split("other_models", "adm_imagenet")}
out = summary(scores, ID)
print({k: round(v[0], 1) for k, v in out.items()})
out["relative width"] = {n: relative_width(s["width"], scores[ID]["width"]) for n, s in scores.items()}
save(out, "dinov2.json")
