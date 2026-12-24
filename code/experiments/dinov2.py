"""A network that has seen every kind of image: DINOv2 ViT-B/14 in the place of the generative model (Section 7).  ImageNet as the
in-distribution data set, the lists of splits/other_models/adm_imagenet.json, the 10,000 training images of j256_imagenet_train10.

    python experiments/dinov2.py        -> dinov2.json: {score: [mean AUROC, mean FPR95, {set: AUROC}]}, 'relative width'

Read: u and w of every channel of the patch tokens after each of the 12 blocks; no noise.  Breaks: the image with rows and columns exchanged,
and the patch tokens shuffled before the position code is added.
"""

import argparse

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--gpu", type=int, default=0)
device, ID = device_of(p.parse_args().gpu), "imagenet"
net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device).eval().requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
order, shuffled, tokens = torch.from_numpy(np.random.RandomState(0).permutation(256)).to(device), False, []

for block in net.blocks:
    block.register_forward_hook(
        lambda m, i, o: tokens.append(torch.cat(coordinates(output(o)[:, 1:].transpose(1, 2)[..., None]), 1))
    )
net.patch_embed.register_forward_hook(lambda m, i, o: o[:, order] if shuffled else o)


@torch.no_grad()
def position(x, shuffle=False):
    global shuffled
    shuffled = shuffle
    tokens.clear()
    with torch.autocast("cuda", dtype=torch.float16):
        net.forward_features(x)
    return torch.cat(tokens, 1).float()


def features_of(name, indices, batch=50):
    v, tau = [], []
    for a in range(0, len(indices), batch):
        x = to_tensor(take(name, indices[a : a + batch]), device)[:, :, 16:240, 16:240]
        x = (x * 0.5 + 0.5 - MEAN) / STD
        p = position(x)
        v.append(p.half().cpu())
        tau.append(
            torch.stack([(p - q).norm(dim=1) for q in (position(x.transpose(2, 3)), position(x, True))], 1).cpu()
        )
    return torch.cat(v), torch.cat(tau)


bank = Bank(*features_of("j256_imagenet_train10", np.arange(10000)), device)
log("training images", tuple(bank.tau.shape))
scores = {n: bank.score(*features_of(images, i)) for n, images, i, _ in split("other_models", "adm_imagenet")}
out = summary(scores, ID)
print({k: round(v[0], 1) for k, v in out.items()})
out["relative width"] = {n: relative_width(s["width"], scores[ID]["width"]) for n, s in scores.items()}
save(out, "dinov2.json")
