"""Which images have a long width: the classes of CIFAR-100 for the CIFAR-10 model (Fig. 4, Section 5.1) and the digits of SVHN (Section 7).

    python experiments/classes.py --classes          -> classes.json: {class: [relative width (measured), AUROC of BELR, of the measured
                                                        width, of the position, relative width from the position]}
    python experiments/classes.py --similarity       -> similarity.json: rank correlations with a similarity measured by DINOv2
    python experiments/classes.py --similarity --noise 16      the same at 16 times the noise of the rule -> similarity_x16.json
    python experiments/classes.py --digits           -> digits.json: {digit: [AUROC of the upside-down images, their number]}

--classes and --similarity use all 10,000 test images of CIFAR-100 (100 per class) and of CIFAR-10, the 50,000 (--noise: 10,000) training
images, and noise seed 0.  --digits: the mean of the AUROC over the noise seeds, from the scores of the evaluation split.  The labels are the
arrays cifar100_test_y and svhn_test_y.

Similarity of an image to the training images: mean cosine similarity to its 10 nearest training images in the features (class token) of
DINOv2 ViT-B/14, images enlarged to 224 x 224.  The intervals come from drawing the 100 classes anew.  'auroc': CIFAR-100 against the test
images of CIFAR-10, by the scores of BELR and by this similarity.
"""

import argparse

import torch.nn.functional as F
from scipy.stats import spearmanr

from common import *

NAMES = """apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus butterfly camel can castle caterpillar
cattle chair chimpanzee clock cloud cockroach couch crab crocodile cup dinosaur dolphin elephant flatfish forest fox girl hamster house
kangaroo keyboard lamp lawn_mower leopard lion lizard lobster man maple_tree motorcycle mountain mouse mushroom oak_tree orange orchid
otter palm_tree pear pickup_truck pine_tree plain plate poppy porcupine possum rabbit raccoon ray road rocket rose sea seal shark shrew
skunk skyscraper snail snake spider squirrel streetcar sunflower sweet_pepper table tank telephone television tiger tractor train trout
tulip turtle wardrobe whale willow_tree wolf woman worm""".split()

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--classes", action="store_true")
p.add_argument("--similarity", action="store_true")
p.add_argument("--digits", action="store_true")
p.add_argument("--noise", type=float, default=1.0, help="times the noise of the rule")
p.add_argument("--seeds", default="0,1,2", help="noise seeds for --digits")
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device = device_of(a.gpu)


def cifar100_scores():
    """scores of the in-distribution images and of all test images of CIFAR-100"""
    key = "edmc10"
    net = reader(key, device, sigma=a.noise * sigma_of(key))
    if a.noise == 1:
        bank = Bank(stored("bank", 0, key, "bank"), device)
    else:
        bank = Bank(read_images(net, take(CONFIG[key]["train"], some_kept(key)), training=True), device)
    return [score(bank, read_images(net, np.asarray(array(n)), measure=True)) for n in ("cifar10_test", "cifar100_test")]


@torch.no_grad()
def dinov2(images, batch=100):
    """class token of DINOv2 ViT-B/14, unit length"""
    if not hasattr(dinov2, "net"):
        dinov2.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    out = []
    for i in range(0, len(images), batch):
        x = (to_tensor(images[i : i + batch], device) + 1) / 2
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(F.normalize(dinov2.net((x - mean) / std).float(), dim=1))
    return torch.cat(out)


if a.classes or a.similarity:
    s_id, s = cifar100_scores()
    y = array("cifar100_test_y")
    medians = lambda values: np.array([np.median(values[y == c]) for c in range(100)])
if a.classes:
    out = {}
    for c, name in enumerate(NAMES):
        k = y == c
        aurocs = [auroc(s_id[m], s[m][k]) for m in ("BELR", "measured width", "position")]
        widths = [relative_width(s[m][k], s_id[m]) for m in ("measured width", "width")]
        out[name] = [widths[0], *aurocs, widths[1]]
    save(out, "classes.json")
    longest = sorted(out, key=lambda c: -out[c][0])
    print("longest", longest[:10], "\nshortest", longest[:-11:-1])
if a.similarity:
    train = dinov2(array("cifar10_train"))
    similarity = lambda n: torch.cat([(q @ train.T).topk(10, 1)[0].mean(1) for q in dinov2(array(n)).split(1000)]).cpu().numpy()
    similar = similarity("cifar100_test")
    of_class, draw, resampled = medians(similar), np.random.RandomState(0), []
    of_score = {k: medians(s[k]) for k in ("measured width", "width", "position", "BELR")}
    for _ in range(2000):
        i = draw.randint(0, 100, 100)
        r = {k: spearmanr(of_score[k][i], of_class[i])[0] for k in of_score}
        resampled.append([r["measured width"], r["position"], r["measured width"] - r["position"]])
    low_high = np.percentile(np.array(resampled), [2.5, 97.5], axis=0).T.tolist()
    out = dict(
        classes={k: float(spearmanr(m, of_class)[0]) for k, m in of_score.items()},
        interval=dict(zip(("measured width", "position", "difference"), low_high)),
        auroc={**{k: auroc(s_id[k], s[k]) for k in s}, "similarity": auroc(similarity("cifar10_test"), similar)},
    )
    save(out, "similarity.json" if a.noise == 1 else f"similarity_x{a.noise:g}.json")
    log(out)
if a.digits:
    flipped = next(r for r in split("evaluation", "l6svhn") if r[0] == "svhn_test__vflip")
    digit, out = array("svhn_test_y")[np.asarray(flipped[2])], {}
    files = [np.load(f"{RUNS}/scores/evaluation/l6svhn_s{s}.npz") for s in a.seeds.split(",")]
    for d in range(10):
        values = [auroc(z["svhn_test|BELR"], z["svhn_test__vflip|BELR"][digit == d]) for z in files]
        out[d] = [float(np.mean(values)), int((digit == d).sum())]
    save(out, "digits.json")
    log({d: round(v[0], 1) for d, v in out.items()})
