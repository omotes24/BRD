"""Where the width comes from: networks for CIFAR-10 read while they learn (Fig. 6, Section 5.3, and the figure with all three data sets in
the appendix).

    python experiments/learning.py --network c000 --files init,snapshot_1M,snapshot_2M,snapshot_4M,snapshot_6M,snapshot_8M,snapshot_10M

The networks are those of train/diffusion.py: c000 (images as they are), c050 (half of them with rows and columns exchanged), j100 (their
4 x 4 patches in a new order each time).  'init': the network before training.  Development images, not processed; 10,000 of the training
images of the network.  -> learning/<network>_<file>.json: {score: [mean AUROC, mean FPR95, {set: AUROC}]}
"""

import argparse

from common import *
from brd.models import Denoiser, load

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--network", required=True, help="folder under $BRD_ROOT/ckpt")
p.add_argument("--files", required=True)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()

device, folder = device_of(a.gpu), f"{ROOT}/ckpt/{a.network}"
files = a.files.split(",")
some = next(f for f in sorted(os.listdir(folder)) if f.endswith(".pt"))
checkpoint = torch.load(f"{folder}/{some}", map_location="cpu", weights_only=False)
images = np.sort(np.random.RandomState(0).permutation(checkpoint["train_idx"])[:10000])
sample = to_tensor(array("cifar10_train")[:2], device)
for file in files:
    if file == "init":
        load("own", f"{folder}/{some}", device)  # makes train/ importable
        from unet import EDMNet

        torch.manual_seed(0)
        net = EDMNet(checkpoint["cfg"]).to(device).eval().requires_grad_(False)
        den = Denoiser(lambda y, sigma, net=net: net(y, sigma))
    else:
        den, net = load("own", f"{folder}/{file}.pt", device)
    read_ = Versions(den, net, sample, sigma_of("edmc10"))
    get = lambda x, transform="none": read_versions(read_, x, read_.of_the_paper(), transform, batch=125)
    bank, scores = Bank(*get(take("cifar10_train", images)), device), {}
    for name, array_, indices, transform in rows("development", "edmc10"):
        v, tau = get(take(array_, indices), transform)
        s, logs = bank.score(v, tau), tau.clamp_min(1e-6).log()
        s.update({"width T": logs[:, 0].numpy(), "width S": logs[:, 1:].mean(1).numpy()})
        scores[name] = s
    out = summary(scores, ID_SET["edmc10"])
    log(a.network, file, {k: round(v[0], 1) for k, v in out.items()})
    save(out, f"learning/{a.network}_{file}.json")
