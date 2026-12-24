# BRD: code and results

Code of the paper "BRD: 画像の振れ幅を物差しにする生成モデルの分布外検知" (BRD: Break-Relative Displacement): the detector, CFS as the closest prior detector, every experiment of the paper, the image lists, and the results behind the tables and figures.

```
brd/                the detector
  network.py          one pass of a frozen network -> position v(x) and widths tau_B(x)           (Section 3)
  score.py            hyperbolic distance, score S(x), AUROC, FPR95                               (Section 4)
  models.py           the five generative models as denoisers D(y, sigma)
  data.py             configurations, noise level, image arrays and lists
scripts/            extract.py -> score.py -> evaluate.py: the main comparison
prior_detectors/    cfs.py: CFS and CFS-kNN; slower/: statistics of seven of the eight slower detectors
experiments/        the other experiments, one script each (table below)
other_models/       ADM, EDM2 (512 x 512), DiT, U-ViT, flow matching, VAE                         (Section 6.4)
train/              the networks trained by us: diffusion, flow matching, VAE
data_prep/          from the distributed files to the image arrays
splits/             the image lists of every experiment
configs/            checkpoints, noise schedules and blocks of the five models; blocks of CFS
results/            the numbers of the paper; tables.py prints its tables from them
```

## The detector

For an image x, the network runs once on x + sigma eps, with one noise image eps for all images, together with three broken versions of the image: rows and columns exchanged at the input (T), the places of the feature map shuffled at the entrance of the 8 x 8 stage (S16) and after its first block (S8). Every channel of the blocks from the first one at 8 x 8 to the first decoder block at 16 x 16 gives two numbers, u = arsinh(m / p) and w = log sqrt(m^2 + p^2), with m its mean over the map and p its largest deviation from m. All u and w form the position v(x). The width of the image for a break B is tau_B(x) = |v(x) - v_B(x)|. The distance of two images is

    cosh rho_B(x, x') = 1 + (|v - v'|^2 + (tau - tau')^2) / (2 tau tau'),        rho^2 = mean over the three breaks of rho_B^2,

and the score is S(x) = - sum_k w_k rho_(k)(x), with rho_(k) the distance to the k-th nearest training image and w_k proportional to 1/k. Larger means more in-distribution. Nothing is trained, and no out-of-distribution image is used.

```python
import torch
from brd import data
from brd.score import Bank

device = torch.device("cuda")
net = data.reader("edmc10", device)                                    # the CIFAR-10 model
train = data.kept(50000)                                               # training images that are kept
bank = Bank(*data.read(net, "cifar10_train", train), device)           # their positions and widths
v, tau = data.read_images(net, images)                                 # images: uint8 [n, 32, 32, 3]
score = bank.score(v, tau)["BRD"]                                      # larger = more in-distribution
```

For another network, pass a denoiser `den(y, sigma)`, the module that holds its blocks, two sample images and sigma to `brd.network.Reader`. Its blocks are found by their names (`BLOCK_NAMES` in `network.py`).

## Setup

Python 3 with the packages of `requirements.txt` and a CUDA GPU. The paper used PyTorch 2.5.1 (CUDA 12.1) on an RTX 2080 Ti (11 GB), with fp16 autocast.

Everything lives in one work folder, `$BRD_ROOT` (default `~/brd_work`):

```
$BRD_ROOT/ckpt/        checkpoints, under the file names of configs/models.json
$BRD_ROOT/ext/         third-party code: edm, edm2, improved-diffusion; guided-diffusion, U-ViT for the other models
$BRD_ROOT/data/raw/    distributed files of the data sets
$BRD_ROOT/data/npy/    image arrays, written by data_prep/
$BRD_ROOT/runs/        what the scripts write
```

| in-distribution | key | checkpoint | third-party code |
|---|---|---|---|
| CIFAR-10 | `edmc10` | EDM, unconditional, VP (`edm-cifar10-32x32-uncond-vp.pkl`) | edm |
| SVHN | `l6svhn` | VP-SDE model released with Kamkari et al. (2024) | diffusers |
| CelebA | `dpceleba` | iDDPM model released with DiffPath (Heng et al., 2024) | improved-diffusion |
| ImageNet-64 | `in64` | EDM2-XS, unconditional (`edm2-img64-xs-uncond-2147483-0.100.pkl`) | edm2 |
| FashionMNIST | `fmnist` | trained by us: `python train/diffusion.py --data g32_fmnist_train --out fmnist_s` | edm |

The public weights are used as they are; neither they nor ours are part of this repository. A network trained again will not have identical weights. EDM and EDM2 define modules of the same names, so the two kinds are never loaded in one process.

## Data

Image sets are uint8 arrays `<name>.npy`, [N, H, W, 3] or [N, H, W]. `data_prep/sources.py` lists the folders of the data sets that have to be obtained by hand; the rest is downloaded.

| script | arrays |
|---|---|
| `prep_data.py`, `prep_gray.py`, `make_g32.py`, `make_synthetic.py` | 32 x 32: CIFAR-10, CIFAR-100, SVHN, CelebA, Textures, TinyImageNet, LSUN-fix, ImageNet-fix, ImageNet-32, Places365; grey: FashionMNIST, MNIST, KMNIST, Omniglot, notMNIST; noise and constant images |
| `prep_64.py` | ImageNet-64: ImageNet, SSB-hard, NINCO, iNaturalist, Textures, OpenImage-O (lists of OpenOOD v1.5), Places365, CelebA |
| `prep_newood.py`, `prep_newood3.py`, `prep_eurosat.py` | images from other sources: STL-10, Pets, Aircraft, Caltech-101, Food-101, Flowers-102, GTSRB, SST-2, EuroSAT, ... |
| `prep_256.py`, `lsun_stream.py` | 256 x 256: ImageNet and LSUN |
| `prep_unused.py` | the sets that were not used while the method was made |
| `prep_latents.py` | latents for EDM2 (512 x 512) and DiT |

`splits/<split>/<key>.json` holds rows `[set, array, indices, transform]`; the first row is the in-distribution set.

| split | images per set | used for |
|---|---|---|
| `development` | up to 1,000 | the form of the method; experiments on the width |
| `evaluation` | 2,000 | the main comparison |
| `evaluation_500` | 500 | the comparison with the eight slower detectors |
| `unused_sets` | 500 | 20 pairs with sets that were not used while the method was made |
| `other_sources`, `shared_benchmark`, `other_models` | 1,000 or 2,000; all; 300 to 2,000 | Sections 5.1, 6.3 and 6.4 |

No development image is in `evaluation`, `evaluation_500` or `other_models`. `evaluation` and `evaluation_500` share some images.

## The main comparison

```bash
for m in edmc10 l6svhn dpceleba in64 fmnist; do
  for s in bank evaluation; do python scripts/extract.py --model $m --split $s; done
  python scripts/score.py --model $m --split evaluation
  python prior_detectors/cfs.py --model $m --split evaluation
done
python scripts/evaluate.py --split evaluation --also $BRD_ROOT/runs/scores_cfs/evaluation= --json main.json
```

`main.json` has AUROC, FPR95 and 95 % intervals of every pair, every data set and the mean of the five, for BRD, its parts, and CFS. The average is over the noise seeds 0, 1 and 2.

## The other experiments

| script | content | in the paper | results |
|---|---|---|---|
| `arrangement.py` | patches in other places; the two lengths of Proposition 1 | Figs. 1b and 5, 5.2 | `arrangement.json` |
| `classes.py` | classes of CIFAR-100, similarity measured by DINOv2, digits of SVHN | Fig. 4, 5.1, 7 | `classes.json`, `similarity.json`, `digits.json` |
| `shuffle_all.py` | all images with shuffled patches | 5.2, Table A5 | `shuffle_all.json` |
| `image_statistics.py` | exchanged models; contrast, code length and other statistics | 5.1, 5.2, Tables A4 and A6 | `image_statistics.json` |
| `learning.py` | networks read while they learn, with and without the arrangement | Figs. 6 and A2, 5.3 | `learning.json` |
| `rulers.py` | the same positions with other rulers | Table 1 | `rulers.json` |
| `shared_benchmark.py` | one model for three in-distribution data sets | 6.3, Table A2 | `shared_benchmark.json` |
| `../other_models/run.py`, `cfs.py`, `vae_bound.py` | other generative models | Table 3, Tables A9 and A10 | `other_models.json` |
| `kinds.py` | kind, source and storage as the noise grows | Fig. 7 | `kinds.json` |
| `storage.py` | traces of JPEG and of small files | Fig. 2, 6.5, Table A7 | `storage.json` |
| `noise.py` | 16 times the noise of the rule | 6.5, Tables A3 and A17 | `noise_x16.json` |
| `processed.py` | CIFAR-10-C, CIFAR-10.1, STL-10 | Table A14 | `processed.json` |
| `contamination.py` | out-of-distribution images among the training images that are kept | Table 4 | `contamination.json` |
| `breaks.py` | seventeen ways to break an image | 6.7, Table A13 | `breaks.json` |
| `choices.py` | other numbers of a channel, distances, blocks | 6.7, Table A11 | `choices.json` |
| `settings.py` | noise level, stage | Tables A16 and A18 | `settings.json` |
| `train_images.py` | number of training images | Table A12 | `train_images.json` |
| `dinov2.py` | a network that has seen every kind of image | 7 | `dinov2.json` |
| `time_per_image.py` | milliseconds per image | Table 2 | `time_per_image.json` |

Every script says at its top how it is called, what it needs and what it writes. The 20 pairs of Table A15 come from the main scripts with `--split unused_sets --models edmc10,l6svhn,dpceleba,in64` (`unused_sets.json`).

`python results/tables.py` prints the tables of the paper from `results/`; `python results/tables.py main rulers` prints some of them. The values of the eight slower detectors, for every pair, are in `results/comparison_500.json`.

## Agreement with the code behind the paper

The scripts were written anew from the ones that produced the numbers. They were run again and compared with the stored output (noise seed 0, unless another is named):

| run again | models | agreement |
|---|---|---|
| `extract.py`: positions and widths of 800 images, seeds 0 and 1 | all five | widths within 0.13 %; positions within fp16 rounding |
| `extract.py`, `score.py`: all evaluation images | SVHN, CelebA, ImageNet-64, FashionMNIST | mean AUROC within 0.001 |
| `cfs.py` | the same four | mean AUROC within 0.2; the noise images of CFS are drawn in another order here |
| `evaluate.py` on the stored scores of the seeds 0, 1 and 2 | all five | Tables 2 and A19 with their intervals: equal |
| `rulers.py` | the same four | mean AUROC within 0.001; another image's width within 0.5, since the other images are drawn anew |
| `contamination.py` | SVHN, FashionMNIST | BRD and the position within 0.002 for every pair |
| `settings.py` | FashionMNIST | within 0.03 |
