"""One pass of a frozen network: the position v(x) of an image and its widths tau_B(x) (Section 3).

A channel of a block is described by two numbers that do not depend on where in the map its values are:

    w = log sqrt(m^2 + p^2)     (Eq. 1)        m   mean of the channel over the map
    u = arsinh(m / p)           (Eq. 2)        p   largest distance of a value of the channel from m

The position v(x) collects u and w of every channel of the blocks from the first one at 8 x 8 to the first one of the
decoder at 16 x 16, where the pass stops.  The arrangement of the image is broken in three ways B:

    T     rows and columns of the input are exchanged
    S16   the places of the map that enters the 8 x 8 stage are shuffled (output of the last 16 x 16 block of the encoder)
    S8    the places of the first map of the 8 x 8 stage are shuffled

The shuffle is one permutation for all images and channels.  The width is tau_B(x) = |v(x) - v_B(x)| (Eq. 3).

The image and its broken versions go through the network in one batch: T from the start, S16 and S8 from their break on.
"""

import re

import numpy as np
import torch

BREAKS = ("T", "S16", "S8")
BLOCK_NAMES = [
    r"(^|\.)(enc|dec)\.\d+x\d+_(conv|block\d+|in\d+|up|down)$",  # EDM, EDM2, and the networks trained by us
    r"^(down_blocks\.\d+|mid_block|up_blocks\.\d+)$",  # diffusers UNet2DModel
    r"^(input_blocks\.\d+|middle_block|output_blocks\.\d+)$",  # improved-diffusion, ADM
]


class Stop(Exception):
    """raised after the last block that is read"""


def side(name):
    if re.search(r"(^|\.)enc\.", name) or name.startswith(("down_blocks", "input_blocks")):
        return "encoder"
    if re.search(r"(^|\.)dec\.", name) or name.startswith(("up_blocks", "output_blocks")):
        return "decoder"
    return "middle"


def shared_noise(shape, seed, device):
    """the noise image of a noise seed, the same for every image"""
    generator = torch.Generator(device="cpu").manual_seed(int(seed) * 1000003)
    return torch.randn([1] + list(shape), generator=generator).to(device)


def coordinates(h):
    """map h [n, C, H, W] -> u [n, C], w [n, C] (Eqs. 1 and 2)"""
    h = h.float()
    m = h.mean((2, 3))
    p = (h - m[:, :, None, None]).abs().amax((2, 3)).clamp_min(1e-10)
    return torch.asinh(m / p), 0.5 * (m**2 + p**2).log()


def output(o):
    """the map of a block; diffusers blocks return (map, maps for the skip connections)"""
    return o[0] if isinstance(o, (tuple, list)) else o


def on_maps(o, fn, fn_other):
    """fn on the map of a block and on its last skip map (the same map), fn_other on the skip maps before it"""
    if not isinstance(o, (tuple, list)):
        return fn(o)
    skips = tuple(fn(h) if j == len(o[1]) - 1 else fn_other(h) for j, h in enumerate(o[1]))
    return (fn(o[0]), skips) + tuple(o[2:])


@torch.no_grad()
def list_blocks(den, net, sample):
    """names of the blocks in the order of the pass, resolution and channels of their maps, from a pass of two images"""
    names, resolution, channels, handles = [], [], [], []

    def look(name):
        def hook(module, inputs, out):
            h = output(out)
            if torch.is_tensor(h) and h.ndim == 4 and name not in names:
                names.append(name)
                resolution.append(h.shape[-1])
                channels.append(h.shape[1])

        return hook

    for name, module in net.named_modules():
        if any(re.search(p, name) for p in BLOCK_NAMES):
            handles.append(module.register_forward_hook(look(name)))
    den(sample[:2], 0.2)
    for handle in handles:
        handle.remove()
    return names, resolution, channels


class Reader:
    """v, tau = Reader(den, net, sample, sigma, seed)(x)

    x       images [n, C, H, W] in [-1, 1]
    sigma   level of the noise added to them (the network is told this level)
    seed    selects the noise image and the shuffles
    v       positions [n, D]
    tau     widths [n, 3], in the order T, S16, S8
    """

    def __init__(self, den, net, sample, sigma, seed=0, breaks=BREAKS, stage=8):
        self.den, self.net, self.sigma, self.seed, self.device = den, net, float(sigma), seed, sample.device
        self.breaks = [b for b in BREAKS if b in breaks]
        self.noise = True  # False: no noise is added, the network is still told sigma
        self.names, self.resolution, self.channels = list_blocks(den, net, sample)
        n = len(self.names)
        self.first = next(b for b in range(n) if self.resolution[b] == stage)
        self.last = next(
            b for b in range(self.first + 1, n) if side(self.names[b]) == "decoder" and self.resolution[b] == 2 * stage
        )
        self.into = max(b for b in range(self.first) if self.resolution[b] == 2 * stage)
        self.read = [b for b in range(self.first, self.last + 1) if self.resolution[b] >= stage]
        self.D = 2 * sum(self.channels[b] for b in self.read)
        self.shuffled_after = {b for k, b in (("S16", self.into), ("S8", self.first)) if k in self.breaks}
        self.permutations = {}
        self._attach()

    def _attach(self):
        modules = dict(self.net.named_modules())
        for b in range(self.last + 1):
            modules[self.names[b]].register_forward_pre_hook(self._same_length, with_kwargs=True)
            modules[self.names[b]].register_forward_hook(self._after(b))

    def shuffle(self, h, seed=None):
        """the places of the map h in another order, the same for all images and channels"""
        places, seed = h.shape[-1] * h.shape[-2], self.seed if seed is None else seed
        if (places, seed) not in self.permutations:
            order = np.random.RandomState(seed).permutation(places)
            self.permutations[places, seed] = torch.from_numpy(order).to(self.device)
        return h.flatten(2)[:, :, self.permutations[places, seed]].view(h.shape)

    def _same_length(self, module, args, kwargs):
        """before a block: the embedding of the noise level gets as many rows as the batch, which grows at the breaks"""
        n = len(args[0] if args else kwargs["hidden_states"])

        def fit(e):
            grow = torch.is_tensor(e) and e.ndim == 2 and len(e) != n
            return e[:1].expand(n, *e.shape[1:]) if grow else e

        return tuple(fit(a) for a in args), {k: fit(a) for k, a in kwargs.items()}

    def _after(self, b):
        def hook(module, inputs, out):
            n = self.n
            if b in self.read:
                u, w = coordinates(output(out))
                self.v.append(torch.cat([u[:n], w[:n]], 1))
                k = len(u) // n - 1  # broken versions in the batch so far; the others have not moved yet
                if k:
                    du = (u[n:].view(k, n, -1) - u[:n]).pow(2).sum(2)
                    dw = (w[n:].view(k, n, -1) - w[:n]).pow(2).sum(2)
                    self.tau2[:, :k] += (du + dw).T
            if b == self.last:
                raise Stop()
            if b in self.shuffled_after:  # one more version from here on: the image, with this map shuffled
                return on_maps(
                    out,
                    lambda h: torch.cat([h, self.shuffle(h[:n])]),
                    lambda h: torch.cat([h, h[:n]]),
                )

        return hook

    def _cat_with_skips(self, cat):
        """torch.cat during the pass: a skip map kept from before a break gets the rows of the versions born since"""

        def grow(tensors, dim=0, **kwargs):
            if dim == 1 and torch.is_tensor(tensors[0]) and len({len(t) for t in tensors}) > 1:
                m = max(len(t) for t in tensors)
                tensors = [cat([t] + [t[: self.n]] * ((m - len(t)) // self.n)) for t in tensors]
            return cat(tensors, dim, **kwargs)

        return grow

    @torch.no_grad()
    def __call__(self, x):
        self.n, self.v, cat = len(x), [], torch.cat
        self.tau2 = torch.zeros(self.n, len(self.breaks), device=self.device)
        eps = shared_noise(x.shape[1:], self.seed, self.device)
        y = torch.cat([x, x.transpose(2, 3)]) if "T" in self.breaks else x
        y = y + self.sigma * eps if self.noise else y
        torch.cat = self._cat_with_skips(cat)
        try:
            self.den(y, self.sigma)
        except Stop:
            pass
        finally:
            torch.cat = cat
        return torch.cat(self.v, 1), self.tau2.clamp_min(1e-12).sqrt()
