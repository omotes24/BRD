"""One pass of a frozen network: the positions, the widths and the strengths of an image (Section 3).

A channel of a map is described by two numbers that do not depend on where in the map its values are:

    u = arsinh(m / p)           (Eq. 1)        m   mean of the channel over the map
    w = log sqrt(m^2 + p^2)     (Eq. 2)        p   largest distance of a value of the channel from m

The position of an image collects u and w of every channel of the 8 x 8 stage, that is of the blocks whose maps have 8 x 8
places.  It has four parts: u and w of the blocks of the encoder, u and w of those after it.  The strength of a block is the
mean of log p over its channels (Section 4.3); it is read in every block of the pass.

The arrangement of the image is broken in three ways B:

    T     rows and columns of the input are exchanged
    S16   the places of the map that enters the 8 x 8 stage are shuffled (output of the last 16 x 16 block of the encoder)
    S8    the places of the first map of the 8 x 8 stage are shuffled

The shuffle is one permutation for all images and channels.  The width of a part is how far the break moves it,
tau_B(x) = |v(x) - v_B(x)| (Eq. 3).

The image and its broken versions go through the network in one batch: T from the start, S16 and S8 from their break on.
All of them stop at the end of the 8 x 8 stage; the image alone goes one block further, to the first block of the decoder
at 16 x 16, where the pass stops.  T is an image too, and its own position is kept as well.
"""

import re

import numpy as np
import torch

BREAKS = ("T", "S16", "S8")
PARTS = ("encoder u", "encoder w", "decoder u", "decoder w")
BLOCK_NAMES = [
    r"(^|\.)(enc|dec)\.\d+x\d+_(conv|block\d+|in\d+|up|down)$",  # EDM, EDM2, and the networks trained by us
    r"^(down_blocks\.\d+|mid_block|up_blocks\.\d+)$",  # diffusers UNet2DModel
    r"^(input_blocks\.\d+|middle_block|output_blocks\.\d+)$",  # improved-diffusion, ADM
]


class Stop(Exception):
    """raised after the last block of the pass"""


class Reading:
    """What the pass tells about n images; every field has one row per image.

    v      positions [n, D], the columns in the order of PARTS (columns: how many each part has)
    v_T    positions of the transposed images, or None
    tau    widths [n, breaks, parts]
    z      strengths [n, blocks]
    z_T    strengths of the transposed images: read for the training images only, otherwise None
    """

    FIELDS = ("v", "v_T", "tau", "z", "z_T")

    def __init__(self, v, v_T, tau, z, z_T, columns):
        self.v, self.v_T, self.tau, self.z, self.z_T, self.columns = v, v_T, tau, z, z_T, list(columns)

    def __len__(self):
        return len(self.v)

    def map(self, f):
        return Reading(*[None if x is None else f(x) for x in map(self.__dict__.get, self.FIELDS)], self.columns)

    def __getitem__(self, rows):
        return self.map(lambda x: x[rows])

    def stored(self):
        """on the CPU, the positions in half precision"""
        r = self.map(lambda x: x.cpu())
        r.v, r.v_T = r.v.half(), None if r.v_T is None else r.v_T.half()
        return r

    @property
    def width(self):
        """widths of the whole position, [n, breaks]"""
        return self.tau.norm(dim=2)

    @staticmethod
    def cat(readings):
        fields = [[r.__dict__[k] for r in readings] for k in Reading.FIELDS]
        return Reading(*[None if x[0] is None else torch.cat(x) for x in fields], readings[0].columns)

    def save(self, file, **more):
        fields = {k: self.__dict__[k].numpy() for k in self.FIELDS if self.__dict__[k] is not None}
        np.savez(file, columns=self.columns, **fields, **more)

    @staticmethod
    def load(file):
        f = np.load(file)
        fields = [torch.from_numpy(f[k]) if k in f.files else None for k in Reading.FIELDS]
        return Reading(*fields, f["columns"].tolist())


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


def mean_and_peak(h):
    """m and p of every channel of a map h [n, C, H, W], each [n, C]"""
    low, high, m = h.amin((2, 3)), h.amax((2, 3)), h.mean((2, 3), dtype=torch.float32)
    return m, torch.maximum(high.float() - m, m - low.float()).clamp_min(1e-10)


def coordinates(m, p):
    """u and w (Eqs. 1 and 2)"""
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


def compile_block(module):
    """fuses the small operations of a block (torch.compile); the numbers stay the same up to rounding"""
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = 1024  # one entry for every block and size of the batch; the default is 8
    torch._dynamo.config.accumulated_cache_size_limit = 8192
    module.forward = torch.compile(module.forward, dynamic=False)


class Reader:
    """reading = Reader(den, net, sample, sigma, seed)(x);  Reader(...)(x, training=True) for the training images

    x         images [n, C, H, W] in [-1, 1]
    sigma     level of the noise that is added to them (the network is told this level)
    seed      selects the noise image and the shuffles
    compiled  True: for speed; the numbers stay the same up to rounding.  The blocks are compiled at the first batch of a size,
              which takes a minute or two; a smaller batch is filled up to the size of the largest one so far
    """

    def __init__(self, den, net, sample, sigma, seed=0, breaks=BREAKS, stage=8, compiled=False):
        self.den, self.net, self.sigma, self.seed, self.device = den, net, float(sigma), seed, sample.device
        self.breaks, self.compiled, self.size = [b for b in BREAKS if b in breaks], compiled, 0
        self.noise = True  # False: no noise is added, the network is still told sigma
        self.names, self.resolution, self.channels = list_blocks(den, net, sample)
        blocks, r = range(len(self.names)), self.resolution
        self.first = next(b for b in blocks if r[b] == stage)
        self.last = next(b for b in blocks if b > self.first and r[b] == 2 * stage and side(self.names[b]) == "decoder")
        self.into = max(b for b in blocks if b < self.first and r[b] == 2 * stage)
        self.stage = [b for b in range(self.first, self.last) if r[b] == stage]
        self.half = {b: 0 if side(self.names[b]) == "encoder" else 1 for b in self.stage}
        self.columns = [sum(self.channels[b] for b in self.stage if self.half[b] == h) for h in (0, 0, 1, 1)]
        self.D = sum(self.columns)
        self.shuffled_after = {b for k, b in (("S16", self.into), ("S8", self.first)) if k in self.breaks}
        self.kept = {}  # noise images and permutations
        self.layout = torch.channels_last if compiled else torch.contiguous_format  # of the maps in memory
        net.to(memory_format=self.layout)
        self._attach()

    def _attach(self):
        modules = dict(self.net.named_modules())
        for b in range(self.last + 1):
            if self.compiled:
                compile_block(modules[self.names[b]])
            modules[self.names[b]].register_forward_pre_hook(self._same_length, with_kwargs=True)
            modules[self.names[b]].register_forward_hook(self._after(b))

    def noise_image(self, shape):
        if (shape, self.seed) not in self.kept:
            self.kept[shape, self.seed] = shared_noise(shape, self.seed, self.device)
        return self.kept[shape, self.seed]

    def shuffle(self, h, seed=None):
        """the places of the map h in another order, the same for all images and channels"""
        places, seed = h.shape[-1] * h.shape[-2], self.seed if seed is None else seed
        if (places, seed) not in self.kept:
            order = np.random.RandomState(seed).permutation(places)
            self.kept[places, seed] = torch.from_numpy(order).to(self.device)
        return h.flatten(2)[:, :, self.kept[places, seed]].view(h.shape).contiguous(memory_format=self.layout)

    def _same_length(self, module, args, kwargs):
        """before a block: the embedding of the noise level gets as many rows as the batch, whose length changes"""
        n = len(args[0] if args else kwargs["hidden_states"])

        def fit(e):
            other = torch.is_tensor(e) and e.ndim == 2 and len(e) != n
            return e[:1].expand(n, *e.shape[1:]) if other else e

        return tuple(fit(a) for a in args), {k: fit(a) for k, a in kwargs.items()}

    def _after(self, b):
        def hook(module, inputs, out):
            h, n, go_on = output(out), self.n, self.go_on
            if b in self.half:
                m, p = mean_and_peak(h)
                k = len(h) // n - 1  # broken versions in the batch by now; the others have not moved yet
                for part, c in enumerate(coordinates(m, p), 2 * self.half[b]):
                    self.v[part].append(c[: self.whole * n])
                    if k:
                        self.tau2[:k, :, part] += (c[n:].view(k, n, -1) - c[:n]).pow_(2).sum(2)
            elif self.resolution[b] > 1:
                m, p = mean_and_peak(h[:go_on])
            if self.resolution[b] > 1:  # a map of one place has no largest distance
                self.z.append(p[:go_on].log().mean(1))
            if b == self.last:
                raise Stop()
            if b in self.shuffled_after:  # one more version from here on: the image, with this map shuffled
                more = lambda h: torch.cat([h, self.shuffle(h[:n])])
                return on_maps(out, more, lambda h: torch.cat([h, h[:n]]))
            if b == self.stage[-1]:
                return on_maps(out, lambda h: h[:go_on], lambda h: h[:go_on])

        return hook

    def _cat_with_skips(self, cat):
        """torch.cat during the pass: a skip map gets the rows of the versions that are in the batch now"""

        def fit(tensors, dim=0, **kwargs):
            if dim == 1 and torch.is_tensor(tensors[0]) and len({len(t) for t in tensors}) > 1:
                m = len(tensors[0])
                tensors = [t[:m] if len(t) >= m else cat([t] + [t[: self.n]] * ((m - len(t)) // self.n)) for t in tensors]
            return cat(tensors, dim, **kwargs)

        return fit

    @torch.no_grad()
    def __call__(self, x, training=False):
        asked = len(x)
        if self.compiled:
            self.size = max(self.size, asked)
            x = torch.cat([x, x[-1:].expand(self.size - asked, *x.shape[1:])]) if asked < self.size else x
        self.n, self.whole = len(x), 1 + ("T" in self.breaks)  # whole: the versions that are images themselves
        self.go_on = self.n * (self.whole if training else 1)  # rows that go on after the 8 x 8 stage
        self.v, self.z, cat = [[] for _ in PARTS], [], torch.cat
        self.tau2 = torch.zeros(len(self.breaks), self.n, len(PARTS), device=self.device)
        y = torch.cat([x, x.transpose(2, 3)]) if "T" in self.breaks else x
        if self.noise:
            y = y + self.sigma * self.noise_image(tuple(x.shape[1:]))
        torch.cat = self._cat_with_skips(cat)
        try:
            self.den(y.contiguous(memory_format=self.layout), self.sigma)
        except Stop:
            pass
        finally:
            torch.cat = cat
        v, z, n = torch.cat([torch.cat(c, 1) for c in self.v], 1), torch.stack(self.z, 1), self.n
        self.v = self.z = None
        reading = Reading(
            v[:n], v[n:] if len(v) > n else None, self.tau2.transpose(0, 1).sqrt(), z[:n], z[n:] if len(z) > n else None, self.columns
        )
        return reading[:asked] if asked < n else reading
