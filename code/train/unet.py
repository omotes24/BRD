"""The U-Net of the networks trained by us: SongUNet (DDPM++) of the EDM code with EDM preconditioning."""

import os
import sys

import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from belr.models import third_party

third_party("edm")
from training.networks import SongUNet  # noqa: E402  (of the EDM code)

PRESETS = {  # channels, multipliers per resolution, blocks per resolution, resolutions with attention
    "s": (96, [1, 2, 2, 2], 2, [16]),
}


def song_unet(cfg):
    channels, multipliers, blocks, attention = PRESETS[cfg["arch"]]
    return SongUNet(
        img_resolution=cfg["res"],
        in_channels=cfg["ch"],
        out_channels=cfg["ch"],
        label_dim=0,
        augment_dim=0,
        model_channels=channels,
        channel_mult=multipliers,
        channel_mult_emb=4,
        num_blocks=blocks,
        attn_resolutions=attention,
        dropout=cfg["dropout"],
        label_dropout=0,
        embedding_type="positional",
        channel_mult_noise=1,
        encoder_type="standard",
        decoder_type="standard",
        resample_filter=[1, 1],
    )


class EDMNet(torch.nn.Module):
    """D(y, sigma) = c_skip y + c_out F(c_in y, log(sigma) / 4)"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.sigma_data, self.fp16 = dict(cfg), cfg.get("sigma_data", 0.5), cfg.get("fp16", True)
        self.unet = song_unet(cfg)

    def forward(self, y, sigma):
        s, d = sigma.reshape(-1, 1, 1, 1).float(), self.sigma_data
        c_skip, c_out = d**2 / (s**2 + d**2), s * d / (s**2 + d**2).sqrt()
        c_in, c_noise = 1 / (d**2 + s**2).sqrt(), s.log() / 4
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            f = self.unet(c_in * y, c_noise.flatten(), class_labels=None, augment_labels=None)
        return c_skip * y + c_out * f.float()
