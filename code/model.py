"""U-Net eps_theta(x_t, t) for the DDPM: input and output are images of the same shape, t is the timestep.

Layout (for channel_mult of length L):

    conv_in -> [ResBlock x num_res_blocks (+ attention) -> Downsample] x L -> middle
            -> [concat skip -> ResBlock x (num_res_blocks + 1) (+ attention) -> Upsample] x L -> conv_out

Every ResBlock gets t as a per-channel bias computed from a sinusoidal embedding of t, as in the DDPM paper.
Self-attention is optional and only used at the feature-map sizes listed in `attn_resolutions`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_norm(channels):
    """GroupNorm with the largest group count (<= 32) that divides the number of channels."""
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)


def timestep_embedding(t, dim, max_period=10_000.0):
    """Sinusoidal embedding of the timestep. t: (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    angles = t.float()[:, None] * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class ResBlock(nn.Module):
    """As in the DDPM paper: the timestep embedding is added to the features as a per-channel bias."""

    def __init__(self, in_ch, out_ch, emb_dim, dropout=0.0):
        super().__init__()
        self.norm1 = group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch)
        self.norm2 = group_norm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)  # the block starts as the identity (on the skip path)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention over all pixels of the feature map (cost grows with (H*W)^2)."""

    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.norm = group_norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv.transpose(-1, -2).unbind(1)  # each (b, heads, h*w, head_dim)
        out = F.scaled_dot_product_attention(q, k, v)  # (b, heads, h*w, head_dim)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


def downsample(channels):
    """Halve the resolution with a strided convolution."""
    return nn.Conv2d(channels, channels, 3, stride=2, padding=1)


def upsample(channels):
    """Double the resolution: nearest-neighbour upsampling, then a convolution."""
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(channels, channels, 3, padding=1))


class EmbSequential(nn.Sequential):
    """Sequential that passes the noise embedding to the ResBlocks only."""

    def forward(self, x, emb):
        for layer in self:
            x = layer(x, emb) if isinstance(layer, ResBlock) else layer(x)
        return x


class UNet(nn.Module):
    """eps_theta(x_t, t).

    Args:
        image_size: side length of the (square) input; needed to know where attention applies.
        base_channels, channel_mult: channels at level i are base_channels * channel_mult[i].
            Each level except the last halves the resolution.
        num_res_blocks: ResBlocks per level on the way down (one more on the way up).
        attn_resolutions: feature-map side lengths at which to use self-attention. Empty = purely
            convolutional. The middle block uses attention iff the lowest resolution is listed.
        dropout: inside the ResBlocks.
    """

    def __init__(
        self,
        image_size=256,
        in_channels=1,
        out_channels=1,
        base_channels=64,
        channel_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_resolutions=(),
        num_heads=4,
        dropout=0.0,
    ):
        super().__init__()
        self.t_dim = base_channels
        emb_dim = 4 * base_channels
        self.embed = nn.Sequential(nn.Linear(self.t_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))

        def attn(ch, res):
            return [SelfAttention(ch, num_heads)] if res in attn_resolutions else []

        self.conv_in = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Down path. `skip_chs` records the channels of every tensor the up path will concatenate.
        self.down = nn.ModuleList()
        skip_chs = [base_channels]
        cur, res = base_channels, image_size
        for level, mult in enumerate(channel_mult):
            out = base_channels * mult
            for _ in range(num_res_blocks):
                self.down.append(EmbSequential(ResBlock(cur, out, emb_dim, dropout), *attn(out, res)))
                cur = out
                skip_chs.append(cur)
            if level != len(channel_mult) - 1:
                self.down.append(EmbSequential(downsample(cur)))
                skip_chs.append(cur)
                res //= 2

        self.mid = EmbSequential(
            ResBlock(cur, cur, emb_dim, dropout), *attn(cur, res), ResBlock(cur, cur, emb_dim, dropout)
        )

        # Up path.
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            out = base_channels * mult
            for i in range(num_res_blocks + 1):
                layers = [ResBlock(cur + skip_chs.pop(), out, emb_dim, dropout), *attn(out, res)]
                cur = out
                if level != 0 and i == num_res_blocks:
                    layers.append(upsample(cur))
                    res *= 2
                self.up.append(EmbSequential(*layers))
        assert not skip_chs

        self.norm_out = group_norm(cur)
        self.conv_out = nn.Conv2d(cur, out_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)  # output starts at zero
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t):
        """x: (B, C, H, W); t: (B,) timesteps."""
        emb = self.embed(timestep_embedding(t, self.t_dim))

        h = self.conv_in(x)
        skips = [h]
        for layer in self.down:
            h = layer(h, emb)
            skips.append(h)
        h = self.mid(h, emb)
        for layer in self.up:
            h = layer(torch.cat([h, skips.pop()], dim=1), emb)
        return self.conv_out(F.silu(self.norm_out(h)))


# ----------------------------------------------------------------------------------------------------
# Size registry. Add entries here; train.py selects one with --size <name>.
# ----------------------------------------------------------------------------------------------------
# Levels for 256x256 input with 5 entries in channel_mult: 256, 128, 64, 32, 16 pixels.
UNET_CONFIGS = {
    "small_unet": dict(base_channels=32, channel_mult=(1, 2, 2, 4, 4), num_res_blocks=1, dropout=0.1),
    "medium_unet": dict(base_channels=64, channel_mult=(1, 2, 3, 4, 4), num_res_blocks=2, dropout=0.1),
}


def build_unet(size, image_size=256, attn_resolutions=None, **overrides):
    """Build a registered U-Net. `attn_resolutions` and any other argument override the registry entry."""
    if size not in UNET_CONFIGS:
        raise ValueError(f"unknown size {size!r}; choose from {sorted(UNET_CONFIGS)}")
    cfg = {**UNET_CONFIGS[size], **overrides}
    if attn_resolutions is not None:
        cfg["attn_resolutions"] = tuple(attn_resolutions)
    return UNet(image_size=image_size, **cfg)


def num_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
