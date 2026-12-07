"""Multi-scale restoration features, not image-space postprocessing.

Independently implemented from Restormer's MDTA/GDFN equations (CVPR 2022,
https://arxiv.org/abs/2111.09881). Keeps this project's encoder, spatial
upsampling, marker conditioning and output heads. No input-image residual.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from aic_staining.gated_detail import ChannelLayerNorm

SETTINGS = dict(kind='multiscale_restormer_v1', channels=[256, 128, 64],
                blocks=[2, 2, 2], heads=[4, 4, 4], expansion=2.0,
                activation_checkpointing=True)
HYBRID_SETTINGS = dict(SETTINGS, kind='hybrid_local_restoration_v1',
                       local_kernel=3, local_groups=8, fusion='pixel_channel_sigmoid')
DEEP_HYBRID_SETTINGS = dict(HYBRID_SETTINGS, kind='hybrid_local_restoration_deep_v1',
                            blocks=[4, 4, 2])
WINDOW_HYBRID_SETTINGS = dict(HYBRID_SETTINGS, kind='hybrid_local_window_v1',
                              window_size=8, shifts=[0, 4], spatial_stages=[0, 1])
CONTEXT_HYBRID_SETTINGS = dict(HYBRID_SETTINGS, kind='hybrid_local_restoration_context_gate_v1',
    fusion_context=dict(reduction=4, spatial_kernel=3, global_pool='mean',
                        normalization='channel_layernorm', output_init='zero'))
PREFIXES = ('decoder3', 'decoder2', 'final_mid_block')


class ChannelAttention(nn.Module):
    """Attention matrix is B x heads x channels/head x channels/head."""
    def __init__(self, channels, heads):
        super().__init__()
        if heads < 1 or channels % heads:
            raise ValueError('Channels must be divisible by positive heads')
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.spatial = nn.Conv2d(3 * channels, 3 * channels, 3, padding=1,
                                 groups=3 * channels, bias=False)
        self.project = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        batch, channels, height, width = x.shape
        q, k, v = (t.reshape(batch, self.heads, channels // self.heads, height * width)
                   for t in self.spatial(self.qkv(x)).chunk(3, dim=1))
        # Accumulate long spatial-vector norms in FP32 under bf16 autocast.
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(v.dtype)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(v.dtype)
        attention = ((q @ k.transpose(-2, -1)).float() * self.temperature).softmax(dim=-1)
        output = (attention.to(v.dtype) @ v).reshape(batch, channels, height, width)
        return self.project(output)


class GatedFeedForward(nn.Module):
    def __init__(self, channels, expansion):
        super().__init__()
        hidden = int(channels * expansion)
        self.expand = nn.Conv2d(channels, 2 * hidden, 1, bias=False)
        self.spatial = nn.Conv2d(2 * hidden, 2 * hidden, 3, padding=1,
                                 groups=2 * hidden, bias=False)
        self.project = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, x):
        value, gate = self.spatial(self.expand(x)).chunk(2, dim=1)
        return self.project(F.gelu(value) * gate)


class RestorationBlock(nn.Module):
    def __init__(self, channels, heads, expansion=2., attention=None):
        super().__init__()
        self.norm_attention = ChannelLayerNorm(channels)
        self.attention = ChannelAttention(channels, heads) if attention is None else attention
        self.norm_feedforward = ChannelLayerNorm(channels)
        self.feedforward = GatedFeedForward(channels, expansion)

    def forward(self, x):
        x = x + self.attention(self.norm_attention(x))
        return x + self.feedforward(self.norm_feedforward(x))


class RestorationStack(nn.Module):
    def __init__(self, channels, heads, blocks=2, expansion=2., checkpointing=True):
        super().__init__()
        self.blocks = nn.ModuleList(RestorationBlock(channels, heads, expansion) for _ in range(blocks))
        self.checkpointing = checkpointing

    def forward(self, x):
        for block in self.blocks:
            if self.checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


class RestorationDecoderBlock(nn.Module):
    def __init__(self, input_channels, skip_channels, output_channels, heads, blocks,
                 expansion, checkpointing, stack_type=RestorationStack):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(input_channels, output_channels, 2, stride=2)
        self.fuse = nn.Conv2d(output_channels + skip_channels, output_channels, 1, bias=False)
        self.restore = stack_type(output_channels, heads, blocks, expansion, checkpointing)

    def forward(self, x, skip):
        up = self.upsample(x)
        if up.shape[-2:] != skip.shape[-2:]:
            raise ValueError('Restoration skip geometry mismatch')
        return self.restore(self.fuse(torch.cat((up, skip), dim=1)))


class HybridRestorationStack(nn.Module):
    """Two feature paths inside one decoder; one shared downstream image head.

    Both paths start from the same features and are trained together from the
    public-backbone initialization. No independently trained model is loaded.
    """
    def __init__(self, channels, heads, blocks=2, expansion=2., checkpointing=True,
                 restoration_stack=RestorationStack):
        super().__init__()
        if channels % 8:
            raise ValueError('Hybrid local branch requires channels divisible by eight')
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels), nn.SiLU(),
        )
        self.restore = restoration_stack(channels, heads, blocks, expansion, checkpointing)
        self.gate = nn.Conv2d(2 * channels, channels, 1)
        self.checkpointing = checkpointing

    def forward(self, x):
        if self.checkpointing and self.training and torch.is_grad_enabled():
            local = checkpoint(self.local, x, use_reentrant=False)
        else:
            local = self.local(x)
        restored = self.restore(x)
        gate = self.gate(torch.cat((local, restored), dim=1)).sigmoid()
        return gate * local + (1. - gate) * restored


class WindowRestorationStack(RestorationStack):
    def __init__(self, channels, heads, blocks=2, expansion=2., checkpointing=True):
        nn.Module.__init__(self)
        from aic_staining.window_attention import WindowAttention
        if blocks != 2:
            raise ValueError('Window study retains exactly two blocks per stage')
        self.blocks = nn.ModuleList(RestorationBlock(channels, heads, expansion,
            attention=WindowAttention(channels, heads, window=8, shift=shift)) for shift in (0, 4))
        self.checkpointing = checkpointing


class WindowHybridStack(HybridRestorationStack):
    def __init__(self, channels, heads, blocks=2, expansion=2., checkpointing=True):
        super().__init__(channels, heads, blocks, expansion, checkpointing,
                         restoration_stack=WindowRestorationStack)


def install_restoration_decoder(model, settings):
    if settings not in (SETTINGS, HYBRID_SETTINGS, DEEP_HYBRID_SETTINGS, WINDOW_HYBRID_SETTINGS, CONTEXT_HYBRID_SETTINGS):
        raise ValueError('Unsupported restoration decoder contract')
    channels, heads, blocks = (settings[k] for k in ('channels', 'heads', 'blocks'))
    kw = dict(expansion=settings['expansion'], checkpointing=settings['activation_checkpointing'])
    stack = RestorationStack if settings == SETTINGS else HybridRestorationStack
    mid_stack = stack
    if settings == WINDOW_HYBRID_SETTINGS:
        stack = WindowHybridStack
    model.decoder3 = RestorationDecoderBlock(512, 384, channels[0], heads[0], blocks[0], stack_type=stack, **kw)
    model.decoder2 = RestorationDecoderBlock(channels[0], 192, channels[1], heads[1], blocks[1], stack_type=stack, **kw)
    model.final_mid_block = mid_stack(channels[2], heads[2], blocks[2], **kw)
    if settings == CONTEXT_HYBRID_SETTINGS:
        from aic_staining.fusion_context import ContextFusionGate, CONTEXT_SETTINGS
        assert settings['fusion_context'] == CONTEXT_SETTINGS
        for stack, width in zip((model.decoder3.restore, model.decoder2.restore, model.final_mid_block), channels):
            stack.gate = ContextFusionGate(width)


def restoration_parameters(model):
    return {n: p for n, p in model.named_parameters() if n.split('.')[0] in PREFIXES}
