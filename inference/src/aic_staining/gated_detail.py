"""NAF-inspired feature refinement, not image-space postprocessing.

Reference: Chen et al., Simple Baselines for Image Restoration, ECCV 2022.
https://github.com/megvii-research/NAFNet
Adaptations: 7x7 spatial kernel, two half-resolution feature blocks, nonzero
learnable residual scales (0.1), no external weights or image residual bypass.

MIT License — Copyright (c) 2022 megvii-model
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return F.layer_norm(x.permute(0,2,3,1), (x.shape[1],),
            self.weight, self.bias, eps=1e-6).permute(0,3,1,2)


class GatedDetailBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.norm_spatial = ChannelLayerNorm(channels)
        self.expand_spatial = nn.Conv2d(channels, channels*2, 1)
        self.depthwise = nn.Conv2d(channels*2, channels*2, 7, padding=3, groups=channels*2)
        self.channel_attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels,channels,1))
        self.project_spatial = nn.Conv2d(channels,channels,1)
        self.norm_channel = ChannelLayerNorm(channels)
        self.expand_channel = nn.Conv2d(channels,channels*2,1)
        self.project_channel = nn.Conv2d(channels,channels,1)
        self.spatial_scale = nn.Parameter(torch.full((1,channels,1,1),.1))
        self.channel_scale = nn.Parameter(torch.full((1,channels,1,1),.1))

    @staticmethod
    def gate(x):
        left, right = x.chunk(2,dim=1)
        return left*right

    def forward(self, features):
        spatial = self.gate(self.depthwise(self.expand_spatial(self.norm_spatial(features))))
        spatial = self.project_spatial(spatial*self.channel_attention(spatial))
        mixed = features+self.spatial_scale*spatial
        channel = self.project_channel(self.gate(self.expand_channel(self.norm_channel(mixed))))
        return mixed+self.channel_scale*channel


def build_detail_refiner(settings):
    if settings is None:
        return nn.Identity()
    if settings.get('kind') == 'selective_scale_v1':
        from aic_staining.selective_scale import build_selective_scale
        return build_selective_scale(settings)
    if settings != dict(kind='gated_detail_v1',blocks=2,channels=64,kernel_size=7,initial_scale=.1):
        raise ValueError('Unsupported decoder detail contract')
    return nn.Sequential(GatedDetailBlock(64),GatedDetailBlock(64))
