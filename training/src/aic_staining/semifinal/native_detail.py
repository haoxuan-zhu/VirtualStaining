"""Native and half-resolution DAPI features inside a single image generator.

Uses the existing attributed NAF-inspired feature block. No auxiliary image,
input-image residual, resized input view, or image-space correction is made.
"""
import torch
from torch import nn
from aic_staining.gated_detail import GatedDetailBlock


class NativeDetailPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.native_encoder = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1),
            GatedDetailBlock(32), GatedDetailBlock(32))
        self.half_encoder = nn.Sequential(nn.Conv2d(32, 64, 2, stride=2),
            GatedDetailBlock(64), GatedDetailBlock(64))
        self.half_fusion = nn.Conv2d(128, 64, 1)
        self.native_fusion = nn.Conv2d(64, 32, 1)

    def encode(self, image):
        native = self.native_encoder(image)
        return native, self.half_encoder(native)

    def fuse_half(self, decoded, detail):
        return self.half_fusion(torch.cat((decoded, detail), dim=1))

    def fuse_native(self, decoded, detail):
        return self.native_fusion(torch.cat((decoded, detail), dim=1))
