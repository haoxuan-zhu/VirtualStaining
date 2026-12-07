"""Dense ConvNeXt V2-Tiny encoder, with exact official checkpoint names.

Adapted from Meta's MIT-licensed ConvNeXt-V2 implementation (CVPR 2023).
See licenses/convnext-v2-LICENSE.txt; public weights retain CC-BY-NC terms.
No masked/sparse pretraining, external images or extra runtime dependency.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import StochasticDepth

from .contracts import require


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, value):
        mean = value.mean(1, keepdim=True)
        variance = (value - mean).square().mean(1, keepdim=True)
        normalized = (value - mean) / torch.sqrt(variance + 1e-6)
        return normalized * self.weight[:, None, None] + self.bias[:, None, None]


class GlobalResponseNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, channels))

    def forward(self, value):
        response = torch.linalg.vector_norm(value, ord=2, dim=(1, 2), keepdim=True)
        relative = response / (response.mean(dim=-1, keepdim=True) + 1e-6)
        return value + self.gamma * (value * relative) + self.beta


class V2Block(nn.Module):
    def __init__(self, channels, drop_path):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, 4 * channels)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(4 * channels)
        self.pwconv2 = nn.Linear(4 * channels, channels)
        self.drop_path = StochasticDepth(drop_path, mode='row')

    def forward(self, value):
        hidden = self.dwconv(value).permute(0, 2, 3, 1)
        hidden = self.pwconv2(self.grn(self.act(self.pwconv1(self.norm(hidden)))))
        return value + self.drop_path(hidden.permute(0, 3, 1, 2))


def tiny_features(drop_path):
    """Return the same eight feature slots consumed by the shared decoder."""
    widths, depths = (96, 192, 384, 768), (3, 3, 9, 3)
    rates = torch.linspace(0, drop_path, sum(depths)).tolist()
    modules, offset = [], 0
    for stage, (width, depth) in enumerate(zip(widths, depths)):
        down = (nn.Sequential(nn.Conv2d(3, width, 4, stride=4), ChannelLayerNorm(width))
                if stage == 0 else nn.Sequential(ChannelLayerNorm(widths[stage-1]),
                    nn.Conv2d(widths[stage-1], width, 2, stride=2)))
        modules.extend((down, nn.Sequential(*(V2Block(width, rates[offset+j]) for j in range(depth)))))
        offset += depth
    return nn.Sequential(*modules)


def encoder_modules(model):
    return {'downsample_layers.0': model.stem, 'stages.0': model.layer1,
            'downsample_layers.1': model.layer2[0], 'stages.1': model.layer2[1],
            'downsample_layers.2': model.layer3[0], 'stages.2': model.layer3[1],
            'downsample_layers.3': model.layer4[0], 'stages.3': model.layer4[1]}


def load_official_encoder(model, checkpoint):
    require(isinstance(checkpoint, dict) and isinstance(checkpoint.get('model'), dict),
            'Expected official ConvNeXt V2 model checkpoint')
    state = checkpoint['model']
    modules = encoder_modules(model)
    expected = {f'{prefix}.{name}': tensor for prefix, module in modules.items()
                for name, tensor in module.state_dict().items()}
    require(set(state) == set(expected) | {'norm.weight', 'norm.bias', 'head.weight', 'head.bias'},
            'Official V2 encoder key set differs')
    for key, destination in expected.items():
        source = state[key]
        require(isinstance(source, torch.Tensor) and source.shape == destination.shape and
                source.dtype == torch.float32 and torch.isfinite(source).all().item(),
                'Invalid V2 encoder tensor: ' + key)
    for prefix, module in modules.items():
        module.load_state_dict({name: state[f'{prefix}.{name}'] for name in module.state_dict()}, strict=True)
    return dict(tensors=len(expected), parameters=sum(t.numel() for t in expected.values()))
