"""Full 017-family capacity adapted to one native DAPI and one marker.

Global attention operates on this image's bottleneck features. No thumbnail,
neighbouring patch or image replay is constructed. Auxiliary outputs are
available only during training; inference executes one conditioned renderer.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from aic_staining.restoration_decoder import HybridRestorationStack
from .contracts import ENCODER_CHANNELS, MARKERS, require, sha256, validate_model


def deterministic_adaptive_average(feature, size):
    """Same adaptive-average bins, with a deterministic CUDA backward path."""
    height, width = feature.shape[-2:]
    if height % size == 0 and width % size == 0:
        return F.avg_pool2d(feature, (height // size, width // size))
    rows = []
    for y in range(size):
        top, bottom = y * height // size, ((y + 1) * height + size - 1) // size
        cells = []
        for x in range(size):
            left, right = x * width // size, ((x + 1) * width + size - 1) // size
            cells.append(feature[..., top:bottom, left:right].mean(dim=(-2, -1)))
        rows.append(torch.stack(cells, dim=-1))
    return torch.stack(rows, dim=-2)


class ConvBlock(nn.Sequential):
    def __init__(self, incoming, outgoing):
        super().__init__(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.SiLU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.SiLU())


class DecoderBlock(nn.Module):
    def __init__(self, incoming, skip, outgoing, restoration=None, index=0):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(incoming, outgoing, 2, stride=2)
        if restoration is None:
            self.block = ConvBlock(outgoing + skip, outgoing)
        else:
            self.fuse = nn.Conv2d(outgoing + skip, outgoing, 1, bias=False)
            self.restore = HybridRestorationStack(outgoing, restoration["heads"][index],
                restoration["blocks"][index], restoration["expansion"],
                restoration["activation_checkpointing"])

    def forward(self, feature, skip):
        feature = self.upsample(feature, output_size=(feature.shape[0],
                                self.upsample.out_channels, *skip.shape[-2:]))
        feature = torch.cat((feature, skip), dim=1)
        return self.block(feature) if hasattr(self, "block") else self.restore(self.fuse(feature))


class SingleImageMarkerNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        validate_model(config)
        from torchvision import models
        self.encoder_name = config["encoder"]
        c1, c2, c3, c4 = ENCODER_CHANNELS[self.encoder_name]
        if self.encoder_name == 'convnextv2_tiny':
            from .convnext_v2 import tiny_features
            features = tiny_features(config['stochastic_depth_prob'])
        elif self.encoder_name == 'swin_v2_t':
            # Torchvision's constructor fixes drop path=.2. Its stages use NHWC;
            # only intermediate feature layouts change at the decoder boundary.
            features = models.swin_v2_t(weights=None).features
        else:
            features = getattr(models, self.encoder_name)(weights=None,
                stochastic_depth_prob=config["stochastic_depth_prob"]).features
        self.stem, self.layer1 = features[0], features[1]
        self.layer2 = nn.Sequential(features[2], features[3])
        self.layer3 = nn.Sequential(features[4], features[5])
        self.layer4 = nn.Sequential(features[6], features[7])
        width = config["attention_channels"]
        self.query_projection = nn.Conv2d(c4, width, 1, bias=False)
        self.key_projection = nn.Conv2d(c4, width, 1, bias=False)
        self.value_projection = nn.Conv2d(c4, width, 1, bias=False)
        self.query_norm, self.key_norm, self.value_norm = (nn.LayerNorm(width) for _ in range(3))
        self.coordinate_projection = nn.Linear(2, width, bias=False)
        self.cross_attention = nn.MultiheadAttention(width, config["attention_heads"], batch_first=True)
        self.attention_to_bottleneck = nn.Conv2d(width, c4, 1, bias=False)
        self.global_local_fusion = nn.Sequential(nn.Conv2d(2 * c4, c4, 1, bias=False),
                                                 nn.GroupNorm(8, c4), nn.GELU())
        settings = config["restoration_decoder"]
        self.decoder4 = DecoderBlock(c4, c3, 512)
        self.decoder3 = DecoderBlock(512, c2, 256, settings, 0)
        self.decoder2 = DecoderBlock(256, c1, 128, settings, 1)
        self.final_upsample1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.final_mid_block = HybridRestorationStack(64, settings["heads"][2],
            settings["blocks"][2], settings["expansion"], settings["activation_checkpointing"])
        self.final_upsample2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.final_block = ConvBlock(33, 32)
        self.coarse_head = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 1, 1))
        self.marker_decoded_condition = nn.Embedding(len(MARKERS), 64)
        self.marker_coarse_condition = nn.Embedding(len(MARKERS), 256)
        self.marker_output_bias = nn.Embedding(len(MARKERS), 1)
        for embedding in (self.marker_decoded_condition, self.marker_coarse_condition, self.marker_output_bias):
            nn.init.zeros_(embedding.weight)
        self.head, self.support_head, self.background_head = (nn.Conv2d(32, 1, 1) for _ in range(3))
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.coarse_head[-1].bias)
        nn.init.constant_(self.support_head.bias, config["support_output_bias"])
        nn.init.constant_(self.background_head.bias, config["background_output_bias"])
        self.support_threshold, self.coarse_size = config["support_threshold"], config["coarse_size"]
        normalization = config["input_normalization"]
        self.register_buffer("input_mean", torch.tensor(normalization["mean"]).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor(normalization["std"]).view(1, 3, 1, 1))
        if config.get('feature_conditioning') == 'multiscale_marker_affine_v1':
            widths = dict(e1=c1, e2=c2, e3=c3, bottleneck=c4,
                          decoder4=512, decoder3=256, quarter=128)
            self.feature_conditions = nn.ModuleDict({
                name: nn.Embedding(len(MARKERS), 2 * channels)
                for name, channels in widths.items()})
            for embedding in self.feature_conditions.values():
                nn.init.zeros_(embedding.weight)
        if config.get('native_detail') == 'gated_native32_half64_v1':
            from .native_detail import NativeDetailPath
            self.native_detail = NativeDetailPath()

    def load_public_encoder(self, path, expected_sha):
        require(sha256(path) == expected_sha.lower(), "Public initializer SHA256 mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if self.encoder_name == 'convnextv2_tiny':
            from .convnext_v2 import load_official_encoder
            load_official_encoder(self, state)
            return
        require(isinstance(state, dict), "Expected official torchvision state_dict")
        modules = {"0": self.stem, "1": self.layer1, "2": self.layer2[0], "3": self.layer2[1],
                   "4": self.layer3[0], "5": self.layer3[1], "6": self.layer4[0], "7": self.layer4[1]}
        expected = {f"features.{index}.{name}" for index, module in modules.items() for name in module.state_dict()}
        remaining = set(state) - expected
        valid_head = (remaining == {'norm.weight', 'norm.bias', 'head.weight', 'head.bias'}
                      if self.encoder_name == 'swin_v2_t' else
                      all(k.startswith('classifier.') for k in remaining))
        require(expected <= set(state) and valid_head,
                f"Public encoder keys do not match {self.encoder_name}")
        require(all(torch.isfinite(state[key]).all().item() for key in expected), "Non-finite public encoder state")
        for index, module in modules.items():
            for name, value in module.state_dict().items():
                source = state[f'features.{index}.{name}']
                require(source.shape == value.shape and source.dtype == value.dtype,
                        'Public encoder tensor shape/dtype differs')
        for index, module in modules.items():
            module.load_state_dict({name: state[f"features.{index}.{name}"] for name in module.state_dict()}, strict=True)

    def _attend(self, feature):
        batch, _, height, width = feature.shape
        y = torch.linspace(-1, 1, height, device=feature.device, dtype=feature.dtype)
        x = torch.linspace(-1, 1, width, device=feature.device, dtype=feature.dtype)
        coordinates = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1).reshape(1, -1, 2)
        positions = self.coordinate_projection(coordinates)
        query = self.query_norm(self.query_projection(feature).flatten(2).transpose(1, 2) + positions)
        key = self.key_norm(self.key_projection(feature).flatten(2).transpose(1, 2) + positions)
        value = self.value_norm(self.value_projection(feature).flatten(2).transpose(1, 2))
        attended = self.cross_attention(query, key, value, need_weights=False)[0]
        attended = attended.transpose(1, 2).reshape(batch, -1, height, width)
        return self.global_local_fusion(torch.cat((feature, self.attention_to_bottleneck(attended)), dim=1))

    @staticmethod
    def _condition(feature, embedding, marker):
        scale, bias = embedding.weight[marker].to(feature.dtype).chunk(2)
        return feature * (1 + .5 * scale.tanh()[None, :, None, None]) + .5 * bias.tanh()[None, :, None, None]

    def forward(self, image, marker, *, return_auxiliary=False):
        return self._forward(image, marker, return_auxiliary=return_auxiliary, training_teacher=False)

    def forward_train_teacher(self, image, marker):
        # This separate Train-only entry is never called by Val/Test inference.
        require(not self.training and not torch.is_grad_enabled() and
                all(not p.requires_grad for p in self.parameters()), 'Train teacher must be frozen and no-grad')
        return self._forward(image, marker, return_auxiliary=False, training_teacher=True)

    def _forward(self, image, marker, *, return_auxiliary, training_teacher):
        require(type(marker) is int and 0 <= marker < len(MARKERS), "Exactly one target marker ID is required")
        require(image.ndim == 4 and image.shape[1] == 1 and min(image.shape[-2:]) >= 32,
                "Expected one native DAPI luminance channel, dimensions at least 32")
        require(self.training or training_teacher or image.shape[0] == 1, "Evaluation requires batch_size=1")
        require(not return_auxiliary or self.training, "Auxiliary predictions are training-only")
        if self.encoder_name == 'swin_v2_t':
            require(tuple(image.shape[-2:]) == (256, 256),
                    'Registered Swin V2-T consumes the complete native 256x256 image')
        require(image.is_floating_point() and torch.isfinite(image).all().item() and
                image.min().item() >= 0 and image.max().item() <= 1, "Expected finite DAPI in [0,1]")
        compiled = getattr(self, '_compiled_train_forward', None)
        if compiled is not None and (self.training or training_teacher):
            return compiled(image.contiguous(), marker, return_auxiliary=return_auxiliary)
        return self._forward_tensor(image, marker, return_auxiliary=return_auxiliary)

    def enable_training_compilation(self):
        # Compile tensor work only; input checks and all Val/Test calls stay eager.
        # Student + two teachers share this code object, with marker and tail
        # specializations. Bound that legitimate set; never recompile endlessly.
        torch._dynamo.config.recompile_limit = 32
        self._compiled_train_forward = torch.compile(self._forward_tensor, mode='reduce-overhead',
                                                     fullgraph=True, dynamic=False)

    def _forward_tensor(self, image, marker, *, return_auxiliary=False):
        feature = (image.expand(-1, 3, -1, -1) - self.input_mean) / self.input_std
        if self.encoder_name == 'swin_v2_t':
            # Windows are attention over encoded features of ONE whole image.
            # No raw-image resizing, tiling, padding or classification transforms.
            s1 = self.layer1(self.stem(feature))
            s2 = self.layer2(s1)
            s3 = self.layer3(s2)
            s4 = self.layer4(s3)
            e1, e2, e3, encoded = (x.permute(0, 3, 1, 2).contiguous()
                                   for x in (s1, s2, s3, s4))
        else:
            e1 = self._feature_condition(self.layer1(self.stem(feature)), 'e1', marker)
            e2 = self._feature_condition(self.layer2(e1), 'e2', marker)
            e3 = self._feature_condition(self.layer3(e2), 'e3', marker)
            encoded = self.layer4(e3)
        feature = self._feature_condition(self._attend(encoded), 'bottleneck', marker)
        feature = self._feature_condition(self.decoder4(feature, e3), 'decoder4', marker)
        feature = self._feature_condition(self.decoder3(feature, e2), 'decoder3', marker)
        quarter = self._feature_condition(self.decoder2(feature, e1), 'quarter', marker)
        batch, _, height, width = image.shape
        feature = self.final_upsample1(quarter, output_size=(batch, 64, height // 2, width // 2))
        detail = getattr(self, 'native_detail', None)
        if detail is not None:
            native_features, half_features = detail.encode(image)
            feature = detail.fuse_half(feature, half_features)
        feature = self.final_mid_block(feature)
        feature = self.final_upsample2(feature, output_size=(batch, 32, height, width))
        if detail is not None:
            feature = detail.fuse_native(feature, native_features)
        decoded = self._condition(self.final_block(torch.cat((feature, image), dim=1)),
                                  self.marker_decoded_condition, marker)
        marker_bias = self.marker_output_bias.weight[marker].to(decoded.dtype).view(1, 1, 1, 1)
        # Autocast convolutions return BF16 while the embedding bias may remain
        # FP32. Fuse decomposition probabilities in FP32, keeping every branch
        # differentiable and the FP32 inference computation unchanged.
        support_logits = self.support_head(decoded).float()
        background = self.support_threshold * self.background_head(decoded).float().sigmoid()
        foreground = self.support_threshold + (1 - self.support_threshold) * (self.head(decoded).float() + marker_bias.float()).sigmoid()
        prediction = torch.lerp(background, foreground, support_logits.sigmoid())
        if not return_auxiliary:
            return prediction
        coarse_feature = deterministic_adaptive_average(quarter, self.coarse_size)
        coarse_feature = self._condition(coarse_feature, self.marker_coarse_condition, marker)
        coarse = (self.coarse_head(coarse_feature) + marker_bias).sigmoid()
        return {"prediction": prediction, "coarse": coarse, "support_logits": support_logits,
                "background": background, "foreground": foreground}

    def _feature_condition(self, feature, stage, marker):
        conditions = getattr(self, 'feature_conditions', None)
        return feature if conditions is None else self._condition(feature, conditions[stage], marker)
