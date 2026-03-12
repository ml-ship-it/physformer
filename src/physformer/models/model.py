from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn

from .encoder import HierarchicalAttentionEncoder


class PhysFormerRegressor(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        model_cfg = config["model"]
        data_cfg = config["data"]
        num_scales = len(data_cfg.get("scale_factors", [1, 2, 4]))
        input_channels = int(data_cfg["num_bands"]) * num_scales
        depths = tuple(model_cfg.get("depths", [3, 5, 8, 3]))
        embed_dim = int(model_cfg.get("embed_dim", 72))
        encoder = HierarchicalAttentionEncoder(
            img_size=2 * int(data_cfg["base_span"]) + 1,
            in_chans=input_channels,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=tuple(model_cfg.get("num_heads", [3, 6, 12, 24])),
            local_stages=tuple(model_cfg.get("local_stages", [False, False, False, False])),
            downsamples=tuple(model_cfg.get("downsamples", [True, True, True, False])),
            patch_mode=model_cfg.get("patch_mode", "overlapping"),
            merging_mode=model_cfg.get("merging_mode", "conv3_2"),
            use_stage_cpe=bool(model_cfg.get("use_stage_cpe", False)),
            use_block_cpe=bool(model_cfg.get("use_block_cpe", True)),
        )
        self.encoder = encoder
        self.depth_head = nn.Linear(encoder.num_features, 1)
        spectral_channels = input_channels
        self.physics_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(encoder.num_features, 3 * spectral_channels),
            nn.Sigmoid(),
        )
        self.spectral_channels = spectral_channels

    def forward(self, x):
        pooled, feature_map = self.encoder(x)
        z_pred = self.depth_head(pooled)
        phys = self.physics_head(feature_map)
        c = self.spectral_channels
        g_pred = phys[:, :c] * 0.6
        rdp_pred = phys[:, c : 2 * c] * 0.006
        rb_pred = phys[:, 2 * c : 3 * c] * 0.26
        return {
            "depth": z_pred,
            "g": g_pred,
            "rdp": rdp_pred,
            "rb": rb_pred,
        }


def build_model(config: Dict) -> PhysFormerRegressor:
    return PhysFormerRegressor(config)
