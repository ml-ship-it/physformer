from __future__ import annotations

from functools import partial
import torch
import torch.nn as nn
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


class FeedForwardMLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.1):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class DilatedNeighborhoodAttention(nn.Module):
    def __init__(self, head_dim, qk_scale=None, attn_drop=0.1, kernel_size=3, dilation=1):
        super().__init__()
        self.head_dim = head_dim
        self.scale = qk_scale or head_dim ** -0.5
        self.kernel_size = kernel_size
        self.unfold = nn.Unfold(kernel_size, dilation, dilation * (kernel_size - 1) // 2, 1)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, q, k, v):
        batch_size, channels, height, width = q.shape
        q = q.reshape(batch_size, channels // self.head_dim, self.head_dim, 1, height * width).permute(0, 1, 4, 3, 2)
        k = self.unfold(k).reshape(
            batch_size,
            channels // self.head_dim,
            self.head_dim,
            self.kernel_size * self.kernel_size,
            height * width,
        ).permute(0, 1, 4, 2, 3)
        attn = (q @ k) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        v = self.unfold(v).reshape(
            batch_size,
            channels // self.head_dim,
            self.head_dim,
            self.kernel_size * self.kernel_size,
            height * width,
        ).permute(0, 1, 4, 3, 2)
        return (attn @ v).transpose(1, 2).reshape(batch_size, height, width, channels)


class MultiScaleDilatedAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.1, proj_drop=0.1, kernel_size=3, dilations=(1, 2, 3)):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.dilations = tuple(dilations)
        self.num_groups = len(self.dilations)
        head_dim = dim // num_heads
        assert num_heads % self.num_groups == 0, "num_heads must be divisible by the number of dilation groups"
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=qkv_bias)
        self.attn_blocks = nn.ModuleList([
            DilatedNeighborhoodAttention(head_dim, qk_scale, attn_drop, kernel_size, dilation)
            for dilation in self.dilations
        ])
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        batch_size, height, width, channels = x.shape
        x_chw = x.permute(0, 3, 1, 2)
        qkv = self.qkv(x_chw).reshape(batch_size, 3, self.num_groups, channels // self.num_groups, height, width)
        qkv = qkv.permute(2, 1, 0, 3, 4, 5)
        outputs = []
        for i, attn in enumerate(self.attn_blocks):
            outputs.append(attn(qkv[i][0], qkv[i][1], qkv[i][2]))
        x = torch.stack(outputs, dim=0).permute(1, 2, 3, 0, 4).reshape(batch_size, height, width, channels)
        return self.proj_drop(self.proj(x))


class LocalAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, qk_scale=None, drop=0.1, attn_drop=0.1, drop_path=0.1, act_layer=nn.GELU, norm_layer=nn.LayerNorm, kernel_size=3, dilations=(1,2,3), use_conv_positional_encoding=False):
        super().__init__()
        self.use_cpe = use_conv_positional_encoding
        if self.use_cpe:
            self.pos_embed = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = norm_layer(dim)
        self.attn = MultiScaleDilatedAttention(dim, num_heads, qkv_bias, qk_scale, attn_drop, drop, kernel_size, dilations)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = FeedForwardMLP(dim, int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x):
        if self.use_cpe:
            x = x + self.pos_embed(x)
        x = x.permute(0, 2, 3, 1)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x.permute(0, 3, 1, 2)


class GlobalSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.1, proj_drop=0.1):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        batch_size, height, width, channels = x.shape
        qkv = self.qkv(x).reshape(batch_size, height * width, 3, self.num_heads, channels // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(batch_size, height, width, channels)
        return self.proj_drop(self.proj(x))


class GlobalAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, qk_scale=None, drop=0.1, attn_drop=0.1, drop_path=0.1, act_layer=nn.GELU, norm_layer=nn.LayerNorm, use_conv_positional_encoding=False):
        super().__init__()
        self.use_cpe = use_conv_positional_encoding
        if self.use_cpe:
            self.pos_embed = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = norm_layer(dim)
        self.attn = GlobalSelfAttention(dim, num_heads, qkv_bias, qk_scale, attn_drop, drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = FeedForwardMLP(dim, int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x):
        if self.use_cpe:
            x = x + self.pos_embed(x)
        x = x.permute(0, 2, 3, 1)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x.permute(0, 3, 1, 2)


class PatchEmbeddingStem(nn.Module):
    def __init__(self, img_size=15, in_chans=36, hidden_dim=16, patch_size=4, embed_dim=72, mode="overlapping"):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        if mode == "nonoverlapping":
            self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        elif mode == "overlapping":
            self.proj = nn.Sequential(
                nn.Conv2d(in_chans, hidden_dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim * 2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(hidden_dim * 2),
                nn.GELU(),
                nn.Conv2d(hidden_dim * 2, hidden_dim * 4, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(hidden_dim * 4),
                nn.GELU(),
                nn.Conv2d(hidden_dim * 4, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            )
        else:
            raise ValueError(f"Unsupported patch embedding mode: {mode}")

    def forward(self, x):
        _, _, height, width = x.shape
        if (height, width) != self.img_size:
            raise ValueError(f"Input patch size {(height, width)} does not match configured size {self.img_size}")
        return self.proj(x)


class PatchDownsample(nn.Module):
    def __init__(self, in_channels, out_channels, mode="conv3_2", use_stage_cpe=False, norm_layer=nn.BatchNorm2d):
        super().__init__()
        if mode == "conv3_2":
            self.proj = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, 1, 1), norm_layer(out_channels))
        elif mode == "conv2_2":
            self.proj = nn.Sequential(nn.Conv2d(in_channels, out_channels, 2, 2, 0), norm_layer(out_channels))
        else:
            raise ValueError(f"Unsupported merging mode: {mode}")
        self.use_stage_cpe = use_stage_cpe
        if self.use_stage_cpe:
            self.pos_embed = nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels)

    def forward(self, x):
        x = self.proj(x)
        if self.use_stage_cpe:
            x = x + self.pos_embed(x)
        return x


class EncoderStage(nn.Module):
    def __init__(self, block_cls, dim, depth, num_heads, downsample, drop_path, block_kwargs):
        super().__init__()
        self.blocks = nn.ModuleList([
            block_cls(dim=dim, num_heads=num_heads, drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path, **block_kwargs)
            for i in range(depth)
        ])
        self.downsample = downsample

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.downsample(x)


class HierarchicalAttentionEncoder(nn.Module):
    def __init__(self, img_size=15, in_chans=36, embed_dim=72, depths=(3,5,8,3), num_heads=(3,6,12,24), kernel_size=3, dilations=(1,2,3), mlp_ratio=4.0, qkv_bias=True, qk_scale=None, drop=0.1, attn_drop=0.1, drop_path=0.1, norm_layer=None, merging_mode="conv3_2", patch_mode="overlapping", local_stages=(False, False, False, False), downsamples=(True, True, True, False), use_stage_cpe=False, use_block_cpe=True):
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.norm = (norm_layer or partial(nn.LayerNorm, eps=1e-6))(self.num_features)
        self.patch_embed = PatchEmbeddingStem(img_size, in_chans, 16, 4, embed_dim, patch_mode)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.maxpool = nn.AdaptiveMaxPool1d(1)
        drop_path_schedule = [x.item() for x in torch.linspace(0, drop_path, sum(depths))]
        self.stages = nn.ModuleList()
        start = 0
        nl = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        for i in range(self.num_layers):
            dim = int(embed_dim * 2 ** i)
            depth = depths[i]
            stage_drop = drop_path_schedule[start:start + depth]
            start += depth
            block_kwargs = dict(
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                act_layer=nn.GELU,
                norm_layer=nl,
                use_conv_positional_encoding=use_block_cpe,
            )
            if local_stages[i]:
                block_cls = LocalAttentionBlock
                block_kwargs.update(dict(kernel_size=kernel_size, dilations=dilations))
            else:
                block_cls = GlobalAttentionBlock
            downsample = PatchDownsample(dim, int(dim * 2), merging_mode, use_stage_cpe) if downsamples[i] else nn.Identity()
            self.stages.append(EncoderStage(block_cls, dim, depth, num_heads[i], downsample, stage_drop, block_kwargs))

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def forward(self, x):
        x = self.patch_embed(x)
        for stage in self.stages:
            x = stage(x)
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.norm(tokens)
        pooled = self.avgpool(tokens.transpose(1, 2)) + self.maxpool(tokens.transpose(1, 2))
        return torch.flatten(pooled, 1), x
