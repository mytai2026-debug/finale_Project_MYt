import math
from copy import deepcopy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda import amp
from torch.nn.init import xavier_uniform_, constant_

from torch.nn.init import xavier_uniform_, constant_

# modified on ConvolutionalGLU from TransNeXt(arxiv: 2311.17132; https://github.com/DaiShiResearch/TransNeXt)
class ConvGLUDownsample(nn.Module):

    def __init__(self, n_features=256, kernel_size=3):
        super(ConvGLUDownsample, self).__init__()

        self.n_features = n_features
        self.kernel_size = kernel_size
        _N_INPUTS = n_features * 2
        self.n_inputs = _N_INPUTS

        self.fc1 = nn.Conv2d(_N_INPUTS, _N_INPUTS, kernel_size=1, stride=1)
        self.dw_conv = nn.Conv2d(_N_INPUTS, n_features, kernel_size=kernel_size, stride=1, padding=kernel_size//2, groups=n_features)
        self.sigmoid = nn.Sigmoid()
        # self.fc2 = nn.Conv2d(n_features, n_features, kernel_size=1, stride=1)

        # self._reset_parameters()

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        assert C == self.n_inputs
        x1, x2 = torch.chunk(x, chunks=2, dim=1) # [B, c, H, W]

        x = self.fc1(x) # [B, C, H, W]
        x = x.reshape(B, 2, self.n_features, H, W).transpose(1, 2).reshape(B, C, H, W)
        x = self.sigmoid(self.dw_conv(x)) # [B, c, H, W]
        y = x1 * x + x2 * (1 - x)
        # y = self.fc2(y) # [B, c, H, W]

        return y


# =========================
# TAE Block (Top-k Attention Enhancement Block)
# Replacing the original simple G1 channel-gate with a richer attention block:
#   TAE_CA(x) = AFF(CA(x), TCA(x))
#   TAE_PA(x) = AFF(PA(x), TPA(x))
# where top-k selection is applied after sigmoid, and non-top-k weights are set to a small value.
# (Based on: "TAE-Net: Top-k Attention Enhancement Network for Single Image Dehazing")
# =========================

def _topk_after_sigmoid(weights: torch.Tensor, topk_ratio = 0.8, small_value = 1e-4) -> torch.Tensor:
    """Apply top-k selection on already-sigmoid weights.

    Supports:
      - Channel weights: [B, C, 1, 1]
      - Pixel weights  : [B, 1, H, W]
    Keeps the largest k weights and sets the rest to `small_value`.

    Notes for stability on CUDA/AMP:
      - Top-k is computed in FP32 (autocast disabled) to avoid occasional CUDA kernel issues.
      - Avoid boolean advanced indexing (out[mask]) which can be brittle under AMP; use scatter instead.
    """
    if topk_ratio >= 1.0:
        return weights
    if topk_ratio <= 0.0:
        return torch.full_like(weights, small_value)

    B = weights.shape[0]
    # Flatten all but batch
    w_flat = weights.reshape(B, -1)
    N = w_flat.shape[1]
    k = int(N * float(topk_ratio))
    k = max(1, min(k, N))

    # Compute top-k indices in FP32 for stability, but scatter original dtype values
    with torch.cuda.amp.autocast(enabled=False):
        _, topk_idx = torch.topk(w_flat.float(), k=k, dim=1, largest=True, sorted=False)

    out = torch.full_like(w_flat, small_value)
    out.scatter_(1, topk_idx, w_flat.gather(1, topk_idx))
    return out.reshape_as(weights)


class AFF(nn.Module):
    """Attention Feature Fusion (lightweight version).
    Given two feature maps x and y (same shape [B, C, H, W]), learns a per-channel fusion weight w:
        out = x * w + y * (1 - w)
    We use GroupNorm (1 group) to avoid batch-size sensitivity.
    """
    def __init__(self, channels, r = 4):
        super().__init__()
        inter = max(8, channels // r)

        def GN(c: int):
            return nn.GroupNorm(1, c)

        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter, kernel_size=1, bias=False),
            GN(inter),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter, channels, kernel_size=1, bias=False),
            GN(channels),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter, kernel_size=1, bias=False),
            GN(inter),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter, channels, kernel_size=1, bias=False),
            GN(channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z = x + y
        w = self.sigmoid(self.local_att(z) + self.global_att(z))
        return x * w + y * (1.0 - w)


class ChannelAttention(nn.Module):
    """CA: GAP -> 1x1 conv -> sigmoid -> channel weights."""
    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor):
        w = self.act(self.proj(F.adaptive_avg_pool2d(x, 1)))  # [B, C, 1, 1]
        return x * w, w


class TopKChannelAttention(nn.Module):
    """TCA: like CA but keep only top-k channel weights after sigmoid."""
    def __init__(self, channels, topk_ratio = 0.8, small_value= 1e-4):
        super().__init__()
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.act = nn.Sigmoid()
        self.topk_ratio = topk_ratio
        self.small_value = small_value

    def forward(self, x: torch.Tensor):
        w = self.act(self.proj(F.adaptive_avg_pool2d(x, 1)))  # [B, C, 1, 1]
        w = _topk_after_sigmoid(w, self.topk_ratio, self.small_value)
        return x * w, w


class PixelAttention(nn.Module):
    """PA: 1x1 conv -> sigmoid -> pixel weights."""
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor):
        w = self.act(self.proj(x))  # [B, 1, H, W]
        return x * w, w


class TopKPixelAttention(nn.Module):
    """TPA: like PA but keep only top-k spatial weights after sigmoid."""
    def __init__(self, channels, topk_ratio = 0.8, small_value = 1e-4):
        super().__init__()
        self.proj = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.act = nn.Sigmoid()
        self.topk_ratio = topk_ratio
        self.small_value = small_value

    def forward(self, x: torch.Tensor):
        w = self.act(self.proj(x))  # [B, 1, H, W]
        w = _topk_after_sigmoid(w, self.topk_ratio, self.small_value)
        return x * w, w


class TAEBlock(nn.Module):
    """Switchable TAE Block (Top-k Attention Enhancement Block) for detection.

    Motivation:
      - For small-object detection, spatial top-k can be too aggressive and slow.
      - This implementation provides *switches* to ablate:
          * channel-only vs channel+spatial
          * top-k on/off (channel / spatial)
          * residual blend for safety

    Recommended starting config for your task:
      - use_spatial=False              (channel-only, faster & safer for small targets)
      - use_topk_channel=False or topk_ratio_channel=0.95
      - use_topk_spatial=False         (do NOT use spatial top-k at first)
      - residual=True, residual_alpha=1.0
    """
    def __init__(
        self,
        channels,
        # top-k settings
        topk_ratio_channel= 0.95,
        topk_ratio_spatial= 1.0,
        small_value= 1e-4,
        # fusion
        aff_r = 4,
        use_aff_channel= True,
        use_aff_spatial = True,
        # switches
        use_spatial = False,
        use_topk_channel = False,
        use_topk_spatial = False,
        # residual blend (safer than pure replacement)
        residual = True,
        residual_alpha = 1.0,
    ):
        super().__init__()
        self.use_spatial = use_spatial
        self.use_topk_channel = use_topk_channel
        self.use_topk_spatial = use_topk_spatial
        self.use_aff_channel = use_aff_channel
        self.use_aff_spatial = use_aff_spatial
        self.residual = residual
        self.residual_alpha = float(residual_alpha)

        # Channel attention branches
        self.ca = ChannelAttention(channels)
        self.tca = TopKChannelAttention(channels, topk_ratio=topk_ratio_channel, small_value=small_value)
        self.aff_c = AFF(channels, r=aff_r)

        # Spatial attention branches (optional)
        self.pa = PixelAttention(channels)
        self.tpa = TopKPixelAttention(channels, topk_ratio=topk_ratio_spatial, small_value=small_value)
        self.aff_p = AFF(channels, r=aff_r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x

        # ---- Channel stage ----
        ca_feat, _ = self.ca(x_in)  # x * w_ca
        if self.use_topk_channel:
            tca_feat, _ = self.tca(x_in)  # x * w_tca(top-k)
            x = self.aff_c(ca_feat, tca_feat) if self.use_aff_channel else tca_feat
        else:
            # No top-k: keep the lighter/steadier CA path
            x = ca_feat

        # ---- Spatial stage (optional) ----
        if self.use_spatial:
            pa_feat, _ = self.pa(x)
            if self.use_topk_spatial:
                tpa_feat, _ = self.tpa(x)
                x = self.aff_p(pa_feat, tpa_feat) if self.use_aff_spatial else tpa_feat
            else:
                # No spatial top-k: keep PA only (safer for small objects)
                x = pa_feat

        # ---- Residual blend ----
        if self.residual:
            # Blend: x_in + alpha*(x - x_in). alpha=1 -> pure enhanced, alpha=0 -> identity.
            return x_in + self.residual_alpha * (x - x_in)
        else:
            return x
class DeformScaledDotAttnLayerLocalTAE(nn.Module):

    def __init__(self, n_features=256, n_heads=8, n_points=8, sampling_field=7,
                 attn_pdrop=.1, generate_offsets_with_positional_embedding=False,
                 use_gate = True,  # ✨ 是否启用 TAE Block（替换原 G1 gate）
                 # ===== TAE switches (for ablation & stability) =====
                 tae_use_spatial= False,              # False -> channel-only (recommended start)
                 tae_use_topk_channel = False,         # True -> enable channel top-k
                 tae_use_topk_spatial = False,         # True -> enable spatial top-k (risky for small objs)
                 tae_topk_ratio_channel = 0.95,       # if top-k enabled, keep ratio
                 tae_topk_ratio_spatial= 1.0,        # 1.0 disables spatial top-k effectively
                 tae_use_aff_channel = True,
                 tae_use_aff_spatial= True,
                 tae_residual = True,
                 tae_residual_alpha= 1.0):
        super(DeformScaledDotAttnLayerLocalTAE, self).__init__()

        self.n_features = n_features
        self.n_heads = n_heads
        self.n_points = n_points
        self.use_gate = use_gate           # ✨ 记录该分支是否使用 gate

        _N_GROUPS = n_points * 2
        assert n_features % n_heads == 0
        assert n_features % _N_GROUPS == 0
        self.n_features_per_head = n_features // n_heads

        assert sampling_field % 2 == 1
        self._SAMPLING_FIELD = sampling_field
        self._N_SAMPLERS = (self._SAMPLING_FIELD - 1) // 2

        def _gen_sampling_blocks(n_features, n_points, n_samplers):
            sampling_block_top = ConvGLUDownsample(n_features, kernel_size=3)
            sampling_block = nn.Sequential(
                nn.Conv2d(n_features, n_features, kernel_size=3, padding=1, groups=n_features),
                nn.GroupNorm(_N_GROUPS, n_features),
                nn.SiLU()
            )
            sampling_block_bottom = nn.Conv2d(n_features, n_points * 2, kernel_size=1)
            return nn.Sequential(
                *([sampling_block_top] + [sampling_block for _ in range(n_samplers - 1)] + [sampling_block_bottom])
            )

        self.sampling_offsets = _gen_sampling_blocks(n_features, n_points, self._N_SAMPLERS)
        self.query_proj = nn.Conv2d(n_features, n_features, 1, groups=n_heads)
        self.key_proj = nn.Conv2d(n_features * n_points, n_features * n_points, 1, groups=n_heads * n_points)
        self.value_proj = nn.Conv2d(n_features * n_points, n_features * n_points, 1, groups=n_heads * n_points)
        self.output_proj = nn.Conv2d(n_features, n_features, 1)

        self._offsets_with_pos = generate_offsets_with_positional_embedding
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((1, self.n_heads, self._SAMPLING_FIELD, self._SAMPLING_FIELD)),
            requires_grad=True
        )
        self._bias_forward = self._table_bias_forward

        self.dropout = nn.Dropout(p=attn_pdrop)
        self._scale = math.sqrt(n_features // n_heads)
        # ✨ Replace old simple G1 channel gate with a TAE Block (Top-k Attention Enhancement Block)
        #    - CA & TCA (top-k after sigmoid) fused by AFF
        #    - PA & TPA (top-k after sigmoid) fused by AFF
        # ✨ TAE Block (switchable)
        # Start safe for detection: channel-only + no spatial top-k (see args above).
        self.tae_block = TAEBlock(
            channels=n_features,
            topk_ratio_channel=tae_topk_ratio_channel,
            topk_ratio_spatial=tae_topk_ratio_spatial,
            small_value=1e-4,
            aff_r=4,
            use_aff_channel=tae_use_aff_channel,
            use_aff_spatial=tae_use_aff_spatial,
            use_spatial=tae_use_spatial,
            use_topk_channel=tae_use_topk_channel,
            use_topk_spatial=tae_use_topk_spatial,
            residual=tae_residual,
            residual_alpha=tae_residual_alpha,
        )

        self._reset_parameters()

    def _reset_parameters(self):
        xavier_uniform_(self.query_proj.weight.data)
        constant_(self.query_proj.bias.data, 0.)
        xavier_uniform_(self.key_proj.weight.data)
        constant_(self.key_proj.bias.data, 0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.)

    def _with_pos_emb(self, x: torch.Tensor, pos_emb: torch.Tensor):
        if pos_emb is not None:
            return x + pos_emb
        else:
            return x

    def _table_bias_forward(self, actual_offsets, bs, H, W, n_query):
        positions = actual_offsets.reshape(bs, self.n_points, n_query, 2).transpose(1, 2).reshape(
            bs * n_query, 1, self.n_points, 2
        )
        sampled_bias = F.grid_sample(
            input=self.relative_position_bias_table.expand(bs * n_query, -1, -1, -1),
            grid=positions, mode='bilinear', align_corners=False
        )
        attn_bias = sampled_bias.reshape(bs, n_query, self.n_heads, self.n_points).transpose(1, 2).reshape(
            bs * self.n_heads * n_query, 1, self.n_points
        )
        return attn_bias

    def forward(self, query: torch.Tensor, x: torch.Tensor, reference_points: torch.Tensor,
                positional_embeddings: Optional[torch.Tensor] = None):
        bs_q, d_q, H_q, W_q = query.shape
        bs, d_x, H, W = x.shape
        n_query = H_q * W_q
        assert bs == bs_q, "inconsistent batch size, query: %d, x: %d" % (bs_q, bs)
        assert d_q == d_x, "inconsistent channels, query: %d, x: %d" % (d_q, d_x)
        assert H_q == H and W_q == W, "inconsistent feature map size, query: (%d, %d), x: (%d, %d)" % (H_q, W_q, H, W)

        # 1) 生成带位置的 query
        query_embed = self._with_pos_emb(query, positional_embeddings)

        # 2) 生成 offsets
        if self._offsets_with_pos:
            x_embed = self._with_pos_emb(x, positional_embeddings)
            reception = torch.cat([query_embed, x_embed], dim=1)
        else:
            reception = torch.cat([query, x], dim=1)

        offsets = self.sampling_offsets(reception).tanh()  # [bs, 2p, H, W]
        offsets = offsets.reshape(bs * self.n_points, 2, H, W).permute(0, 2, 3, 1)
        scaler = torch.as_tensor(
            [self._SAMPLING_FIELD / 2 / W, self._SAMPLING_FIELD / 2 / H],
            dtype=offsets.dtype, device=offsets.device
        )[None, None, None, :]
        offsets = offsets * scaler
        sampling_loc = torch.clamp(reference_points + offsets, -1, 1).reshape(
            bs, self.n_points, H, W, 2
        )

        # 3) 采样 x 得到 deformable features
        sampled = []
        for i in range(self.n_points):
            sampled.append(F.grid_sample(input=x, grid=sampling_loc[:, i], mode='bilinear', align_corners=False))
        sampled = torch.stack(sampled, dim=1).reshape(bs, self.n_points * self.n_features, H, W)

        # 4) Q, K, V
        query = self.query_proj(query_embed).reshape(bs * self.n_heads, self.n_features_per_head, n_query)
        query = query.transpose(1, 2).reshape(bs * self.n_heads * n_query, 1, self.n_features_per_head)
        key = self.key_proj(sampled).reshape(bs, self.n_points, self.n_heads, self.n_features_per_head, n_query)
        key = key.permute(0, 2, 4, 1, 3).reshape(bs * self.n_heads * n_query, self.n_points, self.n_features_per_head)
        value = self.value_proj(sampled).reshape(bs, self.n_points, self.n_heads, self.n_features_per_head, n_query)
        value = value.permute(0, 2, 4, 1, 3).reshape(bs * self.n_heads * n_query, self.n_points,
                                                     self.n_features_per_head)

        # 5) scaled dot-product attention
        actual_offsets = sampling_loc.reshape(-1, H, W, 2) - reference_points
        attn_bias = self._bias_forward(actual_offsets, bs, H, W, n_query)
        attn = torch.matmul(query, key.transpose(1, 2)) / self._scale + attn_bias
        attn = self.dropout(F.softmax(attn, dim=2, dtype=attn.dtype))

        out = torch.matmul(attn, value).reshape(bs * self.n_heads, n_query, self.n_features_per_head)
        out = out.transpose(1, 2).reshape(bs, self.n_features, H, W)   # [B, C, H, W] ← 合并各 head
        # 6) ✨ TAE Block (replacing old G1 gate) before W_o
        if self.use_gate:
            out = self.tae_block(out)

        # 7) 再过 W_o
        output = self.output_proj(out)  # [B, C, H, W]
        return output
class DeformScaledDotTransformerFusionLayerLocalTAE(nn.Module):

    def __init__(self, n_features= 256, n_heads = 8, n_points = 8, s_sampling = 7,
                 attn_pdrop = 1, ffn_pdrop = 1, ffn_exp = 4,
                 generate_offsets_with_positional_embedding = True,
                 rgb_use_gate= True, ir_use_gate= True):  # ✨ 新增两个参数
        super(DeformScaledDotTransformerFusionLayerLocalTAE, self).__init__()

        self.n_features = n_features
        self.n_heads = n_heads
        self.n_ffn_features = n_features * ffn_exp
        self.n_points = n_points

        # deformAttn
        self.rgb_cross_attn = DeformScaledDotAttnLayerLocalTAE(
            n_features, n_heads, n_points, s_sampling, attn_pdrop,
            generate_offsets_with_positional_embedding,
            use_gate=rgb_use_gate        # ✨ 控制 RGB 是否门控
        )
        self.LN_rgb_attn = nn.LayerNorm(n_features)

        self.ir_cross_attn = DeformScaledDotAttnLayerLocalTAE(
            n_features, n_heads, n_points, s_sampling, attn_pdrop,
            generate_offsets_with_positional_embedding,
            use_gate=ir_use_gate         # ✨ 控制 IR 是否门控
        )
        self.LN_ir_attn = nn.LayerNorm(n_features)

        # ffn
        self.rgb_ffn = nn.Sequential(
            nn.Linear(n_features, n_features * ffn_exp),
            nn.GELU(),
            nn.Linear(n_features * ffn_exp, n_features),
            nn.Dropout(p=ffn_pdrop)
        )
        self.LN_rgb_ffn = nn.LayerNorm(n_features)

        self.ir_ffn = nn.Sequential(
            nn.Linear(n_features, n_features * ffn_exp),
            nn.GELU(),
            nn.Linear(n_features * ffn_exp, n_features),
            nn.Dropout(p=ffn_pdrop)
        )
        self.LN_ir_ffn = nn.LayerNorm(n_features)

    def forward(self, rgb_feat_map, ir_feat_map, pos_emb, reference_points):
        B, C, H, W = rgb_feat_map.shape

        rgb_x_ir = rgb_feat_map + self.rgb_cross_attn(rgb_feat_map, ir_feat_map, reference_points, pos_emb)
        rgb_feat_flat = rgb_x_ir.flatten(2).transpose(1, 2)
        rgb_feat_flat = self.LN_rgb_attn(rgb_feat_flat)
        rgb_feat_flat = self.LN_rgb_ffn(rgb_feat_flat + self.rgb_ffn(rgb_feat_flat))
        rgb_feat_out = rgb_feat_flat.transpose(1, 2).reshape(B, C, H, W)

        ir_x_rgb = ir_feat_map + self.ir_cross_attn(ir_feat_map, rgb_feat_map, reference_points, pos_emb)
        ir_feat_flat = ir_x_rgb.flatten(2).transpose(1, 2)
        ir_feat_flat = self.LN_ir_attn(ir_feat_flat)
        ir_feat_flat = self.LN_ir_ffn(ir_feat_flat + self.ir_ffn(ir_feat_flat))
        ir_feat_out = ir_feat_flat.transpose(1, 2).reshape(B, C, H, W)

        return [rgb_feat_out, ir_feat_out]



class DeformScaledDotTransformerFusionBlockLocalTAE(nn.Module):

    def __init__(self, n_features= 256, n_heads= 8, n_points = 8, s_sampling = 7,
                 n_layers = 1, attn_pdrop = 0.1, ffn_pdrop= 0.1, ffn_exp= 4,
                 generate_offsets_with_positional_embedding = True,
                 rgb_use_gate = True, ir_use_gate= True):  # ✨ 新增
        super(DeformScaledDotTransformerFusionBlockLocalTAE, self).__init__()

        self.n_features = n_features
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_points = n_points

        transformer_layer = DeformScaledDotTransformerFusionLayerLocalTAE(
            n_features, n_heads, n_points, s_sampling,
            attn_pdrop=attn_pdrop, ffn_pdrop=ffn_pdrop, ffn_exp=ffn_exp,
            generate_offsets_with_positional_embedding=generate_offsets_with_positional_embedding,
            rgb_use_gate=rgb_use_gate, ir_use_gate=ir_use_gate   # ✨ 传下去
        )
        self.transformer_layers = nn.ModuleList([deepcopy(transformer_layer) for _ in range(self.n_layers)])
        self.output_layer = ConvGLUDownsample(n_features, 3)

        self._temperature = 10000
        self._scale = 2 * math.pi
        self._normalize = True
        self._using_cuda = torch.cuda.is_available()

    @torch.no_grad()
    def _get_pos_emb(self, x: torch.Tensor):
        H_, W_ = x.shape[2:]
        y_embed = torch.arange(0, H_, 1, dtype=x.dtype, device=x.device)[None, :, None].repeat(1, 1, W_) # [1, H_, W_]
        x_embed = torch.arange(0, W_, 1, dtype=x.dtype, device=x.device)[None, None, :].repeat(1, H_, 1) # [1, H_, W_]
        # print(x_embed.shape, y_embed.shape)

        if self._normalize:
            eps = 1e-6
            y_embed = (y_embed - 0.5) / (y_embed[:, -1:, :] + eps) * self._scale
            x_embed = (x_embed - 0.5) / (x_embed[:, :, -1:] + eps) * self._scale

        with amp.autocast(enabled=self._using_cuda):
            dim_t = torch.arange(self.n_features//2, dtype=x.dtype, device=x.device)
            dim_t = (self._temperature ** (2 * (torch.div(dim_t, 2, rounding_mode='trunc')) / (self.n_features//2)))

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)

        return pos

    @torch.no_grad()
    def _get_reference_points(self, x: torch.Tensor):
        B, _, H, W, = x.shape
        ref_y, ref_x = torch.meshgrid(torch.linspace(0.5/H, (H-0.5)/H, H, dtype=x.dtype, device=x.device),
                                      torch.linspace(0.5/W, (W-0.5)/W, W, dtype=x.dtype, device=x.device), indexing='ij')
        ref = torch.stack((ref_x[None, :], ref_y[None, :]), -1).expand(B*self.n_points, -1, -1, -1) # [Bxp, H, W, 2]
        ref = ref * 2 - 1
        return ref

    def forward(self, feat_maps):

        assert len(feat_maps) == 2
        rgb_feat_map, ir_feat_map = feat_maps

        pos_emb = self._get_pos_emb(rgb_feat_map)
        reference_points = self._get_reference_points(rgb_feat_map)

        rgb_feat_out, ir_feat_out = rgb_feat_map, ir_feat_map
        for i in range(self.n_layers):
            rgb_feat_out, ir_feat_out = self.transformer_layers[i](rgb_feat_out, ir_feat_out, pos_emb, reference_points)

        out = torch.cat([rgb_feat_out, ir_feat_out], dim=1)  # [B, 2xC, H, W]
        output = self.output_layer(out).contiguous()  # [B, C, H, W] - contiguous for MPS backward
        return output




















