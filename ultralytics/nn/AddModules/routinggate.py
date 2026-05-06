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
        x = x.view(B, 2, self.n_features, H, W).transpose(1, 2).reshape(B, C, H, W)
        x = self.sigmoid(self.dw_conv(x)) # [B, c, H, W]
        y = x1 * x + x2 * (1 - x)
        # y = self.fc2(y) # [B, c, H, W]

        return y


class DeformScaledDotAttnLayerLocalrout(nn.Module):
    def __init__(self, n_features=256, n_heads=8, n_points=8, sampling_field=7,
                 attn_pdrop=.1, generate_offsets_with_positional_embedding=False,
                 use_gate: bool = True):
        super(DeformScaledDotAttnLayerLocalrout, self).__init__()

        self.n_features = n_features
        self.n_heads = n_heads
        self.n_points = n_points
        self.use_gate = use_gate

        _N_GROUPS = n_points * 2
        assert n_features % n_heads == 0
        assert n_features % _N_GROUPS == 0
        self.n_features_per_head = n_features // n_heads

        assert sampling_field % 2 == 1
        self._SAMPLING_FIELD = sampling_field
        self._N_SAMPLERS = (self._SAMPLING_FIELD - 1) // 2
        # 1. 创建一个子网络来预测动态采样点数量
        self.n_points_predictor = nn.Sequential(
            nn.Conv2d(n_features, n_features // 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(n_features // 2, 1, kernel_size=1)  # 输出每个像素位置的采样点数
        )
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

        self._bias_forward = self._table_bias_forward  # Ensure the method is correctly set

        self.dropout = nn.Dropout(p=attn_pdrop)
        self._scale = math.sqrt(n_features // n_heads)

        # Gate mechanism for attention output
        self.gate_proj = nn.Conv2d(n_features, n_features, kernel_size=1)
        self.gate_act = nn.Sigmoid()

        # self._reset_parameters()
    def _with_pos_emb(self, x: torch.Tensor, pos_emb: torch.Tensor):
        if pos_emb is not None:
            return x + pos_emb
        else:
            return x
    def _table_bias_forward(self, actual_offsets, bs, H, W, n_query):
        """
        Compute bias used in the attention mechanism using relative position bias table.
        """
        positions = actual_offsets.view(bs, self.n_points, n_query, 2).transpose(1, 2).reshape(
            bs * n_query, 1, self.n_points, 2
        )
        sampled_bias = F.grid_sample(
            input=self.relative_position_bias_table.expand(bs * n_query, -1, -1, -1),
            grid=positions, mode='bilinear', align_corners=False
        )
        attn_bias = sampled_bias.view(bs, n_query, self.n_heads, self.n_points).transpose(1, 2).reshape(
            bs * self.n_heads * n_query, 1, self.n_points
        )
        return attn_bias

    def forward(self, query: torch.Tensor, x: torch.Tensor, reference_points: torch.Tensor,
                positional_embeddings: Optional[torch.Tensor] = None):
        bs_q, d_q, H_q, W_q = query.shape
        bs, d_x, H, W = x.shape
        n_query = H_q * W_q

        # Generate query with positional embedding
        query_embed = self._with_pos_emb(query, positional_embeddings)
        # 2) 生成动态采样点数量
        n_points = self.n_points_predictor(query_embed)  # 使用小网络预测采样点数量
        n_points = torch.sigmoid(n_points).squeeze(1) * self.max_n_points  # 输出在 [0, n_points] 范围内
        n_points = n_points.round().long()  # 确保是整数
        # Generate offsets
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
        sampling_loc = torch.clamp(reference_points + offsets, -1, 1).view(
            bs, self.n_points, H, W, 2
        )

        # Sample x to get deformable features
        sampled = []
        for i in range(self.n_points):
            sampled.append(F.grid_sample(input=x, grid=sampling_loc[:, i], mode='bilinear', align_corners=False))
        sampled = torch.stack(sampled, dim=1).view(bs, self.n_points * self.n_features, H, W)

        # Query, Key, Value projections
        query = self.query_proj(query_embed).reshape(bs * self.n_heads, self.n_features_per_head, n_query)
        query = query.transpose(1, 2).reshape(bs * self.n_heads * n_query, 1, self.n_features_per_head)

        key = self.key_proj(sampled).view(bs, self.n_points, self.n_heads, self.n_features_per_head, n_query)
        key = key.permute(0, 2, 4, 1, 3).reshape(bs * self.n_heads * n_query, self.n_points, self.n_features_per_head)

        value = self.value_proj(sampled).view(bs, self.n_points, self.n_heads, self.n_features_per_head, n_query)
        value = value.permute(0, 2, 4, 1, 3).reshape(bs * self.n_heads * n_query, self.n_points, self.n_features_per_head)



        # Scaled dot-product attention
        attn_bias = self._bias_forward(reference_points, bs, H, W, n_query)
        attn = torch.matmul(query, key.transpose(1, 2)) / self._scale + attn_bias
        attn = self.dropout(F.softmax(attn, dim=2, dtype=attn.dtype))

        out = torch.matmul(attn, value).view(bs * self.n_heads, n_query, self.n_features_per_head)
        out = out.transpose(1, 2).reshape(bs, self.n_features, H, W)

        # Apply gate mechanism
        if self.use_gate:
            ctx = F.adaptive_avg_pool2d(out, 1)  # [B, C, 1, 1]
            gate = self.gate_act(self.gate_proj(ctx))  # [B, C, 1, 1]
            out = out * gate  # Apply channel-level scaling

        output = self.output_proj(out)  # [B, C, H, W]
        return output

class DeformScaledDotTransformerFusionLayerLocalrout(nn.Module):

    def __init__(self, n_features: int = 256, n_heads: int = 8, n_points: int = 8, s_sampling: int = 7,
                 attn_pdrop: float = .1, ffn_pdrop: float = .1, ffn_exp: int = 4,
                 generate_offsets_with_positional_embedding: bool = True,
                 rgb_use_gate: bool = True, ir_use_gate: bool = True):  # ✨ 新增两个参数
        super(DeformScaledDotTransformerFusionLayerLocalrout, self).__init__()

        self.n_features = n_features
        self.n_heads = n_heads
        self.n_ffn_features = n_features * ffn_exp
        self.n_points = n_points

        # deformAttn
        self.rgb_cross_attn = DeformScaledDotAttnLayerLocalrout(
            n_features, n_heads, n_points, s_sampling, attn_pdrop,
            generate_offsets_with_positional_embedding,
            use_gate=rgb_use_gate        # ✨ 控制 RGB 是否门控
        )
        self.LN_rgb_attn = nn.LayerNorm(n_features)

        self.ir_cross_attn = DeformScaledDotAttnLayerLocalrout(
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
        rgb_feat_out = rgb_feat_flat.transpose(1, 2).view(B, C, H, W)

        ir_x_rgb = ir_feat_map + self.ir_cross_attn(ir_feat_map, rgb_feat_map, reference_points, pos_emb)
        ir_feat_flat = ir_x_rgb.flatten(2).transpose(1, 2)
        ir_feat_flat = self.LN_ir_attn(ir_feat_flat)
        ir_feat_flat = self.LN_ir_ffn(ir_feat_flat + self.ir_ffn(ir_feat_flat))
        ir_feat_out = ir_feat_flat.transpose(1, 2).view(B, C, H, W)

        return [rgb_feat_out, ir_feat_out]



class DeformScaledDotTransformerFusionBlockLocalrout(nn.Module):

    def __init__(self, n_features: int = 256, n_heads: int = 8, n_points: int = 8, s_sampling: int = 7,
                 n_layers: int = 1, attn_pdrop: float = 0.1, ffn_pdrop: float = 0.1, ffn_exp: int = 4,
                 generate_offsets_with_positional_embedding: bool = True,
                 rgb_use_gate: bool = True, ir_use_gate: bool = True):  # ✨ 新增
        super(DeformScaledDotTransformerFusionBlockLocalrout, self).__init__()

        self.n_features = n_features
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_points = n_points

        transformer_layer = DeformScaledDotTransformerFusionLayerLocalrout(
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

        out = torch.cat([rgb_feat_out, ir_feat_out], dim=1) # [B, 2xC, H, W]
        output = self.output_layer(out) # [B, C, H, W]

        return output

