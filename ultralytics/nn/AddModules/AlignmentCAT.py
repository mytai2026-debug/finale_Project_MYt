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


class DeformScaledDotAttnLayerLocal(nn.Module):

    def __init__(self, n_features=256, n_heads=8, n_points=8, sampling_field=7, attn_pdrop=.1,
                 generate_offsets_with_positional_embedding=False):
        super(DeformScaledDotAttnLayerLocal, self).__init__()

        self.n_features = n_features
        self.n_heads = n_heads
        self.n_points = n_points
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
                nn.SiLU())
            sampling_block_bottom = nn.Conv2d(n_features, n_points * 2, kernel_size=1)
            return nn.Sequential(
                *([sampling_block_top] + [sampling_block for _ in range(n_samplers - 1)] + [sampling_block_bottom]))

        self.sampling_offsets = _gen_sampling_blocks(n_features, n_points, self._N_SAMPLERS)
        self.query_proj = nn.Conv2d(n_features, n_features, 1, groups=n_heads)
        self.key_proj = nn.Conv2d(n_features * n_points, n_features * n_points, 1, groups=n_heads * n_points)
        self.value_proj = nn.Conv2d(n_features * n_points, n_features * n_points, 1, groups=n_heads * n_points)
        self.output_proj = nn.Conv2d(n_features, n_features, 1)

        self._offsets_with_pos = generate_offsets_with_positional_embedding
        self.relative_position_bias_table = nn.Parameter(torch.zeros(
            (1, self.n_heads, self._SAMPLING_FIELD, self._SAMPLING_FIELD)), requires_grad=True)
        self._bias_forward = self._table_bias_forward

        self.dropout = nn.Dropout(p=attn_pdrop)

        self._scale = math.sqrt(n_features // n_heads)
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
        if not pos_emb is None:
            return x + pos_emb
        else:
            return x

    def _table_bias_forward(self, actual_offsets, bs, H, W, n_query):  # generate offset bias with interpolation
        positions = actual_offsets.view(bs, self.n_points, n_query, 2).transpose(1, 2).reshape(bs * n_query, 1,
                                                                                               self.n_points,
                                                                                               2)  # [bsxp, H, W, 2] -> [bsxHxW, 1, p, 2]
        sampled_bias = F.grid_sample(input=self.relative_position_bias_table.expand(bs * n_query, -1, -1, -1),
                                     grid=positions, mode='bilinear', align_corners=False)  # [bsxHxW, h, 1, p]
        attn_bias = sampled_bias.view(bs, n_query, self.n_heads, self.n_points).transpose(1, 2).reshape(
            bs * self.n_heads * n_query, 1, self.n_points)  # [bsxhxHxW, 1, p]
        return attn_bias

    def forward(self, query: torch.Tensor, x: torch.Tensor, reference_points: torch.Tensor,
                positional_embeddings: Optional[torch.Tensor] = None):
        bs_q, d_q, H_q, W_q = query.shape
        bs, d_x, H, W = x.shape
        n_query = H_q * W_q
        assert bs == bs_q, "inconsistent batch size, query: %d, x: %d" % (bs_q, bs)
        assert d_q == d_x, "inconsistent channels, query: %d, x: %d" % (d_q, d_x)
        assert H_q == H and W_q == W, "inconsistent feature map size, query: (%d, %d), x: (%d, %d)" % (H_q, W_q, H, W)

        # generating offsets
        query_embed = self._with_pos_emb(query, positional_embeddings)
        if self._offsets_with_pos:
            x_embed = self._with_pos_emb(x, positional_embeddings)
            reception = torch.cat([query_embed, x_embed], dim=1)  # [bs, 2xC, H, W]
        else:
            reception = torch.cat([query, x], dim=1)
        offsets = self.sampling_offsets(reception).tanh()  # [bs, 2xp, H, W]; scaled to [-1, 1]

        # normalizing and truncating sampling positions
        offsets = offsets.reshape(bs * self.n_points, 2, H, W).permute(0, 2, 3,
                                                                       1)  # [bs, 2xp, H, W] -> [bsxp, 2, H, W] -> [bsxp, H, W, 2]
        scaler = torch.as_tensor([self._SAMPLING_FIELD / 2 / W, self._SAMPLING_FIELD / 2 / H],
                                 dtype=offsets.dtype, device=offsets.device)[None, None, None, :]  # [1, 1, 1, 2]
        offsets = offsets * scaler  # scale offsets
        sampling_loc = torch.clamp(reference_points + offsets, -1, 1).view(bs, self.n_points, H, W,
                                                                           2)  # [bsxp, H, W, 2] -> [bs, p, H, W, 2]

        # sampling deformed features
        sampled = []
        for i in range(self.n_points):
            sampled.append(F.grid_sample(input=x, grid=sampling_loc[:, i], mode='bilinear', align_corners=False))
        sampled = torch.stack(sampled, dim=1).view(bs, self.n_points * self.n_features, H,
                                                   W)  # [bs, p, C, H, W] -> [bs, p*C, H, W]

        # obtain query, key, and value
        query = self.query_proj(query_embed).reshape(bs * self.n_heads, self.n_features_per_head,
                                                     n_query)  # [bsxh, c, HxW]
        query = query.transpose(1, 2).reshape(bs * self.n_heads * n_query, 1,
                                              self.n_features_per_head)  # [bsxhxHxW, 1, c]
        key = self.key_proj(sampled).view(bs, self.n_points, self.n_heads, self.n_features_per_head,
                                          n_query)  # [bs, p, h, c, HxW]
        key = key.permute(0, 2, 4, 1, 3).reshape(bs * self.n_heads * n_query, self.n_points,
                                                 self.n_features_per_head)  # [bsxhxHxW, p, c]
        value = self.value_proj(sampled).view(bs, self.n_points, self.n_heads, self.n_features_per_head,
                                              n_query)  # [bs, p, h, c, HxW]
        value = value.permute(0, 2, 4, 1, 3).reshape(bs * self.n_heads * n_query, self.n_points,
                                                     self.n_features_per_head)  # [bsxhxHxW, p, c]

        # calculating scaled-dot attention
        actual_offsets = sampling_loc.view(-1, H, W, 2) - reference_points  # [bsxp, H, W, 2]
        attn_bias = self._bias_forward(actual_offsets, bs, H, W, n_query)  # [bsxhxHxW, 1, p]
        attn = torch.matmul(query, key.transpose(1, 2)) / self._scale + attn_bias  # [bsxhxHxW, 1, p]

        attn = self.dropout(F.softmax(attn, dim=2, dtype=attn.dtype))
        out = torch.matmul(attn, value).view(bs * self.n_heads, n_query,
                                             self.n_features_per_head)  # [bsxhxHxW, 1, c] -> [bsxh, H*W, c]
        out = out.transpose(1, 2).reshape(bs, self.n_features, H, W)  # [bs, C, H, W]
        output = self.output_proj(out)  # [bs, C, H, W]

        return output
class DeformScaledDotTransformerFusionLayerLocal(nn.Module):

    def __init__(self, n_features: int = 256, n_heads: int = 8, n_points: int = 8, s_sampling: int = 7,
                 attn_pdrop: float = .1, ffn_pdrop: float = .1, ffn_exp: int = 4,
                 generate_offsets_with_positional_embedding: bool = True):
        super(DeformScaledDotTransformerFusionLayerLocal, self).__init__()

        self.n_features = n_features
        self.n_heads = n_heads
        self.n_ffn_features = n_features * ffn_exp
        self.n_points = n_points

        # deformAttn\
        self.rgb_cross_attn = DeformScaledDotAttnLayerLocal(n_features, n_heads, n_points, s_sampling, attn_pdrop,
                                                            generate_offsets_with_positional_embedding)
        self.LN_rgb_attn = nn.LayerNorm(n_features)

        self.ir_cross_attn = DeformScaledDotAttnLayerLocal(n_features, n_heads, n_points, s_sampling, attn_pdrop,
                                                           generate_offsets_with_positional_embedding)
        self.LN_ir_attn = nn.LayerNorm(n_features)

        # ffn
        self.rgb_ffn = nn.Sequential(nn.Linear(n_features, n_features*ffn_exp),
                                     nn.GELU(),
                                     nn.Linear(n_features*ffn_exp, n_features),
                                     nn.Dropout(p=ffn_pdrop))
        self.LN_rgb_ffn = nn.LayerNorm(n_features)

        self.ir_ffn = nn.Sequential(nn.Linear(n_features, n_features*ffn_exp),
                                    nn.GELU(),
                                    nn.Linear(n_features*ffn_exp, n_features),
                                    nn.Dropout(p=ffn_pdrop))
        self.LN_ir_ffn = nn.LayerNorm(n_features)


    def forward(self, rgb_feat_map, ir_feat_map, pos_emb, reference_points):

        B, C, H, W = rgb_feat_map.shape

        rgb_x_ir = rgb_feat_map + self.rgb_cross_attn(rgb_feat_map, ir_feat_map, reference_points, pos_emb)
        rgb_feat_flat = rgb_x_ir.flatten(2).transpose(1, 2) # [B, C, H, W] -> [B, HxW, C]
        rgb_feat_flat = self.LN_rgb_attn(rgb_feat_flat)
        rgb_feat_flat = self.LN_rgb_ffn(rgb_feat_flat + self.rgb_ffn(rgb_feat_flat))
        rgb_feat_out = rgb_feat_flat.transpose(1, 2).view(B, C, H, W) # [B, HxW, C] -> [B, C, H, W]

        ir_x_rgb = ir_feat_map + self.ir_cross_attn(ir_feat_map, rgb_feat_map, reference_points, pos_emb)
        ir_feat_flat = ir_x_rgb.flatten(2).transpose(1, 2) # [B, C, H, W] -> [B, HxW, C]
        ir_feat_flat = self.LN_ir_attn(ir_feat_flat)
        ir_feat_flat = self.LN_ir_ffn(ir_feat_flat + self.ir_ffn(ir_feat_flat))
        ir_feat_out = ir_feat_flat.transpose(1, 2).view(B, C, H, W) # [B, HxW, C] -> [B, C, H, W]

        return [rgb_feat_out, ir_feat_out]

#
# class DeformScaledDotTransformerFusionLayerLocal(nn.Module):
#     def __init__(self, n_features: int = 256, n_heads: int = 8, n_points: int = 8, s_sampling: int = 7,
#                  attn_pdrop: float = .1, ffn_pdrop: float = .1, ffn_exp: int = 4,
#                  generate_offsets_with_positional_embedding: bool = True):
#         super(DeformScaledDotTransformerFusionLayerLocal, self).__init__()
#
#         self.n_features = n_features
#         self.n_heads = n_heads
#         self.n_ffn_features = n_features * ffn_exp
#         self.n_points = n_points
#
#         # 只保留 RGB←IR 的 cross-attn 分支
#         self.rgb_cross_attn = DeformScaledDotAttnLayerLocal(
#             n_features, n_heads, n_points, s_sampling, attn_pdrop,
#             generate_offsets_with_positional_embedding
#         )
#         self.LN_rgb_attn = nn.LayerNorm(n_features)
#
#         # IR 不再做 cross-attn，只做一个轻量 FFN（也可以直接 identity）
#         self.ir_ffn = nn.Sequential(
#             nn.Linear(n_features, n_features * ffn_exp),
#             nn.GELU(),
#             nn.Linear(n_features * ffn_exp, n_features),
#             nn.Dropout(p=ffn_pdrop),
#         )
#         self.LN_ir_ffn = nn.LayerNorm(n_features)
#
#         # RGB 的 FFN 分支保持不变
#         self.rgb_ffn = nn.Sequential(
#             nn.Linear(n_features, n_features * ffn_exp),
#             nn.GELU(),
#             nn.Linear(n_features * ffn_exp, n_features),
#             nn.Dropout(p=ffn_pdrop),
#         )
#         self.LN_rgb_ffn = nn.LayerNorm(n_features)
#
#     def forward(self, rgb_feat_map, ir_feat_map, pos_emb, reference_points):
#         B, C, H, W = rgb_feat_map.shape
#
#         # 👉 只让 RGB 去“查询 + 纠正”IR 特征（RGB 为 query，IR 为 key/value）
#         rgb_x_ir = rgb_feat_map + self.rgb_cross_attn(
#             rgb_feat_map, ir_feat_map, reference_points, pos_emb
#         )                # [B, C, H, W]
#
#         rgb_feat_flat = rgb_x_ir.flatten(2).transpose(1, 2)   # [B, H*W, C]
#         rgb_feat_flat = self.LN_rgb_attn(rgb_feat_flat)
#         rgb_feat_flat = self.LN_rgb_ffn(rgb_feat_flat + self.rgb_ffn(rgb_feat_flat))
#         rgb_feat_out = rgb_feat_flat.transpose(1, 2).view(B, C, H, W)
#
#         # 👉 IR 分支不再跨模态对齐，只做一个本模态的 FFN（也可以直接 ir_feat_out = ir_feat_map）
#         ir_feat_flat = ir_feat_map.flatten(2).transpose(1, 2)   # [B, H*W, C]
#         ir_feat_flat = self.LN_ir_ffn(ir_feat_flat + self.ir_ffn(ir_feat_flat))
#         ir_feat_out = ir_feat_flat.transpose(1, 2).view(B, C, H, W)
#
#         return [rgb_feat_out, ir_feat_out]


class CrossModalAlignmentModule(nn.Module):
    """
    轻量级 RGB→IR 粗对齐模块：
    输入：rgb_feat, ir_feat [B, C, H, W]
    输出：rgb_feat_aligned, ir_feat （IR 不动，RGB warp 到 IR 坐标系）
    """
    def __init__(self, n_features: int = 256, max_shift: float = 7.0):
        """
        n_features: 通道数，和 DeformCAT 的 C 一致（比如 256）
        max_shift: 允许的最大平移（像素），例如 4 像素
        """
        super().__init__()
        self.n_features = n_features
        self.max_shift = max_shift

        # 用 RGB+IR 拼接后预测每个位置的平移 (Δx, Δy)
        self.offset_conv = nn.Sequential(
            nn.Conv2d(2 * n_features, n_features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(n_features),
            nn.SiLU(inplace=True),
            nn.Conv2d(n_features, 2, kernel_size=3, padding=1, bias=True)
        )


    def forward(self, rgb_feat: torch.Tensor, ir_feat: torch.Tensor):
        """
        Args:
            rgb_feat: [B, C, H, W]
            ir_feat : [B, C, H, W]

        Returns:
            rgb_aligned: [B, C, H, W]  # warp 后的 RGB 特征
            ir_feat    : [B, C, H, W]  # 不动
        """
        B, C, H, W = rgb_feat.shape
        assert C == self.n_features

        # 1) 拼接两模态特征，预测 offset
        x = torch.cat([rgb_feat, ir_feat], dim=1)  # [B, 2C, H, W]
        offset = self.offset_conv(x)               # [B, 2, H, W]

        # 用 tanh 限制范围，再映射到 ±max_shift 像素
        offset = torch.tanh(offset) * self.max_shift  # 像素坐标系下的 Δx, Δy


        # 2) 构造基础网格（[-1,1] 坐标）
        # grid_y, grid_x: [H, W]
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=rgb_feat.device, dtype=rgb_feat.dtype),
            torch.linspace(-1.0, 1.0, W, device=rgb_feat.device, dtype=rgb_feat.dtype),
            indexing="ij"
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1)  # [H, W, 2]
        base_grid = base_grid.unsqueeze(0).expand(B, H, W, 2)  # [B, H, W, 2]

        # 3) 把像素偏移映射到 [-1,1] 坐标系
        # Δx_pix / ((W-1)/2) ≈ Δx_norm * 1
        # Δy_pix / ((H-1)/2) ≈ Δy_norm * 1
        # 所以 Δx_norm = Δx_pix * 2 / (W-1)
        dx = offset[:, 0, ...] * (2.0 / max(W - 1, 1))
        dy = offset[:, 1, ...] * (2.0 / max(H - 1, 1))

        flow_grid = torch.stack([dx, dy], dim=-1)  # [B, H, W, 2]
        samp_grid = torch.clamp(base_grid + flow_grid, -1.0, 1.0)  # [B, H, W, 2]

        # 4) 用 grid_sample 把 RGB warp 到 IR 坐标系
        rgb_aligned = F.grid_sample(
            rgb_feat, samp_grid,
            mode="bilinear", padding_mode="border", align_corners=True
        )

        return rgb_aligned, ir_feat



class AAMDeformScaledDotTransformerFusionBlockLocal(nn.Module):

    def __init__(self, n_features: int = 256, n_heads: int = 8, n_points: int = 8, s_sampling: int = 7, n_layers: int = 1,
                 attn_pdrop: float = 0.1, ffn_pdrop: float = 0.1, ffn_exp: int = 4,
                 generate_offsets_with_positional_embedding: bool = True,
                 use_alignment: bool = True,
                 max_align_shift: float = 4.0):
        super(AAMDeformScaledDotTransformerFusionBlockLocal, self).__init__()

        self.n_features = n_features
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_points = n_points

        # ✅ 新增：可选的对齐模块
        self.use_alignment = use_alignment
        if self.use_alignment:
            self.align_module = CrossModalAlignmentModule(
                n_features=n_features,
                max_shift=max_align_shift
            )
        else:
            self.align_module = None

        transformer_layer = DeformScaledDotTransformerFusionLayerLocal(
            n_features, n_heads, n_points, s_sampling,
            attn_pdrop=attn_pdrop, ffn_pdrop=ffn_pdrop, ffn_exp=ffn_exp,
            generate_offsets_with_positional_embedding=generate_offsets_with_positional_embedding
        )
        self.transformer_layers = nn.ModuleList([deepcopy(transformer_layer) for _ in range(self.n_layers)])
        self.output_layer = ConvGLUDownsample(n_features, 3)

        self._temperature = 10000
        self._scale = 2*math.pi
        self._normalize = True
        self._using_cuda = torch.cuda.is_available()

    @torch.no_grad()
    def _get_pos_emb(self, x: torch.Tensor):
        H_, W_ = x.shape[2:]
        y_embed = torch.arange(0, H_, 1, dtype=x.dtype, device=x.device)[None, :, None].repeat(1, 1, W_)  # [1, H_, W_]
        x_embed = torch.arange(0, W_, 1, dtype=x.dtype, device=x.device)[None, None, :].repeat(1, H_, 1)  # [1, H_, W_]
        # print(x_embed.shape, y_embed.shape)

        if self._normalize:
            eps = 1e-6
            y_embed = (y_embed - 0.5) / (y_embed[:, -1:, :] + eps) * self._scale
            x_embed = (x_embed - 0.5) / (x_embed[:, :, -1:] + eps) * self._scale

        with amp.autocast(enabled=self._using_cuda):
            dim_t = torch.arange(self.n_features // 2, dtype=x.dtype, device=x.device)
            dim_t = (self._temperature ** (2 * (torch.div(dim_t, 2, rounding_mode='trunc')) / (self.n_features // 2)))

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)

        return pos

    @torch.no_grad()
    def _get_reference_points(self, x: torch.Tensor):
        B, _, H, W, = x.shape
        ref_y, ref_x = torch.meshgrid(torch.linspace(0.5 / H, (H - 0.5) / H, H, dtype=x.dtype, device=x.device),
                                      torch.linspace(0.5 / W, (W - 0.5) / W, W, dtype=x.dtype, device=x.device),
                                      indexing='ij')
        ref = torch.stack((ref_x[None, :], ref_y[None, :]), -1).expand(B * self.n_points, -1, -1, -1)  # [Bxp, H, W, 2]
        ref = ref * 2 - 1
        return ref


    def forward(self, feat_maps):

            assert len(feat_maps) == 2
            rgb_feat_map, ir_feat_map = feat_maps

            # ✅ 1) 先做粗对齐：RGB → IR
            if self.use_alignment and self.align_module is not None:
                rgb_feat_map, ir_feat_map = self.align_module(rgb_feat_map, ir_feat_map)

            # ✅ 2) 再做原来的 DeformCAT 残差对齐 + 融合
            pos_emb = self._get_pos_emb(rgb_feat_map)
            reference_points = self._get_reference_points(rgb_feat_map)

            rgb_feat_out, ir_feat_out = rgb_feat_map, ir_feat_map
            for i in range(self.n_layers):
                rgb_feat_out, ir_feat_out = self.transformer_layers[i](
                    rgb_feat_out, ir_feat_out, pos_emb, reference_points
                )

            out = torch.cat([rgb_feat_out, ir_feat_out], dim=1)  # [B, 2C, H, W]
            output = self.output_layer(out)                      # [B, C, H, W]

            return output




























# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math
# from typing import Optional
#
#
# class ConvGLUDownsample(nn.Module):
#     def __init__(self, n_features=256, kernel_size=3):
#         super(ConvGLUDownsample, self).__init__()
#
#         self.n_features = n_features
#         self.kernel_size = kernel_size
#         _N_INPUTS = n_features * 2
#         self.n_inputs = _N_INPUTS
#
#         self.fc1 = nn.Conv2d(_N_INPUTS, _N_INPUTS, kernel_size=1, stride=1)
#         self.dw_conv = nn.Conv2d(_N_INPUTS, n_features, kernel_size=kernel_size, stride=1, padding=kernel_size // 2,
#                                  groups=n_features)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x: torch.Tensor):
#         B, C, H, W = x.shape
#         assert C == self.n_inputs
#         x1, x2 = torch.chunk(x, chunks=2, dim=1)  # [B, c, H, W]
#
#         x = self.fc1(x)  # [B, C, H, W]
#         x = x.view(B, 2, self.n_features, H, W).transpose(1, 2).reshape(B, C, H, W)
#         x = self.sigmoid(self.dw_conv(x))  # [B, c, H, W]
#         y = x1 * x + x2 * (1 - x)
#
#         return y
#
#
# class DeformableCrossAttentionModule(nn.Module):
#     def __init__(self, n_features: int, n_heads: int, n_points: int, sampling_field: int):
#         super(DeformableCrossAttentionModule, self).__init__()
#
#         self.n_features = n_features
#         self.n_heads = n_heads
#         self.n_points = n_points
#         _N_GROUPS = n_points * 2
#
#         # Check divisibility
#         assert n_features % n_heads == 0
#         assert n_features % _N_GROUPS == 0
#         self.n_features_per_head = n_features // n_heads
#
#         self._SAMPLING_FIELD = sampling_field
#         self._N_SAMPLERS = (self._SAMPLING_FIELD - 1) // 2
#
#         # Create the sampling blocks for offsets
#         def _gen_sampling_blocks(n_features, n_points, n_samplers):
#             sampling_block_top = ConvGLUDownsample(n_features, kernel_size=3)
#             sampling_block = nn.Sequential(
#                 nn.Conv2d(n_features, n_features, kernel_size=3, padding=1, groups=n_features),
#                 nn.GroupNorm(_N_GROUPS, n_features),
#                 nn.SiLU()
#             )
#             sampling_block_bottom = nn.Conv2d(n_features, n_points * 2, kernel_size=1)
#             return nn.Sequential(
#                 *([sampling_block_top] + [sampling_block for _ in range(n_samplers - 1)] + [sampling_block_bottom]))
#
#         self.sampling_offsets = _gen_sampling_blocks(n_features, n_points, self._N_SAMPLERS)
#
#         # Query, Key, and Value projections
#         self.query_proj = nn.Conv2d(n_features, n_features, 1, groups=n_heads)
#         self.key_proj = nn.Conv2d(n_features * n_points, n_features * n_points, 1, groups=n_heads * n_points)
#         self.value_proj = nn.Conv2d(n_features * n_points, n_features * n_points, 1, groups=n_heads * n_points)
#         self.output_proj = nn.Conv2d(n_features, n_features, 1)
#
#         self.dropout = nn.Dropout(p=0.1)
#
#     def forward(self, query: torch.Tensor, x: torch.Tensor, reference_points: torch.Tensor):
#         bs_q, d_q, H_q, W_q = query.shape
#         bs, d_x, H, W = x.shape
#         n_query = H_q * W_q
#
#         # Sanity checks for dimensions
#         assert bs == bs_q, f"Inconsistent batch size, query: {bs_q}, x: {bs}"
#         assert d_q == d_x, f"Inconsistent channels, query: {d_q}, x: {d_x}"
#         assert H_q == H and W_q == W, f"Inconsistent feature map size, query: ({H_q}, {W_q}), x: ({H}, {W})"
#
#         # Embedding for query and x
#         query_embed = query
#         x_embed = x
#         reception = torch.cat([query_embed, x_embed], dim=1)
#
#         # Compute offsets using sampling block
#         offsets = self.sampling_offsets(reception).tanh()
#         offsets = offsets.reshape(bs * self.n_points, 2, H, W).permute(0, 2, 3, 1)
#
#         # Rescale the offsets
#         scaler = torch.as_tensor([self._SAMPLING_FIELD / 2 / W, self._SAMPLING_FIELD / 2 / H], dtype=offsets.dtype,
#                                  device=offsets.device)[None, None, None, :]
#         offsets = offsets * scaler
#         sampling_loc = torch.clamp(reference_points + offsets, -1, 1).view(bs, self.n_points, H, W, 2)
#
#         # Sample the input tensor x based on the computed locations
#         sampled = []
#         for i in range(self.n_points):
#             sampled.append(F.grid_sample(input=x, grid=sampling_loc[:, i], mode='bilinear', align_corners=False))
#         sampled = torch.stack(sampled, dim=1).view(bs, self.n_points * self.n_features, H, W)
#
#         # Project query, key, and value
#         query = self.query_proj(query_embed).reshape(bs * self.n_heads, self.n_features_per_head, n_query)
#         query = query.transpose(1, 2).reshape(bs * self.n_heads * n_query, 1, self.n_features_per_head)
#
#         key = self.key_proj(sampled).view(bs, self.n_points, self.n_heads, self.n_features_per_head, n_query)
#         key = key.permute(0, 2, 4, 1, 3).reshape(bs * self.n_heads * n_query, self.n_points, self.n_features_per_head)
#
#         value = self.value_proj(sampled).view(bs, self.n_points, self.n_heads, self.n_features_per_head, n_query)
#         value = value.permute(0, 2, 4, 1, 3).reshape(bs * self.n_heads * n_query, self.n_points,
#                                                      self.n_features_per_head)
#
#         # Attention computation
#         attn = torch.matmul(query, key.transpose(1, 2)) / math.sqrt(self.n_features // self.n_heads)
#         attn = self.dropout(F.softmax(attn, dim=2, dtype=attn.dtype))
#         out = torch.matmul(attn, value).view(bs * self.n_heads, n_query, self.n_features_per_head)
#         out = out.transpose(1, 2).reshape(bs, self.n_features, H, W)
#
#         # Output projection
#         output = self.output_proj(out)
#
#         return output

#############普通匹配，双目红外论文的伪代码####

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
#
# class CrossModalMatcher(nn.Module):
#     """
#     简化版跨模态匹配模块：
#     输入：feat_rgb, feat_ir，形状都为 [B, C, H, W]
#     输出：两路模态的描述子 desc_rgb, desc_ir，用于匹配损失计算。
#     """
#     def __init__(self, c1, c2=None, d=128):
#         """
#         c1: 第一路特征通道数（例如 P2 的 256）
#         c2: 第二路特征通道数（默认等于 c1）
#         d : 描述子维度（embedding 维度）
#         """
#         super().__init__()
#         c2 = c2 or c1
#
#         self.rgb_head = nn.Sequential(
#             nn.Conv2d(c1, c1, 3, padding=1, bias=False),
#             nn.BatchNorm2d(c1),
#             nn.SiLU(inplace=True),
#             nn.Conv2d(c1, d, 3, padding=1, bias=False),
#             nn.BatchNorm2d(d),
#             nn.SiLU(inplace=True),
#         )
#
#         self.ir_head = nn.Sequential(
#             nn.Conv2d(c2, c2, 3, padding=1, bias=False),
#             nn.BatchNorm2d(c2),
#             nn.SiLU(inplace=True),
#             nn.Conv2d(c2, d, 3, padding=1, bias=False),
#             nn.BatchNorm2d(d),
#             nn.SiLU(inplace=True),
#         )
#
#     def forward(self, feat_rgb, feat_ir):
#         """
#         Args:
#             feat_rgb: [B, C1, H, W]
#             feat_ir : [B, C2, H, W]
#
#         Returns:
#             desc_rgb: [B, D, H, W]
#             desc_ir : [B, D, H, W]
#         """
#         desc_rgb = self.rgb_head(feat_rgb)
#         desc_ir = self.ir_head(feat_ir)
#         return desc_rgb, desc_ir
#############普通匹配，双目红外论文的伪代码####