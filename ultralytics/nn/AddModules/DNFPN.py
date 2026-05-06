# ultralytics/nn/AddModules/DNFPN.py
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def _info_nce(q: torch.Tensor,
              k_pos: torch.Tensor,
              temperature: float = 0.07,
              k_neg_extra: torch.Tensor | None = None) -> torch.Tensor:
    """
    q: [N, D], k_pos: [N, D] aligned positives
    negatives: all other keys in (k_pos + extra)
    """
    assert q.dim() == 2 and k_pos.dim() == 2 and q.shape == k_pos.shape
    if k_neg_extra is not None:
        k_all = torch.cat([k_pos, k_neg_extra], dim=0)  # [N+M, D]
    else:
        k_all = k_pos

    logits = (q @ k_all.T) / temperature
    labels = torch.arange(q.size(0), device=q.device)
    return F.cross_entropy(logits, labels)


class _TokenProj(nn.Module):
    """1x1 conv projection to token embedding space."""
    def __init__(self, in_ch: int, dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class DNFPNLoss(nn.Module):
    """
    DN-FPN auxiliary loss (DNTR-style), token-level.

    Geo: P_i tokens ~ C_i tokens (same level, aligned indices)
    Sem: P_i tokens ~ Up(P_{i+1}) tokens (aligned indices)

    Important for YOLO: C_i channels may differ from P_i channels,
    so Geo uses two separate projections: geo_proj_c / geo_proj_p.
    """
    def __init__(self,
                 embed_dim: int = 256,
                 temperature: float = 0.07,
                 tokens_per_level: int = 256,
                 cross_level_negatives: bool = True,
                 geo_weight: float = 1.0,
                 sem_weight: float = 0.25,
                 sem_upsample_mode: str = "bilinear",
                 detach_keys: bool = False):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.temperature = float(temperature)
        self.tokens_per_level = int(tokens_per_level)
        self.cross_level_negatives = bool(cross_level_negatives)
        self.geo_weight = float(geo_weight)
        self.sem_weight = float(sem_weight)
        self.sem_upsample_mode = str(sem_upsample_mode)
        self.detach_keys = bool(detach_keys)

        self._built = False
        self._c_ch: list[int] = []
        self._p_ch: list[int] = []

        self.geo_proj_c: nn.ModuleList
        self.geo_proj_p: nn.ModuleList
        self.sem_proj_p: nn.ModuleList  # for P features (all levels)

    @torch.no_grad()
    def _sample_indices(self, b: int, hw: int, n: int, device: torch.device) -> torch.Tensor:
        n = min(n, hw)
        return torch.randint(0, hw, (b, n), device=device)

    def _gather_tokens(self,
                       feat: torch.Tensor,
                       proj: nn.Module,
                       n_tokens: int,
                       idx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        feat [B,C,H,W] -> tokens [B*n, D], idx [B,n]
        """
        b = feat.shape[0]
        x = proj(feat)  # [B,D,H,W]
        x = F.normalize(x, dim=1)
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, HW, D]
        hw = x.shape[1]

        if idx is None:
            idx = self._sample_indices(b, hw, n_tokens, x.device)  # [B,n]

        d = x.shape[2]
        tokens = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))  # [B,n,D]
        tokens = tokens.reshape(-1, d)  # [B*n, D]
        return tokens, idx

    def _build(self, c_feats: list[torch.Tensor], p_feats: list[torch.Tensor]) -> None:
        self._c_ch = [int(t.shape[1]) for t in c_feats]
        self._p_ch = [int(t.shape[1]) for t in p_feats]
        if len(self._c_ch) != len(self._p_ch):
            raise ValueError(f"DNFPNLoss expects same #levels, got C={len(self._c_ch)} P={len(self._p_ch)}")

        # Geo uses separate projections for C and P
        self.geo_proj_c = nn.ModuleList([_TokenProj(ch, self.embed_dim) for ch in self._c_ch])
        self.geo_proj_p = nn.ModuleList([_TokenProj(ch, self.embed_dim) for ch in self._p_ch])

        # Sem uses P-side projections (each level by its own channels)
        self.sem_proj_p = nn.ModuleList([_TokenProj(ch, self.embed_dim) for ch in self._p_ch])

        self._built = True
        self.to(p_feats[0].device)

    def _maybe_rebuild(self, c_feats: list[torch.Tensor], p_feats: list[torch.Tensor]) -> None:
        c_now = [int(t.shape[1]) for t in c_feats]
        p_now = [int(t.shape[1]) for t in p_feats]
        if (not self._built) or (c_now != self._c_ch) or (p_now != self._p_ch):
            self._build(c_feats, p_feats)

    def forward(self, c_feats: list[torch.Tensor], p_feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if len(c_feats) != len(p_feats):
            raise ValueError(f"DNFPNLoss: len(c_feats)={len(c_feats)} != len(p_feats)={len(p_feats)}")

        self._maybe_rebuild(c_feats, p_feats)
        L = len(p_feats)

        geo_losses = []
        sem_losses = []

        # build token pools for extra negatives
        geo_neg_pool = []
        sem_neg_pool = []
        for i in range(L):
            c_tok, _ = self._gather_tokens(c_feats[i], self.geo_proj_c[i], self.tokens_per_level)
            p_tok, _ = self._gather_tokens(p_feats[i], self.sem_proj_p[i], self.tokens_per_level)
            if self.detach_keys:
                c_tok = c_tok.detach()
                p_tok = p_tok.detach()
            geo_neg_pool.append(c_tok)
            sem_neg_pool.append(p_tok)

        for i in range(L):
            # -------- Geo: P_i ~ C_i --------
            q_geo, idx = self._gather_tokens(p_feats[i], self.geo_proj_p[i], self.tokens_per_level)
            k_geo, _ = self._gather_tokens(c_feats[i], self.geo_proj_c[i], self.tokens_per_level, idx=idx)
            if self.detach_keys:
                k_geo = k_geo.detach()

            k_geo_extra = None
            if self.cross_level_negatives:
                extra = [geo_neg_pool[j] for j in range(L) if j != i]
                if extra:
                    k_geo_extra = torch.cat(extra, dim=0)

            geo_losses.append(_info_nce(q_geo, k_geo, self.temperature, k_neg_extra=k_geo_extra))

            # -------- Sem: P_i ~ Up(P_{i+1}) --------
            # if i < L - 1:
            # only keep high-level semantic alignment: P3-P4 and P4-P5 (skip P2-P3)
            if i < L - 1 and i >= 1:
                pi = p_feats[i]
                pj = p_feats[i + 1]

                if self.sem_upsample_mode in ("bilinear", "bicubic"):
                    pj_up = F.interpolate(pj, size=pi.shape[-2:], mode=self.sem_upsample_mode, align_corners=False)
                else:
                    pj_up = F.interpolate(pj, size=pi.shape[-2:], mode=self.sem_upsample_mode)

                q_sem, idx2 = self._gather_tokens(pi, self.sem_proj_p[i], self.tokens_per_level)
                k_sem, _ = self._gather_tokens(pj_up, self.sem_proj_p[i + 1], self.tokens_per_level, idx=idx2)
                if self.detach_keys:
                    k_sem = k_sem.detach()

                k_sem_extra = None
                if self.cross_level_negatives:
                    extra = [sem_neg_pool[j] for j in range(L) if j not in (i, i + 1)]
                    if extra:
                        k_sem_extra = torch.cat(extra, dim=0)

                sem_losses.append(_info_nce(q_sem, k_sem, self.temperature, k_neg_extra=k_sem_extra))

        geo_loss = self.geo_weight * torch.stack(geo_losses).mean()
        sem_loss = self.sem_weight * torch.stack(sem_losses).mean() if sem_losses else torch.zeros((), device=p_feats[0].device)
        ###输出指标
        # --------- add: cache per-level stats for logging ----------
        # geo_losses: length L (P2..)
        # sem_losses: length L-1 (P2~P3, P3~P4 ...)
        with torch.no_grad():
            geo_levels = [g.detach().float().item() for g in geo_losses]  # per level
            sem_levels = [s.detach().float().item() for s in sem_losses]  # per adjacent pair

            self.last_stats = {
                # "geo_levels": geo_levels,                    # e.g. [P2, P3, P4, P5]
                # "sem_levels": sem_levels,                    # e.g. [P2-3, P3-4, P4-5]
                # "geo_mean": float(torch.tensor(geo_levels).mean()) if len(geo_levels) else 0.0,
                # "sem_mean": float(torch.tensor(sem_levels).mean()) if len(sem_levels) else 0.0,
                "geo_mean": float(geo_loss.detach().cpu()),
                "sem_mean": float(sem_loss.detach().cpu()),
                "geo_levels": [float((self.geo_weight * g).detach().cpu()) for g in geo_losses],
                "sem_levels": [float((self.sem_weight * s).detach().cpu()) for s in sem_losses],
            }
        # ------------------------------------------------------------
        ###输出指标
        return geo_loss, sem_loss




# # ultralytics/nn/AddModules/DNFPN.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# class _ProjHead(nn.Module):
#     """Conv -> GAP -> MLP -> L2 norm, output [B, D]."""
#     def __init__(self, in_ch: int, dim: int = 256):
#         super().__init__()
#         self.conv = nn.Sequential(
#             nn.Conv2d(in_ch, in_ch, 3, 2, 1, bias=False),
#             nn.BatchNorm2d(in_ch),
#             nn.LeakyReLU(0.1, inplace=True),
#             nn.AdaptiveAvgPool2d(1),
#         )
#         self.mlp = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(in_ch, dim, bias=True),
#             nn.LeakyReLU(0.1, inplace=True),
#             nn.Linear(dim, dim, bias=True),
#         )
#
#     def forward(self, x):
#         z = self.mlp(self.conv(x))          # [B, D]
#         return F.normalize(z, dim=-1)       # L2 norm
#
#
# def _info_nce(q, k, temperature=0.07):
#     """
#     q: [B, D], k: [B, D]
#     positives = diagonal (same image in batch)
#     negatives = other images in batch
#     """
#     # cosine sim since already normalized -> dot product is cosine
#     logits = (q @ k.t()) / temperature     # [B, B]
#     labels = torch.arange(q.size(0), device=q.device)
#     return F.cross_entropy(logits, labels)
#
#
# class DNFPNLoss(nn.Module):
#     """
#     YOLO-friendly DN-FPN:
#     - geo: Pk should be close to Ck (same scale)
#     - sem: Pk should be close to P(k+1) (higher-level semantics)
#     Only used during training.
#     """
#     def __init__(self, embed_dim=256, temperature=0.07):
#         super().__init__()
#         self.embed_dim = embed_dim
#         self.temperature = temperature
#         self._built = False
#
#         self.c_align = nn.ModuleList()     # 1x1 conv to align Ck channel -> Pk channel
#         self.geo_head = nn.ModuleList()    # per-level projection
#         self.sem_head = nn.ModuleList()
#
#     def _build(self, c_feats, p_feats):
#         # c_feats, p_feats are list: [C2,C3,C4,C5] and [P2,P3,P4,P5]
#         assert len(c_feats) == len(p_feats), "C_feats and P_feats must have same #levels"
#         for c, p in zip(c_feats, p_feats):
#             c_ch, p_ch = c.shape[1], p.shape[1]
#             self.c_align.append(nn.Conv2d(c_ch, p_ch, 1, bias=False))
#             self.geo_head.append(_ProjHead(p_ch, self.embed_dim))
#             self.sem_head.append(_ProjHead(p_ch, self.embed_dim))
#         # NOTE: these layers are created lazily on first forward().
#         # Move them onto the same device as features to avoid CPU/GPU mismatch.
#         self.to(p_feats[0].device)
#         self._built = True
#
#     def forward(self, c_feats, p_feats):
#         """
#         return: geo_loss, sem_loss (scalars)
#         """
#         if not self._built:
#             self._build(c_feats, p_feats)
#
#         geo_loss = 0.0
#         sem_loss = 0.0
#         L = len(p_feats)
#
#         # embeddings per level
#         gC, gP, sP = [], [], []
#         for i in range(L):
#             c = self.c_align[i](c_feats[i])
#             p = p_feats[i]
#             gC.append(self.geo_head[i](c))
#             gP.append(self.geo_head[i](p))
#             sP.append(self.sem_head[i](p))
#
#         # geo: Pk ~ Ck
#         for i in range(L):
#             geo_loss = geo_loss + _info_nce(gP[i], gC[i], self.temperature)
#
#         # sem: Pk ~ P(k+1)
#         for i in range(L - 1):
#             sem_loss = sem_loss + _info_nce(sP[i], sP[i + 1], self.temperature)
#
#         return geo_loss, sem_loss
