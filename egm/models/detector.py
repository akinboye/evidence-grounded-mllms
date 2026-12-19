"""Cross-modal grounding detector (proposal Sec. 5.2, RQ1).

Frozen SigLIP vision and text encoders; a small trainable fusion module in which claim tokens
attend (cross-attention) to image patches and context tokens; a hierarchical head:

    p(supported)            = sigmoid(h_sup)
    p(contradicted)         = (1 - p_sup) * sigmoid(h_con)
    p(unverifiable)         = (1 - p_sup) * (1 - sigmoid(h_con))

so M-HalDetect (supported vs. not supported) trains h_sup only, while synthetic data trains both.
A separate head scores evidence conflict: a text-context statement checked against the image.
use_image=False gives the claim-only control (proposal Sec. 6.1.2).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODER = "google/siglip-base-patch16-224"   # so400m-patch14-384 for the full-size run


@dataclass
class DetectorConfig:
    encoder: str = ENCODER
    d_model: int = 512
    layers: int = 2
    heads: int = 8
    dropout: float = 0.1
    use_image: bool = True
    max_text_len: int = 64          # SigLIP's text length


class FusionLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, x_pad, mem, mem_pad):
        h = self.n1(x)
        x = x + self.drop(self.self_attn(h, h, h, key_padding_mask=x_pad, need_weights=False)[0])
        h = self.n2(x)
        a, w = self.cross_attn(h, mem, mem, key_padding_mask=mem_pad, need_weights=True,
                               average_attn_weights=True)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.n3(x)))
        return x, w                                   # w: [N, Lclaim, Lmem]


def _head(d, dropout):
    return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))


class GroundingDetector(nn.Module):
    def __init__(self, cfg: DetectorConfig, encoder: nn.Module | None = None):
        super().__init__()
        from transformers import SiglipModel
        self.cfg = cfg
        self.encoder = encoder if encoder is not None else SiglipModel.from_pretrained(cfg.encoder,
                                                                                         torch_dtype=torch.float16)
        self.encoder.requires_grad_(False).eval()
        dv = self.encoder.config.vision_config.hidden_size
        dt = self.encoder.config.text_config.hidden_size
        d = cfg.d_model
        self.proj_img = nn.Sequential(nn.LayerNorm(dv), nn.Linear(dv, d))
        self.proj_txt = nn.Sequential(nn.LayerNorm(dt), nn.Linear(dt, d))
        self.segment = nn.Embedding(3, d)            # 0 claim, 1 image patch, 2 context
        self.null_mem = nn.Parameter(torch.zeros(1, 1, d))   # memory slot when nothing else is given
        self.layers = nn.ModuleList(FusionLayer(d, cfg.heads, cfg.dropout) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.head_sup, self.head_con, self.head_conflict = (_head(d, cfg.dropout) for _ in range(3))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()                           # frozen encoder stays in eval mode
        return self

    def trainable_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}

    # ---- frozen encoders ---------------------------------------------------------------
    @torch.no_grad()
    def encode_images(self, pixel_values):
        dt = next(self.encoder.parameters()).dtype
        return self.encoder.vision_model(pixel_values=pixel_values.to(dt)).last_hidden_state   # [B, P, dv]

    @torch.no_grad()
    def encode_text(self, input_ids):
        return self.encoder.text_model(input_ids=input_ids).last_hidden_state                   # [N, L, dt]

    # ---- fusion ---------------------------------------------------------------------------
    def forward(self, claim_ids, claim_pad, img_feats=None, img_index=None, ctx_ids=None, ctx_pad=None,
                return_attention=False):
        """claim_ids [N, L]; claim_pad [N, L] True at padding; img_feats [B, P, dv] from encode_images;
        img_index [N] which image each claim belongs to; ctx_ids/ctx_pad [N, Lc] optional context."""
        x = self.proj_txt(self.encode_text(claim_ids).float()) + self.segment.weight[0]
        N = x.shape[0]
        mem, pads, n_img = [], [], 0
        if self.cfg.use_image and img_feats is not None:
            im = self.proj_img(img_feats.float())[img_index] + self.segment.weight[1]
            mem.append(im)
            pads.append(torch.zeros(im.shape[:2], dtype=torch.bool, device=x.device))
            n_img = im.shape[1]
        if ctx_ids is not None:
            mem.append(self.proj_txt(self.encode_text(ctx_ids).float()) + self.segment.weight[2])
            pads.append(ctx_pad)
        mem.append(self.null_mem.expand(N, 1, -1))
        pads.append(torch.zeros(N, 1, dtype=torch.bool, device=x.device))
        mem, mem_pad = torch.cat(mem, 1), torch.cat(pads, 1)

        attn = None
        for layer in self.layers:
            x, attn = layer(x, claim_pad, mem, mem_pad)
        x = self.norm(x)
        keep = (~claim_pad).unsqueeze(-1).float()
        pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
        out = {"h_sup": self.head_sup(pooled).squeeze(-1), "h_con": self.head_con(pooled).squeeze(-1),
               "h_conflict": self.head_conflict(pooled).squeeze(-1)}
        if return_attention and n_img:
            # attention of claim tokens over image patches (last layer), averaged over claim tokens
            a = (attn[:, :, :n_img] * keep).sum(1) / keep.sum(1)
            out["patch_attention"] = a                # [N, P]
        return out

    @staticmethod
    def probs(out):
        ps = torch.sigmoid(out["h_sup"])
        pc = torch.sigmoid(out["h_con"])
        return torch.stack([ps, (1 - ps) * pc, (1 - ps) * (1 - pc)], -1)   # supported, contradicted, unverifiable

    def config_dict(self):
        return asdict(self.cfg)


def detector_loss(out, labels, w_sup=1.0, w_con=1.0, pos_weight_sup=None, pos_weight_con=None):
    """labels: 0 supported, 1 contradicted, 2 unverifiable, -1 not supported (unknown which).
    Weighted BCE on both levels of the hierarchical head (class imbalance via pos_weight)."""
    y_sup = (labels == 0).float()
    loss = w_sup * F.binary_cross_entropy_with_logits(out["h_sup"], y_sup, pos_weight=pos_weight_sup)
    known = labels >= 1
    if known.any():
        y_con = (labels[known] == 1).float()
        loss = loss + w_con * F.binary_cross_entropy_with_logits(out["h_con"][known], y_con,
                                                                 pos_weight=pos_weight_con)
    return loss
