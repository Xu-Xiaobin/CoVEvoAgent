"""CoVEvo-escape (G19 Stage B): antibody-aware interaction ranking model.

Extends CoVEvo with:
  - an antibody encoder: the Fv (heavy+light) sequence through the SAME
    backbone (shared ESM2-650M + DAPT adapter)
  - bidirectional cross-attention (RBD residues <-> antibody residues);
    the attention map doubles as the epitope estimate (G18)
  - mutation-aware interface pooling: cross-attended features at the mutation
    site, its ±window, and global, plus WT−mutant deltas
  - Stage A' loss: within-target pairwise ranking ON THE EVALUATED OUTPUT
    (rank_on_reg) + Huber + focal

Single antibody (LY-CoV1404) in this stage; multi-antibody is Stage D.
"""
from collections import defaultdict
from typing import Optional

import torch
from torch import nn

from .covevo import PairedDmsCollator, PairedDmsDataset


class CoVEvoEscapeDataset(PairedDmsDataset):
    """CoVEvo dataset + per-sample antibody Fv sequence.

    Stage B: constant antibody (ab_sequence). Stage D: per-assay antibody map
    (ab_map: assay_name -> Fv sequence; row assay_name -> its antibody).
    """

    def __init__(self, rows, tokenizer, max_length, feature_columns, feature_stats=None,
                 ab_sequence: Optional[str] = None, ab_map: Optional[dict] = None):
        super().__init__(rows, tokenizer, max_length, feature_columns, feature_stats)
        self.ab_sequence = ab_sequence
        self.ab_map = ab_map
        if ab_sequence is not None:
            self.ab = tokenizer([ab_sequence] * len(rows), truncation=True, max_length=512)
        elif ab_map is not None:
            # per-row antibody sequence from assay_name
            self.ab = tokenizer(
                [ab_map.get(r.get("assay_name", ""), "") for r in rows],
                truncation=True, max_length=512)
        else:
            self.ab = None

    def __getitem__(self, i):
        x = super().__getitem__(i)
        if self.ab is not None:
            x["ab_input_ids"] = self.ab["input_ids"][i]
            x["ab_attention_mask"] = self.ab["attention_mask"][i]
        # B4 auxiliary label: row's epitope distance, normalized like a feature
        r = self.rows[i]
        try:
            v = float(r.get("epitope_distance", ""))
        except (TypeError, ValueError):
            v = 0.0
        mean, std = self.feature_stats.get("epitope_distance", (0.0, 1.0))
        x["epitope_label"] = (v - mean) / std if std > 0 else 0.0
        return x


class CoVEvoEscapeCollator:
    def __init__(self, tokenizer):
        # Was `__import__("src.covevo", ...)`, which only resolves if `src/` itself is on
        # sys.path as a top-level package. `PairedDmsCollator` is already imported above.
        self.inner = PairedDmsCollator(tokenizer)
        self.tokenizer = tokenizer

    def __call__(self, xs):
        out = self.inner(xs)
        if "epitope_label" in xs[0]:
            out["epitope_label"] = torch.tensor([x["epitope_label"] for x in xs], dtype=torch.float32)
        if "ab_input_ids" in xs[0]:
            ab = self.tokenizer.pad(
                [{"input_ids": x["ab_input_ids"], "attention_mask": x["ab_attention_mask"]} for x in xs],
                return_tensors="pt",
            )
            out.update({f"ab_{k}": v for k, v in ab.items()})
        return out


class CrossAttention(nn.Module):
    """Scaled-dot-product cross attention: Q = RBD residues, K/V = antibody residues."""

    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert dim % heads == 0
        self.dim, self.heads, self.head_dim = dim, heads, dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, q, kv, q_mask=None, kv_mask=None, bias=None):
        """q: (B, Lq, D), kv: (B, Lk, D); returns (out (B,Lq,D), attn (B,H,Lq,Lk)).
        bias: (1, 1, Lq, 1) additive logit bias over query positions (epitope prior)."""
        B, Lq, _ = q.shape
        Lk = kv.shape[1]
        Q = self.q(q).view(B, Lq, self.heads, self.head_dim).transpose(1, 2)
        K = self.k(kv).view(B, Lk, self.heads, self.head_dim).transpose(1, 2)
        V = self.v(kv).view(B, Lk, self.heads, self.head_dim).transpose(1, 2)
        attn = (Q @ K.transpose(-1, -2)) * self.scale
        if bias is not None:
            attn = attn + bias.to(attn.device)
        if kv_mask is not None:
            attn = attn.masked_fill(~kv_mask[:, None, None, :].bool(), float("-inf"))
        if q_mask is not None:
            attn = attn.masked_fill(~q_mask[:, None, :, None].bool(), float("-inf"))
        attn = attn.softmax(dim=-1)
        attn = self.drop(attn)
        out = (attn @ V).transpose(1, 2).reshape(B, Lq, self.dim)
        return self.out(out), attn


class CoVEvoEscapeEncoder(nn.Module):
    supports_gradient_checkpointing = True

    def __init__(self, backbone, num_assays, num_targets, feature_dim, cfg):
        super().__init__()
        from .covevo import AssaySpecificMultiTaskHead
        self.backbone_model, self.config = backbone, backbone.config
        h = int(backbone.config.hidden_size)
        self.window = int(cfg.get("local_window", 8))
        ae, te = int(cfg.get("assay_embedding_dim", 16)), int(cfg.get("target_embedding_dim", 16))
        self.assay_embedding = nn.Embedding(num_assays, ae)
        self.target_embedding = nn.Embedding(num_targets, te)
        # CoVEvo 8-way fusion + cross-attention (site/local/global) + features + embeddings
        dim = h * 8 + h * 3 + feature_dim + ae + te
        self.cross_attn = CrossAttention(h, heads=int(cfg.get("cross_heads", 8)),
                                         dropout=float(cfg.get("cross_dropout", 0.1)))
        self.heads = nn.ModuleList([
            AssaySpecificMultiTaskHead(dim, int(cfg.get("fusion_hidden_dim", 512)),
                                       float(cfg.get("head_dropout", 0.1)))
            for _ in range(num_assays)
        ])
        # NOTE (2026-09-21): the B4 epitope-distance auxiliary head that used to live here
        # (`self.epitope_head = nn.Linear(dim, 1)`, its `epitope_aux_weight` and the
        # `epitope_logits` entry in the output dict) has been removed. It was inactive for the
        # released model: the Stage C config never set `epitope_aux_weight`, so the default 0.0
        # applied, the auxiliary loss term was never evaluated, and the head was never saved into
        # any checkpoint — no `epitope_head.*` tensor exists in the released CoVEvo-escape bundle. The head
        # only ever mattered to the unreleased stage-D4 configuration, which set the weight to 1.0.
        # The epitope machinery that IS live is the attention prior below (7MMO), which is a
        # buffer, is present at load time and does affect the Stage C result.
        # If a config still asks for the removed auxiliary head, fail loudly rather than
        # silently training without it.
        if cfg.get("epitope_aux_weight", 0):
            raise ValueError(
                "epitope_aux_weight is set, but the B4 epitope-distance auxiliary head was removed "
                "from this model on 2026-09-21 (it was inactive for the released Stage C model). "
                "Restore the head in covevo_escape.py and retrain, or drop the key from the config."
            )
        self.reg_weight = float(cfg.get("regression_weight", 1))
        self.focal_weight = float(cfg.get("focal_weight", 0))
        self.rank_weight = float(cfg.get("ranking_weight", 0))
        self.gamma = float(cfg.get("focal_gamma", 2))
        self.rank_margin = float(cfg.get("ranking_margin", 0.1))
        self.rank_on_reg = bool(cfg.get("rank_on_reg", False))
        # Return the attention map only when needed (G18 extraction) — the
        # variable-length antibody axis breaks Trainer's pad/gather in Stage D.
        self.return_attention = bool(cfg.get("return_attention", False))
        # Stage C: epitope attention prior (PDB 7MMO) for attention regularization.
        self.attn_reg_weight = float(cfg.get("attn_reg_weight", 0.0))
        self.attn_tau = float(cfg.get("attn_tau", 6.0))
        self.attn_bias_weight = float(cfg.get("attn_bias_weight", 0.0))
        self.has_epitope_prior = False  # (224,) logits over RBD tokens (0=cls, i+1=Spike 319+i)
        epitope_tsv = cfg.get("epitope_tsv")
        if epitope_tsv and self.attn_reg_weight > 0:
            import numpy as _np
            dist = {}
            with open(epitope_tsv) as fh:
                next(fh)
                for line in fh:
                    sp, _, d = line.split("\t")
                    dist[int(sp)] = float(d)
            # prior logits over RBD tokens: [cls, 223 residues, eos] = 225 tokens
            logits = _np.full(225, -1e9, dtype=_np.float32)
            for sp, d in dist.items():
                if 319 <= sp <= 541:
                    logits[sp - 319 + 1] = -d / self.attn_tau
            self.register_buffer("epitope_prior", torch.tensor(logits, dtype=torch.float32))
            self.attn_mask = self.epitope_prior > -1e8
            self.has_epitope_prior = True

    @property
    def is_gradient_checkpointing(self):
        return bool(getattr(self.backbone_model, "is_gradient_checkpointing", False))

    def gradient_checkpointing_enable(self, **kw):
        self.backbone_model.gradient_checkpointing_enable(**kw)

    def _encode(self, ids, mask):
        return self.backbone_model(input_ids=ids, attention_mask=mask,
                                   output_hidden_states=True, return_dict=True).hidden_states[-1]

    def _local(self, h, pos):
        return torch.stack([h[i, max(1, p - self.window):min(h.size(1) - 1, p + self.window + 1)].mean(0)
                            for i, p in enumerate(pos)])

    def forward(self, wt_input_ids, mut_input_ids, ab_input_ids=None,
                wt_attention_mask=None, mut_attention_mask=None, ab_attention_mask=None,
                mutation_token_idx=None, external_features=None, assay_id=None, target_id=None,
                labels=None, top_label=None, epitope_label=None, **kw):
        hw = self._encode(wt_input_ids, wt_attention_mask)
        hm = self._encode(mut_input_ids, mut_attention_mask)
        b = torch.arange(hw.size(0), device=hw.device)
        pw, pm = hw[b, mutation_token_idx], hm[b, mutation_token_idx]
        lw, lm = self._local(hw, mutation_token_idx), self._local(hm, mutation_token_idx)

        # antibody-aware interface features (cross-attention RBD -> antibody)
        cross, attn = None, None
        if ab_input_ids is not None:
            hab = self._encode(ab_input_ids, ab_attention_mask)
            bias = None
            if self.attn_bias_weight > 0 and self.has_epitope_prior:
                # additive epitope prior as hard attention bias (Stage C')
                bias = self.attn_bias_weight * self.epitope_prior
                bias = bias.reshape(1, 1, -1, 1).to(hm.device)
            cross, attn = self.cross_attn(hm, hab, q_mask=mut_attention_mask,
                                          kv_mask=ab_attention_mask, bias=bias)
            cs = cross[b, mutation_token_idx]
            cl = self._local(cross, mutation_token_idx)
            cg = cross.mean(dim=1)
        else:
            cs = cl = cg = torch.zeros_like(pm)

        z = torch.cat([hm[:, 0], hm[:, 0] - hw[:, 0], pw, pm, pm - pw, lw, lm, lm - lw,
                       cs, cl, cg,
                       external_features, self.target_embedding(target_id),
                       self.assay_embedding(assay_id)], -1)
        all_out = [head(z) for head in self.heads]
        regs = torch.stack([x[0] for x in all_out], 1)
        clss = torch.stack([x[1] for x in all_out], 1)
        ranks = torch.stack([x[2] for x in all_out], 1)
        reg = regs.gather(1, assay_id[:, None]).squeeze(1)
        cls = clss.gather(1, assay_id[:, None]).squeeze(1)
        rank = ranks.gather(1, assay_id[:, None]).squeeze(1)

        loss = None
        # Stage C: attention regularization toward the 7MMO epitope prior (G18).
        attn_reg = None
        if attn is not None and self.attn_reg_weight > 0 and self.has_epitope_prior:
            # aggregate attention over antibody tokens and heads -> (B, Lq)
            prof = attn.sum(dim=-1).mean(dim=1)  # (B, Lq)
            prof = prof / (prof.sum(dim=-1, keepdim=True) + 1e-8)
            dev = prof.device
            prior = self.epitope_prior.to(dev).unsqueeze(0).expand(prof.shape[0], -1)
            prior = prior.softmax(dim=-1)
            mask = self.attn_mask.to(dev).unsqueeze(0).expand(prof.shape[0], -1) & mut_attention_mask.bool()
            attn_reg = ((prof - prior) ** 2 * mask.float()).sum(dim=-1) / mask.float().sum(dim=-1).clamp(min=1)
            attn_reg = attn_reg.mean()
        if labels is not None:
            loss = self.reg_weight * nn.functional.huber_loss(reg, labels)
            if self.focal_weight and top_label is not None:
                bce = nn.functional.binary_cross_entropy_with_logits(cls, top_label, reduction="none")
                pt = torch.where(top_label > 0, torch.sigmoid(cls), 1 - torch.sigmoid(cls))
                loss = loss + self.focal_weight * ((1 - pt) ** self.gamma * bce).mean()
            if self.rank_weight:
                terms = []
                for a in assay_id.unique():
                    for t in target_id.unique():
                        ix = torch.where((assay_id == a) & (target_id == t))[0]
                        if len(ix) < 2:
                            continue
                        yi, yj = labels[ix][:-1], labels[ix][1:]
                        diff = yi - yj
                        keep = diff.abs() > 1e-6
                        if keep.any():
                            sign = diff[keep].sign()
                            score = reg[ix] if self.rank_on_reg else rank[ix]
                            pd = (score[:-1] - score[1:])[keep]
                            terms.append(nn.functional.softplus(self.rank_margin - sign * pd).mean())
                if terms:
                    loss = loss + self.rank_weight * torch.stack(terms).mean()
            if attn_reg is not None:
                loss = loss + self.attn_reg_weight * attn_reg
            loss = loss + (regs.sum() + clss.sum() + ranks.sum()) * 0
        out = {"loss": loss, "logits": reg, "classification_logits": cls,
               "rank_logits": rank}
        if self.return_attention:
            out["attention"] = attn
            out["attn_reg"] = attn_reg
            out["z"] = z  # fusion vector (G18 feature attribution)
        return out
