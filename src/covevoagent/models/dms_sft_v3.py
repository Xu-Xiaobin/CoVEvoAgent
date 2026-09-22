"""Paired WT/mutant DMS model with local representations and auxiliary losses."""
from collections import defaultdict
from typing import Dict, List, Optional

import torch
from torch import nn
from torch.utils.data import Dataset


class PairedDmsDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length, feature_columns, feature_stats=None):
        self.rows, self.feature_columns = rows, feature_columns
        self.wt = tokenizer([r["wt_sequence"] for r in rows], truncation=True, max_length=max_length)
        self.mut = tokenizer([r["sequence"] for r in rows], truncation=True, max_length=max_length)
        self.feature_stats = feature_stats or {}

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        vals = []
        masks = []
        for c in self.feature_columns:
            try: v, m = float(r.get(c, "")), 1.0
            except (TypeError, ValueError): v, m = 0.0, 0.0
            mean, std = self.feature_stats.get(c, (0.0, 1.0))
            vals.append((v-mean)/std if m else 0.0); masks.append(m)
        return {
            "wt_input_ids": self.wt["input_ids"][i], "wt_attention_mask": self.wt["attention_mask"][i],
            "mut_input_ids": self.mut["input_ids"][i], "mut_attention_mask": self.mut["attention_mask"][i],
            "mutation_token_idx": int(r["local_position_0based"])+1,
            "external_features": vals+masks, "labels": float(r["label"]),
            "assay_id": int(r["assay_id"]),
            "target_id": int(r["target_id"]), "top_label": float(r["top_label"]),
        }


class PairedDmsCollator:
    def __init__(self, tokenizer): self.tokenizer = tokenizer
    def __call__(self, xs):
        def pad(prefix):
            return self.tokenizer.pad(
                [{"input_ids": x[f"{prefix}_input_ids"], "attention_mask": x[f"{prefix}_attention_mask"]} for x in xs],
                return_tensors="pt",
            )
        wt, mut = pad("wt"), pad("mut")
        out = {f"wt_{k}": v for k,v in wt.items()} | {f"mut_{k}": v for k,v in mut.items()}
        for k, dtype in (("mutation_token_idx",torch.long),("assay_id",torch.long),("target_id",torch.long)):
            out[k] = torch.tensor([x[k] for x in xs], dtype=dtype)
        for k in ("labels","top_label"):
            out[k] = torch.tensor([x[k] for x in xs], dtype=torch.float32)
        out["external_features"] = torch.tensor([x["external_features"] for x in xs], dtype=torch.float32)
        return out


class AssaySpecificMultiTaskHead(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.reg, self.cls, self.rank = nn.Linear(hidden,1), nn.Linear(hidden,1), nn.Linear(hidden,1)
    def forward(self, x):
        h=self.shared(x)
        return self.reg(h).squeeze(-1), self.cls(h).squeeze(-1), self.rank(h).squeeze(-1)


class MutationEffectEncoder(nn.Module):
    supports_gradient_checkpointing = True
    def __init__(self, backbone, num_assays, num_targets, feature_dim, cfg):
        super().__init__()
        self.backbone_model, self.config = backbone, backbone.config
        h = int(backbone.config.hidden_size)
        self.window = int(cfg.get("local_window", 8))
        ae, te = int(cfg.get("assay_embedding_dim",16)), int(cfg.get("target_embedding_dim",16))
        self.assay_embedding, self.target_embedding = nn.Embedding(num_assays,ae), nn.Embedding(num_targets,te)
        # mut global, global delta, wt/mut/position delta, wt/mut/local delta
        dim = h*8 + feature_dim + ae + te
        self.heads = nn.ModuleList([
            AssaySpecificMultiTaskHead(dim, int(cfg.get("fusion_hidden_dim",512)), float(cfg.get("head_dropout",.1)))
            for _ in range(num_assays)
        ])
        self.reg_weight=float(cfg.get("regression_weight",1)); self.focal_weight=float(cfg.get("focal_weight",0))
        self.rank_weight=float(cfg.get("ranking_weight",0)); self.gamma=float(cfg.get("focal_gamma",2))
        self.rank_margin=float(cfg.get("ranking_margin",.1))
        self.rank_on_reg=bool(cfg.get("rank_on_reg", False))

    @property
    def is_gradient_checkpointing(self): return bool(getattr(self.backbone_model,"is_gradient_checkpointing",False))
    def gradient_checkpointing_enable(self, **kw): self.backbone_model.gradient_checkpointing_enable(**kw)
    def _encode(self, ids, mask):
        return self.backbone_model(input_ids=ids,attention_mask=mask,output_hidden_states=True,return_dict=True).hidden_states[-1]
    def _local(self,h,pos):
        return torch.stack([h[i,max(1,p-self.window):min(h.size(1)-1,p+self.window+1)].mean(0) for i,p in enumerate(pos)])
    def forward(self, wt_input_ids, mut_input_ids, wt_attention_mask=None, mut_attention_mask=None,
                mutation_token_idx=None, external_features=None, assay_id=None, target_id=None,
                labels=None, top_label=None, **kw):
        hw, hm = self._encode(wt_input_ids,wt_attention_mask), self._encode(mut_input_ids,mut_attention_mask)
        b=torch.arange(hw.size(0),device=hw.device); pw,pm=hw[b,mutation_token_idx],hm[b,mutation_token_idx]
        lw,lm=self._local(hw,mutation_token_idx),self._local(hm,mutation_token_idx)
        z=torch.cat([hm[:,0],hm[:,0]-hw[:,0],pw,pm,pm-pw,lw,lm,lm-lw,
                     external_features,self.target_embedding(target_id),self.assay_embedding(assay_id)],-1)
        all_out=[head(z) for head in self.heads]
        regs=torch.stack([x[0] for x in all_out],1); clss=torch.stack([x[1] for x in all_out],1); ranks=torch.stack([x[2] for x in all_out],1)
        reg=regs.gather(1,assay_id[:,None]).squeeze(1); cls=clss.gather(1,assay_id[:,None]).squeeze(1)
        rank=ranks.gather(1,assay_id[:,None]).squeeze(1)
        loss=None
        if labels is not None:
            loss=self.reg_weight*nn.functional.huber_loss(reg,labels)
            if self.focal_weight and top_label is not None:
                bce=nn.functional.binary_cross_entropy_with_logits(cls,top_label,reduction="none")
                pt=torch.where(top_label>0,torch.sigmoid(cls),1-torch.sigmoid(cls))
                loss=loss+self.focal_weight*((1-pt)**self.gamma*bce).mean()
            if self.rank_weight:
                # Stage A' (G19): ranking on the EVALUATED output (reg) instead of a
                # separate rank head — makes the ranking signal shape the scored output.
                rank_on_reg = self.rank_on_reg
                terms=[]
                for a in assay_id.unique():
                    for t in target_id.unique():
                        ix=torch.where((assay_id==a)&(target_id==t))[0]
                        if len(ix)<2: continue
                        yi,yj=labels[ix][:-1],labels[ix][1:]; diff=yi-yj; keep=diff.abs()>1e-6
                        if keep.any():
                            sign=diff[keep].sign()
                            score = reg[ix] if rank_on_reg else rank[ix]
                            pd=(score[:-1]-score[1:])[keep]
                            terms.append(nn.functional.softplus(self.rank_margin-sign*pd).mean())
                if terms: loss=loss+self.rank_weight*torch.stack(terms).mean()
            loss=loss+(regs.sum()+clss.sum()+ranks.sum())*0
        return {"loss":loss,"logits":reg,"classification_logits":cls,"rank_logits":rank}
