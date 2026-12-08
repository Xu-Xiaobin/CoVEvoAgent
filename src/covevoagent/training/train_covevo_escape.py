#!/usr/bin/env python
"""G19 Stage B: v4-escape antibody-aware interaction ranking model (v3 + antibody encoder + cross-attention)."""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np
import torch
from transformers import EarlyStoppingCallback

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT)
from covevoagent.models import dms_sft as base
from covevoagent.models.covevo_escape import CoVEvoEscapeEncoder, CoVEvoEscapeCollator, CoVEvoEscapeDataset
from covevoagent.models.model import get_trainable_ratio, load_mlm_model, load_tokenizer, maybe_load_adapter, save_adapter
from covevoagent.models.train_utils import deep_update, parse_kv_overrides, save_json, set_global_seed
from covevoagent.training.train_dms_sft_v2 import build_training_arguments, build_trainer_compat, MetricAliasCallback
from covevoagent.config_loader import load_config

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",required=True); p.add_argument("--override",nargs="*",default=None)
    a=p.parse_args(); cfg=deep_update(load_config(a.config),parse_kv_overrides(a.override))
    set_global_seed(int(cfg["experiment"].get("seed",42))); out=cfg["experiment"]["output_dir"]; os.makedirs(out,exist_ok=True)
    tok=load_tokenizer(cfg["model"]["model_name_or_path"])
    raw=base._read_split_files_or_single_table(cfg)
    epitope_tsv = cfg.get("v3", {}).get("epitope_tsv")
    if epitope_tsv:
        _edist = {}
        with open(epitope_tsv) as _fh:
            next(_fh)
            for _line in _fh:
                _sp, _, _d = _line.split("\t")
                _edist[int(_sp)] = float(_d)
        for _s, _rows in raw.items():
            for _r in _rows:
                try:
                    _r["epitope_distance"] = _edist.get(int(float(_r["position"])), "")
                except (TypeError, ValueError):
                    _r["epitope_distance"] = ""

    rows={}
    for s,x in raw.items(): rows[s]=base._prepare_rows_for_split(x,s,cfg)[0]
    assays=base.build_assay_vocab(rows["train"]); stats=base.compute_label_stats(rows["train"],assays)
    rows,_=base.attach_assay_ids_and_labels(rows,assays,stats,True)
    targets={x:i for i,x in enumerate(sorted({r["target"] for r in rows["train"]}))}
    source_maps={
        split:{(x.get("variant_id"),x.get("assay_name")):x for x in split_rows}
        for split,split_rows in raw.items()
    }
    q=float(cfg["covevo"].get("top_quantile",.1)); thresholds={}
    for assay in assays:
        for target in targets:
            vals=[r["score_raw"] for r in rows["train"] if r["assay_name"]==assay and r["target"]==target]
            thresholds[(assay,target)]=float(np.quantile(vals,1-q)) if vals else float("inf")
    cols=cfg["covevo"]["feature_columns"]; fstats={}
    for c in cols:
        vals=[]
        for r in raw["train"]:
            try: vals.append(float(r.get(c,"")))
            except: pass
        fstats[c]=(float(np.mean(vals)),max(float(np.std(vals)),1e-8)) if vals else (0.,1.)
    for split in rows:
        source_map=source_maps[split]
        for r in rows[split]:
            source=source_map[(r["variant_id"],r["assay_name"])]
            r["wt_sequence"]=base.normalize_sequence(source[cfg["dms"]["wt_sequence_column"]])
            r["local_position_0based"]=int(r["position"])-int(cfg["data"]["rbd_start_1based"])
            r["target_id"]=targets[r["target"]]; r["top_label"]=float(r["score_raw"]>=thresholds[(r["assay_name"],r["target"])])
            for c in cols: r[c]=source.get(c,"")
    ab_seq = None
    ab_map = None
    ab_fasta = cfg.get("dms", {}).get("ab_fasta")
    if ab_fasta:
        _seqs = {}  # antibody -> heavy+light
        _cur = None
        for _ln in open(ab_fasta):
            _ln = _ln.strip()
            if not _ln:
                continue
            if _ln.startswith(">"):
                _cur = _ln[1:].rsplit("_", 1)[0]
                _seqs.setdefault(_cur, [])
            elif _cur is not None:
                _seqs[_cur].append(_ln)
        _conc = {k: "".join(v) for k, v in _seqs.items()}
        if len(_conc) == 1:
            ab_seq = list(_conc.values())[0]  # single antibody (Stage B/C)
            print(f"single antibody Fv: {len(ab_seq)} aa")
        else:
            # multi-antibody (Stage D): map assay_name -> Fv
            ab_map = {f"escape_{k}": v for k, v in _conc.items()}
            ab_map["LY_CoV1404_escape"] = _conc.get("bebtelovimab", "")
            print(f"multi-antibody map: {list(ab_map)}")
    ds={s:CoVEvoEscapeDataset(x,tok,int(cfg["dms"]["max_length"]),cols,fstats,ab_sequence=ab_seq,ab_map=ab_map) for s,x in rows.items()}
    bb=maybe_load_adapter(load_mlm_model(cfg["model"]["model_name_or_path"]),cfg["lora"]["init_adapter_path"],True)
    model=CoVEvoEscapeEncoder(bb,len(assays),len(targets),len(cols)*2,cfg["covevo"])
    args,metric=build_training_arguments(cfg,"valid" in ds,int(cfg["experiment"].get("seed",42)))
    # top_label is an auxiliary focal-loss target, not the primary label used
    # by Trainer.compute_metrics.
    args.label_names=["labels"]
    callbacks=[MetricAliasCallback(metric),EarlyStoppingCallback(early_stopping_patience=int(cfg["validation"]["early_stopping_patience"]))]
    trainer=build_trainer_compat(model,args,ds["train"],ds.get("valid"),tok,CoVEvoEscapeCollator(tok),callbacks)
    resume = cfg.get("training", {}).get("resume_from_checkpoint")
    result = trainer.train(resume_from_checkpoint=resume) if resume else trainer.train()
    if trainer.is_world_process_zero():
        trainer.save_model(out); save_adapter(trainer.model.backbone_model,os.path.join(out,"best_adapter"))
        torch.save({"heads":trainer.model.heads.state_dict(),"assay_embedding":trainer.model.assay_embedding.state_dict(),
                    "target_embedding":trainer.model.target_embedding.state_dict(),"assays":assays,"targets":targets,
                    "feature_columns":cols,"feature_stats":fstats,"thresholds":{f"{k[0]}|{k[1]}":v for k,v in thresholds.items()}},
                   os.path.join(out,"covevo_head.pt"))
        save_json({"train_loss":result.training_loss,"global_step":trainer.state.global_step,
                   "best_checkpoint":trainer.state.best_model_checkpoint,"trainable":get_trainable_ratio(model),
                   "split_sizes":{k:len(v) for k,v in ds.items()},"feature_stats":fstats,
                   "top_thresholds":{f"{k[0]}|{k[1]}":v for k,v in thresholds.items()}},
                  os.path.join(out,"train_report_covevo_escape.json"))
if __name__=="__main__": main()
