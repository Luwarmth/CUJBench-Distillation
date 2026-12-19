"""Isolated GPU scoring probe, using a fixed synthetic TRAIN example, never a service."""
import argparse
import json
import os
from pathlib import Path
import torch
from .check import check
from .core import Turn, score
from .models import load
from .sample import render
from .pipeline import tokenizer
from .hardware import inspect_gpus


@torch.no_grad()
def probe(model, x, y, chunk, tol):
    model.eval()
    def estimate(prefix, suffix, rows):
        t = Turn(prefix,suffix,[0.] * len(suffix),0,"probe")
        return score(model,t,rows).cpu()
    full=estimate(x,y,chunk)
    repeated=estimate(x,y,chunk)
    single=estimate(x,y,1)
    earlier=estimate(x,y[:2],1)
    # Independent end-of-prefix forward, one vocabulary vector only.
    ids=torch.tensor([x],device=model.get_input_embeddings().weight.device)
    logits=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits
    direct=logits[0,-1].float().log_softmax(-1)[y[0]].cpu()
    errors=[(full-repeated).abs().max(),(full-single).abs().max(),
            (earlier-full[:2]).abs().max(),(direct-full[0]).abs()]
    if not torch.isfinite(full).all() or not torch.isfinite(torch.stack(errors)).all() or max(errors)>tol:
        raise RuntimeError(f"Scoring failed: {errors}")
    return {"prefix":len(x),"target":len(y),"repeat_chunk_prefix_direct":[float(a) for a in errors]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--role",choices=["teacher","student"],required=True)
    p.add_argument("--length",type=int,required=True)
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if "tiny" in cfg or not os.getenv("CUDA_VISIBLE_DEVICES","").strip() or not torch.cuda.is_available():
        p.error("Explicitly assigned CUDA devices required")
    if not 1<=cfg["chunk"]<=128 or not 16<=args.length<=min(cfg["context_limit"]-256,65536):
        p.error("Invalid block size or length")
    result=check(cfg)
    if not result["ok"]:
        raise SystemExit(result["errors"][:8])
    inspect_gpus(cfg)
    tok=tokenizer(cfg)
    files=list((Path(cfg["output"])/"checks").glob("synthetic_*/case/*/fixture.json"))
    if not files:
        p.error("Run opd.preflight first")
    fixture=max(files,key=lambda f:f.stat().st_mtime_ns)
    sample=json.loads(fixture.read_bytes())[1]
    original=render(tok,json.loads((fixture.parent/"upstream_request_02.json").read_bytes()))
    if len(original)!=sample["prefix_length"]:
        p.error("Scripted request could not be reproduced")
    x=(original*(1+args.length//len(original)))[:args.length]
    y=sample["action"]
    model=load(cfg,teacher=args.role=="teacher")
    receipt=probe(model,x,y,cfg["chunk"],cfg["replay_tolerance"])
    if args.length>=4096:
        receipt["unaltered_tool_history"]=probe(model,original,y,cfg["chunk"],cfg["replay_tolerance"])
    receipt["peak_mib"]=[round(torch.cuda.max_memory_allocated(i)/2**20) for i in range(torch.cuda.device_count())]
    print(json.dumps(receipt))
