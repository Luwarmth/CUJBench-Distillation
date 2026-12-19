"""One process. Retain both models on separate cards or reload each stage."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time
import torch

from .assets import digest, META
from .check import check
from .core import Turn, annotate, score, update
from .models import load, snapshot, restore, trainable
from .runner import ROOT, SPLIT, run_case
from .sample import make_callback
from .hardware import inspect_gpus


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    os.replace(tmp,path)


def identity(cfg):
    bind = {k:v for k,v in cfg.items() if k!="output"}
    sources = [*ROOT.glob("opd/*.py"),*ROOT.glob("p0/*.py"),*META.glob("*.json")]
    bind["sources"] = {str(p.relative_to(ROOT)): digest(p) for p in sorted(sources)}
    if not cfg.get("tiny"):
        for name in ("student","teacher"):
            root=Path(cfg[name])
            bind[name+"_identity"]={k:digest(root/k) for k in
                ("config.json","model.safetensors.index.json","tokenizer.json","tokenizer_config.json","chat_template.jinja")}
    return hashlib.sha256(json.dumps(bind,sort_keys=True).encode()).hexdigest()


def free(cfg):
    gc.collect()
    if not cfg.get("tiny"):
        torch.cuda.empty_cache()


def student_for(cfg, previous):
    torch.manual_seed(cfg["seed"])
    model=load(cfg)
    if previous:
        restore(model,previous["adapter"])
    return model


def checkpoint(work, fingerprint):
    current=work/"CURRENT.json"
    if not current.is_file():
        return None
    marker=json.loads(current.read_bytes())
    name=marker["file"]
    if Path(name).name!=name or not name.endswith(".pt"):
        raise ValueError("Bad checkpoint name")
    p=work/name
    if digest(p)!=marker["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    state=torch.load(p,map_location="cpu",weights_only=True)
    if state["identity"]!=fingerprint or state["cases"]!=SPLIT["train"][:len(state["cases"])]:
        raise ValueError("Config, source, weights or train order changed")
    return state


def tiny_rollout(student,case,version):
    # Two decisions. Tool output is context only; never a response target.
    prefix=[1,3,4,7]
    turns=[]
    with torch.no_grad():
        for size in (4,3):
            y,old=[],[]
            for _ in range(size):
                ids=torch.tensor([prefix+y])
                lp=student.head(student.model(ids).last_hidden_state[0,-1]).log_softmax(-1)
                token=torch.multinomial(lp.exp(),1).item()
                y.append(token)
                old.append(lp[token].item())
            turns.append(Turn(prefix[:],y,old,version,case))
            prefix=prefix+y+[33,34,35]
    return turns


def tokenizer(cfg):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cfg["student"],local_files_only=True)


def run_batch(cfg, previous, cases, folder, fingerprint, resident=None):
    start=time.monotonic()
    done=previous["cases"] if previous else []
    version=previous["step"] if previous else 0
    if not cases or cases!=SPLIT["train"][len(done):len(done)+len(cases)]:
        raise ValueError("Not the next TRAIN group")
    if resident is not None:
        if "student" not in resident:
            resident["student"]=student_for(cfg,previous)
        model=resident["student"].eval()
        if previous is not None:
            for k,p in trainable(model).items():
                if not torch.equal(p.detach().cpu(),previous["adapter"][k]):
                    raise ValueError("Resident student does not match last committed step")
    else:
        model=student_for(cfg,previous).eval()
    torch.manual_seed(cfg["seed"]+version+1)
    random.seed(cfg["seed"]+version+1)
    turns=[]
    tiny=cfg.get("tiny",False)
    tok=None if tiny else tokenizer(cfg)
    for case in cases:
        if tiny:
            turns.extend(tiny_rollout(model,case,version))
        else:
            begin=len(turns)
            callback=make_callback(model,tok,case,version,cfg["context_limit"],True,turns)
            row=run_case(cfg,case,folder/case[:8],callback,training=True)
            if len(turns)-begin!=row["requests"]:
                raise ValueError("Incomplete on-policy capture")
            del callback
    del model,tok
    free(cfg)
    sampled=time.monotonic()
    if resident is not None:
        if "teacher" not in resident:
            resident["teacher"]=load(cfg,teacher=True)
        teacher=resident["teacher"]
    else:
        teacher=load(cfg,teacher=True)
    annotate(teacher,turns,version,cfg["context_limit"],cfg["chunk"])
    del teacher
    free(cfg)
    scored=time.monotonic()
    write_json(folder/"sampled.json", [asdict(t) for t in turns])
    model=resident["student"] if resident is not None else student_for(cfg,previous)
    before=snapshot(model)
    optimizer=torch.optim.AdamW(trainable(model).values(),lr=cfg["learning_rate"],weight_decay=0)
    if previous:
        optimizer.load_state_dict(previous["optimizer"])
    stats=update(model,optimizer,turns,version,cfg["context_limit"],cfg["chunk"],cfg["replay_tolerance"])
    optimizer.zero_grad(set_to_none=True)
    after=snapshot(model)
    if not any(not torch.equal(v,before[k]) for k,v in after.items()):
        raise ValueError("No adapter change")
    state=dict(step=version+1, cases=done+cases, adapter=after, identity=fingerprint,
               optimizer=optimizer.state_dict(),stats=stats)
    stats.update(cases=cases, processed=len(done+cases), sample_seconds=sampled-start,
                 teacher_seconds=scored-sampled, update_seconds=time.monotonic()-scored,
                 longest_prefix=max(len(t.prefix) for t in turns),
                 source_step=version, resident=resident is not None)
    if not tiny:
        stats["peak_mib"]=[round(torch.cuda.max_memory_allocated(i)/2**20) for i in range(torch.cuda.device_count())]
    part=folder/"checkpoint.part"
    torch.save(state,part)
    del state,optimizer,model
    free(cfg)
    restored=torch.load(part,map_location="cpu",weights_only=True)
    if any(not torch.equal(v,restored["adapter"][k]) for k,v in after.items()):
        raise ValueError("Checkpoint roundtrip failure")
    # Complete the commit only after the checkpoint survives reload.
    work=folder.parent
    dest=work/(folder.name+".pt")
    os.replace(part,dest)
    stats["wall_seconds"]=time.monotonic()-start
    write_json(folder/"stats.json",stats)
    write_json(work/"CURRENT.json",dict(file=dest.name,sha256=digest(dest),step=version+1))
    print(json.dumps(stats),flush=True)
    return restored


def train(cfg, until):
    work=Path(cfg["output"])
    work.mkdir(exist_ok=True,parents=True)
    fingerprint=identity(cfg)
    previous=checkpoint(work,fingerprint)
    k=len(previous["cases"]) if previous else 0
    if not 0<=k<=until<=len(SPLIT["train"]) or cfg["batch"]<=0:
        raise ValueError("Invalid target count")
    resident={} if cfg.get("profile")=="5090x8" else None
    while k<until:
        if not cfg.get("tiny"):
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
        batch=SPLIT["train"][k:min(k+cfg["batch"],until)]
        folder=Path(tempfile.mkdtemp(dir=work,prefix=f"train_{k:03}_"))
        previous=run_batch(cfg,previous,batch,folder,fingerprint,resident)
        k+=len(batch)
    return previous


def evaluate(cfg, split, variant, frozen):
    if split=="test" and not frozen:
        raise ValueError("Run TEST only with --frozen after freezing settings")
    work=Path(cfg["output"])
    fid=identity(cfg)
    state=checkpoint(work,fid) if variant=="trained" else None
    if variant=="trained" and state is None:
        raise ValueError("Missing trained checkpoint")
    step=state["step"] if state else 0
    checkpoint_hash=digest(work/json.loads((work/"CURRENT.json").read_text())["file"]) if state else "base"
    model=student_for(cfg,state).eval()
    tok=tokenizer(cfg)
    root=work/"evaluation"/split/f"{variant}-{step}"
    root.mkdir(parents=True,exist_ok=True)
    for rep in (1,2):
        for case in SPLIT[split]:
            key=f"{case[:8]}-{rep}"
            marker=root/(key+".json")
            if marker.exists():
                row=json.loads(marker.read_bytes())
                if (row["identity"],row["case"],row["repeat"],row["weights"])!=(fid,case,rep,checkpoint_hash):
                    raise ValueError("Different run already in this output directory")
                continue
            folder=Path(tempfile.mkdtemp(dir=root,prefix=key+"-"))/"trial"
            row=run_case(cfg,case,folder,make_callback(model,tok,case,step,cfg["context_limit"],False,[]))
            row.update(identity=fid, weights=checkpoint_hash, repeat=rep,step=step, raw=str(folder.relative_to(root)/row["directory"]))
            write_json(marker,row)
    print("Evaluation",root)


def smoke(work):
    cfg=dict(tiny=True,seed=123,batch=2,learning_rate=.003,chunk=2,replay_tolerance=1e-5,
             context_limit=128,output=str(work))
    s=train(cfg,2)
    new=train(cfg,4)
    if new["step"]!=2 or s["step"]!=1 or new["cases"]!=SPLIT["train"][:4]:
        raise ValueError("Restore or version did not advance")
    print("CPU smoke passed. Random fixtures only.")


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["smoke","train","evaluate"])
    parser.add_argument("--config")
    parser.add_argument("--until",type=int)
    parser.add_argument("--split",choices=["dev","healthy","test"],default="dev")
    parser.add_argument("--variant",choices=["base","trained"],default="base")
    parser.add_argument("--frozen",action="store_true")
    args=parser.parse_args()
    if args.action=="smoke":
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            smoke(Path(d))
    else:
        if not args.config:
            parser.error("Pass --config")
        cfg=json.loads(Path(args.config).read_bytes())
        if "tiny" in cfg or not os.getenv("CUDA_VISIBLE_DEVICES","").strip() or not torch.cuda.is_available():
            parser.error("Real run requires explicitly assigned CUDA_VISIBLE_DEVICES")
        if not 1 <= cfg["chunk"] <= 128 or not 0 < cfg["learning_rate"] <= 0.01 or cfg["batch"]<1:
            parser.error("Invalid chunk, batch or learning rate")
        report=check(cfg)
        if not report["ok"]:
            raise SystemExit(str(report["errors"][:8]))
        hardware=inspect_gpus(cfg)
        # Single writer for counters and the authoritative resume pointer.
        import fcntl
        work=Path(cfg["output"])
        work.mkdir(exist_ok=True,parents=True)
        with (work/".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run_id=identity(cfg)
            frozen_path=work/"run.json"
            if frozen_path.exists():
                if json.loads(frozen_path.read_bytes())["identity"]!=run_id:
                    raise ValueError("Different configuration or code: choose a fresh output directory")
            else:
                write_json(frozen_path,dict(identity=run_id,configuration=cfg,hardware=hardware))
            if args.action=="train":
                if not args.until:parser.error("Pass --until N (total TRAIN cases)")
                train(cfg,args.until)
            else:
                evaluate(cfg,args.split,args.variant,args.frozen)
