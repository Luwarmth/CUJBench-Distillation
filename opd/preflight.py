"""One scripted, local-only TRAIN plumbing test. Does not call an LLM."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from .check import check
from .runner import run_case, SPLIT
from .sample import make_callback


def verify_scores(tokenizer, folder):
    """Verify the real turn boundaries using random miniature CPU scorers only."""
    import torch
    from .core import Turn, annotate, score, update
    from .models import Tiny, snapshot, trainable
    from .monitor import signals
    from .sample import render, segments, parse
    torch.set_num_threads(1)
    student=Tiny(seed=42, width=8, vocab=len(tokenizer))
    teacher=Tiny(seed=11, width=8, vocab=len(tokenizer))
    initial=snapshot(student)
    turns=[]
    for i,action in enumerate(json.loads((folder/"fixture.json").read_bytes()),1):
        request=json.loads((folder/f"upstream_request_{i:02d}.json").read_bytes())
        prefix=render(tokenizer,request)
        if len(prefix)!=action["prefix_length"]:
            raise RuntimeError("Rendered prefix changed between generation and replay")
        response=action["action"]
        with torch.no_grad():
            # Independent reference uses all target logits at once on this small fixture.
            x=torch.tensor([prefix+response])
            h=student.model(x).last_hidden_state[0,len(prefix)-1:-1]
            direct=student.head(h).float().log_softmax(-1)[range(len(response)),response]
            opening, = tokenizer.encode("<tool_call>", add_special_tokens=False)
            message = parse(tokenizer.decode(response, skip_special_tokens=False), request["tools"])
            turn=Turn(prefix,response,direct.tolist(),0,"synthetic",
                      segments=segments(response, message, opening, []))
            torch.testing.assert_close(score(student,turn,4),direct,atol=1e-5,rtol=0)
            turns.append(turn)
    annotate(teacher,turns,0,262144,4)
    parts = signals(turns)["sections"]
    if not parts["tool"]["tokens"] or not parts["submit"]["tokens"]:
        raise RuntimeError("Missing XML action categories")
    optimizer=torch.optim.AdamW(trainable(student).values(),lr=1e-3,weight_decay=0)
    info=update(student,optimizer,turns,0,262144,4,1e-5)
    if info["target_tokens"]!=sum(len(t.response) for t in turns) or all(
            torch.equal(v,initial[k]) for k,v in snapshot(student).items()):
        raise RuntimeError("Wrong training mask or no change in synthetic CPU check")
    print("Scripted CPU score/update check only:", json.dumps(info))


def validate(cfg, parent):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["student"],local_files_only=True)
    actions = ["get_cuj_report","get_network_requests","submit_root_cause"]
    observed = []

    def stub(req, budget):
        name = actions[len(observed)]
        if observed and not any(m["role"]=="tool" for m in req["messages"]):
            raise RuntimeError("Tool receipt lost")
        fn = next(t["function"] for t in req["tools"] if t["function"]["name"].endswith("__"+name))
        values={}
        if len(observed)==2:
            props=fn["parameters"]["properties"]
            values=dict(component=props["component"]["enum"][0],layer="frontend",
                        type=props["type"]["enum"][0],evidence_ids=[],
                        explanation="Synthetic plumbing test only.")
        xml="<tool_call><function="+fn["name"]+">"+ "".join(
            "<parameter="+k+">"+str(v)+"</parameter>" for k,v in values.items())+"</function></tool_call>"
        def scripted(model, prefix, maximum, eos, training):
            y=tok.encode(xml,add_special_tokens=False)
            if y[-1]!=eos[-1] or len(y)>maximum or training or model is not None:
                raise RuntimeError("Synthetic fixture would not stop at tool boundary")
            observed.append(dict(name=name,prefix_length=len(prefix),action=y))
            return y,[]
        callback=make_callback(None,tok,SPLIT["train"][0],0,cfg.get("context_limit",262144),
                               False,[],generator=scripted)
        return callback(req,budget)

    parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(dir=parent,prefix="synthetic_"))/"case"
    result=run_case(cfg,SPLIT["train"][0],out,stub,synthetic=True)
    folder=out/result["directory"]
    if json.loads((folder/"run_metrics.json").read_bytes())["phase"] != "synthetic_check":
        raise RuntimeError("Synthetic check mislabeled")
    calls=[json.loads(line) for line in (folder/"tool_trace.jsonl").read_text().splitlines()]
    if not result["submitted"] or result["requests"]!=3 or [x["name"] for x in observed]!=actions or len(calls)!=3 or any(
            row.get("error_type") for row in calls):
        raise RuntimeError(f"Scripted check failed. Inspect {folder}")
    (folder/"fixture.json").write_text(json.dumps(observed))
    print(f"Synthetic P0 check passed, two reads and a valid submission. Exclude from evaluation: {folder}")
    return tok,folder


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--numerical",action="store_true",help="Also verify prefix and action masks with CPU fixtures")
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_bytes())
    report=check(cfg,data_only=True)
    if not report["ok"]:
        raise SystemExit(report["errors"][:5])
    tok,folder=validate(cfg,Path(cfg["output"])/"checks")
    if args.numerical:
        verify_scores(tok,folder)
