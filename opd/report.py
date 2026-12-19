"""Refuse to mix partial runs, changed protocols or differing scenario sets."""
import csv
import json
import argparse
import io
import sys
from pathlib import Path
from .runner import SPLIT


def compare(base, trained, split):
    counts = {k:[0,0] for k in ("correct","component","kind","submitted")}
    rows=[]
    identity,step,weights=None,None,None
    for rep in (1,2):
        for case in SPLIT[split]:
            name=f"{case[:8]}-{rep}.json"
            a,b=(json.loads((p/name).read_bytes()) for p in (base,trained))
            if identity is None:
                identity,step,weights=a["identity"],b["step"],b["weights"]
            if a["weights"]!="base" or not weights or weights=="base" or b["weights"]!=weights:
                raise ValueError("Mixed checkpoint: "+name)
            if not step or a["step"]!=0 or b["step"]!=step or any(
                (x["case"],x["identity"],x["repeat"])!=(case,identity,rep) for x in (a,b)):
                raise ValueError("Invalid pair: "+name)
            for k in counts:
                counts[k][0]+=int(a[k])
                counts[k][1]+=int(b[k])
            rows.append(dict(case=case[:8],repeat=rep,before=int(a["correct"]),after=int(b["correct"]),
                             change=int(b["correct"])-int(a["correct"]),
                             component_before=int(a["component"]),component_after=int(b["component"]),
                             type_before=int(a["kind"]),type_after=int(b["kind"]),
                             valid_before=int(a["submitted"]),valid_after=int(b["submitted"]),
                             tools_before=a["tools"],tools_after=b["tools"],
                             requests_before=a["requests"],requests_after=b["requests"],
                             recall_before=a["recall"],recall_after=b["recall"],
                             end_before=a.get("termination"),end_after=b.get("termination"),
                             raw_before=a["raw"],raw_after=b["raw"]))
    if split=="healthy":
        counts={k:counts[k] for k in ["correct","submitted"]}
    summary=dict(split=split,step=step,cases=len(SPLIT[split]),runs=len(rows),before_after=counts,
                 total_tools=[sum(x["tools_"+k] for x in rows) for k in ("before","after")],
                 disagreement=[sum(x[k]!=y[k] for x,y in zip(rows,rows[len(rows)//2:]))
                               for k in ("before","after")],
                 no_valid_submission=[len(rows)-n for n in counts["submitted"]],
                 fixed=sum(r["change"]==1 for r in rows),lost=sum(r["change"]==-1 for r in rows),
                 by_repeat=[[sum(r[k] for r in rows if r["repeat"]==i) for k in ("before","after")]
                           for i in (1,2)])
    if split=="healthy":
        summary["valid_but_not_healthy"]=[v-c for v,c in zip(counts["submitted"],counts["correct"])]
    return summary,rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--split",choices=["dev","test","healthy"],required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--out",type=Path,help="Write paired CSV and JSON to this report directory")
    a=p.parse_args()
    root=Path(json.loads(Path(a.config).read_bytes())["output"])/"evaluation"/a.split
    summary,rows=compare(root/"base-0",root/f"trained-{a.step}",a.split)
    if summary["step"] != a.step:
        raise ValueError("Wrong checkpoint step")
    output=io.StringIO(newline="")
    writer=csv.DictWriter(output,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data=json.dumps(summary,indent=2)+"\n"
    if a.out:
        a.out.mkdir(parents=True,exist_ok=True)
        (a.out/f"{a.split}.csv").write_text(output.getvalue(),encoding="utf-8-sig",newline="")
        (a.out/f"{a.split}.json").write_text(data,encoding="utf-8")
        print(data,end="")
    else:
        print(data,end="",file=sys.stderr)
        sys.stdout.write(output.getvalue())
