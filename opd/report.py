"""Complete, paired P0 measurements. No training samples or inferred missing rows."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

from .progress import FAULTS, frozen_model, history, write_json, write_text
from .runner import SPLIT


def validate(row, case, rep, step, fid, weights, split):
    if (row["case"], row["repeat"], row["step"], row["identity"], row["weights"]) != (
            case, rep, step, fid, weights):
        raise ValueError(f"Wrong case, repeat, checkpoint or configuration: {case[:8]}-{rep}")
    if not fid or not weights or (weights == "base") != (step == 0):
        raise ValueError("Invalid model fingerprint")
    if row.get("phase", "p0_eval") != "p0_eval" or row.get("split", split) != split:
        raise ValueError("Cannot use a training sample, script or different split")
    for key in ("submitted", "correct", "component", "kind"):
        if type(row[key]) is not bool:
            raise ValueError("Expected a Boolean score for " + key)
    r = row["recall"]
    if r is not None and not (isinstance(r, (int, float)) and 0 <= r <= 1):
        raise ValueError("Invalid evidence recall")


def read_side(folder, split, *, fid=None, weights=None, step=None):
    records = []
    strict = fid is not None
    for rep in (1, 2):
        for case in SPLIT[split]:
            row = json.loads((folder/f"{case[:8]}-{rep}.json").read_bytes())
            if not records:
                fid = row["identity"] if fid is None else fid
                weights = row["weights"] if weights is None else weights
                step = row["step"] if step is None else step
            validate(row, case, rep, step, fid, weights, split)
            if strict:
                check_formal(row, split)
            records.append(row)
    return records


def check_formal(row, split):
    if (row.get("phase"), row.get("split")) != ("p0_eval", split):
        raise ValueError("Missing P0 evaluation provenance")
    if row["correct"] and not row["submitted"]:
        raise ValueError("Invalid submission cannot count as correct")
    if split != "healthy":
        # All 85 fault cases in this release have reference IDs.
        if row["submitted"] != (row["recall"] is not None):
            raise ValueError("Missing or unexpected evidence recall")
        if row["correct"] != (row["submitted"] and row["component"] and row["kind"]):
            raise ValueError("Inconsistent fault score")


def metrics(records, healthy=False):
    runs = len(records)
    if not runs:
        raise ValueError("Refusing empty evaluation")
    by = {(x["case"], x["repeat"]): x for x in records}
    cases = {x["case"] for x in records}
    if len(by) != runs or runs != 2*len(cases):
        raise ValueError("Missing or duplicate paired observations")
    keys = ["correct", "submitted"] if healthy else ["correct", "component", "kind", "submitted"]
    result = {k: sum(int(r[k]) for r in records) for k in keys}
    result.update(cases=len(cases), runs=runs,
                  by_repeat=[sum(r["correct"] for r in records if r["repeat"] == i) for i in (1, 2)],
                  total_tools=sum(x["tools"] for x in records),
                  disagreement=sum(by[c, 1]["correct"] != by[c, 2]["correct"] for c in cases),
                  no_valid_submission=runs-result["submitted"])
    if healthy:
        result["valid_but_not_healthy"] = result["submitted"]-result["correct"]
    else:
        values = [r["recall"] for r in records if r["submitted"] and r["recall"] is not None]
        result.update(recall_n=len(values), recall_mean=sum(values)/len(values) if values else None,
                      recall_all=sum(values)/runs)
    return result


def paired(base, trained, split):
    healthy = split == "healthy"
    a, b = metrics(base, healthy), metrics(trained, healthy)
    step, weights = trained[0]["step"], trained[0]["weights"]
    if not step or not weights or weights == "base":
        raise ValueError("Missing trained checkpoint")
    rows = []
    for left, right in zip(base, trained, strict=True):
        case, rep = left["case"], left["repeat"]
        group = left.get("split", split)
        if (left["step"] != 0 or left["weights"] != "base" or
                right["step"] != step or right["weights"] != weights or
                left["identity"] != base[0]["identity"] or right["identity"] != left["identity"] or
                (right["case"], right["repeat"], right.get("split", split)) != (case, rep, group)):
            raise ValueError("Mixed checkpoint or case pair")
        item = dict(split=group, case=case[:8], repeat=rep, before=int(left["correct"]),
                    after=int(right["correct"]), change=int(right["correct"])-int(left["correct"]))
        for label, key in [("component", "component"), ("type", "kind"), ("valid", "submitted"),
                           ("tools", "tools"), ("requests", "requests"), ("recall", "recall"),
                           ("end", "termination"), ("raw", "raw")]:
            for side, record in [("before", left), ("after", right)]:
                value = record.get(key)
                item[label+"_"+side] = int(value) if type(value) is bool else value
        rows.append(item)
    counts = ("correct", "submitted") if healthy else ("correct", "component", "kind", "submitted")
    summary = dict(split=split, step=step, cases=a["cases"], runs=a["runs"],
                   before_after={k: [a[k], b[k]] for k in counts},
                   fixed=sum(r["change"] == 1 for r in rows), lost=sum(r["change"] == -1 for r in rows),
                   by_repeat=[list(pair) for pair in zip(a["by_repeat"], b["by_repeat"])])
    for key in ("total_tools", "disagreement", "no_valid_submission", "valid_but_not_healthy",
                "recall_mean", "recall_n", "recall_all"):
        if key in a:
            summary[key] = [a[key], b[key]]
    return summary, rows


def compare(base, trained, split):
    return paired(read_side(base, split, step=0, weights="base"), read_side(trained, split), split)


def csv_text(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def save_pair(out, summary, rows):
    out.mkdir(parents=True, exist_ok=True)
    name = summary["split"]
    write_text(out/f"{name}.csv", "\ufeff"+csv_text(rows))
    write_json(out/f"{name}.json", summary)


def load_eval(work, fid, split, step, weights):
    folder = work/"evaluation"/split/("base-0" if step == 0 else f"trained-{step}")
    return read_side(folder, split, fid=fid, step=step, weights=weights)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--split", choices=[*FAULTS, "healthy"], required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--out", type=Path, help="Write paired CSV and JSON to this report directory")
    args = p.parse_args()
    work = Path(json.loads(Path(args.config).read_bytes())["output"])
    root = work/"evaluation"/args.split
    if (work/"run.json").is_file():
        fid = json.loads((work/"run.json").read_bytes())["identity"]
        entries = history(work, fid)
        if not 1 <= args.step <= len(entries):
            raise ValueError("Missing committed checkpoint")
        if args.split == "test" and args.step != frozen_model(work, fid)["step"]:
            raise ValueError("TEST report requires final model")
        summary, rows = paired(load_eval(work, fid, args.split, 0, "base"),
                               load_eval(work, fid, args.split, args.step, entries[args.step-1]["sha256"]),
                               args.split)
    else:
        # Also allow a detached pair of pre-existing reports to be audited.
        summary, rows = compare(root/"base-0", root/f"trained-{args.step}", args.split)
    if summary["step"] != args.step:
        raise ValueError("Wrong checkpoint step")
    data = json.dumps(summary, indent=2)+"\n"
    if args.out:
        save_pair(args.out, summary, rows)
        print(data, end="")
    else:
        print(data, end="", file=sys.stderr)
        sys.stdout.write(csv_text(rows))


if __name__ == "__main__":
    cli()
