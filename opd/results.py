"""Build reports from the committed chain and validated, complete P0 pairs only."""
import argparse
import json
import os
from pathlib import Path

from .dashboard import render
from .progress import (FAULTS, MILESTONES, MONITOR, SCHEDULE, frozen_model, history, verified_stats,
                       write_json, write_text)
from .report import csv_text, load_eval, metrics, paired, save_pair


def training_row(row):
    values = {k: v for k, v in row.items() if k not in ("sections", "cases", "peak_mib")}
    for part, data in row["sections"].items():
        values.update({part+"_"+k: v for k, v in data.items()})
    values["peak_mib"] = " ".join(map(str, row.get("peak_mib", [])))
    return values


def validation_row(point):
    d, h = point["dev"], point["healthy"]
    return dict(step=point["step"], processed=point["processed"], cases=d["cases"], runs=d["runs"],
                **{k: d[k] for k in ("correct", "component", "kind", "submitted", "disagreement",
                                     "recall_mean", "recall_n", "recall_all", "total_tools")},
                **{k+"_rate": d[k]/d["runs"] for k in ("correct", "component", "kind", "submitted")},
                healthy_correct=h["correct"], healthy_runs=h["runs"],
                healthy_false_alarm=h["valid_but_not_healthy"], healthy_invalid=h["no_valid_submission"])


def publish(work, fid, required=0, *, require_test=False, complete=False):
    """Refresh after each update, even when the next evaluation has not completed yet."""
    out = work.parent/"reports"
    out.mkdir(exist_ok=True)
    entries = history(work, fid)
    steps = verified_stats(work, entries)
    points, pairs, baseline, final = [], {}, {}, {}
    pending = []
    step = len(steps)
    frozen = (work/"FROZEN.json").is_file()
    if frozen:
        frozen_model(work, fid)
        required = 51
    if required not in (0, *MILESTONES):
        raise ValueError("Unknown validation milestone")
    for target in (0, *MILESTONES):
        index = SCHEDULE.index(target)+1 if target else 0
        if index > step:
            if required >= target:
                raise ValueError("Training has not reached the required milestone")
            break
        if index and steps[index-1]["processed"] != target:
            raise ValueError("Wrong training step at validation milestone")
        weights = entries[index-1]["sha256"] if index else "base"
        try:
            current = {k: load_eval(work, fid, k, index, weights) for k in MONITOR}
        except FileNotFoundError:
            if required >= target:
                raise ValueError(f"Missing DEV/healthy evaluation for step {index}. Resume study") from None
            pending.append(index)
            continue
        if not index:
            baseline = current
        else:
            for group in MONITOR:
                summary, rows = paired(baseline[group], current[group], group)
                save_pair(out/f"step-{index}", summary, rows)
                pairs[group] = summary
            if target == 51:
                final = current
        points.append(dict(step=index, processed=target, dev=metrics(current["dev"]),
                           healthy=metrics(current["healthy"], healthy=True)))
    if frozen:
        # Prioritize a TEST-only comparison even if the long TRAIN evaluation is interrupted.
        for group in ("test", "train"):
            try:
                baseline[group] = load_eval(work, fid, group, 0, "base")
                final[group] = load_eval(work, fid, group, step, entries[-1]["sha256"])
            except FileNotFoundError:
                if complete or (group == "test" and require_test):
                    raise ValueError(f"Incomplete {group} evaluation. Resume finalize") from None
                break
            summary, rows = paired(baseline[group], final[group], group)
            save_pair(out/f"step-{step}", summary, rows)
            pairs[group] = summary
        if "train" in pairs:
            def faults(side):
                return [row for group in FAULTS for row in side[group]]
            summary, rows = paired(faults(baseline), faults(final), "all_faults")
            if summary["cases"] != 85 or summary["runs"] != 170:
                raise ValueError("Incomplete full fault evaluation")
            summary["includes_train"] = True
            save_pair(out/f"step-{step}", summary, rows)
            pairs["all_faults"] = summary
    elif require_test or complete:
        raise ValueError("Freeze the final model first")

    if steps:
        write_text(out/"training.csv", "\ufeff"+csv_text([training_row(s) for s in steps]))
    write_text(out/"validation.csv", "\ufeff"+csv_text([validation_row(p) for p in points]))
    summary = dict(step=step, comparison_step=points[-1]["step"],
                   processed=steps[-1]["processed"] if steps else 0, frozen=frozen,
                   validation=points, pending_steps=pending, paired=pairs, complete="all_faults" in pairs,
                   model=entries[-1]["sha256"] if entries else "base", identity=fid)
    write_json(out/"summary.json", summary)
    render(out, steps, summary)
    print("Updated", out/"overview.html", "step", step, "complete", summary["complete"], flush=True)
    return summary


def main():
    import fcntl
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_bytes())
    work = Path(cfg["output"])
    with (work/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = json.loads((work/"run.json").read_bytes())
        if run["configuration"] != cfg:
            raise ValueError("Configuration changed")
        publish(work, run["identity"])


if __name__ == "__main__":
    main()
