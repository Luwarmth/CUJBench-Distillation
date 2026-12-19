"""Only follow committed checkpoints. Never discover steps by globbing failed attempts."""
import json
import os
from pathlib import Path

from .assets import digest
from .runner import SPLIT

MILESTONES = (16, 32, 51)
SCHEDULE = (*range(2, 51, 2), 51)
MONITOR = ("dev", "healthy")
FAULTS = ("train", "dev", "test")


def write_text(path, text):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8", newline="")
    os.replace(tmp, path)


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def history(work, fingerprint):
    current = work/"CURRENT.json"
    if not current.exists():
        return []
    marker = json.loads(current.read_bytes())
    entries = marker.get("history")
    if not entries or marker.get("identity") != fingerprint:
        raise ValueError("No matching checkpoint history. Check code/config or start a new work directory")
    if any(marker[k] != entries[-1][k] for k in ("file", "sha256", "step")):
        raise ValueError("Checkpoint pointer does not match last committed step")
    for number, item in enumerate(entries, 1):
        name = item["file"]
        if (item["step"] != number or Path(name).name != name or
                not name.startswith("train_") or not name.endswith(".pt")):
            raise ValueError("Invalid checkpoint history")
    return entries


def verified_stats(work, entries):
    rows, processed = [], 0
    for item in entries:
        path = (work/item["file"]).with_suffix("")/"stats.json"
        if digest(path) != item["stats_sha256"]:
            raise ValueError("Damaged training statistics: " + path.name)
        row = json.loads(path.read_bytes())
        stop = row["processed"]
        if (row["step"] != item["step"] or row["source_step"] != len(rows)
                or not processed < stop <= len(SPLIT["train"])
                or row["cases"] != SPLIT["train"][processed:stop]):
            raise ValueError("Invalid TRAIN sequence or source step")
        processed = stop
        rows.append(row)
    return rows


def commit_step(work, fingerprint, dest, stats):
    entries = history(work, fingerprint)
    if stats["step"] != len(entries)+1:
        raise ValueError("Checkpoint write would skip or overwrite a step")
    path = dest.with_suffix("")/"stats.json"
    write_json(path, stats)
    entry = dict(file=dest.name, step=stats["step"], sha256=digest(dest), stats_sha256=digest(path))
    write_json(work/"CURRENT.json", dict(**entry, identity=fingerprint, history=entries+[entry]))


def frozen_model(work, fingerprint, *, create=False):
    """Lock TEST to one fully trained model, including the monitored checkpoint history."""
    path = work/"FROZEN.json"
    if not create and not path.is_file():
        raise ValueError("Use finalize after the monitored schedule. TEST has not been unlocked")
    entries = history(work, fingerprint)
    rows = verified_stats(work, entries)
    if tuple(r["processed"] for r in rows) != SCHEDULE:
        raise ValueError("Finalization requires the complete 51 TRAIN / 26 update schedule")
    record = dict(identity=fingerprint, step=entries[-1]["step"], weights=entries[-1]["sha256"],
                  manifest=digest(work/"CURRENT.json"), cases=rows[-1]["processed"])
    if digest(work/entries[-1]["file"]) != record["weights"]:
        raise ValueError("Final checkpoint checksum mismatch")
    if path.exists():
        if json.loads(path.read_bytes()) != record:
            raise ValueError("Frozen checkpoint has changed")
    else:
        write_json(path, record)
    return record
