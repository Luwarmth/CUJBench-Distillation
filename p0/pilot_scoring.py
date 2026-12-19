"""Finalize pilot records through the original scorer, including tool wire-format normalization."""
import json
import pathlib
import sys

import os
ROOT = pathlib.Path(os.environ["CUJBENCH_ROOT_PATH"])
sys.path.insert(0, str(ROOT / "code/upstream"))
from harness.schemas import RootCauseSubmission
from harness.score import score_run

def finalize(run):
    run = pathlib.Path(run)
    metrics = json.loads((run / "run_metrics.json").read_text())
    path = run / "submission.json"
    submission = None
    metrics["submitted"] = path.exists()
    metrics["submission_valid"] = False
    if path.exists():
        try:
            raw = json.loads(path.read_text())
            normalized = dict(raw)
            evidence = normalized.get("evidence_ids", [])
            if isinstance(evidence, str):
                evidence = json.loads(evidence)
                metrics["submission_normalization"] = "decode evidence_ids JSON string to list"
            normalized["evidence_ids"] = evidence
            submission = RootCauseSubmission(**normalized)
            metrics["submission_valid"] = True
            (run / "submission_normalized.json").write_text(json.dumps(submission.model_dump(), indent=2), encoding="utf-8")
        except Exception as error:
            metrics["submission_error_type"] = type(error).__name__
    trace = run / "tool_trace.jsonl"
    calls = [json.loads(line)["tool"] for line in trace.read_text().splitlines()] if trace.exists() else []
    score = score_run(metrics["scenario_id"], metrics["model_id"], submission, calls,
                     ROOT / "data/scenarios" / metrics["scenario_id"] / "ground_truth")
    (run / "scores.json").write_text(json.dumps(score.model_dump(), indent=2), encoding="utf-8")
    metrics["tool_calls"] = calls
    metrics["codex_completed"] = metrics.get("codex_exit_code") == 0
    metrics["completed"] = submission is not None
    if any(request.get("turn_budget_exhausted") for request in metrics.get("requests", [])):
        metrics["termination"] = "model_turn_budget_exhausted_after_submission" if submission else "model_turn_budget_exhausted"
    (run / "run_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    usages = [request.get("usage") for request in metrics.get("requests", []) if request.get("usage")]
    missing_usage = [request["turn"] for request in metrics.get("requests", [])
                     if request.get("upstream_route") and any(not isinstance((request.get("usage") or {}).get(key), int) for key in ["input_tokens", "output_tokens"])]
    metrics["usage_complete"] = len(usages) == metrics["upstream_model_calls"] and not missing_usage
    metrics["missing_usage_turns"] = missing_usage
    (run / "run_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {
        "run_dir": str(run), "phase": metrics["phase"], "model": metrics["model_alias"],
        "mode": metrics.get("mode"), "condition": metrics.get("evidence_condition"),
        "transport": metrics.get("transport"), "endpoint": metrics.get("endpoint_label"),
        "submitted": metrics["submitted"], "submission_valid": metrics["submission_valid"],
        "codex_completed": metrics["codex_completed"], "termination": metrics.get("termination"),
        "wall_seconds": metrics.get("wall_seconds"), "model_calls": metrics["upstream_model_calls"],
        "tool_calls": calls, "input_tokens": sum(item.get("input_tokens", 0) for item in usages),
        "output_tokens": sum(item.get("output_tokens", 0) for item in usages),
        "usage_records": len(usages), "usage_complete": metrics["usage_complete"], "missing_usage_turns": missing_usage,
        "reasoning_tokens_reported": sum((item.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for item in usages),
        "model_request_seconds": round(sum(request.get("seconds", 0) for request in metrics.get("requests", []) if request.get("upstream_route")), 4),
        "tool_seconds": round(sum(json.loads(line).get("seconds", 0) for line in trace.read_text().splitlines()), 4) if trace.exists() else 0,
        "rc_correct": score.rc_correct,
        "mandatory_coverage": score.mandatory_coverage_rate,
        "evidence_recall": score.evidence_ids_recall
    }

if __name__ == "__main__":
    print(json.dumps(finalize(sys.argv[1]), ensure_ascii=False, indent=2))
