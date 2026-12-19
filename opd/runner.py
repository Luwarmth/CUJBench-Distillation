"""Execute one text-only frozen Codex P0 episode using a local callback."""
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
SPLIT = json.loads((ROOT/"materials/split.json").read_text(encoding="utf8"))


def is_correct(case, run, valid, score):
    if not valid:
        return False
    if case in SPLIT["healthy"]:
        # SCEN-001 has null ground truth. Both controls use the historical
        # explicit no-fault rule, independently of the fault classifier.
        submission = json.loads((run/"submission_normalized.json").read_bytes())
        return submission["component"] == submission["type"] == "none"
    return bool(score["rc_correct"])


def run_case(cfg, case, folder, callback, training=False, synthetic=False):
    if training and synthetic:
        raise ValueError("Synthetic checks cannot be training samples")
    if training and case not in SPLIT["train"]:
        raise ValueError("Training outside TRAIN")
    if case not in sum(SPLIT.values(), []):
        raise ValueError("Unknown scenario")
    folder = Path(folder).absolute()
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(CUJBENCH_ROOT_PATH=cfg["benchmark"], OPD_STUDENT=cfg["student"],
               OPD_MCP_PYTHON=cfg["mcp_python"], OPD_CODEX=cfg["codex"],
               OPD_BAILIAN=cfg["bailian"], OPD_NODE=cfg["node"],
               HF_HUB_OFFLINE="1", LITELLM_LOCAL_MODEL_COST_MAP="True",
               CUJBENCH_SCENARIOS_DIR=str(Path(cfg["benchmark"])/"data/scenarios"))
    for k,v in env.items():
        os.environ[k] = str(v)
    script = ROOT / "p0/run_codex_pilot.py"
    args = [str(script), "--scenario",case,"--alias","qwen3.5-9b","--text-only",
            "--mode","thinking_off","--investigation-turns","15","--max-turns","17",
            "--wall-seconds","1200","--finalization-reserve-seconds","180",
            "--output-tokens","8192","--prefix-token-cap","245760","--phase","formal",
            "--output-root",str(folder)]
    old_args, old_path = sys.argv, sys.path[:]
    phase = "synthetic_check" if synthetic else ("opd_train" if training else "p0_eval")
    try:
        sys.argv = args
        sys.path.insert(0, str(script.parent))
        runpy.run_path(str(script), run_name="__main__", init_globals={
            "opd_generate": callback, "opd_temperature": 1 if training else 0,
            "opd_phase": phase})
    except SystemExit as e:
        if e.code != 0:
            raise
    finally:
        sys.argv, sys.path[:] = old_args, old_path
    [run] = folder.iterdir()
    m = json.loads((run/"run_metrics.json").read_text())
    if (m["phase"], m["scenario_id"]) != (phase, case):
        raise ValueError("Wrong P0 phase or scenario")
    bad = [r for r in m["requests"] if r.get("transport_error") or r.get("counter_error_type")
           or r.get("upstream_event_error") or len(r.get("model_function_calls",[]))>1]
    if bad or not 0 < m["upstream_model_calls"] <= 17 or not m["usage_complete"]:
        raise RuntimeError(f"Protocol failure, inspect {run} {str(bad[0].get('transport_error'))[:150] if bad else ''}")
    if m["codex_exit_code"] and not m.get("submitted") and not any(
            r.get("blocked_undeclared_call") or r.get("turn_budget_exhausted") for r in m["requests"]
        ) and m.get("termination") != "pilot_wall_clock_timeout":
        raise RuntimeError(f"Unexpected Codex exit, inspect {run}")
    score = json.loads((run/"scores.json").read_text())
    return dict(case=case, phase=phase, submitted=m["submission_valid"], requests=m["upstream_model_calls"],
                tools=len(m["tool_calls"]), wall_seconds=m["wall_seconds"],
                termination=m.get("termination"), model_turns_with_tools=sum(
                    bool(r.get("model_function_calls")) for r in m["requests"]),
                max_prefix=max((r.get("prefix_budget_tokens",0) for r in m["requests"]),default=0),
                correct=is_correct(case, run, m["submission_valid"], score),
                component=bool(score["component_correct"]), kind=bool(score["type_correct"]),
                recall=score["evidence_ids_recall"], directory=run.name)
