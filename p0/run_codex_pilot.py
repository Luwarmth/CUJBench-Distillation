"""Codex native-Responses pilot with a bounded local gateway and original snapshot tools."""
import argparse
import hashlib
import http.server
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone, timedelta

import httpx
from tokenizers import Tokenizer
from prefix_budget import prefix_count,load_tokenizer,normalize_inputs
from response_transport import responses_to_chat, chat_response_to_sse, terminal_response_metadata
from submission_policy import apply_submission_policy

ROOT = pathlib.Path(os.environ["CUJBENCH_ROOT_PATH"])
CODE = pathlib.Path(__file__).resolve().parent
WORK = ROOT / "text_baseline_v3r2_20261111"
sys.path.insert(0, str(ROOT / "code/upstream"))
from harness.prompts import build_system_prompt, build_task_prompt
from harness.schemas import RootCauseSubmission
from harness.score import score_run
from harness.root_cause_taxonomy import app_for_scenario, component_values, root_cause_type_values

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", default="SCEN-005-cart-failure")
parser.add_argument("--alias", default="qwen3.8-flash")
parser.add_argument("--mock", action="store_true")
parser.add_argument("--offline-tool-test", action="store_true")
parser.add_argument("--offline-submit-turn", type=int, default=3)
parser.add_argument("--offline-early-end", action="store_true")
parser.add_argument("--offline-output-limit-at", type=int, action="append", default=[])
parser.add_argument("--offline-undeclared-at",type=int,default=0)
parser.add_argument("--offline-second-undeclared-at",type=int,default=0)
parser.add_argument("--offline-invalid-submission", action="store_true")
parser.add_argument("--max-turns", type=int, default=32)
parser.add_argument("--investigation-turns", type=int, choices=[15,30], default=30)
parser.add_argument("--finalization-reserve-seconds",type=int,default=180)
parser.add_argument("--output-tokens", type=int, default=2048)
parser.add_argument("--mode", choices=["provider_default", "thinking_on", "thinking_off"], default="provider_default")
parser.add_argument("--transport", choices=["auto", "responses", "chat"], default="auto")
parser.add_argument("--text-only", action="store_true")
parser.add_argument("--wall-seconds", type=int, default=600)
parser.add_argument("--input-token-cap", type=int, default=0, help='0 disables cumulative re-counted-history token stop; per-request window/15 calls/600 seconds still apply')
parser.add_argument("--prefix-token-cap", type=int, default=245760)
parser.add_argument("--output-root", type=pathlib.Path)
parser.add_argument("--batch-tag", default="standalone")
parser.add_argument("--phase", choices=["pilot", "formal"], default="pilot")
args = parser.parse_args()
if args.max_turns!=args.investigation_turns+2:raise ValueError('Total requests must equal investigation cap plus two submission requests')
if args.mode != "thinking_off" or args.alias != "qwen3.5-9b":
    raise ValueError("Only P0 Qwen3.5-9B non-thinking mode is supported")
selected = {"model_id":"Qwen3.5-9B", "endpoint":"local-student"}
endpoint = {"base_url":"in-process"}
mode_config = {"revision":"opd-local-v1"}
mode_overrides = {"chat_template_kwargs":{"enable_thinking":False}}
model_profile = {"transport":"chat", "mode":"thinking_off", "overrides":mode_overrides}
transport = "chat"
text_condition = True
tokenizer_path = pathlib.Path(os.environ["OPD_STUDENT"]) / "tokenizer.json"
tokenizer = load_tokenizer()
call_reasoning = {}
if not selected["model_id"]:
    raise SystemExit("This model requires deployment-id discovery first.")
stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:6]
is_offline = args.mock or args.offline_tool_test
if args.offline_output_limit_at and not args.offline_tool_test:
    parser.error("Synthetic output exhaustion requires --offline-tool-test")
RUN = (args.output_root or (ROOT / "results" / ("offline_inventory_" if is_offline else "pilot_"))) / stamp
RUN.mkdir(parents=True, exist_ok=False)
workspace = RUN / "workspace"
workspace.mkdir()
home = RUN / "agent_home"
home.mkdir()
codex_home = home / ".codex"
codex_home.mkdir()
(RUN / "tmp").mkdir()
model_id = selected["model_id"]
metrics = {"phase": opd_phase,
    "scenario_id": args.scenario, "model_alias": args.alias, "model_id": model_id,
    "endpoint_label": selected["endpoint"], "base_url": endpoint["base_url"],
    "routing_revision": "local-only-v1",
    "mode": args.mode, "mode_parameters": mode_overrides, "transport": transport,
    "evidence_condition": "full_text_only" if text_condition else "full_multimodal",
    "mode_revision": mode_config["revision"], "batch_tag": args.batch_tag,
    "protocol_revision": "candidate_v4_first_submission_output_limit_20261120",
    "investigation_request_cap":args.investigation_turns,"submission_request_cap":2,
    "submission_time_reserve_seconds":args.finalization_reserve_seconds,
    "prefix_budget": {"cap": args.prefix_token_cap, "counting": "Rendered pinned Qwen3.5-9B chat template on complete normalized visible messages/tools; no JSON-object counting; reference budget for other tokenizers; provider usage separately logged", "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()},
    "session_segments":[],"continuation_policy":"At most one public undeclared-tool correction within the remaining investigation budget; normal endings retain remaining investigation budget; repeated/late tool errors close investigation. At most two submission calls. No technical/budget restart.",
    "temperature": opd_temperature, "wall_clock_budget_seconds": args.wall_seconds,
    "aggregate_input_token_stop_threshold": args.input_token_cap,
    "max_model_turns": args.max_turns,
    "per_turn_output_token_cap": args.output_tokens, "requests": [], "upstream_model_calls": 0}
allowed_tools = {
 "view_screenshot","get_browser_console","get_network_requests","get_dom_snapshot","search_logs",
 "get_traces","get_error_rate","get_recent_changes","get_service_topology","get_cuj_report",
 "get_browser_storage","get_frontend_spans","submit_root_cause"
}
if text_condition:
    allowed_tools.remove("view_screenshot")
metrics["script_sha256"] = {name: hashlib.sha256((CODE / name).read_bytes()).hexdigest()
    for name in ["run_codex_pilot.py", "response_transport.py", "prefix_budget.py", "result_paging.py", "cujbench_mcp_stdio.py", "tool_page_policy_v2.py", "pilot_scoring.py", "submission_policy.py", "candidate_submit_compat.py", "progress_notice.py"]}
(RUN / "model_profile.json").write_text(json.dumps(model_profile, indent=2), encoding="utf-8")
def write_metrics():
    temporary = RUN / "run_metrics.json.tmp"
    temporary.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    os.replace(temporary, RUN / "run_metrics.json")
def sanitize(value):
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, str):

        if value.startswith("data:image/"):
            return "[image data URL; sha256=" + hashlib.sha256(value.encode()).hexdigest() + "]"
    return value
def base_tool_name(name):
    return name.rsplit("__", 1)[-1]

def convert_function_names(value, to_codex):
    if isinstance(value, list):
        return [convert_function_names(item, to_codex) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: convert_function_names(item, to_codex) for key, item in value.items()}
    if result.get("type") == "function_call":
        name = result.get("name", "")
        if to_codex and name.startswith("mcp__cujbench__"):
            result["namespace"] = "mcp__cujbench__"
            result["name"] = name.removeprefix("mcp__cujbench__")
        elif not to_codex and result.get("namespace") == "mcp__cujbench__":
            result["name"] = "mcp__cujbench__" + name
            result.pop("namespace", None)
    return result

def offline_sse(turn, specs):
    if turn == 1:
        item = {"type": "function_call", "id": "fc_offline_1", "call_id": "call_offline_1",
                "name": "mcp__cujbench__get_cuj_report", "arguments": "{}", "status": "completed"}
    elif turn == 2:
        item = {"type": "function_call", "id": "fc_offline_image", "call_id": "call_offline_image",
                "name": "mcp__cujbench__get_network_requests" if text_condition else "mcp__cujbench__view_screenshot",
                "arguments": "{}", "status": "completed"}
    elif (turn == args.offline_submit_turn or (args.offline_invalid_submission and turn==args.offline_submit_turn-1)) and (not args.offline_early_end or turn>3):
        submit = next(spec for spec in specs if spec["name"].endswith("__submit_root_cause"))
        properties = submit["parameters"]["properties"]
        arguments = {"component": component_values(app_for_scenario(args.scenario))[0],
                     "layer": "frontend", "type": root_cause_type_values()[0],
                     "explanation": "Synthetic offline plumbing test, not a diagnosis.", "evidence_ids": []}
        if args.offline_invalid_submission and turn==args.offline_submit_turn-1:arguments['app']='synthetic_unsupported_app'
        item = {"type": "function_call", "id": "fc_offline_2", "call_id": "call_offline_2",
                "name": "mcp__cujbench__submit_root_cause", "arguments": json.dumps(arguments), "status": "completed"}
    elif turn < args.offline_submit_turn and not (args.offline_early_end and turn >= 3):
        item = {"type":"function_call","id":"fc_repeat_%d"%turn,"call_id":"call_repeat_%d"%turn,"name":"mcp__cujbench__get_traces","arguments":"{}","status":"completed"}
    else:
        item = {"type": "message", "id": "msg_offline", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "Offline tool-chain validation completed.", "annotations": []}]}
    item = convert_function_names(item, True)
    base = {"id": "resp_offline_%d" % turn, "object": "response", "created_at": 1,
            "model": model_id, "status": "completed", "output": [item],
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}
    events = [
        {"type": "response.created", "response": {**base, "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": item},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": base}
    ]
    return "".join("data:" + json.dumps(event) + "\n\n" for event in events).encode()

class Gateway(http.server.BaseHTTPRequestHandler):
    def log_message(self, *unused):
        pass
    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        if self.path.rstrip("/") != "/v1/responses":
            self.send_json(404, {"error": {"message": "Unsupported pilot gateway route"}})
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        def image_count(value):
            if isinstance(value, list):
                return sum(image_count(item) for item in value)
            if isinstance(value, dict):
                return int(value.get("type") == "input_image") + sum(image_count(item) for item in value.values())
            return 0
        all_specs = body.get("tools", [])
        filtered = []
        removed = []
        for tool in all_specs:
            if tool.get("type") == "namespace" and tool.get("name") == "mcp__cujbench__":
                for child in tool.get("tools", []):
                    if child.get("name") in allowed_tools:
                        filtered.append({**child, "name": tool["name"] + child["name"]})
            elif tool.get("name", "").startswith("mcp__cujbench__") and base_tool_name(tool["name"]) in allowed_tools:
                filtered.append(tool)
            else:
                removed.append(tool.get("name", tool.get("type")))
        request_number = len(metrics["requests"]) + 1
        record = {"turn": request_number, "image_inputs": image_count(body.get("input", [])),
                  "original_tool_names": [tool.get("name", tool.get("type")) for tool in all_specs],
                  "forwarded_tool_names": [tool["name"] for tool in filtered],
                  "removed_nonbenchmark_tools": removed}
        metrics["requests"].append(record)
        # Capture a full sanitized request for reproducibility, with image bytes replaced by hashes.
        (RUN / ("request_%02d.json" % request_number)).write_text(
            json.dumps(sanitize(body), indent=2, ensure_ascii=False), encoding="utf-8")
        write_metrics()
        if len(filtered) != len(allowed_tools):
            self.send_json(400, {"error": {"message": "Benchmark tool inventory mismatch; no model call was made."}})
            return
        if args.mock:
            self.send_json(400, {"error": {"message": "Offline tool inventory captured. No upstream model call was made."}})
            return
        if (RUN / "submission.json").exists():
            # Successful diagnosis submission is the benchmark stopping condition.
            # Finish Codex deterministically without charging a further model turn.
            record["controller_finalization"] = True
            write_metrics()
            content = offline_sse(999, filtered)
            content = content.replace(b"Offline tool-chain validation completed.", b"Diagnosis submission recorded.")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return
        final_calls=sum(bool(r.get('submission_only_phase')) and bool(r.get('upstream_route') or r.get('offline_finalization_call')) for r in metrics['requests'])
        if final_calls>=2:
            record['turn_budget_exhausted']=True
            record['submission_phase_budget_exhausted']=True
            write_metrics();self.send_json(400,{'error':{'message':'Two submission-stage requests exhausted.'}});return
        if metrics['upstream_model_calls'] >= args.max_turns:
            record["turn_budget_exhausted"] = True
            write_metrics()
            self.send_json(400, {"error": {"message": "CUJBench pilot model-turn budget exhausted."}})
            return
        if args.offline_tool_test:
            if request_number in [args.offline_undeclared_at,args.offline_second_undeclared_at]:
                record['blocked_undeclared_call']=True
                record['synthetic_model_interface_error']=True
                record['model_function_calls']=['mcp__cujbench__get_console']
                write_metrics();self.send_json(400,{'error':{'message':'Synthetic undeclared model tool; no tools executed.'}});return
            temporary_body = {**body, "tools": filtered, "model": model_id, "max_output_tokens": args.output_tokens,
                "input": normalize_inputs(convert_function_names(body.get("input", []), False)), "temperature": 0}
            record.update(apply_submission_policy(temporary_body,request_number,args.max_turns,
                investigation_turns=args.investigation_turns,force_finalization=metrics.get('force_finalization',False),
                finalization_reason=metrics.get('finalization_reason')))
            record['offline_finalization_call']=bool(record.get('submission_only_phase'))
            effective_request=responses_to_chat(temporary_body,mode_overrides,call_reasoning) if transport=="chat" else temporary_body
            (RUN/("offline_effective_request_%02d.json"%request_number)).write_text(json.dumps(sanitize(effective_request),indent=2))
            if request_number in args.offline_output_limit_at:
                record['synthetic_output_limit'] = True
                if transport == 'chat':
                    record['chat_finish_reason'] = 'length'
                else:
                    record['incomplete_details'] = {'reason':'max_output_tokens'}
                base = {'id': 'resp_fixture_output_limit', 'object': 'response', 'created_at': 1,
                        'model': model_id, 'output': [], 'usage': {'input_tokens': 1, 'output_tokens': 1}}
                events = [{'type':'response.created', 'response': {**base,'status':'in_progress'}},
                          {'type':'response.incomplete', 'response': {**base,'status':'incomplete',
                                                  'incomplete_details': {'reason':'max_output_tokens'}}}]
                content = ''.join('data: '+json.dumps(event)+'\n\n' for event in events).encode()
                write_metrics()
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.send_header('Content-Length',str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            content = offline_sse(request_number, temporary_body['tools'])
            if transport == "chat":
                chat_request = effective_request
                record["bridge_roles"] = [item["role"] for item in chat_request["messages"]]
                record["bridge_image_inputs"] = sum(part.get("type") == "image_url" for item in chat_request["messages"]
                    for part in (item["content"] if isinstance(item.get("content"), list) else []))
                event = json.loads([line[5:] for line in content.decode().splitlines() if line.startswith("data:")][-1])
                items = convert_function_names(event["response"]["output"], False)
                fake_message = {"role": "assistant", "content": ""}
                for item in items:
                    if item["type"] == "function_call":
                        fake_message.setdefault("tool_calls", []).append({"id": item["call_id"], "type": "function",
                            "function": {"name": item["name"], "arguments": item["arguments"]}})
                    elif item["type"] == "message":
                        fake_message["content"] = "".join(part.get("text", "") for part in item.get("content", []))
                fake = {"model": model_id, "choices": [{"message": fake_message, "finish_reason": "tool_calls" if fake_message.get("tool_calls") else "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
                raw, _ = chat_response_to_sse(fake, call_reasoning)
                content = "".join("data: " + json.dumps(convert_function_names(json.loads(line[5:].strip()), True)) + "\n\n"
                    for line in raw.splitlines() if line.startswith("data:")).encode()
                write_metrics()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return
        stderr_path = RUN / "codex_stderr.log"
        if stderr_path.exists() and "unsupported call:" in stderr_path.read_text(errors="replace"):
            record["stopped_after_adapter_routing_error"] = True
            write_metrics()
            self.send_json(400, {"error": {"message": "Stopped pilot after a Codex tool-routing error; no extra model call made."}})
            return
        if args.input_token_cap>0 and sum((request.get("usage") or {}).get("input_tokens", 0) for request in metrics["requests"]) >= args.input_token_cap:
            record["input_token_threshold_reached"] = True
            write_metrics()
            self.send_json(400, {"error": {"message": "Pilot cumulative input-token stop threshold reached."}})
            return
        body["tools"] = filtered
        body["model"] = model_id
        body["max_output_tokens"] = args.output_tokens
        body.pop("reasoning", None)
        body.update(mode_overrides)
        body["temperature"] = opd_temperature
        body["store"] = False
        body["input"] = convert_function_names(body.get("input", []), False)
        body['input']=normalize_inputs(body['input'])
        turn = metrics['upstream_model_calls'] + 1
        allowance_path=RUN/'reading_allowance.json'
        evidence_reserved=allowance_path.exists() and json.loads(allowance_path.read_text()).get('evidence_reserved',False)
        if time.monotonic()-episode_started>=args.wall_seconds-args.finalization_reserve_seconds:
            metrics['force_finalization']=True;metrics['finalization_reason']='time_reservation'
        record.update(apply_submission_policy(body,turn,args.max_turns,evidence_reserved,
            investigation_turns=args.investigation_turns,force_finalization=metrics.get('force_finalization',False),
            finalization_reason=metrics.get('finalization_reason')))
        record['prefix_budget_tokens'] = prefix_count(body,tokenizer,call_reasoning,args.mode=='thinking_on')
        if record['prefix_budget_tokens'] > args.prefix_token_cap:
            record['prefix_token_budget_exhausted'] = True
            write_metrics()
            self.send_json(400, {'error': {'message':'CUJBench uniform full-prefix reading budget exhausted; no truncation or additional model call.'}})
            return
        started = time.monotonic()
        try:
            route = "/chat/completions" if transport == "chat" else "/responses"
            upstream_body = responses_to_chat(body, mode_overrides, call_reasoning) if transport == "chat" else body
            (RUN / ("upstream_request_%02d.json" % request_number)).write_text(
                json.dumps(sanitize(upstream_body), indent=2, ensure_ascii=False), encoding="utf-8")
            record["upstream_route"] = route
            record["mode_parameters"] = mode_overrides
            metrics["upstream_model_calls"] += 1
            # In-process generation only. No remote endpoint or external model credentials.
            result = opd_generate(upstream_body, record["prefix_budget_tokens"])
            response = httpx.Response(200, json=result)
            record["http_status"] = response.status_code
            record["seconds"] = round(time.monotonic() - started, 4)
            raw_text = response.text
            if transport == "chat" and response.status_code == 200:
                (RUN / ('upstream_response_%02d.json' % request_number)).write_text(sanitize(raw_text),encoding='utf-8')
                raw_text, bridge_metadata = chat_response_to_sse(response.json(), call_reasoning)
                record.update(bridge_metadata)
            record["response_bytes"] = len(response.content)
            if response.status_code != 200:
                record["error_excerpt"] = sanitize(raw_text)[:1000]
            # Buffer one model turn to reject undeclared tool calls before Codex can execute them.
            observed_calls = []
            converted_lines = []
            completed_items=[]
            for line in raw_text.splitlines():
                if not line.startswith("data:"):
                    converted_lines.append(line)
                    continue
                try:
                    event = json.loads(line[5:].lstrip())
                except ValueError:
                    converted_lines.append(line)
                    continue
                terminal_metadata = terminal_response_metadata(event)
                if terminal_metadata is not None:
                    record.update(terminal_metadata)
                item = event.get("item") or {}
                if event.get("type") in ("error", "response.failed"):
                    record["upstream_event_error"] = sanitize(event.get("error", event.get("response", {}).get("error", event)))
                if item.get("type") == "function_call" and event.get("type") == "response.output_item.done":
                    observed_calls.append(item.get("name", ""))
                if event.get('type')=='response.output_item.done':completed_items.append(convert_function_names(item,False))
                converted_lines.append("data: " + json.dumps(convert_function_names(event, True), ensure_ascii=False))
            record["model_function_calls"] = observed_calls
            # Archive the response and reject undeclared calls before parsing their arguments.
            (RUN / ("response_%02d.sse" % request_number)).write_text(sanitize(raw_text), encoding="utf-8")
            if any(name not in {tool['name'] for tool in body['tools']} for name in observed_calls):
                record["blocked_undeclared_call"] = True
                write_metrics()
                self.send_json(400, {"error": {"message": "Model attempted a tool outside the CUJBench interface."}})
                return
            if response.status_code==200 and not record.get('upstream_event_error') and completed_items:
                after={**body,'input':body['input']+completed_items}
                try:
                    after_tokens=prefix_count(after,tokenizer,call_reasoning,args.mode=='thinking_on')
                    allowance={'remaining_tokens':max(0,args.prefix_token_cap-after_tokens-8192),
                        'prefix_after_response_tokens':after_tokens,'evidence_reserved':record.get('submission_only_phase',False)}
                    temporary=allowance_path.with_suffix('.tmp');temporary.write_text(json.dumps(allowance));os.replace(temporary,allowance_path)
                    record['prefix_after_response_tokens']=after_tokens
                except Exception as error:
                    record['counter_error_type']=type(error).__name__
                    raise
            write_metrics()
            # Error body is sanitized before being returned, too.
            content = ("\n".join(converted_lines) + "\n\n").encode() if response.status_code == 200 else sanitize(raw_text).encode()
            self.send_response(response.status_code)
            self.send_header("Content-Type", "text/event-stream" if response.status_code == 200 else "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except Exception as error:
            record["transport_error"] = sanitize(type(error).__name__ + ": " + str(error))
            record["seconds"] = round(time.monotonic() - started, 4)
            write_metrics()
            self.send_json(502, {"error": {"message": record["transport_error"]}})

gateway = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
gateway.daemon_threads = False
thread = threading.Thread(target=gateway.serve_forever, daemon=True)

port = gateway.server_address[1]
prompt = build_system_prompt(max_steps=args.max_turns)
prompt = prompt.replace("Use no more than %d tool calls." % args.max_turns, "Use no more than %d model turns. A model turn is one model request; a turn may contain multiple tool calls." % args.max_turns)
prompt = prompt.replace("then call final_answer(answer='<one sentence summary>').", "then provide a one-sentence final summary.")
prompt = prompt.replace("You MUST call submit_root_cause() before final_answer().", "You MUST call submit_root_cause() before your final summary.")
prompt = prompt.replace("Never call final_answer() without a prior submit_root_cause() call.", "Never finish without a prior submit_root_cause() call.")
prompt = prompt.replace('submit_root_cause()', 'mcp__cujbench__submit_root_cause()')
prompt += ('\nOnly use the published CUJBench evidence tools and mcp__cujbench__submit_root_cause. '
    'There are no shell, browser, search, plan, file or screenshot tools. '
    'This is a text-only investigation. The tool page_policy describes page limits and next_offset; '
    'retrieve subsequent pages when needed. All tools are bound to this one incident. '
    f'The limits are {args.max_turns} model requests, {args.wall_seconds} seconds, {args.output_tokens} output tokens per request, '
    'and a245760-token complete-input budget measured by the pinned Qwen9B chat template (not wire JSON). '
    'Large tool results have a result_page cursor; follow result_paging.next_page using otherwise identical arguments. '
    'A fragment does not represent the complete result. On the final request, or when reading room is reserved, only the submission tool is available. '
    'There is no hidden evidence truncation or automatic history compaction. '
    'Submit before ending; natural-language conclusions alone are not submissions.')
prompt += (f'\nStaged candidate: up to {args.investigation_turns} investigation model requests and '
           f'two submission/format-correction requests, within {args.wall_seconds} seconds total. '
           f'The final {args.finalization_reserve_seconds} seconds are reserved for submission if needed. '
           'You may submit earlier at any time. There are no mandatory midway submission reminders. '
           'A natural-language ending without submission keeps investigation open within the remaining investigation and time budget; the same session may continue. Only the published request/time boundaries or repeated/late interface errors switch to submission-only. '
           'A rejected undeclared tool response may receive one same-session public interface correction within the remaining investigation budget; no tools from that response execute. Repeated or late errors switch to submission-only. '
           'Controller notices concern budget, paging and syntax only, never the correct diagnosis.')
alert = json.loads((ROOT / "data/scenarios" / args.scenario / "context/alert.json").read_text())
alert.pop("scenario_id", None)
task = build_task_prompt(alert)
task += ('\nTreat this report as an alert to verify, not proof that a fault exists. Base your conclusion on the retrieved evidence. '
         'If evidence supports no fault, use the published no-fault submission values; do not invent a root cause solely because an alert was raised. '
         'The same instruction applies to every incident.')
prompt_arm = 'P0'
assert prompt_arm in ('P0', 'P1')
model_prompt = prompt + ('\n' + (CODE / 'P1_addition.txt').read_text().strip() if prompt_arm == 'P1' else '')
(RUN / 'original_system_prompt.txt').write_text(prompt, encoding='utf-8')
(RUN / 'prompt_arm.json').write_text(json.dumps({'arm':prompt_arm,'insertion':'model_instructions_file_only','developer_instructions_unchanged':True}))
(RUN / "system_prompt.txt").write_text(model_prompt, encoding="utf-8")
(RUN / "task_prompt.txt").write_text(task, encoding="utf-8")
quote = json.dumps
config = [
 # Model/provider settings are produced by Bailian CLI below.
 'approval_policy = "never"', 'sandbox_mode = "read-only"', 'web_search = "disabled"',
 'developer_instructions = ' + quote(prompt),
 'model_instructions_file = ' + quote(str(RUN / 'system_prompt.txt')),
 'model_context_window = 200000000',
 'model_auto_compact_token_limit = 100000000',
 'tool_output_token_limit = 100000000',
 'model_reasoning_summary = "none"',
 'model_supports_reasoning_summaries = false',
 '[mcp_servers.cujbench]', 'command = ' + quote(os.environ['OPD_MCP_PYTHON']),
 'args = [' + quote(str(CODE / "cujbench_mcp_stdio.py")) + ']',
 'startup_timeout_sec = 30', 'tool_timeout_sec = 30',
 '[mcp_servers.cujbench.tools.submit_root_cause]', 'approval_mode = "approve"',
 '[mcp_servers.cujbench.env]',
 'CUDA_VISIBLE_DEVICES = ""',
 'CUJBENCH_ROOT_PATH = ' + quote(str(ROOT)),
 'OPD_STUDENT = ' + quote(os.environ['OPD_STUDENT']),
 'CUJBENCH_SCENARIO_ID = ' + quote(args.scenario),
 'CUJBENCH_RUN_DIR = ' + quote(str(RUN)),
 'CUJBENCH_TEXT_ONLY = ' + quote("1" if text_condition else "0"),
 'CUJBENCH_SCENARIOS_DIR = ' + quote(str(ROOT / "data/scenarios")),
 'LITELLM_LOCAL_MODEL_COST_MAP = "True"', 'HF_HUB_OFFLINE = "1"',
 'HF_HOME = ' + quote(str(RUN / "hf_cache"))
]
# Generate the actual provider configuration using the installed Bailian CLI.
node = os.environ["OPD_NODE"]
cli = os.environ["OPD_BAILIAN"]
cli_env = {"PATH": os.defpath, "HOME": str(home), "CODEX_HOME": str(codex_home),
           "LANG":"C.UTF-8", "CUDA_VISIBLE_DEVICES":""}
cli_result = subprocess.run([str(node), str(cli), "config", "agent", "--agent", "codex", "--base-url", "http://127.0.0.1:%d/v1" % port, "--api-key", "offline-local-placeholder-not-a-secret", "--model", model_id], env=cli_env, capture_output=True, text=True, timeout=60)
if cli_result.returncode: raise RuntimeError("Bailian CLI configuration failed: " + cli_result.stderr[:1000])
generated = (codex_home / "config.toml").read_text()
assert 'bailian-cli' in generated and 'wire_api = "responses"' in generated
(RUN / "bailian_generated_config.toml").write_text(generated)
# Append benchmark isolation/MCP settings without replacing the CLI provider.
cut = next(i for i, value in enumerate(config) if value.startswith("["))
(codex_home / "config.toml").write_text("\n".join(config[:cut]) + "\n" + generated + "\nrequest_max_retries = 0\nstream_max_retries = 0\nsupports_websockets = false\n" + "\n".join(config[cut:]) + "\n", encoding="utf-8")
metrics["bailian_cli_version"] = "2.8.4"
metrics["bailian_configuration_consumed"] = True
metrics["provider_is_gateway"] = True
write_metrics()

codex = os.environ["OPD_CODEX"]
command = [str(codex), "exec", "--skip-git-repo-check", "--json", "--color", "never",
           "-C", str(workspace), "-o", str(RUN / "final_answer.txt")]
for feature in ["shell_tool","unified_exec","apps","plugins","browser_use","in_app_browser","computer_use",
                "image_generation","multi_agent","tool_search","tool_suggest","memories","shell_snapshot",
                "enable_request_compression"]:
    command.extend(["--disable", feature])
command.append("-")
env = {"PATH": str(pathlib.Path(sys.executable).parent) + ":" + os.defpath,
       "CUDA_VISIBLE_DEVICES": "",
       "HOME": str(home), "CODEX_HOME": str(codex_home), "LANG": "C.UTF-8",
       "OPENAI_API_KEY": "offline-local-placeholder-not-a-secret",
       "TMPDIR": str(RUN / "tmp"), "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
started = time.monotonic()
episode_started = started
process = None
thread.start()
try:
    for segment in range(args.max_turns+1):
        remaining=args.wall_seconds-(time.monotonic()-started)
        if remaining<=0:metrics['termination']='pilot_wall_clock_timeout';break
        segment_request_start=len(metrics['requests'])
        metrics['session_segments'].append({'segment':segment,'started_after_seconds':round(time.monotonic()-started,4),
                                           'first_request_index':segment_request_start})
        with (RUN / "codex_events.jsonl").open("ab") as stdout, (RUN / "codex_stderr.log").open("ab") as stderr:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env=env, cwd=workspace, start_new_session=True)
            metrics['session_segments'][-1]['codex_pid']=process.pid;write_metrics()
            try:process.communicate(task.encode(),timeout=remaining)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=10);metrics['termination']='pilot_wall_clock_timeout'
        metrics['session_segments'][-1]['exit_code']=process.returncode
        def output_limit(record):
            return (record.get('chat_finish_reason') == 'length' or
                    (record.get('incomplete_details') or {}).get('reason') == 'max_output_tokens')

        hard_failure_fields = ('upstream_event_error', 'transport_error', 'prefix_token_budget_exhausted',
                               'turn_budget_exhausted', 'input_token_threshold_reached',
                               'stopped_after_adapter_routing_error')
        hard_failure = any((record.get('http_status') or 0) >= 400 or any(record.get(k) for k in hard_failure_fields)
                           for record in metrics['requests'])
        output_failures = [i for i, record in enumerate(metrics['requests']) if output_limit(record)]
        last = metrics['requests'][-1] if metrics['requests'] else {}
        allow_output_finalization = (bool(output_failures) and output_failures == [len(metrics['requests'])-1]
                                     and output_failures[0] >= segment_request_start
                                     and not last.get('submission_only_phase')
                                     and not last.get('blocked_undeclared_call')
                                     and not hard_failure and not metrics.get('output_limit_finalization'))
        used_final=sum(bool(r.get('submission_only_phase')) and bool(r.get('upstream_route') or r.get('offline_finalization_call')) for r in metrics['requests'])
        handled_output_failures = [metrics[key]['request_index'] for key in
                                   ('output_limit_finalization', 'submission_output_limit_retry') if metrics.get(key)]
        fresh_failures = [i for i in output_failures if i not in handled_output_failures]
        allow_submission_retry = (fresh_failures == [len(metrics['requests'])-1]
                                  and fresh_failures[0] >= segment_request_start
                                  and used_final == 1 and last.get('submission_only_phase')
                                  and not last.get('blocked_undeclared_call')
                                  and not hard_failure and not metrics.get('submission_output_limit_retry'))
        failed = hard_failure or bool(fresh_failures and not allow_output_finalization and not allow_submission_retry)
        blocked_this_segment=any(r.get('blocked_undeclared_call') for r in metrics['requests'][segment_request_start:])
        logical_calls=metrics['upstream_model_calls'] if not args.offline_tool_test else len(metrics['requests'])
        if segment>=args.max_turns or len(metrics["requests"])<=segment_request_start or used_final>=2 or args.mock or (RUN/'submission.json').exists() or failed or metrics.get('termination') or (process.returncode!=0 and not blocked_this_segment and not allow_output_finalization and not allow_submission_retry) or logical_calls>=args.max_turns:break
        repair_investigation=(blocked_this_segment and not used_final and logical_calls<args.investigation_turns
                              and not metrics.get('output_limit_finalization')
                              and metrics.get('public_interface_recoveries',0)<1)
        continue_investigation=(not blocked_this_segment and not used_final and logical_calls<args.investigation_turns
                                and not metrics.get('output_limit_finalization')
                                and args.wall_seconds-(time.monotonic()-started)>args.finalization_reserve_seconds)
        if allow_submission_retry:
            repair_investigation = continue_investigation = False
            metrics['submission_output_limit_retry'] = {'request_index': fresh_failures[0], 'logical_calls': logical_calls}
            metrics['force_finalization'] = True
            metrics['finalization_reason'] = 'first_submission_output_limit'
        elif allow_output_finalization:
            repair_investigation = continue_investigation = False
            metrics['output_limit_finalization'] = {'request_index': output_failures[0], 'logical_calls': logical_calls}
            metrics['force_finalization'] = True
            metrics['finalization_reason'] = 'investigation_output_limit'
        elif repair_investigation:
            metrics['public_interface_recoveries']=metrics.get('public_interface_recoveries',0)+1
            metrics['force_finalization']=False
            metrics['finalization_reason']=None
        elif continue_investigation:
            metrics['normal_ending_continuations']=metrics.get('normal_ending_continuations',0)+1
            metrics['force_finalization']=False;metrics['finalization_reason']=None
        else:
            metrics['force_finalization']=True
            if not metrics.get('output_limit_finalization'):
                metrics['finalization_reason']='repeated_or_late_undeclared_tool' if blocked_this_segment else 'natural_language_ending_without_submission'
        events=[json.loads(line) for line in (RUN/'codex_events.jsonl').read_text().splitlines() if line.strip().startswith('{')]
        thread_id=next((e.get('thread_id') for e in events if e.get('type')=='thread.started'),None)
        if not thread_id:metrics['continuation_error']='missing_thread_id';break
        command=[str(codex),'exec','resume',thread_id,'--skip-git-repo-check','--json','-o',str(RUN/'continued_final_answer.txt')]
        for feature in ['shell_tool','unified_exec','apps','plugins','browser_use','in_app_browser','computer_use','image_generation','multi_agent','tool_search','tool_suggest','memories','shell_snapshot','enable_request_compression']:command.extend(['--disable',feature])
        command.append('-')
        if allow_submission_retry:
            task=('Your previous submission was cut off. In the remaining submission request, '
                  'call mcp__cujbench__submit_root_cause with your best-supported diagnosis and a concise explanation '
                  'using the evidence already in this conversation. No evidence tools, budget reset, or correctness feedback.')
        elif repair_investigation:
            task=('A model response requested a tool outside the published CUJBench interface. No tools from that response were executed. '
                  'Use only the exact published tool names and schemas. You may continue investigating within the original remaining '
                  'investigation requests, time and reading budget, or submit if ready. This is the only public interface correction '
                  'during investigation. No budget is reset and no diagnosis correctness is provided.')
        elif continue_investigation:
            task=('Continue the same investigation. No submission has been recorded. You may use the exact published evidence tools '
                  'to obtain further evidence if needed, or submit your own best-supported diagnosis when ready. '
                  'A plain-text turn ending is not a submission. All original request, time and reading budgets remain shared; '
                  'none are reset. A reported alert is not conclusive proof of a fault. No correctness feedback is provided.')
        else:
            task=('The investigation has not been submitted. The investigation stage is now closed. '
                  'Use the evidence already obtained and call mcp__cujbench__submit_root_cause with your own best-supported diagnosis. '
                  'Only submission is available, with at most two shared submission-phase model requests. No budget is reset. '
                  'Do not call evidence tools. Any rejected undeclared calls executed no tools.')
        metrics['continued_same_thread_id']=thread_id;write_metrics()
    metrics["codex_exit_code"] = process.returncode
finally:
    metrics["wall_seconds"] = round(time.monotonic() - started, 4)
    gateway.shutdown()
    gateway.server_close()
    thread.join()
    write_metrics()

submission_path = RUN / "submission.json"
if not is_offline:
    from pilot_scoring import finalize
    finalize(RUN)
    raise SystemExit(0)
submission = RootCauseSubmission(**json.loads(submission_path.read_text())) if submission_path.exists() else None
tool_calls = [json.loads(line)["tool"] for line in (RUN / "tool_trace.jsonl").read_text().splitlines()] if (RUN / "tool_trace.jsonl").exists() else []
if not is_offline:
    score = score_run(args.scenario, model_id, submission, tool_calls, ROOT / "data/scenarios" / args.scenario / "ground_truth")
    (RUN / "scores.json").write_text(json.dumps(score.model_dump(), indent=2), encoding="utf-8")
metrics["submitted"] = submission is not None
metrics["tool_calls"] = tool_calls
metrics["completed"] = process.returncode == 0 and submission is not None
write_metrics()
print(json.dumps({"run_dir":str(RUN), **metrics}, ensure_ascii=False, indent=2))
