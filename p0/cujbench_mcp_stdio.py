"""Expose the original CUJBench tools over MCP stdio for one bound scenario."""
import base64
import io
import json
import os
import pathlib
import sys
import time
import jsonschema
from candidate_submit_compat import normalize_bound_app
from progress_notice import repeated_page_notice
from tool_page_policy_v2 import apply as apply_page, annotate, describe, decorate_schema, decode_integer, PublicArgumentError
from result_paging import decorate, page_text, reading_guard
from tokenizers import Tokenizer

ROOT = pathlib.Path(os.environ["CUJBENCH_ROOT_PATH"])
RUN = pathlib.Path(os.environ["CUJBENCH_RUN_DIR"])
SCENARIO = os.environ["CUJBENCH_SCENARIO_ID"]
REFERENCE_TOKENIZER=Tokenizer.from_file(str(pathlib.Path(os.environ['OPD_STUDENT'])/'tokenizer.json'))
REFERENCE_TOKENIZER.no_truncation()
os.environ["CUJBENCH_SCENARIOS_DIR"] = str(ROOT / "data/scenarios")
sys.path.insert(0, str(ROOT / "code/upstream"))
from fastapi.testclient import TestClient
from harness.server import app
import harness.tools as upstream_tools
from harness.root_cause_taxonomy import app_for_scenario,component_values,root_cause_type_values

client = TestClient(app)
def local_get(server_url, path, **params):
    response = client.get(path, params=params)
    if response.status_code != 200:
        raise RuntimeError("Snapshot evidence lookup failed")
    return response.json()
upstream_tools._get = local_get
tools = {tool.name: tool for tool in upstream_tools.make_tools(SCENARIO, "inprocess://snapshot")}
if os.environ.get("CUJBENCH_TEXT_ONLY") == "1":
    tools.pop("view_screenshot", None)

def original_schema(tool):
    properties = {}
    required = []
    for name, original in tool.inputs.items():
        prop = {key: value for key, value in original.items() if key != "nullable"}
        if original.get("nullable"):
            prop["type"] = [prop["type"], "null"]
        else:
            required.append(name)
        if prop.get("type") == "array" and "items" not in prop:
            prop["items"] = {"type": "string"}
        properties[name] = prop
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}

def schema(tool):
    spec=decorate(tool.name,decorate_schema(tool.name,original_schema(tool)),describe(tool.name,tool.description))[0]
    if tool.name=='submit_root_cause':
        spec['properties']['component']['enum']=list(component_values(app_for_scenario(SCENARIO)))
        spec['properties']['type']['enum']=list(root_cause_type_values())
        spec['properties']['layer']['enum']=['backend','infrastructure','frontend']
    return spec

def description(tool):
    return decorate(tool.name,decorate_schema(tool.name,original_schema(tool)),describe(tool.name,tool.description))[1]

def log(value):
    with (RUN / "tool_trace.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")

def handle(request):
    method = request.get("method")
    params = request.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "CUJBench-snapshot-tools", "version": "0.1.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [{"name": tool.name, "description": description(tool),
                "inputSchema": schema(tool),
                "annotations": {"readOnlyHint": tool.name != "submit_root_cause", "destructiveHint": False}}
                for tool in tools.values()]}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name not in tools:
            return {"content": [{"type": "text", "text": "Unknown evidence tool"}], "isError": True}
        started = time.monotonic()
        record = {"tool": name, "arguments": arguments}
        if name=='submit_root_cause':
            effective_arguments=dict(arguments)
            evidence=effective_arguments.get('evidence_ids')
            decode_error=False
            if isinstance(evidence,str):
                try:
                    decoded=json.loads(evidence)
                    if not isinstance(decoded,list):raise ValueError('Expected list')
                    effective_arguments['evidence_ids']=decoded
                    record['argument_normalization']='decode evidence_ids JSON string to list; existing scorer compatibility'
                except (ValueError,TypeError):decode_error=True
            spec=schema(tools[name])
            if set(effective_arguments)-set(spec['properties']):
                try:
                    effective_arguments,compat=normalize_bound_app(effective_arguments,app_for_scenario(SCENARIO),spec['properties'])
                    if compat['removed_redundant_app_keys']:record['candidate_app_compatibility']=compat
                except (ValueError,TypeError):record['candidate_app_compatibility_refused']=True
            errors=sorted(jsonschema.Draft202012Validator(spec).iter_errors(effective_arguments),key=lambda e:str(list(e.path)))
            problems=[{'path':'.'.join(map(str,e.path)) or '$','rule':e.validator,'expected':e.validator_value} for e in errors]
            for problem in problems:
                if problem['rule']=='additionalProperties':problem['unexpected_fields']=sorted(set(effective_arguments)-set(spec['properties']))
            if decode_error:problems.append({'path':'evidence_ids','rule':'legacy_json_encoding','expected':'an array of strings or legacy JSON text encoding such an array'})
            if problems:
                record.update(error_type='ArgumentSchemaValidationError',validation_errors=problems,seconds=round(time.monotonic()-started,4))
                log(record)
                return {'content':[{'type':'text','text':json.dumps({'error':'invalid_tool_arguments','tool':name,'problems':problems,
                    'instruction':'No submission was recorded. Remove unsupported fields or correct types according to the published schema and call the submission tool again within the existing request/time budget. The incident is already bound; do not supply an app field.'},ensure_ascii=False)}],'isError':True}
            record['requested_arguments']=dict(arguments)
            arguments=effective_arguments
        try:
            raw_arguments=dict(arguments)
            result_page=raw_arguments.pop('result_page',0) if name!='submit_root_cause' else 0
            requested_result_page=result_page
            result_page=decode_integer(result_page,'result_page',0)
            if isinstance(requested_result_page,str):record['result_page_lossless_decoding']=requested_result_page
            effective, policy = apply_page(name, raw_arguments)
            record.setdefault('requested_arguments',dict(arguments))
            record['arguments'] = effective
            record['page_policy'] = policy
            result = tools[name].forward(**effective)
            result = annotate(result, policy)
            if tools[name].output_type == "image":
                buffer = io.BytesIO()
                result.save(buffer, format="PNG")
                content = [{"type": "image", "data": base64.b64encode(buffer.getvalue()).decode(), "mimeType": "image/png"}]
                record["observation"] = {"image_size": list(result.size), "format": "PNG"}
            else:
                text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                if name!='submit_root_cause':
                    text, result_policy=page_text(text,result_page,RUN)
                    record['result_paging']=result_policy
                    history=[json.loads(line) for line in (RUN/'tool_trace.jsonl').read_text().splitlines()] if (RUN/'tool_trace.jsonl').exists() else []
                    record['effective_page_key']=json.dumps([name,effective,result_page],sort_keys=True,ensure_ascii=False)
                    notice=repeated_page_notice(name,effective,result_page,history)
                    if notice:
                        text+='\n\n'+json.dumps({'benchmark_controller_notice':notice},ensure_ascii=False)
                        record['progress_notice']=notice
                    text,denied=reading_guard(text,RUN,REFERENCE_TOKENIZER)
                    record['reading_allowance_denied']=denied
                else:text='Diagnosis submission recorded. The investigation is complete.'
                content = [{"type": "text", "text": text}]
                record["observation"] = text
            if name == "submit_root_cause":
                (RUN / "submission.json").write_text(json.dumps(tools[name]._submission, indent=2), encoding="utf-8")
            record["seconds"] = round(time.monotonic() - started, 4)
            log(record)
            return {"content": content, "isError": False}
        except PublicArgumentError as error:
            record.update(error_type='PublicArgumentValidationError',argument_field=error.field,expected=error.expected,seconds=round(time.monotonic()-started,4))
            log(record)
            return {'content':[{'type':'text','text':json.dumps({'error':'invalid_tool_argument','field':error.field,'expected':error.expected,'instruction':'Correct this public parameter within the existing budget; no evidence query was executed.'})}],'isError':True}
        except Exception as error:
            record["error_type"] = type(error).__name__
            record["seconds"] = round(time.monotonic() - started, 4)
            log(record)
            # Never expose local filenames or scenario IDs through exception messages.
            return {"content": [{"type": "text", "text": "Evidence tool failed: " + type(error).__name__}], "isError": True}
    raise ValueError("Unsupported MCP method")

for line in sys.stdin:
    try:
        request = json.loads(line)
        if "id" not in request:
            continue
        try:
            result = handle(request)
            response = {"jsonrpc": "2.0", "id": request["id"], "result": result}
        except Exception:
            response = {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32603, "message": "MCP request failed"}}
        print(json.dumps(response, ensure_ascii=False), flush=True)
    except Exception as error:
        print("MCP input error: " + type(error).__name__, file=sys.stderr, flush=True)
