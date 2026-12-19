"""Wire-only Responses/Chat conversion for the self-hosted deployment; no diagnostic heuristics."""
import json
import time
import uuid

def terminal_response_metadata(event):
    """Capture terminal usage, including output-budget exhaustion and failures."""
    if event.get("type") not in ("response.completed","response.incomplete","response.failed"):
        return None
    response=event.get("response") or {}
    return {"terminal_event":event["type"],"usage":response.get("usage"),
        "incomplete_details":response.get("incomplete_details")}

def content_parts(content):
    if isinstance(content,str):
        return [{"type":"text","text":content}]
    result=[]
    for part in content or []:
        kind=part.get("type")
        if kind in ("input_text","output_text","text"):
            result.append({"type":"text","text":part.get("text","")})
        elif kind in ("input_image","image_url"):
            image=part.get("image_url")
            value=image if isinstance(image,dict) else {"url":image}
            result.append({"type":"image_url","image_url":value})
        else:
            raise ValueError("Unsupported content part for Chat bridge: "+str(kind))
    return result

def text_only(parts):
    return "\n".join(part.get("text","") for part in parts if part.get("type")=="text")


# Only the isolated Qwen3.5-9B P0 rerun uses this module. No new prompt text or tools.
SINGLE_CALL_MODEL = "Qwen3.5-9B"
TOOL_END = "</tool_call>"

def single_call_request(body, request):
    """Stop decoding at the end of the first complete Qwen tool block.
    Keep the closing tag for the upstream tool parser. Never drop parsed calls.
    """
    if request.get("model") != SINGLE_CALL_MODEL or not request.get("tools"):
        return request
    if body.get("parallel_tool_calls") is not False:
        raise ValueError("P0 requires explicit parallel_tool_calls=false before conversion")
    if request.get("parallel_tool_calls", False) is not False:
        raise ValueError("Conflicting parallel_tool_calls override")
    if any(k in src for src in (body, request) for k in ("stop", "stop_token_ids", "no_stop_trim")):
        raise ValueError("Unexpected second stopping policy")
    request.update(parallel_tool_calls=False, stop=[TOOL_END], no_stop_trim=True)
    return request

def verify_single_response(data):
    """Raise BEFORE sending any tool to the agent if the service breaks the contract."""
    if data.get("model") != SINGLE_CALL_MODEL:
        raise ValueError("Unexpected model in isolated 9B response")
    choices = data.get("choices") or []
    if len(choices) != 1:
        raise ValueError("Unexpected number of choices")
    message = choices[0].get("message") or {}
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list) or len(calls) > 1:
        raise ValueError("Single-call policy violated; no tool may be executed")
    for key in ("reasoning", "reasoning_content", "content"):
        value = str(message.get(key) or "")
        if TOOL_END in value or ("<tool_call>" in value and choices[0].get("finish_reason") != "length"):
            raise ValueError("Unparsed tool block; verify the stopping policy")

def responses_to_chat(body, overrides, call_reasoning):
    messages=[]
    if body.get("instructions"):
        messages.append({"role":"system","content":body["instructions"]})
    pending_reasoning=""
    inputs=body.get("input",[])
    if isinstance(inputs,str): inputs=[{"role":"user","content":inputs}]
    for item in inputs:
        kind=item.get("type","message")
        if kind=="reasoning":
            pending_reasoning="\n".join(str(part.get("text","")) for part in (item.get("summary") or [])+(item.get("content") or []))
        elif kind=="message":
            role=item.get("role","user")
            if role=="developer":role="system"
            parts=content_parts(item.get("content",""))
            content=text_only(parts) if all(part["type"]=="text" for part in parts) else parts
            messages.append({"role":role,"content":content})
        elif kind=="function_call":
            call_id=item["call_id"]
            call={"id":call_id,"type":"function","function":{"name":item["name"],"arguments":item.get("arguments","{}")}}
            if messages and messages[-1]["role"]=="assistant":
                message=messages[-1]
            else:
                message={"role":"assistant","content":None}
                messages.append(message)
            message.setdefault("tool_calls",[]).append(call)
            thought=pending_reasoning or call_reasoning.get(call_id,"")
            if thought:message["reasoning_content"]=thought
            pending_reasoning=""
        elif kind=="function_call_output":
            output=item.get("output","")
            parts=content_parts(output)
            images=[part for part in parts if part["type"]=="image_url"]
            text=text_only(parts)
            messages.append({"role":"tool","tool_call_id":item["call_id"],
                "content":text or ("Snapshot image returned." if images else "")})
            if images:
                messages.append({"role":"user","content":[
                    {"type":"text","text":"The following image is the result of the preceding snapshot tool call."},*images]})
        else:
            raise ValueError("Unsupported Responses input item for Chat bridge: "+str(kind))
    ordered=[]
    for message in messages:
        if ordered and message['role']=='system' and ordered[-1]['role']=='system':
            ordered[-1]={**ordered[-1],'content':ordered[-1]['content']+'\n\n'+message['content']}
        else:ordered.append(message)
    messages=ordered
    request={"model":body["model"],"messages":messages,"stream":False,
        "max_tokens":body["max_output_tokens"],"temperature":body.get("temperature",0)}
    if body.get("tools"):
        request["tools"]=[{"type":"function","function":{"name":tool["name"],
            "description":tool.get("description",""),"parameters":tool["parameters"]}} for tool in body["tools"]]
        choice=body.get('tool_choice','auto')
        if isinstance(choice,dict) and choice.get('type')=='function':
            choice={'type':'function','function':{'name':choice['name']}}
        request["tool_choice"]=choice
    request.update(overrides)
    return single_call_request(body, request)

def chat_response_to_sse(data, call_reasoning):
    verify_single_response(data)
    choice=(data.get("choices") or [None])[0]
    if not choice:raise ValueError("Chat response has no choices")
    message=choice.get("message") or {}
    thought=message.get("reasoning_content") or message.get("reasoning") or ""
    content=message.get("content") or ""
    if not isinstance(content,str):content=text_only(content_parts(content))
    suffix=uuid.uuid4().hex
    output=[]
    if thought:
        output.append({"type":"reasoning","id":"rs_"+suffix,"summary":[{"type":"summary_text","text":thought}],"status":"completed"})
    for index,call in enumerate(message.get("tool_calls") or []):
        fn=call.get("function") or {}
        call_id=call.get("id") or "call_"+suffix+"_"+str(index)
        arguments=fn.get("arguments","{}")
        if not isinstance(arguments,str):arguments=json.dumps(arguments,ensure_ascii=False)
        output.append({"type":"function_call","id":"fc_"+suffix+"_"+str(index),"call_id":call_id,
            "name":fn.get("name",""),"arguments":arguments,"status":"completed"})
        if thought:call_reasoning[call_id]=thought
    if content:
        output.append({"type":"message","id":"msg_"+suffix,"role":"assistant","status":"completed",
            "content":[{"type":"output_text","text":content,"annotations":[]}]})
    raw=data.get("usage")
    usage=None
    if isinstance(raw,dict):
        usage={}
        for original,normalized in [("prompt_tokens","input_tokens"),("completion_tokens","output_tokens"),("total_tokens","total_tokens")]:
            if raw.get(original) is not None:usage[normalized]=raw[original]
        if raw.get("prompt_tokens_details") is not None:
            usage["input_tokens_details"]=raw["prompt_tokens_details"]
        details=raw.get("completion_tokens_details") or {}
        if "reasoning_tokens" not in details and raw.get("reasoning_tokens") is not None:
            details={**details,"reasoning_tokens":raw["reasoning_tokens"]}
        if details:
            usage["output_tokens_details"]=details
    response={"id":"resp_bridge_"+suffix,"object":"response","created_at":int(time.time()),
        "model":data.get("model"),"status":"incomplete" if choice.get("finish_reason")=="length" else "completed",
        "output":output,"usage":usage}
    events=[{"type":"response.created","response":{**response,"status":"in_progress","output":[]}}]
    for index,item in enumerate(output):
        events.append({"type":"response.output_item.added","output_index":index,"item":item})
        events.append({"type":"response.output_item.done","output_index":index,"item":item})
    events.append({"type":"response.completed","response":response})
    return "".join("data: "+json.dumps(event,ensure_ascii=False)+"\n\n" for event in events),{
        "chat_finish_reason":choice.get("finish_reason"),"reasoning_chars_observed":len(thought),
        "provider_usage":raw,"returned_model":data.get("model")}
