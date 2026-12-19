"""Turn-level capture before parsing. Sampling has no ground truth or teacher input."""
import copy
import json
import re
import uuid
import torch
from .core import Turn
from p0.submission_policy import SUBMIT

MODEL = "Qwen3.5-9B"
CLOSE = "</tool_call>"


def render(tokenizer, request):
    if request["model"] != MODEL or request.get("parallel_tool_calls") is not False:
        raise ValueError("Wrong student or parallel calls enabled")
    if request.get("chat_template_kwargs", {}).get("enable_thinking") is not False:
        raise ValueError("Thinking must be off")
    if request.get("stop") != [CLOSE] or request.get("no_stop_trim") is not True:
        raise ValueError("Single-call policy missing")
    messages = copy.deepcopy(request["messages"])
    for m in messages:
        for c in m.get("tool_calls") or []:
            fn = c["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
    return tokenizer.apply_chat_template(
        messages, tools=request["tools"], enable_thinking=False,
        add_generation_prompt=True, tokenize=True, return_dict=False)


def parse(text, tools, truncated=False):
    """Parse a single Qwen XML call, retaining original generated IDs separately."""
    if text.count("<tool_call>") > 1 or text.count(CLOSE) > 1:
        raise ValueError("Multiple calls in one turn")
    if "<tool_call>" not in text or (truncated and CLOSE not in text):
        return {"content": text}
    before, raw = text.split("<tool_call>")
    m = re.fullmatch(r"\s*<function=([\w.-]+)>(.*?)</function>\s*</tool_call>\s*", raw, re.S)
    if not m:
        raise ValueError("Unparsed tool call")
    name, body = m.groups()
    schema = next((s["function"]["parameters"] for s in tools
                   if s["function"]["name"] == name), {})
    values = {}
    while body.strip():
        part = re.match(r"\s*<parameter=([\w.-]+)>(.*?)</parameter>", body, re.S)
        if not part or part[1] in values:
            raise ValueError("Ambiguous argument")
        key, value = part.groups()
        value = value.strip("\n")
        typ = schema.get("properties", {}).get(key, {}).get("type")
        if typ != "string":
            try:
                value = json.loads(value)
            except ValueError:
                pass  # let the tool return the public validation error
        values[key] = value
        body = body[part.end():]
    fn = dict(name=name, arguments=json.dumps(values, ensure_ascii=False))
    call = dict(type="function", id="call_"+uuid.uuid4().hex, function=fn)
    return dict(content=before.strip() or None, tool_calls=[call])


class LogCapture:
    """Only retain the current vocabulary vector. Gather the selected ID on the next step."""
    def __init__(self):
        self.logps = []
        self.last = None

    def flush(self, ids):
        if self.last is not None:
            self.logps.append(self.last[0, ids[0, -1].to(self.last.device)].item())
            self.last = None

    def __call__(self, input_ids, scores):
        self.flush(input_ids)
        self.last = scores.detach().float().log_softmax(-1)
        return scores


@torch.no_grad()
def decode(model, prefix, maximum, eos, training):
    from transformers import GenerationConfig
    model.eval()
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([prefix], device=device)
    options = dict(max_new_tokens=maximum, do_sample=training, use_cache=True,
                   pad_token_id=eos[0], eos_token_id=eos, return_dict_in_generate=False)
    if training:
        options.update(temperature=1.0, top_p=1.0, top_k=0)
    recorder = LogCapture()
    # Transformers fills unset options from the checkpoint (e.g. repetition
    # penalties). Isolate that fallback for this serial generation call.
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    saved = base.generation_config
    try:
        base.generation_config = GenerationConfig()
        answer = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            generation_config=GenerationConfig(**options),
            logits_processor=[recorder] if training else [], logits_to_keep=1)
    finally:
        base.generation_config = saved
    recorder.flush(answer)
    response = answer[0, len(prefix):].tolist()
    return response, recorder.logps


def segments(response, message, opening, stops):
    """Partition the actual IDs, including prose before a call. Never re-tokenize the output."""
    n = len(response)
    calls = message.get("tool_calls")
    if calls:
        offset = response.index(opening)
        category = "submit" if calls[0]["function"]["name"] == SUBMIT else "tool"
        return ([("text", offset)] if offset else []) + [(category, n-offset)]
    stop = int(response[-1] in stops)
    spans = [("text", n-stop)] if n > stop else []
    return spans + ([("stop", 1)] if stop else [])


def make_callback(model, tok, case, step, limit, training, turns, *, generator=decode):
    markers = ("<|im_end|>", "<|endoftext|>", CLOSE)
    ids = [tok.convert_tokens_to_ids(x) for x in markers]
    if len(set(ids))!=3 or any(i is None or tok.encode(s,add_special_tokens=False)!=[i]
                               for i,s in zip(ids,markers)):
        raise ValueError("Missing Qwen stopping tokens")
    opening, = tok.encode("<tool_call>", add_special_tokens=False)

    def respond(req, budget):
        prefix = render(tok, req)
        if len(prefix) != budget:
            raise ValueError("P0 prefix count mismatch")
        max_new = req["max_tokens"]
        if len(prefix)+max_new > limit:
            raise ValueError("Insufficient context, refusing silent truncation")
        y, logps = generator(model, prefix, max_new, ids, training)
        if not y or len(y)>max_new or any(i<0 or i>=len(tok) for i in y):
            raise ValueError("Invalid response length or token outside the readable vocabulary")
        if any(i in ids for i in y[:-1]):
            raise ValueError("Unexpected tokens after the first stopping token")
        ended = y[-1] in ids
        content = tok.decode(y[:-1] if y[-1] in ids[:2] else y, skip_special_tokens=False)
        msg = parse(content, req["tools"], not ended)
        if training:
            turn = Turn(prefix, y, logps, step, case, segments=segments(y, msg, opening, ids[:2]))
            turn.check(step, limit)
            turns.append(turn)
        reason = "tool_calls" if msg.get("tool_calls") else ("stop" if ended else "length")
        return dict(model=MODEL, choices=[dict(message=msg, finish_reason=reason)],
                    usage=dict(prompt_tokens=len(prefix), completion_tokens=len(y),
                               total_tokens=len(prefix)+len(y)))
    return respond
