"""Count a rendered, pinned Qwen9B chat template, never JSON wire serialization."""
import copy,json
from response_transport import responses_to_chat
from transformers import AutoTokenizer
import os
MODEL=os.environ['OPD_STUDENT']
def load_tokenizer():return AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
def clean_tool_output(value):
    if not isinstance(value,str) or not value.startswith('Wall time:') or '\nOutput:\n' not in value:return value
    payload=value.split('\nOutput:\n',1)[1]
    try:content=json.loads(payload)
    except ValueError:return value
    if not isinstance(content,list) or not all(isinstance(p,dict) and p.get('type')=='text' and isinstance(p.get('text'),str) for p in content):
        raise ValueError('Unexpected non-text MCP output wrapper; refusing silent loss')
    return '\n'.join(p['text'] for p in content)
def normalize_inputs(items):
    items=copy.deepcopy(items)
    for item in items:
        if item.get('type')=='function_call_output':item['output']=clean_tool_output(item.get('output',''))
        if item.get('type') in ['compaction','compaction_summary']:raise ValueError('Automatic compaction is forbidden')
    return items
def reference_chat(body,call_reasoning):
    body=copy.deepcopy(body);body['input']=normalize_inputs(body.get('input',[]))
    chat=responses_to_chat(body,{},call_reasoning)
    for message in chat['messages']:
        for call in message.get('tool_calls') or []:
            fn=call['function']
            if isinstance(fn.get('arguments'),str):fn['arguments']=json.loads(fn['arguments'])
    return chat
def prefix_count(body,tokenizer,call_reasoning,thinking=False):
    chat=reference_chat(body,call_reasoning)
    return len(tokenizer.apply_chat_template(chat['messages'],tools=chat.get('tools',[]),tokenize=True,
        return_dict=False,add_generation_prompt=True,enable_thinking=thinking))
