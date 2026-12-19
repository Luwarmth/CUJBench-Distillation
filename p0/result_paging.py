"""Lossless result text paging with an explicit cursor and source checksum."""
import hashlib,json,os
from tool_page_policy_v2 import PublicArgumentError
PAGE_CHARS=8192
def decorate(name,schema,description):
    if name=='submit_root_cause':
        description=description.replace('You MUST call this tool before calling final_answer(). Never call final_answer() without first calling submit_root_cause().',
            'Call this tool to record your final diagnosis before ending the investigation.')
        description=description.replace("After calling this, call final_answer(answer='<one sentence summary>') to conclude.",
            'A valid submission concludes this run immediately; no further tool call is required.')
        if 'final_answer' in description:raise ValueError('Unresolved nonexistent-tool reference')
        return schema,description
    schema['properties']['result_page']={'type':'integer','minimum':0,'default':0,
        'description':'Page of the text returned by this exact query. Start at0; if result_paging.next_page is non-null, repeat identical arguments with result_page set to next_page. Distinct from record offset.'}
    description+=(' Large text results are losslessly paged at8192 Unicode characters. result_page defaults to0. '
        'Follow result_paging.next_page with otherwise identical arguments to read remaining fragments; fragments may split JSON. '
        'Do not infer absent evidence from the first fragment. The source_sha256 identifies the complete unchanged result.')
    return schema,description
def page_text(text,page,run):
    if type(page) is not int or page<0:raise ValueError('result_page must be a nonnegative integer')
    total=max(1,(len(text)+PAGE_CHARS-1)//PAGE_CHARS)
    if page>=total:raise PublicArgumentError('result_page','an integer from 0 through '+str(total-1))
    checksum=hashlib.sha256(text.encode()).hexdigest()
    folder=run/'tool_result_sources';folder.mkdir(exist_ok=True)
    path=folder/(checksum+'.txt')
    if not path.exists():path.write_text(text,encoding='utf-8')
    metadata={'page':page,'total_pages':total,'next_page':page+1 if page+1<total else None,
        'source_characters':len(text),'page_characters':PAGE_CHARS,'source_sha256':checksum}
    if total==1:return text,metadata
    fragment=text[page*PAGE_CHARS:(page+1)*PAGE_CHARS]
    return json.dumps({'result_paging':metadata,'text_fragment':fragment},ensure_ascii=False),metadata
def reading_guard(observation,run,tokenizer):
    """Reserve room for submission. Report unavailable evidence explicitly, never silently clip it."""
    path=run/'reading_allowance.json'
    if not path.exists():return observation,False
    state=json.loads(path.read_text());cost=len(tokenizer.encode(observation,add_special_tokens=False).ids)+128
    if state['remaining_tokens']<cost:
        state['evidence_reserved']=True;denied=True
        result='Reading allowance is reserved for final submission. Use evidence already obtained and call mcp__cujbench__submit_root_cause.'
        state['remaining_tokens']=max(0,state['remaining_tokens']-len(tokenizer.encode(result,add_special_tokens=False).ids)-128)
    else:state['remaining_tokens']-=cost;result=observation;denied=False
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(state));os.replace(temporary,path)
    return result,denied
