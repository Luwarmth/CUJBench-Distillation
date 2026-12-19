"""Bounded paging with logged, lossless integer-string compatibility."""
import copy,json,re
CAPS={'get_traces':1,'get_frontend_spans':1,'get_network_requests':5,'search_logs':5}

class PublicArgumentError(ValueError):
    def __init__(self,field,expected):
        self.field=field;self.expected=expected
        super().__init__(field+' must be '+expected)

def decode_integer(value,field,minimum):
    if isinstance(value,str) and re.fullmatch(r'[+-]?[0-9]+',value) and len(value)<=64:
        value=int(value)
    if type(value) is not int or value<minimum:
        raise PublicArgumentError(field,'an integer >= '+str(minimum)+' (a decimal integer string is also accepted losslessly)')
    return value

def apply(name,args):
    effective=dict(args)
    if name not in CAPS:return effective,None
    requested=args.get('limit');offset=args.get('offset');decoded={}
    limit=CAPS[name] if requested is None else decode_integer(requested,'limit',1)
    start=0 if offset is None else decode_integer(offset,'offset',0)
    for field,value in (('limit',requested),('offset',offset)):
        if isinstance(value,str):decoded[field]=value
    effective['limit']=min(limit,CAPS[name]);effective['offset']=start
    return effective,dict(requested_limit=requested,effective_limit=effective['limit'],max_page_size=CAPS[name],offset=start,lossless_integer_string_decoding=decoded)

def describe(name,description):
    if name not in CAPS:return description
    return description+(' Bounded-page protocol v4: maximum '+str(CAPS[name])+' record(s) per response. '
        'Omitted or larger limits use this maximum. The response page_policy states effective limit and next_offset. '
        'Use integer offset to retrieve later pages; decimal integer strings are decoded losslessly and logged. '
        'A page is not the complete evidence corpus.')

def decorate_schema(name,schema):
    schema=copy.deepcopy(schema)
    if name in CAPS:
        schema['properties']['limit']['default']=CAPS[name]
        schema['properties']['limit']['description']+=(' Maximum effective page size '+str(CAPS[name])+'. Decimal integer strings are accepted as serialization compatibility.')
        schema['properties']['offset']['description']+=' Decimal integer strings are accepted as serialization compatibility.'
    return schema

def annotate(result,policy):
    if policy is None:return result
    was_string=isinstance(result,str);parsed=json.loads(result) if was_string else copy.deepcopy(result)
    assert isinstance(parsed,dict) and 'page_policy' not in parsed
    count=parsed.get('count');total=parsed.get('total')
    assert type(count) is int and type(total) is int and 0<=count<=policy['effective_limit']
    details=dict(policy);details['returned_count']=count;next_offset=policy['offset']+count
    details['next_offset']=next_offset if count>0 and next_offset<total else None
    parsed['page_policy']=details
    return json.dumps(parsed,ensure_ascii=False) if was_string else parsed
