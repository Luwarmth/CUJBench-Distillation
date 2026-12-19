"""Snapshot pagination advice keyed by the effective query and exact page."""
import json

def repeated_page_notice(tool,effective_arguments,result_page,history):
    if tool=='submit_root_cause':return None
    key=json.dumps([tool,effective_arguments,result_page],sort_keys=True,ensure_ascii=False)
    previous=[r for r in history[-12:] if not r.get('error_type') and r.get('effective_page_key')==key]
    if len(previous)<2:return None
    return dict(kind='repeated_effective_snapshot_page',prior_matches_in_last_12=len(previous),
        instruction=('This exact effective query and page has already been returned at least twice. '
        'The snapshot is static. Repeating this page does not add evidence. If the result is incomplete, '
        'follow result_paging.next_page using the same other arguments; to read another record, use the '
        'reported next_offset. Increasing limit above the published cap does not read more records. '
        'Choose a different relevant query if needed, or submit your best-supported diagnosis when ready. '
        'This notice does not mean the cause has been established.'))
