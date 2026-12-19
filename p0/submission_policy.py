"""Candidate staged controller. Public budgets and syntax only; never uses labels."""
SUBMIT='mcp__cujbench__submit_root_cause'

def apply_submission_policy(body,turn,max_turns,reading_reserved=False,
                            investigation_turns=None,force_finalization=False,
                            finalization_reason=None):
    investigation_turns=max_turns-2 if investigation_turns is None else investigation_turns
    final=force_finalization or reading_reserved or turn>investigation_turns
    metadata={'controller_stage':'submission' if final else 'investigation'}
    if final:
        body['tools']=[t for t in body['tools'] if t['name']==SUBMIT]
        if len(body['tools'])!=1:raise ValueError('Submission tool inventory mismatch')
        reason=finalization_reason or ('reading_reservation' if reading_reserved else 'investigation_request_cap')
        text=('The investigation stage has ended ('+reason+'). Only the submission tool is available. '
              'Submit your own best-supported diagnosis using the evidence already read. '
              'If the previous submission had a public format error, correct only that format; '
              'do not request more evidence. State uncertainty in the explanation. '
              'A prose response does not record a diagnosis. This phase has at most two model requests, '
              'shared with all prior submission-phase requests. No labels or correctness feedback are provided.')
        body['input'].append({'role':'user','content':[{'type':'input_text','text':text}]})
        metadata.update(submission_only_phase=True,controller_notice=text,controller_notice_role='user',
                        controller_notice_position='last_input_message',finalization_reason=reason)
    metadata['effective_tool_names']=[t['name'] for t in body['tools']]
    return metadata
