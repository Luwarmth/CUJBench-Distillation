"""Candidate-only lossless normalization of a redundant, exactly bound app name.

The caller must still validate the result with the published argument schema.
This module is not installed in any frozen or currently running experiment.
"""
from copy import deepcopy


def normalize_bound_app(arguments, bound_app, allowed_properties):
    if not isinstance(arguments, dict):
        raise TypeError('Tool arguments must be an object')
    if not isinstance(bound_app, str) or not bound_app:
        raise ValueError('An explicit incident-bound app is required')
    extra = set(arguments) - set(allowed_properties)
    if extra - {'app', 'app_name'}:
        raise ValueError('Undeclared non-app arguments remain invalid')
    for key in extra:
        if arguments[key] != bound_app:
            raise ValueError('The redundant app does not exactly match the incident binding')
    normalized = deepcopy(arguments)
    for key in extra:
        del normalized[key]
    return normalized, dict(removed_redundant_app_keys=sorted(extra), bound_app=bound_app,
                            required_followup='Validate normalized arguments with the original published schema')
