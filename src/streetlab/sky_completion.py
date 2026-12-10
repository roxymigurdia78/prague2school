"""Keep a completed geometry checkpoint distinct from a verified open sky."""


def sky_verified(record):
    residual = record.get('residual_cleanup') or {}
    return (residual.get('finished') is True
            and residual.get('termination_reason') == 'clear'
            and residual.get('sky_verified') is True
            and residual.get('needs_review') is False)


def result_needs_sky_audit(result):
    """Identify the legacy resume bug, allowing explicitly bounded preparation.

    A timeout or a deferred audit is an intentional partial result. An absent residual
    result after successful base cleanup is not evidence of a completed audit.
    """
    preparation = result.get('preparation_summary') or {}
    if preparation.get('manual_preparation_skip') is True:
        return False
    cleanup = result.get('cleanup_summary') or {}
    if not cleanup:
        return False
    reason=cleanup.get('residual_termination_reason')
    if reason=='clear':
        return cleanup.get('sky_verified') is not True
    if reason in {'time_limit', 'audit_incomplete'}:
        return False
    if reason:
        return True
    if cleanup.get('termination_reason') == 'time_limit':
        return False
    if (preparation.get('sky_review_incomplete') is True
            and 'cleanup' in (preparation.get('limited_steps') or [])):
        return False
    return True
