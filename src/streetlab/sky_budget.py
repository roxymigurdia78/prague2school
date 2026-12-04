"""One shared wall-time budget for sky preparation and fine residual checks."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import time

from streetlab.cleanup_convergence import save


class SkyTimeLimit(RuntimeError):
    pass


_ACTIVE = ContextVar('sky_cleanup_budget', default=None)


def expired():
    value = _ACTIVE.get()
    return value is not None and time.monotonic() >= value['deadline']


def checkpoint():
    if expired():
        raise SkyTimeLimit('空の処理時間の上限に達しました。')


def request_timeout(maximum=180):
    """Bound individual requests to the remaining shared preparation allowance."""
    checkpoint()
    value=_ACTIVE.get()
    return maximum if value is None else max(.01,min(maximum,value['deadline']-time.monotonic()))


@contextmanager
def reserve_tail(fraction=.45, maximum_seconds=1200):
    """Leave part of an existing deadline for the residual inspection stage.

    The child deadline is earlier than its parent. Restoring the parent never
    grants a new budget, so preparation keeps its single wall-time ceiling.
    """
    outer=_ACTIVE.get()
    if outer is None:
        yield
        return
    if not 0<fraction<1 or maximum_seconds<=0:
        raise ValueError('Invalid residual inspection reserve')
    available=max(0,outer['deadline']-time.monotonic())
    reserved=min(maximum_seconds,available*fraction)
    token=_ACTIVE.set({'deadline':outer['deadline']-reserved})
    print(f'空の残骸確認用に {reserved/60:.1f} 分を確保します。',flush=True)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


@contextmanager
def limit(minutes, record=None):
    if minutes is None:
        yield
        return
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not math.isfinite(minutes) or minutes <= 0:
        raise ValueError('空の処理時間を0より大きい分数で指定してください。')
    start = time.monotonic()
    wall = time.time()
    state = {'schema': 'streetlab/sky-time-budget/v1', 'limit_minutes': minutes,
             'started_at': wall, 'deadline_at': wall + minutes * 60, 'status': 'active'}
    token = _ACTIVE.set({'deadline': start + minutes * 60})
    if record:
        save(record, state)
    print(f'空の処理時間上限: {minutes:g} 分', flush=True)
    failed = False
    try:
        yield
    except Exception:
        failed = True
        raise
    finally:
        state.update(elapsed_seconds=max(0, time.monotonic() - start),
                     status='error' if failed else 'time_limit' if expired() else 'complete')
        if record:
            save(record, state)
        _ACTIVE.reset(token)
