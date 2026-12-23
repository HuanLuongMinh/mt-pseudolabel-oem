"""Session time-limit decision of RunContext.should_stop with simulated clocks (machine-speed independent)."""
import logging
import time
from types import SimpleNamespace

from mt_oem.engine.dist import DistInfo
from mt_oem.engine.run_context import RunContext


def _ctx(hours=11.0, safety_min=20.0, elapsed_s=0.0, s_iter=0.5, eval_s=None, ckpt_s=30.0):
    c = object.__new__(RunContext)
    c.a = SimpleNamespace(max_session_hours=hours, safety_min=safety_min)
    c.di, c.main, c.trial, c.stop_signal = DistInfo(), True, False, False
    c.logger = logging.getLogger('test_session')
    c.session_start = time.time() - elapsed_s
    c.iter_times = [s_iter] * 50
    c.last_eval_s, c.last_ckpt_s = eval_s, ckpt_s
    return c


H = 3600.0
LIMIT = 11 * H - 20 * 60       # 11 h minus the 20 min margin


def test_far_from_limit_continues():
    assert not _ctx(elapsed_s=2 * H).should_stop(100, next_is_eval=False)


def test_stops_when_next_iteration_would_cross_the_limit():
    assert not _ctx(elapsed_s=LIMIT - 60).should_stop(100, next_is_eval=False)      # 60 s left > 0.5 + 30 s
    assert _ctx(elapsed_s=LIMIT - 20).should_stop(100, next_is_eval=False)          # 20 s left < 0.5 + 30 s


def test_next_eval_counts_its_duration():
    # 200 s left: one iteration + ckpt fits, but not iteration + ckpt + a 63 s ... 300 s eval
    assert not _ctx(elapsed_s=LIMIT - 200, eval_s=63).should_stop(1999, next_is_eval=True)
    assert _ctx(elapsed_s=LIMIT - 200, eval_s=300).should_stop(1999, next_is_eval=True)
    assert _ctx(elapsed_s=LIMIT - 200, eval_s=None).should_stop(1999, next_is_eval=True)   # unknown -> 300 s guess
    assert not _ctx(elapsed_s=LIMIT - 200, eval_s=None).should_stop(1998, next_is_eval=False)


def test_signal_and_trial():
    c = _ctx(elapsed_s=0)
    c.stop_signal = True
    assert c.should_stop(5, False)                     # SIGTERM flag -> stop at the next iteration
    t = _ctx(elapsed_s=12 * H)
    t.trial = True
    assert not t.should_stop(5, False)                 # TRIAL never stops for the session clock
    assert not _ctx(hours=0, elapsed_s=99 * H).should_stop(5, False)   # max_session_hours 0 = no limit
