"""CPU-side prompt-batch search for the phase-1 memory probe.

The GPU step stays in ``ops/modal_grpo_phase1.py``. This module only chooses
the next size. A size that fits and then misses the memory headroom on the
confirmation call is rejected. Powers of two are the doubling schedule, not
the set of legal sizes. This module does not import Modal and does not
change the GRPO update.
"""

from __future__ import annotations

from typing import Any, Callable

class TrainBatchProbeError(RuntimeError):
    """No prompt batch kept the memory headroom."""

class TrainBatchProbeStopped(RuntimeError):
    """External stop during the search. Not a failed size."""

def release_probe_grads(module) -> None:
    """Drop gradients left by a probe backward.

    The probe calls the train step with ``optimizer=None``, so that step
    does not zero ``.grad``. The first real step does, before its backward.
    The leftover tensors are extra peak memory. They are not part of the update.
    """
    zero = getattr(module, "zero_grad", None)
    if zero is None:
        return
    zero(set_to_none=True)

def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name in {"MemoryError", "OutOfMemoryError"}:
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text or "cuda out of memory" in text

def _step_down(n: int) -> int:
    """Next smaller candidate after a confirmation miss. Logarithmic, not 1."""
    if n <= 1:
        return 0
    if n <= 4:
        return n - 1
    return (n * 3) // 4

def search_prompt_batch(
    try_fn: Callable[[int], dict[str, Any]],
    *,
    max_size: int,
    start: int = 1,
    should_stop: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Largest prompt batch whose confirmation call still has headroom.

    ``try_fn(n)`` returns a dict with ``headroom_ok``. An out-of-memory
    exception is a miss. Any other exception propagates. The returned size
    is one whose confirmation call kept headroom, unless an external stop
    ends the search after a passing search measurement and before that
    confirmation.
    """
    if max_size < 1:
        raise ValueError("max_size must be >= 1")
    attempts: list[dict[str, Any]] = []
    search_pass: dict[int, dict[str, Any]] = {}
    failed: set[int] = set()

    def stop_reason() -> str | None:
        if should_stop is None:
            return None
        reason = should_stop()
        return reason or None

    def measure(n: int, role: str) -> dict[str, Any] | None:
        reason = stop_reason()
        if reason:
            raise TrainBatchProbeStopped(reason)
        try:
            result = try_fn(n)
        except TrainBatchProbeStopped:
            raise
        except Exception as exc:
            if not _is_oom(exc):
                raise
            attempts.append(
                {
                    "prompt_batch": n,
                    "role": role,
                    "ok": False,
                    "headroom_ok": False,
                    "oom": True,
                    "error": type(exc).__name__,
                }
            )
            failed.add(n)
            search_pass.pop(n, None)
            return None
        if not isinstance(result, dict) or "headroom_ok" not in result:
            raise TrainBatchProbeError("try_fn must return a dict with headroom_ok")
        headroom_ok = bool(result["headroom_ok"])
        record = {
            "prompt_batch": n,
            "role": role,
            "ok": headroom_ok,
            "headroom_ok": headroom_ok,
            "oom": False,
        }
        for key, value in result.items():
            if key not in record:
                record[key] = value
        attempts.append(record)
        if headroom_ok:
            if role == "search":
                search_pass[n] = result
            failed.discard(n)
            return result
        failed.add(n)
        search_pass.pop(n, None)
        return None

    def largest(limit: int) -> int:
        lo_ok = 0
        hi = max(1, min(start, limit))
        failed_at: int | None = None
        while hi <= limit:
            if hi in failed:
                failed_at = hi
                break
            if hi in search_pass:
                lo_ok = hi
            else:
                got = measure(hi, "search")
                if got is None:
                    failed_at = hi
                    break
                lo_ok = hi
            nxt = hi * 2
            if nxt > limit:
                if hi < limit and limit not in failed and limit not in search_pass:
                    got = measure(limit, "search")
                    if got is None:
                        failed_at = limit
                    else:
                        lo_ok = limit
                elif hi < limit and limit in search_pass:
                    lo_ok = limit
                break
            hi = nxt
        if failed_at is not None and lo_ok + 1 < failed_at:
            low = lo_ok + 1
            high = failed_at - 1
            while low <= high:
                mid = (low + high) // 2
                if mid in failed:
                    high = mid - 1
                    continue
                if mid in search_pass:
                    lo_ok = mid
                    low = mid + 1
                    continue
                got = measure(mid, "search")
                if got is None:
                    high = mid - 1
                else:
                    lo_ok = mid
                    low = mid + 1
        return lo_ok

    confirmed: int | None = None
    confirmed_result: dict[str, Any] | None = None
    stopped: str | None = None
    limit = max_size
    try:
        while limit >= 1:
            chosen = largest(limit)
            if chosen < 1:
                break
            got = measure(chosen, "confirm")
            if got is not None and got.get("headroom_ok"):
                confirmed = chosen
                confirmed_result = got
                break
            failed.add(chosen)
            search_pass.pop(chosen, None)
            limit = _step_down(chosen)
    except TrainBatchProbeStopped as exc:
        stopped = str(exc)

    if confirmed is not None and confirmed_result is not None:
        extra = {k: v for k, v in confirmed_result.items() if k not in {"headroom_ok", "prompt_batch"}}
        return {
            "prompt_batch": confirmed,
            "headroom_ok": True,
            "attempts": attempts,
            "confirm": {
                "prompt_batch": confirmed,
                "headroom_ok": True,
                "skipped": False,
                **extra,
            },
        }
    if stopped is not None:
        usable = [n for n in search_pass if n not in failed]
        if not usable:
            raise TrainBatchProbeError(
                f"train max-batch probe stopped before any size fit ({stopped})"
            )
        chosen = max(usable)
        return {
            "prompt_batch": chosen,
            "headroom_ok": True,
            "stopped": stopped,
            "attempts": attempts,
            "confirm": {
                "prompt_batch": chosen,
                "headroom_ok": True,
                "skipped": True,
                "reason": stopped,
            },
        }
    raise TrainBatchProbeError(
        "GRPO train max-batch probe had no size whose confirmation kept the memory headroom. "
        "Not falling back to another GPU."
    )
