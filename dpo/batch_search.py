"""Find the largest stable DPO micro-batch before a paid run.

The probe is injected so unit tests do not need a GPU. On a real run the
trainer supplies a forward-and-backward probe that uses live pairs.
"""

from __future__ import annotations

from collections.abc import Callable

Probe = Callable[[int], bool]

def search_max_batch(
    probe: Probe,
    *,
    start: int = 1,
    max_try: int = 64,
) -> dict:
    """Double until the probe fails, then binary-search the last success.

    ``probe(batch_size)`` must return True when that size is stable and
    False on OOM or another allocation failure. It must not raise on OOM.
    A probe that cannot even run batch size 1 raises.
    """
    if start < 1 or max_try < start:
        raise ValueError("batch search bounds are invalid")

    tried: list[tuple[int, bool]] = []

    def run(size: int) -> bool:
        ok = bool(probe(size))
        tried.append((size, ok))
        return ok

    if not run(start):
        raise RuntimeError(f"DPO batch size {start} is not stable")

    low = start
    size = start
    while size < max_try:
        nxt = min(size * 2, max_try)
        if nxt == size:
            break
        if run(nxt):
            low = nxt
            size = nxt
            continue
        high = nxt
        while low + 1 < high:
            mid = (low + high) // 2
            if run(mid):
                low = mid
            else:
                high = mid
        return {
            "batch_size": low,
            "max_try": max_try,
            "tried": tried,
        }

    return {"batch_size": low, "max_try": max_try, "tried": tried}

def is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    if "OutOfMemory" in name:
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text
