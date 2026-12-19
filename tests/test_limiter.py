import pytest

from alignment.router.limits import DailyBudgetExceeded, RateLimiter, estimate_tokens

class Clock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

def test_rpm_waits_for_the_next_window():
    clock = Clock()
    limiter = RateLimiter(rpm=2, tpm=10_000, rpd=100, clock=clock.time, sleeper=clock.sleep)
    limiter.acquire(10)
    limiter.acquire(10)
    limiter.acquire(10)
    assert clock.now >= 60

def test_tpm_waits_when_the_estimate_does_not_fit():
    clock = Clock()
    limiter = RateLimiter(rpm=100, tpm=50, rpd=100, clock=clock.time, sleeper=clock.sleep)
    limiter.acquire(30)
    limiter.acquire(30)
    assert clock.now >= 60

def test_rpd_stops_the_process_window():
    clock = Clock()
    limiter = RateLimiter(rpm=100, tpm=100_000, rpd=2, clock=clock.time, sleeper=clock.sleep)
    limiter.acquire(1)
    limiter.acquire(1)
    with pytest.raises(DailyBudgetExceeded):
        limiter.acquire(1)

def test_estimate_counts_text_and_images():
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 40, images=2) == 10 + 516
