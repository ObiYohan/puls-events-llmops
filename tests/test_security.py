"""Protection contre l'abus (B7) : limite de débit, budget journalier, adresse du client."""

from datetime import UTC, datetime
from types import SimpleNamespace

from src import security
from src.security import DailyBudget, RateLimiter, client_ip


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_rate_limiter_sliding_window():
    clock = Clock()
    limiter = RateLimiter(max_requests=2, window_seconds=60, clock=clock)

    assert limiter.check("a") is None and limiter.check("a") is None
    assert limiter.check("a") == 60.0          # 3e requête dans la minute
    assert limiter.check("b") is None          # autre client, autre compteur
    clock.t = 30
    assert limiter.check("a") == 30.0          # refus non comptés : la fenêtre ne s'allonge pas
    clock.t = 60.5
    assert limiter.check("a") is None          # les deux premières sont sorties de la fenêtre


def test_rate_limiter_forgets_oldest_clients(monkeypatch):
    monkeypatch.setattr(security, "MAX_TRACKED_CLIENTS", 3)
    limiter = RateLimiter(max_requests=1, window_seconds=60, clock=Clock())
    for key in "abcd":
        limiter.check(key)
    assert list(limiter._hits) == ["b", "c", "d"]


def test_daily_budget_resets_at_midnight_utc():
    now = SimpleNamespace(value=datetime(2026, 12, 1, 23, 59, tzinfo=UTC))
    budget = DailyBudget(limit_usd=0.5, now=lambda: now.value)

    budget.add(0.3)
    assert not budget.exhausted()
    budget.add(0.2)
    assert budget.exhausted() and budget.seconds_until_reset() == 60
    now.value = datetime(2026, 12, 2, 0, 0, 1, tzinfo=UTC)
    assert not budget.exhausted() and budget.spent() == 0.0


def request(headers=None, host="192.168.0.1"):
    return SimpleNamespace(headers=headers or {}, client=SimpleNamespace(host=host))


def test_client_ip_behind_proxy_takes_last_forwarded_address():
    forged = request({"x-forwarded-for": "6.6.6.6, 203.0.113.7"})
    assert client_ip(forged, trust_forwarded_for=True) == "203.0.113.7"
    assert client_ip(request(), trust_forwarded_for=True) == "192.168.0.1"
    assert client_ip(forged, trust_forwarded_for=False) == "192.168.0.1"
    assert client_ip(SimpleNamespace(headers={}, client=None), trust_forwarded_for=False) == "inconnu"
