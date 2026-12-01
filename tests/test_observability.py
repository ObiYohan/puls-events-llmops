"""Observabilité de l'API (B6) : coût d'une requête, statistiques depuis le démarrage."""

import threading

import pytest

from src.config import get_params
from src.observability import RequestStats, request_cost


def test_request_cost_uses_pricing_of_generation_and_embedding_models():
    params = get_params()
    generation = params.pricing[params.generation.model]
    embedding = params.pricing[params.embedding.model]
    usage = {"embedding_tokens": 1_000_000, "prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    assert request_cost(usage, params) == pytest.approx(embedding.input + generation.input + generation.output)
    assert request_cost({}, params) == 0.0


def test_request_stats_snapshot():
    stats = RequestStats(window=100)
    for latency in (1000, 2000, 3000, 4000):
        stats.record(latency, usage={"prompt_tokens": 3000, "completion_tokens": 100, "embedding_tokens": 10},
                     cost_usd=0.0015)
    stats.record(30000, error_type="APITimeoutError")

    snap = stats.snapshot()
    assert snap["n_requests"] == 5 and snap["n_errors"] == 1 and snap["error_rate"] == 0.2
    assert snap["errors_by_type"] == {"APITimeoutError": 1}
    assert snap["latency_ms"]["p50"] == 3000.0 and snap["latency_ms"]["max"] == 30000
    assert snap["tokens"] == {"embedding_tokens": 40, "prompt_tokens": 12000, "completion_tokens": 400}
    assert snap["cost_usd"] == 0.006 and snap["cost_usd_per_request"] == 0.0015


def test_request_stats_empty_and_bounded_window():
    stats = RequestStats(window=3)
    assert stats.snapshot()["latency_ms"]["p50"] is None and stats.snapshot()["cost_usd_per_request"] is None
    for latency in (10, 20, 30, 1000, 1000, 1000):
        stats.record(latency)
    snap = stats.snapshot()
    assert snap["n_requests"] == 6 and snap["latency_ms"]["window"] == 3 and snap["latency_ms"]["p50"] == 1000.0


def test_request_stats_is_thread_safe():
    stats = RequestStats(window=10)

    def hammer():
        for _ in range(1000):
            stats.record(5, usage={"prompt_tokens": 1}, cost_usd=0.001)

    threads = [threading.Thread(target=hammer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    snap = stats.snapshot()
    assert snap["n_requests"] == 8000 and snap["tokens"]["prompt_tokens"] == 8000
