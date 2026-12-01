"""Observabilité de l'API (B6) : coût d'une requête et statistiques depuis le démarrage.

Module léger (sans Evidently ni DVC) : utilisé par l'API. Les statistiques sont
en mémoire, propres à une réplique et remises à zéro à chaque démarrage ; la
vue sur la durée vient des lots de questions envoyés à MLflow
(``src/monitoring/query_log.py``) et du bilan hebdomadaire de ``query_drift``.
"""

import threading
import time
from collections import Counter, deque
from datetime import UTC, datetime
from typing import Any

import numpy as np

from src.config import Params
from src.monitoring.features import TOKEN_KEYS


def request_cost(usage: dict[str, int], params: Params) -> float:
    """Coût en $ d'une requête : embedding de la question + génération (tarifs de ``pricing``)."""
    generation = params.pricing[params.generation.model]
    embedding = params.pricing[params.embedding.model]
    dollars = (
        usage.get("embedding_tokens", 0) * embedding.input
        + usage.get("prompt_tokens", 0) * generation.input
        + usage.get("completion_tokens", 0) * generation.output
    ) / 1_000_000
    return round(dollars, 8)


def percentile(values, q: float) -> float | None:
    return round(float(np.percentile(values, q)), 1) if len(values) else None


class RequestStats:
    """Compteurs de ``/ask`` depuis le démarrage ; latences sur les ``window`` dernières requêtes."""

    def __init__(self, window: int):
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._started_at = datetime.now(UTC).isoformat(timespec="seconds")
        self._latencies: deque[int] = deque(maxlen=window)
        self._n_requests = 0
        self._errors: Counter[str] = Counter()
        self._tokens = dict.fromkeys(TOKEN_KEYS, 0)
        self._cost = 0.0
        self._rejected: Counter[str] = Counter()

    def reject(self, reason: str) -> None:
        """Requête refusée avant tout appel payant (limite de débit, budget du jour)."""
        with self._lock:
            self._rejected[reason] += 1

    def record(self, latency_ms: int, usage: dict[str, int] | None = None, cost_usd: float = 0.0,
               error_type: str | None = None) -> None:
        with self._lock:
            self._n_requests += 1
            self._latencies.append(latency_ms)
            if error_type:
                self._errors[error_type] += 1
            for key in TOKEN_KEYS:
                self._tokens[key] += int((usage or {}).get(key, 0))
            self._cost += cost_usd

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latencies = list(self._latencies)
            n_errors = sum(self._errors.values())
            n_ok = self._n_requests - n_errors
            return {
                "started_at": self._started_at,
                "uptime_seconds": round(time.monotonic() - self._started),
                "n_requests": self._n_requests,
                "n_errors": n_errors,
                "error_rate": round(n_errors / self._n_requests, 4) if self._n_requests else 0.0,
                "errors_by_type": dict(self._errors),
                "rejected": dict(self._rejected),
                "latency_ms": {
                    "window": len(latencies),
                    "p50": percentile(latencies, 50),
                    "p95": percentile(latencies, 95),
                    "max": max(latencies) if latencies else None,
                },
                "tokens": dict(self._tokens),
                "cost_usd": round(self._cost, 6),
                "cost_usd_per_request": round(self._cost / n_ok, 6) if n_ok else None,
            }
