"""Protection de l'API contre l'abus (B7) : chaque ``/ask`` consomme du crédit Azure.

- ``RateLimiter`` : au plus N requêtes par client sur une fenêtre glissante (→ 429).
- ``DailyBudget`` : coût estimé cumulé du jour (UTC) plafonné, tous clients
  confondus (→ 503 jusqu'à minuit UTC). Borne la dépense même face à de
  nombreuses adresses.

Compteurs en mémoire : suffisant avec une seule réplique (``--max-replicas 1``).
Ils repartent à zéro au redémarrage, ce qu'un client ne peut pas provoquer.
L'adresse IP sert de clé en mémoire mais n'est jamais journalisée.
"""

import threading
import time
from collections import OrderedDict, deque
from datetime import UTC, datetime, timedelta
from typing import Callable

from fastapi import Request

MAX_TRACKED_CLIENTS = 10_000  # au-delà, les clients inactifs les plus anciens sont oubliés


def client_ip(request: Request, trust_forwarded_for: bool) -> str:
    """Adresse du client. Derrière l'ingress Azure (Envoy), ``request.client`` est le
    proxy : l'adresse réelle est la **dernière** valeur de ``X-Forwarded-For``, celle
    ajoutée par le proxy. Les premières peuvent être forgées par le client."""
    if trust_forwarded_for:
        forwarded = [part.strip() for part in request.headers.get("x-forwarded-for", "").split(",") if part.strip()]
        if forwarded:
            return forwarded[-1]
    return request.client.host if request.client else "inconnu"


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float, clock: Callable[[], float] = time.monotonic):
        self.max_requests = max_requests
        self.window = window_seconds
        self.clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Enregistre la requête si elle est permise et renvoie ``None`` ; sinon renvoie
        le délai en secondes avant la prochaine requête permise."""
        now = self.clock()
        with self._lock:
            hits = self._hits.pop(key, None) or deque()
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            retry_after = None
            if len(hits) >= self.max_requests:
                retry_after = max(hits[0] + self.window - now, 0.0)
            else:
                hits.append(now)
            self._hits[key] = hits  # en fin d'ordre : client le plus récent
            while len(self._hits) > MAX_TRACKED_CLIENTS:
                self._hits.popitem(last=False)
            return retry_after


class DailyBudget:
    def __init__(self, limit_usd: float, now: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self.limit = limit_usd
        self.now = now
        self._day = self.now().date()
        self._spent = 0.0
        self._lock = threading.Lock()

    def _roll(self) -> None:
        today = self.now().date()
        if today != self._day:
            self._day, self._spent = today, 0.0

    def seconds_until_reset(self) -> int:
        now = self.now()
        tomorrow = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), tzinfo=UTC)
        return max(int((tomorrow - now).total_seconds()), 1)

    def exhausted(self) -> bool:
        with self._lock:
            self._roll()
            return self._spent >= self.limit

    def add(self, cost_usd: float) -> None:
        with self._lock:
            self._roll()
            self._spent += cost_usd

    def spent(self) -> float:
        with self._lock:
            self._roll()
            return round(self._spent, 6)
