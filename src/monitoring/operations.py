"""Bilan d'exploitation de l'API sur une période (B6), à partir des lots de questions.

Nombre de requêtes, taux d'erreur, latence (p50, p95), tokens et coût estimé.
Calculé par l'étape ``query_drift`` sur la même fenêtre que la dérive, enregistré
dans MLflow (courbes semaine après semaine sur DagsHub) et affiché dans le résumé
GitHub du pipeline.
"""

from typing import Any

import pandas as pd

from src.monitoring.features import STATUS_ERROR, TOKEN_KEYS
from src.observability import percentile


def is_error(frame: pd.DataFrame) -> pd.Series:
    """Requêtes en erreur ; les lots antérieurs au statut ne contiennent que des succès."""
    if "status" not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame["status"].eq(STATUS_ERROR)


def operations_summary(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"n_requests": 0}
    errors = is_error(frame)
    ok = frame[~errors]
    latency = pd.to_numeric(frame.get("latency_ms"), errors="coerce").dropna()
    summary: dict[str, Any] = {
        "n_requests": len(frame),
        "n_errors": int(errors.sum()),
        "error_rate": round(float(errors.mean()), 4),
        "errors_by_type": frame.loc[errors, "error_type"].value_counts().to_dict() if errors.any() else {},
        "latency_p50_ms": percentile(latency, 50),
        "latency_p95_ms": percentile(latency, 95),
    }
    # Tokens et coût : seulement pour les lots qui les contiennent (API à partir de l'étape B6).
    if "cost_usd" in ok.columns and ok["cost_usd"].notna().any():
        measured = ok[ok["cost_usd"].notna()]
        tokens = {key: int(pd.to_numeric(measured[key], errors="coerce").fillna(0).sum())
                  for key in TOKEN_KEYS if key in measured.columns}
        cost = float(measured["cost_usd"].sum())
        summary |= {
            "n_measured": len(measured),
            "tokens": tokens,
            "cost_usd": round(cost, 6),
            "cost_usd_per_request": round(cost / len(measured), 6),
        }
    return summary
