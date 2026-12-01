"""Rapports de dérive Evidently et enregistrement dans MLflow (étapes du pipeline).

Tests par colonne : choix par défaut d'Evidently selon le type et la taille
(K-S / chi² en p-value sous 1 000 lignes, Wasserstein / Jensen-Shannon au-delà).
Dérive globale si la part des colonnes en dérive atteint ``monitoring.drift_share``.
"""

import html
import logging
import os
import re
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Params, get_secret

logger = logging.getLogger(__name__)

TRACKING_URI_VAR = "MLFLOW_TRACKING_URI"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, numerical: list[str], categorical: list[str],
                 drift_share: float, html_path: Path) -> dict[str, Any]:
    """Compare ``current`` à ``reference`` ; écrit le rapport HTML et renvoie le résumé par colonne.

    Une colonne vide dans l'un des deux jeux est écartée (aucun test possible).
    """
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    def usable(column: str) -> bool:
        return reference[column].notna().any() and current[column].notna().any()

    numerical = [c for c in numerical if usable(c)]
    categorical = [c for c in categorical if usable(c)]
    columns = numerical + categorical
    ref, cur = reference[columns].copy(), current[columns].copy()
    for frame in (ref, cur):
        frame[numerical] = frame[numerical].astype(float)
        frame[categorical] = frame[categorical].fillna("aucun").astype(str)

    definition = DataDefinition(numerical_columns=numerical, categorical_columns=categorical)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snapshot = Report([DataDriftPreset(columns=columns, drift_share=drift_share)], include_tests=True).run(
            Dataset.from_pandas(cur, data_definition=definition),
            Dataset.from_pandas(ref, data_definition=definition),
        )
    Path(html_path).parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))
    return summarize(snapshot.dict(), drift_share) | {"n_reference": len(ref), "n_current": len(cur)}


def summarize(snapshot: dict[str, Any], drift_share: float) -> dict[str, Any]:
    """Extrait du snapshot Evidently le score, la méthode et le verdict de chaque colonne."""
    values = {metric["id"]: metric["value"] for metric in snapshot["metrics"]}
    columns = {}
    for test in snapshot["tests"]:
        config = test["metric_config"]
        settings = config["params"]
        if not settings.get("type", "").endswith("ValueDrift"):
            continue
        columns[settings["column"]] = {
            "score": round(float(values[config["metric_id"]]), 4),
            "method": settings["method"],
            "threshold": settings["threshold"],
            "drift": test["status"] == "FAIL",
        }
    drifted = sorted(name for name, column in columns.items() if column["drift"])
    share = len(drifted) / len(columns) if columns else 0.0
    return {
        "columns": columns,
        "drifted_columns": drifted,
        "n_drifted_columns": len(drifted),
        "share_drifted_columns": round(share, 4),
        "dataset_drift": bool(columns) and share >= drift_share,
    }


def placeholder_html(path: Path, title: str, message: str) -> None:
    """Rapport minimal quand aucun test n'est possible (sortie DVC toujours présente)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"<h1>{html.escape(title)}</h1><p>{html.escape(message)}</p>",
        encoding="utf-8",
    )


def numeric_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Valeurs numériques (booléens compris), dictionnaires imbriqués aplatis :
    ``{"operations": {"latency_p95_ms": 900}}`` → ``{"operations.latency_p95_ms": 900.0}``."""
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        name = prefix + re.sub(r"[^\w\-. /]", "_", str(key), flags=re.ASCII)  # caractères admis par MLflow
        if isinstance(value, dict):
            flat |= numeric_metrics(value, f"{name}.")
        elif isinstance(value, (int, float)) and value is not None:
            flat[name] = float(value)
    return flat


def log_to_mlflow(params: Params, run_name: str, kind: str, metrics: dict[str, Any],
                  artifacts: list[Path]) -> str | None:
    """Run MLflow dans l'expérience de surveillance ; ``None`` si MLflow n'est pas configuré
    ou injoignable (la surveillance ne bloque jamais le pipeline)."""
    if get_secret(TRACKING_URI_VAR) is None:  # charge aussi les identifiants de .env
        return None
    try:
        import mlflow

        mlflow.set_tracking_uri(os.environ[TRACKING_URI_VAR])
        mlflow.set_experiment(params.monitoring.experiment)
        with mlflow.start_run(run_name=run_name, tags={"kind": kind, "status": str(metrics.get("status"))}) as run:
            mlflow.log_metrics(numeric_metrics(metrics))
            for path in artifacts:
                if Path(path).exists():
                    mlflow.log_artifact(str(path))
        return run.info.run_id
    except Exception:
        logger.exception("monitoring_mlflow_failed", extra={"kind": kind})
        return None
