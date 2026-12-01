"""Étape DVC ``query_drift`` : dérive des questions reçues par l'API (B5).

Deux comparaisons, sans aucun texte de question (variables pseudonymisées de
``features.query_features``) :

1. **Questions réelles vs jeu de référence** (Evidently) : les questions des
   ``window_days`` derniers jours ressemblent-elles à celles sur lesquelles la
   qualité est garantie (évaluation B4) ? Variables : thème, filtres de lieu et
   de mois, longueur, nombre de résultats, distance au meilleur résultat et au
   plus proche chunk du corpus. Une dérive signale qu'il faut enrichir le jeu
   de référence. Les variables de référence sont recalculées sur l'index
   courant (recherche seule : ≈ 24 embeddings, aucune génération).
2. **Questions vs corpus** : thèmes demandés comparés aux thèmes proposés
   (distance de Jensen-Shannon) et part de questions hors sujet (distance au
   corpus > ``out_of_domain_distance``) ou sans résultat.

S'y ajoute le **bilan d'exploitation** de la période (B6, ``operations.py``) :
requêtes, erreurs, latence p50/p95, tokens et coût, même sous ``min_queries``.

Les questions viennent des lots envoyés par l'API à MLflow (tag
``kind=query_log``) ou, sans MLflow, des fichiers JSONL locaux. Sous
``min_queries`` questions, aucun test n'est fait (« insufficient_data »).

Usage : ``uv run dvc repro query_drift`` (ou ``python -m src.monitoring.query_drift``).
"""

import json
import logging
import os
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Params, get_params, get_secret
from src.logging_utils import setup_logging
from src.monitoring.drift import drift_report, log_to_mlflow, placeholder_html
from src.monitoring.features import NO_THEME, QUERY_CATEGORICAL, QUERY_NUMERICAL, query_features
from src.monitoring.operations import is_error, operations_summary
from src.monitoring.query_log import ARTIFACT_DIR, ENVIRONMENT_TAG, KIND, KIND_TAG, TRACKING_URI_VAR
from src.pipeline.utils import read_json, write_json

logger = logging.getLogger(__name__)


# --- Questions reçues --------------------------------------------------------------

def _parse_jsonl(text: str, environment: str) -> list[dict[str, Any]]:
    return [json.loads(line) | {"environment": environment} for line in text.splitlines() if line.strip()]


def load_local_queries(directory: Path) -> list[dict[str, Any]]:
    """Questions des fichiers JSONL locaux (API lancée sur un poste : environnement « local »)."""
    records: list[dict[str, Any]] = []
    for path in sorted(Path(directory).glob("queries-*.jsonl")):
        records += _parse_jsonl(path.read_text(encoding="utf-8"), "local")
    return records


def load_mlflow_queries(params: Params, since: datetime) -> list[dict[str, Any]]:
    """Questions des lots envoyés à MLflow depuis ``since`` (filtrage fin par horodatage ensuite)."""
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(os.environ[TRACKING_URI_VAR])
    client = MlflowClient()
    experiment = client.get_experiment_by_name(params.monitoring.experiment)
    if experiment is None:
        return []
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.{KIND_TAG} = '{KIND}' and attributes.start_time >= {int(since.timestamp() * 1000)}",
        max_results=5000,
    )
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for run in runs:
            environment = run.data.tags.get(ENVIRONMENT_TAG, "local")
            local = Path(client.download_artifacts(run.info.run_id, ARTIFACT_DIR, tmp))
            for path in sorted(local.glob("*.jsonl")):
                records += _parse_jsonl(path.read_text(encoding="utf-8"), environment)
            for path in local.glob("*.jsonl"):
                path.unlink()
    return records


def recent_queries(records: list[dict[str, Any]], params: Params, now: datetime) -> pd.DataFrame:
    """Questions de la fenêtre glissante et des environnements surveillés."""
    settings = params.monitoring.query_drift
    since = now - timedelta(days=settings.window_days)
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    stamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    keep = (stamps >= since) & (stamps <= now) & frame["environment"].isin(settings.environments)
    return frame[keep].reset_index(drop=True)


# --- Référence ---------------------------------------------------------------------

def reference_queries(params: Params, today: date, chatbot=None) -> pd.DataFrame:
    """Variables des questions du jeu de référence, recherche seule sur l'index courant."""
    from src.pipeline.evaluate import load_reference_set

    if chatbot is None:
        from src.chatbot import EventChatbot
        from src.pipeline.build_index import CHUNKS_FILE, INDEX_FILE

        index_dir = Path(params.paths.index_dir)
        chatbot = EventChatbot(index_path=index_dir / INDEX_FILE, chunks_path=index_dir / CHUNKS_FILE, params=params)
    _, cases = load_reference_set(params.paths.reference_set, today)
    themes = params.monitoring.themes
    return pd.DataFrame([query_features(c["question"], chatbot.retrieve(c["question"]), themes) for c in cases])


# --- Questions vs corpus -----------------------------------------------------------

def corpus_themes(params: Params) -> dict[str, float]:
    """Part de chaque thème dans la dernière collecte (sortie de l'étape corpus_drift)."""
    path = params.paths.corpus_reference
    if not path.exists():
        return {}
    features = pd.DataFrame(read_json(path)["snapshots"][-1]["features"])
    return {k: float(v) for k, v in features["theme"].value_counts(normalize=True).items()}


def theme_gap(queries: pd.DataFrame, corpus: dict[str, float]) -> dict[str, Any]:
    """Thèmes demandés vs proposés : distance de Jensen-Shannon (0 = identiques, 1 = disjoints)."""
    from scipy.spatial.distance import jensenshannon

    asked = queries["theme"].value_counts(normalize=True).to_dict()
    names = sorted(set(asked) | set(corpus))
    p = np.array([asked.get(n, 0.0) for n in names])
    q = np.array([corpus.get(n, 0.0) for n in names])
    under_served = sorted(
        (n for n in names if n != NO_THEME and asked.get(n, 0.0) > 2 * corpus.get(n, 0.0) and asked.get(n, 0.0) >= 0.1),
        key=lambda n: -asked[n],
    )
    return {
        "theme_distance": round(float(jensenshannon(p, q, base=2)), 4) if corpus else None,
        "asked_theme_shares": {n: round(float(v), 4) for n, v in asked.items()},
        "under_served_themes": under_served,
    }


def rates(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Part de questions sans résultat et hors sujet (loin de tout chunk du corpus)."""
    distance = pd.to_numeric(frame["corpus_distance"], errors="coerce")
    return {
        "no_result_rate": round(float((frame["n_results"] == 0).mean()), 4),
        "out_of_domain_rate": round(float((distance > threshold).mean()), 4),
        "median_corpus_distance": round(float(distance.median()), 4) if distance.notna().any() else None,
    }


# --- Étape -------------------------------------------------------------------------

def run(params: Params | None = None, chatbot=None, now: datetime | None = None) -> dict[str, Any]:
    params = params or get_params()
    paths, settings = params.paths, params.monitoring.query_drift
    now = now or datetime.now(UTC)
    since = now - timedelta(days=settings.window_days)

    if get_secret(TRACKING_URI_VAR) is not None:  # charge aussi les identifiants de .env
        source, records = "mlflow", load_mlflow_queries(params, since)
    else:
        source, records = "local", load_local_queries(paths.query_log_dir)
    window = recent_queries(records, params, now)
    # Dérive : questions abouties seulement ; le bilan d'exploitation compte aussi les erreurs.
    current = window[~is_error(window)].reset_index(drop=True) if not window.empty else window

    metrics: dict[str, Any] = {
        "window_start": since.isoformat(timespec="seconds"),
        "window_end": now.isoformat(timespec="seconds"),
        "environments": settings.environments,
        "source": source,
        "n_current": len(current),
        "operations": operations_summary(window),
    }
    if len(current) < settings.min_queries:
        metrics |= {"status": "insufficient_data", "min_queries": settings.min_queries}
        placeholder_html(paths.query_drift_report, "Dérive des requêtes",
                         f"{len(current)} question(s) sur {settings.window_days} jours : "
                         f"au moins {settings.min_queries} sont nécessaires pour tester la dérive.")
    else:
        reference = reference_queries(params, now.date(), chatbot)
        report = drift_report(reference, current, QUERY_NUMERICAL, QUERY_CATEGORICAL,
                              params.monitoring.drift_share, paths.query_drift_report)
        threshold = settings.out_of_domain_distance
        metrics |= report | theme_gap(current, corpus_themes(params)) | rates(current, threshold) | {
            "status": "drift" if report["dataset_drift"] else "ok",
            "reference": {"n_queries": len(reference), **rates(reference, threshold)},
        }

    write_json(paths.query_drift_metrics, metrics)
    log_to_mlflow(params, f"query-drift-{now:%Y-%m-%d}", "query_drift", metrics,
                  [paths.query_drift_report, paths.query_drift_metrics])
    logger.info("query_drift_done", extra={k: metrics.get(k) for k in (
        "status", "source", "n_current", "n_drifted_columns", "drifted_columns", "out_of_domain_rate")})
    return metrics


if __name__ == "__main__":
    setup_logging()
    run()
