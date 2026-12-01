"""Étape DVC ``corpus_drift`` : dérive du corpus d'une collecte à la suivante (B5).

Compare les variables des événements collectés (thème, département, ville, mode
de participation, délai avant le début, durée, longueur de la description,
nombre de mots-clés) à celles de la collecte précédente, conservée dans
``paths.corpus_reference`` (sortie DVC persistante : versionnée, poussée sur
DagsHub, jamais vidée avant l'exécution). Aucun appel payant.

Si l'étape est relancée sur la même collecte (code ou paramètres modifiés), la
comparaison se fait toujours avec la collecte d'avant, pas avec elle-même.

Usage : ``uv run dvc repro corpus_drift`` (ou ``python -m src.monitoring.corpus_drift``).
"""

import logging
from typing import Any

import pandas as pd

from src.config import Params, get_params
from src.logging_utils import setup_logging
from src.monitoring.drift import drift_report, log_to_mlflow, placeholder_html
from src.monitoring.features import CORPUS_CATEGORICAL, CORPUS_NUMERICAL, event_features
from src.pipeline.chunk import html_to_text
from src.pipeline.utils import read_json, write_json

logger = logging.getLogger(__name__)

HISTORY_SIZE = 2  # collecte courante + collecte précédente


def corpus_features(events: list[dict[str, Any]], snapshot_date: str, params: Params) -> list[dict[str, Any]]:
    themes = params.monitoring.themes
    return [
        event_features(e, snapshot_date, themes, len(html_to_text(e.get("longdescription_fr") or "")))
        for e in events
    ]


def update_history(history: list[dict[str, Any]], snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Ajoute la collecte courante ; une collecte du même jour remplace la précédente version."""
    history = [h for h in history if h["snapshot_date"] != snapshot["snapshot_date"]]
    return (history + [snapshot])[-HISTORY_SIZE:]


def shares(frame: pd.DataFrame, column: str) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in frame[column].value_counts(normalize=True).items()}


def run(params: Params | None = None) -> dict[str, Any]:
    params = params or get_params()
    paths = params.paths
    snapshot_date = read_json(paths.ingest_metrics)["snapshot_date"]
    current = {"snapshot_date": snapshot_date,
               "features": corpus_features(read_json(paths.raw_events), snapshot_date, params)}

    history = read_json(paths.corpus_reference)["snapshots"] if paths.corpus_reference.exists() else []
    history = update_history(history, current)
    reference = history[0] if len(history) > 1 else None

    current_df = pd.DataFrame(current["features"])
    metrics: dict[str, Any] = {
        "snapshot_date": snapshot_date,
        "n_current": len(current_df),
        "theme_shares": shares(current_df, "theme"),
    }
    if reference is None:
        metrics |= {"status": "no_reference", "reference_date": None}
        placeholder_html(paths.corpus_drift_report, "Dérive du corpus",
                         "Première collecte : aucune collecte précédente à comparer.")
    else:
        reference_df = pd.DataFrame(reference["features"])
        report = drift_report(reference_df, current_df, CORPUS_NUMERICAL, CORPUS_CATEGORICAL,
                              params.monitoring.drift_share, paths.corpus_drift_report)
        reference_uids, current_uids = set(reference_df["uid"]), set(current_df["uid"])
        metrics |= report | {
            "status": "drift" if report["dataset_drift"] else "ok",
            "reference_date": reference["snapshot_date"],
            "n_new_events": len(current_uids - reference_uids),
            "n_removed_events": len(reference_uids - current_uids),
            "reference_theme_shares": shares(reference_df, "theme"),
        }

    write_json(paths.corpus_drift_metrics, metrics)
    write_json(paths.corpus_reference, {"snapshots": history})
    log_to_mlflow(params, f"corpus-drift-{snapshot_date}", "corpus_drift", metrics,
                  [paths.corpus_drift_report, paths.corpus_drift_metrics])
    logger.info("corpus_drift_done", extra={k: metrics.get(k) for k in (
        "status", "reference_date", "n_current", "n_drifted_columns", "drifted_columns")})
    return metrics


if __name__ == "__main__":
    setup_logging()
    run()
