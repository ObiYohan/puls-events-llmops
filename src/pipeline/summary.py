"""Résumé Markdown d'une exécution du pipeline (page d'exécution GitHub Actions).

Lit les métriques produites par DVC (index, évaluation, promotion, dérive) et écrit un
tableau dans ``$GITHUB_STEP_SUMMARY`` (ou sur la sortie standard en local).
Si la nouvelle version n'est pas promue, émet un avertissement GitHub
(``::warning::``) : un refus n'est pas un échec du pipeline, mais il doit se voir.

Usage : ``uv run python -m src.pipeline.summary``.
"""

import os
import sys
from pathlib import Path
from typing import Any

from src.config import get_params
from src.pipeline.evaluate import METRICS
from src.pipeline.utils import read_json


def _read(path: Path) -> dict[str, Any] | None:
    return read_json(path) if Path(path).exists() else None


def render(index: dict | None, evaluation: dict | None, promotion: dict | None, thresholds: Any,
           corpus_drift: dict | None = None, query_drift: dict | None = None) -> str:
    lines = ["## Pipeline RAG Puls-Events", ""]
    if index:
        lines += [
            f"**Index** : {index['n_vectors']} chunks, {index['n_events']} événements, "
            f"modèle `{index['embedding_model']}` ({index['dim']} dimensions).",
            "",
        ]
    if evaluation:
        lines += [
            f"**Évaluation** du {evaluation['evaluated_on']} — juge `{evaluation['judge_model']}` "
            f"({evaluation['judge_reasoning_effort']}), {evaluation['n_cases']} questions, "
            f"{'valide' if evaluation['valid'] else '**invalide**'} "
            f"({evaluation['n_metric_errors']} métrique(s) en erreur).",
            "",
            "| Métrique | Score | Seuil |",
            "|---|---|---|",
        ]
        for name in METRICS:
            score, threshold = evaluation.get(name), getattr(thresholds, name)
            mark = "✅" if score is not None and score >= threshold else "❌"
            lines.append(f"| {name} | {score} {mark} | {threshold} |")
        lines.append("")
    if promotion:
        verdict = (
            f"✅ **promue** : version {promotion['new_version']} de `{promotion['registered_model']}` (alias champion)"
            if promotion["promote"]
            else f"⛔ **refusée** : le champion reste la version {promotion['previous_champion']}"
        )
        lines += [f"**Mise en production** : {verdict}.", ""]
        lines += [f"- {reason}" for reason in promotion["reasons"]]
        lines.append("")
    lines += render_drift(corpus_drift, query_drift)
    return "\n".join(lines) + "\n"


def _drift_verdict(metrics: dict) -> str:
    if metrics["status"] == "drift":
        return f"⚠️ **dérive** ({metrics['n_drifted_columns']} colonne(s) : {', '.join(metrics['drifted_columns'])})"
    drifted = metrics.get("drifted_columns") or []
    return "✅ stable" + (f" (dérive isolée : {', '.join(drifted)})" if drifted else "")


def render_drift(corpus: dict | None, queries: dict | None) -> list[str]:
    lines = []
    if corpus:
        if corpus["status"] == "no_reference":
            lines.append(f"**Dérive du corpus** : première collecte ({corpus['n_current']} événements), rien à comparer.")
        else:
            lines.append(
                f"**Dérive du corpus** ({corpus['reference_date']} → {corpus['snapshot_date']}) : "
                f"{_drift_verdict(corpus)} ; {corpus['n_new_events']} nouveaux, "
                f"{corpus['n_removed_events']} retirés."
            )
        lines.append("")
    if queries:
        if queries["status"] == "insufficient_data":
            lines.append(
                f"**Dérive des requêtes** : {queries['n_current']} question(s) reçue(s), "
                f"minimum {queries['min_queries']} : pas de test."
            )
        else:
            lines.append(
                f"**Dérive des requêtes** ({queries['n_current']} questions vs jeu de référence) : "
                f"{_drift_verdict(queries)} ; hors sujet {queries['out_of_domain_rate']:.0%}, "
                f"sans résultat {queries['no_result_rate']:.0%}."
            )
            if queries.get("under_served_themes"):
                lines.append(f"- Thèmes très demandés mais rares dans le corpus : {', '.join(queries['under_served_themes'])}")
        lines.append("")
        lines += render_operations(queries.get("operations"))
    return lines


def render_operations(ops: dict | None) -> list[str]:
    """Bilan d'exploitation de l'API sur la fenêtre de la dérive (B6)."""
    if not ops or not ops.get("n_requests"):
        return []
    text = (
        f"**Exploitation de l'API** : {ops['n_requests']} requête(s), erreurs {ops['error_rate']:.0%}, "
        f"latence p50 {ops['latency_p50_ms']:.0f} ms / p95 {ops['latency_p95_ms']:.0f} ms"
    )
    if "cost_usd" in ops:
        text += f", coût estimé {ops['cost_usd']:.4f} $ ({ops['cost_usd_per_request']:.5f} $ par requête)"
    lines = [text + "."]
    if ops.get("errors_by_type"):
        lines.append("- Erreurs : " + ", ".join(f"{name} × {n}" for name, n in ops["errors_by_type"].items()))
    return lines + [""]


def drift_warnings(corpus: dict | None, queries: dict | None) -> list[str]:
    """Avertissements GitHub : une dérive ou des erreurs n'arrêtent pas le pipeline, mais doivent se voir."""
    warnings = [
        f"Dérive {label} : {', '.join(metrics['drifted_columns'])}"
        for label, metrics in (("du corpus", corpus), ("des requêtes", queries))
        if metrics and metrics["status"] == "drift"
    ]
    ops = (queries or {}).get("operations") or {}
    if ops.get("n_errors"):
        warnings.append(f"API : {ops['n_errors']} requête(s) en erreur sur {ops['n_requests']} ({ops['error_rate']:.0%})")
    return warnings


def run() -> str:
    params = get_params()
    paths = params.paths
    promotion = _read(paths.promotion_report)
    corpus_drift, query_drift = _read(paths.corpus_drift_metrics), _read(paths.query_drift_metrics)
    text = render(_read(paths.index_metrics), _read(paths.eval_metrics), promotion, params.evaluation.thresholds,
                  corpus_drift, query_drift)

    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as f:
            f.write(text)
        if promotion and not promotion["promote"]:
            print(f"::warning::Version non promue : {' | '.join(promotion['reasons'])}")
        for warning in drift_warnings(corpus_drift, query_drift):
            print(f"::warning::{warning}")
    else:
        sys.stdout.write(text)
    return text


if __name__ == "__main__":
    run()
