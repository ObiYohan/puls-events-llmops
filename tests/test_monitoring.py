"""Surveillance de la dérive (B5) : variables, journal des questions, rapports Evidently.

Aucun appel réseau : chatbot factice, MLflow local (SQLite) dans tmp_path.
"""

import json
from datetime import UTC, datetime, timedelta

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.config import PROJECT_ROOT
from src.monitoring import corpus_drift, query_drift
from src.monitoring.drift import drift_report, numeric_metrics, summarize
from src.monitoring.features import NO_THEME, error_features, event_features, query_features, theme_of
from src.monitoring.operations import operations_summary
from src.monitoring.query_log import ENVIRONMENT_TAG, KIND, KIND_TAG, QueryLog, environment, upload_batch
from src.pipeline.utils import read_json, write_json

THEMES = {"emploi": ["emploi", "metier"], "musique": ["concert", "jazz"], "nature": ["randonnee"]}


@pytest.fixture(autouse=True)
def no_remote_mlflow(monkeypatch):
    """Jamais de MLflow distant : seuls les tests qui le demandent ont un MLflow local."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


# --- Variables ---------------------------------------------------------------------

@pytest.mark.parametrize(("text", "expected"), [
    ("Un CONCERT à Nice", "musique"),
    ("Des concerts de jazz", "musique"),           # pluriel accepté
    ("Randonnée au Ventoux", "nature"),            # accents ignorés
    ("Forum des métiers et concert", "emploi"),    # premier thème dans l'ordre de params.yaml
    ("Concertation publique", NO_THEME),           # mot entier seulement
    ("", NO_THEME),
])
def test_theme_of(text, expected):
    assert theme_of(text, THEMES) == expected


def test_event_features():
    event = {
        "uid": 42, "title_fr": "Soirée jazz", "keywords_fr": ["musique", "live"], "description_fr": "",
        "firstdate_begin": "2026-12-10T20:00:00+01:00", "lastdate_end": "2026-12-12T23:00:00+01:00",
        "location_department": "Var", "location_city": "Toulon",
        "attendancemode": '{"id": 2, "label": {"fr": "En ligne"}}',
    }
    features = event_features(event, "2026-11-30", THEMES, description_length=120)
    assert features == {
        "uid": "42", "theme": "musique", "department": "Var", "city": "Toulon", "attendance": "en_ligne",
        "start_in_days": 10.8, "duration_days": 2.1, "description_length": 120, "n_keywords": 2,
    }


def test_event_features_tolerates_missing_fields():
    features = event_features({"uid": "x"}, "2026-11-30", THEMES, description_length=0)
    assert features["start_in_days"] is None and features["department"] == "aucun"
    assert features["attendance"] == "aucun" and features["n_keywords"] == 0


def retrieval(n=2, department="Var", corpus_distance=0.8):
    sources = pd.DataFrame({"uid": [f"e{i}" for i in range(n)], "location_department": [department] * n})
    return {
        "sources": sources if n else pd.DataFrame(),
        "distances": [0.9 - 0.1 * i for i in range(n)],
        "filters": {"temporal": {"type": "month", "month": 1, "year": 2027}, "location": {"type": "city", "value": "Nice"}},
        "corpus_distance": corpus_distance if n else None,
    }


def test_query_features_never_contain_the_question():
    secret = "Concert de jazz pour Jeanne Dupont, 06 12 34 56 78"
    result = retrieval() | {"usage": {"embedding_tokens": 12, "prompt_tokens": 3000, "completion_tokens": 150}}
    features = query_features(secret, result, THEMES, latency_ms=1200, index_version="3", cost_usd=0.00144)

    assert "Jeanne" not in json.dumps(features) and "06 12" not in json.dumps(features)
    assert features | {"timestamp": None} == {
        "timestamp": None, "status": "ok", "theme": "musique", "location_filter": "city", "month_filter": "oui",
        "question_length": len(secret), "n_words": 11, "n_results": 2, "top_distance": 0.8,
        "corpus_distance": 0.8, "top_department": "Var", "latency_ms": 1200, "index_version": "3",
        "embedding_tokens": 12, "prompt_tokens": 3000, "completion_tokens": 150, "cost_usd": 0.00144,
    }


def test_error_features_keep_only_the_exception_type():
    features = error_features("Concert pour Jeanne Dupont", "APITimeoutError", THEMES, latency_ms=30000)
    assert "Jeanne" not in json.dumps(features)
    assert features["status"] == "error" and features["error_type"] == "APITimeoutError"
    assert features["theme"] == "musique" and features["latency_ms"] == 30000
    assert "n_results" not in features


def test_query_features_without_result():
    features = query_features("Que faire ?", retrieval(n=0), THEMES)
    assert features["n_results"] == 0 and features["top_distance"] is None
    assert features["corpus_distance"] is None and features["top_department"] == "aucun"


# --- Journal des questions ---------------------------------------------------------

@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    yield MlflowClient(uri)
    mlflow.set_tracking_uri("")


@pytest.fixture
def monitoring_experiment(local_mlflow, isolated_params, tmp_path):
    local_mlflow.create_experiment(isolated_params.monitoring.experiment,
                                   artifact_location=(tmp_path / "artifacts").as_uri())
    return local_mlflow


def record(i=0, when=None, **overrides):
    when = when or datetime.now(UTC)
    return {"timestamp": when.isoformat(timespec="seconds"), "theme": "musique", "location_filter": "city",
            "month_filter": "non", "question_length": 30 + i, "n_words": 6, "n_results": 5,
            "top_distance": 0.8, "corpus_distance": 0.8, "top_department": "Var", "latency_ms": 900,
            "index_version": "3"} | overrides


def test_environment_is_declared_explicitly(monkeypatch):
    monkeypatch.delenv("APP_ENVIRONMENT", raising=False)
    monkeypatch.setenv("CONTAINER_APP_NAME", "puls-events-api")  # pas un indicateur fiable
    assert environment() == "local"
    monkeypatch.setenv("APP_ENVIRONMENT", " Azure ")
    assert environment() == "azure"
    monkeypatch.setenv("APP_ENVIRONMENT", "")
    assert environment() == "local"


def test_query_log_writes_local_jsonl_without_mlflow(isolated_params):
    log = QueryLog(isolated_params, upload=False)
    log.record(record(1))
    log.record(record(2))

    files = list(isolated_params.paths.query_log_dir.glob("queries-*.jsonl"))
    assert len(files) == 1
    assert [json.loads(line)["question_length"] for line in files[0].read_text(encoding="utf-8").splitlines()] == [31, 32]
    assert log.flush() == 0


def test_upload_batch_creates_tagged_run_with_jsonl_artifact(monitoring_experiment, isolated_params, monkeypatch):
    monkeypatch.setenv("APP_ENVIRONMENT", "azure")
    run_id = upload_batch([record(1), record(2)], isolated_params)

    run = monitoring_experiment.get_run(run_id)
    assert run.data.tags[KIND_TAG] == KIND and run.data.tags[ENVIRONMENT_TAG] == "azure"
    assert run.data.metrics["n_queries"] == 2 and run.info.status == "FINISHED"
    loaded = query_drift.load_mlflow_queries(isolated_params, datetime.now(UTC) - timedelta(days=1))
    assert [r["question_length"] for r in loaded] == [31, 32]
    assert {r["environment"] for r in loaded} == {"azure"}


def test_query_log_flushes_in_batches(isolated_params, monkeypatch):
    sent = []
    monkeypatch.setattr("src.monitoring.query_log.upload_batch", lambda batch, params: sent.append(list(batch)))
    settings = isolated_params.monitoring.query_log.model_copy(update={"flush_every": 2})
    params = isolated_params.model_copy(update={
        "monitoring": isolated_params.monitoring.model_copy(update={"query_log": settings})})
    log = QueryLog(params, upload=True)
    # Envoi synchrone pour le test (en production : thread en arrière-plan).
    monkeypatch.setattr("src.monitoring.query_log.threading.Thread",
                        lambda target, **_: type("T", (), {"start": staticmethod(target)})())

    for i in range(5):
        log.record(record(i))
    assert [len(batch) for batch in sent] == [2, 2]
    assert log.flush() == 1  # arrêt de l'API : dernier lot


def test_failed_upload_keeps_records_for_next_flush(isolated_params, monkeypatch):
    calls = []

    def flaky(batch, params):
        calls.append(len(batch))
        if len(calls) == 1:
            raise ConnectionError("DagsHub injoignable")

    monkeypatch.setattr("src.monitoring.query_log.upload_batch", flaky)
    log = QueryLog(isolated_params, upload=True)
    log.record(record(1))

    assert log.flush() == 0
    log.record(record(2))
    assert log.flush() == 2 and calls == [1, 2]


# --- Rapports Evidently ------------------------------------------------------------

def frames(shift=0.0, n=200, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "x": rng.normal(shift, 1, n),
        "y": rng.normal(0, 1, n),
        "c": rng.choice(["a", "b"], n),
        "empty": [None] * n,
    })


def test_drift_report_detects_shift_and_skips_empty_columns(tmp_path):
    result = drift_report(frames(), frames(shift=3, seed=1), ["x", "y", "empty"], ["c"], 0.5, tmp_path / "r.html")

    assert set(result["columns"]) == {"x", "y", "c"}
    assert result["drifted_columns"] == ["x"] and result["n_drifted_columns"] == 1
    assert result["dataset_drift"] is False  # 1 colonne sur 3 < 50 %
    assert result["n_reference"] == result["n_current"] == 200
    assert (tmp_path / "r.html").stat().st_size > 1000


def test_summarize_reads_evidently_snapshot():
    snapshot = {
        "metrics": [{"id": "m1", "value": 0.3}, {"id": "m2", "value": 0.01}, {"id": "m0", "value": {"count": 1}}],
        "tests": [
            {"metric_config": {"metric_id": "m0", "params": {"type": "evidently:metric_v2:DriftedColumnsCount"}}, "status": "SUCCESS"},
            {"metric_config": {"metric_id": "m1", "params": {"type": "evidently:metric_v2:ValueDrift", "column": "x",
                                                            "method": "Wasserstein", "threshold": 0.1}}, "status": "FAIL"},
            {"metric_config": {"metric_id": "m2", "params": {"type": "evidently:metric_v2:ValueDrift", "column": "c",
                                                            "method": "Jensen-Shannon", "threshold": 0.1}}, "status": "SUCCESS"},
        ],
    }
    result = summarize(snapshot, drift_share=0.5)
    assert result["columns"]["x"] == {"score": 0.3, "method": "Wasserstein", "threshold": 0.1, "drift": True}
    assert result["drifted_columns"] == ["x"] and result["dataset_drift"] is True  # 1/2 ≥ 0,5


# --- Étape corpus_drift ------------------------------------------------------------

def corpus_event(uid, city="Nice", title="Concert", begin="2026-12-10T20:00:00+01:00"):
    return {"uid": uid, "title_fr": title, "keywords_fr": [], "description_fr": "",
            "longdescription_fr": "<p>Un concert</p>", "firstdate_begin": begin,
            "lastdate_end": "2026-12-10T23:00:00+01:00", "location_department": "Alpes-Maritimes",
            "location_city": city, "attendancemode": '{"id": 1}'}


def write_snapshot(params, events, snapshot_date):
    write_json(params.paths.raw_events, events)
    write_json(params.paths.ingest_metrics, {"snapshot_date": snapshot_date})


def test_corpus_drift_first_run_has_no_reference(isolated_params, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    write_snapshot(isolated_params, [corpus_event(str(i)) for i in range(30)], "2026-11-30")

    metrics = corpus_drift.run(isolated_params)

    assert metrics["status"] == "no_reference" and metrics["n_current"] == 30
    assert isolated_params.paths.corpus_drift_report.exists()
    history = read_json(isolated_params.paths.corpus_reference)["snapshots"]
    assert [h["snapshot_date"] for h in history] == ["2026-11-30"]


def test_corpus_drift_compares_with_previous_collection(isolated_params, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    write_snapshot(isolated_params, [corpus_event(str(i)) for i in range(60)], "2026-11-23")
    corpus_drift.run(isolated_params)

    # Une semaine plus tard : le corpus bascule de Nice vers Marseille, sur d'autres thèmes.
    moved = [corpus_event(f"n{i}", city="Marseille", title="Randonnée", begin="2027-03-01T10:00:00+01:00")
             for i in range(60)]
    write_snapshot(isolated_params, moved, "2026-11-30")
    metrics = corpus_drift.run(isolated_params)

    assert metrics["status"] == "drift" and metrics["reference_date"] == "2026-11-23"
    assert {"city", "theme", "start_in_days"} <= set(metrics["drifted_columns"])
    assert metrics["n_new_events"] == 60 and metrics["n_removed_events"] == 60
    assert json.loads(isolated_params.paths.corpus_drift_metrics.read_text(encoding="utf-8"))["status"] == "drift"

    # Relance sur la même collecte (code modifié) : toujours comparée à la précédente.
    again = corpus_drift.run(isolated_params)
    assert again["reference_date"] == "2026-11-23" and again["status"] == "drift"
    history = read_json(isolated_params.paths.corpus_reference)["snapshots"]
    assert [h["snapshot_date"] for h in history] == ["2026-11-23", "2026-11-30"]


def test_corpus_drift_logs_report_to_mlflow(monitoring_experiment, isolated_params):
    write_snapshot(isolated_params, [corpus_event(str(i)) for i in range(30)], "2026-11-30")
    corpus_drift.run(isolated_params)

    experiment = monitoring_experiment.get_experiment_by_name(isolated_params.monitoring.experiment)
    [run] = monitoring_experiment.search_runs([experiment.experiment_id])
    assert run.data.tags["kind"] == "corpus_drift" and run.data.tags["status"] == "no_reference"
    assert {a.path for a in monitoring_experiment.list_artifacts(run.info.run_id)} == {
        "corpus_drift.html", "corpus_drift.json"}


# --- Étape query_drift -------------------------------------------------------------

class FakeChatbot:
    """Recherche factice : questions de référence proches du corpus, avec un résultat."""

    def retrieve(self, question, k=None):
        return retrieval(n=5, department="Bouches-du-Rhône", corpus_distance=0.85)


NOW = datetime(2026, 12, 1, 6, 0, tzinfo=UTC)


def write_local_queries(params, records):
    directory = params.paths.query_log_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "queries-2026-11-30.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def local_params(isolated_params, **query_drift_settings):
    """Questions locales surveillées ; jeu de référence réel du dépôt."""
    settings = isolated_params.monitoring.query_drift.model_copy(update={"environments": ["local"]} | query_drift_settings)
    return isolated_params.model_copy(update={
        "monitoring": isolated_params.monitoring.model_copy(update={"query_drift": settings}),
        "paths": isolated_params.paths.model_copy(update={"reference_set": PROJECT_ROOT / "tests/eval/reference_set.json"}),
    })


def test_query_drift_needs_enough_recent_queries(isolated_params, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    params = local_params(isolated_params, min_queries=5)
    old = NOW - timedelta(days=30)
    write_local_queries(params, [record(i, when=NOW - timedelta(hours=1)) for i in range(4)]
                        + [record(i, when=old) for i in range(10)])

    metrics = query_drift.run(params, chatbot=FakeChatbot(), now=NOW)

    assert metrics["status"] == "insufficient_data" and metrics["n_current"] == 4
    assert params.paths.query_drift_report.exists()


def test_query_drift_ignores_other_environments(isolated_params, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    params = isolated_params  # environnements surveillés : azure seulement
    write_local_queries(params, [record(i, when=NOW - timedelta(hours=1)) for i in range(50)])
    assert query_drift.run(params, chatbot=FakeChatbot(), now=NOW)["n_current"] == 0


def test_query_drift_flags_off_topic_traffic(isolated_params, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    params = local_params(isolated_params, min_queries=20)
    write_json(params.paths.corpus_reference, {"snapshots": [{"snapshot_date": "2026-11-30", "features": [
        {"theme": "musique"}] * 8 + [{"theme": "emploi"}] * 2}]})
    # Trafic réel : questions courtes, hors sujet, sans filtre ni résultat proche.
    queries = [record(i, when=NOW - timedelta(hours=i), theme="autre", location_filter="aucun",
                      question_length=12, n_words=2, corpus_distance=1.35, top_distance=1.35,
                      top_department="Var", n_results=5 if i % 2 else 0) for i in range(40)]
    write_local_queries(params, queries)

    metrics = query_drift.run(params, chatbot=FakeChatbot(), now=NOW)

    assert metrics["status"] == "drift" and metrics["n_current"] == 40
    assert metrics["reference"]["n_queries"] == len(read_json(params.paths.reference_set)["cases"])
    assert {"corpus_distance", "question_length", "location_filter"} <= set(metrics["drifted_columns"])
    assert metrics["out_of_domain_rate"] == 1.0 and metrics["no_result_rate"] == 0.5
    assert metrics["reference"]["out_of_domain_rate"] == 0.0
    assert metrics["theme_distance"] == 1.0  # « autre » n'existe pas dans le corpus


def test_theme_gap_lists_under_served_themes():
    queries = pd.DataFrame({"theme": ["musique"] * 6 + ["nature"] * 3 + ["autre"]})
    gap = query_drift.theme_gap(queries, {"musique": 0.2, "nature": 0.3, "emploi": 0.5})
    assert gap["under_served_themes"] == ["musique"]  # 60 % des questions, 20 % du corpus
    assert 0 < gap["theme_distance"] < 1


# --- Observabilité (B6) : bilan d'exploitation --------------------------------------

def test_numeric_metrics_flattens_and_sanitizes_for_mlflow():
    metrics = {"status": "ok", "n_current": 3, "dataset_drift": False, "drifted_columns": ["x"],
               "operations": {"latency_p95_ms": 900.0, "errors_by_type": {"Erreur réseau": 2}, "cost_usd": None}}
    assert numeric_metrics(metrics) == {
        "n_current": 3.0, "dataset_drift": 0.0, "operations.latency_p95_ms": 900.0,
        "operations.errors_by_type.Erreur r_seau": 2.0,
    }


def test_operations_summary_counts_errors_latency_tokens_and_cost():
    ok = [record(i, latency_ms=1000 * (i + 1), status="ok", embedding_tokens=10, prompt_tokens=3000,
                 completion_tokens=100, cost_usd=0.0014) for i in range(4)]
    errors = [{"timestamp": "2026-12-01T05:00:00+00:00", "status": "error", "error_type": "APITimeoutError",
               "latency_ms": 30000}]
    summary = operations_summary(pd.DataFrame(ok + errors))

    assert summary["n_requests"] == 5 and summary["n_errors"] == 1 and summary["error_rate"] == 0.2
    assert summary["errors_by_type"] == {"APITimeoutError": 1}
    assert summary["latency_p50_ms"] == 3000.0 and summary["latency_p95_ms"] > 4000
    assert summary["tokens"] == {"embedding_tokens": 40, "prompt_tokens": 12000, "completion_tokens": 400}
    assert summary["cost_usd"] == 0.0056 and summary["cost_usd_per_request"] == 0.0014


def test_operations_summary_handles_batches_without_tokens():
    # Lots envoyés avant l'étape B6 : ni statut, ni tokens.
    summary = operations_summary(pd.DataFrame([record(i) for i in range(3)]))
    assert summary["n_requests"] == 3 and summary["n_errors"] == 0 and "cost_usd" not in summary
    assert operations_summary(pd.DataFrame()) == {"n_requests": 0}


def test_query_drift_excludes_errors_from_drift_but_reports_them(isolated_params):
    params = local_params(isolated_params, min_queries=5)
    when = NOW - timedelta(hours=1)
    queries = [record(i, when=when, status="ok", cost_usd=0.001) for i in range(4)]
    queries += [{"timestamp": when.isoformat(), "status": "error", "error_type": "RateLimitError",
                 "latency_ms": 500, "question_length": 20, "n_words": 4, "theme": "autre"}] * 3
    write_local_queries(params, queries)

    metrics = query_drift.run(params, chatbot=FakeChatbot(), now=NOW)

    assert metrics["status"] == "insufficient_data" and metrics["n_current"] == 4  # erreurs exclues
    assert metrics["operations"]["n_requests"] == 7 and metrics["operations"]["n_errors"] == 3
    assert metrics["operations"]["errors_by_type"] == {"RateLimitError": 3}
