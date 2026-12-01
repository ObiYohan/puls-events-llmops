from src.config import get_params
from src.pipeline import summary
from src.pipeline.evaluate import METRICS
from src.pipeline.utils import write_json

INDEX = {"n_vectors": 1505, "n_events": 1346, "embedding_model": "text-embedding-3-small", "dim": 1536}


def evaluation(score=0.95):
    return {name: score for name in METRICS} | {
        "evaluated_on": "2026-11-27", "judge_model": "gpt-5-mini", "judge_reasoning_effort": "low",
        "n_cases": 24, "valid": True, "n_metric_errors": 0,
    }


def test_render_promoted_run():
    promotion = {"promote": True, "new_version": "2", "registered_model": "puls-events-rag",
                 "previous_champion": "1", "reasons": ["au moins aussi bon que le champion"]}
    text = summary.render(INDEX, evaluation(), promotion, get_params().evaluation.thresholds)
    assert "1505 chunks" in text
    assert "| faithfulness | 0.95 ✅ |" in text
    assert "promue" in text and "version 2" in text


def test_render_rejected_run_and_failed_threshold():
    promotion = {"promote": False, "new_version": None, "registered_model": "puls-events-rag",
                 "previous_champion": "1", "reasons": ["seuil(s) non atteint(s)"]}
    text = summary.render(None, evaluation(score=0.1), promotion, get_params().evaluation.thresholds)
    assert "❌" in text and "refusée" in text and "version 1" in text


def test_run_appends_to_github_summary_and_warns_on_rejection(isolated_params, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(summary, "get_params", lambda: isolated_params)
    write_json(isolated_params.paths.index_metrics, INDEX)
    write_json(isolated_params.paths.eval_metrics, evaluation())
    write_json(isolated_params.paths.promotion_report, {
        "promote": False, "new_version": None, "registered_model": "m", "previous_champion": "1", "reasons": ["recul"],
    })
    target = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(target))

    summary.run()

    assert "Pipeline RAG" in target.read_text(encoding="utf-8")
    assert "::warning::Version non promue : recul" in capsys.readouterr().out


def test_run_without_outputs_prints_header(isolated_params, monkeypatch, capsys):
    monkeypatch.setattr(summary, "get_params", lambda: isolated_params)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    summary.run()
    assert "Pipeline RAG" in capsys.readouterr().out


# --- Dérive (B5) -------------------------------------------------------------------

CORPUS_DRIFT = {"status": "ok", "reference_date": "2026-11-27", "snapshot_date": "2026-11-30",
                "n_new_events": 70, "n_removed_events": 121, "drifted_columns": ["city"], "n_drifted_columns": 1}
QUERY_DRIFT = {"status": "drift", "n_current": 40, "drifted_columns": ["corpus_distance", "theme"],
               "n_drifted_columns": 2, "out_of_domain_rate": 0.25, "no_result_rate": 0.05,
               "under_served_themes": ["musique"]}


def test_render_drift_sections():
    text = summary.render(None, None, None, get_params().evaluation.thresholds, CORPUS_DRIFT, QUERY_DRIFT)
    assert "2026-11-27 → 2026-11-30" in text and "stable (dérive isolée : city)" in text
    assert "70 nouveaux, 121 retirés" in text
    assert "**dérive** (2 colonne(s) : corpus_distance, theme)" in text
    assert "hors sujet 25%" in text and "rares dans le corpus : musique" in text


def test_render_drift_without_data():
    corpus = {"status": "no_reference", "n_current": 1216}
    queries = {"status": "insufficient_data", "n_current": 3, "min_queries": 20}
    text = summary.render(None, None, None, get_params().evaluation.thresholds, corpus, queries)
    assert "première collecte (1216 événements)" in text and "3 question(s) reçue(s), minimum 20" in text


def test_drift_warnings_only_for_drift():
    assert summary.drift_warnings(CORPUS_DRIFT, QUERY_DRIFT) == ["Dérive des requêtes : corpus_distance, theme"]
    assert summary.drift_warnings(None, None) == []


def test_render_operations_and_error_warning():
    queries = QUERY_DRIFT | {"operations": {
        "n_requests": 42, "n_errors": 2, "error_rate": 0.0476, "errors_by_type": {"RateLimitError": 2},
        "latency_p50_ms": 2100.0, "latency_p95_ms": 7800.0, "cost_usd": 0.0601, "cost_usd_per_request": 0.00150,
    }}
    text = summary.render(None, None, None, get_params().evaluation.thresholds, None, queries)
    assert "42 requête(s), erreurs 5%, latence p50 2100 ms / p95 7800 ms" in text
    assert "coût estimé 0.0601 $ (0.00150 $ par requête)" in text and "RateLimitError × 2" in text
    assert "API : 2 requête(s) en erreur sur 42 (5%)" in summary.drift_warnings(None, queries)


def test_render_operations_skipped_without_traffic():
    queries = {"status": "insufficient_data", "n_current": 0, "min_queries": 20, "operations": {"n_requests": 0}}
    text = summary.render(None, None, None, get_params().evaluation.thresholds, None, queries)
    assert "Exploitation" not in text
