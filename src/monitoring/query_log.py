"""Journal des questions reçues par l'API, pour la dérive des requêtes (B5).

Chaque question est réduite à des variables pseudonymisées
(``features.query_features``) : ni texte, ni hash. Les enregistrements sont :

- ajoutés à un fichier JSONL local par jour (``paths.query_log_dir``) ;
- envoyés par lots à MLflow (expérience ``monitoring.experiment``, un run par
  lot, tags ``kind=query_log`` et ``environment`` = ``APP_ENVIRONMENT``) si
  ``MLFLOW_TRACKING_URI`` est définie : les
  journaux d'Azure Container Apps ne sont pas conservés (``--logs-destination
  none``) et le disque du conteneur disparaît à la mise en veille.

L'envoi se fait en arrière-plan toutes les ``flush_every`` questions et à
l'arrêt de l'API. Un échec d'envoi n'affecte jamais ``/ask`` : le lot reste en
mémoire (au plus ``max_buffer`` enregistrements) et repart au lot suivant.
"""

import json
import logging
import os
import tempfile
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import Params, get_secret

logger = logging.getLogger(__name__)

TRACKING_URI_VAR = "MLFLOW_TRACKING_URI"
KIND_TAG = "kind"
KIND = "query_log"
ENVIRONMENT_TAG = "environment"
ARTIFACT_DIR = "queries"
# Environnement d'exécution, déclaré explicitement (« azure » sur la Container App).
# Azure Container Apps ne fournit pas de variable fiable pour le détecter.
ENVIRONMENT_VAR = "APP_ENVIRONMENT"
DEFAULT_ENVIRONMENT = "local"


def environment() -> str:
    """Valeur de ``APP_ENVIRONMENT`` (« azure » en production), « local » par défaut."""
    return os.environ.get(ENVIRONMENT_VAR, "").strip().lower() or DEFAULT_ENVIRONMENT


class QueryLog:
    def __init__(self, params: Params, upload: bool | None = None):
        self.params = params
        self.directory = Path(params.paths.query_log_dir)
        self.settings = params.monitoring.query_log
        self.upload = get_secret(TRACKING_URI_VAR) is not None if upload is None else upload
        self._buffer: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()

    def record(self, features: dict[str, Any]) -> None:
        """Ajoute un enregistrement ; déclenche un envoi en arrière-plan si le lot est plein."""
        self._append_local(features)
        if not self.upload:
            return
        with self._lock:
            self._buffer.append(features)
            overflow = len(self._buffer) - self.settings.max_buffer
            if overflow > 0:
                del self._buffer[:overflow]
                logger.warning("query_log_dropped", extra={"n_records": overflow})
            full = len(self._buffer) >= self.settings.flush_every
        if full:
            threading.Thread(target=self.flush, name="query-log-flush", daemon=True).start()

    def _append_local(self, features: dict[str, Any]) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"queries-{datetime.now(UTC):%Y-%m-%d}.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(features, ensure_ascii=False) + "\n")
        except OSError:
            logger.exception("query_log_local_failed")

    def flush(self) -> int:
        """Envoie le lot en attente à MLflow ; renvoie le nombre d'enregistrements envoyés."""
        if not self.upload:
            return 0
        with self._flush_lock:
            with self._lock:
                batch, self._buffer = self._buffer, []
            if not batch:
                return 0
            try:
                upload_batch(batch, self.params)
            except Exception:
                logger.exception("query_log_upload_failed", extra={"n_records": len(batch)})
                with self._lock:
                    self._buffer = (batch + self._buffer)[-self.settings.max_buffer:]
                return 0
            logger.info("query_log_uploaded", extra={"n_records": len(batch)})
            return len(batch)


def upload_batch(batch: list[dict[str, Any]], params: Params) -> str:
    """Un run MLflow par lot : fichier JSONL en artefact, tags de filtrage. Renvoie l'id du run."""
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(os.environ[TRACKING_URI_VAR])
    client = MlflowClient()
    name = params.monitoring.experiment
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)
    timestamps = sorted(record["timestamp"] for record in batch)
    run = client.create_run(
        experiment_id,
        run_name=f"queries-{timestamps[0][:10]}",
        tags={KIND_TAG: KIND, ENVIRONMENT_TAG: environment(), "first_timestamp": timestamps[0],
              "last_timestamp": timestamps[-1]},
    )
    run_id = run.info.run_id
    try:
        client.log_metric(run_id, "n_queries", len(batch))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"queries-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in batch), encoding="utf-8")
            client.log_artifact(run_id, str(path), ARTIFACT_DIR)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    return run_id
