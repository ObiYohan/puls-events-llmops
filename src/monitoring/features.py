"""Variables surveillées pour la dérive du corpus et des requêtes.

Aucune donnée personnelle : une question est réduite à des catégories (thème,
filtres détectés) et à des nombres (longueur, distances). Ni texte, ni hash.
Module sans dépendance lourde : il est utilisé par l'API.
"""

import json
import re
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

import pandas as pd

from src.chatbot import strip_accents

NO_THEME = "autre"
NONE = "aucun"

ATTENDANCE_MODES = {1: "sur_place", 2: "en_ligne", 3: "mixte"}

# Colonnes comparées par Evidently (les autres champs sont informatifs).
CORPUS_NUMERICAL = ["start_in_days", "duration_days", "description_length", "n_keywords"]
CORPUS_CATEGORICAL = ["theme", "department", "city", "attendance"]
QUERY_NUMERICAL = ["question_length", "n_words", "n_results", "top_distance", "corpus_distance"]
QUERY_CATEGORICAL = ["theme", "location_filter", "month_filter", "top_department"]


@lru_cache(maxsize=8)
def _theme_patterns(themes: tuple[tuple[str, tuple[str, ...]], ...]) -> list[tuple[str, re.Pattern]]:
    """Une expression par thème : termes en mots entiers, pluriel en -s/-x accepté."""
    patterns = []
    for name, terms in themes:
        alternatives = "|".join(re.escape(strip_accents(term.lower())) for term in terms)
        patterns.append((name, re.compile(rf"(?<![\w-])(?:{alternatives})[sx]?(?![\w-])")))
    return patterns


def theme_of(text: str, themes: dict[str, list[str]]) -> str:
    """Premier thème (dans l'ordre de ``params.yaml``) dont un terme apparaît dans le texte."""
    normalized = strip_accents((text or "").lower())
    frozen = tuple((name, tuple(terms)) for name, terms in themes.items())
    for name, pattern in _theme_patterns(frozen):
        if pattern.search(normalized):
            return name
    return NO_THEME


def _keywords(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(k) for k in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return [str(k) for k in parsed] if isinstance(parsed, list) else [value]
        except json.JSONDecodeError:
            return [value]
    return []


def _attendance(value: Any) -> str:
    try:
        data = json.loads(value) if isinstance(value, str) else value
        return ATTENDANCE_MODES.get(int(data["id"]), NONE)
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        return NONE


def event_features(event: dict[str, Any], snapshot_date: str, themes: dict[str, list[str]],
                   description_length: int) -> dict[str, Any]:
    """Variables d'un événement du corpus (``description_length`` : texte sans HTML)."""
    keywords = _keywords(event.get("keywords_fr"))
    begin = pd.to_datetime(event.get("firstdate_begin"), utc=True, errors="coerce")
    end = pd.to_datetime(event.get("lastdate_end"), utc=True, errors="coerce")
    snapshot = pd.Timestamp(snapshot_date, tz="UTC")
    theme_text = " ".join([str(event.get("title_fr") or ""), *keywords, str(event.get("description_fr") or "")])
    return {
        "uid": str(event["uid"]),
        "theme": theme_of(theme_text, themes),
        "department": event.get("location_department") or NONE,
        "city": event.get("location_city") or NONE,
        "attendance": _attendance(event.get("attendancemode")),
        "start_in_days": None if pd.isna(begin) else round((begin - snapshot).total_seconds() / 86400, 1),
        "duration_days": None if pd.isna(begin) or pd.isna(end) else round((end - begin).total_seconds() / 86400, 1),
        "description_length": description_length,
        "n_keywords": len(keywords),
    }


STATUS_OK = "ok"
STATUS_ERROR = "error"
TOKEN_KEYS = ("embedding_tokens", "prompt_tokens", "completion_tokens")


def _base_features(query: str, themes: dict[str, list[str]], latency_ms: int | None,
                   index_version: str | None) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "theme": theme_of(query, themes),
        "question_length": len(query),
        "n_words": len(query.split()),
        "latency_ms": latency_ms,
        "index_version": index_version,
    }


def error_features(query: str, error_type: str, themes: dict[str, list[str]],
                   latency_ms: int | None = None, index_version: str | None = None) -> dict[str, Any]:
    """Variables d'une requête en erreur (B6) : type d'exception, jamais le message."""
    return _base_features(query, themes, latency_ms, index_version) | {
        "status": STATUS_ERROR, "error_type": error_type,
    }


def query_features(query: str, result: dict[str, Any], themes: dict[str, list[str]],
                   latency_ms: int | None = None, index_version: str | None = None,
                   cost_usd: float | None = None) -> dict[str, Any]:
    """Variables pseudonymisées d'une question et de sa recherche (jamais le texte).

    ``result`` : sortie de ``EventChatbot.retrieve`` ou ``chat`` (sources,
    distances, filtres, distance au plus proche chunk du corpus, tokens).
    """
    sources: pd.DataFrame = result["sources"]
    distances = list(result["distances"])
    filters = result.get("filters") or {}
    location = filters.get("location")
    top_department = NONE
    if not sources.empty and "location_department" in sources.columns:
        top_department = sources.iloc[0]["location_department"] or NONE
    corpus_distance = result.get("corpus_distance")
    usage = result.get("usage") or {}
    return _base_features(query, themes, latency_ms, index_version) | {
        "status": STATUS_OK,
        "location_filter": location["type"] if location else NONE,
        "month_filter": "oui" if filters.get("temporal") else "non",
        "n_results": int(sources["uid"].nunique()) if not sources.empty else 0,
        "top_distance": round(float(min(distances)), 4) if distances else None,
        "corpus_distance": None if corpus_distance is None else round(float(corpus_distance), 4),
        "top_department": str(top_department),
        **{key: int(usage.get(key, 0)) for key in TOKEN_KEYS},
        "cost_usd": cost_usd,
    }
