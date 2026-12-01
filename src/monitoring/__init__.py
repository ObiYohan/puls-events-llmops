"""Surveillance (B5) : dérive du corpus et des requêtes.

``features`` et ``query_log`` sont importés par l'API : ils ne dépendent ni
d'Evidently ni de DVC (absents de l'image Docker). Les rapports de dérive
(``corpus_drift``, ``query_drift``) sont des étapes du pipeline.
"""
