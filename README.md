# Puls-Events : chatbot RAG industrialisé (LLMOps)

Chatbot de recommandation d'événements culturels en région Provence-Alpes-Côte d'Azur,
construit en RAG (recherche dans un index d'événements, puis génération de la réponse
par un LLM). Ce dépôt industrialise le prototype initial : collecte et réindexation
automatiques, versionnage, évaluation comme condition de mise en production,
déploiement continu, détection de dérive, observabilité et sécurité.

Projet final du parcours AI Engineer (OpenClassrooms), pour le client fictif Puls-Events.

**API en ligne :** https://puls-events-api.bluecoast-d14da773.francecentral.azurecontainerapps.io/docs
(premier appel ≈ 30 s si l'application était en veille ; 10 questions par minute et par client).

## Ce qui est industrialisé

| Besoin | Mise en œuvre |
|---|---|
| **B1** Ingestion planifiée et réindexation | GitHub Actions chaque lundi : collecte OpenAgenda → chunks → embeddings (incrémentaux) → index FAISS |
| **B2** Versionnage et retour arrière | DVC (données, index, métriques) avec stockage sur DagsHub ; `params.yaml` centralise tous les réglages |
| **B3** Suivi et registre | MLflow (DagsHub) : un run par évaluation (paramètres, scores, tokens, coût), registre `puls-events-rag` avec alias `champion` |
| **B4** Évaluation avant mise en production | DeepEval sur 24 questions de référence, juge distinct du générateur ; promotion seulement si les seuils sont atteints et sans recul face au champion |
| **B5** Dérive du corpus et des requêtes | Evidently : collecte vs collecte précédente ; questions réelles vs jeu de référence, thèmes demandés vs corpus, part de questions hors sujet |
| **B6** Observabilité | Logs JSON, latence, tokens et coût par requête, erreurs ; `/stats` ; bilan hebdomadaire dans MLflow |
| **B7** Sécurité | Secrets en variables d'environnement, aucune question stockée en clair, erreurs génériques, CORS restreint, limite de débit et budget journalier, en-têtes HTTP |

## Architecture

```mermaid
flowchart LR
    OA[(OpenAgenda<br/>OpenDataSoft)] --> P
    subgraph P[GitHub Actions : pipeline hebdomadaire]
        direction LR
        I[ingest] --> C[chunk] --> E[embed] --> B[build_index] --> V[evaluate] --> PR[promote]
        I --> CD[corpus_drift]
        B --> QD[query_drift]
    end
    E <-->|embeddings| AZ[Azure OpenAI<br/>France Central]
    V <-->|génération + juge| AZ
    P <-->|dvc pull / push| DVC[(DagsHub<br/>stockage DVC)]
    PR -->|run + alias champion| ML[(DagsHub<br/>MLflow)]
    CD & QD -->|rapports Evidently| ML
    PR -->|POST /reload si promu| API
    subgraph Azure[Azure Container Apps]
        API[API FastAPI<br/>0 à 1 réplique]
    end
    GH[ghcr.io<br/>image publique] -->|déploiement continu| API
    API -->|télécharge l'index champion| ML
    API <-->|question / réponse| AZ
    API -->|lots de questions pseudonymisées| ML
```

- **Modèles (Azure OpenAI)** : `text-embedding-3-small` (embeddings), `gpt-4.1-mini` (génération),
  `gpt-5-mini` (juge de l'évaluation).
- **L'image Docker ne contient aucune donnée** : au démarrage, l'API télécharge depuis MLflow
  l'index de la version `champion`. `/reload` charge le nouveau champion sans redéploiement.
- **Pourquoi Azure** : l'API Mistral du prototype n'est plus accessible en plan gratuit et les
  Spaces Docker de Hugging Face sont devenus payants ; le crédit Azure for Students (100 $) couvre
  le projet. Coût réel du développement : quelques dollars, dont ≈ 0,42 $ par évaluation complète.

## Démarrage rapide (local)

Prérequis : Python 3.13, [uv](https://docs.astral.sh/uv/), un accès Azure OpenAI et un compte DagsHub.

```bash
uv sync                          # dépendances (API, pipeline, évaluation, surveillance, tests)
cp .env.example .env             # puis renseigner les valeurs (voir ci-dessous)
uv run pytest tests/             # 238 tests, sans réseau ni secret (LLM simulé, MLflow local)
uv run uvicorn api.main_api:app --reload   # http://localhost:8000/docs
```

Avec `MLFLOW_TRACKING_URI` renseignée, l'API locale sert le champion du registre ; sans elle,
elle sert l'index local produit par `dvc repro`. Avec Docker : `docker compose up --build`.

### Variables d'environnement (`.env`)

| Variable | Rôle |
|---|---|
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` | Ressource Azure OpenAI (embeddings, génération, juge) |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | MLflow sur DagsHub (le mot de passe est le token DagsHub) |
| `ADMIN_API_KEY` | Protège `/reload` ; absente, l'endpoint est désactivé |
| `ALLOWED_ORIGINS` | Origines CORS autorisées, séparées par des virgules (aucune par défaut) |
| `APP_ENVIRONMENT` | `azure` sur la Container App, vide en local (étiquette des lots de questions) |

Aucune clé n'a de valeur par défaut. `.env` n'est jamais commité.

## Pipeline (DVC)

```bash
uv run dvc pull                  # données et index de la dernière exécution
uv run dvc repro                 # pipeline complet (évaluation payante : ≈ 0,42 $)
uv run dvc repro -s corpus_drift # une seule étape, sans ses dépendances
uv run dvc metrics show          # métriques de toutes les étapes
```

| Étape | Rôle | Coût Azure |
|---|---|---|
| `ingest` | Collecte des événements PACA ; écarte doublons, événements passés, dates factices, données des contributeurs | – |
| `corpus_drift` | Dérive du corpus face à la collecte précédente (Evidently) | – |
| `chunk` | HTML → texte, découpage en chunks de 400 tokens | – |
| `embed` | Embeddings des seuls chunks nouveaux ou modifiés (cache par hash) | quelques centimes au plus |
| `build_index` | Index FAISS + chunks + manifeste (l'artefact servi) | – |
| `evaluate` | 24 questions de référence, 4 métriques DeepEval, juge `gpt-5-mini` | ≈ 0,42 $ |
| `query_drift` | Dérive des questions reçues et bilan d'exploitation de la semaine | ≈ 0 $ |
| `promote` | Run MLflow, décision, enregistrement du champion | – |

Une étape dont les entrées n'ont pas changé est sautée : une semaine sans nouvel événement ne coûte rien.

**Retour arrière** : `git checkout <commit> -- dvc.lock && uv run dvc checkout` restaure données et
index d'une exécution passée ; côté production, déplacer l'alias `champion` sur une version
antérieure dans MLflow puis appeler `/reload`.

## Évaluation et mise en production

Jeu de référence : [tests/eval/reference_set.json](tests/eval/reference_set.json), 24 questions
sans date absolue (`{mois_prochain}` résolu à l'exécution) : thème, thème + ville,
ville + mois, département.

| Métrique (DeepEval) | Seuil | Champion actuel (v3, 30/11/2026) |
|---|---|---|
| Faithfulness | 0,88 | 0,980 |
| Answer relevancy | 0,88 | 0,988 |
| Contextual precision | 0,80 | 0,926 |
| Contextual recall | 0,82 | 1,000 |

Une version est promue si l'évaluation est valide (aucune métrique en erreur), si tous les seuils
sont atteints et si aucune métrique ne recule de plus de 0,05 face au champion (le bruit du juge
atteint 0,08 entre deux exécutions identiques). La comparaison n'est faite qu'à juge et jeu de
référence identiques.

## API

| Méthode | Chemin | Rôle |
|---|---|---|
| `POST` | `/ask` | Question (`{"query": "...", "k": 5}`) → réponse, sources, version de l'index |
| `GET` | `/health` | État et version de l'index servi |
| `GET` | `/stats` | Index servi, activité depuis le démarrage (requêtes, erreurs, latence p50/p95, tokens, coût), budget du jour |
| `POST` | `/reload` | Recharge le champion (en-tête `X-API-Key`) |

## Surveillance, observabilité et sécurité

- **Questions des utilisateurs** : jamais stockées en clair. Chaque question est réduite à des
  variables (thème, filtres détectés, longueur, distance au corpus, latence, tokens, coût) envoyées
  par lots à MLflow, car les journaux de la Container App ne sont pas conservés.
- **Dérive** : le résumé de chaque exécution du pipeline (onglet Actions) indique la dérive du corpus
  et des requêtes, avec un avertissement en cas de dérive ou d'erreurs ; rapports HTML Evidently et
  courbes dans l'expérience MLflow `puls-events-monitoring`.
- **Abus** : 10 questions par minute et par client, 0,50 $ par jour au total ; au-delà, refus avant
  tout appel à Azure OpenAI. Pire cas borné à ≈ 15 $ par mois.
- **Visibilité** : les dépôts GitHub et DagsHub sont publics ; MLflow ne contient ni secret ni donnée
  personnelle.

## Déploiement

- Chaque push sur `master` touchant l'API lance les tests, publie l'image sur ghcr.io et met à jour
  la Container App (connexion OIDC, sans mot de passe stocké).
- Configuration initiale, garde-fous de coût et vérifications : [docs/deploiement_azure.md](docs/deploiement_azure.md).

| Workflow | Déclencheur | Rôle |
|---|---|---|
| [ci.yml](.github/workflows/ci.yml) | push, pull request | Tests et couverture |
| [pipeline.yml](.github/workflows/pipeline.yml) | lundi 04:00 UTC, manuel | Réindexation, évaluation, promotion, dérive |
| [deploy.yml](.github/workflows/deploy.yml) | push (API), manuel | Image Docker et Container App |

## Structure

```
api/main_api.py          API FastAPI
src/chatbot.py           recherche (filtres date et lieu, FAISS) et génération
src/llm.py               client Azure OpenAI et relances
src/serving.py           téléchargement de l'index champion
src/observability.py     coût par requête, statistiques de /stats
src/security.py          limite de débit, budget journalier
src/pipeline/            étapes DVC : ingest, chunk, embed, build_index, evaluate, promote, summary
src/monitoring/          variables, journal des questions, dérive (Evidently), bilan d'exploitation
src/prompts/             prompt système (hash suivi dans MLflow)
tests/                   tests unitaires ; tests/eval/ : jeu de référence
params.yaml              tous les réglages (suivis par DVC, enregistrés dans MLflow)
dvc.yaml, dvc.lock       pipeline et état versionné
metrics/                 métriques de la dernière exécution (commitées par le pipeline)
docs/                    procédure de déploiement Azure
```

## Limites connues

- Classement : pour certaines questions (« théâtre à Avignon »), l'événement le plus pertinent
  arrive en dernier (contextual precision 0,20 sur ce cas).
- Pas de filtre « ce week-end » ni de mémoire conversationnelle.
- Compteurs de `/stats`, limite de débit et budget en mémoire : remis à zéro à chaque mise en veille,
  valables tant que l'API tourne sur une seule réplique.
