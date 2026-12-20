# AGENTS.md — Instructions opérationnelles pour l'agent

> Ce fichier est **injecté automatiquement dans le contexte de l'agent** à
> chaque session ouverte dans ce dossier. Il contient des consignes
> opérationnelles courtes. La documentation de fond reste dans les autres
> markdowns (PLAN.md, CONVENTIONS.md, docs/) — ne pas tout dupliquer ici.

## Projet

Prédiction de l'issue de matchs League of Legends via un modèle de décision
**JEV** (LLM fine-tuné QLoRA sortant `[P(blue), P(red)]` calibré), comparé à une
baseline XGBoost. Utilisateur : data scientist, projet pédagogique.
Repo : `github.com/antoineenac/lol-predictor`.

## Commandes récurrentes

```bash
pytest tests/ -q                                    # Tous les tests (82 attendus)
python -m src.feature_engineering.pipeline          # Features -> parquet
python -m src.models.baseline.train                 # Baseline XGBoost
python -m src.data_collection.collect_matches --seed-riot-ids "Pseudo#TAG" --max-matches 100
python scripts/generate_synthetic_data.py --matches 300   # Données de test
```

Phase 4 (GPU uniquement) : voir `docs/jev_guide.md` pour zero-shot, finetune,
évaluation. Ne pas lancer de fine-tuning sans GPU NVIDIA.

## Conventions actives

- Python : type hints sur fonctions publiques, docstrings Google, `black`
  (ligne 100) + `ruff`. Nommage `snake_case` / classes `PascalCase`.
- Commits : `<type>(<scope>): <description>` en anglais (feat, fix, docs,
  test, refactor, exp). Signature Mistral Vibe en fin de message.
- Toute nouvelle feature historique DOIT être calculée sur les matchs
  strictement antérieurs (anti-leakage) + test unitaire dédié.
- Toujours exécuter `pytest tests/` avant de commit.

## Décisions figées (ne pas rouvrir sans demande explicite)

- Modèle JEV : Qwen2.5-3B-Instruct en QLoRA 4-bit (upgrade 7B possible).
- Entrée JEV : option B = prompt texte + bloc JSON structuré
  (`include_structured=True`). Conserver le flag pour A/B tester.
- Loss JEV : listwise sur verbaliseurs `" blue"`/`" red"` + pénalité KL.
- Padding à GAUCHE pour le dataset JEV (logits[:, -1] = dernier vrai token).
- Métriques partagées dans `src/evaluation/metrics.py` pour comparer
  XGBoost et JEV à armes égales.
- Split temporel (pas aléatoire) pour train/test.
- **Lancement de scripts (règle obligatoire)** : tout script long lancé —
  par un agent ou manuellement — DOIT passer par le registre de jobs
  (`track_job` ou flag `--launched-by`) pour apparaître dans la page
  « Scripts » du dashboard. Voir section dédiée plus bas.

## Registre de jobs (vue d'ensemble des scripts) — OBLIGATOIRE

**Règle : tout lancement de script long passe par ce registre**, que ce soit
un agent, une session ou un lancement manuel. Un script non déclaré est
invisible pour le pilotage du projet (page « Scripts » du dashboard,
`streamlit run dashboard/app.py`).

Tout script long DOIT se déclarer dans `runs/` (gitignoré) :

```python
from src.utils.job_registry import track_job

with track_job(
    script="mon.module",
    objective="Ce que fait le script en une phrase",
    launched_by="agent:<session>",  # ou "manuel", "cron"…
) as job:
    job.set_progress(0.5, "étape 2/4")
```

- Schéma JSON documenté dans `src/utils/job_registry.py` (écriture manuelle
  possible si l'import n'est pas possible).
- Heartbeat toutes les 10 s ; sans nouvelle depuis 2 min, le job est affiché
  « obsolète » (agent crashé, machine éteinte).
- `collect_matches` et `feature_engineering.pipeline` acceptent
  `--launched-by "agent:<session>"` et se déclarent automatiquement.
- Les jobs terminés de plus de 7 jours sont purgés automatiquement.

## Pièges connus — ne pas réintroduire

- **API Riot** : résolution pseudo via Account-V1 `get_puuid_by_riot_id`
  (Summoner by-name = 403 pour les nouvelles apps). Champs `id`, `accountId`,
  `name`, `leagueId`, `summonerId` optionnels dans les schemas (Riot les a
  retirés pour privacy) — ne pas les remettre en requis.
- **`.gitignore`** : `/models/` ancré racine ; ne pas enlever le slash initial
  (sinon `src/models/` redevient ignoré).
- **Rate limiter** : débit planché à 10 req/s (plafond 20) ; seules les fenêtres
  ≤ 2 s des headers Riot fixent le débit instantané, les fenêtres longues
  (ex. `100:120`) sont gérées par le retry sur 429.
- **Loss JEV** : ne pas passer en padding à droite ; ne pas oublier que la KL
  de référence s'obtient via `disable_adapter_layers()` sur le même modèle.
- Ne pas confondre `data/synthetic/` (tests) et `data/raw/` (vraies données).
- Ne jamais committer `.env` ni afficher la clé API Riot.

## Où chercher le détail

- Feuille de route : `PLAN.md` · Install PC fixe : `SETUP.md`
- Conventions complètes : `CONVENTIONS.md` · API Riot : `RIOT_API.md`
- Phase 4 pas à pas : `docs/jev_guide.md` · Reprise de session : `docs/HANDOFF.md`
- AGENTS.md de sous-dossier éventuels : lus automatiquement quand l'agent
  travaille dans ces dossiers.
