# Dataset JEV multi-région — fiche et décisions

Date : 2026-12-23 · Construit par `scripts/build_jev_dataset.py` (session data collection).

## Fichiers

| Fichier | Contenu |
|---|---|
| `data/processed/jev_dataset.jsonl` | Dataset courant (1,75 Go, sha256 `4233789b6f83653b…`) |
| `data/processed/jev_dataset_multiregion_20261223.jsonl` | Copie versionnée byte-identique (même sha256) |
| `data/processed/match_dataset.parquet` | Features complètes : 177 802 matchs × 299 colonnes |

## Chiffres

- **145 359 exemples** : 177 802 matchs bruts → 156 136 soloQ (queue 420) → 145 359 avec
  contextes joueurs complets (≥ 10/10, seuil `MIN_CONTEXTS_PER_MATCH`).
- Format option B : clés `input` / `output` / `winner` / `numeric_features` (295 features),
  verbaliseurs `" blue"` / `" red"`, padding gauche côté dataset.
- Label balance : **49,0 % blue wins**.
- Période : **2025-05-12 → 2026-12-23**, tri temporel croissant sur `game_creation_timestamp`
  (validé par proxy patch : non-décroissant sauf 343 sauts d'exactement une marche de patch,
  artefact du rollout Riot région par région — bénin).
- Split temporel 85/15 effectué par `finetune.py` (15 % de fin de période = val).
- Longueurs de prompts mesurées par les sessions JEV : p50 ≈ 604 tokens, max 666
  → `max_length=1024` sûr.

## Limitation documentée : snapshots rang/mastery anachroniques

Les contextes joueurs (rang League-V4, masteries Champion-Mastery-V4) ont tous été fetchés
**entre le 19 et le 23 déc 2026** (vérifié par mtimes de `data/raw/players_parquet/` et
`data/raw/players/`), alors que les matchs couvrent mai 2025 → déc 2026. L'API Riot ne
fournit pas d'historique de rang/mastery : ce sont des **snapshots actuels**, pas des
valeurs à la date du match.

- **Features affectées** : `rank_score`, `mastery_level` et le texte du prompt
  (« Diamant IV 35 LP », « maîtrise 27 »). Anachronisme de quelques heures (matchs
  récents) à ~19 mois (matchs de mai 2025).
- **Features propres** : toutes les features historiques du pipeline (winrates
  champions/matchups, Elo maison, KDA, `hist_*`) sont calculées sur les matchs strictement
  antérieurs (sémantique `ts < current_ts`, testée anti-régression).
- **Impact** : la val (15 % les plus récents) est peu affectée (snapshots à 0-2 mois des
  matchs) → métriques globalement honnêtes. Le train ancien cumule l'anachronisme ;
  atténuant : le rang évolue lentement et la maîtrise est quasi cumulative (bruit borné).

## Arbitrage utilisateur (2026-12-23)

**Option retenue : (a) accepter + documenter.** Le dataset actuel reste la référence pour
la v2. Options écartées ce jour : (b) fenêtre 60 jours (~15k exemples, moins que l'ancien
dataset), (c) retrait de rang/mastery (perte de signal, rebuild + re-validation),
(d) laisser faire le temps (ne change rien pour l'existant). Réversible : si les métriques
de la v2 déçoivent, l'option (c) reste applicable via `build_jev_dataset.py`.

Décision GPU au même moment : **aucun run autorisé pour l'instant** (v1 `best_adapter`
ayant évalué au niveau chance — AUC 0.500 — sur l'ancien dataset, une sonde 1 epoch
sera probablement préférée à un engagement 2-3 epochs le moment venu).
