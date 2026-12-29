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

## Fix structurel (2026-12-23, demande utilisateur) : snapshots temporels

L'arbitrage (a) ci-dessus valait pour le dataset existant. L'utilisateur a ensuite
demandé une modification de la **manière de requêter** pour construire des datasets
sans anachronisme. Mécanisme en 3 piliers :

1. **Horodatage** : chaque ligne de contexte porte `fetched_at` (epoch ms du fetch
   rang/mastery). Le store SQLite stamped ses lignes (`fetched_at`, migration
   automatique) ; les parts legacy sont approximées par le mtime du fichier part
   (borne supérieure du fetch, documenté).
2. **Refresh policy côté collecte** : `collect_region.py --snapshot-refresh-days`
   (défaut 1 jour) re-fetche rang/masteries d'un joueur qui réapparaît avec un
   snapshot périmé (ou inconnu=0, ex. legacy → auto-guérison). Chaque apparition
   d'un joueur écrit une nouvelle ligne horodatée → historique de snapshots par
   joueur dans les parts parquet.
3. **Join pré-match strict côté features** : `temporal_contexts.apply_pre_match_snapshots`
   substitue, pour chaque ligne (match M, joueur P), les champs rang/mastery par
   ceux du snapshot de P fetché **strictement avant** le début de M
   (`fetched_at < game_creation_timestamp`, même sémantique que les hist_*).
   Sinon → champs à None + `has_pre_match_snapshot=0`. Les stats du match
   (kills, win, cs…) ne sont jamais modifiées. Appliqué par défaut dans
   `run_pipeline(snapshot_policy="pre_match")` ; `"latest"` = ancien comportement.

**Mesure sur la base réelle (1,59 M lignes, 2026-12-23)** : 4,0 % des lignes ont un
snapshot pré-match ; 1 563 / 159 017 matchs soloQ (0,98 %) ont 10/10 joueurs couverts.
La couverture est **prospective** : elle croît chaque jour avec la collecte (refresh
policy). Les matchs anciens gardent hist_*/Elo/stats mais perdent rang/mastery
(« non classé » dans le prompt) — dégradation honnête, volume préservé. L'API Riot
ne permettant aucun historique rétrospectif, les matchs d'avant le 19/12/2026 ne
pourront jamais avoir de snapshot pré-match.

## Dataset figé « propre » pour l'entraînement (2026-12-23, 18:40)

- **Fichier** : `data/processed/jev_dataset_prematch_20261223.jsonl` — 1,92 Go,
  sha256 `211aeaeed4d34e0e24960728c00241a6e2d98718932efd430441efe6312a3156`.
- **162 534 exemples** (194 977 matchs bruts → 173 311 soloQ → 162 534 contextes
  complets 10/10), balance **49,0 % blue**, période 2025-05-12 → 2026-12-23 15:54,
  tri temporel croissant validé (372 sauts d'1 marche de patch = rollout Riot, bénin).
- Construit en policy `pre_match` : rang/mastery = dernier snapshot fetché
  strictement avant le match, sinon `None` (« non classé ») — **zéro anachronisme**.
- **Bug noms de champions corrigé** (commit `6365926`) : export depuis
  `match_features_full.parquet` ; validation automatique : 0 prompt « Inconnu »,
  0 littéral NaN/Infinity, output/winner cohérents, vrais noms présents
  (Kaisa, Yone, Thresh…).
- **Couverture pré-match mesurée** (parquet régénéré) : 1 709 matchs 10/10,
  3 814 ≥ 8/10, 9 748 avec au moins un joueur couvert (sur 173 311 soloQ) ;
  8 524 prompts (5,24 %) contiennent au moins un rang réel. Les colonnes
  `blue/red_pre_match_coverage` du parquet permettent de filtrer
  (`--min-pre-match-coverage`) quand la couverture aura monté.
- L'ancien `jev_dataset.jsonl` (12:38, bug « Inconnu » + snapshots anachroniques)
  est **supersédé** et laissé tel quel (décision utilisateur).

## Défauts du constructeur « propre + complet » (2026-12-27, commit à venir)

Décision utilisateur : **tous** les datasets construits désormais sont propres et
complets par défaut, sans flags opt-in :
- `snapshot_policy="pre_match"` + **`snapshot_grace_hours=24.0` par défaut**
  (aligné sur la collecte `--max-match-age-hours 24`) : un snapshot fetché
  jusqu'à 24 h après la fin du match qualifie — fuite LP ~±20-30 acceptée
  explicitement. `--strict-snapshots` repasse en strict pré-début (zéro fuite).
- Contextes complets **10/10 obligatoires** (`MIN_CONTEXTS_PER_MATCH=10`).
- Filtres opt-in conservés : `--min-pre-match-coverage`, `--since-hours`.
- Test de non-régression : `tests/test_build_jev_dataset_defaults.py`.

## Dataset figé « propre + complet » v2 (2026-12-27, build avec grâce 24 h)

- **Fichier** : `data/processed/jev_dataset_propre_20261227.jsonl` — 4,18 Go,
  sha256 `8c3fad6c370fe723700fafadde7b19c94b544a9368c84b473b234eab0857aace`.
- **349 703 exemples** (382 454 bruts → 360 788 soloQ → 349 703 contextes
  complets), balance **49,1 % blue**, période 2025-01-16 → 2026-12-28 18:05,
  tri temporel validé (706 sauts d'1 marche de patch = rollout, bénin).
- Construit avec les défauts baked-in : pre_match + **grâce 24 h** + 10/10.
- Validation auto : 0 « Inconnu », 0 NaN/Infinity, output/winner 100 % cohérents,
  299 numeric_features, vrais noms de champions.
- **Couverture grâce 24 h** (vs build strict du 23/12) : 17,8 % des lignes avec
  snapshot sous le seuil (vs 4,3 %) ; **71 647 prompts (20,49 %) avec ≥1 rang
  réel** (vs 5,24 %) ; **44 743 matchs 10/10 couverts** (vs 1 709) ; 53 459 ≥ 8/10 ;
  68 182 avec ≥1 joueur couvert. Les ~292 K matchs anciens restent « non classé »
  (fetchs trop tardifs, au-delà de la grâce) — honnête, sans leakage au-delà de
  la grâce acceptée.

## ⚠️ Audit JEV du figé v2 (2026-12-28) : bug « nan » / missingness — v2 CONTAMINÉ

L'audit de la session JEV a trouvé **715 prompts avec un « nan » minuscule**
(champion d'un rôle incomplet) et surtout **la missingness prédisait le label à
~97 %** : quand une équipe avait 4 rôles remplis au lieu de 5, elle gagnait dans
~3 % des cas seulement. Cause racine vérifiée sur les JSON bruts : Riot laisse
`teamPosition=""` / `individualPosition="Invalid"` pour les **joueurs AFK des
parties remakées** (ex. `BR1_3293408661`, 135 s) — le côté avec le joueur AFK
perd quasi toujours. 843 matchs concernés dans le parquet (734 soloQ, 715 dans
le figé v2 après filtre contextes).

Aggravants trouvés côté export : `numeric_features` contenait les 6 compteurs de
missingness (`blue/red_roles_filled`, `blue/red_unique_champions`, `diff_*`) —
`diff_roles_filled: -1` encodait directement la fuite — plus 3 colonnes junk
(`blue__champion_id`, `red__champion_id`, `diff__champion_id`, artefacts de rôle
vide imputés à une constante). Piège : les colonnes `*_champion_id` sont
**imputées** par le pipeline (non-NaN même sur matchs incomplets) — tout filtre
doit utiliser `roles_filled` (compté pré-imputation) ou `*_champion_name`.

**Le figé v2 `jev_dataset_propre_20261227.jsonl` ne doit plus être utilisé.**

## Fix « intégrité des rôles » (2026-12-28, commit `9a4e54f`, 480 tests verts)

Trois couches de protection :
1. `load_matches` (champion_features.py) : `_participant_role_key()` ignore les
   positions Riot invalides (repli sur `individualPosition`) — plus de colonnes
   junk `{side}__champion_*` ;
2. builder : `filter_complete_roles()` **activé par défaut** (opt-out
   `--allow-incomplete-roles` diagnostic) — exige 5/5 rôles remplis par équipe,
   basé sur `blue/red_roles_filled == 5` (repli `*_champion_name` non imputées) ;
3. encodeur : `is_exportable_numeric_key()` exclut les features de missingness,
   les colonnes `__` et `*_name` de `numeric_features` ; l'export **saute les
   exemples contaminés** (prompt contenant `\bnan\b` ou features non finies) avec
   un warning compté au lieu de les exporter silencieusement.

Tests de non-régression : `tests/test_dataset_roles_integrity.py` (10 tests).
Script de validation renforcé : `Temp/validate_jev_dataset.py` (check `\bnan\b`
casse ignorée, clés junk/missingness, valeurs non finies, compte de features
constant, tri temporel).

## Dataset figé v3 « rôles intègres » (2026-12-28) — référence actuelle

- **Fichier** : `data/processed/jev_dataset_propre_20261228.jsonl` — 4,09 Go,
  sha256 `19216dfb43f2d2d6aae255a0d5c6e8158ad1c7ee07975ea91ec89143126ec003`.
- **348 988 exemples** (360 788 soloQ → 360 054 rôles complets, −734 AFK/remakes
  → 348 988 contextes 10/10), balance **49,09 % blue**, période 2025-01-16 →
  2026-12-28 18:05, tri temporel validé (747 patches échantillonnés, 0 décroissance).
- **290 numeric_features** (299 − 6 missingness − 3 junk), constante sur toutes
  les lignes. Validation complète : **0 prompt « nan », 0 « Inconnu », 0 clé junk,
  0 clé missingness, 0 valeur non finie, 0 incohérence output/winner** — et
  0 exemple sauté par le garde-fou d'export (le filtre amont a tout attrapé).
- Construit avec `--skip-pipeline` depuis `match_features_full.parquet` (défauts
  pre_match + grâce 24 h + 10/10 contexte + rôles complets).
- Communiqué à la session JEV (`8d7ea88f`) comme nouvelle référence ; les loaders
  attendant l'ancien SHA/299 features doivent être reconfigurés (versionnés).

## Variante stricte appariée (2026-12-28, build `…202128-44a70f`) — pour validation confirmatoire A/B

Construite sur **exactement les mêmes 348 988 match_ids** que le figé v3
(`--restrict-to-match-ids` + `--parquet-suffix _strict` + `--strict-snapshots`,
commit `ea9d3b4` + fixes `f9c602d`/`472f70c`/`4b4f31b`) :

- **Fichier** : `data/processed/jev_dataset_strict_20261228.jsonl` — 4,09 Go,
  sha256 `9c9ee48dd245a04d238b2ec6ebf291e084e0023948dd3800aff16d2cc22033a6`
  (distinct du v3, normal : valeurs de snapshots différentes).
- **Sidecar** : `jev_dataset_strict_20261228.match_ids.txt`, sha256
  `b77b924e2eda961973c1451ecda7d93efe237ceb4a5542672b9acbff19adb741` =
  **byte-identique au sidecar v3** (`cmp` passé) → appariement prouvé
  (mêmes IDs, même ordre temporel).
- Snapshots **strictement pré-début de match** (zéro grâce, zéro fuite LP) :
  seuil temporel = début du match, pas fin + 24 h.
- Validation complète : 348 988 lignes, 290 features constantes, 49,09 % blue,
  0 « nan », 0 « Inconnu », 0 clé junk/missingness, 0 valeur non finie,
  tri temporel OK (747 patches, 0 décroissance), 0 exemple sauté à l'export.
- Parquet grace24h de référence **inchangé** (sha `07bb7ad1…d88` vérifié après
  build) ; parquet strict écrit à part : `match_features_full_strict.parquet`.
- **Couverture comparée** (mêmes matchs) : prompts avec ≥1 rang réel
  20,49 % (71 516) en grâce 24 h vs **15,79 % (55 102)** en strict ;
  `diff_rank_score_mean` non nul : 19,48 % vs 14,47 %. La grâce 24 h apporte
  ~4,7 points de couverture pour le prix de la fuite LP ~±20-30 acceptée.
- Usage convenu avec la session JEV : **v3 grace24h = référence de
  développement**, variante stricte = **validation confirmatoire** (A/B à
  population identique). La session JEV revérifie indépendamment les artefacts
  avant toute utilisation.

## A/B contrôlé figé (2026-12-29) — grâce 24 h vs strict, isolation PROUVÉE

Reconstruction demandée par la session JEV après invalidation du couple
v3/strict (inputs différents entre builds). Séquence exécutée :
T0 (manifeste SHA-256 de 414 769 fichiers / 51,8 Go) → `attrib +R` →
`--check` → `--verify` pré-build-1 → build 1 grâce 24 h → fingerprint code
+ `--verify` pré-build-2 → build 2 strict → `verify_ab_isolation.py`.

**Preuves d'identité** : universe_sha256 T0 = pré-build-1 = pré-build-2 =
`27994d80e3712072a1a3d8138b342a368fe12f44a41bad5c063c19b73f061cee`
(0 mismatch aux deux re-hash complets) ; code_fingerprint = T0 =
`68dd1f4f…0b753` aux deux builds ; aucun CODE_FILE modifié entre les builds.

**Artefacts** (population cible = les 348 988 IDs du v3, split 296 640/52 348 préservé) :
- `data/processed/jev_dataset_ab_grace24h_20261229.jsonl` — sha256
  `25bfb17ccba55869396d31d7de0a7f04043864f33045d2a4d24c62fac1cfe745`
- `data/processed/jev_dataset_ab_strict_20261229.jsonl` — sha256
  `f08351c3fe5001a7a4af20d2cc7cdd50f9aae45c2fe777fd92047f6f3fdbde27`
- Parquets `match_features_full_ab_grace24h.parquet` /
  `match_features_full_ab_strict.parquet` (404 603 × 310 colonnes, sans junk)
- Sidecars `.match_ids.txt` des deux builds **byte-identiques entre eux et au
  sidecar v3** (`b77b924e…db741`, `cmp` passé).

**Isolation (verify_ab_isolation.py, exit 0)** : population identique
(348 988 vs 348 988 vs cible), **0 différence sur toutes les colonnes hors
snapshots** (identifiants, timestamps, labels, hist_*, Elo, champions,
matchups, KDA/CS…) ; seules 63 colonnes snapshot-dérivées diffèrent
(rank_score, mastery_level, mastery_points_log, pre_match_coverage,
unranked_count + diff_*), comme attendu. Logs des 2 builds : 0 « illisible
ignoré », 0 Traceback, 0 403.

**Validation contamination** (2 JSONL, scan complet) : ✅ CONFORME partout —
348 988 lignes, 290 features constantes, 49,09 % blue, 0 « nan », 0 « Inconnu »,
0 clé junk/missingness, 0 valeur non finie, 0 incohérence output/winner,
tri temporel OK (747 patches, 0 décroissance).

**Couverture rang réel (prompt avec ≥1 « LP »)** — le cœur du A/B :
| | grâce 24 h | strict |
|---|---:|---:|
| Train (296 640) | 19 172 (6,46 %) | 2 918 (0,98 %) |
| Val (52 348) | 52 344 (99,99 %) | 52 184 (99,69 %) |

La grâce 24 h multiplie par ~6,6 la couverture rang du train (6,46 % vs 0,98 %)
pour le prix de la fuite LP ~±20-30 acceptée. Le décalage train/val de
couverture reste extrême dans les deux variantes (hérité de l'historique de
collecte) → métriques par sous-groupe de couverture obligatoires (session JEV).

Outils ajoutés : `scripts/freeze_manifest.py` (hashage incrémental + reprise,
modes --check/--verify/--header-only), `scripts/verify_frozen_copy.py`
(heuristique tailles), `scripts/verify_ab_isolation.py` (preuve d'isolation),
`scripts/reconstruct_v3_sidecar.py` ; correctif `track_job` (SystemExit +
finish idempotent). Suite de tests : 514 passed.
