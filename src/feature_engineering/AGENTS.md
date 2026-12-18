# AGENTS.md — src/feature_engineering/

> En complément du `AGENTS.md` racine. Spécificités du feature engineering.

## Règle d'or : anti-leakage temporel

**Toute feature doit être calculable AVANT le début du match prédit.**

- Features historiques (joueur ou champion) : calculées sur les matchs
  **strictement antérieurs** (timestamp < celui du match courant). L'historique
  est mis à jour APRÈS le calcul des features du match courant.
- Sont INTERDITS en features : kills/deaths/assists du match, durée, items,
  gold, vision score... (connus après le match).
- Toute nouvelle feature historique DOIT avoir un test d'anti-leakage dans
  `tests/` (ex: `test_history_excludes_current_match`).
- Split train/test **temporel**, jamais aléatoire.

## Conventions de nommage des colonnes

Le pipeline produit une ligne par match. Préfixes systématiques :

- `blue_*` / `red_*` : features par équipe (ex: `blue_rank_score_mean`).
- `diff_*` : différentielles `blue - red`, générées automatiquement par
  `add_differential_features` pour toute paire numérique blue/red.
- Par rôle : `{side}_{role}_*` avec role ∈ top, jungle, middle, bottom, utility
  (ex: `blue_top_matchup_winrate`).
- Winrates inconnus (pas assez d'historique) : NaN puis imputés à **0.5**
  (neutre) dans `impute_missing`. Rank score manquant → 0.

## Ajouter une feature

1. La calculer dans le module tematical (player/champion/contextual_features).
2. Respecter l'anti-leakage + les conventions de nommage ci-dessus.
3. Vérifier l'imputation des NaN dans `pipeline.py`.
4. Si elle doit apparaître dans les prompts JEV option B, l'ajouter à
   `STRUCTURED_FEATURE_KEYS` ou au bloc matchup dans `encoder.py`.
5. Tests + `pytest tests/` avant commit.

## Encoder JEV (option B)

- Convention matchup : `blue_matchup_winrate_by_role` = TOUJOURS le winrate du
  champion BLEU du rôle (inverser si seul le côté red a de l'historique).
- `include_structured=True/False` permet l'A/B testing A vs B — conserver ce flag.
