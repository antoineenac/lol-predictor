"""Join temporel des snapshots rang/mastery — anti-leakage strict.

Problème résolu : League-V4 et Champion-Mastery-V4 ne exposent que des valeurs
ACTUELLES. Un contexte fetché le 23/12/2026 pour un match de mai 2025 contient
donc des informations « du futur » par rapport au match (anachronisme jusqu'à
~19 mois). Sans horodatage de fetch, impossible de le détecter.

Solution en 3 piliers (voir docs/jev_dataset_multiregion.md) :
1. Chaque ligne de contexte porte ``fetched_at`` (epoch ms du fetch rang/mastery).
2. Le collecteur re- fetche les snapshots périmés à chaque réapparition d'un
   joueur (refresh policy) → historique de snapshots par joueur dans les parts.
3. Cette module remplace, pour chaque ligne (match M, joueur P), les champs
   snapshot par ceux du snapshot de P fetché **strictement avant le début de M**
   (même sémantique que les features hist_* : ``fetched_at < game_creation``).

Conséquences assumées :
- Un joueur à sa PREMIÈRE apparition n'a aucun snapshot pré-match → champs mis
  à None (``has_pre_match_snapshot=0``), comme une première feature hist_* NaN.
- Les matchs anciens (antérieurs aux premiers fetchs) perdent rang/mastery mais
  conservent toutes leurs autres features (hist_*, Elo, stats du match — qui
  sont match-time true et inchangées ici).
- Les colonnes de stats du match (kills, win, cs…) ne sont JAMAIS modifiées :
  seul le bloc snapshot (rang + mastery) est substitué.
"""

from __future__ import annotations

import logging
from bisect import bisect_left
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

#: Colonnes « snapshot » substituables (valeurs League-V4 / Champion-Mastery-V4).
#: Tout le reste (stats du match, identifiants) est match-time true et intouché.
SNAPSHOT_COLS = [
    "rank_tier",
    "rank_division",
    "rank_lp",
    "rank_tier_numeric",
    "champion_mastery_level",
    "champion_mastery_points",
]

#: Colonnes snapshot numériques (None -> NaN pour garder un dtype flottant propre).
NUMERIC_SNAPSHOT_COLS = {
    "rank_lp",
    "rank_tier_numeric",
    "champion_mastery_level",
    "champion_mastery_points",
}


def apply_pre_match_snapshots(
    contexts: pd.DataFrame,
    max_snapshot_age_ms: Optional[int] = None,
    post_match_grace_ms: Optional[int] = None,
) -> pd.DataFrame:
    """Substitue les snapshots rang/mastery par le dernier fetch strictement pré-match.

    Pour chaque ligne (match M, joueur P) :
    - parmi toutes les lignes de P avec ``fetched_at > 0`` (fetch connu), on
      retient celle dont ``fetched_at`` est le plus grand **strictement
      inférieur** au seuil temporel de M ;
    - seuil par défaut (strict) : ``game_creation_timestamp`` (début du match) —
      zéro leakage ;
    - si ``post_match_grace_ms`` est défini : seuil = début + durée du match +
      grâce → un snapshot fetché jusqu'à N ms **après la fin** du match qualifie.
      **Trade-off documenté** : ce snapshot inclut le delta de LP de ce match
      (~±20-30 LP, parfois un changement de division) = fuite faible du label,
      acceptée explicitement par l'utilisateur pour maximiser la couverture.
    - si ``max_snapshot_age_ms`` est fixé, le snapshot doit en plus être assez
      récent (``seuil - fetched_at <= max_snapshot_age_ms``) ;
    - si aucun snapshot ne qualifie, les colonnes SNAPSHOT_COLS sont mises à
      None et ``has_pre_match_snapshot = 0``.

    Ajoute les colonnes : ``has_pre_match_snapshot`` (0/1), ``snapshot_lag_ms``
    (seuil - fetched_at du snapshot utilisé), ``snapshot_source_match_id``.

    Args:
        contexts: DataFrame de contextes (une ligne par joueur/match), avec les
            colonnes SNAPSHOT_COLS, ``puuid``, ``match_id``,
            ``game_creation_timestamp``, ``game_duration_seconds`` et
            ``fetched_at``.
        max_snapshot_age_ms: Âge max autorisé du snapshot au moment du match
            (None = pas de borne).
        post_match_grace_ms: Grâce après la FIN du match (None = strict pré-début).

    Returns:
        Copie du DataFrame avec les snapshots substitués.
    """
    df = contexts.copy()
    n = len(df)
    if n == 0:
        df["has_pre_match_snapshot"] = pd.Series(dtype="int64")
        df["snapshot_lag_ms"] = pd.Series(dtype="float64")
        df["snapshot_source_match_id"] = pd.Series(dtype="object")
        return df

    # Index par joueur des snapshots candidatos (fetched_at connu > 0),
    # triés par fetched_at croissant pour la recherche dichotomique.
    candidates: dict[str, tuple[list[int], list[int]]] = {}  # puuid -> (ts triés, idx lignes)
    fetched = df["fetched_at"].to_numpy()
    puuids = df["puuid"].to_numpy()
    order = np_argsort_stable(fetched)
    for idx in order:
        ts = int(fetched[idx])
        if ts <= 0:
            continue
        p = puuids[idx]
        ts_list, idx_list = candidates.setdefault(p, ([], []))
        ts_list.append(ts)
        idx_list.append(int(idx))

    match_ts = df["game_creation_timestamp"].to_numpy()
    match_ids = df["match_id"].to_numpy()
    # Seuil temporel par ligne : strict = début du match ; avec grâce = fin du
    # match (début + durée) + post_match_grace_ms.
    if post_match_grace_ms is not None and "game_duration_seconds" in df.columns:
        durations_ms = df["game_duration_seconds"].fillna(0).to_numpy() * 1000
        thresholds = match_ts + durations_ms + int(post_match_grace_ms)
    elif post_match_grace_ms is not None:
        thresholds = match_ts + int(post_match_grace_ms)
    else:
        thresholds = match_ts

    has_pre = [0] * n
    lag_ms: list[Optional[float]] = [None] * n
    source_match: list[Optional[str]] = [None] * n
    # Valeurs de substitution accumulées par colonne (NaN/None = pas de snapshot)
    nan = float("nan")
    subst: dict[str, list] = {
        c: [nan if c in NUMERIC_SNAPSHOT_COLS else None] * n
        for c in SNAPSHOT_COLS
        if c in df.columns
    }

    cols_data = {c: df[c].to_numpy() for c in subst}

    for i in range(n):
        p = puuids[i]
        entry = candidates.get(p)
        if entry is None:
            continue
        ts_list, idx_list = entry
        t = int(thresholds[i])
        # Dernier snapshot avec fetched_at STRICTEMENT < T
        pos = bisect_left(ts_list, t) - 1
        if pos < 0:
            continue
        src_ts = ts_list[pos]
        if max_snapshot_age_ms is not None and (t - src_ts) > max_snapshot_age_ms:
            continue
        src_idx = idx_list[pos]
        has_pre[i] = 1
        lag_ms[i] = float(t - src_ts)
        source_match[i] = str(match_ids[src_idx])
        for c in subst:
            v = cols_data[c][src_idx]
            if v is None or pd.isna(v):
                v = nan if c in NUMERIC_SNAPSHOT_COLS else None
            subst[c][i] = v

    for c, values in subst.items():
        df[c] = values
    df["has_pre_match_snapshot"] = has_pre
    df["snapshot_lag_ms"] = lag_ms
    df["snapshot_source_match_id"] = source_match

    rate = sum(has_pre) / n
    mode = (
        f"grâce post-match {post_match_grace_ms / 3_600_000:.0f} h"
        if post_match_grace_ms is not None
        else "strict pré-début"
    )
    logger.info(
        f"Snapshots pré-match ({mode}) : {rate:.1%} des lignes ont un snapshot "
        f"fetché avant leur seuil temporel ({sum(has_pre):,}/{n:,})"
    )
    return df


def np_argsort_stable(arr) -> list[int]:
    """Argsort stable en Python pur (évite une dépendance numpy explicite ici)."""
    return sorted(range(len(arr)), key=lambda i: (arr[i], i))
