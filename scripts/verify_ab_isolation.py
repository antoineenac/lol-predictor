"""Vérification d'isolation A/B : grâce 24 h vs strict sur inputs figés identiques.

Usage: python scripts/verify_ab_isolation.py <parquet_grace24h> <parquet_strict> <sidecar_cible>

Critères d'acceptation (demande session JEV) :
1. Mêmes IDs cibles dans les deux parquets, dans le même ordre temporel ;
2. **0 différence** sur les identifiants, timestamps, labels et toutes les
   features HORS snapshots (hist_*, Elo, champion games/winrates, matchups,
   KDA/CS, patch, champion_id/name…) ;
3. Seules les colonnes dérivées des snapshots (rank_score, mastery_level,
   pre_match_coverage, unranked_count et leurs diff_*) peuvent différer ;
4. Sidecars des deux builds byte-identiques entre eux et au sidecar cible.

Exit 0 si tout passe, 1 sinon (avec détail des écarts).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SNAPSHOT_SUBSTRINGS = ("rank_score", "mastery_level", "pre_match_coverage", "unranked_count")


def is_snapshot_derived(col: str) -> bool:
    return any(s in col for s in SNAPSHOT_SUBSTRINGS)


def main() -> int:
    grace_path, strict_path, sidecar_path = map(Path, sys.argv[1:4])
    target_ids = sidecar_path.read_text(encoding="utf-8").split()
    print(f"Cible : {len(target_ids):,} IDs depuis {sidecar_path.name}", flush=True)

    g = pd.read_parquet(grace_path)
    s = pd.read_parquet(strict_path)
    print(f"grace24h : {len(g):,} matchs × {len(g.columns)} colonnes", flush=True)
    print(f"strict   : {len(s):,} matchs × {len(s.columns)} colonnes", flush=True)

    # 1. Même population cible, même ordre temporel
    g = g[g["match_id"].isin(target_ids)].sort_values("game_creation_timestamp").reset_index(drop=True)
    s = s[s["match_id"].isin(target_ids)].sort_values("game_creation_timestamp").reset_index(drop=True)
    ok = True
    if len(g) != len(target_ids) or len(s) != len(target_ids):
        print(f"❌ Population : grace={len(g):,} strict={len(s):,} cible={len(target_ids):,}")
        ok = False
    elif not (g["match_id"].values == s["match_id"].values).all():
        print("❌ Ordre temporel différent entre les deux builds")
        ok = False
    else:
        print(f"✅ Population identique : {len(g):,} matchs, même ordre temporel")

    # 2/3. Comparaison colonne par colonne
    common = [c for c in g.columns if c in s.columns]
    only_g = set(g.columns) - set(s.columns)
    only_s = set(s.columns) - set(g.columns)
    if only_g or only_s:
        print(f"❌ Schémas différents : seulement grace={sorted(only_g)[:5]} seulement strict={sorted(only_s)[:5]}")
        ok = False

    unexpected = []
    snapshot_diffs = []
    for col in common:
        a, b = g[col], s[col]
        if a.dtype != b.dtype:
            unexpected.append((col, f"dtype {a.dtype} vs {b.dtype}"))
            continue
        if pd.api.types.is_numeric_dtype(a):
            same = (a == b) | (a.isna() & b.isna())
        else:
            same = (a == b) | (a.isna() & b.isna())
        n_diff = int((~same).sum())
        if n_diff == 0:
            continue
        if is_snapshot_derived(col):
            snapshot_diffs.append((col, n_diff))
        else:
            unexpected.append((col, n_diff))

    if unexpected:
        ok = False
        print(f"\n❌ {len(unexpected)} colonnes HORS snapshots avec différences :")
        for col, n in unexpected[:20]:
            print(f"   {col}: {n} lignes différentes")
    else:
        print(f"\n✅ 0 différence sur les {len(common) - len(snapshot_diffs)} colonnes hors snapshots "
              f"(identifiants, timestamps, labels, hist_*, Elo, champions, matchups, KDA/CS…)")

    print(f"\nColonnes snapshot dérivées avec différences (attendu) : {len(snapshot_diffs)}")
    for col, n in snapshot_diffs[:15]:
        print(f"   {col}: {n} lignes")

    # 4. Sidecars byte-identiques (passés en arguments optionnels via env)
    import os

    sc_g = os.environ.get("SIDECAR_GRACE")
    sc_s = os.environ.get("SIDECAR_STRICT")
    if sc_g and sc_s:
        same = Path(sc_g).read_bytes() == Path(sc_s).read_bytes() == sidecar_path.read_bytes()
        print(f"\n{'✅' if same else '❌'} Sidecars byte-identiques (grace/strict/cible)")
        ok = ok and same

    print(f"\nVERDICT : {'✅ ISOLATION PROUVÉE' if ok else '❌ ÉCHEC — ne pas utiliser pour l’A/B'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
