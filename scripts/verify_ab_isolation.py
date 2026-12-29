"""Vérification d'isolation A/B : grâce 24 h vs strict sur inputs figés identiques.

Usage:
    python scripts/verify_ab_isolation.py <parquet_grace> <parquet_strict> \
        <sidecar_grace> <sidecar_strict> <sidecar_cible>

Critères d'acceptation (demande session JEV, revue 28/12) :
1. Mêmes IDs cibles dans les deux parquets, dans le même ordre temporel ;
2. **0 différence** sur les identifiants, timestamps, labels et toutes les
   features HORS snapshots (hist_*, Elo, champion games/winrates, matchups,
   KDA/CS, patch, champion_id/name, is_ranked_soloq/flex…) ;
3. Seules les colonnes dérivées des snapshots peuvent différer :
   rank_score, mastery_level, **mastery_points***, pre_match_coverage,
   unranked_count, has_pre_match_snapshot, snapshot_lag* et leurs diff_*
   (classification étendue après revue JEV : mastery_points_log_*,
   snapshot_lag_ms, has_pre_match_snapshot étaient classés à tort hors
   snapshots) ;
4. Sidecars des deux builds **obligatoirement** byte-identiques entre eux
   et au sidecar cible (plus optionnel via env).

Fonctions exposées pour les tests : ``is_snapshot_derived``, ``compare_parquets``,
``compare_sidecars``. Exit 0 si tout passe, 1 sinon.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.utils.job_registry import track_job  # noqa: E402

# Console Windows cp1252 : force UTF-8 (emojis ✅/❌ dans les messages) —
# même pattern que build_jev_dataset.py.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

#: Sous-chaînes identifiant les colonnes dérivées des snapshots joueurs
#: (rang League-V4 / mastery Champion-Mastery / couverture pré-match).
#: ``is_ranked_soloq``/``is_ranked_flex`` (flags de file d'attente) n'y
#: correspondent PAS et restent donc hors snapshots, comme Elo, hist_*,
#: champions et matchups.
SNAPSHOT_SUBSTRINGS = (
    "rank_score",
    "mastery_level",
    "mastery_points",  # mastery_points_log_mean/min/max + diff_* (revue JEV)
    "pre_match_coverage",
    "unranked_count",
    "has_pre_match_snapshot",
    "snapshot_lag",  # snapshot_lag_ms (revue JEV)
)


def is_snapshot_derived(col: str) -> bool:
    """True si la colonne dérive des snapshots joueurs (peut différer entre
    grâce 24 h et strict). Tout le reste doit être identique."""
    return any(s in col for s in SNAPSHOT_SUBSTRINGS)


def compare_sidecars(paths: list[Path]) -> tuple[bool, str]:
    """Compare les sidecars byte-à-byte. Retourne (ok, message)."""
    blobs = [p.read_bytes() for p in paths]
    if len(set(blobs)) == 1:
        return True, f"sidecars byte-identiques ({len(blobs)} fichiers, {len(blobs[0])} octets)"
    return False, "sidecars DIFFÉRENTS"


def compare_parquets(g: pd.DataFrame, s: pd.DataFrame, target_ids: list[str]) -> dict:
    """Compare deux parquets restreints à la population cible.

    Retourne un dict de rapport : {"ok": bool, "population_ok": bool,
    "unexpected_diffs": [(col, n)], "snapshot_diffs": [(col, n)],
    "schema_diffs": {...}}.
    """
    report: dict = {
        "ok": True,
        "population_ok": False,
        "n_grace": 0,
        "n_strict": 0,
        "schema_diffs": {"only_grace": [], "only_strict": []},
        "unexpected_diffs": [],
        "snapshot_diffs": [],
    }
    g = g[g["match_id"].isin(target_ids)].sort_values("game_creation_timestamp").reset_index(drop=True)
    s = s[s["match_id"].isin(target_ids)].sort_values("game_creation_timestamp").reset_index(drop=True)
    report["n_grace"] = len(g)
    report["n_strict"] = len(s)

    # 1. Population et ordre temporel (toutes les clés du rapport sont déjà
    #    initialisées : un return précoce ne doit jamais produire de KeyError
    #    dans main() — revue JEV, exit 1 propre exigé)
    pop_ok = len(g) == len(target_ids) == len(s) and bool((g["match_id"].values == s["match_id"].values).all())
    report["population_ok"] = pop_ok
    if not pop_ok:
        report["ok"] = False
        return report

    # 2. Schémas
    only_g = sorted(set(g.columns) - set(s.columns))
    only_s = sorted(set(s.columns) - set(g.columns))
    report["schema_diffs"] = {"only_grace": only_g, "only_strict": only_s}
    if only_g or only_s:
        report["ok"] = False

    # 3. Colonnes communes
    unexpected: list[tuple[str, int]] = []
    snapshot_diffs: list[tuple[str, int]] = []
    for col in [c for c in g.columns if c in s.columns]:
        a, b = g[col], s[col]
        if a.dtype != b.dtype:
            unexpected.append((col, -1))  # -1 = dtype mismatch
            continue
        same = (a == b) | (a.isna() & b.isna())
        n_diff = int((~same).sum())
        if n_diff == 0:
            continue
        (snapshot_diffs if is_snapshot_derived(col) else unexpected).append((col, n_diff))

    report["unexpected_diffs"] = unexpected
    report["snapshot_diffs"] = snapshot_diffs
    if unexpected:
        report["ok"] = False
    report["ok"] = report["ok"] and pop_ok
    return report


def main() -> int:
    if len(sys.argv) != 6:
        print(__doc__)
        return 2
    grace_path, strict_path = Path(sys.argv[1]), Path(sys.argv[2])
    sidecar_grace, sidecar_strict, sidecar_target = map(Path, sys.argv[3:6])

    ok = False
    with track_job(
        script="data.verify_ab_isolation",
        objective="Preuve d'isolation A/B grâce 24 h vs strict sur inputs figés",
        launched_by="agent:performance",
    ) as job:
        job.set_progress(0.1, "Chargement des parquets…")
        target_ids = sidecar_target.read_text(encoding="utf-8").split()
        g = pd.read_parquet(grace_path)
        s = pd.read_parquet(strict_path)
        print(f"grace24h : {len(g):,} × {len(g.columns)} | strict : {len(s):,} × {len(s.columns)} | cible : {len(target_ids):,}", flush=True)

        job.set_progress(0.4, "Comparaison colonnes…")
        report = compare_parquets(g, s, target_ids)

        job.set_progress(0.8, "Comparaison sidecars…")
        sc_ok, sc_msg = compare_sidecars([sidecar_grace, sidecar_strict, sidecar_target])

        ok = report["ok"] and sc_ok
        print(f"Population identique : {'✅' if report['population_ok'] else '❌'} "
              f"({report['n_grace']:,} vs {report['n_strict']:,} vs {len(target_ids):,})")
        if report["schema_diffs"]["only_grace"] or report["schema_diffs"]["only_strict"]:
            print(f"❌ Schémas différents : {report['schema_diffs']}")
        if report["unexpected_diffs"]:
            print(f"❌ {len(report['unexpected_diffs'])} colonnes HORS snapshots avec différences :")
            for col, n in report["unexpected_diffs"][:20]:
                print(f"   {col}: {n if n >= 0 else 'dtype'}")
        else:
            print("✅ 0 différence hors snapshots (identifiants, timestamps, labels, hist_*, Elo, champions, matchups, KDA/CS…)")
        print(f"Colonnes snapshot dérivées avec différences (attendu) : {len(report['snapshot_diffs'])}")
        for col, n in report["snapshot_diffs"][:15]:
            print(f"   {col}: {n}")
        print(f"{'✅' if sc_ok else '❌'} {sc_msg}")
        print(f"\nVERDICT : {'✅ ISOLATION PROUVÉE' if ok else '❌ ÉCHEC — ne pas utiliser pour l’A/B'}")
        # Finalisation EXPLICITE en cas d'échec (le « else: done » du context
        # manager ne voit pas le code de retour — revue JEV 29/12) ; le
        # sys.exit/return se fait HORS du with.
        if not ok:
            job.finish("failed", message="Isolation échouée — voir rapport ci-dessus")
        else:
            job.set_progress(1.0, "Isolation prouvée")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
