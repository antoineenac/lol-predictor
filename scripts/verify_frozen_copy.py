"""Vérifie l'intégrité de la copie figée par rapport au répertoire live.

Usage: python scripts/verify_frozen_copy.py <frozen_root> <live_raw_dir>

**HEURISTIQUE UNIQUEMENT** (revue JEV 28/12) : la comparaison de tailles
(`st_size` frozen vs live) détecte les troncatures probables (copie capturée
pendant l'écriture par le collecteur), mais ne prouve PAS l'identité du
contenu (même taille, contenu différent passe) et peut produire des faux
positifs si le live évolue après une copie valide. L'acceptation repose donc
sur les contrôles côté figé :
- lisibilité : les builds parsent tous les JSON/parquets figés — exiger
  0 warning « illisible ignoré » / « Erreur lecture » dans les 2 logs ;
- cohérence du manifeste recalculé (`freeze_manifest.py --check`) :
  lignes == chemins uniques == fichiers réels ;
- restriction cible exacte (fail-fast du builder).

Compteurs : `missing_in_live` = fichiers figés absents du live (anomalie) ;
`only_in_live` = fichiers live absents du figé (normal : ajouts post-copie
du collecteur, simplement comptés via les listings).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.job_registry import track_job  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOURCE_DIRS = ("matches", "players", "players_parquet")


def compare_sizes(frozen_root: Path, live_root: Path) -> dict:
    """Compare les tailles frozen vs live. Retourne un rapport (testable).

    Clés : total_frozen, size_mismatches [(rel, frozen, live)],
    missing_in_live [rel], only_in_live (count), ok (aucune anomalie).
    """
    report = {
        "total_frozen": 0,
        "size_mismatches": [],
        "missing_in_live": [],
        "only_in_live": 0,
        "ok": True,
    }
    for sub in SOURCE_DIRS:
        fdir, ldir = frozen_root / sub, live_root / sub
        if not fdir.is_dir():
            continue
        frozen_files = {str(p.relative_to(fdir)): p for p in fdir.rglob("*") if p.is_file()}
        live_files = {str(p.relative_to(ldir)): p for p in ldir.rglob("*") if p.is_file()} if ldir.is_dir() else {}
        report["total_frozen"] += len(frozen_files)
        report["only_in_live"] += len(set(live_files) - set(frozen_files))
        for rel, p in frozen_files.items():
            live = live_files.get(rel)
            if live is None:
                report["missing_in_live"].append(rel)
                continue
            if p.stat().st_size != live.stat().st_size:
                report["size_mismatches"].append((rel, p.stat().st_size, live.stat().st_size))
    report["ok"] = not report["size_mismatches"] and not report["missing_in_live"]
    return report


def main() -> int:
    frozen_root, live_root = Path(sys.argv[1]), Path(sys.argv[2])
    ok = False
    with track_job(
        script="data.verify_frozen_copy",
        objective=f"Intégrité (heuristique tailles) de la copie figée {frozen_root.name} vs live",
        launched_by="agent:performance",
    ) as job:
        job.set_progress(0.2, "Comparaison des tailles frozen vs live…")
        report = compare_sizes(frozen_root, live_root)
        ok = report["ok"]

        print(f"Fichiers figés vérifiés : {report['total_frozen']:,}")
        print(f"Fichiers uniquement dans le live (ajouts post-copie, normal) : {report['only_in_live']:,}")
        for rel in report["missing_in_live"][:10]:
            print(f"   ❌ figé absent du live : {rel}")
        for rel, fs, ls in report["size_mismatches"][:10]:
            print(f"   ❌ taille différente : {rel} ({fs} vs {ls})")
        print(
            f"\nVERDICT (heuristique tailles) : "
            f"{'✅ aucune anomalie de taille' if report['ok'] else '❌ anomalies détectées'}"
        )
        print("Rappel : ce contrôle est une heuristique — l'acceptation repose sur la")
        print("lisibilité lors des builds (0 'illisible ignoré'), la cohérence du")
        print("manifeste (--check) et la restriction cible exacte.")
        # Finalisation explicite en échec + return HORS du with (revue JEV 29/12)
        if not ok:
            job.finish("failed", message="Anomalies de taille détectées")
        else:
            job.set_progress(1.0, "Terminé")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
