"""Vérifie l'intégrité de la copie figée par rapport au répertoire live.

Usage: python scripts/verify_frozen_copy.py <frozen_root> <live_raw_dir>

Détecte les copies partielles (fichier capturé pendant son écriture par le
collecteur) en comparant la TAILLE de chaque fichier figé à son homologue
live : une taille figée inférieure à la taille live = copie tronquée.
Les fichiers live absents du figé sont normaux (ajoutés après la copie) et
simplement comptés. Exit 1 si au moins une taille diffère.

Complément : après les builds, exiger 0 warning « illisible ignoré » dans
les logs des deux builds (scan externe) — un fichier figé corrompu y
apparaîtrait.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.job_registry import track_job  # noqa: E402

SOURCE_DIRS = ("matches", "players", "players_parquet")


def main() -> int:
    frozen_root, live_root = Path(sys.argv[1]), Path(sys.argv[2])
    with track_job(
        script="data.verify_frozen_copy",
        objective=f"Intégrité de la copie figée {frozen_root.name} vs live",
        launched_by="agent:performance",
    ) as job:
        ok = True
        total = 0
        for sub in SOURCE_DIRS:
            fdir, ldir = frozen_root / sub, live_root / sub
            if not fdir.is_dir():
                continue
            files = sorted(p for p in fdir.rglob("*") if p.is_file())
            mismatches = []
            only_live = 0
            for i, p in enumerate(files):
                rel = p.relative_to(fdir)
                live = ldir / rel
                total += 1
                if not live.exists():
                    only_live += 1  # supprimé du live (rare) — à signaler
                    mismatches.append((str(rel), "absent du live"))
                    continue
                if p.stat().st_size != live.stat().st_size:
                    mismatches.append((str(rel), f"{p.stat().st_size} vs {live.stat().st_size}"))
                if (i + 1) % 100000 == 0:
                    job.set_progress(0.9 * (i + 1) / max(1, len(files)), f"{sub} {i + 1:,}/{len(files):,}")
            print(f"{sub}: {len(files):,} fichiers figés vérifiés, {len(mismatches)} anomalies", flush=True)
            for rel, why in mismatches[:10]:
                print(f"   ❌ {rel}: {why}", flush=True)
            if mismatches:
                ok = False
        print(f"\nTotal vérifié : {total:,} fichiers")
        print(f"VERDICT : {'✅ COPIE INTÈGRE (tailles identiques au live)' if ok else '❌ COPIE PARTIELLE DÉTECTÉE'}")
        job.set_progress(1.0, "Terminé" if ok else "Anomalies détectées")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
