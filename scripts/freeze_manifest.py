"""Génère le manifeste SHA-256 d'un univers brut figé (copie immuable).

Usage: python scripts/freeze_manifest.py <frozen_root>

Enregistre, pour la reconstruction A/B contrôlée (grâce 24 h vs strict) :
- un JSONL avec 1 ligne par fichier : {"path", "size", "sha256"} ;
- un empreinte unique de l'univers : sha256 des sha256 concaténés (triés par path) ;
- l'état du code : git HEAD, hash du diff de travail, empreinte des sources
  feature_engineering + builder (à re-vérifier avant chaque build).

Le manifeste décrit la COPIE (pas le répertoire live) : il est donc auto-cohérent
même si la collecte continue d'écrire dans data/raw pendant la copie.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

SOURCE_DIRS = ("matches", "players", "players_parquet")
CODE_FILES = [
    "scripts/build_jev_dataset.py",
    *[
        str(p)
        for p in sorted(Path("src/feature_engineering").glob("*.py"))
    ],
]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def main() -> None:
    root = Path(sys.argv[1])
    assert root.is_dir(), f"{root} introuvable"

    entries = []
    for sub in SOURCE_DIRS:
        d = root / sub
        if not d.is_dir():
            print(f"WARNING: {d} absent", flush=True)
            continue
        files = sorted(p for p in d.rglob("*") if p.is_file())
        print(f"{sub}: {len(files):,} fichiers…", flush=True)
        for i, p in enumerate(files):
            entries.append(
                {
                    "path": str(p.relative_to(root)).replace("\\", "/"),
                    "size": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
            if (i + 1) % 50000 == 0:
                print(f"  {sub}: {i + 1:,}/{len(files):,} hashés", flush=True)

    # Empreinte unique de l'univers : sha256 des sha256 triés par path
    universe = hashlib.sha256()
    for e in sorted(entries, key=lambda e: e["path"]):
        universe.update(e["sha256"].encode())
    universe_sha = universe.hexdigest()

    # Empreinte du code (sources feature engineering + builder)
    code_sha = hashlib.sha256()
    for f in CODE_FILES:
        p = Path(f)
        if p.exists():
            code_sha.update(f.encode())
            code_sha.update(sha256_file(p).encode())
    code_fingerprint = code_sha.hexdigest()

    header = {
        "frozen_root": str(root),
        "created_at_utc": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "file_count": len(entries),
        "total_bytes": sum(e["size"] for e in entries),
        "universe_sha256": universe_sha,
        "code_fingerprint_sha256": code_fingerprint,
        "code_files": CODE_FILES,
        "git_head": git("rev-parse", "HEAD"),
        "git_diff_sha256": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest(),
        "git_status_porcelain_sha256": hashlib.sha256(
            git("status", "--porcelain").encode()
        ).hexdigest(),
    }

    out_jsonl = root / "MANIFEST_files.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    out_header = root / "MANIFEST_header.json"
    out_header.write_text(json.dumps(header, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n✅ Manifeste écrit : {out_jsonl.name} + {out_header.name}", flush=True)
    print(json.dumps(header, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
