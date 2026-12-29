"""Manifeste SHA-256 d'un univers brut figé (copie immuable) + preuves.

Modes (usage : python scripts/freeze_manifest.py <frozen_root> [--check|--verify|--header-only]) :

- **défaut** : hashage incrémental de tous les fichiers de <root>/{matches,
  players, players_parquet} → MANIFEST_files.jsonl (1 ligne par fichier :
  path, size, sha256 ; flush toutes les 500 entrées ; reprise sur crash) +
  MANIFEST_header.json (empreinte d'univers, empreinte code, git, cohérence).
- **--check** : contrôle STRUCTUREL d'un manifeste existant (lignes ==
  chemins uniques == fichiers réels). Ne prouve PAS le contenu des bytes.
- **--verify** : PREUVE DE CONTENU — re-hash complet de chaque fichier listé,
  comparaison sha+taille par fichier, recalcul de l'universe_sha256 et
  comparaison au header. À exécuter avant chaque build (revue JEV).
- **--header-only** : régénère MANIFEST_header.json depuis le JSONL existant
  sans re-hasher (récupération après crash dans la section header).

Empreinte d'univers : sha256 des lignes « path|size|sha256 » triées par path.
Empreinte code : sha256 des sources src/feature_engineering/*.py +
scripts/build_jev_dataset.py (re-vérifiée avant chaque build).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.job_registry import track_job  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOURCE_DIRS = ("matches", "players", "players_parquet")
CODE_FILES = [
    "scripts/build_jev_dataset.py",
    *[str(p) for p in sorted(Path("src/feature_engineering").glob("*.py"))],
]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    """Appel git robuste : la sortie peut contenir de l'UTF-8 (docs français)
    que le décodage cp1252 par défaut fait planter (UnicodeDecodeError)."""
    r = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return (r.stdout or "").strip()


# ---------------------------------------------------------------------------
# Manifeste : chargement tolérant, empreintes, cohérence
# ---------------------------------------------------------------------------


def load_manifest_entries(jsonl_path: Path) -> tuple[list[dict], int, int]:
    """Recharge un manifeste de façon tolérante (reprise après crash).

    Retourne (entrées dédupliquées par path, nb lignes malformées
    quarantaisées, nb doublons identiques ignorés). Doublons strictement
    identiques → dédupliqués ; doublons CONFLICTUELS (même path, size ou sha
    différents) → ValueError (jamais de hash obsolète conservé silencieusement).
    """
    entries: dict[str, dict] = {}
    malformed = 0
    dupes = 0
    if not jsonl_path.exists():
        return [], 0, 0
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
                path, size, sha = e["path"], e["size"], e["sha256"]
            except (json.JSONDecodeError, KeyError, TypeError):
                malformed += 1
                continue
            if path in entries:
                prev = entries[path]
                if prev["size"] == size and prev["sha256"] == sha:
                    dupes += 1
                    continue
                raise ValueError(
                    f"Doublon CONFLICTUEL dans le manifeste : {path} "
                    f"(size {prev['size']} vs {size}, sha {prev['sha256'][:12]}… vs {sha[:12]}…) — "
                    "re-hash complet requis, reprise avortée"
                )
            entries[path] = {"path": path, "size": size, "sha256": sha}
    if malformed or dupes:
        print(
            f"WARNING manifeste : {malformed} lignes malformées quarantaisées, "
            f"{dupes} doublons identiques ignorés",
            flush=True,
        )
    return list(entries.values()), malformed, dupes


def compute_universe_sha(entries: list[dict]) -> str:
    """Empreinte unique de l'univers : sha256 des « path|size|sha256 » triés
    par path (inclut path + taille, pas seulement les sha — revue JEV)."""
    universe = hashlib.sha256()
    for e in sorted(entries, key=lambda e: e["path"]):
        universe.update(f"{e['path']}|{e['size']}|{e['sha256']}\n".encode())
    return universe.hexdigest()


def verify_manifest_consistency(root: Path, entries: list[dict]) -> tuple[bool, str]:
    """Cohérence STRUCTURELLE : lignes == chemins uniques == fichiers réels
    figés (hors MANIFEST_*). Ne prouve pas le contenu des bytes (voir --verify)."""
    paths = [e["path"] for e in entries]
    unique = set(paths)
    real = {
        str(p.relative_to(root)).replace("\\", "/")
        for sub in SOURCE_DIRS
        for p in (root / sub).rglob("*")
        if p.is_file()
    }
    ok = len(paths) == len(unique) == len(real) and unique == real
    msg = (
        f"lignes={len(paths):,} uniques={len(unique):,} réels={len(real):,} "
        f"{'✅ cohérents' if ok else '❌ INCOHÉRENT (manquants=' + str(len(real - unique)) + ', en trop=' + str(len(unique - real)) + ')'}"
    )
    return ok, msg


def compute_code_fingerprint() -> str:
    """Empreinte des sources feature engineering + builder (re-vérifiée avant
    chaque build pour garantir « même code » entre les deux builds)."""
    code_sha = hashlib.sha256()
    for f in CODE_FILES:
        p = Path(f)
        if p.exists():
            code_sha.update(f.encode())
            code_sha.update(sha256_file(p).encode())
    return code_sha.hexdigest()


def build_header(
    root: Path,
    entries: list[dict],
    malformed: int,
    dupes: int,
    universe_sha: str,
    code_fingerprint: str,
) -> dict:
    """Construit le header du manifeste (partagé par le hashage et --header-only)."""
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
    consistent, consistency_msg = verify_manifest_consistency(root, entries)
    header["consistency_ok"] = consistent
    header["consistency_msg"] = consistency_msg
    header["malformed_lines_quarantined"] = malformed
    header["duplicate_lines_ignored"] = dupes
    return header


# ---------------------------------------------------------------------------
# Preuve de contenu (--verify)
# ---------------------------------------------------------------------------


def verify_universe(root: Path) -> tuple[bool, dict]:
    """PREUVE D'IDENTITÉ DU CONTENU : re-hash complet de chaque fichier listé,
    comparaison sha+taille par fichier, recalcul de l'universe_sha256 et
    comparaison au header. Le --check structurel seul ne prouve pas les bytes.
    Lecture seule : ne modifie ni le JSONL ni le header."""
    jsonl_path = root / "MANIFEST_files.jsonl"
    header_path = root / "MANIFEST_header.json"
    report: dict = {"ok": False}
    if not jsonl_path.exists() or not header_path.exists():
        report["error"] = "manifeste absent — lancer d'abord le hashage initial"
        return False, report
    header = json.loads(header_path.read_text(encoding="utf-8"))
    entries, malformed, dupes = load_manifest_entries(jsonl_path)

    struct_ok, struct_msg = verify_manifest_consistency(root, entries)
    report["structural"] = struct_msg
    report["malformed"] = malformed
    report["dupes"] = dupes

    mismatches = []
    rehashed = []
    for i, e in enumerate(entries):
        p = root / e["path"]
        if not p.is_file():
            mismatches.append((e["path"], "fichier absent"))
            continue
        size = p.stat().st_size
        sha = sha256_file(p)
        if size != e["size"] or sha != e["sha256"]:
            mismatches.append(
                (e["path"], f"size {e['size']}→{size}, sha {e['sha256'][:12]}…→{sha[:12]}…")
            )
        rehashed.append({"path": e["path"], "size": size, "sha256": sha})
        if (i + 1) % 50000 == 0:
            print(f"  verify: {i + 1:,}/{len(entries):,} re-hashés", flush=True)

    new_universe_sha = compute_universe_sha(rehashed)
    report["mismatches"] = mismatches
    report["universe_sha256_header"] = header.get("universe_sha256")
    report["universe_sha256_rehash"] = new_universe_sha
    report["universe_match"] = new_universe_sha == header.get("universe_sha256")
    report["ok"] = (
        struct_ok and not malformed and not dupes and not mismatches and report["universe_match"]
    )
    return report["ok"], report


# ---------------------------------------------------------------------------
# Hashage initial (incrémental + reprise)
# ---------------------------------------------------------------------------


def _run(root: Path, job) -> bool:
    """Hashage incrémental + header. Retourne True si le manifeste est
    cohérent (le sys.exit se fait dans main(), HORS du with — revue JEV)."""
    out_jsonl = root / "MANIFEST_files.jsonl"

    # Reprise sur incident : recharge tolérante + dédupliquée, réécriture
    # propre avant d'appender (ligne tronquée / doublons — revue JEV).
    existing, malformed, dupes = load_manifest_entries(out_jsonl)
    if existing:
        print(
            f"Reprise : {len(existing):,} entrées rechargées "
            f"({malformed} malformées, {dupes} doublons)",
            flush=True,
        )
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for e in existing:
                f.write(json.dumps(e) + "\n")
    entries: list[dict] = list(existing)
    done_paths = {e["path"] for e in existing}

    out_f = open(out_jsonl, "a", encoding="utf-8")
    try:
        for sub in SOURCE_DIRS:
            d = root / sub
            if not d.is_dir():
                print(f"WARNING: {d} absent", flush=True)
                continue
            files = sorted(p for p in d.rglob("*") if p.is_file())
            print(f"{sub}: {len(files):,} fichiers…", flush=True)
            n_new = 0
            for i, p in enumerate(files):
                rel = str(p.relative_to(root)).replace("\\", "/")
                if rel in done_paths:
                    continue
                e = {"path": rel, "size": p.stat().st_size, "sha256": sha256_file(p)}
                out_f.write(json.dumps(e) + "\n")
                entries.append(e)
                done_paths.add(rel)
                n_new += 1
                if n_new % 500 == 0:
                    out_f.flush()
                if (i + 1) % 50000 == 0:
                    out_f.flush()
                    print(f"  {sub}: {i + 1:,}/{len(files):,} parcourus ({n_new:,} nouveaux)", flush=True)
                    job.set_progress(
                        0.1 + 0.8 * len(entries) / 420000,
                        f"Hash {sub} {i + 1:,}/{len(files):,}",
                    )
    finally:
        out_f.close()

    universe_sha = compute_universe_sha(entries)
    code_fingerprint = compute_code_fingerprint()
    header = build_header(root, entries, malformed, dupes, universe_sha, code_fingerprint)

    out_header = root / "MANIFEST_header.json"
    out_header.write_text(json.dumps(header, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n✅ Manifeste écrit : MANIFEST_files.jsonl ({len(entries):,} entrées) + {out_header.name}",
        flush=True,
    )
    print(header["consistency_msg"], flush=True)
    print(json.dumps(header, indent=2, ensure_ascii=False), flush=True)
    if not header["consistency_ok"]:
        print("❌ INCOHÉRENCE DÉTECTÉE — ne pas utiliser ce manifeste pour l'acceptation", flush=True)
        job.set_progress(1.0, "Incohérence manifeste")
        return False
    job.set_progress(1.0, "Manifeste terminé")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    """Point d'entrée. Pattern revue JEV 29/12 : le code de sortie est calculé
    DANS le with, finalisé explicitement en cas d'échec (job.finish("failed"),
    idempotent), et le return se fait HORS du with — le context manager ne
    voit pas les valeurs de retour."""
    root = Path(sys.argv[1])
    assert root.is_dir(), f"{root} introuvable"

    if "--check" in sys.argv:
        good = False
        with track_job(
            script="data.freeze_manifest_check",
            objective=f"Contrôle structurel du manifeste {root.name}",
            launched_by="agent:performance",
        ) as job:
            entries, malformed, dupes = load_manifest_entries(root / "MANIFEST_files.jsonl")
            ok, msg = verify_manifest_consistency(root, entries)
            print(f"Entrées : {len(entries):,} (malformées: {malformed}, doublons: {dupes})")
            print(msg)
            print("Rappel : contrôle STRUCTUREL uniquement — la preuve de contenu est --verify.")
            good = ok and not malformed and not dupes
            print(f"VERDICT : {'✅ MANIFESTE COHÉRENT (structurel)' if good else '❌ MANIFESTE À NETTOYER'}")
            if not good:
                job.finish("failed", message="Manifeste à nettoyer")
        return 0 if good else 1

    if "--verify" in sys.argv:
        ok = False
        with track_job(
            script="data.freeze_manifest_verify",
            objective=f"Preuve de contenu de l'univers figé {root.name} (re-hash complet)",
            launched_by="agent:performance",
        ) as job:
            job.set_progress(0.05, "Re-hash complet de l'univers figé…")
            ok, report = verify_universe(root)
            print(f"Structurel : {report.get('structural')}", flush=True)
            print(f"Mismatches contenu : {len(report.get('mismatches', []))}", flush=True)
            for path, why in report.get("mismatches", [])[:10]:
                print(f"   ❌ {path}: {why}", flush=True)
            print(f"universe_sha256 header : {report.get('universe_sha256_header')}", flush=True)
            print(f"universe_sha256 re-hash: {report.get('universe_sha256_rehash')}", flush=True)
            print(f"{'✅' if report.get('universe_match') else '❌'} univers identiques", flush=True)
            print(
                f"\nVERDICT : {'✅ PREUVE DE CONTENU — inputs identiques au manifeste' if ok else '❌ CONTENU DIFFÈRE — ne pas lancer de build'}"
            )
            if not ok:
                job.finish("failed", message="ÉCHEC preuve de contenu")
            else:
                job.set_progress(1.0, "Preuve de contenu OK")
        return 0 if ok else 1

    if "--header-only" in sys.argv:
        # Régénère le header depuis le JSONL existant SANS re-hasher
        # (récupération après un crash dans la section header).
        ok = False
        with track_job(
            script="data.freeze_manifest_header",
            objective=f"Régénération du header du manifeste {root.name} depuis le JSONL",
            launched_by="agent:performance",
        ) as job:
            job.set_progress(0.3, "Chargement des entrées…")
            entries, malformed, dupes = load_manifest_entries(root / "MANIFEST_files.jsonl")
            job.set_progress(0.6, "Calcul des empreintes…")
            header = build_header(
                root,
                entries,
                malformed,
                dupes,
                compute_universe_sha(entries),
                compute_code_fingerprint(),
            )
            out_header = root / "MANIFEST_header.json"
            out_header.write_text(json.dumps(header, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(header, indent=2, ensure_ascii=False), flush=True)
            ok = header["consistency_ok"] and not malformed and not dupes
            print(f"\nVERDICT : {'✅ HEADER RÉGÉNÉRÉ ET COHÉRENT' if ok else '❌ HEADER INCOHÉRENT'}")
            if not ok:
                job.finish("failed", message="Header incohérent")
            else:
                job.set_progress(1.0, "Header régénéré")
        return 0 if ok else 1

    ok = True
    with track_job(
        script="data.freeze_manifest",
        objective=f"Manifeste SHA-256 de l'univers figé {root.name}",
        launched_by="agent:performance",
    ) as job:
        ok = _run(root, job)
        if not ok:
            job.finish("failed", message="Incohérence manifeste détectée")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
