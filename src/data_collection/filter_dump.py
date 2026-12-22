"""Filtrage des dumps mensuels Arctic Shift sur les subreddits LoL ciblés.

Les dumps mensuels (``RC_AAAA-MM.zst`` commentaires, ``RS_AAAA-MM.zst`` posts)
contiennent TOUT Reddit du mois au format JSONL compressé zstandard. Ce script
streame le fichier, ne garde que les documents des subreddits ciblés, et les
écrit dans le corpus ``data/text/reddit_<sub>.txt`` **au même format et avec
les mêmes filtres** que le scraper API (``scrape_lol.py``) :

- format docs : ``[r/<sub>] <title>\\n<selftext>`` (posts) et
  ``[r/<sub> comment] <body>`` (commentaires), séparés par ``<<<DOC>>>`` ;
- filtres identiques : score minimum, longueur minimum, commentaires bots,
  ``[deleted]``/``[removed]`` ;
- dédup cross-source via l'index ``.seen`` de ``save_text`` → un document déjà
  collecté par l'API n'est jamais ré-écrit, et inversement.

Les checkpoints de l'API ne sont PAS modifiés : un dump ne couvre qu'un mois,
l'avance du curseur exigerait une couverture continue (gérée plus tard si
tous les mois intermédiaires sont filtrés). En revanche le filtrage lui-même
a son propre checkpoint (``<fichier>.zst.filter_checkpoint.json``) pour
reprendre sur incident sans tout re-parser.

Usage:
    python -m src.data_collection.filter_dump --file data/dumps/2026-11/reddit/submissions/RS_2026-11.zst
    python -m src.data_collection.filter_dump --month 2026-11
    python -m src.data_collection.filter_dump --month 2026-11 --dry-run --max-lines 200000
"""

from __future__ import annotations

import argparse
import io
import logging
import re
import time
from pathlib import Path

import zstandard as zstd

try:
    import orjson as json_lib  # plus rapide que json pour les gros volumes
except ImportError:  # pragma: no cover
    import json as json_lib  # type: ignore[no-redef]

from src.data_collection.scrape_lol import (
    TEXT_DIR,
    clean_reddit_text,
    is_bot_comment,
    save_text,
)
from src.data_collection.scrape_massive import SUBREDDITS
from src.utils.job_registry import track_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DUMP_DIR = PROJECT_ROOT / "data" / "dumps"

#: Correspondance nom de subreddit en minuscules -> nom canonique (celui
#: utilisé par le scraper API dans les textes ``[r/<sub>]`` et les fichiers).
CANONICAL_SUBS = {s.lower(): s for s in SUBREDDITS}

LOG_EVERY_LINES = 2_000_000


def build_subreddit_prefilter(subreddits: list[str]) -> "re.Pattern[bytes]":
    """Regex bytes qui ne matche que les lignes des subreddits ciblés.

    Pré-filtre optionnel (``--prefilter``) : évite le parse JSON complet pour
    ~99,99 % des lignes d'un dump global. Les candidats restent re-validés par
    le parse JSON complet (autorité), donc seuls des faux positifs sont
    possibles (sans conséquence) ; les faux négatifs sont exclus par construction
    si le format du dump est ``"subreddit":"<nom>"`` (validé sur RS 2026-11 :
    matchés identiques avec/sans pré-filtre).
    """
    names = "|".join(re.escape(s.lower()) for s in subreddits)
    return re.compile(rb'"subreddit":\s*"(?:' + names.encode() + rb')"', re.I)


def _checkpoint_path_for(path: Path) -> Path:
    return Path(str(path) + ".filter_checkpoint.json")


def _save_checkpoint(ckpt_path: Path, state: dict) -> None:
    payload = json_lib.dumps(state)
    if isinstance(payload, bytes):
        ckpt_path.write_bytes(payload)
    else:
        ckpt_path.write_text(payload, encoding="utf-8")


def _load_checkpoint(ckpt_path: Path) -> dict:
    try:
        return json_lib.loads(ckpt_path.read_bytes())
    except Exception:  # noqa: BLE001 - checkpoint corrompu = on repart de zero
        return {}


def iter_dump_lines(path: Path):
    """Streme un fichier .zst JSONL : yield (ligne_bytes, octets_compressés_lus)."""
    file_size = path.stat().st_size
    with open(path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            buffered = io.BufferedReader(reader, buffer_size=1024 * 1024)
            for line in buffered:
                yield line, fh.tell(), file_size


def build_document(obj: dict, canonical_sub: str, min_score: int, min_length: int) -> str | None:
    """Construit le document corpus d'un objet dump, ou None si filtré.

    Réplique exactement la logique de ``RedditScraper.scrape_subreddit_history``
    pour garantir l'homogénéité du corpus et l'efficacité de la dédup.
    """
    score = obj.get("score")
    try:
        score = int(score) if score is not None else 0
    except (TypeError, ValueError):
        score = 0

    if "body" in obj:  # commentaire (RC)
        if score < min_score:
            return None
        body = clean_reddit_text(obj.get("body") or "")
        if body in ("[deleted]", "[removed]", ""):
            return None
        if is_bot_comment(body):
            return None
        if len(body) < min_length:
            return None
        return f"[r/{canonical_sub} comment] {body}"

    # post (RS)
    if score < min_score:
        return None
    title = clean_reddit_text(obj.get("title") or "")
    selftext = clean_reddit_text(obj.get("selftext") or "")
    text = f"[r/{canonical_sub}] {title}\n{selftext}".strip()
    if len(text) < min_length:
        return None
    return text


def filter_dump_file(
    path: Path,
    subreddits: list[str] | None = None,
    min_score: int = 2,
    min_length: int = 100,
    flush_every: int = 20000,
    max_lines: int | None = None,
    dry_run: bool = False,
    output_dir: Path = TEXT_DIR,
    resume: bool = True,
    prefilter: bool = False,
    job=None,
) -> dict:
    """Filtre un fichier dump .zst sur les subreddits ciblés.

    Checkpoint/reprise (règle projet) : l'état est persisté dans
    ``<fichier>.zst.filter_checkpoint.json`` à chaque flush. En cas
    d'incident, relancer reprend au dernier flush : les lignes déjà traitées
    sont sautées **sans parsing** (décompression seule, rapide). Les index
    ``.seen`` des subreddits cibles sont supprimés à la reprise pour être
    reconstruits depuis les .txt au premier flush — cela ferme la fenêtre de
    crash entre l'écriture du .txt et celle du .seen (anti-doublon).

    Returns:
        Statistiques : lignes lues, documents matchés/écrits par subreddit,
        lignes invalides, etc.
    """
    path = Path(path)
    subs = {s.lower(): s for s in (subreddits or SUBREDDITS)}
    prefilter_re = build_subreddit_prefilter(list(subs.values())) if prefilter else None
    if prefilter_re is not None:
        logger.info("Pré-filtre regex activé (parse JSON réservé aux candidats)")
    stats: dict = {
        "file": str(path),
        "lines_read": 0,
        "invalid_lines": 0,
        "matched": 0,
        "written": 0,
        "per_sub": {},
    }
    buffers: dict[str, list[str]] = {s: [] for s in subs.values()}
    start = time.time()

    # --- Reprise sur incident ---------------------------------------------
    ckpt_path = _checkpoint_path_for(path)
    resume_from = 0
    last_flush_line = 0
    if resume and not dry_run and ckpt_path.exists():
        state = _load_checkpoint(ckpt_path)
        if state.get("done"):
            logger.info(f"{path.name} déjà filtré (checkpoint done) — rien à faire")
            return state.get("stats", stats)
        resume_from = int(state.get("lines_processed") or 0)
        last_flush_line = resume_from
        saved_stats = state.get("stats") or {}
        # Seuls les compteurs cumulatifs sont restaurés : lines_read repart de
        # 0 à chaque run (il sert de position dans le fichier pour le skip).
        for key in ("matched", "written"):
            stats[key] = saved_stats.get(key, 0)
        stats["per_sub"] = saved_stats.get("per_sub", {})
        if resume_from > 0:
            # Reconstruction des .seen depuis les .txt au prochain save_text :
            # garantit qu'un doc écrit juste avant le crash n'est pas ré-écrit.
            for sub in subs.values():
                seen = output_dir / f"reddit_{sub}.txt.seen"
                if seen.exists():
                    seen.unlink()
            logger.info(
                f"Reprise de {path.name} à la ligne {resume_from:,} "
                f"(.seen à reconstruire, {stats['matched']:,} docs déjà matchés)"
            )

    def save_ckpt(done: bool) -> None:
        if dry_run:
            return
        _save_checkpoint(ckpt_path, {
            "lines_processed": last_flush_line,
            "done": done,
            "stats": stats,
        })

    def flush() -> dict[str, int]:
        """Écrit les buffers ; retourne {sub: nb docs écrits}."""
        nonlocal last_flush_line
        written_per_sub: dict[str, int] = {}
        for sub, buf in buffers.items():
            if not buf:
                continue
            if dry_run:
                n = len(buf)
            else:
                out = output_dir / f"reddit_{sub}.txt"
                n = save_text(buf, out, min_length=min_length)
            written_per_sub[sub] = n
            stats["written"] += n
            buf.clear()
        last_flush_line = stats["lines_read"]
        save_ckpt(done=False)
        return written_per_sub

    completed = True
    for line, bytes_read, file_size in iter_dump_lines(path):
        if max_lines is not None and stats["lines_read"] >= max_lines:
            completed = False
            break  # avant incrément : la ligne n'est ni comptée ni parsée
        stats["lines_read"] += 1

        # Log de progression en tête de boucle : doit s'exécuter pour CHAQUE
        # ligne (placé après les `continue`, il ne se déclencherait jamais,
        # la majorité des lignes étant hors subreddits ciblés).
        if stats["lines_read"] % LOG_EVERY_LINES == 0:
            elapsed = time.time() - start
            rate = (stats["lines_read"] - resume_from) / elapsed if elapsed > 0 else 0
            progress = bytes_read / file_size if file_size else 0
            logger.info(
                f"{stats['lines_read']:,} lignes ({progress * 100:.1f}% du fichier) | "
                f"{rate:,.0f} lignes/s | matchés: {stats['matched']:,} | "
                f"écrits: {stats['written']:,}"
            )
            if job is not None:
                job.set_progress(
                    progress,
                    f"{path.name}: {progress * 100:.0f}% — {stats['matched']:,} docs matchés",
                )

        if stats["lines_read"] <= resume_from:
            continue  # déjà traité avant l'incident — saut sans parsing
        line = line.strip()
        if not line:
            continue
        if prefilter_re is not None and not prefilter_re.search(line):
            continue  # hors subreddits ciblés — évite le parse JSON
        try:
            obj = json_lib.loads(line)
        except Exception:  # noqa: BLE001 - ligne corrompue dans un dump massif
            stats["invalid_lines"] += 1
            continue
        if not isinstance(obj, dict):
            stats["invalid_lines"] += 1
            continue

        sub_raw = obj.get("subreddit")
        if not isinstance(sub_raw, str):
            continue
        canonical = subs.get(sub_raw.lower())
        if canonical is None:
            continue

        doc = build_document(obj, canonical, min_score, min_length)
        if doc is None:
            continue

        stats["matched"] += 1
        sub_stats = stats["per_sub"].setdefault(canonical, {"matched": 0, "written": 0})
        sub_stats["matched"] += 1
        buffers[canonical].append(doc)
        if len(buffers[canonical]) >= flush_every:
            for sub, n in flush().items():
                stats["per_sub"][sub]["written"] += n

    for sub, n in flush().items():
        stats["per_sub"][sub]["written"] += n
    save_ckpt(done=completed)

    elapsed = time.time() - start
    logger.info(f"\n=== Filtrage termine: {path.name} ===")
    logger.info(f"Lignes lues: {stats['lines_read']:,} ({stats['invalid_lines']:,} invalides)")
    logger.info(f"Documents matchés: {stats['matched']:,} | écrits (nouveaux): {stats['written']:,}")
    logger.info(f"Durée: {elapsed / 60:.1f} min")
    for sub, sub_stats in sorted(stats["per_sub"].items()):
        logger.info(f"  r/{sub}: {sub_stats['matched']:,} matchés")
    return stats


def find_month_files(month: str, dump_dir: Path = DUMP_DIR) -> list[Path]:
    """Retrouve les fichiers .zst d'un mois de dump téléchargé."""
    month_dir = dump_dir / month
    if not month_dir.exists():
        raise FileNotFoundError(f"Dossier du dump absent: {month_dir} (lancer fetch_dump d'abord)")
    files = sorted(month_dir.rglob("*.zst"))
    if not files:
        raise FileNotFoundError(f"Aucun .zst dans {month_dir} (téléchargement pas termine ?)")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Filtrage dumps Arctic Shift -> corpus LoL")
    parser.add_argument("--file", type=str, default=None, help="Fichier .zst unique à filtrer")
    parser.add_argument("--month", type=str, default=None, help="Mois du dump (tous les .zst)")
    parser.add_argument("--dump-dir", type=str, default=str(DUMP_DIR), help="Dossier des dumps")
    parser.add_argument("--subreddits", type=str, default=None, help="Liste séparée par des virgules")
    parser.add_argument("--min-score", type=int, default=2, help="Score minimum (défaut: 2, comme l'API)")
    parser.add_argument("--min-length", type=int, default=100, help="Longueur min (défaut: 100)")
    parser.add_argument("--flush-every", type=int, default=20000, help="Docs avant flush disque")
    parser.add_argument("--max-lines", type=int, default=None, help="Limite de lignes (test)")
    parser.add_argument("--dry-run", action="store_true", help="Compter sans écrire")
    parser.add_argument(
        "--no-resume", action="store_true", help="Ignorer le checkpoint de reprise existant"
    )
    parser.add_argument(
        "--prefilter",
        action="store_true",
        help="Pré-filtre regex sur le champ subreddit avant parse JSON (~+40%% débit)",
    )
    parser.add_argument("--output-dir", type=str, default=str(TEXT_DIR), help="Dossier corpus")
    args = parser.parse_args()

    if args.file:
        files = [Path(args.file)]
    elif args.month:
        files = find_month_files(args.month, Path(args.dump_dir))
    else:
        parser.error("Préciser --file ou --month")

    subreddits = args.subreddits.split(",") if args.subreddits else None
    label = args.month or (files[0].name if files else "dump")

    with track_job(
        script="data_collection.filter_dump",
        objective=f"Filtrage dump Arctic Shift {label} -> corpus LoL",
    ) as job:
        for f in files:
            logger.info(f"\n{'=' * 60}\nFiltrage: {f}\n{'=' * 60}")
            filter_dump_file(
                f,
                subreddits=subreddits,
                min_score=args.min_score,
                min_length=args.min_length,
                flush_every=args.flush_every,
                max_lines=args.max_lines,
                dry_run=args.dry_run,
                output_dir=Path(args.output_dir),
                resume=not args.no_resume,
                prefilter=args.prefilter,
                job=job,
            )


if __name__ == "__main__":
    main()
