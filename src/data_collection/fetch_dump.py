"""Téléchargement des dumps mensuels Arctic Shift via BitTorrent (libtorrent).

L'API Arctic Shift étant en panne (depuis 2026-12-21, confirme sur
https://github.com/ArthurHeitmann/arctic_shift/issues/99), les dumps mensuels
publics constituent une source alternative : fichiers ``.zst`` (JSONL
compresse zstandard) contenant TOUT Reddit du mois. Le filtrage par
subreddit est effectue ensuite par ``filter_dump.py``.

Les liens torrents sont publies sur Academic Torrents (voir
``download_links.md`` du repo ArthurHeitmann/arctic_shift). Ce script
telecharge le fichier .torrent puis lance le téléchargement avec
libtorrent, en priorisant le fichier submissions (RS, ~17 Go) pour pouvoir
valider la chaine de filtrage rapidement pendant que les commentaires
(RC, ~55 Go) arrivent ensuite.

Usage:
    python -m src.data_collection.fetch_dump --month 2026-11
    python -m src.data_collection.fetch_dump --month 2026-11 --both-full-speed
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import libtorrent as lt
import requests

from src.utils.job_registry import track_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DUMP_DIR = PROJECT_ROOT / "data" / "dumps"

HEADERS = {
    "User-Agent": "LoLPredictorResearch/1.0 (educational project; contact: local)",
}

#: Infohashes Academic Torrents par mois (depuis download_links.md du repo
#: ArthurHeitmann/arctic_shift, releve le 2026-12-22). 2026-10 a un schema
#: JSON potentiellement legerement different (note du mainteneur).
KNOWN_DUMPS = {
    "2024-04": "ad4617a3e9c1f52405197fc088b28a8018e12a7a",
    "2024-05": "4f60634d96d35158842cd58b495dc3b444d78b0d",
    "2024-06": "dcdecc93ca9a9d758c045345112771cef5b4989a",
    "2024-07": "6e5300446bd9b328d0b812cdb3022891e086d9ec",
    "2024-08": "8c2d4b00ce8ff9d45e335bed106fe9046c60adb0",
    "2024-09": "43a6e113d6ecacf38e58ecc6caa28d68892dd8af",
    "2024-10": "507dfcda29de9936dd77ed4f34c6442dc675c98f",
    "2024-11": "a1b490117808d9541ab9e3e67a3447e2f4f48f01",
    "2024-12": "eb2017da9f63a49460dde21a4ebe3b7c517f3ad9",
    "2025-01": "4fd14d4c3d792e0b1c5cf6b1d9516c48ba6c4a24",
    "2025-02": "2f873e0b15da5ee29b63e586c0ab1dedd3508870",
    "2025-03": "69d5e046e15c02182430879f50d62b18fe1404fb",
    "2025-04": "552f34df5b830d18f98b69541e7e84f2658346b9",
    "2025-05": "186a0f85a52ff4f1b08677cd312423ace9b34976",
    "2025-06": "bec5590bd3bc6c0f2d868f36ec92bec1aff4480e",
    "2025-07": "b6a7ccf72368a7d39c018c423e01bc15aa551122",
    "2025-08": "c71a97c1f7f676c56963c4e15a81f20afb0109be",
    "2025-09": "a92ce24b4180e4aa9295353f4d26f050031e3058",
    "2025-10": "cb4fa22ea76ea0a2bb38885b27323c94a5d9d16c",
    "2025-11": "2d056b22743718ac81915f25b094b6226668663f",
    "2025-12": "481bf2eac43172ae724fd6c75dbcb8e27de77734",
    "2026-01": "8412b89151101d88c915334c45d9c223169a1a60",
    "2026-02": "c5ba00048236b60f819dbf010e9034d24fc291fb",
    "2026-03": "668087bb8c8c9c763b27a1a4c5e7fcb6add25f2c",
    "2026-04": "85d017ddd06920534187e7d45f21c7cec90c9bca",
    "2026-05": "55199eff9368cde1f5c1262dd7c1af09f7503ea5",
    "2026-06": "3bac8bd352bbb74bbb23df4273cf3da5d66ee5a5",
    "2026-07": "e04a4fda12826ab1d181eef6512b36aca63c70ff",
    "2026-08": "f4848163a5fb650e4b15eee0202858447bca120a",
    "2026-09": "98b6dbad155750c4d5f65d5923e0c2d11f46da85",
    "2026-10": "cad23a4958be1af511a0f85d7cdb6b5ff50ea972",
    "2026-11": "829bcf9103f6453b9990da01ca48319c79b8c5af",
}

ACADEMIC_TORRENTS_DOWNLOAD = "https://academictorrents.com/download/{infohash}"

DHT_ROUTERS = (
    ("router.bittorrent.com", 6881),
    ("router.utorrent.com", 6881),
    ("dht.transmissionbt.com", 6881),
)


def fetch_torrent_file(infohash: str, dest_dir: Path, month: str) -> Path:
    """Telecharge le fichier .torrent d'un dump depuis Academic Torrents."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"dump_{month}.torrent"
    if dest.exists() and dest.stat().st_size > 0:
        logger.info(f"Fichier .torrent deja present: {dest}")
        return dest
    url = ACADEMIC_TORRENTS_DOWNLOAD.format(infohash=infohash)
    logger.info(f"Telechargement du .torrent: {url}")
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    logger.info(f".torrent sauvegarde: {dest} ({dest.stat().st_size} octets)")
    return dest


def _find_file_indices(ti: lt.torrent_info) -> tuple[int | None, int | None]:
    """Retourne (index RS submissions, index RC comments) dans le torrent."""
    fs = ti.files()
    idx_rs: int | None = None
    idx_rc: int | None = None
    for i in range(ti.num_files()):
        path = fs.file_path(i).lower().replace("\\", "/")
        if not path.endswith(".zst"):
            continue
        if "submission" in path:
            idx_rs = i
        elif "comment" in path:
            idx_rc = i
    return idx_rs, idx_rc


def download_dump(
    month: str,
    output_dir: Path = DUMP_DIR,
    rs_first: bool = True,
    poll_interval: float = 30.0,
    job=None,
) -> dict:
    """Telecharge un dump mensuel complet via BitTorrent.

    Args:
        month: Mois du dump (``YYYY-MM``, cf. KNOWN_DUMPS).
        output_dir: Dossier racine des dumps (defaut ``data/dumps``).
        rs_first: Si True, telecharge d'abord le fichier submissions (RS),
            puis active les commentaires (RC) une fois RS termine.
        poll_interval: Intervalle de log/progression (secondes).
        job: Handle de job registry (dashboard).

    Returns:
        Dict avec les chemins des fichiers telecharges et les stats.
    """
    if month not in KNOWN_DUMPS:
        raise ValueError(f"Mois inconnu: {month}. Disponibles: {sorted(KNOWN_DUMPS)}")

    torrent_path = fetch_torrent_file(KNOWN_DUMPS[month], output_dir, month)
    ti = lt.torrent_info(lt.bdecode(torrent_path.read_bytes()))
    fs = ti.files()
    save_dir = (output_dir / month).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    idx_rs, idx_rc = _find_file_indices(ti)
    total_bytes = ti.total_size()
    logger.info(f"Dump {month}: {ti.num_files()} fichiers, {total_bytes / 1e9:.2f} Go")
    for i in range(ti.num_files()):
        logger.info(f"  [{i}] {fs.file_path(i)} — {fs.file_size(i) / 1e9:.2f} Go")

    ses = lt.session()
    ses.listen_on(6881, 6891)
    for host, port in DHT_ROUTERS:
        try:
            ses.add_dht_router(host, port)
        except Exception:  # noqa: BLE001 - routeur DHT optionnel
            pass
    ses.apply_settings({"connections_limit": 500})

    handle = ses.add_torrent({"ti": ti, "save_path": str(save_dir)})

    if rs_first and idx_rc is not None:
        handle.file_priority(idx_rc, 0)  # en pause jusqu'a la fin de RS
        logger.info("Priorite: RS (submissions) d'abord, RC (commentaires) en pause")
    if idx_rs is not None:
        handle.file_priority(idx_rs, 7)

    rc_activated = not rs_first or idx_rc is None
    start_time = time.time()

    while True:
        time.sleep(poll_interval)
        s = handle.status()
        try:
            file_prog = handle.file_progress()
        except Exception:  # noqa: BLE001
            file_prog = []

        # Activation de RC une fois RS complet
        if not rc_activated and idx_rs is not None and idx_rc is not None:
            if len(file_prog) > idx_rs and file_prog[idx_rs] >= fs.file_size(idx_rs):
                handle.file_priority(idx_rc, 7)
                rc_activated = True
                logger.info("RS termine -> activation du téléchargement RC (commentaires)")

        done_bytes = sum(
            min(file_prog[i], fs.file_size(i)) if i < len(file_prog) else 0
            for i in range(ti.num_files())
        )
        all_done = (
            len(file_prog) >= ti.num_files()
            and all(file_prog[i] >= fs.file_size(i) for i in range(ti.num_files()))
        )

        rate = s.download_payload_rate or s.download_rate or 0
        elapsed = time.time() - start_time
        eta_h = (total_bytes - done_bytes) / rate / 3600 if rate > 0 else float("inf")
        logger.info(
            f"{done_bytes / 1e9:6.2f}/{total_bytes / 1e9:.2f} Go "
            f"({done_bytes / total_bytes * 100:5.1f}%) | "
            f"{rate / 1e6:6.2f} MB/s | pairs: {s.num_peers:3d} | "
            f"ETA: {eta_h:5.1f} h | état: {s.state}"
        )
        if job is not None:
            job.set_progress(
                done_bytes / total_bytes,
                f"dump {month}: {done_bytes / 1e9:.1f}/{total_bytes / 1e9:.1f} Go "
                f"({rate / 1e6:.1f} MB/s, {s.num_peers} pairs)",
            )

        if all_done or s.is_seeding:
            logger.info(f"Dump {month} termine en {elapsed / 3600:.2f} h")
            break

    paths = {
        "save_dir": str(save_dir),
        "files": [str(save_dir / fs.file_path(i)) for i in range(ti.num_files())],
        "idx_rs": idx_rs,
        "idx_rc": idx_rc,
        "total_bytes": total_bytes,
    }
    if job is not None:
        job.set_progress(1.0, f"dump {month} termine")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Telechargement dumps Arctic Shift (BitTorrent)")
    parser.add_argument("--month", required=True, choices=sorted(KNOWN_DUMPS), help="Mois du dump")
    parser.add_argument("--output-dir", type=str, default=str(DUMP_DIR), help="Dossier de sortie")
    parser.add_argument(
        "--both-full-speed",
        action="store_true",
        help="Telecharger RS et RC simultaneement a pleine vitesse (defaut: RS d'abord)",
    )
    parser.add_argument("--poll-interval", type=float, default=30.0, help="Intervalle de log (s)")
    args = parser.parse_args()

    with track_job(
        script="data_collection.fetch_dump",
        objective=f"Telechargement dump Arctic Shift {args.month} (BitTorrent)",
    ) as job:
        paths = download_dump(
            month=args.month,
            output_dir=Path(args.output_dir),
            rs_first=not args.both_full_speed,
            poll_interval=args.poll_interval,
            job=job,
        )
        logger.info(f"Fichiers: {paths['files']}")


if __name__ == "__main__":
    main()
