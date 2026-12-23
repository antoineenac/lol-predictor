"""Stockage incrémental SQLite pour l'enrichissement joueurs (rang + masteries).

Remplace l'ancien `enrichment_cache.json` (monolithique, réécrit en entier après
chaque batch — plusieurs Go d'I/O inutile). Ici chaque joueur est écrit
individuellement : le coût d'une sauvegarde est proportionnel au batch, pas à
la taille totale du cache.

Schéma :
- table `ranks`     : puuid -> entrée League-V4 soloQ (JSON, ``null`` si unranked)
- table `masteries` : puuid -> {championId: {championLevel, championPoints, lastPlayTime}}
- table `meta`      : drapeaux internes (ex: migration legacy effectuée)

Seuls les champs réellement utilisés par le feature engineering sont stockés
pour les masteries (level, points, lastPlayTime), ce qui divise le volume par
~5 par rapport aux DTO complets de l'API.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Champs conservés par champion dans la table masteries
MASTERY_FIELDS = ("championLevel", "championPoints", "lastPlayTime")


class EnrichmentStore:
    """Store SQLite incrémental pour rangs et masteries par PUUID."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS ranks (
                puuid TEXT PRIMARY KEY,
                entry TEXT
            );
            CREATE TABLE IF NOT EXISTS masteries (
                puuid TEXT PRIMARY KEY,
                data TEXT
            );
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            """)
        # Migration : horodatage du fetch de chaque snapshot (epoch ms).
        # Les lignes existantes reçoivent 0 = « inconnu » (legacy) — elles seront
        # re-fetchées à la prochaine apparition du joueur (refresh policy).
        for table in ("ranks", "masteries"):
            cols = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            if "fetched_at" not in cols:
                self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN fetched_at INTEGER NOT NULL DEFAULT 0"
                )
                logger.info(f"Migration : colonne fetched_at ajoutée à {table}")
        self._conn.commit()

    def close(self) -> None:
        """Ferme la connexion (commit implicite des écritures en attente)."""
        self._conn.commit()
        self._conn.close()

    def __enter__(self) -> "EnrichmentStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Lectures
    # ------------------------------------------------------------------

    def enriched_puuids(self) -> tuple[set[str], set[str]]:
        """Retourne (puuids avec rang connu, puuids avec masteries connues)."""
        ranks = {r[0] for r in self._conn.execute("SELECT puuid FROM ranks")}
        masteries = {r[0] for r in self._conn.execute("SELECT puuid FROM masteries")}
        return ranks, masteries

    def get_rank(self, puuid: str) -> tuple[bool, Optional[dict]]:
        """Retourne (trouvé, entrée soloQ ou None si unranked)."""
        row = self._conn.execute("SELECT entry FROM ranks WHERE puuid = ?", (puuid,)).fetchone()
        if row is None:
            return (False, None)
        return (True, json.loads(row[0]))

    def get_all_ranks(self) -> dict[str, Optional[dict]]:
        """Charge toutes les entrées de rang en mémoire (volatile, quelques Mo)."""
        return {
            puuid: json.loads(entry)
            for puuid, entry in self._conn.execute("SELECT puuid, entry FROM ranks")
        }

    def get_masteries(self, puuid: str) -> tuple[bool, Optional[dict[str, dict]]]:
        """Retourne (trouvé, {championId: mastery compacte} ou None)."""
        row = self._conn.execute("SELECT data FROM masteries WHERE puuid = ?", (puuid,)).fetchone()
        if row is None:
            return (False, None)
        return (True, json.loads(row[0]))

    def has_masteries(self, puuid: str) -> bool:
        """True si les masteries de ce joueur sont en base (requête légère)."""
        row = self._conn.execute(
            "SELECT 1 FROM masteries WHERE puuid = ? LIMIT 1", (puuid,)
        ).fetchone()
        return row is not None

    def get_rank_fetched_at(self, puuid: str) -> int:
        """Epoch ms du fetch du rang de ce joueur (0 = absent ou legacy inconnu)."""
        row = self._conn.execute(
            "SELECT fetched_at FROM ranks WHERE puuid = ?", (puuid,)
        ).fetchone()
        return int(row[0]) if row else 0

    def get_masteries_fetched_at(self, puuid: str) -> int:
        """Epoch ms du fetch des masteries de ce joueur (0 = absent ou legacy)."""
        row = self._conn.execute(
            "SELECT fetched_at FROM masteries WHERE puuid = ?", (puuid,)
        ).fetchone()
        return int(row[0]) if row else 0

    def get_all_rank_fetched_ats(self) -> dict[str, int]:
        """Charge tous les horodatages de fetch des rangs (puuid -> epoch ms)."""
        return {
            puuid: int(ts)
            for puuid, ts in self._conn.execute("SELECT puuid, fetched_at FROM ranks")
        }

    def get_all_masteries_fetched_ats(self) -> dict[str, int]:
        """Charge tous les horodatages de fetch des masteries."""
        return {
            puuid: int(ts)
            for puuid, ts in self._conn.execute("SELECT puuid, fetched_at FROM masteries")
        }

    def count_ranks(self) -> int:
        """Nombre de joueurs avec un rang en base."""
        return self._conn.execute("SELECT COUNT(*) FROM ranks").fetchone()[0]

    def count_masteries(self) -> int:
        """Nombre de joueurs avec des masteries en base."""
        return self._conn.execute("SELECT COUNT(*) FROM masteries").fetchone()[0]

    # ------------------------------------------------------------------
    # Écritures (incrémentales — commit explicite par batch)
    # ------------------------------------------------------------------

    def set_rank(self, puuid: str, entry: Optional[dict], fetched_at: Optional[int] = None) -> int:
        """Enregistre le rang soloQ d'un joueur (None = unranked, déjà fetché).

        Returns:
            L'epoch ms du fetch enregistré (horodate le snapshot).
        """
        ts = int(fetched_at if fetched_at is not None else time.time() * 1000)
        self._conn.execute(
            "INSERT OR REPLACE INTO ranks (puuid, entry, fetched_at) VALUES (?, ?, ?)",
            (puuid, json.dumps(entry), ts),
        )
        return ts

    def set_masteries(
        self, puuid: str, masteries: list[dict], fetched_at: Optional[int] = None
    ) -> int:
        """Enregistre les masteries d'un joueur (liste brute de l'API).

        Seuls les champs de MASTERY_FIELDS sont conservés, indexés par championId.

        Returns:
            L'epoch ms du fetch enregistré (horodate le snapshot).
        """
        compact = {
            str(m["championId"]): {f: m.get(f) for f in MASTERY_FIELDS}
            for m in masteries
            if "championId" in m
        }
        ts = int(fetched_at if fetched_at is not None else time.time() * 1000)
        self._conn.execute(
            "INSERT OR REPLACE INTO masteries (puuid, data, fetched_at) VALUES (?, ?, ?)",
            (puuid, json.dumps(compact), ts),
        )
        return ts

    def commit(self) -> None:
        """Valide les écritures en attente (à appeler après chaque batch)."""
        self._conn.commit()

    # ------------------------------------------------------------------
    # Migration depuis l'ancien cache monolithique
    # ------------------------------------------------------------------

    def meta_get(self, key: str) -> Optional[str]:
        """Lit un drapeau interne."""
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def meta_set(self, key: str, value: str) -> None:
        """Écrit un drapeau internal."""
        self._conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
        self._conn.commit()

    def migrate_from_legacy_cache(self, cache_path: Path) -> int:
        """Importe l'ancien `enrichment_cache.json` dans le store (one-shot).

        Returns:
            Nombre de joueurs migrés. 0 si déjà migré ou si le fichier
            legacy n'existe pas.
        """
        if self.meta_get("legacy_migrated"):
            logger.info("Migration legacy déjà effectuée, skip")
            return 0
        if not cache_path.exists():
            self.meta_set("legacy_migrated", "no_file")
            return 0

        logger.info(f"Migration de l'ancien cache {cache_path} vers SQLite...")
        legacy = self._load_legacy_tolerant(cache_path)
        if legacy is None:
            logger.error(
                "Cache legacy illisible — migration ignorée, "
                "les joueurs seront re-fetchés à neuf"
            )
            self.meta_set("legacy_migrated", "unreadable")
            return 0

        migrated = 0
        for puuid, entry in legacy.get("ranks", {}).items():
            self.set_rank(puuid, entry)
            migrated += 1
        for puuid, masteries in legacy.get("masteries", {}).items():
            # L'ancien cache stockait des DTO complets indexés par championId
            if isinstance(masteries, dict):
                compact_list = [{"championId": int(cid), **m} for cid, m in masteries.items()]
            else:
                compact_list = masteries
            self.set_masteries(puuid, compact_list)

        self.commit()
        has_masteries = bool(legacy.get("masteries"))
        self.meta_set("legacy_migrated", "done" if has_masteries else "partial_ranks_only")
        logger.info(
            f"Migration terminée : {migrated} rangs, "
            f"{self.count_masteries()} masteries importés"
            + ("" if has_masteries else " (masteries à re-fetcher)")
        )
        logger.info(
            f"L'ancien fichier {cache_path.name} peut être supprimé "
            "(la migration est rejouable tant qu'il existe)"
        )
        return migrated

    # ------------------------------------------------------------------
    # Lecture tolérante d'un cache legacy potentiellement corrompu
    # ------------------------------------------------------------------

    @staticmethod
    def _load_legacy_tolerant(cache_path: Path) -> Optional[dict]:
        """Charge le cache legacy, avec récupération si le fichier est tronqué."""
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            logger.warning(f"Cache legacy corrompu ({e}) — récupération partielle...")
        except (OSError, UnicodeDecodeError) as e:
            logger.warning(f"Cache legacy illisible ({e})")
            return None

        recovered = EnrichmentStore._repair_truncated_prefix(cache_path)
        if recovered is not None:
            return recovered
        return EnrichmentStore._recover_ranks_only(cache_path)

    @staticmethod
    def _repair_truncated_prefix(cache_path: Path) -> Optional[dict]:
        """Répare un JSON tronqué en coupant après la dernière entrée complète.

        Scan arrière par blocs pour trouver le dernier `\\n    }` (fermeture
        d'entrée à 4 espaces = entrée joueur dans « masteries » ou « ranks »),
        puis referme les accolades restantes. Dégrade gracieusement : si la
        coupure tombe dans « ranks », le JSON réparé ne contient que les rangs.
        """
        marker = b"\n    }"
        try:
            size = cache_path.stat().st_size
            with open(cache_path, "rb") as f:
                cut = None
                pos = size
                tail = b""
                while pos > 0 and cut is None:
                    start = max(0, pos - 8 * 1024 * 1024)
                    f.seek(start)
                    chunk = f.read(pos - start)
                    hay = chunk + tail
                    idx = hay.rfind(marker)
                    if idx != -1:
                        cut = start + idx + len(marker)
                        break
                    tail = hay[: len(marker) - 1]
                    pos = start
                if cut is None:
                    return None
                f.seek(0)
                prefix = f.read(cut)
            repaired = prefix + b"\n  }\n}"
            data = json.loads(repaired.decode("utf-8"))
            if not isinstance(data, dict):
                return None
            logger.info(
                f"Réparation tronquée OK : {len(data.get('ranks', {}))} rangs, "
                f"{len(data.get('masteries', {}))} masteries récupérés"
            )
            return data
        except Exception as e:
            logger.warning(f"Réparation du préfixe impossible ({e})")
            return None

    @staticmethod
    def _recover_ranks_only(cache_path: Path) -> Optional[dict]:
        """Repli : extrait la seule section « ranks » d'un cache tronqué."""
        marker = b'\n  "masteries":'
        try:
            found = None
            offset = 0
            tail = b""
            with open(cache_path, "rb") as f:
                while True:
                    chunk = f.read(64 * 1024 * 1024)
                    if not chunk:
                        break
                    hay = tail + chunk
                    idx = hay.find(marker)
                    if idx != -1:
                        found = offset - len(tail) + idx
                        break
                    tail = hay[: len(marker) - 1]
                    offset += len(chunk)
            if found is None:
                return None
            with open(cache_path, "rb") as f:
                prefix = f.read(found)
            repaired = prefix + b'\n  "masteries": {}\n}'
            data = json.loads(repaired.decode("utf-8"))
            if not isinstance(data, dict) or "ranks" not in data:
                return None
            logger.info(f"Repli ranks-only OK : {len(data['ranks'])} rangs récupérés")
            return data
        except Exception as e:
            logger.warning(f"Récupération ranks-only impossible ({e})")
            return None
