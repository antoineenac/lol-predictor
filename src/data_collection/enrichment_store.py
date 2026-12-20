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

    def count_ranks(self) -> int:
        """Nombre de joueurs avec un rang en base."""
        return self._conn.execute("SELECT COUNT(*) FROM ranks").fetchone()[0]

    def count_masteries(self) -> int:
        """Nombre de joueurs avec des masteries en base."""
        return self._conn.execute("SELECT COUNT(*) FROM masteries").fetchone()[0]

    # ------------------------------------------------------------------
    # Écritures (incrémentales — commit explicite par batch)
    # ------------------------------------------------------------------

    def set_rank(self, puuid: str, entry: Optional[dict]) -> None:
        """Enregistre le rang soloQ d'un joueur (None = unranked, déjà fetché)."""
        self._conn.execute(
            "INSERT OR REPLACE INTO ranks (puuid, entry) VALUES (?, ?)",
            (puuid, json.dumps(entry)),
        )

    def set_masteries(self, puuid: str, masteries: list[dict]) -> None:
        """Enregistre les masteries d'un joueur (liste brute de l'API).

        Seuls les champs de MASTERY_FIELDS sont conservés, indexés par championId.
        """
        compact = {
            str(m["championId"]): {f: m.get(f) for f in MASTERY_FIELDS}
            for m in masteries
            if "championId" in m
        }
        self._conn.execute(
            "INSERT OR REPLACE INTO masteries (puuid, data) VALUES (?, ?)",
            (puuid, json.dumps(compact)),
        )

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
        with open(cache_path, "r", encoding="utf-8") as f:
            legacy = json.load(f)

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
        self.meta_set("legacy_migrated", "done")
        logger.info(
            f"Migration terminée : {migrated} rangs, "
            f"{self.count_masteries()} masteries importés"
        )
        logger.info(
            f"L'ancien fichier {cache_path.name} peut être supprimé "
            "(la migration est rejouable tant qu'il existe)"
        )
        return migrated
