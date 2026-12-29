"""Registre de jobs partagé entre scripts, agents et dashboard.

Tout script long (collecte, pipeline, fine-tuning…) déclare son activité dans
``runs/<job_id>.json`` pour apparaître dans la page « Scripts » du dashboard.
Les agents qui lancent des scripts utilisent le context manager
:func:`track_job` ; le schéma JSON est documenté ici pour permettre une
écriture manuelle si besoin.

Schéma d'un job :
    job_id, script, objective, status (queued|running|done|failed),
    progress (0..1 ou null), message, launched_by, host, pid,
    started_at, updated_at (ISO 8601 UTC).

Un job « running » sans heartbeat depuis STALE_AFTER_SECONDS est considéré
« stale » par :func:`load_jobs` (agent crashé, machine éteinte…).
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_DIR = PROJECT_ROOT / "runs"

#: Intervalle de heartbeat (secondes) pendant qu'un job tourne.
HEARTBEAT_SECONDS = 10
#: Au-delà de ce délai sans mise à jour, un job actif est marqué « stale ».
STALE_AFTER_SECONDS = 120
#: Les jobs terminés plus vieux que ceci sont purgés au démarrage d'un job.
PRUNE_AFTER_DAYS = 7

ACTIVE_STATUSES = ("queued", "running")
VALID_STATUSES = ("queued", "running", "done", "failed")


def _now_iso() -> str:
    """Horodatage ISO 8601 UTC courant."""
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(value: str) -> datetime | None:
    """Parse un horodatage ISO, retourne None si invalide."""
    try:
        return datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None


class JobHandle:
    """Un job déclaré dans le registre, avec écriture atomique et heartbeat.

    Attributes:
        job_id: Identifiant unique du job (aussi le nom du fichier JSON).
        path: Chemin du fichier de registre du job.
    """

    def __init__(
        self,
        script: str,
        objective: str,
        launched_by: str = "manuel",
        registry_dir: Path | None = None,
        job_id: str | None = None,
    ) -> None:
        """Initialise le handle (ne écrit rien avant :meth:`start`).

        Args:
            script: Nom du script/module (ex. "data_collection.collect_matches").
            objective: Objectif du job en une phrase, affiché dans le dashboard.
            launched_by: Qui lance le job ("manuel", "agent:<session>", "cron"…).
            registry_dir: Dossier du registre (défaut : <projet>/runs).
            job_id: Identifiant imposé (défaut : généré).
        """
        self.registry_dir = Path(registry_dir) if registry_dir else DEFAULT_REGISTRY_DIR
        slug = script.replace(".", "-").replace("/", "-")[:40]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.job_id = job_id or f"{slug}-{stamp}-{uuid.uuid4().hex[:6]}"
        self.path = self.registry_dir / f"{self.job_id}.json"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.data: dict = {
            "job_id": self.job_id,
            "script": script,
            "objective": objective,
            "status": "queued",
            "progress": None,
            "message": "",
            "launched_by": launched_by,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started_at": _now_iso(),
            "updated_at": _now_iso(),
        }

    def _write(self) -> None:
        """Écrit le JSON de façon atomique (verrou + tmp + rename)."""
        with self._lock:
            self._write_locked()

    def _write_locked(self) -> None:
        """Écriture atomique avec retry — le verrou DOIT être tenu.

        Sur Windows, ``os.replace`` échoue avec WinError 5 (Accès refusé)
        si le fichier cible est ouvert par un autre processus (lecteur
        dashboard, antivirus, lecture concurrente). Au lieu de faire
        échouer le job, on réessaie avec backoff puis on dégrade en
        warning : un heartbeat manqué n'est pas grave, un job tué si.
        """
        self.data["updated_at"] = _now_iso()
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        payload = json.dumps(self.data, ensure_ascii=False, indent=2)
        for attempt in range(5):
            try:
                tmp.write_text(payload, encoding="utf-8")
                os.replace(tmp, self.path)
                return
            except OSError as exc:
                if attempt == 4:
                    logger.warning(
                        f"Écriture registre impossible pour {self.path.name} "
                        f"après 5 essais ({exc}) — mise à jour ignorée"
                    )
                    return
                time.sleep(0.05 * (2**attempt))

    def set_progress(self, progress: float, message: str = "") -> None:
        """Met à jour la progression (0..1) et/ou le message du job.

        Args:
            progress: Progression entre 0 et 1.
            message: Message d'état courant (ex. "match 840/2000").
        """
        with self._lock:
            self.data["progress"] = max(0.0, min(1.0, float(progress)))
            if message:
                self.data["message"] = message
            self._write_locked()

    def set_message(self, message: str) -> None:
        """Met à jour uniquement le message d'état."""
        with self._lock:
            self.data["message"] = message
            self._write_locked()

    def _heartbeat_loop(self) -> None:
        """Boucle de heartbeat : rafraîchit updated_at tant que le job tourne."""
        while not self._stop.wait(HEARTBEAT_SECONDS):
            self._write()

    def start(self) -> None:
        """Passe le job en « running » et lance le heartbeat."""
        self.data["status"] = "running"
        self._write()
        self._thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._thread.start()

    def finish(self, status: str, message: str = "") -> None:
        """Termine le job (done|failed) et arrête le heartbeat.

        Args:
            status: Statut final ("done" ou "failed").
            message: Message de fin optionnel (ex. traceback court).

        Idempotent (revue JEV 29/12) : un job déjà finalisé (done|failed)
        n'est PAS écrasé par un finish ultérieur — le premier statut final
        gagne. Permet une finalisation explicite dans le ``with`` (ex. échec
        métier détecté) sans que le ``else: finish("done")`` du context
        manager ne l'écrase.
        """
        if status not in ("done", "failed"):
            raise ValueError(f"Statut final invalide : {status}")
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        with self._lock:
            if self.data["status"] in ("done", "failed"):
                return  # déjà finalisé : le premier statut final gagne
            self.data["status"] = status
            self.data["progress"] = 1.0 if status == "done" else self.data["progress"]
            if message:
                self.data["message"] = message
            self._write_locked()


@contextmanager
def track_job(
    script: str,
    objective: str,
    launched_by: str | None = None,
    registry_dir: Path | None = None,
) -> Iterator[JobHandle]:
    """Context manager qui déclare un job dans le registre.

    Args:
        script: Nom du script/module.
        objective: Objectif du job en une phrase.
        launched_by: Qui lance le job (défaut : variable d'environnement
            JOB_LAUNCHED_BY, sinon "manuel").
        registry_dir: Dossier du registre (défaut : <projet>/runs).

    Yields:
        JobHandle pour mettre à jour progression et messages.

    Example:
        >>> with track_job("mon.module", "Faire quelque chose de long") as job:
        ...     job.set_progress(0.5, "étape 2/4")
    """
    launched_by = launched_by or os.environ.get("JOB_LAUNCHED_BY") or "manuel"
    job = JobHandle(script, objective, launched_by=launched_by, registry_dir=registry_dir)
    prune_registry(job.registry_dir)
    job.start()
    try:
        yield job
    except KeyboardInterrupt:
        job.finish("failed", message="Interrompu par l'utilisateur (KeyboardInterrupt)")
        raise
    except SystemExit as exc:
        # SystemExit hérite de BaseException (PAS d'Exception) : sans ce bloc,
        # un sys.exit() dans le with laisse le job « running » pour toujours
        # (défaut reproduit par la revue JEV 29/12). Code 0/None → done,
        # code non nul → failed. L'exception est re-levée (code de sortie
        # du process préservé).
        code = exc.code
        if code is None or code == 0:
            job.finish("done", message=f"Terminé par SystemExit({code!r})")
        else:
            job.finish("failed", message=f"Échec par SystemExit({code!r})")
        raise
    except Exception as exc:
        job.finish("failed", message=f"{type(exc).__name__}: {exc}")
        raise
    else:
        # Limite documentée : le context manager ne voit PAS la valeur de
        # retour du with. Les appelants doivent finaliser explicitement
        # (job.finish("failed", ...)) en cas d'échec métier détecté sans
        # exception, et sortir du with avant de faire leur sys.exit/return.
        job.finish("done")


def load_jobs(
    registry_dir: Path | None = None,
    stale_after_seconds: int = STALE_AFTER_SECONDS,
) -> list[dict]:
    """Lit tous les jobs du registre et calcule leur statut effectif.

    Args:
        registry_dir: Dossier du registre (défaut : <projet>/runs).
        stale_after_seconds: Délai sans heartbeat avant de marquer « stale ».

    Returns:
        Liste de dicts de jobs (champ "effective_status" ajouté), triés par
        started_at décroissant. Les fichiers illisibles sont ignorés.
    """
    registry_dir = Path(registry_dir) if registry_dir else DEFAULT_REGISTRY_DIR
    if not registry_dir.exists():
        return []

    now = datetime.now(timezone.utc)
    jobs = []
    for path in sorted(registry_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        updated = _parse_iso(data.get("updated_at", ""))
        effective = data.get("status", "unknown")
        if effective in ACTIVE_STATUSES and updated is not None:
            if (now - updated) > timedelta(seconds=stale_after_seconds):
                effective = "stale"
        data["effective_status"] = effective
        jobs.append(data)

    jobs.sort(key=lambda j: j.get("started_at", ""), reverse=True)
    return jobs


def prune_registry(registry_dir: Path, max_age_days: int = PRUNE_AFTER_DAYS) -> None:
    """Supprime les vieux fichiers de jobs terminés (done/failed/stale).

    Args:
        registry_dir: Dossier du registre.
        max_age_days: Âge maximal de conservation.
    """
    if not registry_dir.exists():
        return
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    for path in registry_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            updated = _parse_iso(data.get("updated_at", ""))
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("status") in ("done", "failed") and updated and updated < cutoff:
            path.unlink(missing_ok=True)
