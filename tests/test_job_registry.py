"""Tests unitaires du registre de jobs (src/utils/job_registry.py)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.utils.job_registry import JobHandle, load_jobs, prune_registry, track_job


def test_track_job_done(tmp_path: Path) -> None:
    """Un job qui termine normalement est marqué « done » avec progress 1.0."""
    with track_job("mon.module", "Objectif de test", registry_dir=tmp_path) as job:
        job.set_progress(0.5, "étape 2/4")
        job_id = job.job_id

    data = json.loads((tmp_path / f"{job_id}.json").read_text(encoding="utf-8"))
    assert data["status"] == "done"
    assert data["progress"] == 1.0
    assert data["script"] == "mon.module"
    assert data["objective"] == "Objectif de test"
    assert data["launched_by"] == "manuel"


def test_track_job_failed_on_exception(tmp_path: Path) -> None:
    """Une exception dans le bloc marque le job « failed » avec le message d'erreur."""
    with pytest.raises(ValueError):
        with track_job("mon.module", "Objectif", registry_dir=tmp_path) as job:
            job_id = job.job_id
            raise ValueError("boom")

    data = json.loads((tmp_path / f"{job_id}.json").read_text(encoding="utf-8"))
    assert data["status"] == "failed"
    assert "boom" in data["message"]


def test_track_job_keyboard_interrupt(tmp_path: Path) -> None:
    """Un KeyboardInterrupt marque le job « failed » (interrompu)."""
    with pytest.raises(KeyboardInterrupt):
        with track_job("mon.module", "Objectif", registry_dir=tmp_path) as job:
            job_id = job.job_id
            raise KeyboardInterrupt

    data = json.loads((tmp_path / f"{job_id}.json").read_text(encoding="utf-8"))
    assert data["status"] == "failed"
    assert "Interrompu" in data["message"]


def test_set_progress_clamped(tmp_path: Path) -> None:
    """La progression est bornée entre 0 et 1."""
    job = JobHandle("mon.module", "Objectif", registry_dir=tmp_path)
    job.start()
    try:
        job.set_progress(1.5)
        assert job.data["progress"] == 1.0
        job.set_progress(-0.2)
        assert job.data["progress"] == 0.0
    finally:
        job.finish("done")


def test_no_tmp_file_left(tmp_path: Path) -> None:
    """L'écriture atomique ne laisse pas de fichier .tmp derrière elle."""
    with track_job("mon.module", "Objectif", registry_dir=tmp_path):
        pass
    assert list(tmp_path.glob("*.tmp")) == []


def test_load_jobs_detects_stale(tmp_path: Path) -> None:
    """Un job « running » sans heartbeat depuis trop longtemps est « stale »."""
    old = (datetime.now(timezone.utc) - timedelta(seconds=3600)).isoformat()
    stale_job = {
        "job_id": "vieux-job",
        "script": "mon.module",
        "status": "running",
        "started_at": old,
        "updated_at": old,
    }
    (tmp_path / "vieux-job.json").write_text(json.dumps(stale_job), encoding="utf-8")

    fresh_job = {
        "job_id": "job-frais",
        "script": "mon.module",
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    (tmp_path / "job-frais.json").write_text(json.dumps(fresh_job), encoding="utf-8")

    jobs = {j["job_id"]: j for j in load_jobs(registry_dir=tmp_path)}
    assert jobs["vieux-job"]["effective_status"] == "stale"
    assert jobs["job-frais"]["effective_status"] == "running"


def test_load_jobs_ignores_corrupt_files(tmp_path: Path) -> None:
    """Un fichier JSON corrompu est ignoré sans faire planter la lecture."""
    (tmp_path / "corrompu.json").write_text("{ pas du json", encoding="utf-8")
    assert load_jobs(registry_dir=tmp_path) == []


def test_load_jobs_empty_dir(tmp_path: Path) -> None:
    """Un registre inexistant retourne une liste vide."""
    assert load_jobs(registry_dir=tmp_path / "inexistant") == []


def test_prune_registry(tmp_path: Path) -> None:
    """Les jobs terminés trop vieux sont purgés, les récents conservés."""
    old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    old_job = {"job_id": "vieux", "status": "done", "updated_at": old}
    (tmp_path / "vieux.json").write_text(json.dumps(old_job), encoding="utf-8")

    recent_job = {
        "job_id": "recent",
        "status": "done",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    (tmp_path / "recent.json").write_text(json.dumps(recent_job), encoding="utf-8")

    running_job = {"job_id": "en-cours", "status": "running", "updated_at": old}
    (tmp_path / "en-cours.json").write_text(json.dumps(running_job), encoding="utf-8")

    prune_registry(tmp_path, max_age_days=7)

    remaining = {p.stem for p in tmp_path.glob("*.json")}
    assert remaining == {"recent", "en-cours"}


def test_heartbeat_updates_timestamp(tmp_path: Path) -> None:
    """Le heartbeat rafraîchit updated_at pendant que le job tourne."""
    job = JobHandle("mon.module", "Objectif", registry_dir=tmp_path)
    job.start()
    try:
        first = job.data["updated_at"]
        time.sleep(0.1)
        job._write()
        assert job.data["updated_at"] >= first
        assert (tmp_path / f"{job.job_id}.json").exists()
    finally:
        job.finish("done")


def test_write_retry_sur_acces_refuse(tmp_path: Path, monkeypatch) -> None:
    """Régression WinError 5 : os.replace qui échoue est réessayé, sans crash."""
    import os

    from src.utils import job_registry

    job = JobHandle("mon.module", "Objectif", registry_dir=tmp_path)
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(5, "Accès refusé")
        return real_replace(src, dst)

    monkeypatch.setattr(job_registry.os, "replace", flaky_replace)
    job.set_progress(0.5, "test retry")  # ne doit pas lever
    assert calls["n"] == 3
    data = json.loads((tmp_path / f"{job.job_id}.json").read_text(encoding="utf-8"))
    assert data["progress"] == 0.5


def test_write_degrade_en_warning_si_toujours_refuse(tmp_path: Path, monkeypatch) -> None:
    """Si le rename échoue toujours, on dégrade en warning au lieu de tuer le job."""
    from src.utils import job_registry

    job = JobHandle("mon.module", "Objectif", registry_dir=tmp_path)

    def always_fail(src, dst):
        raise PermissionError(5, "Accès refusé")

    monkeypatch.setattr(job_registry.os, "replace", always_fail)
    job.set_progress(0.3, "test soft-fail")  # ne doit PAS lever
    job.set_message("encore un")  # ne doit PAS lever


def test_set_progress_concurrent_threads(tmp_path: Path) -> None:
    """Des set_progress concurrents (14 tâches région + heartbeat) ne cassent pas."""
    import threading

    job = JobHandle("mon.module", "Objectif", registry_dir=tmp_path)
    job.start()
    errors = []

    def hammer(n: int) -> None:
        try:
            for i in range(30):
                job.set_progress(i / 30.0, f"thread {n} step {i}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(n,)) for n in range(8)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        job.finish("done")
    assert errors == []
    data = json.loads((tmp_path / f"{job.job_id}.json").read_text(encoding="utf-8"))
    assert data["status"] == "done"
