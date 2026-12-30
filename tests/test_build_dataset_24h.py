"""Tests du constructeur de dataset « mode 24 h » (scan candidats + sidecar)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_dataset_24h import (
    _parse_mode_since,
    _read_game_creation_ms,
    parse_args,
    resolve_outputs,
    scan_candidates,
    select_sidecar_rows,
)


def _write_match(path: Path, game_creation_ms: int) -> None:
    """Écrit un JSON Riot minimal avec gameCreation en tête de « info »."""
    path.write_text(
        f'{{"metadata":{{"matchId":"X"}}, "info":{{"gameCreation": {game_creation_ms}, "queueId": 420}}}}',
        encoding="utf-8",
    )


def test_parse_mode_since() -> None:
    ts = _parse_mode_since("2026-12-27")
    assert ts == pytest.approx(time.mktime((2026, 12, 27, 0, 0, 0, 0, 0, -1)))


def test_read_game_creation_ms_prefix_and_fallback(tmp_path: Path) -> None:
    p = tmp_path / "M1.json"
    _write_match(p, 1766000000000)
    assert _read_game_creation_ms(p) == 1766000000000
    # gameCreation au-delà du préfixe → repli pleine lecture
    big = tmp_path / "M2.json"
    big.write_text(
        '{"metadata":{}, "info":{"pad":"'
        + "x" * 20000
        + '", "gameCreation": 1766000001000}}',
        encoding="utf-8",
    )
    assert _read_game_creation_ms(big) == 1766000001000
    assert _read_game_creation_ms(tmp_path / "absent.json") is None


def test_scan_candidates_era_age_and_cache(tmp_path: Path) -> None:
    matches = tmp_path / "matches"
    matches.mkdir()
    now = time.time()
    mode_since = now - 3 * 86400  # ère mode 24h : il y a 3 jours
    cache = tmp_path / "cache.tsv"

    # Match frais collecté dans l'ère → candidat
    fresh = matches / "FRESH.json"
    _write_match(fresh, int((now - 3600) * 1000))  # joué il y a 1 h
    os.utime(fresh, (now - 1800, now - 1800))  # collecté il y a 30 min → âge 0,5 h

    # Match de l'ère mais collecté trop tard (âge 30 h > 26 h) → exclu
    stale = matches / "STALE.json"
    _write_match(stale, int((now - 30 * 3600) * 1000))
    os.utime(stale, (now - 60, now - 60))  # collecté il y a 1 min → âge ~30 h

    # Match hors ère (collecté avant mode_since) → exclu même si frais
    old = matches / "OLD.json"
    _write_match(old, int((now - 3600) * 1000))
    os.utime(old, (mode_since - 3600, mode_since - 3600))

    cands = scan_candidates(matches, mode_since, 26.0, cache)
    assert set(cands) == {"FRESH"}
    assert cache.exists()

    # 2e passage : cache incrémental — aucun fichier re-parsé, mêmes candidats
    cands2 = scan_candidates(matches, mode_since, 26.0, cache)
    assert cands2 == cands

    # Nouveau fichier frais ajouté → détecté au 3e passage
    new = matches / "NEW.json"
    _write_match(new, int((now - 600) * 1000))
    os.utime(new, (now, now))
    cands3 = scan_candidates(matches, mode_since, 26.0, cache)
    assert set(cands3) == {"FRESH", "NEW"}


def _synthetic_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": ["M1", "M2", "M3", "M4", "M5"],
            "queue_id": [420, 420, 440, 420, 420],
            "game_creation_timestamp": [5000, 1000, 3000, 4000, 2000],
            "blue_roles_filled": [5, 5, 5, 4, 5],
            "red_roles_filled": [5, 5, 5, 5, 5],
        }
    )


def test_select_sidecar_rows_filters_and_order() -> None:
    df = _synthetic_dataset()
    # M3 : queue 440 → exclu ; M4 : rôles incomplets → exclu
    complete_contexts = {"M1", "M2", "M3", "M4", "M5"}
    candidates = {"M1", "M2", "M4", "M5"}  # M3 pas candidat de toute façon
    out = select_sidecar_rows(df, candidates, complete_contexts)
    # Restent M1, M2, M5 (M4 exclu rôles, M3 exclu queue) — triés temporellement
    assert out["match_id"].tolist() == ["M2", "M5", "M1"]


def test_select_sidecar_rows_context_filter() -> None:
    df = _synthetic_dataset()
    # M2 n'a pas ses 10 contextes → exclu même s'il est candidat
    complete_contexts = {"M1", "M3", "M4", "M5"}
    candidates = {"M1", "M2", "M5"}
    out = select_sidecar_rows(df, candidates, complete_contexts)
    assert out["match_id"].tolist() == ["M5", "M1"]


def _ns(**kw: object) -> argparse.Namespace:
    base = {"suffix": None, "output_name": None, "strict_snapshots": False}
    base.update(kw)
    return argparse.Namespace(**base)


def test_resolve_outputs_grace_defaults() -> None:
    suffix, name, grace = resolve_outputs(_ns(), "20261229")
    assert suffix == "_24h"
    assert name == "jev_dataset_24h_20261229.jsonl"
    assert grace == 24.0


def test_resolve_outputs_strict_defaults() -> None:
    suffix, name, grace = resolve_outputs(_ns(strict_snapshots=True), "20261229")
    assert suffix == "_24h_strict"
    assert name == "jev_dataset_24h_strict_20261229.jsonl"
    assert grace is None


def test_resolve_outputs_explicit_overrides() -> None:
    suffix, name, grace = resolve_outputs(
        _ns(suffix="_x", output_name="out.jsonl", strict_snapshots=True), "20261229"
    )
    assert suffix == "_x"
    assert name == "out.jsonl"
    assert grace is None


def test_parse_args_strict_and_sidecar(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv", ["prog", "--strict-snapshots", "--sidecar-path", "s.txt"]
    )
    args = parse_args()
    assert args.strict_snapshots is True
    assert str(args.sidecar_path) == "s.txt"
    assert args.suffix is None  # résolu ensuite selon la variante (resolve_outputs)
