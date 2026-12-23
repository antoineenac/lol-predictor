"""Tests du driver de pipeline mensuel de dumps (dump_pipeline.py)."""

from __future__ import annotations

import json
from pathlib import Path

from src.data_collection.dump_pipeline import month_fully_filtered, month_sequence


class TestMonthSequence:
    def test_descendant_depuis_mois_recent(self):
        assert month_sequence("2026-10", 3) == ["2026-10", "2026-09", "2026-08"]

    def test_changement_annee(self):
        assert month_sequence("2025-01", 3) == ["2025-01", "2024-12", "2024-11"]

    def test_borne_inferieure_connaissance(self):
        # 2024-04 est le plus ancien mois disponible ; on ne doit pas
        # remonter avant (mois absents de KNOWN_DUMPS ignorés)
        seq = month_sequence("2024-04", 10)
        assert seq == ["2024-04"]

    def test_max_months_respecte(self):
        assert len(month_sequence("2026-10", 2)) == 2


class TestMonthFullyFiltered:
    def _make_month_dir(self, root: Path, month: str, with_zst: bool = True) -> Path:
        month_dir = root / month / "reddit" / "comments"
        month_dir.mkdir(parents=True)
        if with_zst:
            (month_dir / f"RC_{month}.zst").write_bytes(b"fake")
        return root / month

    def test_dossier_absent(self, tmp_path):
        assert month_fully_filtered("2026-10", dump_dir=tmp_path) is False

    def test_sans_zst(self, tmp_path):
        self._make_month_dir(tmp_path, "2026-10", with_zst=False)
        assert month_fully_filtered("2026-10", dump_dir=tmp_path) is False

    def test_zst_sans_checkpoint(self, tmp_path):
        self._make_month_dir(tmp_path, "2026-10")
        assert month_fully_filtered("2026-10", dump_dir=tmp_path) is False

    def test_checkpoint_pas_done(self, tmp_path):
        month_dir = self._make_month_dir(tmp_path, "2026-10")
        zst = month_dir / "reddit" / "comments" / "RC_2026-10.zst"
        Path(str(zst) + ".filter_checkpoint.json").write_text(
            json.dumps({"done": False, "lines_processed": 100}), encoding="utf-8"
        )
        assert month_fully_filtered("2026-10", dump_dir=tmp_path) is False

    def test_checkpoint_done(self, tmp_path):
        month_dir = self._make_month_dir(tmp_path, "2026-10")
        zst = month_dir / "reddit" / "comments" / "RC_2026-10.zst"
        Path(str(zst) + ".filter_checkpoint.json").write_text(
            json.dumps({"done": True, "lines_processed": 1000}), encoding="utf-8"
        )
        assert month_fully_filtered("2026-10", dump_dir=tmp_path) is True
