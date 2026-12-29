"""Non-régression : intégrité des rôles dans le dataset JEV (bug « nan » / missingness).

Audit de la session JEV (28/12) sur le figé 2026-12-27 : 715 prompts contenaient
un « nan » minuscule (champion d'un rôle incomplet) et SURTOUT la missingness
prédisait le label à ~97 % — les matchs concernés sont des AFK/remakes (Riot
laisse teamPosition vide / individualPosition "Invalid" pour le joueur AFK,
ex. partie de 135 s) et le côté incomplet perd quasi toujours.

Trois couches de protection verrouillées ici :
1. ``load_matches`` ignore les positions Riot invalides (plus de colonnes
   junk ``{side}__champion_*``) ;
2. le builder filtre les matchs à rôles incomplets (défaut activé) ;
3. l'encodeur exclut les features de missingness/junk de numeric_features et
   saute les exemples contaminés (« nan » dans le prompt, features non finies).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_jev_dataset import (
    build_jev_dataset,
    filter_complete_roles,
    restrict_to_match_ids_file,
)
from src.feature_engineering.champion_features import (
    _participant_role_key,
    load_matches,
)
from src.feature_engineering.encoder import (
    export_jev_dataset,
    is_exportable_numeric_key,
)

ROLES = ("top", "jungle", "middle", "bottom", "utility")
ROLE_ID_COLS = [f"{s}_{r}_champion_id" for s in ("blue", "red") for r in ROLES]


def _make_raw_match(match_id: str, invalid_player: bool = False) -> dict:
    """Match brut factice ; si invalid_player, le bottom rouge est AFK
    (teamPosition "" / individualPosition "Invalid", comme les remakes Riot)."""
    participants = []
    for team_id in (100, 200):
        for i, role in enumerate(("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")):
            tp, ip = role, role
            if invalid_player and team_id == 200 and role == "BOTTOM":
                tp, ip = "", "Invalid"
            participants.append(
                {
                    "teamId": team_id,
                    "teamPosition": tp,
                    "individualPosition": ip,
                    "championId": 100 + i,
                    "championName": f"Champ{team_id}{i}",
                    "puuid": f"puuid-{team_id}-{i}",
                }
            )
    return {
        "metadata": {"matchId": match_id},
        "info": {
            "gameCreation": 1700000000000,
            "gameVersion": "14.1.1",
            "queueId": 420,
            "teams": [{"win": True}, {"win": False}],
            "participants": participants,
        },
    }


# ---------------------------------------------------------------------------
# 1. Mapping des positions Riot
# ---------------------------------------------------------------------------


def test_role_key_positions_valides() -> None:
    assert _participant_role_key({"teamPosition": "TOP"}) == "top"
    assert _participant_role_key({"teamPosition": "Utility"}) == "utility"
    assert _participant_role_key({"teamPosition": "MIDDLE", "individualPosition": "TOP"}) == "middle"


def test_role_key_positions_invalides() -> None:
    # AFK/remake : les deux champs invalides → None (slot laissé NaN)
    assert _participant_role_key({"teamPosition": "", "individualPosition": "Invalid"}) is None
    assert _participant_role_key({"teamPosition": ""}) is None
    assert _participant_role_key({}) is None
    assert _participant_role_key({"teamPosition": None, "individualPosition": None}) is None


def test_role_key_repli_individual_position() -> None:
    # teamPosition absent/vide mais individualPosition valide → rôle récupéré
    assert _participant_role_key({"individualPosition": "BOTTOM"}) == "bottom"
    assert _participant_role_key({"teamPosition": "", "individualPosition": "JUNGLE"}) == "jungle"


# ---------------------------------------------------------------------------
# 2. load_matches : pas de colonnes junk, slot NaN pour les AFK
# ---------------------------------------------------------------------------


def test_load_matches_ignore_positions_invalides(tmp_path: Path) -> None:
    (tmp_path / "M1.json").write_text(json.dumps(_make_raw_match("M1")), encoding="utf-8")
    (tmp_path / "M2.json").write_text(
        json.dumps(_make_raw_match("M2", invalid_player=True)), encoding="utf-8"
    )

    df = load_matches(tmp_path)

    assert len(df) == 2
    # Plus AUCUNE colonne junk à double underscore (artefact de rôle vide)
    assert not [c for c in df.columns if "__" in c]

    row_ok = df[df["match_id"] == "M1"].iloc[0]
    assert bool(row_ok[ROLE_ID_COLS].notna().all())

    row_afk = df[df["match_id"] == "M2"].iloc[0]
    # Le slot du joueur AFK reste NaN (→ match filtré en aval), les autres remplis
    assert pd.isna(row_afk["red_bottom_champion_id"])
    assert pd.isna(row_afk["red_bottom_champion_name"])
    assert pd.notna(row_afk["red_top_champion_id"])
    assert pd.notna(row_afk["blue_utility_champion_id"])


# ---------------------------------------------------------------------------
# 3. Filtre builder « rôles complets »
# ---------------------------------------------------------------------------


def _row(match_id: str, incomplete: bool = False) -> dict:
    row = {"match_id": match_id, "blue_roles_filled": 5, "red_roles_filled": 5}
    for side in ("blue", "red"):
        for role in ROLES:
            row[f"{side}_{role}_champion_name"] = "Ahri"
    if incomplete:
        row["red_roles_filled"] = 4
        row["red_bottom_champion_name"] = None
    return row


def test_filter_complete_roles() -> None:
    df = pd.DataFrame([_row("ok"), _row("afk", incomplete=True), _row("ok2")])
    out = filter_complete_roles(df)
    assert out["match_id"].tolist() == ["ok", "ok2"]


def test_filter_complete_roles_repli_champion_name() -> None:
    # Sans colonnes roles_filled (ex. parquet ancien) : repli sur *_champion_name
    df = pd.DataFrame([_row("ok"), _row("afk", incomplete=True)]).drop(
        columns=["blue_roles_filled", "red_roles_filled"]
    )
    out = filter_complete_roles(df)
    assert out["match_id"].tolist() == ["ok"]


def test_defaut_filtre_roles_complets_active() -> None:
    sig = inspect.signature(build_jev_dataset)
    assert sig.parameters["require_complete_roles"].default is True


# ---------------------------------------------------------------------------
# 4. Encodeur : clés exclues de numeric_features
# ---------------------------------------------------------------------------


def test_is_exportable_numeric_key() -> None:
    # Features de missingness + colonnes junk + techniques : EXCLUES
    for key in (
        "blue_roles_filled",
        "red_roles_filled",
        "blue_unique_champions",
        "red_unique_champions",
        "diff_roles_filled",
        "diff_unique_champions",
        "blue__champion_id",
        "red__champion_id",
        "diff__champion_id",
        "blue_top_champion_name",
        "match_id",
        "blue_win",
        "game_creation_timestamp",
    ):
        assert not is_exportable_numeric_key(key), key
    # Features légitimes pré-match : CONSERVÉES
    for key in (
        "queue_id",
        "blue_top_champion_id",
        "diff_rank_score_mean",
        "blue_pre_match_coverage",
        "blue_unranked_count",
        "blue_no_history_count",
        "blue_top_matchup_winrate",
    ):
        assert is_exportable_numeric_key(key), key


# ---------------------------------------------------------------------------
# 5. Export : exemples contaminés sautés, features propres
# ---------------------------------------------------------------------------


def _clean_row(match_id: str) -> dict:
    row = {
        "match_id": match_id,
        "blue_win": 1,
        "game_creation_timestamp": 1700000000000,
        "queue_id": 420,
        "patch_version": "14.1",
        "diff_rank_score_mean": 0.5,
        # pièges : doivent être exclus de numeric_features
        "blue_roles_filled": 5,
        "diff_roles_filled": 0,
        "blue__champion_id": 112.0,
    }
    for side in ("blue", "red"):
        for role in ROLES:
            row[f"{side}_{role}_champion_id"] = 1
            row[f"{side}_{role}_champion_name"] = "Ahri"
    return row


def test_export_saute_exemples_contamines(tmp_path: Path) -> None:
    clean = _clean_row("M1")
    nan_prompt = _clean_row("M2")
    nan_prompt["blue_utility_champion_name"] = float("nan")  # rôle incomplet
    nonfinite = _clean_row("M3")
    nonfinite["diff_rank_score_mean"] = float("nan")

    out = tmp_path / "out.jsonl"
    n = export_jev_dataset(pd.DataFrame([clean, nan_prompt, nonfinite]), out)

    assert n == 1  # les 2 contaminés sont sautés
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    example = json.loads(lines[0])
    assert example["input"].find("Ahri") != -1
    import re

    assert not re.search(r"\bnan\b", example["input"], re.IGNORECASE)
    nf = example["numeric_features"]
    assert "blue_roles_filled" not in nf
    assert "diff_roles_filled" not in nf
    assert "blue__champion_id" not in nf
    assert "diff_rank_score_mean" in nf
    assert all(v == v for v in nf.values())  # aucun NaN


# ---------------------------------------------------------------------------
# 6. Variantes appariées : sidecar match_ids + restriction de population
# ---------------------------------------------------------------------------


def test_sidecar_aligne_meme_si_exemples_sautes(tmp_path: Path) -> None:
    """Reproduction du défaut relevé en review JEV : avec des exemples contaminés
    sautés par l'export, le sidecar doit rester aligné ligne-à-ligne avec le JSONL
    (écrit dans la même boucle, pas depuis le DataFrame complet)."""
    clean = _clean_row("M1")
    nan_prompt = _clean_row("M2")
    nan_prompt["blue_utility_champion_name"] = float("nan")
    nonfinite = _clean_row("M3")
    nonfinite["diff_rank_score_mean"] = float("nan")

    out = tmp_path / "out.jsonl"
    sidecar = tmp_path / "out.match_ids.txt"
    n = export_jev_dataset(
        pd.DataFrame([clean, nan_prompt, nonfinite]),
        out,
        match_ids_sidecar_path=sidecar,
    )

    assert n == 1  # 2 contaminés sautés
    jsonl_lines = out.read_text(encoding="utf-8").strip().splitlines()
    sidecar_lines = sidecar.read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 1
    assert sidecar_lines == ["M1"]  # aligné : 1 ligne, le bon match_id
    assert json.loads(jsonl_lines[0])["numeric_features"]  # exemple bien formé


def test_sidecar_sans_match_id_echoue(tmp_path: Path) -> None:
    """Sidecar demandé mais match_id absent → ValueError (pas de sidecar
    silencieusement désaligné)."""
    row = _clean_row("M1")
    del row["match_id"]
    with pytest.raises(ValueError, match="match_id"):
        export_jev_dataset(
            pd.DataFrame([row]),
            tmp_path / "out.jsonl",
            match_ids_sidecar_path=tmp_path / "out.match_ids.txt",
        )


def test_restrict_to_match_ids_file(tmp_path: Path) -> None:
    ids_file = tmp_path / "ref.match_ids.txt"
    ids_file.write_text("A_1\nC_3\n", encoding="utf-8")
    df = pd.DataFrame({"match_id": ["A_1", "B_2", "C_3"], "x": [1, 2, 3]})
    out = restrict_to_match_ids_file(df, ids_file)
    assert out["match_id"].tolist() == ["A_1", "C_3"]
    assert out["x"].tolist() == [1, 3]


def test_restrict_population_different_est_fatale(tmp_path: Path) -> None:
    """Défaut review JEV : des ids manquants ne doivent plus être un simple
    warning — une variante non appariée doit avorter (ValueError)."""
    ids_file = tmp_path / "ref.match_ids.txt"
    ids_file.write_text("A_1\nZ_9\n", encoding="utf-8")  # Z_9 absent du dataset
    df = pd.DataFrame({"match_id": ["A_1", "B_2"]})
    with pytest.raises(ValueError, match="NON appariée"):
        restrict_to_match_ids_file(df, ids_file)


def test_defauts_variantes_appairées() -> None:
    sig = inspect.signature(build_jev_dataset)
    # Pas de restriction ni de suffixe par défaut (comportement inchangé)
    assert sig.parameters["parquet_suffix"].default == ""
    assert sig.parameters["restrict_to_match_ids"].default is None


def test_variante_fraiche_lit_le_parquet_full(tmp_path: Path, monkeypatch) -> None:
    """Régression : une variante fraîche (--parquet-suffix, aucun parquet au
    départ) doit lire le match_features_full CRÉÉ par le pipeline, pas le repli
    match_dataset (sans *_champion_name → prompts « Inconnu »). Le repli était
    résolu AVANT le pipeline : bug évité de justesse sur le build strict."""
    import scripts.build_jev_dataset as builder

    processed = tmp_path / "processed"
    processed.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    captured = {}

    def fake_run_pipeline(raw_dir, output_dir, **kwargs):
        captured["raw_dir"] = raw_dir
        suffix = kwargs.get("output_suffix", "")
        row = {
            "match_id": "M1",
            "queue_id": 420,
            "blue_win": 1,
            "game_creation_timestamp": 1700000000000,
            "patch_version": "14.1",
            "blue_roles_filled": 5,
            "red_roles_filled": 5,
        }
        for side in ("blue", "red"):
            for role in ROLES:
                row[f"{side}_{role}_champion_id"] = 1
                row[f"{side}_{role}_champion_name"] = "Ahri"
        full = pd.DataFrame([row])
        full.to_parquet(output_dir / f"match_features_full{suffix}.parquet", index=False)
        ml = full.drop(columns=[c for c in full.columns if c.endswith("_name")])
        ml.to_parquet(output_dir / f"match_dataset{suffix}.parquet", index=False)
        return full

    def fake_load_contexts(_dir):
        return pd.DataFrame(
            {"match_id": ["M1"] * 10, "puuid": [f"p{i}" for i in range(10)]}
        )

    monkeypatch.setattr(builder, "DATA_PROCESSED", processed)
    monkeypatch.setattr(builder, "DATA_RAW", raw)
    monkeypatch.setattr(builder, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(builder, "load_player_contexts", fake_load_contexts)

    out = builder.build_jev_dataset(
        skip_pipeline=False,
        output_name="variant.jsonl",
        parquet_suffix="_strict",
        raw_dir=raw,  # inputs figés : propagés au pipeline et au chargeur de contextes
    )

    assert captured["raw_dir"] == raw  # raw_dir bien transmis à run_pipeline
    line = out.read_text(encoding="utf-8").strip().splitlines()[0]
    example = json.loads(line)
    assert "Inconnu" not in example["input"]  # vrais noms de champions lus
    assert "Ahri" in example["input"]
    sidecar = out.with_suffix(".match_ids.txt")
    assert sidecar.read_text(encoding="utf-8").strip() == "M1"


def test_restrict_ids_dupliques_reference_fatal(tmp_path: Path) -> None:
    """Review JEV : des IDs dupliqués dans le fichier de référence doivent
    échouer (le set() dédoublonnerait silencieusement)."""
    ids_file = tmp_path / "ref.match_ids.txt"
    ids_file.write_text("A_1\nA_1\nB_2\n", encoding="utf-8")
    df = pd.DataFrame({"match_id": ["A_1", "B_2"]})
    with pytest.raises(ValueError, match="dupliqués"):
        restrict_to_match_ids_file(df, ids_file)


def test_restrict_match_id_dupliques_dataset_fatal(tmp_path: Path) -> None:
    """Review JEV : des match_id dupliqués dans le dataset restreint doivent
    échouer (une ligne par match attendue)."""
    ids_file = tmp_path / "ref.match_ids.txt"
    ids_file.write_text("A_1\n", encoding="utf-8")
    df = pd.DataFrame({"match_id": ["A_1", "A_1"]})  # même match en double
    with pytest.raises(ValueError):
        restrict_to_match_ids_file(df, ids_file)
