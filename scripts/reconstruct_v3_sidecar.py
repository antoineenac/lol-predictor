"""Reconstruction du sidecar match_ids du figé v3 avec vérification SHA-256.

Le figé v3 (jev_dataset_propre_20261228.jsonl, 348 988 lignes) a été construit à
21:04 avec les contextes de l'époque. Le collecteur tournant, les contextes ont
graci depuis → un re-build complet donnerait un dataset DIFFÉRENT. On rejoue donc
la chaîne de filtres exacte du builder sur le parquet (inchangé) + contextes
actuels, on prend les 348 988 PREMIÈRES lignes (les nouveaux matchs complets,
plus récents, se trient à la fin), on ré-exporte et on compare le SHA-256 au figé
v3. Si identique → le sidecar est prouvé aligné ligne-à-ligne.
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from scripts.build_jev_dataset import (
    MIN_CONTEXTS_PER_MATCH,
    SOLOQ_QUEUE_ID,
    filter_complete_roles,
)
from src.feature_engineering.context_io import load_player_contexts
from src.feature_engineering.encoder import export_jev_dataset
from src.feature_engineering.pipeline import DATA_PROCESSED, DATA_RAW

EXPECTED_SHA = "19216dfb43f2d2d6aae255a0d5c6e8158ad1c7ee07975ea91ec89143126ec003"
V3_N = 348_988
V3_LAST_TS = "2026-12-28 18:05:37.803000"


def main() -> None:
    dataset = pd.read_parquet(DATA_PROCESSED / "match_features_full.parquet")
    print(f"Parquet : {len(dataset):,} matchs", flush=True)

    dataset = dataset[dataset["queue_id"] == SOLOQ_QUEUE_ID]
    print(f"soloQ   : {len(dataset):,}", flush=True)
    dataset = filter_complete_roles(dataset)
    print(f"rôles   : {len(dataset):,}", flush=True)

    contexts = load_player_contexts(DATA_RAW / "players")
    counts = contexts["match_id"].value_counts()
    complete_ids = set(counts[counts >= MIN_CONTEXTS_PER_MATCH].index)
    dataset = dataset[dataset["match_id"].isin(complete_ids)]
    print(f"contextes 10/10 : {len(dataset):,}", flush=True)

    dataset = dataset.sort_values("game_creation_timestamp").reset_index(drop=True)
    print(f"D_today total : {len(dataset):,} (v3 = {V3_N:,})", flush=True)
    if len(dataset) < V3_N:
        print("ERREUR : moins de lignes qu'au build v3 — abandon", flush=True)
        sys.exit(1)

    last_v3_ts = pd.to_datetime(dataset["game_creation_timestamp"].iloc[V3_N - 1], unit="ms")
    print(f"Timestamp ligne {V3_N} (dernière v3) : {last_v3_ts} (attendu {V3_LAST_TS})", flush=True)

    head = dataset.iloc[:V3_N]
    tmp = DATA_PROCESSED / "_v3_reconstruction_check.jsonl"
    n = export_jev_dataset(head, tmp, include_structured=True)
    print(f"Ré-export : {n:,} exemples", flush=True)
    sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
    print(f"SHA reconstruit : {sha}", flush=True)
    print(f"SHA attendu     : {EXPECTED_SHA}", flush=True)

    if sha == EXPECTED_SHA and n == V3_N:
        sidecar = DATA_PROCESSED / "jev_dataset_propre_20261228.match_ids.txt"
        sidecar.write_text(
            "\n".join(head["match_id"].astype(str)) + "\n", encoding="utf-8"
        )
        print(f"✅ SHA IDENTIQUE — sidecar écrit : {sidecar} ({V3_N:,} ids)", flush=True)
        tmp.unlink()
    else:
        print("❌ SHA DIFFÉRENT — sidecar NON écrit, investigation requise", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
