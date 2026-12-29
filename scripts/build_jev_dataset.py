"""Construit le dataset de fine-tuning JEV depuis les données collectées.

Chaîne de construction :
1. ``run_pipeline()`` : features pré-match (anti-leakage temporel) sur tous les
   matchs bruts + contextes joueurs → ``data/processed/match_dataset.parquet``.
2. Filtre qualité :
   - ``queue_id == 420`` (ranked soloQ — cohérent avec le prompt JEV ; le stock
     historique EUW1 contient des normales 400/430/440) ;
   - matchs à rôles COMPLETS (5/5 par équipe — exclut les AFK/remakes à
     position Riot invalide dont la missingness prédisait le label à ~97 %) ;
   - matchs avec contextes joueurs COMPLETS (>= MIN_CONTEXTS_PER_MATCH joueurs
     enrichis — mesuré : 142 591/142 594 matchs ont 10/10, 3 partis seulement ;
     en dessous, les features seraient des imputations neutres bruitées).
3. Tri temporel croissant — ``finetune.py`` splitte les 15 % DERNIERS en
   validation (split temporel, jamais aléatoire).
4. ``export_jev_dataset()`` → ``data/processed/jev_dataset.jsonl``
   (option B : prompt texte + bloc JSON structuré, ``include_structured=True``).

Limitation connue (documentée) : les features rank/mastery des contextes sont
des valeurs ACTUELLES (League-V4/Champion-Mastery ne fournissent pas
d'historique) — snapshot au moment de la collecte, pas au moment du match.
Acceptable tant que la collecte reste quasi temps réel ; les features
historiques du pipeline (winrates, Elo, KDA…) sont, elles, strictement
anti-leakage (matchs antérieurs uniquement).

Depuis le fix « snapshots temporels » (2026-12-23) : chaque contexte porte
``fetched_at`` et le pipeline applique par défaut ``snapshot_policy="pre_match"``
— les champs rang/mastery de chaque ligne sont substitués par le snapshot du
joueur fetché STRICTEMENT avant le match (None si aucun, ex. première
apparition ou matchs anciens). Le collecteur re-fetche les snapshots périmés
(``--snapshot-refresh-days``) pour alimenter cet historique. Utiliser
``--snapshot-policy latest`` pour retrouver l'ancien comportement.

Usage:
    python scripts/build_jev_dataset.py
    python scripts/build_jev_dataset.py --min-rank MASTER
    python scripts/build_jev_dataset.py --skip-pipeline  # réexporte depuis le parquet existant
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.feature_engineering.context_io import load_player_contexts  # noqa: E402
from src.feature_engineering.encoder import export_jev_dataset  # noqa: E402
from src.feature_engineering.pipeline import (  # noqa: E402
    DATA_PROCESSED,
    DATA_RAW,
    run_pipeline,
)
from src.utils.job_registry import track_job  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SOLOQ_QUEUE_ID = 420
#: Contextes joueurs minimum par match pour garder le match (10 = équipe complète).
#: Mesuré sur la base : 142 591/142 594 matchs ont 10/10, 3 seulement partiels.
MIN_CONTEXTS_PER_MATCH = 10
#: Rôles attendus par équipe (clés de colonnes `{side}_{role}_champion_id`).
ROLE_KEYS = ("top", "jungle", "middle", "bottom", "utility")


def filter_complete_roles(dataset: pd.DataFrame) -> pd.DataFrame:
    """Garde uniquement les matchs dont les 10 slots de rôle sont remplis.

    Bug corrigé (audit session JEV, figé 2026-12-27) : Riot laisse
    ``teamPosition`` vide / ``individualPosition`` "Invalid" pour les joueurs
    AFK des parties remakées (ex. 135 s). Ces matchs avaient un slot de rôle
    NaN → prompt JEV avec « nan », et surtout la missingness prédisait le
    label à ~97 % (le côté incomplet perd quasi toujours). 843 matchs
    concernés dans le parquet, 715 dans le figé v2.

    Le filtre s'appuie sur ``blue/red_roles_filled`` (comptés AVANT
    l'imputation du pipeline — fiable) ou, à défaut, sur les colonnes
    ``*_champion_name`` (texte, non imputées). Les colonnes ``*_champion_id``
    ne sont PAS utilisables ici : numériques, elles sont imputées par le
    pipeline et ne sont donc plus NaN sur les matchs incomplets.
    """
    if "blue_roles_filled" in dataset.columns and "red_roles_filled" in dataset.columns:
        complete = (dataset["blue_roles_filled"] == 5) & (dataset["red_roles_filled"] == 5)
    else:
        name_cols = [
            f"{side}_{role}_champion_name"
            for side in ("blue", "red")
            for role in ROLE_KEYS
        ]
        name_cols = [c for c in name_cols if c in dataset.columns]
        if not name_cols:
            logger.warning(
                "Ni roles_filled ni colonnes *_champion_name dans le parquet — "
                "filtre rôles complets impossible, filtre IGNORÉ"
            )
            return dataset
        complete = dataset[name_cols].notna().all(axis=1)
    n_excluded = int((~complete).sum())
    if n_excluded:
        logger.warning(
            f"Filtre rôles complets : {n_excluded} matchs à rôles incomplets exclus "
            "(AFK/remake — missingness prédictive du label)"
        )
    return dataset[complete]


def restrict_to_match_ids_file(dataset: pd.DataFrame, ids_path: Path) -> pd.DataFrame:
    """Restreint le dataset aux match_ids listés dans un fichier (1 par ligne).

    Utilisé pour construire une variante (ex. snapshots stricts) sur EXACTEMENT
    la même population qu'un dataset figé de référence — condition d'un A/B
    propre (mêmes matchs, seule la policy de snapshots change).

    Toute différence de population est FATALE (ValueError) : une variante
    « appariée » avec des matchs en plus ou en moins n'est plus appariée, et
    un simple warning laisserait passer une dérive silencieuse (défaut relevé
    en review JEV). Sont fatals : IDs dupliqués dans le fichier de référence,
    match_id dupliqués dans le dataset restreint, IDs manquants, tout écart
    de compte.
    """
    lines = [
        line for line in Path(ids_path).read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    ids = set(lines)
    if len(lines) != len(ids):
        raise ValueError(
            f"IDs dupliqués dans le fichier de référence {Path(ids_path).name} : "
            f"{len(lines)} lignes pour {len(ids)} IDs uniques — référence invalide"
        )
    before = len(dataset)
    out = dataset[dataset["match_id"].isin(ids)]
    logger.info(
        f"Restriction aux match_ids de {Path(ids_path).name} : "
        f"{len(out):,}/{before:,} conservés ({len(ids):,} ids dans le fichier)"
    )
    if out["match_id"].duplicated().any():
        raise ValueError(
            "match_id dupliqués dans le dataset restreint — une ligne par match "
            "est attendue, variante NON appariée, build avorté"
        )
    if len(out) != len(ids):
        missing = ids - set(out["match_id"])
        raise ValueError(
            f"Population différente du fichier de référence {Path(ids_path).name} : "
            f"{len(out)} lignes pour {len(ids)} ids ({len(missing)} ids absents, "
            f"ex. {sorted(missing)[:3]}) — variante NON appariée, build avorté"
        )
    return out


def build_jev_dataset(
    min_rank_tier: str | None = None,
    skip_pipeline: bool = False,
    output_name: str | None = None,
    job=None,
    snapshot_policy: str = "pre_match",
    min_pre_match_coverage: float | None = None,
    snapshot_grace_hours: float | None = 24.0,
    since_hours: float | None = None,
    require_complete_roles: bool = True,
    parquet_suffix: str = "",
    restrict_to_match_ids: str | None = None,
    raw_dir: Path = DATA_RAW,
) -> Path:
    """Construit le JSONL JEV et retourne son chemin.

    Défauts « propre + complet » (décision utilisateur 27/12) :
    - ``snapshot_policy="pre_match"`` : rang/mastery = dernier snapshot fetché
      avant le seuil temporel du match, sinon None (« non classé ») — jamais
      d'anachronisme au-delà de la grâce ;
    - ``snapshot_grace_hours=24.0`` : un snapshot fetché jusqu'à 24 h après la
      FIN du match qualifie (aligné sur la collecte recent-only 24 h). Trade-off
      accepté : le snapshot inclut le delta LP du match (~±20-30 LP) = fuite
      faible du label. Passer ``snapshot_grace_hours=None`` (CLI
      ``--strict-snapshots``) pour le mode strict pré-début (zéro fuite) ;
    - contextes complets 10/10 obligatoires (``MIN_CONTEXTS_PER_MATCH``) ;
    - rôles complets 5/5 par équipe (``require_complete_roles=True``) : exclut
      les matchs AFK/remake à position Riot invalide dont la missingness
      prédisait le label à ~97 % (bug « nan », audit JEV 28/12). Désactivable
      via ``--allow-incomplete-roles`` pour diagnostic uniquement.

    Variantes appariées (A/B) : ``parquet_suffix`` (ex: ``"_strict"``) écrit les
    parquets du pipeline sous un nom différent (sans écraser la référence) et
    ``restrict_to_match_ids`` (chemin d'un sidecar ``.match_ids.txt``) restreint
    la population à exactement les matchs d'un dataset figé de référence.

    Inputs figés (reconstruction A/B contrôlée) : ``raw_dir`` pointe vers une
    copie immuable de l'univers brut (``<raw_dir>/matches``,
    ``<raw_dir>/players``, ``<raw_dir>/players_parquet``) — ``run_pipeline``
    dérive tous ses inputs de ``raw_dir``. Permet de construire deux variantes
    sur exactement les mêmes inputs pendant que la collecte continue d'écrire
    dans le répertoire live.
    """
    suffix = f"_{min_rank_tier.lower()}" if min_rank_tier else ""
    # IMPORTANT : exporter depuis match_features_full.parquet (qui contient les
    # colonnes *_champion_name) et NON match_dataset.parquet (qui les exclut) —
    # sinon tous les prompts affichent « Inconnu » à la place des noms de
    # champions (encoder.py retombé sur le défaut). numeric_features exclut déjà
    # les colonnes *_name, le bloc structuré est donc inchangé.
    # parquet_suffix (ex: "_strict") permet de lire/écrire une variante sans
    # écraser les parquets de référence.
    full_path = DATA_PROCESSED / f"match_features_full{suffix}{parquet_suffix}.parquet"
    fallback_path = DATA_PROCESSED / f"match_dataset{suffix}{parquet_suffix}.parquet"
    # Suffixe de sortie aligné sur le filtre : --min-rank MASTER ne doit pas
    # écraser le dataset complet non filtré.
    if output_name is None:
        output_name = f"jev_dataset{suffix}.jsonl"
    output_path = DATA_PROCESSED / output_name

    # 1. Pipeline de features (long : chargement de tous les matchs bruts)
    if not skip_pipeline:

        def report(progress: float, message: str) -> None:
            if job is not None:
                job.set_progress(progress * 0.8, message)

        run_pipeline(
            raw_dir=raw_dir,
            output_dir=DATA_PROCESSED,
            min_rank_tier=min_rank_tier,
            progress_callback=report,
            snapshot_policy=snapshot_policy,
            snapshot_grace_hours=snapshot_grace_hours,
            output_suffix=parquet_suffix,
        )

    # 2. Résolution du parquet À LIRE — après le pipeline : une variante fraîche
    #    (ex. --parquet-suffix _strict) n'a aucun parquet au départ, le pipeline
    #    vient de créer match_features_full<suffixe>.parquet. Choisir le repli
    #    AVANT le pipeline lirait match_dataset (sans *_champion_name) → prompts
    #    « Inconnu » (bug évité de justesse sur le build strict).
    if full_path.exists():
        features_path = full_path
    elif fallback_path.exists():
        logger.warning(
            f"{full_path.name} absent — repli sur {fallback_path.name} "
            "(les prompts auront des noms de champions « Inconnu »)"
        )
        features_path = fallback_path
    else:
        raise FileNotFoundError(
            f"Ni {full_path.name} ni {fallback_path.name} — pipeline non lancé ?"
        )
    if skip_pipeline:
        logger.info(f"Pipeline sauté — réexport depuis {features_path}")

    # 3. Chargement du dataset de features
    dataset = pd.read_parquet(features_path)
    logger.info(f"Dataset features : {len(dataset):,} matchs × {len(dataset.columns)} colonnes")

    # 3. Filtres qualité
    before = len(dataset)
    dataset = dataset[dataset["queue_id"] == SOLOQ_QUEUE_ID]
    logger.info(f"Filtre soloQ (420) : {len(dataset):,}/{before:,} matchs conservés")

    # Matchs à rôles COMPLETS (5/5 par équipe) — exclut les AFK/remakes dont
    # la position Riot invalide laissait un slot NaN (prompt « nan » + fuite
    # de missingness ~97 %). Défaut on, opt-out diagnostic uniquement.
    if require_complete_roles:
        before = len(dataset)
        dataset = filter_complete_roles(dataset)
        logger.info(
            f"Filtre rôles complets (5/5) : {len(dataset):,}/{before:,} matchs conservés"
        )

    # Filtre optionnel « dataset récent » : ne garder que les matchs des
    # dernières N heures (ex: 168 = 7 jours) — utile avec la collecte
    # recent-only + grâce pour construire un dataset frais et couvert.
    if since_hours is not None:
        import time as _time

        cutoff_ms = int(_time.time() * 1000) - int(since_hours * 3_600_000)
        before = len(dataset)
        dataset = dataset[dataset["game_creation_timestamp"] >= cutoff_ms]
        logger.info(
            f"Filtre récent (>= {since_hours} h) : {len(dataset):,}/{before:,} matchs conservés"
        )

    # Matchs avec contextes joueurs COMPLETS (sinon features imputées neutres).
    # Le dédoublonnage (match_id, puuid) de load_player_contexts garantit que
    # le compte = nombre de joueurs distincts enrichis pour ce match.
    contexts = load_player_contexts(raw_dir / "players")
    counts = contexts["match_id"].value_counts()
    complete_match_ids = set(counts[counts >= MIN_CONTEXTS_PER_MATCH].index)
    partial = int((counts < MIN_CONTEXTS_PER_MATCH).sum())
    if partial:
        logger.warning(
            f"{partial} matchs avec contextes partiels (< {MIN_CONTEXTS_PER_MATCH}) exclus"
        )
    before = len(dataset)
    dataset = dataset[dataset["match_id"].isin(complete_match_ids)]
    logger.info(
        f"Filtre contextes complets (>= {MIN_CONTEXTS_PER_MATCH}) : "
        f"{len(dataset):,}/{before:,} matchs conservés "
        f"({len(complete_match_ids):,} matchs complets au total)"
    )

    # Filtre optionnel sur la couverture des snapshots pré-match (colonnes
    # blue/red_pre_match_coverage produites par le pipeline en policy pre_match).
    # ex: 1.0 = 10/10 joueurs avec snapshot strictement antérieur au match.
    if min_pre_match_coverage is not None:
        cov_cols = [
            c
            for c in ("blue_pre_match_coverage", "red_pre_match_coverage")
            if c in dataset.columns
        ]
        if not cov_cols:
            logger.warning(
                "--min-pre-match-coverage demandé mais colonnes de couverture absentes "
                "du parquet (pipeline lancé en snapshot_policy=latest ?) — filtre ignoré"
            )
        else:
            # skipna=False : un côté manquant (NaN) fait échouer le filtre
            coverage = dataset[cov_cols].min(axis=1, skipna=False)
            before = len(dataset)
            dataset = dataset[coverage >= min_pre_match_coverage]
            logger.info(
                f"Filtre couverture pré-match (>= {min_pre_match_coverage}) : "
                f"{len(dataset):,}/{before:,} matchs conservés"
            )

    # Restriction optionnelle à la population d'un dataset de référence
    # (variante appariée A/B : mêmes match_ids, seule la policy change).
    if restrict_to_match_ids is not None:
        dataset = restrict_to_match_ids_file(dataset, Path(restrict_to_match_ids))

    # 4. Tri temporel croissant (le split train/val de finetune.py prend les
    #    15 % derniers → validation sur les matchs les plus récents)
    dataset = dataset.sort_values("game_creation_timestamp").reset_index(drop=True)

    # 5. Export JSONL option B + sidecar match_ids écrit DANS la même boucle
    #    (alignement ligne-à-ligne garanti par construction, même si des
    #    exemples contaminés sont sautés — défaut relevé en review JEV).
    if job is not None:
        job.set_progress(0.9, f"Export de {len(dataset):,} exemples JEV…")
    sidecar_path = output_path.with_suffix(".match_ids.txt")
    n = export_jev_dataset(
        dataset,
        output_path,
        include_structured=True,
        match_ids_sidecar_path=sidecar_path,
    )

    # Vérification post-export : le sidecar doit avoir exactement n lignes
    # (ceinture + bretelles au-dessus de l'alignement par construction).
    sidecar_lines = sum(1 for _ in open(sidecar_path, encoding="utf-8"))
    if sidecar_lines != n:
        raise ValueError(
            f"Sidecar désaligné : {sidecar_lines} lignes pour {n} exemples exportés"
        )
    logger.info(f"Sidecar match_ids aligné : {sidecar_path.name} ({n:,} lignes)")

    # 6. Statistiques
    blue_rate = dataset["blue_win"].mean()
    t_min = pd.to_datetime(dataset["game_creation_timestamp"].min(), unit="ms")
    t_max = pd.to_datetime(dataset["game_creation_timestamp"].max(), unit="ms")
    logger.info("=" * 60)
    logger.info(f"Dataset JEV : {n:,} exemples → {output_path}")
    logger.info(f"  Label balance : blue wins = {blue_rate:.1%}")
    logger.info(f"  Période : {t_min} → {t_max}")
    logger.info(f"  Split temporel à l'entraînement : 85% train / 15% val (fin de période)")
    logger.info("=" * 60)

    # Aperçu du premier prompt
    with open(output_path, "r", encoding="utf-8") as f:
        first = f.readline()
    import json

    example = json.loads(first)
    logger.info("Aperçu du prompt (500 premiers caractères) :")
    logger.info(example["input"][:500])
    return output_path


def main() -> None:
    # Console Windows cp1252 : force UTF-8 pour que --help et les logs accentués
    # ne plantent pas (sinon UnicodeEncodeError sur les caractères comme « → »).
    import sys as _sys

    if hasattr(_sys.stdout, "reconfigure"):
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        _sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-rank", type=str, default=None, help="Filtre tier min (ex: MASTER)")
    parser.add_argument(
        "--skip-pipeline", action="store_true", help="Réexporte depuis le parquet existant"
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Nom du JSONL de sortie (défaut: jev_dataset<suffixe rang>.jsonl)",
    )
    parser.add_argument(
        "--snapshot-policy",
        type=str,
        default="pre_match",
        choices=["pre_match", "latest"],
        help=(
            "pre_match (défaut) : snapshots rang/mastery strictement antérieurs au "
            "match ; latest : snapshot au moment de la collecte (comportement historique)"
        ),
    )
    parser.add_argument(
        "--min-pre-match-coverage",
        type=float,
        default=None,
        help=(
            "Ne garder que les matchs dont la couverture de snapshots pré-match "
            "(fraction de joueurs avec snapshot strictement antérieur, par équipe) "
            "est >= ce seuil. ex: 1.0 = 10/10, 0.8 = ~8/10. Requiert un parquet "
            "produit en snapshot_policy=pre_match."
        ),
    )
    parser.add_argument(
        "--snapshot-grace-hours",
        type=float,
        default=24.0,
        help=(
            "Grâce après la FIN du match (défaut 24 h, aligné sur la collecte "
            "recent-only) : un snapshot fetché jusqu'à N h après la fin qualifie. "
            "Inclut le delta LP du match (~±20-30 LP, fuite faible acceptée). "
            "Utiliser --strict-snapshots pour le mode strict pré-début (zéro fuite)."
        ),
    )
    parser.add_argument(
        "--strict-snapshots",
        action="store_true",
        help=(
            "Mode strict : snapshots fetchés strictement AVANT le début du match "
            "uniquement (zéro fuite LP), en ignorant --snapshot-grace-hours. "
            "Les 1res apparitions de joueurs seront « non classé »."
        ),
    )
    parser.add_argument(
        "--since-hours",
        type=float,
        default=None,
        help=(
            "Ne garder que les matchs des dernières N heures (ex: 168 = 7 jours) "
            "pour un dataset recentré sur du frais."
        ),
    )
    parser.add_argument(
        "--allow-incomplete-roles",
        action="store_true",
        help=(
            "Désactive le filtre « rôles complets 5/5 » (défaut : activé). "
            "Diagnostic uniquement — les matchs à rôles incomplets (AFK/remake) "
            "ont des prompts « nan » et une missingness qui prédit le label à ~97 %."
        ),
    )
    parser.add_argument(
        "--parquet-suffix",
        type=str,
        default="",
        help=(
            "Suffixe des parquets lus/écrits par le pipeline (ex: _strict) — "
            "permet de construire une variante sans écraser les parquets de référence."
        ),
    )
    parser.add_argument(
        "--restrict-to-match-ids",
        type=str,
        default=None,
        help=(
            "Chemin d'un sidecar .match_ids.txt (1 match_id par ligne) : restreint "
            "la population à exactement ces matchs (variante appariée A/B)."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATA_RAW,
        help=(
            "Répertoire racine des inputs bruts (défaut: data/raw). Pointer vers une "
            "copie figée (ex: data/frozen/jev_ab_20261228) pour reconstruire des "
            "variantes sur des inputs identiques pendant que la collecte continue."
        ),
    )
    parser.add_argument("--launched-by", type=str, default="agent:performance")
    args = parser.parse_args()

    # Défaut « propre + complet » : pre_match + grâce 24 h. --strict-snapshots
    # repasse en mode strict pré-début (zéro fuite LP).
    grace_hours = None if args.strict_snapshots else args.snapshot_grace_hours

    with track_job(
        script="feature_engineering.build_jev_dataset",
        objective=(
            f"Construction du dataset JEV depuis les données collectées "
            f"(filtre soloQ 420 + contextes complets 10/10"
            f"{'' if args.allow_incomplete_roles else ' + rôles complets 5/5'}"
            f", tri temporel, option B, "
            f"snapshots {args.snapshot_policy}"
            f"{', strict' if args.strict_snapshots else f', grâce {grace_hours}h'}"
            f"{f', depuis {args.since_hours}h' if args.since_hours else ''}"
            f"{f', couverture >= {args.min_pre_match_coverage}' if args.min_pre_match_coverage else ''})"
            + (f", rang >= {args.min_rank}" if args.min_rank else "")
            + (f", parquet{suffix_str}" if (suffix_str := args.parquet_suffix) else "")
            + (", population restreinte (variante appariée)" if args.restrict_to_match_ids else "")
        ),
        launched_by=args.launched_by,
    ) as job:
        build_jev_dataset(
            min_rank_tier=args.min_rank,
            skip_pipeline=args.skip_pipeline,
            output_name=args.output_name,
            job=job,
            snapshot_policy=args.snapshot_policy,
            min_pre_match_coverage=args.min_pre_match_coverage,
            snapshot_grace_hours=grace_hours,
            since_hours=args.since_hours,
            require_complete_roles=not args.allow_incomplete_roles,
            parquet_suffix=args.parquet_suffix,
            restrict_to_match_ids=args.restrict_to_match_ids,
            raw_dir=args.raw_dir,
        )


if __name__ == "__main__":
    main()
