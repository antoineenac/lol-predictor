"""Encodeur de matchs au format texte structuré pour le modèle JEV.

Le modèle JEV (LLM-derived decision model) prend du texte en entrée et
retourne une distribution de probabilités sur les options. Ce module
formate un match en prompt structuré que le LLM pourra traiter.

Deux formats :
- format_match_prompt() : prompt complet pour inférence
- format_training_example() : exemple d'entraînement (prompt + label)
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

#: Mot « nan » rendu dans un prompt (valeur NaN flottante formatée en f-string,
#: ex. champion d'un rôle incomplet) — détecté quelle que soit la casse.
NAN_PROMPT_RE = re.compile(r"\bnan\b", re.IGNORECASE)

#: Sous-chaînes de features de « missingness » exclues de numeric_features.
#: Sur les matchs à rôles incomplets (AFK/remake, position Riot invalide),
#: roles_filled/unique_champions valent 4 au lieu de 5 et le côté incomplet
#: PERD dans ~97 % des cas : ces compteurs encodent le label (fuite).
#: Après le filtre « rôles complets » du builder ils sont constants (5) —
#: inutile de les exporter, et dangereux si le filtre est un jour désactivé.
MISSINGNESS_FEATURE_SUBSTRINGS = ("roles_filled", "unique_champions")

#: Clés jamais exportées dans numeric_features (identifiants, label, timestamp).
NON_FEATURE_KEYS = frozenset({"match_id", "blue_win", "game_creation_timestamp"})


def is_exportable_numeric_key(key: str) -> bool:
    """True si la colonne peut entrer dans le bloc numeric_features du JSONL.

    Exclut : colonnes ``*_name`` (texte), colonnes techniques à double
    underscore (``blue__champion_id`` — artefact de position Riot invalide,
    imputées à une constante qui encode la missingness), identifiants/label,
    et compteurs de missingness (roles_filled, unique_champions et diff_*).
    """
    if key.endswith("_name") or "__" in key or key in NON_FEATURE_KEYS:
        return False
    return not any(sub in key for sub in MISSINGNESS_FEATURE_SUBSTRINGS)

ROLES_FR = {
    "top": "Top",
    "jungle": "Jungle",
    "middle": "Mid",
    "bottom": "ADC",
    "utility": "Support",
}

TIERS_FR = {
    "IRON": "Fer",
    "BRONZE": "Bronze",
    "SILVER": "Argent",
    "GOLD": "Or",
    "PLATINUM": "Platine",
    "EMERALD": "Émeraude",
    "DIAMOND": "Diamant",
    "MASTER": "Master",
    "GRANDMASTER": "GrandMaster",
    "CHALLENGER": "Challenger",
}

# Pour décoder un rank_score en label lisible (inverse de encode_rank)
TIERS_BY_INDEX = [
    "Fer",
    "Bronze",
    "Argent",
    "Or",
    "Platine",
    "Émeraude",
    "Diamant",
    "Master",
    "GrandMaster",
    "Challenger",
]
DIVISIONS_BY_INDEX = ["IV", "III", "II", "I"]


def decode_rank_score(score: Optional[float]) -> str:
    """Décode un rank_score continu en label lisible (ex: 1512 -> 'Or II 12 LP')."""
    if score is None or score <= 0:
        return "non classé"
    score = int(score)
    tier_idx = min(score // 400, len(TIERS_BY_INDEX) - 1)
    remainder = score % 400
    division_idx = min(remainder // 100, 3)
    lp = remainder % 100
    tier = TIERS_BY_INDEX[tier_idx]
    if tier_idx >= 7:  # Master+
        return f"{tier} {lp} LP"
    return f"{tier} {DIVISIONS_BY_INDEX[division_idx]} {lp} LP"


def _format_player_line(
    champion_name: str,
    role: str,
    rank_score: Optional[float],
    mastery_level: Optional[float],
    hist_champion_games: Optional[float],
    champion_winrate: Optional[float],
) -> str:
    """Formate une ligne joueur pour le prompt."""
    role_fr = ROLES_FR.get(role.lower(), role)
    rank_str = decode_rank_score(rank_score)

    mastery_str = f"maîtrise {int(mastery_level)}" if mastery_level else "maîtrise 0"

    exp_parts = []
    if hist_champion_games is not None and hist_champion_games > 0:
        exp_parts.append(f"{int(hist_champion_games)} parties sur ce champion")
    if champion_winrate is not None:
        exp_parts.append(f"winrate champion {champion_winrate:.0%}")
    exp_str = f" ({', '.join(exp_parts)})" if exp_parts else ""

    return f"  - {role_fr}: {champion_name} — {rank_str}, {mastery_str}{exp_str}"


# Features structurées injectées dans le prompt (option B) : les signaux
# différentiels les plus informatifs + les matchups par rôle. Un JSON compact
# est préférable à du texte pour les valeurs exactes.
STRUCTURED_FEATURE_KEYS = [
    "diff_rank_score_mean",
    "diff_elo_rating_mean",
    "diff_mastery_level_mean",
    "diff_hist_winrate_mean",
    "diff_hist_avg_kda_mean",
    "diff_hist_champion_games_mean",
    "diff_unranked_count",
]


def build_structured_features_block(match: dict) -> str:
    """Construit le bloc JSON compact des features clés pour le prompt (option B).

    Inclut les features différentielles principales et les matchups par rôle
    (winrate du champion contre son vis-à-vis). Les valeurs manquantes sont
    omises pour garder le bloc dense.
    """
    features: dict[str, float] = {}

    for key in STRUCTURED_FEATURE_KEYS:
        value = match.get(key)
        if value is not None and not pd.isna(value):
            features[key] = round(float(value), 3)

    # Matchups par rôle : avantage du champion blue contre son vis-à-vis
    matchups: dict[str, float] = {}
    for role in ("top", "jungle", "middle", "bottom", "utility"):
        blue_wr = match.get(f"blue_{role}_matchup_winrate")
        red_wr = match.get(f"red_{role}_matchup_winrate")
        games = match.get(f"blue_{role}_matchup_games")
        if blue_wr is not None and not pd.isna(blue_wr) and games:
            matchups[role] = round(float(blue_wr), 3)
        elif red_wr is not None and not pd.isna(red_wr) and match.get(f"red_{role}_matchup_games"):
            # Si seul le côté red a de l'historique, on inverse pour garder
            # une convention unique : winrate du champion blue du rôle.
            matchups[role] = round(1.0 - float(red_wr), 3)

    block: dict[str, object] = {}
    if features:
        block["differential_features"] = features
    if matchups:
        block["blue_matchup_winrate_by_role"] = matchups

    if not block:
        return ""
    return json.dumps(block, ensure_ascii=False, separators=(",", ":"))


def format_match_prompt(match: dict, include_structured: bool = True) -> str:
    """Formate un match en prompt texte pour le modèle JEV.

    Args:
        match: Ligne du dataset (dict) issue du pipeline de features.
        include_structured: Si True (option B), ajoute un bloc JSON compact
            des features différentielles clés et des matchups par rôle.

    Returns:
        Prompt texte structuré décrivant le match.
    """
    lines = [
        "Voici un match de League of Legends en ranked soloQ.",
        f"Patch : {match.get('patch_version', 'inconnu')}",
        "",
    ]

    for side, side_fr in (("blue", "BLEUE"), ("red", "ROUGE")):
        lines.append(f"Équipe {side_fr} :")
        for role in ("top", "jungle", "middle", "bottom", "utility"):
            lines.append(
                _format_player_line(
                    champion_name=match.get(f"{side}_{role}_champion_name", "Inconnu"),
                    role=role,
                    rank_score=match.get(f"{side}_{role}_rank_score"),
                    mastery_level=match.get(f"{side}_{role}_mastery_level"),
                    hist_champion_games=match.get(f"{side}_{role}_hist_champion_games"),
                    champion_winrate=match.get(f"{side}_{role}_champion_winrate"),
                )
            )
        rank_mean = match.get(f"{side}_rank_score_mean")
        if rank_mean is not None:
            lines.append(f"  -> Rang moyen équipe : {decode_rank_score(rank_mean)}")
        winrate_mean = match.get(f"{side}_hist_winrate_mean")
        if winrate_mean is not None:
            lines.append(f"  -> Winrate récent moyen des joueurs : {winrate_mean:.0%}")
        lines.append("")

    if include_structured:
        structured_block = build_structured_features_block(match)
        if structured_block:
            lines += [
                "Features clés (valeurs exactes, différentielles = bleu - rouge) :",
                structured_block,
                "",
            ]

    lines.append(
        "Quelle équipe va gagner ce match ? Réponds uniquement par "
        "une probabilité pour chaque équipe."
    )
    return "\n".join(lines)


def format_training_example(match: dict, include_structured: bool = True) -> dict:
    """Formate un exemple d'entraînement pour le fine-tuning JEV.

    Returns:
        Dict avec "input" (prompt), "output" (distribution cible) et "winner".
    """
    prompt = format_match_prompt(match, include_structured=include_structured)
    blue_win = bool(match.get("blue_win", 0))
    return {
        "input": prompt,
        "output": {
            "blue_win": 1.0 if blue_win else 0.0,
            "red_win": 0.0 if blue_win else 1.0,
        },
        "winner": "blue" if blue_win else "red",
    }


def export_jev_dataset(
    dataset: pd.DataFrame,
    output_path: Path,
    include_features: bool = True,
    include_structured: bool = True,
    match_ids_sidecar_path: Path | None = None,
) -> int:
    """Exporte le dataset au format JSONL pour le fine-tuning JEV.

    Args:
        dataset: DataFrame du pipeline (une ligne par match).
        output_path: Chemin du fichier JSONL de sortie.
        include_features: Si True, ajoute les features numériques dans
            le prompt (en plus de la description texte).
        include_structured: Si True (option B), injecte le bloc JSON de
            features clés dans le prompt.
        match_ids_sidecar_path: Si fourni, écrit un sidecar « 1 match_id par
            ligne » **dans la même boucle** que le JSONL — l'alignement
            ligne-à-ligne est garanti par construction, y compris quand des
            exemples contaminés sont sautés (défaut relevé en review JEV :
            un sidecar écrit depuis le DataFrame complet se désaligne dès
            qu'un exemple est sauté). Lève ValueError si une ligne exportée
            n'a pas de match_id (mieux vaut échouer que désaligner).

    Returns:
        Nombre d'exemples exportés.

    Les exemples contaminés sont IGNORÉS (comptés dans un warning) plutôt
    qu'exportés silencieusement :
    - prompt contenant le mot « nan » (rôle incomplet → champion NaN) ;
    - numeric_features contenant une valeur non finie (NaN/Inf).
    """
    count = 0
    skipped_contaminated = 0
    sidecar_f = (
        open(match_ids_sidecar_path, "w", encoding="utf-8")
        if match_ids_sidecar_path is not None
        else None
    )
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            for row in dataset.to_dict(orient="records"):
                example = format_training_example(row, include_structured=include_structured)

                if include_features:
                    # Ajoute un bloc de features numériques structurées
                    numeric_features = {
                        k: v
                        for k, v in row.items()
                        if isinstance(v, (int, float)) and is_exportable_numeric_key(k)
                    }
                    example["numeric_features"] = numeric_features

                # Garde-fou anti-contamination (bug « nan » des rôles incomplets,
                # détecté par l'audit de la session JEV sur le figé 2026-12-27) :
                # on ne doit JAMAIS exporter un prompt avec « nan » ni des
                # features non finies — on saute l'exemple et on le compte.
                contaminated = bool(NAN_PROMPT_RE.search(example["input"]))
                if include_features and not contaminated:
                    contaminated = any(
                        isinstance(v, float) and not math.isfinite(v)
                        for v in example["numeric_features"].values()
                    )
                if contaminated:
                    skipped_contaminated += 1
                    continue

                f.write(json.dumps(example, ensure_ascii=False) + "\n")
                if sidecar_f is not None:
                    match_id = row.get("match_id")
                    if match_id is None or (isinstance(match_id, float) and pd.isna(match_id)):
                        raise ValueError(
                            "Sidecar match_ids demandé mais une ligne exportée n'a "
                            f"pas de match_id (ligne {count}) — export avorté pour "
                            "ne pas produire un sidecar désaligné"
                        )
                    sidecar_f.write(f"{match_id}\n")
                count += 1
    finally:
        if sidecar_f is not None:
            sidecar_f.close()

    if skipped_contaminated:
        logger.warning(
            f"{skipped_contaminated} exemples contaminés (prompt « nan » ou features "
            f"non finies) IGNORÉS — vérifier le filtre « rôles complets » en amont"
        )
    logger.info(f"Dataset JEV exporté : {count} exemples dans {output_path}")
    return count
