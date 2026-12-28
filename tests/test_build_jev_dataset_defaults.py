"""Non-régression : les défauts « propre + complet » sont baked dans le constructeur.

Décision utilisateur (27/12) : tous les datasets construits désormais doivent
être propres (pre_match + grâce 24 h acceptée) et complets (10/10 contextes),
sans dépendre de flags opt-in oubliables.
"""

from __future__ import annotations

import inspect

from scripts.build_jev_dataset import MIN_CONTEXTS_PER_MATCH, build_jev_dataset


def test_defauts_propre_et_complet() -> None:
    sig = inspect.signature(build_jev_dataset)
    # Propre : policy pre_match + grâce 24 h (fuite LP ~±20-30 acceptée)
    assert sig.parameters["snapshot_policy"].default == "pre_match"
    assert sig.parameters["snapshot_grace_hours"].default == 24.0
    # Complet : contexts 10/10 obligatoires
    assert MIN_CONTEXTS_PER_MATCH == 10
    # Les filtres opt-in restent opt-in (pas de rétrécissement silencieux)
    assert sig.parameters["min_pre_match_coverage"].default is None
    assert sig.parameters["since_hours"].default is None
