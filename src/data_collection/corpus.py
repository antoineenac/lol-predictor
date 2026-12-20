"""Format de corpus texte partagé (scrapers, dataset DAPT, comptage tokens).

Les documents sont séparés par une ligne délimiteur ``<<<DOC>>>`` (format
actuel) plutôt que par des lignes vides (format legacy). Un texte peut
contenir des lignes vides internes (paragraphes), ce qui rendait le
découpage legacy ambigu : lors d'une ré-initialisation de l'index de
déduplication ``.seen`` depuis un fichier existant, les hashes ne
correspondaient plus et des doublons étaient ré-écrits (constaté : un
champion présent 4 fois dans wiki_spells_detailed.txt).
"""

from __future__ import annotations

import re

#: Ligne délimiteur entre documents dans les fichiers corpus .txt
DOC_DELIM = "<<<DOC>>>"

_DELIM_RE = re.compile(r"\n?[ \t]*" + re.escape(DOC_DELIM) + r"[ \t]*\n?")
_LEGACY_RE = re.compile(r"\n\s*\n")


def split_corpus_docs(content: str) -> list[str]:
    """Découpe le contenu d'un fichier corpus en documents.

    Si le délimiteur ``<<<DOC>>>`` est présent, on découpe uniquement dessus
    (format actuel, non ambigu même pour les textes multi-paragraphes).
    Sinon, fallback sur les lignes vides (format legacy).

    Args:
        content: Contenu brut du fichier .txt.

    Returns:
        Liste des documents (strippés, vides exclus).
    """
    if DOC_DELIM in content:
        parts = _DELIM_RE.split(content)
    else:
        parts = _LEGACY_RE.split(content)
    return [p.strip() for p in parts if p.strip()]
