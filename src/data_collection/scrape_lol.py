"""Scraper de ressources web League of Legends pour constituer un corpus texte.

Sources supportées :
- Wiki LoL officiel (wiki.leagueoflegends.com, Riot Games) : texte brut via
  l'API MediaWiki ``prop=extracts&explaintext``. Validé en live : le wiki
  Fandom n'a PAS l'extension TextExtracts, et le wiki officiel limite les
  extracts d'articles entiers à 1 par requête → une requête par page.
- Reddit : API Arctic Shift (archive Pushshift open-source), pagination
  temporelle complète sur les posts ET les commentaires.
- Data Dragon : descriptions de sorts/items (HTML nettoyé par regex).

Garanties :
- **Déduplication** : ``save_text`` garde un index de hashes (fichier ``.seen``)
  → ré-exécuter un scrape n'ajoute jamais de doublons.
- **Checkpoint/reprise** : les scrapes longs persistents un curseur
  (fichier ``.checkpoint.json``) → reprise sur incident sans re-télécharger.
- **Erreurs typées** + retry tenacity sur 429/5xx/timeout.

Usage:
    python -m src.data_collection.scrape_lol --source wiki --limit 50
    python -m src.data_collection.scrape_lol --source reddit --subreddit leagueoflegends \
        --start 2024-01-01 --end 2024-06-30 --max-comments 100000
    python -m src.data_collection.scrape_lol --source all --output data/text/
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.data_collection.corpus import DOC_DELIM, split_corpus_docs
from src.utils.job_registry import track_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TEXT_DIR = PROJECT_ROOT / "data" / "text"

HEADERS = {
    "User-Agent": "LoLPredictorResearch/1.0 (educational project; contact: local)",
}


# ---------------------------------------------------------------------------
# Erreurs typées
# ---------------------------------------------------------------------------


class ScrapeError(Exception):
    """Erreur de scraping de base (non retryable)."""


class RateLimitError(ScrapeError):
    """HTTP 429 — rate limit atteint (retryable avec backoff)."""


class SourceUnavailableError(ScrapeError):
    """Source injoignable (5xx/timeout) après plusieurs essais (retryable)."""


class TransientAPIError(ScrapeError):
    """Erreur API transitoire (422 observé en live puis succès au retry)."""


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------


def parse_date(value: str | None) -> int | None:
    """Convertit une date 'YYYY-MM-DD' (ou epoch) en timestamp UTC."""
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    if value.isdigit():
        return int(value)
    dt = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def clean_html(text: str) -> str:
    """Nettoie le HTML d'une chaîne (utilisé pour Data Dragon uniquement).

    Pour les pages wiki, préférer ``prop=extracts&explaintext`` qui renvoie
    directement du texte brut sans boilerplate.
    """
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL)
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&quot;", '"', text)
    text = re.sub(r"&#\d+;", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _hash_text(text: str) -> str:
    """Hash stable d'un bloc de texte pour la déduplication."""
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()


# Marqueurs de commentaires automatiques (AutoMod & co) — bruit à filtrer
BOT_MARKERS = (
    "i am a bot, and this action was performed automatically",
    "this action was performed automatically",
)


def clean_reddit_text(text: str) -> str:
    """Nettoie un texte Reddit : entités HTML, espaces insécables, whitespace."""
    text = html.unescape(text or "")
    text = text.replace("&#x200B;", "").replace("​", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_bot_comment(body: str) -> bool:
    """Détecte les commentaires automatiques (AutoMod, bots de modération)."""
    low = body.lower()
    return any(marker in low for marker in BOT_MARKERS)


def _seen_file_for(output_file: Path) -> Path:
    return output_file.parent / (output_file.name + ".seen")


def _checkpoint_file_for(output_file: Path) -> Path:
    return output_file.parent / (output_file.name + ".checkpoint.json")


def _load_seen(output_file: Path) -> set[str]:
    """Charge l'index de hashes ; l'initialise depuis le fichier existant si besoin.

    Au premier run après migration, le fichier .seen n'existe pas : on le
    reconstruit en hashant les blocs déjà présents dans output_file pour
    éviter de ré-ajouter une fois tout l'ancien corpus.
    """
    seen_file = _seen_file_for(output_file)
    if seen_file.exists():
        return set(seen_file.read_text(encoding="utf-8").split())
    seen: set[str] = set()
    if output_file.exists():
        content = output_file.read_text(encoding="utf-8", errors="ignore")
        for block in split_corpus_docs(content):
            seen.add(_hash_text(block))
        seen_file.write_text("\n".join(sorted(seen)) + "\n", encoding="utf-8")
        logger.info(f"Index .seen initialisé depuis {output_file.name} ({len(seen)} blocs)")
    return seen


def save_text(texts: list[str], output_file: Path, min_length: int = 100, dedup: bool = True) -> int:
    """Sauvegarde une liste de textes dans un fichier, sans doublons.

    Args:
        texts: Textes à écrire (un bloc par texte, séparés par une ligne vide).
        output_file: Fichier cible (append).
        min_length: Longueur minimale d'un bloc (caractères).
        dedup: Si True, ignore les textes déjà présents (index ``.seen``).

    Returns:
        Nombre de Nouveaux blocs effectivement écrits.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    seen = _load_seen(output_file) if dedup else set()
    seen_file = _seen_file_for(output_file)

    new_hashes: list[str] = []
    count = 0
    with open(output_file, "a", encoding="utf-8") as f:
        for text in texts:
            text = text.strip()
            if len(text) < min_length:
                continue
            if dedup:
                h = _hash_text(text)
                if h in seen:
                    continue
                seen.add(h)
                new_hashes.append(h)
            # Format corpus : ligne délimiteur avant chaque document (non ambigu,
            # contrairement à la séparation par lignes vides du format legacy)
            f.write(DOC_DELIM + "\n" + text + "\n")
            count += 1

    if dedup and new_hashes:
        with open(seen_file, "a", encoding="utf-8") as f:
            f.write("\n".join(new_hashes) + "\n")
    return count


def load_checkpoint(output_file: Path) -> dict:
    """Charge le checkpoint d'un scrape (curseurs de pagination)."""
    ckpt = _checkpoint_file_for(output_file)
    if ckpt.exists():
        try:
            return json.loads(ckpt.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning(f"Checkpoint illisible: {ckpt}")
    return {}


def save_checkpoint(output_file: Path, state: dict) -> None:
    """Persiste le curseur de pagination pour reprise sur incident."""
    ckpt = _checkpoint_file_for(output_file)
    ckpt.write_text(json.dumps(state), encoding="utf-8")


# ---------------------------------------------------------------------------
# Base commune : session HTTP + retry typé
# ---------------------------------------------------------------------------


class _BaseScraper:
    """Session HTTP partagée avec retry tenacity sur erreurs retryables."""

    def __init__(self, delay: float = 1.0):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    @retry(
        retry=retry_if_exception_type(
            (
                requests.ConnectionError,
                requests.Timeout,
                RateLimitError,
                SourceUnavailableError,
                TransientAPIError,
            )
        ),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _get_json(self, url: str, params: dict) -> dict:
        """GET JSON avec erreurs typées : 429/422/5xx retryables, autre 4xx non."""
        resp = self.session.get(url, params=params, timeout=30)
        body = resp.text[:200] if resp.status_code >= 400 else ""
        if resp.status_code == 429:
            raise RateLimitError(f"HTTP 429 sur {url} | {body}")
        if resp.status_code == 422:
            # Observé en live comme transitoire (même requête OK au retry)
            raise TransientAPIError(f"HTTP 422 sur {url} | {body}")
        if resp.status_code >= 500:
            raise SourceUnavailableError(f"HTTP {resp.status_code} sur {url} | {body}")
        if resp.status_code >= 400:
            raise ScrapeError(f"HTTP {resp.status_code} sur {url} (non retryable) | {body}")
        try:
            return resp.json()
        except ValueError as e:
            raise SourceUnavailableError(f"Réponse non-JSON sur {url}: {e}") from e


# ---------------------------------------------------------------------------
# Scraper LoL Wiki (Fandom) — texte brut via extracts
# ---------------------------------------------------------------------------


class LoLWikiScraper(_BaseScraper):
    """Scraper du wiki LoL officiel (wiki.leagueoflegends.com, Riot Games).

    Notes validées en live (2025-12-20) :
    - Le wiki Fandom (leagueoflegends.fandom.com) n'a PAS l'extension
      TextExtracts → ``prop=extracts`` y est refusé. Son HTML ``action=parse``
      est plein de boilerplate (navboxes, habillage communauté).
    - Le wiki officiel a TextExtracts et renvoie du texte brut propre, mais
      limite les extracts d'articles entiers à 1 par requête API
      (« exlimit was too large... lowered to 1 ») → une requête par page.
    - Couverture validée : champions (via noms Data Dragon) + ~70 pages de
      mécanique (Terminology fait 93K caractères à lui seul).
    """

    BASE_URL = "https://wiki.leagueoflegends.com"
    API_URL = "https://wiki.leagueoflegends.com/api.php"
    MIN_EXTRACT_CHARS = 200

    def get_champion_list(self) -> list[str]:
        """Récupère la liste des champions depuis Data Dragon (fiable)."""
        try:
            versions = self._get_json(
                "https://ddragon.leagueoflegends.com/api/versions.json", {}
            )
            latest = versions[0]
            data = self._get_json(
                f"https://ddragon.leagueoflegends.com/cdn/{latest}/data/en_US/champion.json",
                {},
            )
            return [champ["name"] for champ in data["data"].values()]
        except (ScrapeError, requests.RequestException, KeyError, IndexError) as e:
            logger.error(f"Erreur liste champions: {e}")
            return []

    def get_pages_extracts(self, titles: list[str]) -> dict[str, str]:
        """Texte brut de pages wiki, une requête API par page (limite exlimit=1).

        Returns:
            Dict {titre_normalisé: "titre\\ntexte brut"}. Les pages manquantes
            ou trop courtes (<200 caractères) sont ignorées et loguées.
        """
        results: dict[str, str] = {}
        for title in titles:
            params = {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "titles": title,
                "redirects": 1,
                "format": "json",
            }
            try:
                data = self._get_json(self.API_URL, params)
            except (ScrapeError, requests.RequestException) as e:
                logger.warning(f"Erreur extract '{title}': {e}")
                time.sleep(self.delay)
                continue
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                if "missing" in page:
                    logger.info(f"  page absente du wiki: {title}")
                    continue
                page_title = page.get("title", title)
                extract = (page.get("extract") or "").strip()
                if len(extract) < self.MIN_EXTRACT_CHARS:
                    logger.info(f"  page ignorée (trop courte): {page_title}")
                    continue
                results[page_title] = f"{page_title}\n{extract}"
            time.sleep(self.delay)
        return results

    def get_page_content(self, title: str) -> Optional[str]:
        """Texte brut d'une page wiki (redirects résolus)."""
        return self.get_pages_extracts([title]).get(title)

    # ------------------------------------------------------------------
    # Énumération générique (catégories, préfixes de titre)
    # ------------------------------------------------------------------

    def list_category_members(self, category: str) -> list[str]:
        """Pages d'une catégorie (pagination ``cmcontinue``).

        ``cmtype=page`` exclut automatiquement les sous-catégories et les
        fichiers (images) — utile pour les catégories polluées comme Esports.
        """
        titles: list[str] = []
        cont: dict = {}
        while True:
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": category,
                "cmlimit": "500",
                "cmtype": "page",
                "format": "json",
            }
            params.update(cont)
            data = self._get_json(self.API_URL, params)
            titles += [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
            if "continue" in data:
                cont = data["continue"]
                time.sleep(self.delay)
            else:
                break
        return titles

    def search_prefix(self, prefix: str, namespace: int = 0) -> list[str]:
        """Pages dont le titre commence par ``prefix`` (via ``list=search``)."""
        titles: list[str] = []
        offset = 0
        while True:
            params = {
                "action": "query",
                "list": "search",
                "srsearch": f"prefix:{prefix}",
                "srnamespace": namespace,
                "srlimit": "500",
                "sroffset": offset,
                "format": "json",
            }
            data = self._get_json(self.API_URL, params)
            query = data.get("query", {})
            batch = [s["title"] for s in query.get("search", [])]
            titles += batch
            total = query.get("searchinfo", {}).get("totalhits", 0)
            if not batch or len(titles) >= total:
                break
            offset += len(batch)
            time.sleep(self.delay)
        return titles

    def scrape_titles(
        self,
        titles: list[str],
        output_file: Path,
        min_length: int = 200,
        job=None,
        label: str = "",
        max_consecutive_failures: int = 10,
    ) -> int:
        """Scrape une liste de titres (extracts un par un) avec dédup et circuit breaker.

        Returns:
            Nombre de nouveaux documents écrits.
        """
        output_file = Path(output_file)
        logger.info(f"{label or output_file.name}: {len(titles)} pages candidates")
        total = 0
        texts: list[str] = []
        fail_streak = 0
        for i, title in enumerate(titles):
            try:
                # get_pages_extracts résout les redirects : la clé peut différer
                # du titre demandé → on prend le premier extract retourné.
                extracts = self.get_pages_extracts([title])
                extract = next(iter(extracts.values()), None)
                fail_streak = 0
            except (ScrapeError, requests.RequestException) as e:
                fail_streak += 1
                logger.warning(f"Erreur {title} ({fail_streak} consécutives): {e}")
                if fail_streak >= max_consecutive_failures:
                    logger.error("Circuit breaker : trop d'erreurs consécutives, abandon")
                    break
                time.sleep(self.delay)
                continue

            if extract and len(extract) >= min_length:
                texts.append(extract)
            if len(texts) >= 50:
                total += save_text(texts, output_file, min_length=min_length)
                texts = []
                logger.info(f"  [{i + 1}/{len(titles)}] {title} — {total} docs écrits")
            if job is not None:
                job.set_progress((i + 1) / max(len(titles), 1), f"{label} {title} ({i + 1}/{len(titles)})")
            time.sleep(self.delay)

        if texts:
            total += save_text(texts, output_file, min_length=min_length)
        if job is not None:
            job.set_progress(1.0, f"{label}: {total} docs écrits")
        logger.info(f"{label or output_file.name}: {total} nouveaux documents")
        return total

    def scrape_champions(self, limit: int = 50, output_file: Path | None = None) -> int:
        """Scrape les pages de champions (texte brut, dédupliqué)."""
        output_file = Path(output_file) if output_file else (TEXT_DIR / "wiki_champions.txt")
        champions = self.get_champion_list()
        logger.info(f"{len(champions)} champions trouvés")

        titles = champions[:limit]
        extracts = self.get_pages_extracts(titles)
        total = save_text(list(extracts.values()), output_file)
        logger.info(f"{total} nouvelles pages dans {output_file.name} "
                    f"({len(extracts)}/{len(titles)} titles trouvés)")
        return total

    # Pages clés du wiki pour compréhension du jeu.
    # Titres validés contre wiki.leagueoflegends.com le 2025-12-20.
    # Retirés (absents ou <200 cars sur le wiki officiel) : Component item,
    # Epic monsters, Buff monsters, Epic item, Basic item.
    DEEP_PAGES = {
        "runes": [
            "Rune (League of Legends)",
            "List of runes",
            "Precision", "Domination", "Sorcery", "Resolve", "Inspiration",
            "Rune Book",
        ],
        "items": [
            "Item (League of Legends)",
            "List of items",
            "Legendary item", "Mythic item",
            "Consumable item", "Boots",
            "Doran",
        ],
        "spells": [
            "Summoner spell",
            "Flash", "Ignite", "Exhaust", "Heal", "Ghost", "Barrier",
            "Cleanse", "Smite", "Teleport", "Mark", "Dash (spell)",
        ],
        "mechanics": [
            "Terminology (League of Legends)",
            "Gold", "Experience", "Level",
            "Minion", "Turret", "Inhibitor", "Nexus",
            "Dragon", "Baron Nashor", "Rift Herald",
            "Jungle", "Lane", "Vision", "Ward",
            "Death", "Respawn", "Kill", "Assist",
            "Crowd control", "Damage", "Armor", "Magic resistance",
            "Attack speed", "Ability haste", "Critical strike",
            "Life steal", "Omnivamp", "Tenacity", "Slow",
        ],
        "game_modes": [
            "Summoner's Rift", "Howling Abyss",
            "Game mode", "Ranked", "Normal",
            "Arena", "Swarm",
        ],
        "monsters": [
            "Monster",
            "Dragon", "Baron Nashor", "Rift Herald",
            "Blue Sentinel", "Red Brambleback",
            "Gromp", "Raptor", "Wolves", "Krug",
        ],
    }

    def scrape_deep(self, categories: list[str] | None = None, output_dir: Path | None = None) -> int:
        """Scrape les pages clés du wiki (runes, items, mécaniques...)."""
        output_dir = Path(output_dir) if output_dir else TEXT_DIR
        categories = categories or list(self.DEEP_PAGES.keys())
        total = 0

        for category in categories:
            pages = self.DEEP_PAGES.get(category, [])
            if not pages:
                continue
            logger.info(f"\n=== Catégorie: {category} ({len(pages)} pages) ===")
            output_file = output_dir / f"wiki_{category}.txt"
            extracts = self.get_pages_extracts(pages)
            count = save_text(list(extracts.values()), output_file)
            logger.info(f"  → {count} nouvelles pages dans {output_file.name}")
            total += count

        logger.info(f"\nTotal deep scrape: {total} nouvelles pages")
        return total

    def scrape_spells_detailed(self, output_file: Path | None = None, limit: int | None = None) -> int:
        """Scrape les sorts détaillés de chaque champion via Data Dragon.

        Pour chaque champion : nom, description de chaque sort (P, Q, W, E, R),
        coûts, cooldowns, portée, tips.
        """
        output_file = Path(output_file) if output_file else (TEXT_DIR / "wiki_spells_detailed.txt")

        versions = self._get_json("https://ddragon.leagueoflegends.com/api/versions.json", {})
        latest = versions[0]
        champ_list = self._get_json(
            f"https://ddragon.leagueoflegends.com/cdn/{latest}/data/fr_FR/champion.json", {}
        )

        champions = list(champ_list["data"].keys())
        if limit:
            champions = champions[:limit]

        logger.info(f"Scraping des sorts de {len(champions)} champions...")
        texts = []

        for i, champ_id in enumerate(champions):
            try:
                detail = self._get_json(
                    f"https://ddragon.leagueoflegends.com/cdn/{latest}/data/fr_FR/champion/{champ_id}.json",
                    {},
                )
                champ = detail["data"][champ_id]
                name = champ["name"]

                text = f"=== {name} ===\n"
                text += f"Titre: {champ.get('title', '')}\n"
                text += f"Classes: {', '.join(champ.get('tags', []))}\n"
                text += f"Description: {champ.get('blurb', '')}\n"

                passive = champ.get("passive", {})
                if passive:
                    text += f"\nPassif - {passive.get('name', '')}: "
                    text += clean_html(passive.get("description", ""))
                    text += "\n"

                spells = champ.get("spells", [])
                keys = ["Q", "W", "E", "R"]
                for j, spell in enumerate(spells):
                    key = keys[j] if j < len(keys) else f"Sort{j + 1}"
                    text += f"\n{key} - {spell.get('name', '')}: "
                    text += clean_html(spell.get("description", ""))
                    text += f"\n  Coût: {spell.get('cost', [])} | "
                    text += f"Cooldown: {spell.get('cooldownBurn', '')} | "
                    text += f"Portée: {spell.get('rangeBurn', '')}\n"
                    tooltip = clean_html(spell.get("tooltip", ""))
                    if tooltip:
                        text += f"  Détails: {tooltip}\n"

                texts.append(text)
                logger.info(f"  [{i + 1}/{len(champions)}] {name} ({len(spells)} sorts)")

            except (ScrapeError, requests.RequestException, KeyError) as e:
                logger.warning(f"  Erreur {champ_id}: {e}")

            time.sleep(0.3)  # ménage le CDN de Riot

        count = save_text(texts, output_file, min_length=200)
        logger.info(f"{count} champions avec sorts détaillés dans {output_file.name}")
        return count


# ---------------------------------------------------------------------------
# Scraper Reddit (Arctic Shift) — pagination temporelle complète
# ---------------------------------------------------------------------------


class RedditScraper(_BaseScraper):
    """Scraper Reddit via Arctic Shift (archive Pushshift open-source).

    Pagination par curseur temporel : ``after`` est EXCLUSIF (validé en live),
    donc on avance le curseur au ``created_utc`` du dernier élément reçu.
    """

    ARCTIC_URL = "https://arctic-shift.photon-reddit.com/api"
    PAGE_LIMIT = 100  # maximum accepté par l'API

    # ------------------------------------------------------------------
    # Pagination bas niveau
    # ------------------------------------------------------------------

    def iter_comments(
        self,
        subreddit: str,
        after: int | None = None,
        before: int | None = None,
        delay: float | None = None,
        max_pages: int | None = None,
    ) -> Iterator[dict]:
        """Génère les commentaires d'un subreddit, du plus ancien au plus récent.

        Args:
            subreddit: Nom du subreddit (sans « r/ »).
            after: Timestamp UTC exclusif de départ (curseur de reprise).
            before: Timestamp UTC exclusif de fin.
            delay: Délai entre les pages (défaut : self.delay).
            max_pages: Limite de pages (sécurité anti-boucle infinie).

        Yields:
            Dicts normalisés : id, body, score, created_utc, link_id, author.
        """
        delay = self.delay if delay is None else delay
        cursor = after
        seen_ids: set[str] = set()
        page = 0
        stall_count = 0
        empty_retries = 0

        while True:
            page += 1
            if max_pages is not None and page > max_pages:
                logger.warning(f"max_pages={max_pages} atteint sur r/{subreddit}")
                break
            params: dict = {
                "subreddit": subreddit,
                "limit": self.PAGE_LIMIT,
                "sort": "asc",
            }
            if cursor is not None:
                params["after"] = int(cursor)
            if before is not None:
                params["before"] = int(before)

            try:
                data = self._get_json(f"{self.ARCTIC_URL}/comments/search", params)
            except (ScrapeError, requests.RequestException) as e:
                logger.error(f"Arrêt pagination commentaires r/{subreddit}: {e}")
                break

            items = data.get("data") or []
            if not items:
                # Réponse vide transitoire observée en live : une seconde chance
                if empty_retries < 1:
                    empty_retries += 1
                    time.sleep(max(delay, 0.5) * 2)
                    continue
                break
            empty_retries = 0

            new_items = []
            max_created = cursor or 0
            for c in items:
                if not isinstance(c, dict):
                    continue
                cid = str(c.get("id", ""))
                if not cid or cid in seen_ids:
                    continue
                seen_ids.add(cid)
                created = int(c.get("created_utc") or 0)
                max_created = max(max_created, created)
                new_items.append({
                    "id": cid,
                    "body": c.get("body", ""),
                    "score": c.get("score", 0),
                    "created_utc": created,
                    "link_id": c.get("link_id", ""),
                    "author": c.get("author", ""),
                })

            for item in new_items:
                yield item

            # Dernière page si l'API renvoie moins que la limite
            if len(items) < self.PAGE_LIMIT:
                break

            # Anti-boucle : si le curseur n'avance pas, on le force +1 s
            if max_created <= (cursor or 0):
                stall_count += 1
                if stall_count >= 3:
                    logger.warning(f"Curseur bloqué sur r/{subreddit}, arrêt")
                    break
                cursor = (cursor or 0) + 1
            else:
                stall_count = 0
                cursor = max_created

            time.sleep(delay)

    def iter_posts(
        self,
        subreddit: str,
        after: int | None = None,
        before: int | None = None,
        delay: float | None = None,
        max_pages: int | None = None,
    ) -> Iterator[dict]:
        """Génère les posts d'un subreddit, du plus ancien au plus récent.

        Yields:
            Dicts normalisés : id, title, selftext, score, num_comments,
            created_utc, author.
        """
        delay = self.delay if delay is None else delay
        cursor = after
        seen_ids: set[str] = set()
        page = 0
        stall_count = 0
        empty_retries = 0

        while True:
            page += 1
            if max_pages is not None and page > max_pages:
                logger.warning(f"max_pages={max_pages} atteint sur r/{subreddit}")
                break
            params: dict = {
                "subreddit": subreddit,
                "limit": self.PAGE_LIMIT,
                "sort": "asc",
            }
            if cursor is not None:
                params["after"] = int(cursor)
            if before is not None:
                params["before"] = int(before)

            try:
                data = self._get_json(f"{self.ARCTIC_URL}/posts/search", params)
            except (ScrapeError, requests.RequestException) as e:
                logger.error(f"Arrêt pagination posts r/{subreddit}: {e}")
                break

            items = data.get("data") or []
            if not items:
                # Réponse vide transitoire observée en live : une seconde chance
                if empty_retries < 1:
                    empty_retries += 1
                    time.sleep(max(delay, 0.5) * 2)
                    continue
                break
            empty_retries = 0

            new_items = []
            max_created = cursor or 0
            for p in items:
                if not isinstance(p, dict):
                    continue
                pid = str(p.get("id", ""))
                if not pid or pid in seen_ids:
                    continue
                seen_ids.add(pid)
                created = int(p.get("created_utc") or 0)
                max_created = max(max_created, created)
                new_items.append({
                    "id": pid,
                    "title": p.get("title", ""),
                    "selftext": p.get("selftext", ""),
                    "score": p.get("score", 0),
                    "num_comments": p.get("num_comments", 0),
                    "created_utc": created,
                    "author": p.get("author", ""),
                })

            for item in new_items:
                yield item

            if len(items) < self.PAGE_LIMIT:
                break

            if max_created <= (cursor or 0):
                stall_count += 1
                if stall_count >= 3:
                    logger.warning(f"Curseur bloqué sur r/{subreddit}, arrêt")
                    break
                cursor = (cursor or 0) + 1
            else:
                stall_count = 0
                cursor = max_created

            time.sleep(delay)

    # ------------------------------------------------------------------
    # Scraping avec filtres, dédup et checkpoint
    # ------------------------------------------------------------------

    def scrape_subreddit_history(
        self,
        subreddit: str,
        start: int | None = None,
        end: int | None = None,
        *,
        min_score: int = 0,
        min_length: int = 100,
        include_posts: bool = True,
        max_comments: int | None = None,
        output_file: Path | None = None,
        delay: float | None = None,
        resume: bool = True,
        flush_every: int = 500,
    ) -> int:
        """Scrape l'historique d'un subreddit (posts + commentaires) avec reprise.

        Le curseur de pagination est persisté dans ``<output>.checkpoint.json``
        tous les ``flush_every`` textes : en cas d'incident, relancer la même
        commande reprend où elle s'était arrêtée. La dédup cross-run est
        assurée par l'index ``.seen`` de ``save_text``.

        Returns:
            Nombre de nouveaux textes écrits.
        """
        output_file = Path(output_file) if output_file else (TEXT_DIR / f"reddit_{subreddit}.txt")
        delay = self.delay if delay is None else delay
        ckpt = load_checkpoint(output_file) if resume else {}

        total = 0
        buffer: list[str] = []

        def flush() -> None:
            nonlocal total, buffer
            if buffer:
                total += save_text(buffer, output_file, min_length=min_length)
                buffer = []
                save_checkpoint(output_file, {
                    "posts_after": ckpt.get("posts_after"),
                    "comments_after": ckpt.get("comments_after"),
                    "total_written": total,
                })

        # 1) Posts
        if include_posts:
            posts_after = ckpt.get("posts_after") or start
            logger.info(f"Posts r/{subreddit} (after={posts_after})...")
            for post in self.iter_posts(subreddit, after=posts_after, before=end, delay=delay):
                ckpt["posts_after"] = post["created_utc"]
                if post["score"] < min_score:
                    continue
                title = clean_reddit_text(post["title"])
                selftext = clean_reddit_text(post["selftext"])
                text = f"[r/{subreddit}] {title}\n{selftext}".strip()
                if len(text) >= min_length:
                    buffer.append(text)
                if len(buffer) >= flush_every:
                    flush()
            flush()

        # 2) Commentaires (le gros du volume)
        comments_after = ckpt.get("comments_after") or start
        logger.info(f"Commentaires r/{subreddit} (after={comments_after})...")
        seen_comments = 0
        for comment in self.iter_comments(subreddit, after=comments_after, before=end, delay=delay):
            ckpt["comments_after"] = comment["created_utc"]
            seen_comments += 1
            if max_comments is not None and seen_comments > max_comments:
                logger.info(f"Limite max_comments={max_comments} atteinte")
                break
            body = clean_reddit_text(comment["body"])
            if body in ("[deleted]", "[removed]", ""):
                continue
            if is_bot_comment(body):
                continue
            if comment["score"] < min_score:
                continue
            if len(body) < min_length:
                continue
            buffer.append(f"[r/{subreddit} comment] {body}")
            if len(buffer) >= flush_every:
                flush()
                logger.info(f"  r/{subreddit}: {total} textes écrits (curseur={ckpt['comments_after']})")
        flush()
        save_checkpoint(output_file, {
            "posts_after": ckpt.get("posts_after"),
            "comments_after": ckpt.get("comments_after"),
            "total_written": total,
        })
        logger.info(f"r/{subreddit}: {total} nouveaux textes dans {output_file.name}")
        return total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Scraper de ressources LoL")
    parser.add_argument(
        "--source",
        choices=["wiki", "reddit", "deep", "spells", "all"],
        default="all",
        help="Source (deep=pages clés, spells=sorts détaillés Data Dragon)",
    )
    parser.add_argument("--limit", type=int, default=50, help="Nombre de pages wiki")
    parser.add_argument("--subreddit", type=str, default="leagueoflegends", help="Subreddit cible")
    parser.add_argument("--start", type=str, default=None, help="Début (YYYY-MM-DD ou epoch)")
    parser.add_argument("--end", type=str, default=None, help="Fin (YYYY-MM-DD ou epoch)")
    parser.add_argument("--max-comments", type=int, default=None, help="Plafond de commentaires lus")
    parser.add_argument("--min-score", type=int, default=0, help="Score Reddit minimum")
    parser.add_argument("--min-length", type=int, default=100, help="Longueur min d'un texte (cars)")
    parser.add_argument("--no-posts", action="store_true", help="Ne pas scraper les posts Reddit")
    parser.add_argument("--no-resume", action="store_true", help="Ignorer le checkpoint existant")
    parser.add_argument("--output", type=str, default=str(TEXT_DIR), help="Dossier de sortie")
    parser.add_argument("--delay", type=float, default=1.0, help="Délai entre requêtes (s)")
    parser.add_argument(
        "--categories",
        type=str,
        default="",
        help="Catégories deep (runes,items,spells,mechanics,game_modes,monsters)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = parse_date(args.start)
    end = parse_date(args.end)

    objective = f"Scraping {args.source}"
    if args.source in ("reddit", "all"):
        objective += f" r/{args.subreddit}"
        if start:
            objective += f" depuis {args.start}"

    # Registre de jobs (règle projet) : launched_by via env JOB_LAUNCHED_BY
    with track_job(script="data_collection.scrape_lol", objective=objective) as job:
        if args.source in ("wiki", "all"):
            logger.info("=== Scraping LoL Wiki (champions, extracts) ===")
            job.set_message("wiki champions")
            scraper = LoLWikiScraper(delay=args.delay)
            scraper.scrape_champions(
                limit=args.limit,
                output_file=output_dir / "wiki_champions.txt",
            )

        if args.source in ("deep", "all"):
            logger.info("=== Scraping LoL Wiki (deep: runes, items, mécaniques) ===")
            job.set_message("wiki deep")
            scraper = LoLWikiScraper(delay=args.delay)
            cats = args.categories.split(",") if args.categories else None
            scraper.scrape_deep(categories=cats, output_dir=output_dir)

        if args.source in ("spells", "all"):
            logger.info("=== Scraping sorts détaillés (Data Dragon) ===")
            job.set_message("sorts Data Dragon")
            scraper = LoLWikiScraper(delay=0.3)
            scraper.scrape_spells_detailed(
                output_file=output_dir / "wiki_spells_detailed.txt",
                limit=args.limit if args.limit != 50 else None,
            )

        if args.source in ("reddit", "all"):
            logger.info("=== Scraping Reddit (pagination temporelle) ===")
            job.set_message(f"reddit r/{args.subreddit}")
            scraper = RedditScraper(delay=max(args.delay, 1.0))
            scraper.scrape_subreddit_history(
                subreddit=args.subreddit,
                start=start,
                end=end,
                min_score=args.min_score,
                min_length=args.min_length,
                include_posts=not args.no_posts,
                max_comments=args.max_comments,
                output_file=output_dir / f"reddit_{args.subreddit}.txt",
                resume=not args.no_resume,
            )

        # Summary (approximation ; comptage réel : python -m src.data_collection.count_tokens)
        logger.info("\n=== Corpus texte actuel (approx bytes/4) ===")
        total_approx = 0
        for f in sorted(output_dir.glob("*.txt")):
            size = f.stat().st_size
            approx_tokens = size // 4
            total_approx += approx_tokens
            logger.info(f"  {f.name}: {size / 1e6:.1f} MB (~{approx_tokens:,} tokens)")
        logger.info(f"  TOTAL: ~{total_approx:,} tokens (cible: 100M+)")
        logger.info("Comptage réel : python -m src.data_collection.count_tokens")


if __name__ == "__main__":
    main()
