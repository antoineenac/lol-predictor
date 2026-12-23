# Sources de scraping — référence pour le dashboard

> Document de référence unique pour la page « Scraping » du dashboard.
> Chiffres mesurés le **2026-12-20 à 22:37** (corpus en croissance live).
> **Mise à jour 23:55** : `esports_games.txt` archivé (voir Source 4) — le corpus
> actif ne contient plus que Reddit + wiki + Data Dragon.
> Pour rafraîchir les volumes : `python -m src.data_collection.count_tokens`
> (tokenizer Qwen2.5-3B-Instruct, comptage réel).

---

## Source 1 : Wiki LoL officiel (Riot)

| # | Détail |
|---|--------|
| **URL** | `https://wiki.leagueoflegends.com` — API MediaWiki `/api.php` (`action=query&prop=extracts&explaintext=1&redirects=1`), une requête par page (limite `exlimit=1` de l'API) |
| **Contenu** | Texte brut des pages : champions (intro + trivia ; sections « Abilities » vides dans les extracts car templatisées → couvertes par Data Dragon), mécaniques de jeu complètes (Terminology 93K cars, Damage, Crowd control, Slow, Gold, Turret, Jungle, Ward…), runes, items, sorts d'invocateur, modes de jeu, monstres. Zéro boilerplate (vérifié en live) |
| **Volume** | 7 fichiers `wiki_*` ≈ **0,77 MB / ~245 documents / ~201K tokens** : `wiki_champions.txt` 173 docs/68,6K tok · `wiki_mechanics.txt` 29 docs/87,7K · `wiki_spells.txt` 11 docs/6,4K · `wiki_runes.txt` 8 docs/3,6K · `wiki_items.txt` 7 docs/3,7K · `wiki_monsters.txt` 10 docs/12,2K · `wiki_game_modes.txt` 7 docs/19,1K |
| **Format** | `.txt` dans `data/text/`, documents séparés par une ligne délimiteur `<<<DOC>>>`, un fichier par catégorie + sidecars `.seen` (hashes SHA1 anti-doublons) et `.checkpoint.json` |
| **Script** | `src/data_collection/scrape_lol.py` (`LoLWikiScraper.scrape_champions` / `scrape_deep`), orchestré par `scrape_massive.py --wiki` |
| **Usage** | Corpus **DAPT** uniquement (pas les prompts JEV) |

> L'ancien wiki **Fandom** (`leagueoflegends.fandom.com`) est abandonné : pas
> d'extension TextExtracts, HTML `action=parse` plein de boilerplate de
> navigation. Ancien contenu archivé dans `data/text/_archive_fandom/`
> (hors corpus actif).

## Source 2 : Reddit via Arctic Shift

| # | Détail |
|---|--------|
| **URL** | `https://arctic-shift.photon-reddit.com/api` — endpoints `/api/comments/search` et `/api/posts/search`, pagination temporelle (`after`/`before` epoch, `sort=asc`, `limit=100`, `after` exclusif vérifié en live) |
| **Contenu** | Posts (titre + selftext) et commentaires, préfixés `[r/<sub>]` / `[r/<sub> comment]`. Filtres : score ≥ 2, longueur ≥ 100 cars, exclusion `[deleted]`/`[removed]`, bots AutoMod filtrés, entités HTML décodées (`&#x200B;`…) |
| **Subreddits** | Liste **validée par sondes live** (l'archive est partielle) : `summonerschool`, `leagueoflegends`, `lol`, `LeagueofLegendsMeta`, `lolesports`, `aram`, `urf`, `TopLane` (données jusqu'à déc. 2026). **Morts dans l'archive** : TrueLoL (fin 2013), competitivelol (2015), midlane (2016), junglemain / ADCarry / supportmain / LowEloTales / circlejerk (aucune donnée) |
| **Volume** (en cours de collecte) | `reddit_summonerschool.txt` **54,6 MB / ~96 000 docs / 12,5M tokens** (croissance ~5M tokens/h) · `reddit_leagueoflegends.txt` 0,25 MB / 1 343 docs / 59,5K tok (pas encore atteint par le run actuel) · `reddit_LeagueofLegendsMeta.txt` 0,10 MB / 503 docs / 23K tok · `reddit_lol.txt` 0,06 MB / 310 docs / 13,4K tok · `reddit_TopLane.txt` 11 docs. **Total Reddit ≈ 55 MB / ~98K docs / ~12,65M tokens** |
| **Format** | Un `.txt` par subreddit (`reddit_<sub>.txt`) ; documents `<<<DOC>>>` pour le nouveau contenu + préfixe legacy (lignes vides) pour le contenu des runs précédents ; sidecars `.seen` + `.checkpoint.json` (curseurs de pagination pour reprise sur incident) |
| **Script** | `scrape_lol.py` (`RedditScraper.iter_comments` / `iter_posts` / `scrape_subreddit_history`) via `scrape_massive.py --reddit --start 2024-01-01 --loop --interval 3600` |
| **Usage** | Corpus **DAPT** — levier principal vers la cible 100M tokens |

## Source 3 : Data Dragon (Riot)

| # | Détail |
|---|--------|
| **URL** | `https://ddragon.leagueoflegends.com` — `/api/versions.json` puis `/cdn/<version>/data/fr_FR/champion.json` et `/cdn/<version>/data/fr_FR/champion/<id>.json` |
| **Contenu** | `wiki_spells_detailed.txt` = pour chacun des 173 champions : titre, classes, blurb, passif + sorts Q/W/E/R (description nettoyée, coût, cooldown, portée, tooltip) en fr_FR. `champions_data_dragon.txt` = 346 lignes (1 champion/ligne : nom, titre, classes, lore fr). `items_data_dragon.txt` = 820 lignes (1 item/ligne : nom, description, catégories, prix) |
| **Volume** | `wiki_spells_detailed.txt` 0,60 MB / 173 docs / 181,8K tokens · `champions_data_dragon.txt` 0,25 MB / 346 docs / 69,9K tok · `items_data_dragon.txt` 0,28 MB / 820 docs / 87,7K tok. **Total ≈ 1,13 MB / ~1 339 docs / ~339K tokens** |
| **Format** | `<<<DOC>>>` pour `wiki_spells_detailed.txt` ; legacy une-ligne-par-entité pour les deux autres |
| **Script** | `scrape_lol.py` (`LoLWikiScraper.scrape_spells_detailed`) via `scrape_massive.py --wiki`. ⚠️ `champions_data_dragon.txt` et `items_data_dragon.txt` sont **orphelins** : générés par un script ad-hoc d'une session précédente, non versionné dans le repo |
| **Usage** | Corpus **DAPT** |

## Source 4 : `esports_games.txt` — **ARCHIVÉ** (décision 2026-12-20) ⚠️

| # | Détail |
|---|---|
| **Origine** | **Aucun script du repo ne le générait** (fichier orphelin, probable dataset HuggingFace d'une session précédente — mention « dataset HF » dans le docstring de `dapt.py`) |
| **Contenu** | 139 119 lignes, une par match esports, template fixe (« Match de League of Legends esports, patch , tournoi X. TeamA (côté bleu) contre TeamB… Picks/Bans… Le vainqueur est… Durée »). Diversité factuelle réelle (équipes, picks/bans, patches 2018→2025) mais **structure de phrase identique 139 000 fois** |
| **Volume** | 57,68 MB / 139 119 docs / **20,8M tokens** — représentait ~53 % du corpus avec la plus faible diversité |
| **Format** | Legacy, une ligne par match |
| **Script** | Aucun (orphelin) |
| **Décision** | **Archivé le 2026-12-20** dans `data/text/_archive_esports/` (hors corpus DAPT, `dapt.py` ne lit que `data/text/*.txt` à plat). Raisons : poids excessif (53 % du corpus) pour la source la moins diverse, template répétitif, fichier non reproductible. Réversible. Candidate à **régénération propre** (script versionné, templates diversifiés) en Phase 2 de `docs/scraping_plan.md` si besoin. La collecte Reddit compense (~5M tokens/h de meilleure qualité) |
| **Usage** | ~~Corpus DAPT~~ → **hors corpus depuis l'archivage** |

## Source 5 : Patch notes LoL — wiki officiel (ajouté le 2026-12-21)

| # | Détail |
|---|--------|
| **URL** | `https://wiki.leagueoflegends.com/api.php` — énumération `list=allpages&apprefix=V` puis `prop=extracts&explaintext` une page à la fois |
| **Contenu** | Patch notes complets de **426 versions** LoL PC (V0.8.x beta 2011 → V25.x/V26.x 2026) : cosmetics (skins, chromas, prix), équilibrage champions/items/runes/sorts, corrections de bugs. Filtrage LoL PC vs Wild Rift/Legends of Runeterra par regex de titre + vérification du contenu |
| **Volume** | `patchnotes_wiki.txt` : **6,53 MB / 426 documents / 1,86M tokens** (collecté en ~4,5 min le 2026-12-21, zéro erreur) |
| **Format** | `.txt`, documents `<<<DOC>>>` préfixés du titre de version (ex. `V25.10`) + sidecar `.seen` |
| **Script** | `src/data_collection/scrape_patchnotes.py` (`PatchNotesScraper`) — réutilise `_BaseScraper` (retry typé) et `save_text` de `scrape_lol.py`, circuit breaker sur erreurs consécutives, `track_job` |
| **Usage** | Corpus **DAPT**. Source **indépendante d'Arctic Shift** — lancée pendant la panne HTTP 530 de l'API Reddit (2026-12-21) pour maintenir la croissance du corpus |
| **Relance** | `python -m src.data_collection.scrape_patchnotes --delay 0.5` (dédup automatique : un re-run n'ajoute que les nouveaux patchs) |

## Source 6 : Lore & catégories du wiki officiel (ajouté le 2026-12-22)

| # | Détail |
|---|--------|
| **URL** | `https://wiki.leagueoflegends.com/api.php` — énumération `list=search&srsearch=prefix:Universe:` (~2 150 hits) et `list=categorymembers` (avec `cmtype=page` pour exclure fichiers/sous-catégories), puis `prop=extracts` une page à la fois |
| **Contenu** | Lore de Runeterra : régions (Noxus, Demacia, Ionia, Shurima…), factions, champions (`Universe:Gangplank`, `Universe:Kayle`…), cosmologie ; + pages de catégories Lore, Runes, Items, Monsters, Summoner spells, League of Legends |
| **Volume** | **1 942 nouveaux documents / ~9,1 MB / ~2,0M tokens** (run du 2026-12-22 13:14→13:51, zéro erreur) : `wiki_universe.txt` 8,13 MB / 1 811 docs / **1,82M tokens** · `wiki_lore.txt` 25 docs / 13,7K tok · `wiki_mechanics.txt` +76 docs (105 total / 176,5K tok) · `wiki_spells.txt` +24 docs (35 total / 10,2K tok) · runes/items/monsters : compléments mineurs (dédup `.seen` a filtré les pages déjà collectées par DEEP_PAGES) |
| **Format** | `.txt`, documents `<<<DOC>>>` + sidecar `.seen` ; écrits dans les fichiers thématiques existants quand ils existent (dédup intra-fichier) |
| **Script** | `src/data_collection/scrape_wiki_extra.py` (driver à groupes) + méthodes `list_category_members` / `search_prefix` / `scrape_titles` ajoutées à `LoLWikiScraper` (`scrape_lol.py`) ; circuit breaker, `track_job` |
| **Usage** | Corpus **DAPT**. Lancé pendant la panne Arctic Shift (HTTP 500/530) pour maintenir la croissance sur une source fiable |
| **Relance** | `python -m src.data_collection.scrape_wiki_extra --delay 0.4` (dédup automatique) ; `--groups universe,lore` pour un sous-ensemble |

---

## Source 7 : Dumps mensuels Arctic Shift (BitTorrent) — ajouté le 2026-12-22

| # | Détail |
|---|--------|
| **URL** | Dumps mensuels publics d'Arctic Shift sur **Academic Torrents** (liens dans `download_links.md` du repo `ArthurHeitmann/arctic_shift` et page Releases). 32 mois mappés dans `fetch_dump.py` (`KNOWN_DUMPS`), de 2024-04 à 2026-11. Dump 2026-11 : `https://academictorrents.com/details/829bcf9103f6453b9990da01ca48319c79b8c5af` |
| **Contenu** | **Tout Reddit** du mois en JSONL compressé zstandard : `RC_AAAA-MM.zst` (commentaires) + `RS_AAAA-MM.zst` (posts). Le filtrage sur les 8 subreddits LoL ciblés est fait localement en streaming |
| **Volume** | ~72 Go/mois compressé (RC ~55 Go + RS ~17 Go). Yield mesuré sur 2026-11 : RS (posts) = 40,4M lignes lues → **2 414 docs matchés / 2 222 écrits** (~0,4M tokens, dédup cross-source a écarté 192 doublons) ; RC (commentaires) = gros du volume, filtrage en cours au moment de la rédaction |
| **Format** | Fichiers `.zst` dans `data/dumps/<mois>/` (**gitignoré**) ; les documents filtrés rejoignent les `data/text/reddit_<sub>.txt` existants au format `<<<DOC>>>` avec sidecar `.seen` partagé → **dédup cross-source API/dump garantie** (même format de document, mêmes filtres : min_score=2, min_length=100, bots, [deleted]) |
| **Script** | `src/data_collection/fetch_dump.py` (téléchargement BitTorrent via libtorrent, RS priorisé puis RC, `track_job`) + `src/data_collection/filter_dump.py` (streaming zstd→JSONL via zstandard/orjson, checkpoint/reprise `<fichier>.filter_checkpoint.json`, `track_job`) |
| **Usage** | Corpus **DAPT**. Source de secours pendant la panne de l'API Arctic Shift (issue #99 : Reddit bloque l'ingestion, sans ETA de rétablissement). Les checkpoints de l'API ne sont PAS avancés (un dump ne couvre qu'un mois ; la dédup `.seen` absorbe les chevauchements au rétablissement) |
| **Relance** | `python -m src.data_collection.fetch_dump --month 2026-11` puis `python -m src.data_collection.filter_dump --month 2026-11` (reprise automatique sur incident ; `--no-resume` pour re-parser, `--dry-run` pour compter sans écrire) |

---

## Format de stockage global

- `data/text/*.txt` (dossier **gitignoré**)
- Délimiteur de document **`<<<DOC>>>`** (format actuel, non ambigu — corrige un
  bug de dédup où les textes multi-paragraphes étaient dupliqués lors d'une
  ré-initialisation de l'index `.seen`) ; fallback lignes vides pour le format
  legacy. Voir `src/data_collection/corpus.py` (`split_corpus_docs`)
- Sidecars : `.seen` (index SHA1 anti-doublons), `.checkpoint.json` (curseurs
  de pagination)
- Monitoring : `runs/*.json` (registre de jobs → page « Scripts » du dashboard) ;
  les scrapers sont instrumentés avec `track_job` et lancés avec
  `JOB_LAUNCHED_BY`
- Comptage tokens réel : `src/data_collection/count_tokens.py`
  (tokenizer `Qwen/Qwen2.5-3B-Instruct`) ; l'approximation bytes/4
  **sous-estime** d'environ 30 %

## Usage projet global

Tout `data/text/` alimente le **corpus DAPT** (continued pretraining causal LM
de Qwen2.5-3B-Instruct via `src/models/jev/dapt.py`, packing en chunks de
512 tokens) **avant** le fine-tuning JEV. Les prompts JEV viennent des features
de matchs (`data/processed/jev_dataset.jsonl`), **pas** du scraping.

**Cible corpus : 100M tokens** — état au 2026-12-20 22:37 : 114,7 MB /
34,0M tokens réels (34,0 %), croissance ~5M tokens/h via Reddit.
**Après archivage d'`esports_games.txt` (23:55)** : le corpus actif ne contient
plus que Reddit + wiki officiel + Data Dragon (~19M tokens au moment de
l'archivage, en croissance rapide). Les archives (`_archive_fandom/`,
`_archive_esports/`) sont hors corpus et hors comptage.
**État au 2026-12-22 13:54** : **331,6 MB / 78,0M tokens réels (78,0 %)** —
Reddit (leagueoflegends 56,8M + summonerschool 16,9M) + lore wiki (1,82M,
Source 6) + patch notes (1,86M, Source 5) + wiki/Data Dragon. API Arctic Shift
toujours en panne (HTTP 500) depuis le 2026-12-21 ~18:48 (~19 h) ; le scraper
Reddit réessaie toutes les heures en automatique.
**État au 2026-12-22 22:07** : **333,3 MB / 78,4M tokens réels (78,4 %)** —
premier apport du pipeline **dumps (Source 7)** : dump 2026-11 téléchargé par
BitTorrent (~72 Go), posts (RS) filtrés → +2 222 docs (~0,4M tokens, dont
premiers documents pour r/urf et r/TopLane) ; commentaires (RC) en cours de
téléchargement/filtrage. L'API reste en panne (confirmé externe : issue #99,
« Reddit started blocking something », sans ETA).
**État au 2026-12-23 16:11** : **451,0 MB / 105,6M tokens réels (105,6 %)** —
🎯 **cible 100M atteinte et dépassée**. Pipeline dumps (Source 7) exécuté le
2026-12-23 de 11:17 à 16:06 (~4 h 49) : 4 mois filtrés (2026-10, 2026-09,
2026-08, 2026-07, les plus récents d'abord) via `dump_pipeline.py` —
téléchargement BitTorrent (~308 Go au total, chaque dump supprimé après
filtrage validé), filtres RS+RC avec pré-filtre regex, comptage tokens réel
entre chaque mois, arrêt automatique à la cible. Progression : 84,3M →
90,5M (2026-10) → 94,8M (2026-09) → 99,3M (2026-08) → **105,6M (2026-07)**.
Yield par mois : 4,2 à 6,3M tokens. Vérification indépendante par
`count_tokens` : 105 599 841 tokens confirmés. Répartition finale :
leagueoflegends 80,5M · summonerschool 16,9M · aram 2,1M · lol 1,2M ·
lolesports 0,56M · wiki/patchnotes/Data Dragon ~4,4M · urf/Meta/TopLane
~40K. L'API Arctic Shift reste en panne (HTTP 500) ; le scraper API
continue ses retries horaires (reprise auto + dédup `.seen` si rétablissement).
Checkpoints des dumps archivés dans `data/dumps/_checkpoints_archive/`.
