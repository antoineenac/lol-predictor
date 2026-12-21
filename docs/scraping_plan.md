# Plan Scraping & Corpus DAPT — Atteindre 100M tokens

> Analyse du code de scraping existant, critique de la cible en tokens, et plan
> d'action. Décision du 2025-12-20 : implémenter les phases 0 + 1.

---

## 1. État des lieux (mesuré)

Corpus `data/text/` au 2025-12-20 (approximation bytes/4, à remplacer par un
comptage tokenizer réel — Phase 0.1) :

| Fichier | Taille | ~Tokens | Part |
|---|---|---|---|
| esports_games.txt | 57,7 MB | 14,4M | 84 % |
| wiki_champions.txt | 7,4 MB | 1,9M | 11 % |
| wiki_* (6 fichiers) | 3,1 MB | 0,8M | 5 % |
| reddit_* (3 fichiers) | 0,26 MB | 65K | <0,5 % |
| data_dragon (2) | 0,5 MB | 0,13M | <1 % |
| **Total** | **69 MB** | **~17,2M** | cible : 100M |

## 2. Critique du code existant

1. **Scraping Reddit cassé en pratique** : `get_subreddit_posts` cappe `limit`
   à 100 sans pagination (alors que 500 est demandé), commentaires récupérés
   post par post (lent), erreurs avalées par `except Exception: return []`.
   Résultat : 65K tokens collectés. Or l'API Arctic Shift supporte
   `comments/search` par subreddit + fenêtres temporelles `after`/`before`
   (validé en live : archive depuis fin 2014, ~212 caractères/commentaire).
2. **Doublons** : `save_text` en mode append → `wiki_champions.txt` a 672
   lignes dont 364 uniques. La boucle `--loop` aggrave le problème. Aucun
   checkpoint (convention AGENTS.md non respectée).
3. **Boilerplate wiki** : `clean_html` en regex laisse la navigation Fandom.
   L'API MediaWiki `prop=extracts&explaintext` renvoie du texte brut propre.
4. **`dapt.py` perd le corpus** : `LoLTextDataset` tronque chaque ligne à 512
   tokens ; une page wiki = une ligne → l'essentiel n'est jamais vu. Il faut
   du packing (concaténer puis découper en chunks).
5. **Comptage approximatif** (bytes/4) et incohérent avec NOTES.md (20,8M
   annoncés vs 14,4M mesurés pour esports_games).
6. **esports_games.txt non reproductible** : aucun script versionné ne le
   génère ; template répétitif (139K lignes quasi identiques, champ `patch`
   vide). Diversité effective quasi nulle malgré 84 % du volume brut.
7. **Zéro test** sur le code de scraping.

## 3. Critique de la cible 100M–1B tokens

- Gururangan et al. 2020 (« Don't Stop Pretraining ») montre que le DAPT
  apporte des gains **même avec des corpus bien plus petits**. Pour un domaine
  étroit (LoL) sur un modèle 3B, **100M tokens dédupliqués de qualité est déjà
  ambitieux** ; 1B est probablement overkill (compute : ~100M tokens en LoRA
  fp16 ≈ une nuit sur GPU laptop ; 1B ≈ plusieurs jours).
- Le problème est la **diversité effective**, pas le volume brut : 84 % du
  corpus actuel est un template répété 139K fois.
- Risque qualité : Reddit non filtré (memes, toxicité) peut dégrader le
  modèle → filtres score/longueur indispensables.
- **Décision recommandée** : figer la cible à **100M tokens dédupliqués de
  qualité**, 1B en stretch goal.

## 4. Plan d'action

### Phase 0 — Fondations (fiabilité & mesure) — ✅ faite (2025-12-20)

| # | Tâche | Fichier | Statut |
|---|-------|---------|--------|
| 0.1 | Comptage tokens réel (tokenizer Qwen2.5) | `src/data_collection/count_tokens.py` | ✅ 23.76M tokens réels (bytes/4 sous-estimait : 17.2M) |
| 0.2 | `save_text` : dédup par hash (index `.seen`) + checkpoint, fin de l'append aveugle | `scrape_lol.py` | ✅ y compris initialisation de l'index depuis l'ancien corpus |
| 0.3 | Wiki via `prop=extracts&explaintext` | `scrape_lol.py` | ✅ **basculé sur le wiki officiel Riot** (voir constats ci-dessous) |
| 0.4 | Packing dans `LoLTextDataset` | `src/models/jev/dapt.py` | ✅ chunks de 512 tokens, aucun token perdu, `array('i')` compact |
| 0.5 | Tests unitaires scrapers + dataset | `tests/test_scraping.py`, `tests/test_dapt.py` | ✅ 43 nouveaux tests, 125/125 verts |

**Constats live wiki (2025-12-20) :**
- Le wiki **Fandom n'a pas l'extension TextExtracts** (`prop=extracts` refusé) ;
  son HTML `action=parse` est plein de boilerplate. → abandonné.
- Le **wiki officiel Riot** (wiki.leagueoflegends.com) a TextExtracts et
  renvoie du texte brut propre (zéro boilerplate vérifié), mais **limite les
  extracts d'articles entiers à 1 par requête** (« exlimit lowered to 1 ») →
  une requête par page (~250 pages ≈ 2–4 min).
- Couverture validée : 173 champions (noms Data Dragon) + ~70 pages de
  mécanique. « Terminology (League of Legends) » fait 93K caractères à lui
  seul. Retirés de DEEP_PAGES (absents/trop courts) : Component item,
  Epic monsters, Buff monsters, Epic item, Basic item.
- Limite connue : les sections « Abilities » des pages champions sont vides
  dans les extracts (templatisées) → Data Dragon reste la source pour les
  sorts détaillés (`scrape_spells_detailed`).

### Phase 1 — Reddit, levier principal (objectif ~60–80M tokens) — ✅ faite (2025-12-20)

| # | Tâche | Détail | Statut |
|---|-------|--------|--------|
| 1.1 | `comments/search` par subreddit + fenêtres `after`/`before` | pagination complète, curseur persisté (`.checkpoint.json`) | ✅ validé en live : `after` exclusif, `sort=asc` |
| 1.2 | Retry tenacity + erreurs typées | 429/5xx/timeout retryables, 4xx non retryable | ✅ |
| 1.3 | Filtres qualité | score min, longueur min, `[deleted]`/`[removed]`, **entités HTML décodées**, **bots AutoMod filtrés**, dédup `.seen` | ✅ |
| 1.4 | Subs prioritaires | leagueoflegends, summonerschool, LeagueofLegendsMeta, TrueLoL, competitivelol + rôles | ✅ dans `scrape_massive.py` |

Validation live : 300 commentaires de r/summonerschool en ~9 s, reprise sur
incident vérifiée (curseur repris), zéro doublon (index `.seen` = texts écrits).
Math confirmée : ~50–60 tokens/commentaire brut → 1M commentaires ≈ 50–60M tokens.

Math : ~50–60 tokens/commentaire → 1M commentaires ≈ 50–60M tokens.
6–12 mois d'archive sur 5–8 subs suffisent.

### Phase 2 — Sources qualité complémentaires (~10–20M tokens) — 🟡 en cours

- ~~Patch notes officielles (archive Riot / wiki)~~ → **✅ fait (2026-12-21)** :
  `src/data_collection/scrape_patchnotes.py` scrape les ~700 pages de versions
  du wiki officiel (V1.0.0.120 → V25.x, filtrage LoL PC vs Wild Rift/LoR),
  lancée pendant la panne Arctic Shift. Volume mesuré dans
  `docs/scraping_sources.md` (Source 5).
- Wiki complet par catégories via API MediaWiki (lore, mécaniques, esports)
- Liquipedia via son API officielle (respect ToS)
- Régénérer `esports_games.txt` via script versionné (patch rempli, templates
  diversifiés) ou le laisser archivé (`_archive_esports/`)

### Phase 3 — Gestion de corpus — à faire

- Manifeste par source (tokens réels, nb docs, date)
- Dédup inter-sources, split train/valid pour mesurer la perplexité DAPT
- Pondération par source dans `dapt.py`

## 5. Trajectoire vers 100M

```
Existant nettoyé/dédupliqué   ~5–8M   (esports template pondéré faible)
Reddit (Phase 1)              ~60–80M
Wiki + patch notes + liquipedia ~10–20M  (Phase 2)
-----------------------------------------------------
Total visé                    ~80–100M+ tokens
```

## 6. Commandes

```bash
# Comptage réel du corpus
python -m src.data_collection.count_tokens

# Scraping Reddit paginé (fenêtre temporelle)
python -m src.data_collection.scrape_lol --source reddit \
    --subreddit leagueoflegends --start 2024-01-01 --end 2024-06-30

# Scraping massif multi-subreddits avec checkpoint/reprise
python -m src.data_collection.scrape_massive --reddit --start 2024-01-01

# Tests
pytest tests/ -q
```
