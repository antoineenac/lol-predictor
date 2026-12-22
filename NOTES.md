# Notes & Targets — LoL Predictor

## Targets de volume de données (DAPT / Pre-training)

D'après la littérature (Gururangan et al. 2020, "Don't Stop Pretraining") —
nuance : l'article montre des gains DAPT même avec des corpus bien plus petits.
Pour un domaine étroit (LoL) sur un 3B, **100M tokens dédupliqués de qualité**
est la cible figée (1B en stretch goal, coût compute ~plusieurs jours).

| Cible | Volume cible | Volume actuel (tokenizer réel) | Gap |
|-------|-------------|-------------------------------|-----|
| **DAPT texte LoL** | **100M tokens** | **23.8M tokens** | **~4.2x** |
| **JEV Fine-tuning** | 10M–50M tokens | 16.4M tokens | OK (dans la fourchette) |

> Comptage réel avec le tokenizer Qwen2.5-3B-Instruct :
> `python -m src.data_collection.count_tokens` (stats : `data/text/corpus_stats.json`).
> L'ancienne approximation bytes/4 **sous-estimait** (17.2M vs 23.8M réels).

### État actuel du corpus texte (data/text/) — comptage tokenizer réel 2025-12-20

| Fichier | Tokens | Remarque |
|---------|--------|----------|
| ~~esports_games.txt~~ | ~~20.81M~~ | **ARCHIVÉ 2026-12-20** dans `data/text/_archive_esports/` (hors corpus) — template répétitif, orphelin, 53% du corpus pour la moins diverse des sources |
| wiki_champions.txt | 1.88M | Ancienne version Fandom : boilerplate + doublons (672 lignes/364 uniques). À régénérer avec le nouveau scraper (wiki officiel) |
| wiki_spells_detailed.txt | 0.37M | Data Dragon, propre |
| patchnotes_wiki.txt | 1.86M | **NOUVEAU 2026-12-21** — 426 patch notes du wiki officiel (V0.8 beta 2011 → V26.x), source indépendante d'Arctic Shift |
| wiki_universe.txt | 1.82M | **NOUVEAU 2026-12-22** — 1 811 pages de lore Runeterra (régions, factions, champions) via prefix:Universe: |
| wiki_lore.txt + catégories | ~0.2M | **NOUVEAU 2026-12-22** — Category:Lore/Runes/Items/Monsters/Spells/LoL (+131 docs dans les fichiers thématiques) |
| wiki_mechanics.txt | 0.25M | Ancienne version Fandom |
| items_data_dragon.txt | 88K | |
| wiki_monsters.txt | 84K | |
| champions_data_dragon.txt | 70K | |
| wiki_spells.txt | 63K | |
| reddit_summonerschool.txt | 40K | Ancienne collecte (scraper cassé à l'époque) |
| wiki_game_modes.txt | 33K | |
| wiki_runes.txt | 33K | |
| reddit_leagueoflegends.txt | 20K | |
| reddit_lol.txt | 13K | |
| wiki_items.txt | 11K | |
| reddit_LeagueofLegendsMeta.txt | 278 | Quasi vide — preuve que l'ancien scraper Reddit ne fonctionnait pas |
| 10 autres fichiers reddit_*.txt | 0 | Vides |
| **Total** | **23.76M** | **23.8% de la cible 100M** |

### Progression vers la target

```
[██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 23.8M / 100M tokens (23.8%)
```

### Sources à scraper pour atteindre 100M+ tokens

| Source | Potentiel | Priorité | Statut |
|--------|-----------|----------|--------|
| Reddit (Arctic Shift) — commentaires paginés par subreddit | ~50–100M tokens | **Haute** | ✅ Scraper réécrit (Phase 1), validé en live |
| Wiki officiel Riot (wiki.leagueoflegends.com) — extracts | ~2–5M tokens | Haute | ✅ Scraper basculé dessus (Fandom n'a pas TextExtracts) |
| Patch notes archives (Riot) | ~1–5M tokens | Moyenne | ⬜ Phase 2 |
| Liquipedia (API officielle) | ~500K–2M tokens | Moyenne | ⬜ Phase 2 |
| esports_games régénéré (script versionné) | ~20M tokens | Basse | ⬜ Phase 2 (archivé en attendant) |

Voir `docs/scraping_plan.md` pour le plan complet et les commandes.

## État du pipeline JEV

| Composant | Statut |
|-----------|--------|
| Collecte (collect_fast.py) | ✅ Prêt, checkpoint/reprise |
| Enrichissement (enrich_players.py) | ✅ Prêt, cache disque |
| Pipeline features (pipeline.py) | ✅ Prêt, filtre --min-rank |
| Export JEV (encoder.py) | ✅ Prêt |
| Fine-tuning (finetune.py) | ✅ Prêt, LoRA float16, checkpoint/reprise |
| DAPT (dapt.py) | ✅ Prêt, checkpoint/reprise, **packing** (plus de troncature à 512 tokens) |
| Scraping web | ✅ **Réécrit** (2025-12-20) : dédup `.seen`, checkpoints, Reddit paginé, wiki officiel extracts |

## Données actuelles

| Métrique | Valeur |
|----------|--------|
| Matchs collectés | ~29 000 |
| Joueurs en cache enrichissement | ~12 000 |
| Fichiers players générés | 6 140 |
| Dataset JEV | 29 154 exemples, 16.4M tokens |

## Décisions figées

- Modèle : Qwen2.5-3B-Instruct en LoRA float16 (pas QLoRA — bitsandbytes/triton KO sur Windows)
- Transformers 4.48.0 (évite le kernels hub qui nécessite triton)
- PEFT 0.14.0 (disable_adapter_layers en appel direct, pas context manager)
- Loss JEV : listwise sur verbaliseurs " blue"/" red" + pénalité KL
- Padding à gauche pour le dataset JEV
- Split temporel (pas aléatoire)
- Filtre rang : --min-rank MASTER disponible dans le pipeline
