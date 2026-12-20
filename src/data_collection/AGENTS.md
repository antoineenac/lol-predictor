# AGENTS.md — src/data_collection/

> En complément du `AGENTS.md` racine. Spécificités de l'API Riot.

## Règles impératives

- **Résolution pseudo = Account-V1** (`get_puuid_by_riot_id("Pseudo#TAG")`).
  Ne jamais utiliser `get_summoner_by_name` (403 pour les nouvelles apps).
- **Schemas Pydantic tolérants** : Riot retire des champs pour privacy
  (`id`, `accountId`, `name`, `leagueId`, `summonerId`...). Tout nouveau champ
  de réponse API doit être **optionnel** dans les DTO. Valider contre une vraie
  réponse API avant de durcir un schema.
- **Rate limiting** : le client ajuste sur le ratio le plus strict des headers
  Riot, borné à 20 req/s. Ne pas augmenter cette borne sans raison.
- **Pas de double appel API** : `process_match` retourne les PUUIDs participants
  pour éviter de re-télécharger un match déjà fetché.
- **Checkpoint** : toute collecte longue doit sauvegarder `checkpoint.json`
  (reprise sur incident). Ne pas casser ce mécanisme.
- **Store d'enrichissement** : `data/raw/enrichment.db` (SQLite incrémental via
  `EnrichmentStore`) remplace l'ancien `enrichment_cache.json` monolithique.
  Ne pas réintroduire de cache réécrit en entier à chaque batch. L'ancien
  fichier JSON est migré automatiquement au premier run puis supprimable.
- **Enrichissement orienté complétude** : `enrich_players` fetch les joueurs
  **groupés par match** (matchs récents d'abord) et génère les contextes
  **au fil de l'eau** dès qu'un match a ses 10 joueurs enrichis. Ne pas
  revenir à un fetch en ordre quelconque + génération en fin de run.
- **Dédup summoners persistante** : `processed_summoner_puuids` dans
  `checkpoint_fast.json` empêche de requêter deux fois le même PUUID, même
  entre deux runs. Ne pas le retirer.
- **File BFS bornée** : `--max-queue-size` (défaut 20000) dans `collect_fast`.
  Ne pas laisser la file d'exploration exploser.

## Conventions

- Erreurs typées (`ForbiddenError`, `NotFoundError`, `RateLimitError`...) :
  les utiliser dans les `except`, pas des `except Exception` génériques sauf
  en dernier filet avec log explicite.
- Stockage brut dans `data/raw/matches/` et `data/raw/players/` (gitignoré).
- La collecte récursive explore les participants des matchs : surveiller la
  taille de la file pour ne pas partir en exploration infinie.

## Tester sans clé API

Les tests unitaires mockent les réponses (`tests/test_riot_client.py`).
Pour un test live, utiliser un script temporaire HORS du repo (ne jamais
écrire la clé en dur dans un fichier versionné).
