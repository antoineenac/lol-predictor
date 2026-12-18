# Guide — Clé API Riot Games

> Comment obtenir et configurer ta clé API pour collecter les données LoL.

---

## Étape 1 — Créer un compte Riot Games

1. Va sur [developer.riotgames.com](https://developer.riotgames.com)
2. Clique sur **"Sign In"** en haut à droite
3. Connecte-toi avec ton **compte Riot Games** (celui que tu utilises pour jouer à LoL)
   - Si tu n'en as pas, crées-en un sur [signup.leagueoflegends.com](https://signup.leagueoflegends.com)

---

## Étape 2 — Créer une application (générer la clé API)

1. Une fois connecté, va sur le **Dashboard** : [developer.riotgames.com/dashboard](https://developer.riotgames.com/dashboard)
2. Clique sur **"Register Project"** ou **"Create App"**
3. Remplis le formulaire :
   - **Project name** : `LoL Match Predictor` (ou ce que tu veux)
   - **Description** : `Personal ML project - match outcome prediction`
   - **Product** : sélectionne les APIs dont tu as besoin (coche toutes celles de LoL)
4. Valide → tu obtiens ta **clé API de développement**

---

## Étape 3 — Comprendre les limites de la clé de dev

| Limite | Valeur | Signification |
|--------|--------|---------------|
| **Requêtes/seconde** | 20 req/s | Tu dois espacer tes appels |
| **Requêtes/jour** | ~10 000 req/jour | Suffisant pour ~500-1000 matchs/jour |
| **Durée** | Expire régulièrement | À régénérer depuis le dashboard |

> ⚠️ La clé de dev est parfaite pour apprendre et prototyper. Pour un usage intensif, il faudra demander une clé **permanente** (voir plus bas).

---

## Étape 4 — Configurer la clé dans le projet

### Option A — Fichier `.env` (recommandé)

Crée un fichier `.env` à la racine du projet :

```bash
# .env
RIOT_API_KEY=RGAPI-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
RIOT_REGION=EUW1
RIOT_PLATFORM=euw1
```

> ⚠️ **Ne jamais committer ce fichier !** Il est déjà dans `.gitignore`.

### Option B — Variable d'environnement système

**Windows (PowerShell)** :
```powershell
$env:RIOT_API_KEY = "RGAPI-xxxx-xxxx-xxxx-xxxx"
```

**Windows (persistant)** :
```powershell
[Environment]::SetEnvironmentVariable("RIOT_API_KEY", "RGAPI-xxxx", "User")
```

**Linux/Mac** :
```bash
export RIOT_API_KEY="RGAPI-xxxx-xxxx-xxxx-xxxx"
# Ajouter dans ~/.bashrc ou ~/.zshrc pour persistance
```

---

## Étape 5 — Tester que ça marche

Une fois Python installé, teste avec ce snippet :

```python
import os
import requests

API_KEY = os.getenv("RIOT_API_KEY")
HEADERS = {"X-Riot-Token": API_KEY}

# Test : infos d'un summoner (remplace par ton pseudo)
response = requests.get(
    "https://euw1.api.riotgames.com/lol/summoner/v4/summoners/by-name/TON_PSEUDO",
    headers=HEADERS
)

if response.status_code == 200:
    print("✅ Clé API valide !")
    print(response.json())
elif response.status_code == 403:
    print("❌ Clé API invalide ou expirée")
elif response.status_code == 404:
    print("❌ Summoner introuvable (vérifie le pseudo)")
else:
    print(f"❌ Erreur {response.status_code}: {response.text}")
```

---

## Étape 6 — Passer en production (clé permanente)

Quand ton projet tourne bien et que tu as besoin de plus de requêtes :

1. Retourne sur [developer.riotgames.com/dashboard](https://developer.riotgames.com/dashboard)
2. Clique sur ton projet → **"Register for Production"**
3. Remplis le formulaire :
   - Décris ton projet en détail
   - Explique comment tu respectes les [ToS de Riot](https://www.riotgames.com/en/terms-of-service)
   - Fournis un lien vers ton repo GitHub (public) ou une démo
4. Riot examine ta demande (quelques jours à quelques semaines)
5. Si accepté → clé permanente avec des limites plus élevées

### Bonnes pratiques pour être accepté
- ✅ Avoir un repo GitHub public bien documenté
- ✅ Montrer que tu caches les données (pas de requêtage abusif)
- ✅ Respecter les rate limits
- ✅ Ne pas utiliser les données à des fins commerciales sans accord
- ✅ Mentionner Riot Games dans les credits

---

## Endpoints utiles — Référence rapide

### Match-V5 (détails des matchs)
```
GET /lol/match/v5/matches/{matchId}
GET /lol/match/v5/matches/by-puuid/{puuid}/ids
```
→ Récupère : champions joués, KDA, items, winner, durée, etc.

### Summoner-V4 (infos joueur)
```
GET /lol/summoner/v4/summoners/by-puuid/{puuid}
GET /lol/summoner/v4/summoners/by-name/{summonerName}
```
→ Récupère : niveau, id, puuid

### League-V4 (rang/elo)
```
GET /lol/league/v4/entries/by-puuid/{puuid}
```
→ Récupère : tier (IRON, GOLD...), rank (IV, III...), LP, winrate

### Champion-Mastery-V4 (expérience champion)
```
GET /lol/champion-mastery/v4/champion-masteries/by-puuid/{puuid}
GET /lol/champion-mastery/v4/champion-masteries/by-puuid/{puuid}/by-champion/{championId}
```
→ Récupère : niveau de mastery, points, dernier jeu

---

## Régions — Reference

| Plateforme | Region | URL API |
|------------|--------|---------|
| EUW | EUW1 | `euw1.api.riotgames.com` |
| EUNE | EUN1 | `eun1.api.riotgames.com` |
| NA | NA1 | `na1.api.riotgames.com` |
| KR | KR | `kr.api.riotgames.com` |

Pour le routing **Match-V5**, utilise les clusters régionaux :
| Cluster | Plateformes |
|---------|-------------|
| `europe` | EUW, EUNE, TR, RU |
| `americas` | NA, BR, LAN, LAS, OCE |
| `asia` | KR, JP |
| `sea` | SEA |

Exemple d'URL Match-V5 :
```
https://europe.api.riotgames.com/lol/match/v5/matches/EUW1_1234567890
```

---

## Sécurité

- 🔒 **Ne jamais** partager ta clé API publiquement
- 🔒 **Ne jamais** la committer dans Git
- 🔒 Utiliser `.env` + `.gitignore`
- 🔒 Régénérer la clé si elle fuite accidentellement

---

## Ressources

- [Portal développeur Riot](https://developer.riotgames.com/)
- [Documentation des APIs](https://developer.riotgames.com/apis)
- [Riot Games API Policy](https://www.riotgames.com/en/terms-of-service)
- [Data Dragon (assets statiques)](https://developer.riotgames.com/docs/lol#data-dragon)

---

*Une fois ta clé obtenue, configure-la dans `.env` et on passe à la collecte de données !*
