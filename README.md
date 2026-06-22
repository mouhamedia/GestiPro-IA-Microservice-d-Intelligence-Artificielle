# GestiPro IA — Microservice d'Intelligence Artificielle

Microservice FastAPI autonome qui enrichit la plateforme GestiPro (ERP/CRM PME) avec quatre capacités IA : prédiction des ventes, recommandation de produits, analyse KPI et suggestion de devis par traitement du langage naturel.

---

## Vue d'ensemble

```
Laravel (port 8000) ──── X-API-KEY ───► FastAPI IA (port 8001)
                                              │
                                    ┌─────────┼─────────┐
                                 MySQL DB   Models    Demo data
                                (gestipro)  (.pkl)   (fallback)
```

Le service se connecte à la base MySQL de GestiPro. Si la base est inaccessible ou vide, il bascule automatiquement sur des données de démonstration réalistes avec saisonnalité, ce qui permet de tester sans base de données.

---

## Fonctionnalités IA

### 1. Prédiction des ventes — `POST /api/predictions`

**Algorithmes :** Random Forest + ARIMA(1,1,1) + régression linéaire (fallback)

Prédit le chiffre d'affaires d'un produit sur trois horizons temporels à partir de l'historique des 24 derniers mois.

**Logique de sélection d'algorithme :**
- >= 12 points de données mensuels → **ARIMA** (série longue, capture la tendance et la saisonnalité)
- < 12 points → **Random Forest** avec features de lag (série courte, capture les motifs non-linéaires)
- Série trop courte → **régression linéaire** simple

**Sorties :**
| Champ | Description |
|---|---|
| `predictions_7j` | Ventes estimées sur les 7 prochains jours |
| `predictions_30j` | Ventes estimées sur les 30 prochains jours |
| `predictions_90j` | Ventes estimées sur les 90 prochains jours |
| `tendance` | `hausse` / `stable` / `baisse` (seuil ±5 %) |
| `confiance` | Score 0.4–0.99 inversement proportionnel au coefficient de variation |

```json
// Requête
{ "entreprise_id": 1, "produit_id": 3, "periode": 30 }

// Réponse
{
  "predictions_7j": 245.50,
  "predictions_30j": 1052.00,
  "predictions_90j": 3180.75,
  "tendance": "hausse",
  "confiance": 0.82
}
```

---

### 2. Recommandation de produits — `POST /api/recommendations`

**Algorithme :** Filtrage collaboratif par TruncatedSVD + similarité cosinus

Recommande des produits non encore achetés par un client en analysant les comportements d'achat de tous les clients de l'entreprise sur les 12 derniers mois.

**Logique :**
1. Construit une matrice client × produit (quantités achetées)
2. Réduit la dimensionnalité via SVD pour extraire les préférences latentes
3. Calcule la similarité cosinus entre le profil du client cible et chaque produit
4. Exclut les produits déjà achetés et retourne le top N
5. Fallback par popularité si la matrice est trop petite ou si le SVD échoue

```json
// Requête
{ "entreprise_id": 1, "client_id": 5, "limit": 3 }

// Réponse
{
  "produits_recommandes": [
    { "produit_id": 4, "nom": "Module Delta", "score": 0.8912 },
    { "produit_id": 2, "nom": "Service Beta", "score": 0.7634 },
    { "produit_id": 5, "nom": "Option Epsilon", "score": 0.6201 }
  ]
}
```

---

### 3. Analyse KPI — `POST /api/analyse`

**Algorithme :** Agrégations pandas/numpy sur les commandes et devis de la période

Calcule les indicateurs de performance clés d'une entreprise et détecte les produits en rupture de stock imminente.

**KPIs calculés :**

| Indicateur | Formule |
|---|---|
| Taux de conversion | `devis acceptés / total devis × 100` |
| Panier moyen | `montant total / nombre de commandes` |
| Délai de paiement moyen | Moyenne des délais depuis les devis |
| Top 10 produits | Classement par quantité vendue |
| Alertes stock | Produits dont `stock_actuel <= stock_minimum` |

```json
// Requête
{ "entreprise_id": 1, "periode": 90 }

// Réponse
{
  "taux_conversion": 42.5,
  "panier_moyen": 318.75,
  "delai_paiement_moyen": 28.3,
  "top_produits": [
    { "produit_id": 1, "nom": "Produit Alpha", "quantite_vendue": 540 }
  ],
  "alertes_stock": [
    { "produit_id": 2, "nom": "Service Beta", "stock_actuel": 5, "stock_minimum": 10 }
  ]
}
```

---

### 4. Suggestion de devis par NLP — `POST /api/devis/suggestion`

**Algorithme :** TF-IDF (unigrammes + bigrammes) + similarité cosinus

L'utilisateur décrit son besoin en langage naturel. Le service trouve les produits du catalogue les plus pertinents selon la similarité sémantique entre la description et les fiches produits.

**Logique :**
1. Nettoie et normalise les textes (minuscules, suppression ponctuation, stopwords)
2. Vectorise le corpus produits + la requête avec TF-IDF (max 5 000 features)
3. Calcule la similarité cosinus entre la requête et chaque produit
4. Filtre optionnellement par `budget_max`
5. Retourne le top 5 des produits les plus pertinents (score > 0)

```json
// Requête
{
  "entreprise_id": 1,
  "description_texte": "je cherche une solution pour gérer mon stock et mes inventaires",
  "budget_max": 200.0
}

// Réponse
{
  "produits_suggeres": [
    { "produit_id": 1, "nom": "Produit Alpha", "prix": 49.99, "score": 0.7821 },
    { "produit_id": 3, "nom": "Pack Gamma", "prix": 199.50, "score": 0.4103 }
  ]
}
```

---

## Architecture technique

```
fastapi/
├── main.py                     # Point d'entrée, CORS, middlewares, routers
├── middleware/
│   └── api_key_auth.py         # Auth X-API-KEY sur toutes les routes /api/*
├── routes/
│   ├── prediction.py           # POST /api/predictions
│   ├── recommandation.py       # POST /api/recommendations
│   └── analyse.py              # POST /api/analyse  +  POST /api/devis/suggestion
├── services/
│   ├── prediction_service.py   # Logique ARIMA + Random Forest
│   ├── recommandation_service.py # Logique SVD + cosinus
│   └── analyse_service.py      # Logique KPI + TF-IDF
├── schemas/                    # Modèles Pydantic (validation I/O)
├── utils/
│   ├── data_loader.py          # Requêtes MySQL + données démo (fallback)
│   └── preprocessor.py         # Features lag/temporelles, interpolation, nettoyage texte
├── models/                     # Fichiers .pkl (créés automatiquement au premier appel)
│   ├── random_forest.pkl
│   ├── svd_model.pkl
│   └── tfidf_vectorizer.pkl
└── tests/                      # 21 tests pytest (prediction, recommandation, analyse)
```

**Stack :** Python 3.14 · FastAPI · Uvicorn · scikit-learn · statsmodels · pandas · numpy · NLTK · pymysql

---

## Sécurité

Toutes les routes `/api/*` sont protégées par un middleware de clé API :

```
X-API-KEY: <FASTAPI_SECRET_KEY>
```

Routes publiques (sans auth) : `/`, `/health`, `/docs`, `/redoc`, `/openapi.json`

---

## Persistance des modèles

Les modèles ML sont entraînés à la première requête et sauvegardés en `.pkl` dans `models/`. Les appels suivants rechargent le fichier existant. Si un `.pkl` est corrompu, le modèle est ré-entraîné automatiquement.

---

## Installation et démarrage

```bash
cd "fastapi/"
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# Configurer .env
cp .env.example .env   # renseigner DB_HOST, DB_NAME, DB_USER, DB_PASSWORD, FASTAPI_SECRET_KEY

# Lancer le serveur
.venv/bin/uvicorn main:app --reload --port 8001
```

Documentation interactive disponible sur `http://localhost:8001/docs`

---

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

21 tests couvrant les quatre endpoints, les cas nominaux et les fallbacks démo.

---

## Variables d'environnement

| Variable | Description | Défaut |
|---|---|---|
| `FASTAPI_SECRET_KEY` | Clé API requise dans le header | — |
| `DB_HOST` | Hôte MySQL | `127.0.0.1` |
| `DB_PORT` | Port MySQL | `3306` |
| `DB_NAME` | Nom de la base | `gestipro` |
| `DB_USER` | Utilisateur MySQL | `root` |
| `DB_PASSWORD` | Mot de passe MySQL | — |
| `ALLOWED_ORIGINS` | CORS (liste séparée par virgule) | `http://localhost:8000,http://localhost:3000` |
| `MODEL_DIR` | Répertoire des fichiers .pkl | `models/` |
