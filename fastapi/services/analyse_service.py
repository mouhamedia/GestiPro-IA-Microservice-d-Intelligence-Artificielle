"""
Service d'analyse KPI et de suggestion de devis par NLP.
Algorithmes : agrégations pandas/numpy + TF-IDF + similarité cosinus.
"""

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from schemas.analyse_schema import (
    AlerteStock,
    AnalyseRequest,
    AnalyseResponse,
    ProduitSuggere,
    SuggestionDevisRequest,
    SuggestionDevisResponse,
)
from utils.data_loader import get_commandes, get_devis, get_produits
from utils.preprocessor import nettoyer_texte

logger = logging.getLogger(__name__)
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_DIR.mkdir(exist_ok=True)


# ─── Analyse KPI ──────────────────────────────────────────────────────────────

async def analyser_kpi(entreprise_id: int, periode: int) -> AnalyseResponse:
    """
    Calcule les KPIs principaux d'une entreprise sur la période demandée.
    1. Charge commandes et devis depuis la DB (ou démo).
    2. Calcule taux_conversion = nb_commandes / nb_devis × 100.
    3. Calcule panier_moyen = total_montant / nb_commandes.
    4. Calcule delai_paiement_moyen depuis les devis.
    5. Identifie top 10 produits par quantité vendue.
    6. Détecte les alertes stock (stock_actuel <= stock_minimum).
    """
    df_commandes = get_commandes(entreprise_id, jours=periode)
    df_devis = get_devis(entreprise_id, jours=periode)
    df_produits = get_produits(entreprise_id)

    # ── Taux de conversion ──────────────────────────────────────────────────
    nb_devis = len(df_devis)
    nb_commandes_depuis_devis = int(
        (df_devis["statut"] == "accepte").sum()
        if "statut" in df_devis.columns
        else len(df_commandes)
    )
    taux_conversion = round(
        (nb_commandes_depuis_devis / nb_devis * 100) if nb_devis > 0 else 0.0,
        2,
    )

    # ── Panier moyen ────────────────────────────────────────────────────────
    nb_commandes = len(df_commandes)
    total_montant = float(df_commandes["montant"].sum()) if not df_commandes.empty else 0.0
    panier_moyen = round(total_montant / nb_commandes if nb_commandes > 0 else 0.0, 2)

    # ── Délai de paiement moyen ─────────────────────────────────────────────
    if "delai_paiement" in df_devis.columns and not df_devis.empty:
        delai_paiement_moyen = round(float(df_devis["delai_paiement"].mean()), 2)
    else:
        delai_paiement_moyen = 30.0

    # ── Top 10 produits par quantité ────────────────────────────────────────
    if not df_commandes.empty and "produit_id" in df_commandes.columns:
        top_df = (
            df_commandes.groupby("produit_id")["quantite"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        # Enrichir avec les noms si disponibles
        if not df_produits.empty:
            nom_map = dict(zip(df_produits["id"], df_produits["nom"]))
            top_df["nom"] = top_df["produit_id"].map(nom_map).fillna("Inconnu")

        top_produits = top_df.rename(columns={"quantite": "quantite_vendue"}).to_dict("records")
    else:
        top_produits = []

    # ── Alertes stock ────────────────────────────────────────────────────────
    alertes_stock: list[AlerteStock] = []
    if not df_produits.empty:
        en_alerte = df_produits[
            df_produits["stock_actuel"] <= df_produits["stock_minimum"]
        ]
        for _, row in en_alerte.iterrows():
            alertes_stock.append(
                AlerteStock(
                    produit_id=int(row["id"]),
                    nom=str(row["nom"]),
                    stock_actuel=int(row["stock_actuel"]),
                    stock_minimum=int(row["stock_minimum"]),
                )
            )

    return AnalyseResponse(
        taux_conversion=taux_conversion,
        panier_moyen=panier_moyen,
        delai_paiement_moyen=delai_paiement_moyen,
        top_produits=top_produits,
        alertes_stock=alertes_stock,
    )


# ─── Suggestion de devis via TF-IDF ──────────────────────────────────────────

def _charger_tfidf() -> TfidfVectorizer | None:
    """Charge le vectoriseur TF-IDF depuis le fichier .pkl s'il existe."""
    path = MODEL_DIR / "tfidf_vectorizer.pkl"
    if path.exists():
        try:
            return joblib.load(path)
        except Exception as exc:
            logger.warning("Impossible de charger tfidf_vectorizer.pkl : %s", exc)
    return None


def _entrainer_tfidf(corpus: list[str]) -> TfidfVectorizer:
    """
    Entraîne un vectoriseur TF-IDF sur le corpus de descriptions produits.
    Sauvegarde dans models/tfidf_vectorizer.pkl pour réutilisation.
    """
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=5000,
        analyzer="word",
    )
    tfidf.fit(corpus)
    joblib.dump(tfidf, MODEL_DIR / "tfidf_vectorizer.pkl")
    logger.info("Vectoriseur TF-IDF sauvegardé dans %s", MODEL_DIR)
    return tfidf


async def suggerer_depuis_texte(
    entreprise_id: int,
    description: str,
    budget_max: float | None = None,
) -> SuggestionDevisResponse:
    """
    Suggère des produits du catalogue selon la description textuelle du besoin.
    1. Charge le catalogue produits depuis la DB (ou démo).
    2. Nettoie les textes via preprocessor.
    3. Vectorise avec TF-IDF (chargé ou entraîné).
    4. Calcule la similarité cosinus entre la description et chaque produit.
    5. Retourne le top 5 des produits les plus pertinents.
    """
    df_produits = get_produits(entreprise_id)

    if df_produits.empty:
        return SuggestionDevisResponse(produits_suggeres=[])

    # Filtrer par budget si fourni
    if budget_max is not None and "prix" in df_produits.columns:
        df_produits = df_produits[df_produits["prix"] <= budget_max]

    if df_produits.empty:
        return SuggestionDevisResponse(produits_suggeres=[])

    # Nettoyer les descriptions du catalogue
    descriptions_col = "description" if "description" in df_produits.columns else "nom"
    corpus = [
        nettoyer_texte(str(row[descriptions_col]) + " " + str(row["nom"]))
        for _, row in df_produits.iterrows()
    ]
    query = nettoyer_texte(description)

    # Charger ou entraîner le TF-IDF
    tfidf = _charger_tfidf()
    if tfidf is None:
        tfidf = _entrainer_tfidf(corpus)

    try:
        # Re-entraîner si le vocabulaire du modèle ne couvre pas le corpus actuel
        vect_corpus = tfidf.transform(corpus)
        vect_query = tfidf.transform([query])
    except Exception:
        tfidf = _entrainer_tfidf(corpus)
        vect_corpus = tfidf.transform(corpus)
        vect_query = tfidf.transform([query])

    # Similarité cosinus entre la requête et tous les produits
    scores = cosine_similarity(vect_query, vect_corpus)[0]

    # Associer scores aux produits et trier
    df_produits = df_produits.copy()
    df_produits["_score"] = scores
    top5 = df_produits.sort_values("_score", ascending=False).head(5)

    produits_suggeres = [
        ProduitSuggere(
            produit_id=int(row["id"]),
            nom=str(row["nom"]),
            prix=float(row.get("prix", 0.0)),
            score=round(float(row["_score"]), 4),
        )
        for _, row in top5.iterrows()
        if row["_score"] > 0
    ]

    return SuggestionDevisResponse(produits_suggeres=produits_suggeres)
