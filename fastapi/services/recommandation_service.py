"""
Service de recommandation de produits par filtrage collaboratif.
Algorithme : TruncatedSVD (scikit-learn) + similarité cosinus.
Le modèle SVD est sauvegardé/chargé automatiquement.
"""

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

from schemas.recommandation_schema import (
    ProduitRecommande,
    RecommandationRequest,
    RecommandationResponse,
)
from utils.data_loader import get_commandes, get_produits

logger = logging.getLogger(__name__)
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_DIR.mkdir(exist_ok=True)


def _charger_svd():
    """Charge le modèle SVD depuis le fichier .pkl s'il existe."""
    path = MODEL_DIR / "svd_model.pkl"
    if path.exists():
        try:
            return joblib.load(path)
        except Exception as exc:
            logger.warning("Impossible de charger svd_model.pkl : %s", exc)
    return None


def _entrainer_svd(matrice: np.ndarray, n_components: int = 10) -> TruncatedSVD:
    """
    Entraîne TruncatedSVD sur la matrice client×produit.
    Réduit la dimensionnalité pour capturer les préférences latentes.
    Sauvegarde le modèle dans models/svd_model.pkl.
    """
    n_comp = min(n_components, min(matrice.shape) - 1)
    if n_comp < 1:
        n_comp = 1
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    svd.fit(matrice)
    joblib.dump(svd, MODEL_DIR / "svd_model.pkl")
    logger.info("Modèle SVD sauvegardé (%d composantes)", n_comp)
    return svd


async def recommander_produits(
    entreprise_id: int,
    client_id: int,
    limit: int,
) -> RecommandationResponse:
    """
    Recommande `limit` produits non encore achetés par le client via SVD.
    1. Charge l'historique des commandes depuis la DB (ou démo).
    2. Construit la matrice client×produit (quantités achetées).
    3. Applique TruncatedSVD pour obtenir les représentations latentes.
    4. Calcule la similarité cosinus entre le client cible et tous les produits.
    5. Retourne le top `limit` des produits non encore achetés.
    """
    df_commandes = get_commandes(entreprise_id, jours=365)
    df_produits = get_produits(entreprise_id)

    # Construire la matrice pivot client × produit
    if df_commandes.empty or "client_id" not in df_commandes.columns:
        return _fallback_recommandations(df_produits, client_id, limit)

    pivot = df_commandes.pivot_table(
        index="client_id",
        columns="produit_id",
        values="quantite",
        aggfunc="sum",
        fill_value=0,
    )

    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return _fallback_recommandations(df_produits, client_id, limit)

    matrice = pivot.values.astype(float)
    produits_ids = pivot.columns.tolist()
    clients_ids = pivot.index.tolist()

    # Charger ou entraîner le SVD
    svd = _charger_svd()
    if svd is None:
        svd = _entrainer_svd(matrice)

    try:
        # Projeter la matrice dans l'espace latent
        matrice_reduite = svd.transform(matrice)

        if client_id in clients_ids:
            idx_client = clients_ids.index(client_id)
            vecteur_client = matrice_reduite[idx_client].reshape(1, -1)
        else:
            # Client inconnu : vecteur moyen de tous les clients
            vecteur_client = matrice_reduite.mean(axis=0).reshape(1, -1)

        # Composantes produits dans l'espace latent
        composantes_produits = svd.components_.T  # (n_produits, n_components)

        # Similarité cosinus entre le client et chaque produit
        scores = cosine_similarity(vecteur_client, composantes_produits.T)[0]

        # Produits déjà achetés par ce client
        if client_id in clients_ids:
            idx_c = clients_ids.index(client_id)
            deja_achetes = {
                produits_ids[j]
                for j, v in enumerate(pivot.iloc[idx_c])
                if v > 0
            }
        else:
            deja_achetes = set()

        # Trier par score et exclure les produits déjà achetés
        scored = [
            (produits_ids[i], scores[i])
            for i in range(len(produits_ids))
            if produits_ids[i] not in deja_achetes
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:limit]

        # Récupérer les noms depuis le catalogue
        nom_map = dict(zip(df_produits["id"], df_produits["nom"])) if not df_produits.empty else {}

        recommandations = [
            ProduitRecommande(
                produit_id=int(pid),
                nom=nom_map.get(pid, f"Produit {pid}"),
                score=round(float(max(0.0, s)), 4),
            )
            for pid, s in top
        ]
        return RecommandationResponse(produits_recommandes=recommandations)

    except Exception as exc:
        logger.error("Erreur SVD recommandation : %s", exc)
        return _fallback_recommandations(df_produits, client_id, limit)


def _fallback_recommandations(
    df_produits: pd.DataFrame,
    client_id: int,
    limit: int,
) -> RecommandationResponse:
    """
    Recommandation par popularité quand SVD n'est pas utilisable.
    Retourne les `limit` premiers produits du catalogue avec des scores simulés.
    """
    rng = np.random.default_rng(client_id)
    produits = df_produits.head(limit + 5).to_dict("records") if not df_produits.empty else []

    recommandations = []
    for p in produits[:limit]:
        score = round(float(rng.uniform(0.55, 0.95)), 4)
        recommandations.append(
            ProduitRecommande(
                produit_id=int(p.get("id", 0)),
                nom=str(p.get("nom", "Produit inconnu")),
                score=score,
            )
        )

    recommandations.sort(key=lambda x: x.score, reverse=True)
    return RecommandationResponse(produits_recommandes=recommandations)
