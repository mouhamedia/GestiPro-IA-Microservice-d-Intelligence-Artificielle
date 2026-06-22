"""
Script d'entraînement des modèles ML de démo.
Lance-le une fois : python models/train_models.py
"""

import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

OUTPUT_DIR = Path(__file__).parent


def train_random_forest():
    rng = np.random.default_rng(42)
    n_samples = 500
    window = 6

    base = rng.uniform(500, 2000, n_samples + window)
    trend = np.linspace(0, 300, n_samples + window)
    seasonal = 200 * np.sin(np.linspace(0, 8 * np.pi, n_samples + window))
    noise = rng.normal(0, 80, n_samples + window)
    series = base + trend + seasonal + noise

    X = np.array([series[i:i + window] for i in range(n_samples)])
    y = series[window: n_samples + window]

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X, y)
    joblib.dump(model, OUTPUT_DIR / "random_forest.pkl")
    print("✓ random_forest.pkl sauvegardé")


def train_tfidf():
    corpus = [
        "solution logicielle gestion stock inventaire produits entrepôt suivi temps réel PME",
        "gestion relation client CRM suivi commercial prospect vente fidélisation",
        "logiciel facturation devis comptabilité TVA paiement en ligne automatique",
        "business intelligence tableau bord analytique KPI rapport statistiques données",
        "ressources humaines paie congé employé recrutement planning formation",
        "boutique en ligne vente internet commande paiement livraison catalogue produit",
        "support technique maintenance dépannage hotline assistance intervention",
        "formation utilisateur prise en main logiciel onboarding équipe session",
        "gestion projet tâche collaboration équipe gantt planning ressources",
        "sécurité informatique sauvegarde données chiffrement accès contrôle",
    ]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=500,
        sublinear_tf=True,
    )
    vectorizer.fit(corpus)
    joblib.dump(vectorizer, OUTPUT_DIR / "tfidf_vectorizer.pkl")
    print("✓ tfidf_vectorizer.pkl sauvegardé")


def train_svd():
    rng = np.random.default_rng(42)
    n_users, n_items = 50, 30

    matrix = rng.uniform(0, 5, (n_users, n_items))
    mask = rng.random((n_users, n_items)) > 0.7
    matrix[mask] = 0

    U, sigma, Vt = np.linalg.svd(matrix, full_matrices=False)
    k = 10  # rang réduit
    U_k = U[:, :k]
    sigma_k = sigma[:k]
    Vt_k = Vt[:k, :]

    product_ids = [f"PROD-{i:03d}" for i in range(1, n_items + 1)]
    product_index = {pid: i for i, pid in enumerate(product_ids)}

    svd_model = {
        "U": U_k,
        "sigma": sigma_k,
        "Vt": Vt_k,
        "product_index": product_index,
    }
    joblib.dump(svd_model, OUTPUT_DIR / "svd_model.pkl")
    print("✓ svd_model.pkl sauvegardé")


if __name__ == "__main__":
    print("Entraînement des modèles GestiPro IA...")
    train_random_forest()
    train_tfidf()
    train_svd()
    print("\nTous les modèles sont prêts dans models/")
