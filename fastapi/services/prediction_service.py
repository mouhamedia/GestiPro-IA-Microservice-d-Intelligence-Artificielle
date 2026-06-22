"""
Service de prédiction des ventes.
Algorithmes : Random Forest (scikit-learn) + ARIMA (statsmodels).
Les modèles .pkl sont créés automatiquement au premier appel si absents.
"""

import logging
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from schemas.prediction_schema import PredictionRequest, PredictionResponse
from utils.data_loader import get_historique_ventes
from utils.preprocessor import creer_features_lag, creer_features_temporelles, interpoler_manquants

logger = logging.getLogger(__name__)
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_DIR.mkdir(exist_ok=True)


# ─── ARIMA ────────────────────────────────────────────────────────────────────

def predire_arima(serie_temporelle: list[float], periodes: int) -> list[float]:
    """
    Ajuste un modèle ARIMA(1,1,1) sur la série temporelle fournie
    et retourne les `periodes` prochaines valeurs prévues.
    Fallback sur régression linéaire si ARIMA échoue.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA

        warnings.filterwarnings("ignore")
        model = ARIMA(serie_temporelle, order=(1, 1, 1))
        result = model.fit()
        forecast = result.forecast(steps=periodes)
        return [round(max(0.0, float(v)), 2) for v in forecast]
    except Exception as exc:
        logger.warning("ARIMA échoué (%s) — régression linéaire utilisée", exc)
        return _predire_lineaire(serie_temporelle, periodes)


def _predire_lineaire(serie: list[float], periodes: int) -> list[float]:
    """Régression linéaire simple utilisée comme fallback."""
    x = np.arange(len(serie))
    coeffs = np.polyfit(x, serie, 1)
    slope, intercept = coeffs
    return [
        round(max(0.0, float(slope * (len(serie) + i) + intercept)), 2)
        for i in range(periodes)
    ]


# ─── Random Forest ────────────────────────────────────────────────────────────

def _entrainer_random_forest(X: np.ndarray, y: np.ndarray):
    """Entraîne un RandomForestRegressor et le sauvegarde dans models/."""
    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    joblib.dump(rf, MODEL_DIR / "random_forest.pkl")
    logger.info("Modèle Random Forest sauvegardé dans %s", MODEL_DIR)
    return rf


def _charger_ou_entrainer_rf(X: np.ndarray, y: np.ndarray):
    """Charge random_forest.pkl s'il existe, sinon entraîne et sauvegarde."""
    pkl_path = MODEL_DIR / "random_forest.pkl"
    if pkl_path.exists():
        try:
            return joblib.load(pkl_path)
        except Exception:
            pass
    return _entrainer_random_forest(X, y)


def _predire_rf(serie: list[float], periodes: int) -> list[float]:
    """Prédit `periodes` valeurs via Random Forest avec features de lag."""
    lags = min(6, len(serie) - 1)
    if lags < 1:
        return _predire_lineaire(serie, periodes)

    X, y = creer_features_lag(pd.Series(serie), lags=lags)
    if len(X) < 2:
        return _predire_lineaire(serie, periodes)

    rf = _charger_ou_entrainer_rf(X, y)

    predictions = []
    current = list(serie[-lags:])
    for _ in range(periodes):
        x_pred = np.array(current[-lags:]).reshape(1, -1)
        val = float(rf.predict(x_pred)[0])
        predictions.append(round(max(0.0, val), 2))
        current.append(val)

    return predictions


# ─── Logique principale ───────────────────────────────────────────────────────

def _calculer_tendance(serie: list[float], pred_30j: float) -> str:
    """Compare la dernière valeur réelle à la prédiction 30j pour classer la tendance."""
    if not serie:
        return "stable"
    dernier = serie[-1]
    if dernier == 0:
        return "stable"
    variation = (pred_30j - dernier) / dernier * 100
    if variation > 5:
        return "hausse"
    if variation < -5:
        return "baisse"
    return "stable"


def _calculer_confiance(serie: list[float]) -> float:
    """Confiance inversement proportionnelle au coefficient de variation."""
    arr = np.array(serie)
    mean = np.mean(arr)
    if mean == 0:
        return 0.5
    cv = np.std(arr) / mean
    return round(float(np.clip(1 - cv * 0.4, 0.4, 0.99)), 2)


async def predire_ventes(
    entreprise_id: int,
    produit_id: int,
    periode: int,
) -> PredictionResponse:
    """
    Prédit les ventes pour un produit donné sur 7j, 30j et 90j.
    1. Charge l'historique depuis la DB (ou démo).
    2. Filtre sur le produit demandé et agrège par mois.
    3. Choisit ARIMA si >= 12 points, sinon Random Forest.
    4. Calcule tendance et confiance.
    """
    df = get_historique_ventes(entreprise_id, mois=24)

    # Filtrer sur le produit demandé
    df_prod = df[df["produit_id"] == produit_id].copy()

    # Si aucune donnée pour ce produit, utiliser l'ensemble des ventes
    if df_prod.empty:
        logger.info("Pas de données pour produit %d — agrégation globale", produit_id)
        df_prod = df.copy()

    # Agréger par mois pour obtenir une série temporelle lisse
    df_prod = creer_features_temporelles(df_prod)
    serie_mensuelle = (
        df_prod.set_index("date")["montant"]
        .resample("ME")
        .sum()
        .fillna(0)
    )
    serie_mensuelle = interpoler_manquants(serie_mensuelle)
    serie = serie_mensuelle.tolist()

    if len(serie) < 2:
        serie = [100.0, 110.0, 105.0, 115.0, 120.0, 118.0]

    # Choisir l'algorithme selon la longueur de la série
    if len(serie) >= 12:
        pred_long = predire_arima(serie, 3)  # 3 prédictions mensuelles
    else:
        pred_long = _predire_rf(serie, 3)

    # Extrapoler : 7j ≈ pred_mois_1 × (7/30), 30j = pred_mois_1, 90j = somme 3 mois
    predictions_7j = round(pred_long[0] * (7 / 30), 2)
    predictions_30j = round(pred_long[0], 2)
    predictions_90j = round(sum(pred_long), 2)

    tendance = _calculer_tendance(serie, predictions_30j)
    confiance = _calculer_confiance(serie)

    return PredictionResponse(
        predictions_7j=predictions_7j,
        predictions_30j=predictions_30j,
        predictions_90j=predictions_90j,
        tendance=tendance,
        confiance=confiance,
    )
