"""
Module de prétraitement des données pour les modèles ML.
Normalisation, features temporelles et nettoyage de texte.
"""

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def normaliser_donnees(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applique StandardScaler sur toutes les colonnes numériques du DataFrame.
    Retourne le DataFrame normalisé (les colonnes non-numériques restent inchangées).
    """
    df_result = df.copy()
    cols_numeriques = df_result.select_dtypes(include=[np.number]).columns.tolist()
    if not cols_numeriques:
        return df_result

    scaler = StandardScaler()
    df_result[cols_numeriques] = scaler.fit_transform(df_result[cols_numeriques])
    return df_result


def creer_features_temporelles(df: pd.DataFrame, col_date: str = "date") -> pd.DataFrame:
    """
    Ajoute des colonnes temporelles dérivées de la colonne date :
    mois (1-12), jour_semaine (0=lundi), trimestre (1-4), is_weekend (0/1).
    """
    df_result = df.copy()
    if col_date not in df_result.columns:
        return df_result

    dates = pd.to_datetime(df_result[col_date])
    df_result["mois"] = dates.dt.month
    df_result["jour_semaine"] = dates.dt.dayofweek
    df_result["trimestre"] = dates.dt.quarter
    df_result["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
    return df_result


def nettoyer_texte(texte: str) -> str:
    """
    Normalise un texte pour TF-IDF :
    minuscules, suppression des accents, suppression de la ponctuation, tokenisation.
    Retourne la chaîne nettoyée.
    """
    texte = texte.lower()
    # Supprimer les accents via décomposition Unicode
    texte = unicodedata.normalize("NFD", texte)
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    # Supprimer la ponctuation et les caractères spéciaux
    texte = re.sub(r"[^a-z0-9\s]", " ", texte)
    # Normaliser les espaces multiples
    texte = re.sub(r"\s+", " ", texte).strip()
    return texte


def creer_features_lag(series: pd.Series, lags: int = 6) -> np.ndarray:
    """
    Crée des features de lag pour l'entraînement Random Forest.
    Retourne un tableau (n_samples, lags) utilisable comme X d'entraînement.
    """
    values = series.values.astype(float)
    n = len(values)
    if n <= lags:
        lags = max(1, n - 1)

    X, y = [], []
    for i in range(lags, n):
        X.append(values[i - lags:i])
        y.append(values[i])
    return np.array(X), np.array(y)


def interpoler_manquants(series: pd.Series) -> pd.Series:
    """Interpole linéairement les valeurs NaN dans une série temporelle."""
    return series.interpolate(method="linear").bfill().ffill()
