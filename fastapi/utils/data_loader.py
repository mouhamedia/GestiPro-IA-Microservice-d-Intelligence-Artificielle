"""
Module de chargement des données depuis MySQL.
Se connecte à la base GestiPro et retourne des DataFrames pandas.
En cas d'échec (DB vide ou inaccessible), retourne des données de démonstration.
"""

import logging
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _get_connection():
    """Crée et retourne une connexion pymysql depuis les variables .env."""
    import pymysql

    return pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", 3306)),
        database=os.getenv("DB_NAME", "gestipro"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=5,
    )


# ─── Données de démonstration ─────────────────────────────────────────────────

def _demo_historique_ventes(entreprise_id: int, mois: int = 12) -> pd.DataFrame:
    """Génère un historique de ventes fictif avec saisonnalité."""
    rng = np.random.default_rng(entreprise_id)
    dates = pd.date_range(end=datetime.today(), periods=mois * 30, freq="D")
    produits = [1, 2, 3]
    rows = []
    for date in dates:
        for pid in produits:
            if rng.random() < 0.4:
                base = 100 + 50 * np.sin(date.month / 12 * 2 * np.pi)
                quantite = int(rng.integers(1, 20))
                montant = round(float(base + rng.normal(0, 10)) * quantite, 2)
                rows.append({
                    "date": date,
                    "produit_id": pid,
                    "quantite": quantite,
                    "montant": max(0.0, montant),
                })
    return pd.DataFrame(rows)


def _demo_produits(entreprise_id: int) -> pd.DataFrame:
    """Retourne un catalogue de produits fictif."""
    return pd.DataFrame([
        {"id": 1, "nom": "Produit Alpha", "prix": 49.99, "stock_actuel": 120, "stock_minimum": 20, "description": "solution logicielle gestion stock inventaire produits"},
        {"id": 2, "nom": "Service Beta", "prix": 99.00, "stock_actuel": 5, "stock_minimum": 10, "description": "support technique maintenance assistance hotline"},
        {"id": 3, "nom": "Pack Gamma", "prix": 199.50, "stock_actuel": 50, "stock_minimum": 15, "description": "formation utilisateur prise en main logiciel équipe"},
        {"id": 4, "nom": "Module Delta", "prix": 299.00, "stock_actuel": 8, "stock_minimum": 10, "description": "business intelligence tableau bord analytique KPI rapport"},
        {"id": 5, "nom": "Option Epsilon", "prix": 19.99, "stock_actuel": 200, "stock_minimum": 30, "description": "gestion relation client CRM suivi commercial vente"},
    ])


def _demo_commandes(entreprise_id: int, jours: int = 90) -> pd.DataFrame:
    """Génère des commandes fictives pour les recommandations."""
    rng = np.random.default_rng(entreprise_id + 100)
    dates = pd.date_range(end=datetime.today(), periods=jours, freq="D")
    rows = []
    for i, date in enumerate(dates):
        nb = int(rng.integers(0, 4))
        for _ in range(nb):
            client_id = int(rng.integers(1, 20))
            produit_id = int(rng.integers(1, 6))
            quantite = int(rng.integers(1, 5))
            montant = round(float(rng.uniform(20, 500)), 2)
            rows.append({
                "id": i,
                "client_id": client_id,
                "produit_id": produit_id,
                "quantite": quantite,
                "montant": montant,
                "date": date,
            })
    return pd.DataFrame(rows)


# ─── Fonctions publiques ───────────────────────────────────────────────────────

def get_historique_ventes(entreprise_id: int, mois: int = 12) -> pd.DataFrame:
    """
    Charge l'historique des ventes depuis MySQL.
    Retourne un DataFrame avec colonnes : date, produit_id, quantite, montant.
    Fallback sur données de démo si la DB est inaccessible ou vide.
    """
    try:
        conn = _get_connection()
        cutoff = datetime.today() - timedelta(days=mois * 30)
        sql = """
            SELECT lc.created_at AS date,
                   lc.produit_id,
                   lc.quantite,
                   (lc.quantite * lc.prix_unitaire) AS montant
            FROM ligne_commandes lc
            JOIN commandes c ON c.id = lc.commande_id
            WHERE c.entreprise_id = %s AND lc.created_at >= %s
            ORDER BY lc.created_at ASC
        """
        with conn.cursor() as cur:
            cur.execute(sql, (entreprise_id, cutoff))
            rows = cur.fetchall()
        conn.close()

        if not rows:
            logger.info("Historique ventes vide pour entreprise %d — données démo utilisées", entreprise_id)
            return _demo_historique_ventes(entreprise_id, mois)

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df["quantite"] = df["quantite"].astype(float)
        df["montant"] = df["montant"].astype(float)
        return df

    except Exception as exc:
        logger.warning("DB inaccessible (%s) — données démo utilisées", exc)
        return _demo_historique_ventes(entreprise_id, mois)


def get_produits(entreprise_id: int) -> pd.DataFrame:
    """
    Charge le catalogue produits depuis MySQL.
    Retourne un DataFrame avec colonnes : id, nom, prix, stock_actuel, stock_minimum, description.
    Fallback sur données de démo si la DB est inaccessible ou vide.
    """
    try:
        conn = _get_connection()
        sql = """
            SELECT id, nom, prix,
                   COALESCE(stock_actuel, 0) AS stock_actuel,
                   COALESCE(stock_minimum, 0) AS stock_minimum,
                   COALESCE(description, '') AS description
            FROM produits
            WHERE entreprise_id = %s
            ORDER BY id ASC
        """
        with conn.cursor() as cur:
            cur.execute(sql, (entreprise_id,))
            rows = cur.fetchall()
        conn.close()

        if not rows:
            logger.info("Aucun produit pour entreprise %d — données démo utilisées", entreprise_id)
            return _demo_produits(entreprise_id)

        df = pd.DataFrame(rows)
        df["prix"] = df["prix"].astype(float)
        df["stock_actuel"] = df["stock_actuel"].astype(int)
        df["stock_minimum"] = df["stock_minimum"].astype(int)
        return df

    except Exception as exc:
        logger.warning("DB inaccessible (%s) — données démo utilisées", exc)
        return _demo_produits(entreprise_id)


def get_commandes(entreprise_id: int, jours: int = 90) -> pd.DataFrame:
    """
    Charge les commandes récentes depuis MySQL.
    Retourne un DataFrame avec colonnes : id, client_id, produit_id, quantite, montant, date.
    Fallback sur données de démo si la DB est inaccessible ou vide.
    """
    try:
        conn = _get_connection()
        cutoff = datetime.today() - timedelta(days=jours)
        sql = """
            SELECT c.id,
                   c.client_id,
                   lc.produit_id,
                   lc.quantite,
                   (lc.quantite * lc.prix_unitaire) AS montant,
                   c.created_at AS date
            FROM commandes c
            JOIN ligne_commandes lc ON lc.commande_id = c.id
            WHERE c.entreprise_id = %s AND c.created_at >= %s
            ORDER BY c.created_at DESC
        """
        with conn.cursor() as cur:
            cur.execute(sql, (entreprise_id, cutoff))
            rows = cur.fetchall()
        conn.close()

        if not rows:
            logger.info("Aucune commande pour entreprise %d — données démo utilisées", entreprise_id)
            return _demo_commandes(entreprise_id, jours)

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df["quantite"] = df["quantite"].astype(float)
        df["montant"] = df["montant"].astype(float)
        return df

    except Exception as exc:
        logger.warning("DB inaccessible (%s) — données démo utilisées", exc)
        return _demo_commandes(entreprise_id, jours)


def get_devis(entreprise_id: int, jours: int = 90) -> pd.DataFrame:
    """
    Charge les devis et leur statut depuis MySQL.
    Retourne un DataFrame avec colonnes : id, statut, montant, date.
    Fallback sur données de démo.
    """
    try:
        conn = _get_connection()
        cutoff = datetime.today() - timedelta(days=jours)
        sql = """
            SELECT id, statut,
                   COALESCE(montant_total, 0) AS montant,
                   created_at AS date,
                   COALESCE(delai_paiement, 30) AS delai_paiement
            FROM devis
            WHERE entreprise_id = %s AND created_at >= %s
        """
        with conn.cursor() as cur:
            cur.execute(sql, (entreprise_id, cutoff))
            rows = cur.fetchall()
        conn.close()

        if not rows:
            # Démo : génère des devis fictifs
            rng = np.random.default_rng(entreprise_id + 200)
            n = 50
            statuts = rng.choice(["accepte", "refuse", "en_attente"], size=n, p=[0.4, 0.3, 0.3])
            return pd.DataFrame({
                "id": range(1, n + 1),
                "statut": statuts,
                "montant": rng.uniform(100, 5000, n).round(2),
                "date": pd.date_range(end=datetime.today(), periods=n, freq="D"),
                "delai_paiement": rng.integers(10, 60, n),
            })

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df["montant"] = df["montant"].astype(float)
        return df

    except Exception as exc:
        logger.warning("DB inaccessible (%s) — données démo utilisées", exc)
        rng = np.random.default_rng(entreprise_id + 200)
        n = 50
        statuts = rng.choice(["accepte", "refuse", "en_attente"], size=n, p=[0.4, 0.3, 0.3])
        return pd.DataFrame({
            "id": range(1, n + 1),
            "statut": statuts,
            "montant": rng.uniform(100, 5000, n).round(2),
            "date": pd.date_range(end=datetime.today(), periods=n, freq="D"),
            "delai_paiement": rng.integers(10, 60, n),
        })
