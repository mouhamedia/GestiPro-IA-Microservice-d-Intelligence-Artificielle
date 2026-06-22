"""
Tests unitaires pour les endpoints d'analyse KPI et de suggestion de devis.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("FASTAPI_SECRET_KEY", "test-secret")
os.environ.setdefault("MODEL_DIR", "models")

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)
HEADERS = {"X-API-KEY": "test-secret"}


# ─── Tests analyse KPI ────────────────────────────────────────────────────────

def test_kpi_taux_conversion():
    """Le taux de conversion doit être entre 0 et 100 %."""
    payload = {"entreprise_id": 1, "periode": 30}
    r = client.post("/api/analyse", json=payload, headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    assert 0.0 <= data["taux_conversion"] <= 100.0


def test_kpi_panier_moyen_positif():
    """Le panier moyen doit être un nombre positif ou nul."""
    payload = {"entreprise_id": 1, "periode": 30}
    r = client.post("/api/analyse", json=payload, headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["panier_moyen"] >= 0.0


def test_alertes_stock_detectees():
    """Les alertes stock doivent être une liste (vide ou non)."""
    payload = {"entreprise_id": 1, "periode": 30}
    r = client.post("/api/analyse", json=payload, headers=HEADERS)
    assert r.status_code == 200
    alertes = r.json()["alertes_stock"]
    assert isinstance(alertes, list)
    for alerte in alertes:
        assert "produit_id" in alerte
        assert "nom" in alerte
        assert alerte["stock_actuel"] <= alerte["stock_minimum"]


def test_top_produits_retournes():
    """Le champ top_produits doit être une liste."""
    payload = {"entreprise_id": 1, "periode": 90}
    r = client.post("/api/analyse", json=payload, headers=HEADERS)
    assert r.status_code == 200
    assert isinstance(r.json()["top_produits"], list)


def test_analyse_non_autorise():
    """Sans clé API, la réponse doit être 401."""
    r = client.post("/api/analyse", json={"entreprise_id": 1, "periode": 30})
    assert r.status_code == 401


# ─── Tests suggestion de devis ────────────────────────────────────────────────

def test_suggestion_texte():
    """La suggestion doit retourner des produits pour une description valide."""
    payload = {
        "entreprise_id": 1,
        "description_texte": "Besoin d'une solution de gestion de stock et inventaire pour ma PME",
    }
    r = client.post("/api/devis/suggestion", json=payload, headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    assert "produits_suggeres" in data
    assert isinstance(data["produits_suggeres"], list)
    for prod in data["produits_suggeres"]:
        assert "produit_id" in prod
        assert "nom" in prod
        assert "score" in prod
        assert prod["score"] >= 0.0


def test_suggestion_avec_budget():
    """Avec un budget max, tous les produits suggérés doivent respecter le plafond."""
    payload = {
        "entreprise_id": 1,
        "description_texte": "logiciel de facturation et comptabilité",
        "budget_max": 100.0,
    }
    r = client.post("/api/devis/suggestion", json=payload, headers=HEADERS)
    assert r.status_code == 200
    for prod in r.json()["produits_suggeres"]:
        assert prod["prix"] <= 100.0


def test_suggestion_non_autorise():
    """Sans clé API, la réponse doit être 401."""
    payload = {"entreprise_id": 1, "description_texte": "test description"}
    r = client.post("/api/devis/suggestion", json=payload)
    assert r.status_code == 401
