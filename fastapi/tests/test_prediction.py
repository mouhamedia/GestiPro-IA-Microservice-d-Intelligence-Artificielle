"""
Tests unitaires pour l'endpoint de prédiction des ventes.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("FASTAPI_SECRET_KEY", "test-secret")
os.environ.setdefault("MODEL_DIR", "models")

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)
HEADERS = {"X-API-KEY": "test-secret"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predictions_retourne_valeurs_positives():
    """Les prédictions 7j, 30j et 90j doivent être des nombres positifs."""
    payload = {"entreprise_id": 1, "produit_id": 1, "periode": 30}
    r = client.post("/api/predictions", json=payload, headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    assert data["predictions_7j"] >= 0
    assert data["predictions_30j"] >= 0
    assert data["predictions_90j"] >= 0
    assert 0.0 <= data["confiance"] <= 1.0


def test_predictions_avec_donnees_vides():
    """Un produit inexistant (id très grand) ne doit pas planter — fallback démo."""
    payload = {"entreprise_id": 999, "produit_id": 9999, "periode": 30}
    r = client.post("/api/predictions", json=payload, headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    assert "predictions_30j" in data


def test_tendance_calculee_correctement():
    """La tendance doit être l'une des trois valeurs attendues."""
    payload = {"entreprise_id": 1, "produit_id": 2, "periode": 30}
    r = client.post("/api/predictions", json=payload, headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["tendance"] in ("hausse", "baisse", "stable")


def test_predictions_90j_superieur_30j():
    """La prédiction sur 90j devrait être supérieure ou proche de celle sur 30j."""
    payload = {"entreprise_id": 1, "produit_id": 1, "periode": 30}
    r = client.post("/api/predictions", json=payload, headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    # 90j cumule 3 mois donc doit être >= 30j
    assert data["predictions_90j"] >= data["predictions_30j"]


def test_predictions_non_autorise():
    """Sans clé API, la réponse doit être 401."""
    payload = {"entreprise_id": 1, "produit_id": 1, "periode": 30}
    r = client.post("/api/predictions", json=payload)
    assert r.status_code == 401


def test_predictions_payload_invalide():
    """Un payload sans champs obligatoires doit retourner 422."""
    r = client.post("/api/predictions", json={"periode": 30}, headers=HEADERS)
    assert r.status_code == 422
