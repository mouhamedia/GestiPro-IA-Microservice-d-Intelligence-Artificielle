"""
Tests unitaires pour l'endpoint de recommandation de produits.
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


def test_recommandations_retourne_liste():
    """L'endpoint doit retourner une liste de produits recommandés."""
    payload = {"entreprise_id": 1, "client_id": 1, "limit": 5}
    r = client.post("/api/recommendations", json=payload, headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    assert "produits_recommandes" in data
    assert isinstance(data["produits_recommandes"], list)


def test_recommandations_limit_respecte():
    """Le nombre de recommandations ne doit pas dépasser la limite demandée."""
    payload = {"entreprise_id": 1, "client_id": 2, "limit": 3}
    r = client.post("/api/recommendations", json=payload, headers=HEADERS)
    assert r.status_code == 200
    assert len(r.json()["produits_recommandes"]) <= 3


def test_recommandations_champs_presents():
    """Chaque produit recommandé doit avoir produit_id, nom et score."""
    payload = {"entreprise_id": 1, "client_id": 5, "limit": 5}
    r = client.post("/api/recommendations", json=payload, headers=HEADERS)
    assert r.status_code == 200
    for prod in r.json()["produits_recommandes"]:
        assert "produit_id" in prod
        assert "nom" in prod
        assert "score" in prod
        assert 0.0 <= prod["score"] <= 1.0


def test_recommandations_client_inconnu():
    """Un client inexistant doit recevoir des recommandations par popularité (pas d'erreur)."""
    payload = {"entreprise_id": 1, "client_id": 99999, "limit": 5}
    r = client.post("/api/recommendations", json=payload, headers=HEADERS)
    assert r.status_code == 200
    assert "produits_recommandes" in r.json()


def test_recommandations_non_autorise():
    """Sans clé API, la réponse doit être 401."""
    payload = {"entreprise_id": 1, "client_id": 1, "limit": 5}
    r = client.post("/api/recommendations", json=payload)
    assert r.status_code == 401


def test_recommandations_payload_invalide():
    """Un payload sans entreprise_id doit retourner 422."""
    r = client.post("/api/recommendations", json={"client_id": 1, "limit": 5}, headers=HEADERS)
    assert r.status_code == 422
