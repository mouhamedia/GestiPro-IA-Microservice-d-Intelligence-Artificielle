"""
Point d'entrée du microservice GestiPro IA.
Lance l'application FastAPI sur le port 8001.
"""

import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from middleware.api_key_auth import APIKeyMiddleware
from routes.analyse import router as analyse_router
from routes.prediction import router as prediction_router
from routes.recommandation import router as recommandation_router

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="GestiPro IA",
    version="1.0",
    description=(
        "Microservice d'Intelligence Artificielle pour GestiPro. "
        "Prédiction des ventes, recommandation de produits, analyse KPI et suggestion de devis."
    ),
)

# ── CORS : autoriser les requêtes depuis Laravel (localhost:8000) ──────────────
origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Authentification par clé API sur toutes les routes /api/* ─────────────────
app.add_middleware(APIKeyMiddleware)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(prediction_router, prefix="/api", tags=["Prédictions"])
app.include_router(recommandation_router, prefix="/api", tags=["Recommandations"])
app.include_router(analyse_router, prefix="/api", tags=["Analyse & Devis"])


# ── Routes utilitaires ────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    """Redirige la racine vers la documentation Swagger."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Santé"])
async def health_check():
    """Vérifie que le service est opérationnel."""
    return {"status": "ok", "version": "1.0"}
