"""
Routes de prédiction des ventes.
Endpoint POST /api/predictions — Random Forest + ARIMA.
"""

import logging

from fastapi import APIRouter, HTTPException, status

from schemas.prediction_schema import PredictionRequest, PredictionResponse
from services.prediction_service import predire_ventes

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/predictions",
    response_model=PredictionResponse,
    summary="Prédiction des ventes",
    description=(
        "Prédit les ventes futures sur 7j, 30j et 90j via Random Forest ou ARIMA "
        "selon la longueur de l'historique disponible."
    ),
)
async def predictions(req: PredictionRequest) -> PredictionResponse:
    """Retourne les prédictions de ventes pour le produit et l'entreprise donnés."""
    try:
        return await predire_ventes(req.entreprise_id, req.produit_id, req.periode)
    except Exception as exc:
        logger.error("Erreur prédiction (entreprise=%d, produit=%d) : %s", req.entreprise_id, req.produit_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la prédiction : {exc}",
        ) from exc
