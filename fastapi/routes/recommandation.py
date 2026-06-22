"""
Routes de recommandation de produits.
Endpoint POST /api/recommendations — SVD filtrage collaboratif.
"""

import logging

from fastapi import APIRouter, HTTPException, status

from schemas.recommandation_schema import RecommandationRequest, RecommandationResponse
from services.recommandation_service import recommander_produits

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/recommendations",
    response_model=RecommandationResponse,
    summary="Recommandation de produits",
    description=(
        "Recommande des produits au client via filtrage collaboratif SVD "
        "basé sur l'historique d'achats de l'entreprise."
    ),
)
async def recommendations(req: RecommandationRequest) -> RecommandationResponse:
    """Retourne la liste de produits recommandés pour le client donné."""
    try:
        return await recommander_produits(req.entreprise_id, req.client_id, req.limit)
    except Exception as exc:
        logger.error("Erreur recommandation (client=%d) : %s", req.client_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la recommandation : {exc}",
        ) from exc
