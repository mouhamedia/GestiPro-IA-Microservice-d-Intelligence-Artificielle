"""
Routes d'analyse KPI et de suggestion de devis.
Endpoints :
  POST /api/analyse         — KPI, taux de conversion, alertes stock
  POST /api/devis/suggestion — suggestion produits via TF-IDF
"""

import logging

from fastapi import APIRouter, HTTPException, status

from schemas.analyse_schema import (
    AnalyseRequest,
    AnalyseResponse,
    SuggestionDevisRequest,
    SuggestionDevisResponse,
)
from services.analyse_service import analyser_kpi, suggerer_depuis_texte

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/analyse",
    response_model=AnalyseResponse,
    summary="Analyse KPI & alertes stock",
    description=(
        "Calcule les KPIs clés (taux de conversion, panier moyen, délai paiement), "
        "les top produits et les alertes de stock pour la période demandée."
    ),
)
async def analyse(req: AnalyseRequest) -> AnalyseResponse:
    """Retourne les KPIs et alertes pour l'entreprise sur la période donnée."""
    try:
        return await analyser_kpi(req.entreprise_id, req.periode)
    except Exception as exc:
        logger.error("Erreur analyse KPI (entreprise=%d) : %s", req.entreprise_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de l'analyse : {exc}",
        ) from exc


@router.post(
    "/devis/suggestion",
    response_model=SuggestionDevisResponse,
    summary="Suggestion de produits pour devis",
    description=(
        "Analyse la description textuelle du besoin client via TF-IDF + cosine similarity "
        "et retourne les produits du catalogue les plus pertinents."
    ),
)
async def suggestion_devis(req: SuggestionDevisRequest) -> SuggestionDevisResponse:
    """Retourne les produits suggérés pour un devis basé sur la description fournie."""
    try:
        return await suggerer_depuis_texte(
            req.entreprise_id,
            req.description_texte,
            req.budget_max,
        )
    except Exception as exc:
        logger.error("Erreur suggestion devis (entreprise=%d) : %s", req.entreprise_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la suggestion de devis : {exc}",
        ) from exc
