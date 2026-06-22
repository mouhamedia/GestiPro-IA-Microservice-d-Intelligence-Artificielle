"""
Schémas Pydantic pour l'endpoint de prédiction des ventes.
"""

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Requête de prédiction des ventes pour un produit donné."""

    entreprise_id: int = Field(..., description="Identifiant de l'entreprise")
    produit_id: int = Field(..., description="Identifiant du produit")
    periode: int = Field(default=30, ge=1, le=365, description="Horizon de prédiction en jours")

    model_config = {
        "json_schema_extra": {
            "example": {
                "entreprise_id": 1,
                "produit_id": 3,
                "periode": 30,
            }
        }
    }


class PredictionResponse(BaseModel):
    """Résultat de prédiction avec intervalles 7j, 30j et 90j."""

    predictions_7j: float = Field(..., description="Ventes prévues sur 7 jours")
    predictions_30j: float = Field(..., description="Ventes prévues sur 30 jours")
    predictions_90j: float = Field(..., description="Ventes prévues sur 90 jours")
    tendance: str = Field(..., description="Tendance : hausse, baisse ou stable")
    confiance: float = Field(..., ge=0.0, le=1.0, description="Niveau de confiance du modèle (0 à 1)")
