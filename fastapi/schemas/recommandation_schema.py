"""
Schémas Pydantic pour l'endpoint de recommandation de produits.
"""

from typing import List

from pydantic import BaseModel, Field


class RecommandationRequest(BaseModel):
    """Requête de recommandation produits pour un client."""

    entreprise_id: int = Field(..., description="Identifiant de l'entreprise")
    client_id: int = Field(..., description="Identifiant du client")
    limit: int = Field(default=5, ge=1, le=20, description="Nombre de produits à recommander")

    model_config = {
        "json_schema_extra": {
            "example": {
                "entreprise_id": 1,
                "client_id": 42,
                "limit": 5,
            }
        }
    }


class ProduitRecommande(BaseModel):
    """Un produit recommandé avec son score de pertinence."""

    produit_id: int
    nom: str
    score: float = Field(..., ge=0.0, le=1.0)


class RecommandationResponse(BaseModel):
    """Résultat de recommandation : liste de produits triés par pertinence."""

    produits_recommandes: List[ProduitRecommande]
