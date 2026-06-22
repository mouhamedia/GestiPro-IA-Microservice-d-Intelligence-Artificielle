"""
Schémas Pydantic pour les endpoints d'analyse KPI et de suggestion de devis.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class AnalyseRequest(BaseModel):
    """Requête d'analyse KPI pour une entreprise sur une période donnée."""

    entreprise_id: int = Field(..., description="Identifiant de l'entreprise")
    periode: int = Field(default=30, ge=1, le=365, description="Période d'analyse en jours")

    model_config = {
        "json_schema_extra": {
            "example": {
                "entreprise_id": 1,
                "periode": 30,
            }
        }
    }


class AlerteStock(BaseModel):
    """Alerte pour un produit dont le stock est inférieur au minimum."""

    produit_id: int
    nom: str
    stock_actuel: int
    stock_minimum: int


class AnalyseResponse(BaseModel):
    """Résultat de l'analyse KPI avec alertes de stock."""

    taux_conversion: float = Field(..., description="Taux de conversion devis → commande en %")
    panier_moyen: float = Field(..., description="Montant moyen par commande")
    delai_paiement_moyen: float = Field(..., description="Délai moyen de paiement en jours")
    top_produits: List[dict] = Field(..., description="Top 10 produits par quantité vendue")
    alertes_stock: List[AlerteStock] = Field(..., description="Produits en rupture de stock imminente")


class SuggestionDevisRequest(BaseModel):
    """Requête de suggestion de produits via description textuelle."""

    entreprise_id: int = Field(..., description="Identifiant de l'entreprise")
    description_texte: str = Field(..., min_length=5, description="Description du besoin client")
    budget_max: Optional[float] = Field(default=None, description="Budget maximum optionnel")

    model_config = {
        "json_schema_extra": {
            "example": {
                "entreprise_id": 1,
                "description_texte": "Besoin d'une solution de gestion de stock pour PME",
                "budget_max": 5000.0,
            }
        }
    }


class ProduitSuggere(BaseModel):
    """Un produit suggéré pour un devis avec son score TF-IDF."""

    produit_id: int
    nom: str
    prix: float
    score: float = Field(..., ge=0.0, description="Score de pertinence TF-IDF")


class SuggestionDevisResponse(BaseModel):
    """Résultat de la suggestion de devis : produits triés par pertinence."""

    produits_suggeres: List[ProduitSuggere]
