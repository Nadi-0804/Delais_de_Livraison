"""
Fonctions utilitaires et schémas de validation (en français) pour l'API ShopExpress.

Ce module regroupe :
- les schémas Pydantic d'entrée et de sortie (10 variables en français, validation stricte) ;
- la préparation des données dans l'ordre exact des variables attendues par le modèle MLflow ;
- l'interprétation métier de la probabilité de retard (seuil optimisé, niveau de risque et recommandations).
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_FEATURES: list[str] = [
    "bloc_entrepot",
    "mode_expedition",
    "appels_service_client",
    "note_client",
    "cout_produit",
    "achats_precedents",
    "importance_produit",
    "genre",
    "rabais_offert",
    "poids_colis_g",
]

NUMERIC_FEATURES: set[str] = {
    "appels_service_client",
    "note_client",
    "cout_produit",
    "achats_precedents",
    "rabais_offert",
    "poids_colis_g",
}

DEFAULT_DECISION_THRESHOLD: float = 0.4344794552644667


class OrderInput(BaseModel):
    """Données d'une commande ShopExpress (variables en français) envoyées à `/predict`."""

    bloc_entrepot: Literal["A", "B", "C", "D", "F"] = Field(
        ...,
        description="Bloc d'entrepôt d'origine (A, B, C, D ou F).",
    )
    mode_expedition: Literal["Avion", "Route", "Bateau"] = Field(
        ...,
        description="Mode d'expédition du colis (Avion, Route ou Bateau).",
    )
    appels_service_client: int = Field(
        ...,
        ge=0,
        le=20,
        description="Nombre d'appels au service client associés à la commande.",
    )
    note_client: int = Field(
        ...,
        ge=1,
        le=5,
        description="Note attribuée par le client (1 à 5).",
    )
    cout_produit: float = Field(
        ...,
        gt=0,
        le=10000,
        description="Coût du produit en dollars ($).",
    )
    achats_precedents: int = Field(
        ...,
        ge=0,
        le=100,
        description="Nombre d'achats précédents effectués par le client.",
    )
    importance_produit: Literal["faible", "moyenne", "élevée"] = Field(
        ...,
        description="Niveau d'importance du produit (faible, moyenne ou élevée).",
    )
    genre: Literal["F", "M"] = Field(
        ...,
        description="Genre renseigné dans le jeu de données historique (F ou M).",
    )
    rabais_offert: float = Field(
        ...,
        ge=0,
        le=100,
        description="Rabais accordé sur la commande (%).",
    )
    poids_colis_g: float = Field(
        ...,
        gt=0,
        le=50000,
        description="Poids du colis en grammes (g).",
    )

    @field_validator("importance_produit", mode="before")
    @classmethod
    def normalize_importance(cls, value: object) -> object:
        """Accepte aussi 'elevee' sans accent pour faciliter les tests manuels."""
        if isinstance(value, str):
            cleaned = value.strip().lower()
            if cleaned == "elevee":
                return "élevée"
            return cleaned
        return value

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "bloc_entrepot": "D",
                "mode_expedition": "Avion",
                "appels_service_client": 4,
                "note_client": 2,
                "cout_produit": 177,
                "achats_precedents": 3,
                "importance_produit": "faible",
                "genre": "F",
                "rabais_offert": 44,
                "poids_colis_g": 1233,
            }
        },
    )


class BatchPredictRequest(BaseModel):
    """Requête de prédiction par lot (jusqu'à 500 commandes)."""

    orders: list[OrderInput] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Liste des commandes à évaluer.",
    )


class PredictionResponse(BaseModel):
    """Résultat de prédiction retourné pour une commande."""

    prediction: int = Field(
        ...,
        description="Classe prédite : 1 = En retard, 0 = À temps.",
    )
    label: Literal["En retard", "À temps"] = Field(
        ...,
        description="Libellé lisible de la prédiction.",
    )
    delay_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probabilité estimée que la livraison arrive en retard.",
    )
    delay_risk_percent: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Risque de retard exprimé en pourcentage (%).",
    )
    risk_level: Literal["Faible", "Modéré", "Élevé"] = Field(
        ...,
        description="Niveau de risque logistique calculé selon le seuil métier.",
    )
    decision_threshold: float = Field(
        ...,
        description="Seuil de décision appliqué (calibré sur validation pour un rappel >= 85 %).",
    )
    recommendations: list[str] = Field(
        ...,
        description="Actions logistiques recommandées à l'équipe de suivi.",
    )
    model_version: str = Field(
        ...,
        description="Version du modèle déployé.",
    )


class BatchPredictionResponse(BaseModel):
    """Résultat d'une prédiction par lot."""

    count: int
    predictions: list[PredictionResponse]


def build_feature_dataframe(
    orders: list[OrderInput],
    feature_order: list[str] | None = None,
) -> pd.DataFrame:
    """
    Convertit une liste de commandes validées en DataFrame prêt pour le modèle MLflow.

    Les colonnes numériques sont converties en `float64` afin d'éviter toute erreur
    de validation de schéma MLflow entre entiers et flottants.
    """
    ordered_cols = feature_order or DEFAULT_FEATURES
    rows = [order.model_dump() for order in orders]
    df = pd.DataFrame(rows)
    df = df[ordered_cols].copy()

    for col in ordered_cols:
        if col in NUMERIC_FEATURES:
            df[col] = df[col].astype("float64")
        else:
            df[col] = df[col].astype("object")

    return df


def get_risk_level_and_recommendations(
    probability: float,
    threshold: float,
) -> tuple[Literal["Faible", "Modéré", "Élevé"], list[str]]:
    """Traduit la probabilité de retard en niveau de risque et recommandations métier."""
    if probability >= 0.70:
        return (
            "Élevé",
            [
                "Aviser proactivement le client d'un risque élevé de retard.",
                "Prioriser la préparation et l'expédition du colis.",
                "Vérifier la disponibilité du transporteur et prévoir un suivi renforcé.",
            ],
        )
    if probability >= threshold:
        return (
            "Modéré",
            [
                "Placer la commande sous surveillance dans le tableau de suivi logistique.",
                "Vérifier le créneau d'enlèvement à l'entrepôt d'origine.",
            ],
        )
    return (
        "Faible",
        [
            "Traitement standard : aucune action corrective immédiate requise.",
        ],
    )


def format_prediction(
    probability: float,
    threshold: float,
    model_version: str,
) -> PredictionResponse:
    """Formate la réponse JSON standardisée d'une prédiction."""
    prob_clamped = max(0.0, min(1.0, float(probability)))
    pred_class = 1 if prob_clamped >= threshold else 0
    label: Literal["En retard", "À temps"] = "En retard" if pred_class == 1 else "À temps"
    risk_level, recommendations = get_risk_level_and_recommendations(
        prob_clamped, threshold
    )

    return PredictionResponse(
        prediction=pred_class,
        label=label,
        delay_probability=round(prob_clamped, 4),
        delay_risk_percent=round(prob_clamped * 100.0, 2),
        risk_level=risk_level,
        decision_threshold=round(float(threshold), 4),
        recommendations=recommendations,
        model_version=model_version,
    )
