"""
Point d'entrée de l'API FastAPI — ShopExpress (Prédiction des retards de livraison).

Endpoints exposés :
- GET  /                   : informations générales et liens de documentation
- GET  /health             : état de disponibilité du service (liveness)
- GET  /ready              : vérification du chargement effectif du modèle MLflow (readiness)
- GET  /model-info         : métadonnées, seuil métier et variables attendues
- POST /predict            : prédiction du risque de retard pour une commande
- POST /api/v1/predict     : alias versionné de `/predict`
- POST /predict/batch      : prédiction par lot pour plusieurs commandes
- POST /api/v1/predict/batch : alias versionné de `/predict/batch`
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.model_loader import model_loader
from app.utils import (
    BatchPredictionResponse,
    BatchPredictRequest,
    OrderInput,
    PredictionResponse,
    build_feature_dataframe,
    format_prediction,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("shopexpress.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Charge le modèle MLflow au démarrage du service."""
    try:
        model_loader.load()
        logger.info(
            "API ShopExpress prête (source=%s, seuil=%.4f).",
            model_loader.model_source,
            model_loader.decision_threshold,
        )
    except Exception as exc:
        logger.error("Erreur lors du chargement du modèle au démarrage : %s", exc)
    yield


app = FastAPI(
    title="ShopExpress — API de prédiction des retards de livraison",
    description=(
        "API REST FastAPI exposant le modèle de classification sérialisé avec MLflow "
        "pour estimer le risque de retard de livraison des commandes ShopExpress "
        "(Projet IA — Équipe 04 : Nadia Rachelle Gouroubera & Sokhna Aminata Mbacké)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Retourne un message d'erreur clair lorsque les données d'entrée sont invalides."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": "Données d'entrée invalides",
            "message": "Veuillez vérifier les champs envoyés et leurs plages de valeurs.",
            "details": exc.errors(),
        },
    )


@app.get("/", tags=["Général"])
def root() -> dict:
    """Point d'entrée racine de l'API."""
    return {
        "service": "ShopExpress — Prédiction des retards de livraison",
        "version": app.version,
        "status": "online",
        "endpoints": {
            "health": "/health",
            "ready": "/ready",
            "model_info": "/model-info",
            "predict": "/predict",
            "predict_v1": "/api/v1/predict",
            "predict_batch": "/predict/batch",
            "docs": "/docs",
        },
    }


@app.get("/health", tags=["Supervision"])
def check_health() -> dict:
    """Vérifie que le service API est en ligne et répond."""
    return {"status": "ok"}


@app.get("/ready", tags=["Supervision"])
def check_ready() -> dict:
    """Vérifie que le modèle MLflow est bien chargé et prêt à servir des prédictions."""
    if not model_loader.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le modèle IA n'est pas encore chargé.",
        )
    return {
        "ready": True,
        "model_loaded": True,
        "model_source": model_loader.model_source,
        "model_name": model_loader.model_name,
        "model_version": model_loader.model_version,
    }


@app.get("/model-info", tags=["Supervision"])
def get_model_info() -> dict:
    """Retourne les métadonnées, les variables attendues et les métriques de référence du modèle."""
    if not model_loader.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le modèle IA n'est pas encore chargé.",
        )
    return model_loader.get_info()


def _predict_single(order: OrderInput) -> PredictionResponse:
    if not model_loader.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le modèle IA n'est pas disponible pour le moment.",
        )

    start_time = time.perf_counter()
    try:
        features_df = build_feature_dataframe([order], model_loader.features)
        probabilities = model_loader.predict_delay_probabilities(features_df)
        probability = float(probabilities[0])
        response = format_prediction(
            probability=probability,
            threshold=model_loader.decision_threshold,
            model_version=model_loader.model_version,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Erreur interne pendant la prédiction : %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur interne lors du calcul de la prédiction.",
        ) from exc

    latency_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "Prédiction réalisée | classe=%d | proba=%.4f | risque=%s | latence=%.2fms",
        response.prediction,
        response.delay_probability,
        response.risk_level,
        latency_ms,
    )
    return response


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"])
@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Prédiction"])
def predict(order: OrderInput) -> PredictionResponse:
    """Estime le risque de retard de livraison pour une commande."""
    return _predict_single(order)


def _predict_batch(payload: BatchPredictRequest) -> BatchPredictionResponse:
    if not model_loader.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le modèle IA n'est pas disponible pour le moment.",
        )

    start_time = time.perf_counter()
    try:
        features_df = build_feature_dataframe(payload.orders, model_loader.features)
        probabilities = model_loader.predict_delay_probabilities(features_df)
        results = [
            format_prediction(
                probability=float(prob),
                threshold=model_loader.decision_threshold,
                model_version=model_loader.model_version,
            )
            for prob in probabilities
        ]
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Erreur interne pendant la prédiction par lot : %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur interne lors du calcul de la prédiction par lot.",
        ) from exc

    latency_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "Prédiction par lot réalisée | count=%d | latence=%.2fms",
        len(results),
        latency_ms,
    )
    return BatchPredictionResponse(count=len(results), predictions=results)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prédiction"])
@app.post(
    "/api/v1/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prédiction"],
)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictionResponse:
    """Estime le risque de retard de livraison pour un lot de commandes."""
    return _predict_batch(payload)
