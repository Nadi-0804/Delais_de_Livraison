"""
Chargement structuré du modèle sérialisé ShopExpress (MLflow en priorité, repli joblib).

Variables d'environnement prises en charge (via `.env` ou variables système) :
- `MLFLOW_MODEL_URI` : URI MLflow (ex. `models/mlflow_model`, `runs:/<id>/model`, `models:/...`)
- `MODEL_METADATA_PATH` : chemin vers `models/model_metadata.json`
- `JOBLIB_FALLBACK_PATH` : chemin de repli vers le fichier `.joblib`
- `DECISION_THRESHOLD` : surcharge optionnelle du seuil métier (par défaut lu depuis les métadonnées)
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from app.utils import DEFAULT_DECISION_THRESHOLD, DEFAULT_FEATURES

logger = logging.getLogger("shopexpress.model_loader")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MLFLOW_DIR = PROJECT_ROOT / "models" / "mlflow_model"
DEFAULT_METADATA_FILE = PROJECT_ROOT / "models" / "model_metadata.json"
DEFAULT_JOBLIB_FILE = PROJECT_ROOT / "models" / "shopexpress_modele_original.joblib"


class ModelLoader:
    """Encapsule le chargement du modèle MLflow et le calcul des probabilités de retard."""

    def __init__(self) -> None:
        self.model: Any = None
        self.model_source: str | None = None
        self.model_uri: str | None = None
        self.metadata: dict[str, Any] = {}
        self.features: list[str] = list(DEFAULT_FEATURES)
        self.decision_threshold: float = DEFAULT_DECISION_THRESHOLD
        self.model_version: str = "1.1.0"
        self.model_name: str = "Régression logistique"
        self.last_error: str | None = None

    def _resolve_path(self, raw_path: str) -> str:
        """Résout un chemin relatif par rapport à la racine du projet, tout en conservant les URI MLflow."""
        if "://" in raw_path or raw_path.startswith(("runs:/", "models:/")):
            return raw_path
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        return str(candidate)

    def _load_metadata(self) -> None:
        metadata_env = os.getenv("MODEL_METADATA_PATH")
        metadata_path = Path(self._resolve_path(metadata_env)) if metadata_env else DEFAULT_METADATA_FILE
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
            self.features = list(self.metadata.get("features", DEFAULT_FEATURES))
            self.decision_threshold = float(
                self.metadata.get("decision_threshold", DEFAULT_DECISION_THRESHOLD)
            )
            self.model_version = str(self.metadata.get("model_version", "1.1.0"))
            self.model_name = str(self.metadata.get("model_name", "Régression logistique"))

        threshold_override = os.getenv("DECISION_THRESHOLD")
        if threshold_override:
            self.decision_threshold = float(threshold_override)

    def load(self) -> None:
        """Charge le modèle via `mlflow.pyfunc.load_model()` (avec repli contrôlé sur `.joblib`)."""
        load_dotenv(PROJECT_ROOT / ".env")
        self.last_error = None
        self._load_metadata()

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        mlflow_uri_env = os.getenv("MLFLOW_MODEL_URI", str(DEFAULT_MLFLOW_DIR))
        resolved_uri = self._resolve_path(mlflow_uri_env)

        try:
            logger.info("Chargement du modèle MLflow depuis : %s", resolved_uri)
            self.model = mlflow.pyfunc.load_model(resolved_uri)
            self.model_source = "mlflow"
            self.model_uri = resolved_uri
            logger.info("Modèle MLflow chargé avec succès.")
            return
        except Exception as mlflow_err:
            logger.warning(
                "Échec du chargement MLflow (%s) : %s. Tentative de repli sur joblib.",
                resolved_uri,
                mlflow_err,
            )
            self.last_error = str(mlflow_err)

        joblib_env = os.getenv("JOBLIB_FALLBACK_PATH", str(DEFAULT_JOBLIB_FILE))
        joblib_path = Path(self._resolve_path(joblib_env))
        if not joblib_path.exists():
            alt_joblib = PROJECT_ROOT / "resultats_shopexpress" / "shopexpress_modele_original.joblib"
            joblib_path = alt_joblib

        if joblib_path.exists():
            package = joblib.load(joblib_path)
            if isinstance(package, dict) and "model" in package:
                self.model = package["model"]
                self.features = list(package.get("features", self.features))
                self.decision_threshold = float(
                    package.get("decision_threshold", self.decision_threshold)
                )
            else:
                self.model = package
            self.model_source = "joblib"
            self.model_uri = str(joblib_path)
            self.last_error = None
            logger.info("Modèle chargé via repli joblib : %s", joblib_path)
            return

        raise RuntimeError(
            f"Impossible de charger le modèle (MLflow: {resolved_uri} ; joblib: {joblib_path})."
        )

    @property
    def is_ready(self) -> bool:
        """Retourne True uniquement lorsque le modèle est effectivement chargé en mémoire."""
        return self.model is not None

    def predict_delay_probabilities(self, df: pd.DataFrame) -> np.ndarray:
        """Retourne un vecteur 1D des probabilités de la classe positive (1 = En retard)."""
        if not self.is_ready:
            raise RuntimeError("Le modèle n'est pas chargé.")

        if self.model_source == "mlflow":
            raw_output = np.asarray(self.model.predict(df))
        else:
            raw_output = np.asarray(self.model.predict_proba(df))

        if raw_output.ndim == 2 and raw_output.shape[1] >= 2:
            return raw_output[:, 1].astype(float)
        return raw_output.ravel().astype(float)

    def get_info(self) -> dict[str, Any]:
        """Expose les métadonnées publiques du modèle chargé."""
        return {
            "ready": self.is_ready,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "language": self.metadata.get("language", "fr"),
            "model_source": self.model_source,
            "decision_threshold": round(self.decision_threshold, 4),
            "threshold_policy": self.metadata.get(
                "threshold_policy", "Rappel minimal 85% atteint"
            ),
            "dataset_version": self.metadata.get("dataset_version", "Original.csv"),
            "features": self.features,
            "excluded_features": self.metadata.get("excluded_features", {}),
            "target": self.metadata.get("target", "retard_livraison"),
            "class_definition": self.metadata.get(
                "class_definition", {"0": "À temps", "1": "En retard"}
            ),
            "test_metrics": self.metadata.get("test_metrics", {}),
            "top_shap_features": self.metadata.get("top_shap_features", []),
        }


# Instance partagée utilisée par l'application FastAPI
model_loader = ModelLoader()
