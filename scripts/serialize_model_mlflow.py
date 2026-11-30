"""
Sérialisation structurée du modèle ShopExpress avec MLflow.

Ce script :
1. Charge le paquet de modèle validé au Jalon 2 (`resultats_shopexpress/shopexpress_modele_original.joblib`).
2. Infère la signature MLflow (entrées/sorties) à partir d'un exemple réel issu de `Original.csv`.
3. Exporte le modèle au format structuré MLflow dans `models/mlflow_model/` (avec `pyfunc_predict_fn="predict_proba"`).
4. Enregistre les métadonnées métier (`models/model_metadata.json`) et une copie de référence `.joblib`.
5. Vérifie immédiatement le rechargement via `mlflow.pyfunc.load_model()` et la cohérence des prédictions.
6. Peut optionnellement enregistrer un run dans MLflow / DagsHub avec `--log-run`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from dotenv import load_dotenv
from mlflow.models import infer_signature

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_JOBLIB = PROJECT_ROOT / "resultats_shopexpress" / "shopexpress_modele_original.joblib"
DATA_CSV = PROJECT_ROOT / "Original.csv"
TEST_RESULTS_CSV = PROJECT_ROOT / "resultats_shopexpress" / "resultats_test_original.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MLFLOW_MODEL_DIR = MODELS_DIR / "mlflow_model"
BACKUP_JOBLIB = MODELS_DIR / "shopexpress_modele_original.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

REGISTERED_MODEL_NAME = "ShopExpress_Delay_Predictor"
DEFAULT_EXPERIMENT_NAME = "ShopExpress_Deploiement_UA3"


def load_test_metrics() -> dict:
    """Lit les métriques de test du Jalon 2 si le fichier CSV est présent."""
    if not TEST_RESULTS_CSV.exists():
        return {}
    df_res = pd.read_csv(TEST_RESULTS_CSV, index_col=0)
    if len(df_res) == 0:
        return {}
    # Dernière ligne = seuil retenu (0.434)
    row = df_res.iloc[-1]
    return {
        "threshold_label": str(df_res.index[-1]),
        "accuracy": float(row["Accuracy"]),
        "precision_retard": float(row["Precision retard (classe 1)"]),
        "recall_retard": float(row["Recall retard (classe 1)"]),
        "f1_retard": float(row["F1-score retard (classe 1)"]),
        "roc_auc": float(row["ROC-AUC"]),
        "false_positives": int(row["Faux positifs"]),
        "false_negatives": int(row["Faux négatifs"]),
    }


def serialize_model(log_run: bool = False) -> dict:
    """Exporte le modèle au format MLflow structuré et valide son rechargement."""
    if not SOURCE_JOBLIB.exists():
        raise FileNotFoundError(f"Modèle source introuvable : {SOURCE_JOBLIB}")
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Jeu de données introuvable : {DATA_CSV}")

    package = joblib.load(SOURCE_JOBLIB)
    pipeline = package["model"]
    features: list[str] = list(package["features"])
    threshold = float(package["decision_threshold"])

    # Exemple d'entrée issu du dataset original pour générer la signature MLflow.
    # Les colonnes numériques sont converties en float64 pour rendre la signature
    # MLflow compatible avec les entiers comme avec les flottants à l'inférence.
    df_sample = pd.read_csv(DATA_CSV)[features].head(5).copy()
    for col in df_sample.select_dtypes(include=["number"]).columns:
        df_sample[col] = df_sample[col].astype("float64")
    sample_probs = pipeline.predict_proba(df_sample)
    signature = infer_signature(df_sample, sample_probs)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    pip_requirements = [
        f"scikit-learn=={sklearn.__version__}",
        f"pandas=={pd.__version__}",
        f"numpy=={np.__version__}",
        f"joblib=={joblib.__version__}",
        f"mlflow=={mlflow.__version__}",
    ]

    # Exporter d'abord dans un dossier temporaire puis copier dans models/mlflow_model/
    # (évite les verrous transitoires de OneDrive lors de la suppression de dossiers sous Windows).
    with tempfile.TemporaryDirectory() as tmp_dir:
        staged_dir = Path(tmp_dir) / "mlflow_model"
        mlflow.sklearn.save_model(
            sk_model=pipeline,
            path=str(staged_dir),
            signature=signature,
            input_example=df_sample,
            pip_requirements=pip_requirements,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            pyfunc_predict_fn="predict_proba",
        )
        MLFLOW_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for existing in list(MLFLOW_MODEL_DIR.iterdir()):
            if existing.is_file() or existing.is_symlink():
                existing.unlink()
            elif existing.is_dir():
                shutil.rmtree(existing, ignore_errors=True)
        for item in staged_dir.iterdir():
            dest = MLFLOW_MODEL_DIR / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)

    # Copier aussi l'artefact joblib de référence dans models/
    shutil.copy2(SOURCE_JOBLIB, BACKUP_JOBLIB)

    # Vérification immédiate du rechargement via mlflow.pyfunc.load_model()
    reloaded_pyfunc = mlflow.pyfunc.load_model(str(MLFLOW_MODEL_DIR))
    reloaded_probs = np.asarray(reloaded_pyfunc.predict(df_sample))
    max_diff = float(np.max(np.abs(sample_probs - reloaded_probs)))
    if max_diff > 1e-9:
        raise RuntimeError(
            f"Écart détecté après rechargement MLflow (max_diff={max_diff:.3e})."
        )

    test_metrics = load_test_metrics()

    metadata = {
        "model_name": package.get("model_name", "Régression logistique"),
        "registered_model_name": REGISTERED_MODEL_NAME,
        "model_version": "1.0.0",
        "serialization_format": "mlflow",
        "pyfunc_predict_fn": "predict_proba",
        "mlflow_model_path": "models/mlflow_model",
        "joblib_fallback_path": "models/shopexpress_modele_original.joblib",
        "features": features,
        "target": package.get("target", "Reached.on.Time_Y.N"),
        "positive_class": int(package.get("positive_class", 1)),
        "class_definition": package.get(
            "class_definition", {"0": "À temps", "1": "En retard"}
        ),
        "decision_threshold": threshold,
        "threshold_policy": package.get("threshold_policy", "Rappel minimal 85% atteint"),
        "minimum_recall_target": float(package.get("minimum_recall_target", 0.85)),
        "hyperparameters": package.get("configuration", {}),
        "dataset_version": package.get("dataset_version", "Original.csv"),
        "random_state": int(package.get("random_state", 42)),
        "environment": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "mlflow": mlflow.__version__,
        },
        "test_metrics": test_metrics,
        "verification": {
            "pyfunc_reload_ok": True,
            "max_abs_diff_vs_joblib": max_diff,
        },
        "serialized_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    print(f"[OK] Modèle MLflow sauvegardé dans : {MLFLOW_MODEL_DIR}")
    print(f"[OK] Métadonnées sauvegardées dans : {METADATA_PATH}")
    print(f"[OK] Vérification mlflow.pyfunc.load_model() réussie (écart max = {max_diff:.2e})")

    if log_run:
        log_to_mlflow_tracking(pipeline, signature, df_sample, metadata)

    return metadata


def log_to_mlflow_tracking(
    pipeline,
    signature,
    input_example: pd.DataFrame,
    metadata: dict,
) -> None:
    """Enregistre le modèle et ses métriques dans un serveur MLflow (local ou DagsHub via .env)."""
    load_dotenv(PROJECT_ROOT / ".env")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    else:
        local_store = (PROJECT_ROOT / "mlruns").resolve().as_uri()
        mlflow.set_tracking_uri(local_store)

    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="ShopExpress_LogisticRegression_v1") as run:
        mlflow.log_param("model_name", metadata["model_name"])
        mlflow.log_param("dataset_version", metadata["dataset_version"])
        mlflow.log_param("decision_threshold", metadata["decision_threshold"])
        mlflow.log_param("threshold_policy", metadata["threshold_policy"])
        mlflow.log_param("features", json.dumps(metadata["features"]))
        mlflow.log_param("hyperparameters", json.dumps(metadata["hyperparameters"]))

        for key, value in metadata.get("test_metrics", {}).items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f"test_{key}", float(value))

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=signature,
            input_example=input_example,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            pyfunc_predict_fn="predict_proba",
        )
        mlflow.log_artifact(str(METADATA_PATH))
        print(f"[OK] Run MLflow enregistré : run_id={run.info.run_id}")
        print(f"     Tracking URI : {mlflow.get_tracking_uri()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sérialise le modèle ShopExpress au format MLflow."
    )
    parser.add_argument(
        "--log-run",
        action="store_true",
        help="Enregistre également un run dans MLflow (local ou DagsHub si défini dans .env).",
    )
    args = parser.parse_args()
    serialize_model(log_run=args.log_run)


if __name__ == "__main__":
    main()
