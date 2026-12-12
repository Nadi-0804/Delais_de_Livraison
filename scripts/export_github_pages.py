"""
Génère le site statique prêt pour GitHub Pages dans le dossier `docs/`.

Comme GitHub Pages (`github.io`) héberge uniquement des fichiers statiques (sans serveur Python),
ce script :
1. Extrait les paramètres exacts du pipeline entraîné (`StandardScaler`, `OneHotEncoder`,
   `LogisticRegression.coef_`, `intercept_`) depuis `models/shopexpress_modele_original.joblib`.
2. Vérifie mathématiquement que l'inférence embarquée produit exactement les mêmes probabilités
   que `mlflow.pyfunc.load_model("models/mlflow_model")` (écart maximal < 1e-12) sur 200 commandes réelles.
3. Copie l'interface ShopExpress (`app/static/`) dans `docs/` avec des chemins relatifs (`./...`)
   et un mode d'inférence embarqué transparent pour `github.io`.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JOBLIB_PATH = PROJECT_ROOT / "models" / "shopexpress_modele_original.joblib"
MLFLOW_DIR = PROJECT_ROOT / "models" / "mlflow_model"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
DATA_CSV = PROJECT_ROOT / "Original.csv"
STATIC_SRC = PROJECT_ROOT / "app" / "static"
DOCS_DIR = PROJECT_ROOT / "docs"

TRADUCTION_COLONNES = {
    "ID": "id_commande",
    "Warehouse_block": "bloc_entrepot",
    "Mode_of_Shipment": "mode_expedition",
    "Customer_care_calls": "appels_service_client",
    "Customer_rating": "note_client",
    "Cost_of_the_Product": "cout_produit",
    "Prior_purchases": "achats_precedents",
    "Product_importance": "importance_produit",
    "Gender": "genre",
    "Discount_offered": "rabais_offert",
    "Weight_in_gms": "poids_colis_g",
    "Reached.on.Time_Y.N": "retard_livraison",
}
TRADUCTION_MODE = {"Flight": "Avion", "Road": "Route", "Ship": "Bateau"}
TRADUCTION_IMP = {"low": "faible", "medium": "moyenne", "high": "élevée"}


def predict_embedded(row: dict, weights: dict) -> float:
    """Reproduit exactement le calcul JS embarqué côté Python pour vérifier la parité 1e-12."""
    x_vec: list[float] = []
    for i, col in enumerate(weights["numeric_features"]):
        val = float(row[col])
        mean = weights["scaler_mean"][i]
        scale = weights["scaler_scale"][i]
        x_vec.append((val - mean) / scale)

    for i, col in enumerate(weights["categorical_features"]):
        val = str(row[col])
        for cat in weights["onehot_categories"][i]:
            x_vec.append(1.0 if val == cat else 0.0)

    z = weights["intercept"]
    for w, x in zip(weights["coef"], x_vec):
        z += w * x
    return 1.0 / (1.0 + math.exp(-z))


def main() -> None:
    package = joblib.load(JOBLIB_PATH)
    pipeline = package["model"]
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["model"]

    num_cols = list(pre.transformers_[0][2])
    cat_cols = list(pre.transformers_[1][2])
    scaler = pre.named_transformers_["numeric"].named_steps["scaler"]
    encoder = pre.named_transformers_["categorical"].named_steps["encoder"]

    weights_payload = {
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
        "dataset_version": metadata["dataset_version"],
        "decision_threshold": float(metadata["decision_threshold"]),
        "threshold_policy": metadata["threshold_policy"],
        "features": metadata["features"],
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "onehot_categories": [[str(c) for c in cats] for cats in encoder.categories_],
        "coef": [float(v) for v in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
        "test_metrics": metadata.get("test_metrics", {}),
        "top_shap_features": metadata.get("top_shap_features", []),
    }

    # Vérification mathématique stricte contre le modèle MLflow sur 200 commandes réelles
    df = pd.read_csv(DATA_CSV).head(200).copy().rename(columns=TRADUCTION_COLONNES)
    df["mode_expedition"] = df["mode_expedition"].replace(TRADUCTION_MODE)
    df["importance_produit"] = df["importance_produit"].replace(TRADUCTION_IMP)
    X_sample = df[metadata["features"]].copy()
    for col in num_cols:
        X_sample[col] = X_sample[col].astype("float64")

    mlflow_model = mlflow.pyfunc.load_model(str(MLFLOW_DIR))
    mlflow_probs = np.asarray(mlflow_model.predict(X_sample))[:, 1]
    embedded_probs = np.array(
        [predict_embedded(row, weights_payload) for row in X_sample.to_dict(orient="records")]
    )
    max_diff = float(np.max(np.abs(mlflow_probs - embedded_probs)))
    if max_diff > 1e-12:
        raise RuntimeError(f"Écart trop élevé entre MLflow et inférence embarquée : {max_diff:.3e}")
    print(f"[OK] Parité mathématique vérifiée sur 200 commandes (écart max = {max_diff:.2e})")

    # Construction propre du dossier docs/ pour GitHub Pages
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "images").mkdir(parents=True, exist_ok=True)

    # Copier CSS, auth.js et images
    shutil.copy2(STATIC_SRC / "style.css", DOCS_DIR / "style.css")
    shutil.copy2(STATIC_SRC / "auth.js", DOCS_DIR / "auth.js")
    for img in (STATIC_SRC / "images").iterdir():
        if img.is_file():
            shutil.copy2(img, DOCS_DIR / "images" / img.name)

    # Écrire .nojekyll (évite que Jekyll ignore quoi que ce soit) et model_weights.json
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    (DOCS_DIR / "model_weights.json").write_text(
        json.dumps(weights_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Adapter index.html avec chemins relatifs pour GitHub Pages
    html = (STATIC_SRC / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/style.css"', 'href="./style.css"')
    html = html.replace('src="/static/auth.js"', 'src="./auth.js"')
    html = html.replace('src="/static/app.js"', 'src="./app.js"')
    html = html.replace('src="/static/images/', 'src="./images/')
    html = html.replace(
        'href="/docs" target="_blank" rel="noopener"',
        'href="https://github.com/Nadi-0804/Delais_de_Livraison" target="_blank" rel="noopener"',
    )
    html = html.replace("API Swagger (/docs)", "Dépôt GitHub")
    html = html.replace(
        "la documentation interactive Swagger (/docs)",
        "le dépôt GitHub du projet (API FastAPI + Docker)",
    )
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")

    print(f"[OK] Dossier GitHub Pages prêt : {DOCS_DIR}")


if __name__ == "__main__":
    main()
