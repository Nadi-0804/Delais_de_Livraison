# ShopExpress — Prédiction du risque de retard de livraison (Phase de déploiement — UA3)

**Équipe 04 :** Nadia Rachelle Gouroubera & Sokhna Aminata Mbacké  
**Cours :** `031111 IFM` — Projet IA : Méthodologie et déploiement (Collège la Cité)

Ce dépôt contient l'ensemble du projet **ShopExpress**, de la modélisation (Jalons 1 & 2) jusqu'à la préparation de la **phase de déploiement (UA3 — Modules 1 & 2)** : sérialisation structurée du modèle avec **MLflow**, **API REST FastAPI** fonctionnelle, tests automatisés et configuration **Docker**.

---

## 1. Architecture du projet (structure recommandée — Module 1 UA3)

```text
Delais_de_Livraison/
├── app/
│   ├── __init__.py
│   ├── main.py                # API FastAPI (/health, /ready, /model-info, /predict, /api/v1/predict, /predict/batch)
│   ├── model_loader.py        # Chargement structuré via mlflow.pyfunc.load_model() (avec repli joblib)
│   └── utils.py               # Schémas Pydantic, préparation des features et recommandations métier
├── models/
│   ├── mlflow_model/          # Modèle sérialisé au format MLflow (MLmodel, model.pkl, signature, input_example)
│   ├── model_metadata.json    # Métadonnées, seuil métier (0.4345), version et métriques de test
│   └── shopexpress_modele_original.joblib  # Copie de référence du pipeline Jalon 2
├── scripts/
│   └── serialize_model_mlflow.py  # Script reproductible de sérialisation et vérification MLflow
├── test/
│   └── test_api.py            # Tests automatisés des endpoints, de la validation et de la latence
├── requirements.txt           # Dépendances Python épinglées pour le déploiement
├── .env.example               # Modèle de variables d'environnement (ne jamais commiter .env)
├── Dockerfile                 # Recette de conteneurisation Docker (python:3.13-slim, port 8080)
├── .dockerignore              # Fichiers exclus du contexte de build Docker
├── journal_de_projet.md       # Suivi des jalons, décisions techniques, risques et critères Go/No-Go
├── README.md                  # Guide d'installation, de lancement et de test
└── (fichiers Jalon 2 conservés : Original.csv, notebooks .ipynb, resultats_shopexpress/)
```

---

## 2. Modèle sérialisé avec MLflow

- **Algorithme retenu (Jalon 2) :** `Régression logistique` (`C=0.01`) encapsulée dans un `Pipeline` scikit-learn (`ColumnTransformer` : imputation médiane/mode, standardisation, encodage One-Hot).
- **Jeu de données :** `Original.csv` (`10` variables explicatives, cible `Reached.on.Time_Y.N` où `1 = En retard`, `0 = À temps`).
- **Seuil de décision métier :** **`0.4345`** (calibré sur validation pour un rappel minimal ≥ 85 % sur les commandes en retard).
- **Performances sur le jeu de test (seuil `0.4345`) :**
  - Recall (classe 1) : **84,25 %** | F1-score : **71,90 %** | Précision : **62,71 %** | ROC-AUC : **71,24 %**.
- **Format MLflow :** sauvegardé dans `models/mlflow_model/` avec signature d'entrée/sortie, exemple de données et `pyfunc_predict_fn="predict_proba"`, puis rechargé par l'API via `mlflow.pyfunc.load_model()`.

### Regénérer la sérialisation MLflow
```bash
python scripts/serialize_model_mlflow.py
```
Pour enregistrer aussi un run dans un serveur MLflow (local `mlruns/` ou DagsHub si `MLFLOW_TRACKING_URI` est défini dans `.env`) :
```bash
python scripts/serialize_model_mlflow.py --log-run
```

---

## 3. Démarrage rapide (en local)

### Étape 1 — Cloner le dépôt et installer les dépendances
```bash
git clone https://github.com/Nadi-0804/Delais_de_Livraison.git
cd Delais_de_Livraison
python -m venv .venv
# Windows (PowerShell) :
.venv\Scripts\Activate.ps1
# Linux / macOS :
# source .venv/bin/activate
pip install -r requirements.txt
```

### Étape 2 — Configurer les variables d'environnement (optionnel)
```bash
cp .env.example .env
```

### Étape 3 — Lancer l'API FastAPI
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```
- Documentation interactive Swagger UI : http://localhost:8080/docs
- Documentation ReDoc : http://localhost:8080/redoc

---

## 4. Endpoints disponibles et exemples d'utilisation

| Méthode | Endpoint | Rôle |
| --- | --- | --- |
| `GET` | `/health` | Vérifie que le service répond (`200 OK`) |
| `GET` | `/ready` | Vérifie que le modèle MLflow est bien chargé en mémoire |
| `GET` | `/model-info` | Retourne la version du modèle, les variables attendues et le seuil métier |
| `POST` | `/predict` | Retourne la prédiction de retard pour une commande |
| `POST` | `/api/v1/predict` | Alias versionné de `/predict` |
| `POST` | `/predict/batch` | Retourne les prédictions pour un lot de commandes (jusqu'à 500) |

### Exemple d'appel `POST /predict`
```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Warehouse_block": "D",
    "Mode_of_Shipment": "Flight",
    "Customer_care_calls": 4,
    "Customer_rating": 2,
    "Cost_of_the_Product": 177,
    "Prior_purchases": 3,
    "Product_importance": "low",
    "Gender": "F",
    "Discount_offered": 44,
    "Weight_in_gms": 1233
  }'
```

### Exemple de réponse JSON
```json
{
  "prediction": 1,
  "label": "En retard",
  "delay_probability": 0.9752,
  "delay_risk_percent": 97.52,
  "risk_level": "Élevé",
  "decision_threshold": 0.4345,
  "recommendations": [
    "Aviser proactivement le client d'un risque élevé de retard.",
    "Prioriser la préparation et l'expédition du colis.",
    "Vérifier la disponibilité du transporteur et prévoir un suivi renforcé."
  ],
  "model_version": "1.0.0"
}
```

---

## 5. Tests automatisés

Les tests vérifient `/health`, `/ready`, `/model-info`, `/predict` (valide et invalide), `/api/v1/predict`, `/predict/batch` ainsi que le temps de réponse (`< 1 s`).

```bash
python -m unittest discover -s test -v
# ou avec pytest (si installé) :
pytest test/test_api.py -v
```

---

## 6. Conteneurisation Docker (préparée pour la suite du déploiement)

```bash
# Construire l'image Docker
docker build -t shopexpress-api:v1 .

# Lancer le conteneur localement sur le port 8080
docker run -p 8080:8080 shopexpress-api:v1
```
L'API est ensuite accessible sur `http://localhost:8080` (et prête pour un déploiement futur sur **Google Cloud Run**).
