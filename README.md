# ShopExpress — Prédiction du risque de retard de livraison (Déploiement UA 3)

**Équipe 04 :** Nadia Rachelle Gouroubera & Sokhna Aminata Mbacké  
**Cours :** `031111 IFM` — Projet IA : Méthodologie et déploiement (Collège la Cité)  
**Application en ligne (GitHub Pages) :** https://nadi-0804.github.io/Delais_de_Livraison/

Ce dépôt contient la solution complète **ShopExpress** (entièrement traduite en français) : modélisation (Jalons 1 & 2), sérialisation structurée avec **MLflow**, **API REST FastAPI**, **interface web visuelle ShopExpress**, tests automatisés et **conteneurisation Docker** validée.

---

## 1. Architecture du projet (structure du Module 1 UA 3)

```text
Delais_de_Livraison/
├── app/
│   ├── __init__.py
│   ├── main.py                # API FastAPI + service de l'interface web ShopExpress
│   ├── model_loader.py        # Chargement structuré via mlflow.pyfunc.load_model() (repli joblib)
│   ├── utils.py               # Schémas Pydantic (10 variables en français) et recommandations métier
│   └── static/                # Interface web visuelle ShopExpress (HTML, CSS, JS)
│       ├── index.html
│       ├── style.css
│       └── app.js
├── models/
│   ├── mlflow_model/          # Modèle sérialisé au format MLflow (MLmodel, model.pkl, signature FR)
│   ├── model_metadata.json    # Métadonnées, seuil métier (0.4345), version 1.1.0 et top SHAP
│   └── shopexpress_modele_original.joblib
├── scripts/
│   └── serialize_model_mlflow.py  # Script reproductible de sérialisation et vérification MLflow
├── test/
│   └── test_api.py            # 12 tests automatisés (API, interface web, validation et latence)
├── requirements.txt           # Dépendances Python épinglées (UTF-8, compatibles Linux/Docker)
├── .env.example               # Modèle de variables d'environnement (ne jamais commiter .env)
├── Dockerfile                 # Recette Docker (python:3.13-slim, port 8080, compatible Cloud Run)
├── .dockerignore              # Fichiers exclus du contexte de build Docker
├── journal_de_projet.md       # Journal complet (Jalons 1, 2 & 3, risques et critères Go/No-Go)
├── README.md
└── Original_Jalon2_ShopExpress.ipynb  # Notebook de modélisation avec variables traduites en français
```

---

## 2. Correspondance des variables traduites en français

| Colonne originale (`Original.csv`) | Variable française (Notebook, MLflow & API) | Valeurs acceptées |
| --- | --- | --- |
| `Warehouse_block` | `bloc_entrepot` | `"A"`, `"B"`, `"C"`, `"D"`, `"F"` |
| `Mode_of_Shipment` | `mode_expedition` | `"Avion"`, `"Route"`, `"Bateau"` |
| `Customer_care_calls` | `appels_service_client` | Entier (`0` à `20`) |
| `Customer_rating` | `note_client` | Entier (`1` à `5`) |
| `Cost_of_the_Product` | `cout_produit` | Nombre (`$` > 0) |
| `Prior_purchases` | `achats_precedents` | Entier (`0` à `100`) |
| `Product_importance` | `importance_produit` | `"faible"`, `"moyenne"`, `"élevée"` |
| `Gender` | `genre` | `"F"`, `"M"` |
| `Discount_offered` | `rabais_offert` | Nombre (`0` à `100` %) |
| `Weight_in_gms` | `poids_colis_g` | Nombre (`g` > 0) |
| `Reached.on.Time_Y.N` *(cible)* | `retard_livraison` | `1` = En retard, `0` = À temps |

- **Modèle retenu :** `Régression logistique` (`C=0.01`, seuil métier **`0.4345`** pour un rappel ≥ 85 %).
- **Performances test :** Recall **84,25 %** | F1-score **71,90 %** | Précision **62,71 %** | ROC-AUC **71,24 %**.

---

## 3. Lancement avec Docker (recommandé)

```bash
# 1. Construire l'image Docker
docker build -t shopexpress-api:v1 .

# 2. Démarrer le conteneur sur le port 8080
docker run -p 8080:8080 shopexpress-api:v1
```

Une fois lancé, ouvrez dans votre navigateur :
- **Interface web ShopExpress :** http://127.0.0.1:8080
- **Documentation interactive Swagger (API) :** http://127.0.0.1:8080/docs

---

## 4. Lancement en local (sans Docker)

```bash
python -m venv .venv
# Windows (PowerShell) :
.venv\Scripts\Activate.ps1
# Linux / macOS :
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8080
```

### Regénérer la sérialisation MLflow
```bash
python scripts/serialize_model_mlflow.py
```

### Lancer les tests automatisés
```bash
python -m unittest discover -s test -v
```

---

## 5. Endpoints principaux et exemples `POST /predict`

| Méthode | Endpoint | Rôle |
| --- | --- | --- |
| `GET` | `/` (ou `/interface`) | Interface web visuelle ShopExpress |
| `GET` | `/api/info` | Résumé JSON du service et des routes |
| `GET` | `/health` | Vérifie que le service répond (`200 OK`) |
| `GET` | `/ready` | Vérifie que le modèle MLflow est bien chargé (`ready: true`) |
| `GET` | `/model-info` | Métadonnées, seuil, métriques test et top facteurs SHAP |
| `POST` | `/predict` (`/api/v1/predict`) | Prédiction unitaire du risque de retard |
| `POST` | `/predict/batch` | Prédiction par lot (jusqu'à 500 commandes) |

### Exemple `POST /predict` (variables en français)
```bash
curl -X POST http://127.0.0.1:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "bloc_entrepot": "D",
    "mode_expedition": "Avion",
    "appels_service_client": 4,
    "note_client": 2,
    "cout_produit": 177,
    "achats_precedents": 3,
    "importance_produit": "faible",
    "genre": "F",
    "rabais_offert": 44,
    "poids_colis_g": 1233
  }'
```
