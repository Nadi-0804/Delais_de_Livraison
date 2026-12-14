# ShopExpress Radar — Prédiction du risque de retard de livraison (Déploiement UA 3)

**Équipe 04 :** Nadia Rachelle Gouroubera & Sokhna Aminata Mbacké  
**Cours :** `031111 IFM` — Projet IA : Méthodologie et déploiement (Collège la Cité)  
**Application en ligne (Netlify) :** https://shopexpress-radar.netlify.app/

Ce dépôt contient la solution complète **ShopExpress Radar** (entièrement traduite en français, **modèle final `v2.0.0` à 7 variables sans fuite de données ni biais de genre**) : modélisation (Jalons 1 & 2), sérialisation structurée avec **MLflow**, **API REST FastAPI**, **interface web ShopExpress Radar** (portail Connexion/Inscription avec 3 rôles métiers, Tableau de bord opérationnel, Analyse SHAP et Guide d'utilisation), **12 tests automatisés**, **conteneurisation Docker** validée et **déploiement web en ligne sur Netlify**.

---

## 1. Arbitrage scientifique final (10 vs 8 vs 7 variables)

Suite au retour du Jalon 2 sur le risque de fuite de données (`appels_service_client`, `note_client`) et l'équité (`genre`), une comparaison contrôlée sur les mêmes partitions stratifiées (`7 699 / 1 650 / 1 650`, `random_state=42`) a été menée :

| Scénario | Seuil | Accuracy | Précision | Rappel | F1-score | ROC-AUC | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 variables *(Jalon 2 initial)* | `0,4345` | 60,73 % | 62,71 % | 84,25 % | 71,90 % | 71,24 % | 493 | 155 |
| 8 variables *(sans appels ni note)* | `0,4407` | 61,76 % | 63,61 % | 83,84 % | 72,34 % | 71,99 % | 472 | 159 |
| **7 variables retenues *(sans appels, note ni genre)*** | **`0,4406`** | **61,88 %** | **63,66 %** | **84,04 %** | **72,45 %** | **71,98 %** | **472** | **157** |

Retirer ces 3 variables améliore le F1-score (`+0,55 pt`), le ROC-AUC (`+0,74 pt`), réduit de **21** les fausses alertes et garantit que seules des données réellement disponibles à l'expédition (et non discriminatoires) sont utilisées.

---

## 2. Les 7 variables finales en français

| Colonne originale (`Original.csv`) | Variable française (`v2.0.0`) | Valeurs acceptées |
| --- | --- | --- |
| `Warehouse_block` | `bloc_entrepot` | `"A"`, `"B"`, `"C"`, `"D"`, `"F"` |
| `Mode_of_Shipment` | `mode_expedition` | `"Avion"`, `"Route"`, `"Bateau"` |
| `Cost_of_the_Product` | `cout_produit` | Nombre (`$` > 0) |
| `Prior_purchases` | `achats_precedents` | Entier (`0` à `100`) |
| `Product_importance` | `importance_produit` | `"faible"`, `"moyenne"`, `"élevée"` |
| `Discount_offered` | `rabais_offert` | Nombre (`0` à `100` %) |
| `Weight_in_gms` | `poids_colis_g` | Nombre (`g` > 0) |
| `Reached.on.Time_Y.N` *(cible)* | `retard_livraison` | `1` = En retard, `0` = À temps |

*Colonnes exclues de façon justifiée :* `id_commande` (identifiant), `appels_service_client` et `note_client` (risque de fuite post-expédition), `genre` (équité et impact quasi nul).

---

## 3. Lancement rapide

### Option A — En ligne (sans installation, web & mobile)
Ouvrir directement : **https://shopexpress-radar.netlify.app/**

### Option B — Avec Docker (API FastAPI + MLflow + Interface web)
```bash
docker build -t shopexpress-api:v1 .
docker run --rm -p 8080:8080 shopexpress-api:v1
```
- **Interface web ShopExpress :** http://127.0.0.1:8080
- **Documentation API Swagger :** http://127.0.0.1:8080/docs

### Option C — En local avec Python
```bash
pip install -r requirements.txt
python scripts/serialize_model_mlflow.py
python -m unittest discover -s test -v
uvicorn app.main:app --host 127.0.0.1 --port 8080
```

---

## 4. Exemple d'appel `POST /predict` (`v2.0.0`)
```bash
curl -X POST http://127.0.0.1:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "bloc_entrepot": "D",
    "mode_expedition": "Avion",
    "cout_produit": 177,
    "achats_precedents": 3,
    "importance_produit": "faible",
    "rabais_offert": 44,
    "poids_colis_g": 1233
  }'
```
