# Journal de projet — ShopExpress (Prédiction des retards de livraison)

- **Cours :** 031111 IFM — Projet IA : Méthodologie et déploiement (Collège la Cité)
- **Équipe :** Équipe 04 — Nadia Rachelle Gouroubera et Sokhna Aminata Mbacké
- **Dépôt GitHub :** https://github.com/Nadi-0804/Delais_de_Livraison
- **Objectif :** Prédire si une commande risque d'être livrée en retard (`1 = En retard`, `0 = À temps`) afin d'aider l'équipe logistique ShopExpress à prioriser les commandes à risque.

---

## Résumé des jalons précédents

### Jalon #1 — Cadrage et exploration des données (16 sept. – 7 oct. 2026)
- Définition du périmètre ShopExpress : classification binaire du risque de retard (exclusion du nombre exact de jours de retard et de l'optimisation d'itinéraires).
- Sélection du jeu de données `Original.csv` (E-Commerce Shipping Data — `10 999` commandes, `10` variables explicatives, `ID` exclu, cible `Reached.on.Time_Y.N`).
- Constats : aucune valeur manquante ni doublon ; classes déséquilibrées (`59,7 %` en retard / `40,3 %` à temps) ; vigilance sur la disponibilité réelle des variables au moment de l'expédition (`Customer_care_calls`, `Customer_rating`, `Discount_offered`) et sur l'usage éthique de `Gender`.

### Jalon #2 — Modélisation, optimisation et sélection (10 oct. – 11 nov. 2026)
- Expérimentation comparative entre le jeu original (`10` variables) et un jeu enrichi de 6 variables synthétiques (`shop.csv`). **Décision :** conserver uniquement `Original.csv` pour rester fidèle aux observations réelles.
- Séparation stratifiée `70 %` entraînement (`7 699`) / `15 %` validation (`1 650`) / `15 %` test (`1 650`), `random_state=42`.
- Comparaison et optimisation (GridSearchCV / RandomizedSearchCV, 5 plis stratifiés) de 4 classificateurs : Régression logistique, Arbre de décision, Random Forest, Gradient Boosting.
- **Modèle retenu sur validation :** `Régression logistique` (`C=0.01`, `class_weight=None`) intégrée dans un `Pipeline` scikit-learn (`ColumnTransformer` + `SimpleImputer` + `StandardScaler` + `OneHotEncoder`).
- **Calibration du seuil sur validation :** seuil retenu à **`0.4345`** (politique métier : rappel minimal ≥ 85 % sur les retards).
- **Performances finales sur le jeu de test (seuil `0.4345`) :**
  - Recall (classe 1 — retard) : **`84,25 %`** (`155` faux négatifs contre `298` au seuil 0,50)
  - F1-score (classe 1 — retard) : **`71,90 %`**
  - Précision (classe 1 — retard) : **`62,71 %`** (`493` faux positifs)
  - Accuracy : **`60,73 %`**
  - ROC-AUC : **`71,24 %`**
- Suivi des expériences configuré avec MLflow sur DagsHub pour chaque membre de l'équipe.

---

## Jalon #3 — Phase de déploiement (UA3 — Modules 1 & 2)

### Entrée 1 — 29 novembre 2026 : Préparation du déploiement (Sérialisation MLflow, API FastAPI, organisation)
- **Travail réalisé :**
  1. **Sérialisation structurée avec MLflow :** création du script `scripts/serialize_model_mlflow.py` exportant le pipeline scikit-learn validé au format MLflow dans `models/mlflow_model/` (`MLmodel`, `model.pkl`, `conda.yaml`, `python_env.yaml`, `requirements.txt`, signature d'entrées/sorties et `input_example`), accompagné de `models/model_metadata.json` (seuil `0.4345`, métriques, version `1.0.0`).
  2. **Préparation de l'API FastAPI :** mise en place de `app/main.py`, `app/model_loader.py` (chargement prioritaire via `mlflow.pyfunc.load_model()`) et `app/utils.py` (validation Pydantic, formatage du niveau de risque et recommandations logistiques). Endpoints exposés : `/health`, `/ready`, `/model-info`, `/predict`, `/api/v1/predict`, `/predict/batch`, `/api/v1/predict/batch`.
  3. **Organisation du dépôt selon le Module 1 :** ajout de `test/test_api.py`, `Dockerfile`, `.dockerignore`, `.env.example`, `README.md`, `journal_de_projet.md` et nettoyage/épinglage de `requirements.txt` (retrait des dépendances spécifiques Windows).
- **Décisions techniques :**
  - Utiliser `pyfunc_predict_fn="predict_proba"` et le format `cloudpickle` dans MLflow afin que `mlflow.pyfunc.load_model()` retourne directement les probabilités de classe et permette d'appliquer le seuil métier `0.4345` sans dépendre de `skops` en production.
  - Convertir les colonnes numériques en `float64` dans la signature MLflow et dans `app/utils.py` afin d'éviter toute erreur de schéma entre entiers et flottants à l'inférence.
  - Ne jamais journaliser de données personnelles identifiantes (PII) dans les logs d'API ; ne journaliser que la classe prédite, la probabilité, le niveau de risque et la latence.
  - Conserver tous les fichiers du Jalon 2 intacts à la racine pour assurer la continuité et la traçabilité.
- **Risques identifiés pour le déploiement (Module 1 & 2) :**
  - *Fuite de données / disponibilité des variables* : vérifier avec le métier que `Customer_care_calls` et `Customer_rating` sont bien disponibles au moment de l'appel en production (sinon prévoir un réentraînement sans ces variables).
  - *Compromis fausses alertes* : le seuil `0.4345` réduit nettement les retards manqués mais augmente les fausses alertes ; le seuil reste configurable via `DECISION_THRESHOLD` dans `.env`.
  - *Incompatibilité d'environnement* : mitigation par épinglage strict dans `requirements.txt` et base Docker `python:3.13-slim`.
  - *Dérive en production (Data / Concept Drift)* : à monitorer dans la suite du Jalon 3 (journalisation anonymisée des entrées/sorties et plan de réentraînement).

### Entrée 2 — 9 décembre 2026 : Francisation complète, validation Docker et interface web ShopExpress
- **Travail réalisé :**
  1. **Traduction complète des variables en français :** renommage des 10 variables explicatives (`bloc_entrepot`, `mode_expedition`, `appels_service_client`, `note_client`, `cout_produit`, `achats_precedents`, `importance_produit`, `genre`, `rabais_offert`, `poids_colis_g`), des catégories (`Avion`, `Route`, `Bateau` ; `faible`, `moyenne`, `élevée`) et de la cible (`retard_livraison`) dans `Original_Jalon2_ShopExpress.ipynb`, ré-exécution complète du notebook et re-sérialisation MLflow (`v1.1.0`, écart `0.00e+00`).
  2. **Conteneurisation Docker validée localement :** build réussi de l'image `shopexpress-api:v1` (`python:3.13-slim`, port `8080`) et vérification en direct des endpoints `/health`, `/ready`, `/model-info` et `/predict` à l'intérieur du conteneur.
  3. **Interface web visuelle ShopExpress :** création de `app/static/` (HTML/CSS/JS autonomes sans dépendance externe) inspirée de notre maquette, servie directement par FastAPI sur `/` et connectée en temps réel à `/ready`, `/model-info` et `/predict` (formulaire français, jauge de risque animée, recommandations, historique local et carte du modèle).

### Entrée 3 — 9 décembre 2026 : Arbitrage fuite de données & équité (`v2.0.0` à 7 variables) et publication GitHub Pages
- **Travail réalisé :**
  1. **Arbitrage scientifique sur la fuite de données et l'équité (retour Jalon 2) :** comparaison contrôlée sur les mêmes partitions stratifiées entre 10 variables (F1 `71,90 %`, ROC-AUC `71,24 %`, 493 FP), 8 variables sans `appels_service_client`/`note_client` (F1 `72,34 %`, ROC-AUC `71,99 %`, 472 FP) et **7 variables sans appels, note ni `genre`** (seuil `0,4406`, Rappel **`84,04 %`**, Précision **`63,66 %`**, F1 **`72,45 %`**, ROC-AUC **`71,98 %`**, **472 FP / 157 FN**).
  2. **Mise à jour cohérente de toute la chaîne (`v2.0.0`) :** notebook `Original_Jalon2_ShopExpress.ipynb` ré-exécuté, modèle MLflow re-sérialisé (`écart 0.00`), API FastAPI et 12 tests validés, interface web ShopExpress + Guide d'utilisation mis à jour sur 7 variables, conteneur Docker `shopexpress-api:v1` reconstruit et validé.
  3. **Publication en ligne initiale :** export statique (`docs/`) avec poids exacts de la régression logistique (parité `2,22e-16` vérifiée sur 200 commandes).

### Entrée 4 — 13–14 décembre 2026 : ShopExpress Radar, contrôle d'accès par rôle et déploiement Netlify
- **Travail réalisé :**
  1. **Portail d'authentification et 3 rôles métiers (`auth.js`) :** ajout d'un écran Connexion / Inscription sécurisé par hachage **SHA-256 salé** (aucun mot de passe en clair stocké dans le dépôt ni dans le navigateur) et filtrage dynamique des modules selon le rôle (`Service à la clientèle`, `Équipe Logistique / Entrepôt`, `Équipe IA / Analyste`).
  2. **Tableau de bord opérationnel & ergonomie mobile :** refonte du Tableau de bord avec statistiques réelles par entrepôt et mode d'expédition, graphique en direct de la session, suppression de la redondance SHAP dans l'onglet Prédiction et optimisation complète pour smartphone.
  3. **Déploiement public sur Netlify :** mise en ligne à l'adresse professionnelle **`https://shopexpress-radar.netlify.app/`** (HTTPS actif, accès direct via code QR).

---

## Critères Go / No-Go pour la mise en production

| Critère | Seuil / Exigence | État actuel |
| --- | --- | --- |
| Modèle sérialisé en français (7 variables sans fuite) via MLflow | Écart `<= 1e-9` vs pipeline original | ✅ Validé (`v2.0.0`) |
| Endpoints de supervision opérationnels | `GET /health` = 200, `GET /ready` = True | ✅ Validé |
| Prédiction valide et gestion des erreurs | `POST /predict` = 200, entrées invalides = 422 clair | ✅ Validé (12/12 tests) |
| Latence locale et Docker | Temps de réponse `< 1 s` | ✅ Validé (~9 ms) |
| Conteneurisation Docker locale + interface web + Netlify | Image `shopexpress-api:v1` + `https://shopexpress-radar.netlify.app/` actives | ✅ Validé |
