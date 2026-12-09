"""
Tests automatisés de l'API ShopExpress (variables en français — UA3 Déploiement).

Couvre les tests essentiels présentés dans le Module 1 (section 2.4 et 3.4) :
- GET /health -> 200 OK
- GET /ready -> 200 OK et ready == True (modèle MLflow chargé)
- GET /model-info -> métadonnées structurées en français cohérentes
- POST /predict et POST /api/v1/predict avec données valides -> prédiction cohérente
- POST /predict/batch -> prédiction par lot
- POST /predict avec données invalides -> erreur 422 claire
- Temps de réponse < 1 seconde

Exécution :
    python -m unittest discover -s test -v
    # ou avec pytest :
    pytest test/test_api.py -v
"""

from __future__ import annotations

import time
import unittest

from fastapi.testclient import TestClient

from app.main import app

COMMANDE_RISQUE_ELEVE = {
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

COMMANDE_A_TEMPS = {
    "bloc_entrepot": "F",
    "mode_expedition": "Bateau",
    "appels_service_client": 6,
    "note_client": 3,
    "cout_produit": 250,
    "achats_precedents": 5,
    "importance_produit": "faible",
    "genre": "M",
    "rabais_offert": 2,
    "poids_colis_g": 5200,
}


class TestShopExpressAPI(unittest.TestCase):
    """Suite de tests de bout en bout pour l'API ShopExpress."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_cm.__exit__(None, None, None)

    def test_root_serves_web_interface(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers.get("content-type", ""))
        self.assertIn("ShopExpress", response.text)

    def test_api_info_endpoint(self) -> None:
        response = self.client.get("/api/info")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "online")
        self.assertEqual(body["language"], "fr")
        self.assertIn("predict", body["endpoints"])

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_ready_endpoint_mlflow_loaded(self) -> None:
        response = self.client.get("/ready")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["ready"])
        self.assertTrue(body["model_loaded"])
        self.assertEqual(body["model_source"], "mlflow")

    def test_model_info_endpoint(self) -> None:
        response = self.client.get("/model-info")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(len(body["features"]), 10)
        self.assertIn("rabais_offert", body["features"])
        self.assertIn("poids_colis_g", body["features"])
        self.assertAlmostEqual(body["decision_threshold"], 0.4345, places=3)

    def test_predict_valid_high_risk_order(self) -> None:
        start = time.perf_counter()
        response = self.client.post("/predict", json=COMMANDE_RISQUE_ELEVE)
        elapsed = time.perf_counter() - start

        self.assertEqual(response.status_code, 200)
        self.assertLess(elapsed, 1.0, f"Latence trop élevée : {elapsed:.3f}s")

        body = response.json()
        self.assertEqual(body["prediction"], 1)
        self.assertEqual(body["label"], "En retard")
        self.assertGreaterEqual(body["delay_probability"], 0.70)
        self.assertEqual(body["risk_level"], "Élevé")
        self.assertTrue(len(body["recommendations"]) >= 1)

    def test_predict_valid_on_time_order_and_v1_alias(self) -> None:
        res_default = self.client.post("/predict", json=COMMANDE_A_TEMPS)
        res_v1 = self.client.post("/api/v1/predict", json=COMMANDE_A_TEMPS)
        self.assertEqual(res_default.status_code, 200)
        self.assertEqual(res_v1.status_code, 200)
        self.assertEqual(res_default.json(), res_v1.json())
        self.assertEqual(res_default.json()["prediction"], 0)
        self.assertEqual(res_default.json()["label"], "À temps")
        self.assertEqual(res_default.json()["risk_level"], "Faible")

    def test_predict_importance_without_accent_is_normalized(self) -> None:
        payload = dict(COMMANDE_A_TEMPS)
        payload["importance_produit"] = "elevee"
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)

    def test_predict_batch_endpoint(self) -> None:
        response = self.client.post(
            "/predict/batch",
            json={"orders": [COMMANDE_RISQUE_ELEVE, COMMANDE_A_TEMPS]},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["count"], 2)
        self.assertEqual(len(body["predictions"]), 2)

    def test_predict_invalid_category_returns_422(self) -> None:
        invalid_payload = dict(COMMANDE_RISQUE_ELEVE)
        invalid_payload["bloc_entrepot"] = "Z"
        response = self.client.post("/predict", json=invalid_payload)
        self.assertEqual(response.status_code, 422)
        body = response.json()
        self.assertEqual(body["error"], "Données d'entrée invalides")
        self.assertIn("details", body)

    def test_predict_missing_field_returns_422(self) -> None:
        incomplete_payload = dict(COMMANDE_RISQUE_ELEVE)
        del incomplete_payload["poids_colis_g"]
        response = self.client.post("/predict", json=incomplete_payload)
        self.assertEqual(response.status_code, 422)

    def test_predict_negative_weight_returns_422(self) -> None:
        invalid_payload = dict(COMMANDE_RISQUE_ELEVE)
        invalid_payload["poids_colis_g"] = -500
        response = self.client.post("/predict", json=invalid_payload)
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
