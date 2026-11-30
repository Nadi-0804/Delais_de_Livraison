"""
Tests automatisés de l'API ShopExpress (UA3 — Déploiement).

Couvre les tests essentiels présentés dans le Module 1 (section 2.4 et 3.4) :
- GET /health -> 200 OK
- GET /ready -> 200 OK et ready == True (modèle MLflow chargé)
- GET /model-info -> métadonnées structurées cohérentes
- POST /predict et POST /api/v1/predict avec données valides -> prédiction cohérente
- POST /predict/batch -> prédiction par lot
- POST /predict avec données invalides -> erreur 422 claire
- Temps de réponse moyen / unitaire < 1 seconde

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

VALID_ORDER_HIGH_RISK = {
    "Warehouse_block": "D",
    "Mode_of_Shipment": "Flight",
    "Customer_care_calls": 4,
    "Customer_rating": 2,
    "Cost_of_the_Product": 177,
    "Prior_purchases": 3,
    "Product_importance": "low",
    "Gender": "F",
    "Discount_offered": 44,
    "Weight_in_gms": 1233,
}

VALID_ORDER_LOWER_RISK = {
    "Warehouse_block": "F",
    "Mode_of_Shipment": "Ship",
    "Customer_care_calls": 6,
    "Customer_rating": 3,
    "Cost_of_the_Product": 250,
    "Prior_purchases": 5,
    "Product_importance": "low",
    "Gender": "M",
    "Discount_offered": 2,
    "Weight_in_gms": 5200,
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

    def test_root_endpoint(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "online")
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
        self.assertAlmostEqual(body["decision_threshold"], 0.4345, places=3)

    def test_predict_valid_order(self) -> None:
        start = time.perf_counter()
        response = self.client.post("/predict", json=VALID_ORDER_HIGH_RISK)
        elapsed = time.perf_counter() - start

        self.assertEqual(response.status_code, 200)
        self.assertLess(elapsed, 1.0, f"Latence trop élevée : {elapsed:.3f}s")

        body = response.json()
        self.assertIn(body["prediction"], (0, 1))
        self.assertIn(body["label"], ("En retard", "À temps"))
        self.assertGreaterEqual(body["delay_probability"], 0.0)
        self.assertLessEqual(body["delay_probability"], 1.0)
        self.assertIn(body["risk_level"], ("Faible", "Modéré", "Élevé"))
        self.assertTrue(len(body["recommendations"]) >= 1)
        # Avec un rabais de 44 %, le modèle doit prédire un fort risque de retard
        self.assertEqual(body["prediction"], 1)

    def test_predict_versioned_endpoint_matches_default(self) -> None:
        res_default = self.client.post("/predict", json=VALID_ORDER_LOWER_RISK)
        res_v1 = self.client.post("/api/v1/predict", json=VALID_ORDER_LOWER_RISK)
        self.assertEqual(res_default.status_code, 200)
        self.assertEqual(res_v1.status_code, 200)
        self.assertEqual(res_default.json(), res_v1.json())

    def test_predict_batch_endpoint(self) -> None:
        response = self.client.post(
            "/predict/batch",
            json={"orders": [VALID_ORDER_HIGH_RISK, VALID_ORDER_LOWER_RISK]},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["count"], 2)
        self.assertEqual(len(body["predictions"]), 2)

    def test_predict_invalid_category_returns_422(self) -> None:
        invalid_payload = dict(VALID_ORDER_HIGH_RISK)
        invalid_payload["Warehouse_block"] = "Z"
        response = self.client.post("/predict", json=invalid_payload)
        self.assertEqual(response.status_code, 422)
        body = response.json()
        self.assertEqual(body["error"], "Données d'entrée invalides")
        self.assertIn("details", body)

    def test_predict_missing_field_returns_422(self) -> None:
        incomplete_payload = dict(VALID_ORDER_HIGH_RISK)
        del incomplete_payload["Weight_in_gms"]
        response = self.client.post("/predict", json=incomplete_payload)
        self.assertEqual(response.status_code, 422)

    def test_predict_negative_weight_returns_422(self) -> None:
        invalid_payload = dict(VALID_ORDER_HIGH_RISK)
        invalid_payload["Weight_in_gms"] = -500
        response = self.client.post("/predict", json=invalid_payload)
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
