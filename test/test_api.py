"""
Tests automatisés de l'API ShopExpress (modèle final 7 variables sans fuite — UA3).
"""

from __future__ import annotations

import time
import unittest

from fastapi.testclient import TestClient

from app.main import app

COMMANDE_RISQUE_ELEVE = {
    "bloc_entrepot": "D",
    "mode_expedition": "Avion",
    "cout_produit": 177,
    "achats_precedents": 3,
    "importance_produit": "faible",
    "rabais_offert": 44,
    "poids_colis_g": 1233,
}

COMMANDE_A_TEMPS = {
    "bloc_entrepot": "F",
    "mode_expedition": "Bateau",
    "cout_produit": 250,
    "achats_precedents": 6,
    "importance_produit": "faible",
    "rabais_offert": 2,
    "poids_colis_g": 5500,
}


class TestShopExpressAPI(unittest.TestCase):
    """Suite de tests de bout en bout pour l'API ShopExpress (7 variables finales)."""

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
        self.assertEqual(body["model_version"], "2.0.0")

    def test_model_info_endpoint(self) -> None:
        response = self.client.get("/model-info")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(len(body["features"]), 7)
        self.assertIn("rabais_offert", body["features"])
        self.assertIn("poids_colis_g", body["features"])
        self.assertNotIn("genre", body["features"])
        self.assertNotIn("appels_service_client", body["features"])
        self.assertNotIn("note_client", body["features"])
        self.assertAlmostEqual(body["decision_threshold"], 0.4406, places=3)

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
