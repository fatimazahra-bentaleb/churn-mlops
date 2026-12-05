from fastapi.testclient import TestClient
from src.app import app

RISQUE = {"anciennete_mois": 2, "contrat": "Mensuel", "forfait": "Prepaye",
          "region": "Nord", "charges_mensuelles": 80.0, "data_go_mois": 10.0,
          "nb_appels_service_client": 5}


def test_health():
    with TestClient(app) as c:        # le `with` charge le modèle (lifespan)
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"


def test_probabilite_dans_0_1():
    with TestClient(app) as c:
        p = c.post("/predict", json=RISQUE).json()["probabilite"]
        assert 0.0 <= p <= 1.0


def test_client_recent_mensuel_a_risque():
    with TestClient(app) as c:
        assert c.post("/predict", json=RISQUE).json()["classe"] == 0   # CASSÉ VOLONTAIREMENT (devrait être 1)


def test_contrat_inconnu_422():
    with TestClient(app) as c:
        r = c.post("/predict", json={**RISQUE, "contrat": "Inconnu"})
        assert r.status_code == 422


def test_borne_anciennete_422():
    with TestClient(app) as c:
        assert c.post("/predict", json={**RISQUE, "anciennete_mois": 100}).status_code == 422