"""Étape 5 : consommer le modèle champion depuis le registre MLflow."""
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

PROJET = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri(f"sqlite:///{PROJET / 'mlflow.db'}")

# On charge le modèle par son ALIAS, pas par un numéro de version
modele = mlflow.sklearn.load_model("models:/churn-model@champion")

# 3 clients du jeu de données
clients = pd.read_csv(PROJET / "data" / "processed" / "clients_propres.csv").sample(3, random_state=1)
X = clients.drop(columns=["client_id", "churn"])

clients["proba_churn"] = modele.predict_proba(X)[:, 1].round(3)
clients["prediction"] = modele.predict(X)
print(clients[["client_id", "contrat", "anciennete_mois", "charges_mensuelles",
               "nb_appels_service_client", "churn", "proba_churn", "prediction"]]
      .to_string(index=False))