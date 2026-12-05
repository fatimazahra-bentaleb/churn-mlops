"""Étape 2 : registre MLflow — alias champion et export du modèle."""
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

PROJET = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{PROJET / 'mlflow.db'}"
NOM_MODELE = "churn-model"
ALIAS = "champion"
EXPORT = PROJET / "model" / "model.joblib"


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(TRACKING_URI)
    return MlflowClient()


def meilleure_version() -> tuple[str, float]:
    """Renvoie (numéro de version, AUC) de la version de meilleure AUC."""
    client = _client()
    versions = client.search_model_versions(f"name='{NOM_MODELE}'")
    if not versions:
        raise ValueError(f"Aucune version enregistrée pour {NOM_MODELE}")
    scores = []
    for v in versions:
        auc = client.get_run(v.run_id).data.metrics.get("auc")
        if auc is not None:
            scores.append((v.version, auc))
            print(f"  version {v.version} : AUC = {auc:.4f}")
    return max(scores, key=lambda s: s[1])


def promouvoir_meilleur() -> str:
    """Donne l'alias champion à la version de meilleure AUC."""
    version, auc = meilleure_version()
    _client().set_registered_model_alias(NOM_MODELE, ALIAS, version)
    print(f"Alias '{ALIAS}' -> version {version} (AUC = {auc:.4f})")
    return version


def exporter_champion() -> str:
    """Sauvegarde le modèle champion dans model/model.joblib."""
    _client()
    modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@{ALIAS}")
    EXPORT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, EXPORT)
    print(f"Champion exporté dans {EXPORT}")
    return str(EXPORT)


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()