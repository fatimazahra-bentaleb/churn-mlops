"""Étape 1 : entraîner un modèle de churn et tout tracer dans MLflow."""
import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Chemins absolus : le script marche depuis le terminal ET depuis Airflow
PROJET = Path(__file__).resolve().parents[1]
DONNEES = PROJET / "data" / "processed" / "clients_propres.csv"
TRACKING_URI = f"sqlite:///{PROJET / 'mlflow.db'}"
EXPERIENCE = "churn-telecom"
NOM_MODELE = "churn-model"

NUMERIQUES = ["anciennete_mois", "charges_mensuelles",
              "data_go_mois", "nb_appels_service_client"]
CATEGORIELLES = ["contrat", "forfait", "region"]
CIBLE = "churn"


def configurer_mlflow() -> None:
    """Base mlflow.db + expérience churn-telecom (artefacts dans mlruns/)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(EXPERIENCE,
                                 artifact_location=(PROJET / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIENCE)


def construire_pipeline(model: str, C: float, n_estimators: int,
                        max_depth: int | None) -> Pipeline:
    """Standardisation + one-hot, puis régression logistique ou forêt aléatoire."""
    pretraitement = ColumnTransformer([
        ("num", StandardScaler(), NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),
    ])
    if model == "logreg":
        classifieur = LogisticRegression(C=C, max_iter=1000)
    elif model == "rf":
        classifieur = RandomForestClassifier(n_estimators=n_estimators,
                                             max_depth=max_depth,
                                             random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Modèle inconnu : {model} (attendu : logreg ou rf)")
    return Pipeline([("pretraitement", pretraitement), ("classifieur", classifieur)])


def entrainer(data: str = str(DONNEES), model: str = "logreg", C: float = 1.0,
              n_estimators: int = 100, max_depth: int | None = None) -> dict:
    """Entraîne, évalue, enregistre dans MLflow et inscrit au registre."""
    configurer_mlflow()

    df = pd.read_csv(data)
    X = df[NUMERIQUES + CATEGORIELLES]
    y = df[CIBLE]
    # Découpage 80/20 stratifié (même proportion de churn dans les deux parties)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    pipeline = construire_pipeline(model, C, n_estimators, max_depth)

    nom_run = f"logreg_C{C}" if model == "logreg" else f"rf_{n_estimators}_d{max_depth}"
    with mlflow.start_run(run_name=nom_run) as run:
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        pred = pipeline.predict(X_test)

        # Paramètres
        params = {"model": model, "test_size": 0.2, "random_state": 42}
        if model == "logreg":
            params["C"] = C
        else:
            params["n_estimators"] = n_estimators
            params["max_depth"] = max_depth
        mlflow.log_params(params)

        # Métriques
        metriques = {
            "auc": roc_auc_score(y_test, proba),
            "f1": f1_score(y_test, pred),
            "accuracy": accuracy_score(y_test, pred),
        }
        mlflow.log_metrics(metriques)

        # Modèle + signature, et inscription au registre sous churn-model
        signature = infer_signature(X_train, pipeline.predict_proba(X_train)[:, 1])
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
            registered_model_name=NOM_MODELE,
            # MLflow 3.18 sauvegarde avec skops : on autorise les arbres sklearn
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    print(f"Run {nom_run} ({run.info.run_id}) : "
          + ", ".join(f"{k}={v:.4f}" for k, v in metriques.items()))
    return {"run_id": run.info.run_id, "run_name": nom_run, **metriques}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Entraîne un modèle de churn")
    p.add_argument("--data", default=str(DONNEES))
    p.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--n_estimators", type=int, default=100)
    p.add_argument("--max_depth", type=int, default=None)
    a = p.parse_args()
    entrainer(a.data, a.model, a.C, a.n_estimators, a.max_depth)