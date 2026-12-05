"""DAG mlops_entrainement : verifier_donnees -> entrainer_modele x4 (expand)
-> porte_qualite -> promouvoir -> exporter. Déclenché à la main."""
import sys
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.exceptions import AirflowFailException
from airflow.sdk import dag, task

# Racine du projet churn-mlops (le DAG est dans churn-mlops/dags/)
PROJET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJET / "src"))

DONNEES = PROJET / "data" / "processed" / "clients_propres.csv"
SEUIL_AUC = 0.75   # porte qualité : AUC minimale pour promouvoir

# Les 4 configurations à entraîner en parallèle
CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,                               # déclenché à la main
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["mlops", "churn"],
)
def mlops_entrainement():

    @task
    def verifier_donnees() -> str:
        """Vérifie que les données propres existent et ont les bonnes colonnes."""
        import pandas as pd
        from train import CATEGORIELLES, CIBLE, NUMERIQUES

        if not DONNEES.exists():
            raise FileNotFoundError(f"{DONNEES} introuvable : lancez dataops_preparation")
        df = pd.read_csv(DONNEES)
        manquantes = set(NUMERIQUES + CATEGORIELLES + [CIBLE]) - set(df.columns)
        if manquantes:
            raise ValueError(f"Colonnes manquantes : {manquantes}")
        if len(df) == 0:
            raise ValueError("Jeu de données vide")
        print(f"{len(df)} lignes, taux de churn = {df[CIBLE].mean():.2%}")
        return str(DONNEES)

    @task
    def entrainer_modele(data: str, config: dict) -> dict:
        """Une instance par configuration (dynamic task mapping)."""
        from train import entrainer

        return entrainer(data=data, **config)

    @task(retries=0)   # inutile de réessayer : le résultat ne changerait pas
    def porte_qualite(resultats: list[dict]) -> float:
        """Bonus : fait échouer le DAG si la meilleure AUC est < SEUIL_AUC."""
        meilleur = max(resultats, key=lambda r: r["auc"])
        print(f"Meilleur run : {meilleur['run_name']} (AUC = {meilleur['auc']:.4f}), "
              f"seuil = {SEUIL_AUC}")
        if meilleur["auc"] < SEUIL_AUC:
            raise AirflowFailException(
                f"Porte qualité : meilleure AUC {meilleur['auc']:.4f} < {SEUIL_AUC}, "
                "aucun modèle n'est promu.")
        print("Porte qualité franchie.")
        return meilleur["auc"]

    @task
    def promouvoir(resultats: list[dict]) -> str:
        """Donne l'alias champion à la meilleure version du registre."""
        from promote import promouvoir_meilleur

        for r in resultats:
            print(f"{r['run_name']} : AUC = {r['auc']:.4f}")
        return promouvoir_meilleur()

    @task
    def exporter(version: str) -> str:
        """Exporte le champion dans model/model.joblib."""
        from promote import exporter_champion

        print(f"Export de la version {version}")
        return exporter_champion()

    data = verifier_donnees()
    # expand : 4 tâches entrainer_modele en parallèle, une par configuration
    resultats = entrainer_modele.partial(data=data).expand(config=CONFIGS)
    porte = porte_qualite(resultats)
    promotion = promouvoir(resultats)
    porte >> promotion          # promouvoir ne démarre que si la porte est franchie
    exporter(promotion)


mlops_entrainement()