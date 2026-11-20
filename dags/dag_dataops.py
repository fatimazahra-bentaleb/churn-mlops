"""DAG dataops_preparation : extraire -> nettoyer_donnees -> valider_donnees -> publier."""
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.sdk import dag, task

PROJET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJET / "src"))

BRUT = PROJET / "data" / "raw" / "clients.csv"
TRAVAIL = PROJET / "data" / "interim"
PUBLIE = PROJET / "data" / "processed" / "clients_propres.csv"


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["dataops", "churn"],
)
def dataops_preparation():

    @task
    def extraire() -> str:
        TRAVAIL.mkdir(parents=True, exist_ok=True)
        destination = TRAVAIL / "clients_extrait.csv"
        shutil.copy(BRUT, destination)
        print(f"Lot extrait : {destination}")
        return str(destination)

    @task
    def nettoyer_donnees(chemin: str) -> str:
        import pandas as pd
        from pipeline import nettoyer

        df = pd.read_csv(chemin)
        sortie = TRAVAIL / "clients_nettoye.csv"
        propre = nettoyer(df)
        propre.to_csv(sortie, index=False)
        print(f"{len(df)} lignes lues, {len(propre)} lignes après nettoyage : {sortie}")
        return str(sortie)

    @task
    def valider_donnees(chemin: str) -> str:
        import pandas as pd
        from schema import schema_clients

        df = pd.read_csv(chemin)
        schema_clients.validate(df, lazy=True)
        print(f"Contrat respecté : {len(df)} lignes valides")
        return chemin

    @task
    def publier(chemin: str) -> str:
        PUBLIE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(chemin, PUBLIE)
        print(f"Lot publié : {PUBLIE}")
        return str(PUBLIE)

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()
