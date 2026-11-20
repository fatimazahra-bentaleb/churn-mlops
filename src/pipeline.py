"""Logique de nettoyage, indépendante d'Airflow (testable avec pytest)."""
from pathlib import Path

import numpy as np
import pandas as pd

COLONNES_NUMERIQUES = ["anciennete_mois", "charges_mensuelles",
                       "data_go_mois", "nb_appels_service_client"]
COLONNES_A_IMPUTER = ["charges_mensuelles", "data_go_mois"]


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Fonction pure : ne modifie pas df, renvoie une nouvelle table propre."""
    propre = df.copy()
    # 1. Suppression des doublons (même client_id)
    propre = propre.drop_duplicates(subset="client_id", keep="first")
    # 2. Valeurs négatives -> manquantes
    for col in COLONNES_NUMERIQUES:
        propre.loc[propre[col] < 0, col] = np.nan
    # 3. Imputation par la médiane
    for col in COLONNES_A_IMPUTER:
        propre[col] = propre[col].fillna(propre[col].median())
    return propre.reset_index(drop=True)


def preparer(entree: str = "data/raw/clients.csv",
             sortie: str = "data/processed/clients_propres.csv") -> str:
    """Lit le CSV brut, le nettoie et écrit le CSV propre. Renvoie le chemin de sortie."""
    df = pd.read_csv(entree)
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    nettoyer(df).to_csv(sortie, index=False)
    return sortie


if __name__ == "__main__":
    print("Données propres écrites dans", preparer())
