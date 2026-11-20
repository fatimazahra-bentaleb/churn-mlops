from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import pytest

from pipeline import nettoyer
from schema import schema_clients

BRUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "clients.csv"


@pytest.fixture
def df_brut():
    return pd.read_csv(BRUT)


def test_donnees_brutes_violent_le_contrat(df_brut):
    with pytest.raises(pa.errors.SchemaErrors):
        schema_clients.validate(df_brut, lazy=True)


def test_donnees_nettoyees_respectent_le_contrat(df_brut):
    schema_clients.validate(nettoyer(df_brut), lazy=True)  # lève une erreur si violation


def test_taux_de_churn_plausible(df_brut):
    taux = nettoyer(df_brut)["churn"].mean()
    assert 0.10 <= taux <= 0.60
