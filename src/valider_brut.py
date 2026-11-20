"""Étape 2 : valider les données BRUTES contre le contrat et lister les règles violées."""
import pandas as pd
import pandera.pandas as pa

from schema import schema_clients

df = pd.read_csv("data/raw/clients.csv")
try:
    schema_clients.validate(df, lazy=True)
    print("Les données respectent le contrat.")
except pa.errors.SchemaErrors as err:
    erreurs = err.failure_cases
    print(f"{len(erreurs)} cas en échec\n")
    print(erreurs.groupby(["column", "check"]).size().rename("nb_echecs").to_string())
