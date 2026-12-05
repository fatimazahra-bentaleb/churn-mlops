import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(os.getenv(
    "MODEL_PATH", Path(__file__).resolve().parent.parent / "model" / "model.joblib"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0")
SEUIL = 0.5
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)      # chargé une seule fois au démarrage
    yield
    state.clear()


app = FastAPI(title="Churn API", version=MODEL_VERSION, lifespan=lifespan)


class Client(BaseModel):
    anciennete_mois: int = Field(ge=0, le=72)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Nord", "Centre", "Sud", "Oriental"]
    charges_mensuelles: float = Field(gt=0, le=1000)
    data_go_mois: float = Field(ge=0, le=500)
    nb_appels_service_client: int = Field(ge=0, le=50)

    model_config = ConfigDict(json_schema_extra={"example": {
        "anciennete_mois": 2, "contrat": "Mensuel", "forfait": "Prepaye",
        "region": "Nord", "charges_mensuelles": 80.0, "data_go_mois": 10.0,
        "nb_appels_service_client": 5}})


class Prediction(BaseModel):
    probabilite: float
    classe: int
    version_modele: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    df = pd.DataFrame([client.model_dump()])
    proba = float(state["model"].predict_proba(df)[0, 1])
    return Prediction(probabilite=proba, classe=int(proba >= SEUIL),
                      version_modele=MODEL_VERSION)