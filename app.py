import os
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# 1. Créer l'application
app = FastAPI(title="API Churn")

# 2. Configuration
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_URI = os.getenv("MODEL_URI", "models:/churn-model@champion")

# 3. Charger le modèle une seule fois au lancement
mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(MODEL_URI)
print(f"Modèle chargé depuis : {MODEL_URI}")


# 4. Décrire les données attendues
class Client(BaseModel):
    age: int
    salaire: float
    abonnement: Literal["Basique", "Standard", "Premium"]
    anciennete: float
    consommation: float


# 5. Vérifier que l'API fonctionne
@app.get("/health")
def health():
    return {"status": "ok"}


# 6. Prédire le churn
@app.post("/predict")
def predict(client: Client):
    ligne = pd.DataFrame([client.model_dump()])

    ligne = pd.get_dummies(
        ligne,
        columns=["abonnement"],
        dtype=int,
    )

    ligne = ligne.reindex(
        columns=model.feature_names_in_,
        fill_value=0,
    )

    resultat = int(model.predict(ligne)[0])

    return {
        "churn": resultat,
        "message": (
            "Le client va partir"
            if resultat == 1
            else "Le client reste"
        ),
    }


# 7. Lancer avec : python main.py
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)