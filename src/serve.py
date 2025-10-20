
from fastapi import FastAPI
from pydantic import BaseModel
from joblib import load
import numpy as np
import pandas as pd

app = FastAPI(title="fraud-mlops API")

# Carrega modelo treinado
_model = load("models/model.joblib")

class Features(BaseModel):
    features: list[float]

@app.post("/predict")
def predict(item: Features):
    x = np.array(item.features).reshape(1, -1)
    score = float(_model.predict_proba(x)[0,1])
    return {"score": score}
