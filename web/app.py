"""Lille webserver til modellen.

Kør fra projekt-roden:  uvicorn web.app:app --reload
Åbn http://127.0.0.1:8000
"""
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

prep = joblib.load("data/processed/preprocessing.joblib")
scaler, feature_names = prep["scaler"], prep["feature_names"]
session = ort.InferenceSession("models/nslkdd_dnn.onnx")

CATEGORICAL = {"protocol_type": 1, "service": 2, "flag": 3}  # kolonneindeks i rå-data
NUMERIC = [n for n in feature_names if not n.startswith(tuple(f"{c}_" for c in CATEGORICAL))]

app = FastAPI(title="Network anomaly detection")


class Connection(BaseModel):
    line: str  # én række fra Test.txt (41 features, evt. efterfulgt af label)


def preprocess(line: str) -> np.ndarray:
    parts = line.strip().split(",")
    if len(parts) < 41:
        raise ValueError("Forventede mindst 41 kommaseparerede værdier")
    numeric = [parts[i] for i in range(41) if i not in CATEGORICAL.values()]
    values = {name: float(v) for name, v in zip(NUMERIC, numeric, strict=True)}
    for name, i in CATEGORICAL.items():
        column = f"{name}_{parts[i]}"
        if column not in feature_names:
            raise ValueError(f"Ukendt værdi for {name}: {parts[i]}")
        values[column] = 1.0
    row = np.array([[values.get(n, 0.0) for n in feature_names]], dtype=np.float32)
    return scaler.transform(row).astype(np.float32)


@app.post("/predict")
def predict(connection: Connection):
    try:
        x = preprocess(connection.line)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    p = float(session.run(None, {session.get_inputs()[0].name: x})[0][0, 0])
    return {"p_attack": p, "prediction": "attack" if p >= 0.5 else "normal"}


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
