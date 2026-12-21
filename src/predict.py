import pickle
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


# Same column order as the training data
FEATURE_ORDER = ["age", "sex", "bmi", "children", "smoker", "region"]


# Pydantic request model (allowed ranges follow the training data)
class InsuranceRequest(BaseModel):
    age: int = Field(..., ge=18, le=64)
    sex: Literal["male", "female"]
    bmi: float = Field(..., ge=15, le=54)
    children: int = Field(..., ge=0, le=5)
    smoker: Literal["yes", "no"]
    region: Literal["northeast", "northwest", "southeast", "southwest"]


# Class-based prediction model
class ChargesPredictor:

    def __init__(self, model_path):
        # Load the trained ML pipeline
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

    def predict(self, person):
        # Validate the input
        request = InsuranceRequest(**person)

        # Convert input into a DataFrame
        frame = pd.DataFrame([request.model_dump()])[FEATURE_ORDER]

        # Make prediction
        prediction = self.model.predict(frame)

        return float(prediction[0])


app = FastAPI()
predictor = ChargesPredictor("random_forest_model.pkl")


@app.post("/predict")
def predict(data: InsuranceRequest):
    input_data = data.model_dump()
    charges = predictor.predict(input_data)

    return {
        "input": input_data,
        "predicted_charges": round(charges, 2)
    }
