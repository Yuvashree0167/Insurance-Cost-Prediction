import logging
from pathlib import Path

from fastapi import FastAPI

from predict import ChargesPredictor, InsuranceRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent / "random_forest_model.pkl"

app = FastAPI(title="Insurance Charges Prediction API")

# Load the model once, when the server starts
predictor = ChargesPredictor(MODEL_PATH)
logger.info("Model loaded")


@app.get("/")
def home():
    return {"message": "Insurance Charges Prediction API is running"}


@app.post("/predict")
def predict(request: InsuranceRequest):
    # FastAPI validates the input using the Pydantic model from predict.py
    charges = predictor.predict(request.model_dump())
    logger.info(f"Predicted charges: {charges:.2f}")
    return {"predicted_charges": round(charges, 2)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)