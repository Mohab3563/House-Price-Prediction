from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="House Price Prediction API")

# Load trained pipeline/model
model = joblib.load("house_price_model.pkl")


class HouseInput(BaseModel):
    sqft_living: float
    bedrooms: int
    bathrooms: float
    city: str
    Age: int


@app.get("/")
def home():
    return {
        "message": "House Price Prediction API Running"
    }


@app.post("/predict")
def predict(data: HouseInput):

    input_data = pd.DataFrame({
        "sqft_living": [data.sqft_living],
        "bedrooms": [data.bedrooms],
        "bathrooms": [data.bathrooms],
        "city": [data.city],
        "Age": [data.Age]
    })

    prediction = model.predict(input_data)

    return {
        "predicted_price": float(round(prediction[0], 2))
    }
# uvicorn app:app --reload