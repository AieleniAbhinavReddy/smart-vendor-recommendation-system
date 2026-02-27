from fastapi import FastAPI, HTTPException
import pandas as pd
import joblib
from utils import rank_vendors

app = FastAPI(title="Smart Vendor Recommendation API")

# Load model & encoder
model = joblib.load("model.pkl")
encoder = joblib.load("encoder.pkl")

# Load dataset
dataset = pd.read_csv("vendor_data.csv")


@app.get("/")
def home():
    return {"message": "Smart Vendor Recommendation API Running 🚀"}


@app.get("/items")
def get_available_items():
    return {"items": dataset["item_name"].unique().tolist()}


@app.get("/recommend/{item_name}")
def recommend_vendor(item_name: str):

    results = rank_vendors(model, encoder, item_name, dataset)

    if results is None:
        raise HTTPException(status_code=404, detail="Item not found")

    return {
        "item": item_name,
        "top_recommendation": results[0],
        "all_rankings": results
    }