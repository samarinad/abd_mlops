import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/app/data/model.pkl"))

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: float
    bathrooms: Optional[float] = None
    bedrooms: Optional[float] = None
    beds: Optional[float] = None
    minimum_nights: Optional[float] = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as f:
        app.state.model = pickle.load(f)
    yield


app = FastAPI(title="Airbnb price API", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing):
    row = pd.DataFrame([listing.model_dump()], columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    row[NUMERIC_FEATURES] = row[NUMERIC_FEATURES].astype(float)
    price = app.state.model.predict(row)[0]
    return {"predicted_price": float(price)}
