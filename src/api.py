import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd

from fastapi import FastAPI, Request
from pydantic import BaseModel


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv(
        "MODEL_PATH",
        "artifacts/model.pkl"
    )

    with open(model_path, "rb") as f:
        app.state.pipeline = pickle.load(f)

    yield


app = FastAPI(
    title="Airbnb Price Prediction API",
    version="1.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(listing: Listing, request: Request):
    data = pd.DataFrame([listing.model_dump()])

    prediction = request.app.state.pipeline.predict(data)[0]

    return {"prediction": float(prediction)}
