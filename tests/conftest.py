import numpy as np
import pandas as pd
import pytest

from src.pipeline import build_pipeline, FEATURES, TARGET


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5, 6],
        "latitude": [51.43, 51.45, 51.47, 51.49, 51.51, 51.53],
        "longitude": [-0.16, -0.15, -0.14, -0.13, -0.12, -0.11],
        "accommodates": [2, 4, 2, 3, 4, 1],
        "bathrooms": [1, 2, np.nan, 1, 2, 1],
        "bedrooms": [1, 2, 1, np.nan, 2, 1],
        "beds": [1, 2, 1, 2, np.nan, 1],
        "minimum_nights": [1, 2, 1, 3, 2, 1],
        "neighbourhood_cleansed": [
            "Wandsworth", "Camden", "Camden",
            "Wandsworth", "Camden", "Wandsworth"
        ],
        "property_type": [
            "Entire apartment", "Entire apartment",
            "Private room", "Entire apartment",
            "Entire apartment", "Private room"
        ],
        "room_type": [
            "Entire home/apt", "Entire home/apt",
            "Private room", "Entire home/apt",
            "Entire home/apt", "Private room"
        ],
        "price": [130, 250, 80, 160, 220, 70]
    })


@pytest.fixture
def fitted_pipeline(sample_data):
    pipeline = build_pipeline()

    pipeline.set_params(
        model__n_estimators=5,
        model__n_jobs=1
    )

    pipeline.fit(
        sample_data[FEATURES],
        sample_data[TARGET]
    )

    return pipeline
