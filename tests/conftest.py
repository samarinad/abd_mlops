import numpy as np
import pandas as pd
import pytest

import model_utils


@pytest.fixture
def raw_df():
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({
        "listing_id": np.arange(n),
        "snapshot_date": "2026-03-21",
        "latitude": rng.normal(51.5, 0.05, n),
        "longitude": rng.normal(-0.12, 0.05, n),
        "accommodates": rng.integers(1, 7, n),
        "bathrooms": rng.choice([1.0, 1.5, 2.0], n),
        "bedrooms": rng.choice([1.0, 2.0, 3.0], n),
        "beds": rng.integers(1, 5, n).astype(float),
        "minimum_nights": rng.choice([1.0, 2.0, 3.0], n),
        "neighbourhood_cleansed": rng.choice(["Camden", "Hackney", "Wandsworth"], n),
        "property_type": rng.choice(["Entire rental unit", "Private room in home"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
    })
    df["price"] = (50 + 30 * df["accommodates"] + 40 * df["bedrooms"] + rng.normal(0, 10, n)).round(0)
    df.loc[[3, 17], "bathrooms"] = np.nan
    df.loc[[5], "beds"] = np.nan
    return df


@pytest.fixture
def prepared(raw_df):
    return model_utils.prepare_data(raw_df)


@pytest.fixture
def fitted_pipeline(prepared):
    X_train, X_val, X_test, y_train, y_val, y_test = prepared
    pipeline = model_utils.build_pipeline(X_train, n_estimators=5)
    pipeline.fit(X_train, y_train)
    return pipeline
