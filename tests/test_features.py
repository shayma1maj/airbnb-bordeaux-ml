import numpy as np
import pandas as pd
import pytest

from api.features import AMENITIES, CENTER, NUMBERS, count_bathrooms, distance_to_center, from_inside_airbnb, to_matrix


@pytest.mark.parametrize("text, expected", [("1 bath", 1), ("1.5 shared baths", 1.5), ("Half-bath", 0.5)])
def test_count_bathrooms(text, expected):
    assert count_bathrooms(text) == expected


def test_missing_bathrooms_stay_missing():
    assert np.isnan(count_bathrooms(None))


def test_distance():
    assert distance_to_center(*CENTER) == 0
    # Mérignac airport is about 10 km from the center
    assert distance_to_center(44.8283, -0.7156) == pytest.approx(11.3, abs=0.5)


def raw_listing(**changes):
    row = {"accommodates": 4, "bedrooms": 2.0, "beds": 2.0, "minimum_nights": 2, "latitude": 44.84, "longitude": -0.57,
           "room_type": "Entire home/apt", "property_type": "Entire rental unit", "bathrooms_text": "1 shared bath",
           "amenities": '["Fast wifi", "Private pool", "Patio or balcony"]',
           "neighbourhood_group_cleansed": "Bordeaux", "neighbourhood_cleansed": "Caudran"}
    return pd.DataFrame([{**row, **changes}])


def test_amenities_and_area():
    out = from_inside_airbnb(raw_listing()).iloc[0]
    assert (out["wifi"], out["pool"], out["balcony"], out["washer"]) == (1, 1, 1, 0)
    assert out["n_amenities"] == 3
    assert out["shared_bathroom"] == 1
    assert out["area"] == "Caudéran"
    assert from_inside_airbnb(raw_listing(neighbourhood_group_cleansed="Bgles")).iloc[0]["area"] == "Bègles"


@pytest.mark.parametrize("amenity, name", [("Dishwasher", "washer"), ("Pool table", "pool"), ("Pool view", "pool")])
def test_words_that_look_alike(amenity, name):
    assert from_inside_airbnb(raw_listing(amenities=f'["{amenity}"]')).iloc[0][name] == 0


def test_matrix_follows_the_columns_of_the_model():
    columns = NUMBERS + ["area=Caudéran", "area=Talence"]
    X = to_matrix(from_inside_airbnb(raw_listing()), columns)
    assert list(X.columns) == columns
    assert X.iloc[0][["area=Caudéran", "area=Talence"]].tolist() == [1, 0]
    assert set(AMENITIES) <= set(columns)
