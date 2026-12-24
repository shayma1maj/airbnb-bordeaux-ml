"""Turns a listing into the numbers the price model reads.

The same functions are used for training and in the API, so both always prepare the data the same way.
"""
import json
import re

import numpy as np
import pandas as pd

# Place de la Comédie
CENTER = (44.8425, -0.5743)

AMENITIES = {
    "wifi": "wifi", "kitchen": "kitchen", "parking": "parking", "air conditioning": "air conditioning",
    # "washer" is also inside "dishwasher", and a pool table is not a pool
    "washer": r"\bwasher\b", "dishwasher": "dishwasher", "pool": r"\bpool\b(?! table| view)", "balcony": "balcony|patio|terrace",
    "elevator": "elevator", "workspace": "workspace", "tv": r"\btv\b|hdtv", "self check-in": "self check-in",
}

NUMBERS = ["accommodates", "bedrooms", "beds", "bathrooms", "shared_bathroom", "beds_per_guest", "minimum_nights",
           "latitude", "longitude", "distance_to_center", "n_amenities"] + list(AMENITIES)
CATEGORIES = ["room_type", "property_type", "area"]

# Inside Airbnb lost the accents of these names
ACCENTS = {
    "Ambars-et-Lagrave": "Ambarès-et-Lagrave", "Ambs": "Ambès", "Artigues-Prs-Bordeaux": "Artigues-près-Bordeaux",
    "Bgles": "Bègles", "Caudran": "Caudéran", "Le Taillan-Mdoc": "Le Taillan-Médoc", "Merignac": "Mérignac",
    "Saint-Aubin-de-Mdoc": "Saint-Aubin-de-Médoc", "Saint-Mdard-en-Jalles": "Saint-Médard-en-Jalles",
}


def size_group(room_type, guests):
    """The price of some homes is harder to guess, so the range around the price depends on this group."""
    if room_type == "Private room":
        return "private room"
    return "1 to 2 guests" if guests <= 2 else "3 to 4 guests" if guests <= 4 else "5 guests or more"


def distance_to_center(lat, lon):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat, lon, *CENTER])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def count_bathrooms(text):
    if pd.isna(text):
        return np.nan
    if "half" in str(text).lower():
        return 0.5
    m = re.search(r"\d+(\.\d+)?", str(text))
    return float(m.group()) if m else np.nan


def from_inside_airbnb(raw):
    """Columns of the Inside Airbnb file, reduced to what a host can fill in."""
    amenities = raw["amenities"].map(json.loads)
    text = amenities.map(lambda a: " | ".join(a).lower())
    out = raw[["accommodates", "bedrooms", "beds", "minimum_nights", "latitude", "longitude", "room_type", "property_type"]].copy()
    out["bathrooms"] = raw["bathrooms_text"].map(count_bathrooms)
    out["shared_bathroom"] = raw["bathrooms_text"].astype("string").str.contains("shared", case=False, na=False).astype(int)
    out["n_amenities"] = amenities.map(len)
    for name, pattern in AMENITIES.items():
        out[name] = text.str.contains(pattern, regex=True).astype(int)
    # districts inside Bordeaux, whole towns around it
    town = raw["neighbourhood_group_cleansed"]
    out["area"] = town.where(town != "Bordeaux", raw["neighbourhood_cleansed"]).replace(ACCENTS)
    return out


def to_matrix(listings, columns):
    """One row per listing, with the columns in the order of the model. Missing numbers stay empty, XGBoost accepts them."""
    df = listings.copy()
    df["distance_to_center"] = distance_to_center(df["latitude"], df["longitude"])
    df["beds_per_guest"] = df["beds"] / df["accommodates"]
    data = {c: df[c].astype(float) for c in NUMBERS}
    for c in columns:
        if "=" in c:
            name, value = c.split("=", 1)
            data[c] = (df[name] == value).astype(float)
    return pd.DataFrame(data, index=df.index)[columns]
