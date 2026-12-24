"""Loads the price model and answers for one listing."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from api.features import AMENITIES, size_group, to_matrix

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

LABELS = {"accommodates": "Capacity", "bedrooms": "Bedrooms", "beds": "Beds", "beds_per_guest": "Beds", "bathrooms": "Bathrooms",
          "shared_bathroom": "Bathrooms", "minimum_nights": "Minimum stay", "latitude": "Location", "longitude": "Location",
          "distance_to_center": "Location", "area": "Location", "n_amenities": "Number of amenities",
          "room_type": "Type of place", "property_type": "Type of place", "tv": "TV"}


class PriceModel:
    def __init__(self, folder=MODEL_DIR):
        self.info = json.loads((Path(folder) / "price_model_info.json").read_text(encoding="utf-8"))
        self.booster = xgb.Booster(model_file=str(Path(folder) / "price_model.json"))

    def estimate(self, listing):
        row = dict(listing)
        if row.get("latitude") is None or row.get("longitude") is None:
            row["latitude"], row["longitude"] = self.info["areas"][row["area"]]
        chosen = row.pop("amenities")
        row.update({name: int(name in chosen) for name in AMENITIES})
        if row.get("n_amenities") is None:
            row["n_amenities"] = max(self.info["typical_n_amenities"], len(chosen))

        X = xgb.DMatrix(to_matrix(pd.DataFrame([row]), self.info["columns"]))
        # one value per column, plus the starting point of the model at the end
        parts = self.booster.predict(X, pred_contribs=True)[0]
        log_price = float(parts.sum())
        low, high = self.info["range_log"][size_group(row["room_type"], row["accommodates"])]

        effects = {}
        for column, value in zip(self.info["columns"], parts[:-1]):
            label = LABELS.get(column.split("=")[0], column.capitalize())
            effects[label] = effects.get(label, 0.0) + float(value)
        effects = sorted(effects.items(), key=lambda e: -abs(e[1]))
        return {
            "price": round(float(np.exp(log_price)), 2),
            "low": round(float(np.exp(log_price + low)), 2),
            "high": round(float(np.exp(log_price + high)), 2),
            "starting_price": round(float(np.exp(parts[-1])), 2),
            "effects": [{"feature": k, "percent": round((float(np.exp(v)) - 1) * 100, 1)} for k, v in effects],
        }


@lru_cache
def get_model():
    return PriceModel()
