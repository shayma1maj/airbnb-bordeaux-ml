"""Trains the price model served by the API.

It only uses what a host knows before publishing a listing: size, location, amenities and minimum stay.
Run `python train.py`, it downloads the data and writes two files in `models/`.
"""
import json
import urllib.request
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from xgboost import XGBRegressor

from api.features import CATEGORIES, NUMBERS, from_inside_airbnb, to_matrix

SNAPSHOT = "2026-09-17"
OTHER_DATES = ["2026-03-25", "2026-06-22"]
URL = "https://data.insideairbnb.com/france/nouvelle-aquitaine/bordeaux/{}/data/listings.csv.gz"
SEED = 42
# the price can never go down when one of these goes up and the rest stays the same
ALWAYS_UP = ["accommodates", "bedrooms", "bathrooms"]


def load(snapshot):
    path = Path("data") / f"listings_{snapshot}.csv.gz"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL.format(snapshot), path)
    raw = pd.read_csv(path, low_memory=False)
    raw["price_eur"] = pd.to_numeric(raw["price"].astype("string").str.replace(r"[$,]", "", regex=True), errors="coerce")
    # same rules as the main notebook
    raw = raw[raw["price_eur"].notna()].drop_duplicates(["host_id", "name", "latitude", "longitude"])
    raw = raw[raw["price_eur"].between(15, 1000) & (raw["minimum_nights"] <= 365) & (raw["accommodates"] > 0)]
    data = from_inside_airbnb(raw)
    data["host_id"], data["price"] = raw["host_id"], raw["price_eur"]
    return data.reset_index(drop=True)


def split_by_host(data, size):
    """Same split as the main notebook: a host is never on both sides, and the median prices are close."""
    best = None
    y = np.log(data["price"])
    for s in range(SEED, SEED + 50):
        a, b = next(GroupShuffleSplit(1, test_size=size, random_state=s).split(data, groups=data["host_id"]))
        gap = abs(y.iloc[a].median() - y.iloc[b].median()) + abs(len(b) / len(data) - size)
        if best is None or gap < best[0]:
            best = (gap, a, b)
    return data.iloc[best[1]], data.iloc[best[2]]


def make_model(columns, always_up=True, **params):
    rules = tuple(int(always_up and c in ALWAYS_UP) for c in columns)
    return XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, tree_method="hist",
                        monotone_constraints=rules, **params)


def scores(price, predicted):
    error = np.abs(predicted - price) / price
    return {"r2": round(r2_score(price, predicted), 3), "mae": round(mean_absolute_error(price, predicted), 1),
            "median_error_pct": round(float(np.median(error) * 100), 1)}


def main():
    data = load(SNAPSHOT)
    # rare property types are grouped, rare towns are only described by their position
    counts = data["property_type"].value_counts()
    property_types = sorted(counts[counts >= 50].index)
    data["property_type"] = data["property_type"].where(data["property_type"].isin(property_types), "Other")
    train, rest = split_by_host(data, 0.30)
    val, test = split_by_host(rest, 0.50)
    print(f"{len(train)} listings to train, {len(val)} to validate, {len(test)} to test")

    columns = NUMBERS + [f"{c}={v}" for c in CATEGORIES for v, n in train[c].value_counts().sort_index().items() if n >= 20]
    X = {k: to_matrix(d, columns) for k, d in [("train", train), ("val", val), ("test", test)]}
    y = np.log(train["price"])

    folds = list(GroupKFold(5).split(X["train"], groups=train["host_id"]))
    results = []
    for trees, depth, rate, weight in product([300, 600], [4, 6], [0.03, 0.05], [1, 5]):
        p = {"n_estimators": trees, "max_depth": depth, "learning_rate": rate, "min_child_weight": weight}
        r2 = [r2_score(y.iloc[b], make_model(columns, **p).fit(X["train"].iloc[a], y.iloc[a]).predict(X["train"].iloc[b])) for a, b in folds]
        results.append((np.mean(r2), p))
    best_r2, best = max(results, key=lambda r: r[0])
    print(f"Best settings: {best}, cross validation R² {best_r2:.3f} on log(price)")

    model = make_model(columns, **best).fit(X["train"], y)
    free = make_model(columns, always_up=False, **best).fit(X["train"], y)
    print("Validation, price never goes down with size:", scores(val["price"], np.exp(model.predict(X["val"]))))
    print("Validation, without this rule:             ", scores(val["price"], np.exp(free.predict(X["val"]))))

    # 80% range, from the errors made on the validation set
    error = np.log(val["price"]) - model.predict(X["val"])
    low, high = np.quantile(error, [0.1, 0.9])

    centers = train.groupby("area")[["latitude", "longitude"]].median()
    known = test[test["area"].isin(centers.index)]
    at_center = known.assign(latitude=known["area"].map(centers["latitude"]), longitude=known["area"].map(centers["longitude"]))
    guess = np.exp(model.predict(X["test"]))
    report = {
        "exact_position": scores(test["price"], guess),
        "area_only": scores(known["price"], np.exp(model.predict(to_matrix(at_center, columns)))),
        "always_the_median_price": scores(test["price"], np.full(len(test), train["price"].median())),
        "share_inside_the_range_pct": round(float(test["price"].between(guess * np.exp(low), guess * np.exp(high)).mean() * 100), 1),
    }
    print("Test:", json.dumps(report, indent=2))

    # the same model on older files, with hosts it has never seen
    other = {}
    for date in OTHER_DATES + [SNAPSHOT]:
        d = load(date)
        d = d[~d["host_id"].isin(set(train["host_id"]) | set(val["host_id"]))]
        d["property_type"] = d["property_type"].where(d["property_type"].isin(property_types), "Other")
        p = np.exp(model.predict(to_matrix(d, columns)))
        other[date] = {"listings": len(d), "median_price": round(float(d["price"].median()), 1), **scores(d["price"], p),
                       "median_gap_pct": round(float(np.median(p / d["price"] - 1) * 100), 1)}
    print("Other dates:", json.dumps(other, indent=2))

    out = Path("models")
    out.mkdir(exist_ok=True)
    model.get_booster().save_model(out / "price_model.json")
    info = {
        "snapshot": SNAPSHOT, "settings": best, "columns": columns, "range_log": [round(float(low), 4), round(float(high), 4)],
        "areas": {a: [round(float(r["latitude"]), 5), round(float(r["longitude"]), 5)] for a, r in centers.iterrows()},
        "bordeaux_districts": sorted(BORDEAUX & set(centers.index)),
        "room_types": [c.split("=", 1)[1] for c in columns if c.startswith("room_type=")],
        "property_types": property_types + ["Other"],
        "typical_n_amenities": int(train["n_amenities"].median()),
        "test": report, "other_dates": other,
    }
    (out / "price_model_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved in models/")


BORDEAUX = {"Bordeaux Maritime", "Bordeaux Sud", "Caudéran", "Centre ville (Bordeaux)", "Chartrons - Grand Parc - Jardin Public",
            "La Bastide", "Nansouty - Saint Gens", "Saint Augustin - Tauzin - Alphonse Dupeux"}

if __name__ == "__main__":
    main()
