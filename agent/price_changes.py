"""How the price of the same homes moved between March and September 2026, for each area.

Run `python -m agent.price_changes`, it writes features/price_changes.csv.
"""
from pathlib import Path

import pandas as pd

from api.features import ACCENTS

URL = "https://data.insideairbnb.com/france/nouvelle-aquitaine/bordeaux/{}/data/listings.csv.gz"
OUT = Path(__file__).resolve().parent.parent / "features" / "price_changes.csv"
ENOUGH = 50  # with fewer homes, one host can move the median


def clean(raw):
    """One price in euros and one area for each home, with the limits of the main notebook."""
    price = raw["price"].astype("string").str.replace(r"[$,]", "", regex=True).astype("Float64").astype(float)
    town = raw["neighbourhood_group_cleansed"]
    area = town.where(town != "Bordeaux", raw["neighbourhood_cleansed"]).replace(ACCENTS)
    homes = pd.DataFrame({"area": area, "price": price}).set_index(raw["id"])
    return homes[homes["price"].between(15, 1000)]


def compare(before, after):
    """Only the homes with a price on both dates, so that new listings do not change the result."""
    both = before.join(after["price"].rename("later"), how="inner")
    both["change"] = (both["later"] / both["price"] - 1) * 100
    areas = both.groupby("area")["change"].agg(["size", "median"])
    areas = areas[areas["size"] >= ENOUGH]
    areas.loc["Bordeaux and all the towns"] = [len(both), both["change"].median()]
    areas = areas.rename(columns={"size": "homes", "median": "median_change_percent"})
    return areas.astype({"homes": int}).round(1)


if __name__ == "__main__":
    table = compare(*(clean(pd.read_csv(URL.format(date), low_memory=False)) for date in ("2026-03-25", "2026-09-17")))
    table.to_csv(OUT)
    print(table)
