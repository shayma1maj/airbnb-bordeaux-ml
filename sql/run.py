"""Questions about the market of Bordeaux, answered with SQL.

Run `python -m sql.run`. DuckDB reads the file of Inside Airbnb directly, there is no database to install.
"""
import urllib.request
from pathlib import Path

import duckdb

from api.features import ACCENTS

FOLDER = Path(__file__).resolve().parent
SNAPSHOT = "2026-09-17"
URL = f"https://data.insideairbnb.com/france/nouvelle-aquitaine/bordeaux/{SNAPSHOT}/data/listings.csv.gz"
QUESTIONS = ["areas", "hosts", "good_deals"]


def connect(listings):
    db = duckdb.connect()
    # the text columns are read as text, listings.sql does the conversions
    db.read_csv(str(listings), all_varchar=True).create_view("raw_listings")
    db.execute("CREATE TABLE area_names (lost_accents VARCHAR, name VARCHAR)")
    db.executemany("INSERT INTO area_names VALUES (?, ?)", list(ACCENTS.items()))
    db.execute((FOLDER / "listings.sql").read_text(encoding="utf-8"))
    return db


def answer(db, question):
    return db.sql((FOLDER / f"{question}.sql").read_text(encoding="utf-8"))


def main():
    path = Path("data") / f"listings_{SNAPSHOT}.csv.gz"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    db = connect(path)
    print(db.sql("SELECT count(*) AS listings, count(DISTINCT host_id) AS hosts FROM listings"))
    for question in QUESTIONS:
        print((FOLDER / f"{question}.sql").read_text(encoding="utf-8").splitlines()[0].removeprefix("-- "))
        answer(db, question).show(max_rows=40, max_width=200)


if __name__ == "__main__":
    main()
