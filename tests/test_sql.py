"""The queries run on a small invented file, so the tests do not need the real data."""
import csv

import pytest

from sql.run import answer, connect

COLUMNS = ["id", "host_id", "name", "latitude", "longitude", "neighbourhood_cleansed", "neighbourhood_group_cleansed", "room_type",
           "accommodates", "price", "minimum_nights", "estimated_occupancy_l365d", "estimated_revenue_l365d", "review_scores_rating",
           "number_of_reviews_ltm"]


def home(number, host=None, price="$100.00", town="Bgles", **changes):
    row = {"id": number, "host_id": host or number, "name": f"Home {number}", "latitude": 44.8, "longitude": -0.5,
           "neighbourhood_cleansed": "Caudran", "neighbourhood_group_cleansed": town, "room_type": "Entire home/apt", "accommodates": 2,
           "price": price, "minimum_nights": 1, "estimated_occupancy_l365d": 10, "estimated_revenue_l365d": 1000,
           "review_scores_rating": 4.9, "number_of_reviews_ltm": 30}
    return {**row, **changes}


@pytest.fixture
def ask(tmp_path):
    def run(rows):
        path = tmp_path / "listings.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return connect(path)
    return run


def test_same_rules_as_the_notebooks(ask):
    db = ask([
        home(1), home(2, price="$1,000.00"), home(3, price=""), home(4, price="$1,500.00"), home(5, price="$9.00"),
        home(6, minimum_nights=400), home(7, host=1, name="Home 1"),
    ])
    assert db.sql("SELECT id, price, area FROM listings ORDER BY id").fetchall() == [("1", 100.0, "Bègles"), ("2", 1000.0, "Bègles")]


def test_districts_inside_bordeaux_and_towns_around_it(ask):
    db = ask([home(1, town="Bordeaux"), home(2, town="Pessac")])
    assert db.sql("SELECT area FROM listings ORDER BY id").fetchall() == [("Caudéran",), ("Pessac",)]


def test_areas_are_ranked_by_revenue_and_small_ones_are_left_out(ask):
    db = ask([home(n) for n in range(1, 51)] + [home(n, town="Pessac", price="$80.00", estimated_revenue_l365d=5000) for n in range(51, 101)]
             + [home(n, town="Talence", estimated_revenue_l365d=9000) for n in range(101, 120)])
    rows = answer(db, "areas").fetchall()
    assert [r[:4] for r in rows] == [(1, 2, "Pessac", 50), (2, 1, "Bègles", 50)]


def test_shares_of_the_hosts(ask):
    db = ask([home(1), home(2), home(3)] + [home(n, host=99) for n in range(4, 11)])
    assert answer(db, "hosts").fetchall() == [("1 home", 3, 75.0, 30.0, 30.0), ("5 homes or more", 1, 25.0, 70.0, 70.0)]


def test_good_deals_are_compared_with_similar_homes(ask):
    others = [home(n) for n in range(1, 25)]
    db = ask([*others, home(50, price="$40.00"), home(51, price="$40.00", review_scores_rating=4.1), home(52, price="$40.00", accommodates=6)])
    assert [(r[0], r[3], r[4], r[5]) for r in answer(db, "good_deals").fetchall()] == [("50", 40.0, 100.0, -60.0)]
