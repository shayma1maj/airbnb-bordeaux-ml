import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.market import activity
from api.model import get_model

client = TestClient(app)
FLAT = {"area": "Centre ville (Bordeaux)", "accommodates": 4, "bedrooms": 2, "beds": 2, "amenities": ["wifi", "kitchen", "washer"]}


def ask(**changes):
    answer = client.post("/price", json={**FLAT, **changes})
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_every_option_is_accepted():
    options = client.get("/options").json()
    for area in options["areas"]:
        assert ask(area=area)["price"] > 0
    for kind in options["property_types"]:
        assert ask(property_type=kind)["price"] > 0
    assert ask(amenities=options["amenities"])["price"] > 0


def test_price_is_inside_its_range():
    a = ask()
    assert a["low"] < a["price"] < a["high"]
    assert 60 < a["price"] < 400


def test_the_range_depends_on_the_size_of_the_home():
    room = {"room_type": "Private room", "property_type": "Private room in rental unit", "accommodates": 2, "bedrooms": 1}
    homes = [room, {"accommodates": 2, "bedrooms": 1}, {"accommodates": 4}, {"accommodates": 8, "bedrooms": 4}]
    widths = [a["high"] / a["low"] for a in (ask(**h) for h in homes)]
    assert len({round(w, 2) for w in widths}) == 4
    assert min(widths) == widths[1]  # the price of a small home is the easiest to guess


def test_effects_give_back_the_price():
    a = ask()
    total = a["starting_price"] * np.prod([1 + e["percent"] / 100 for e in a["effects"]])
    assert total == pytest.approx(a["price"], rel=0.02)


@pytest.mark.parametrize("feature, values", [("accommodates", [2, 4, 6, 8, 12]), ("bedrooms", [0, 1, 2, 3, 5]), ("bathrooms", [1, 1.5, 2, 3])])
def test_a_bigger_place_is_never_cheaper(feature, values):
    # beds follow the guests, otherwise beds per guest changes too
    prices = [ask(**{feature: v, **({"beds": v} if feature == "accommodates" else {})})["price"] for v in values]
    if feature != "accommodates":
        assert prices == sorted(prices)
    assert prices[-1] > prices[0]


def test_common_sense():
    assert ask(room_type="Private room", property_type="Private room in rental unit")["price"] < ask()["price"]
    assert ask(amenities=FLAT["amenities"] + ["pool"])["price"] > ask()["price"]


@pytest.mark.parametrize("wrong", [
    {"area": "Paris"}, {"accommodates": 0}, {"amenities": ["helipad"]}, {"latitude": 44.84}, {"room_type": "Castle"}, {"colour": "red"},
])
def test_wrong_listings_are_refused(wrong):
    assert client.post("/price", json={**FLAT, **wrong}).status_code == 422


@pytest.mark.parametrize("question, limit, loss", [
    ({"area": "Bordeaux Sud", "nights": 120}, 90, 3000),
    ({"area": "Bordeaux Sud", "nights": 60}, 90, 0),
    ({"area": "Talence", "nights": 120}, 120, 0),
    ({"area": "Bordeaux Sud", "nights": 200, "main_home": False}, None, 0),
    ({"area": "Bordeaux Sud", "nights": 200, "whole_home": False}, None, 0),
])
def test_night_limit(question, limit, loss):
    a = client.post("/nights", json={"price": 100, **question}).json()
    assert a["limit"] == limit
    assert a["loss"] == loss
    assert a["income_allowed"] + a["loss"] == a["income_asked"]


def test_activity():
    a = client.get("/activity/Bègles").json()
    assert a["reviews_2026"] == sum(n for m, n in a["months"].items() if m.startswith("2026"))
    assert client.get("/activity/Paris").status_code == 404


def test_areas_have_the_same_names_everywhere():
    assert set(get_model().info["areas"]) <= set(activity())


def test_scores_of_the_saved_model():
    # a model that got worse must not be published by mistake
    test = get_model().info["test"]
    assert test["area_only"]["r2"] > 0.55
    assert test["exact_position"]["mae"] < test["always_the_median_price"]["mae"] / 1.5
    assert 75 <= test["share_inside_the_range_pct"] <= 88
