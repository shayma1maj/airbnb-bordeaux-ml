"""What the agent can do. Each function uses the models of the project and returns plain numbers.

An error message is written for the language model: it says what was wrong and what to try.
"""
import csv
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

from api.features import AMENITIES
from api.market import area_activity as reviews_of
from api.market import night_limit
from api.model import get_model

ROOT = Path(__file__).resolve().parent.parent
HOMES = {"flat": "Entire rental unit", "house": "Entire home", "townhouse": "Entire townhouse", "loft": "Entire loft",
         "villa": "Entire villa", "guesthouse": "Entire guesthouse"}
# places people say, and the district they are in
PLACES = {"saint pierre": "Centre ville (Bordeaux)", "quinconces": "Centre ville (Bordeaux)", "bacalan": "Bordeaux Maritime",
          "bassins a flot": "Bordeaux Maritime", "gare saint jean": "Bordeaux Sud",
          "saint jean station": "Bordeaux Sud", "saint jean train station": "Bordeaux Sud"}
ROOMS = {"flat": "Private room in rental unit", "house": "Private room in home", "townhouse": "Private room in townhouse"}


def simplify(name):
    text = unicodedata.normalize("NFKD", str(name).lower()).encode("ascii", "ignore").decode()
    text = re.sub(r"\bst\b", "saint", re.sub(r"[^a-z0-9]+", " ", text))
    return re.sub(r"\b(le|la|les|de|du|quartier|district|bordeaux)\b", " ", text).split()


@lru_cache
def short_names():
    """Every way to name an area: "Chartrons" is enough for "Chartrons - Grand Parc - Jardin Public"."""
    names = {}
    for area in get_model().info["areas"]:
        for part in (area, *area.split(" - ")):
            names[" ".join(simplify(part))] = area
    for word in ("centre", "center", "city center", "downtown"):
        names[word] = names["centre ville"]
    return {**names, **PLACES}


def find_area(name):
    key = " ".join(simplify(name))
    names, info = short_names(), get_model().info
    if key in names:
        return names[key]
    # "Pessac centre" is Pessac, "Saint Médard" is Saint-Médard-en-Jalles
    inside = {area for short, area in names.items() if f" {short} " in f" {key} " and "cent" not in short}
    longer = {area for short, area in names.items() if key and f" {key} " in f" {short} "}
    for close in (inside, longer):
        if len(close) == 1:
            return close.pop()
    if not key:
        raise ValueError(f"Bordeaux has several districts and the price changes between them. Choose one: {', '.join(info['bordeaux_districts'])}. "
                         "To see them all at once, use compare_areas.")
    raise ValueError(f"There is no area called {name}. The project only covers these areas: {', '.join(sorted(info['areas']))}.")


def make_listing(area, guests, bedrooms, beds, bathrooms, home, private_room, minimum_nights, amenities):
    kinds = ROOMS if private_room else HOMES
    if home not in kinds:
        raise ValueError(f"Unknown home: {home}. Choose one of: {', '.join(kinds)}.")
    chosen = [str(a).lower() for a in amenities or []]
    unknown = sorted(set(chosen) - set(AMENITIES))
    if unknown:
        raise ValueError(f"Unknown amenities: {', '.join(unknown)}. Known: {', '.join(AMENITIES)}. Leave out the others.")
    if not 1 <= guests <= 16:
        raise ValueError("guests must be between 1 and 16, the limits of Airbnb.")
    if bedrooms is None:
        bedrooms = 1 if private_room else max(1, round(guests / 2 - 0.1)) if guests > 2 else 1
    return {"area": area, "room_type": "Private room" if private_room else "Entire home/apt", "property_type": kinds[home],
            "accommodates": guests, "bedrooms": bedrooms, "beds": beds or max(1, bedrooms, (guests + 1) // 2),
            "bathrooms": bathrooms, "shared_bathroom": private_room, "minimum_nights": minimum_nights, "amenities": chosen}


def describe(listing):
    """What was really sent to the model, so that the agent can say what it assumed."""
    keys = ("area", "accommodates", "bedrooms", "beds", "bathrooms", "minimum_nights", "amenities")
    kind = next(k for k, name in [*HOMES.items(), *ROOMS.items()] if name == listing["property_type"])
    return {"kind": kind, **{k: listing[k] for k in keys}, "private_room": listing["room_type"] == "Private room"}


def estimate_price(area, guests, bedrooms=None, beds=None, bathrooms=1, home="flat", private_room=False, minimum_nights=2,
                   amenities=None):
    listing = make_listing(find_area(area), guests, bedrooms, beds, bathrooms, home, private_room, minimum_nights, amenities)
    answer = get_model().estimate(listing)
    return {"price_per_night": round(answer["price"]), "usual_range": [round(answer["low"]), round(answer["high"])],
            "main_effects_percent": {e["feature"]: round(e["percent"]) for e in answer["effects"][:5]}, "home": describe(listing)}


def compare_areas(guests, bedrooms=None, beds=None, bathrooms=1, home="flat", private_room=False, minimum_nights=2,
                  amenities=None, areas=None, only_bordeaux=False):
    model = get_model()
    if areas:
        chosen = list(dict.fromkeys(find_area(a) for a in areas))
    else:
        chosen = model.info["bordeaux_districts"] if only_bordeaux else list(model.info["areas"])
    prices, listing = {}, None
    for area in chosen:
        listing = make_listing(area, guests, bedrooms, beds, bathrooms, home, private_room, minimum_nights, amenities)
        prices[area] = round(model.estimate(listing)["price"])
    order = sorted(prices, key=prices.get, reverse=True)
    details = describe(listing)
    details.pop("area")
    return {"price_per_night": {a: prices[a] for a in order}, "most_expensive": order[0], "cheapest": order[-1], "home": details}


def rental_limit(area, nights, price_per_night, main_home=True, private_room=False):
    area = find_area(area)
    if not 0 <= nights <= 365:
        raise ValueError("nights must be between 0 and 365, it is a number of nights in one year.")
    if price_per_night <= 0:
        raise ValueError("price_per_night must be positive. Call estimate_price first if you do not know it.")
    in_bordeaux = area in get_model().info["bordeaux_districts"]
    answer = night_limit(price_per_night, nights, in_bordeaux, main_home, not private_room)
    return {"area": area, "main_home": main_home, "private_room": private_room, "price_per_night": price_per_night, "nights_asked": nights,
            "limit_nights": answer["limit"], "nights_allowed": answer["nights_allowed"],
            "income_without_limit": round(answer["income_asked"]), "income_allowed": round(answer["income_allowed"]),
            "income_lost": round(answer["loss"]), "note": answer["note"], "source": answer["source"], "checked_on": answer["checked_on"]}


@lru_cache
def price_changes():
    with open(ROOT / "features" / "price_changes.csv", encoding="utf-8") as f:
        return {r["area"]: r for r in csv.DictReader(f)}


def area_activity(area):
    answer = reviews_of(find_area(area))
    answer.pop("months")
    changes = price_changes()
    price = changes.get(answer["area"], changes["Bordeaux and all the towns"])  # few homes: the change of the whole area
    return {**answer, "price_change_percent": float(price["median_change_percent"]),
            "price_change_of": f"the same {price['homes']} homes in March and in September 2026, {price['area']}",
            "note": "The number of guest reviews is used as a sign of the number of stays. It is not the number of bookings. "
                    "All of this is the past, it does not tell what will happen."}


class ListingSearch:
    """Same method as listing_search.ipynb: half the description, half the photo."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        vectors = np.load(ROOT / "features" / "listing_embeddings.npz")
        self.listings = json.loads((ROOT / "demo" / "data" / "listings.json").read_text(encoding="utf-8"))
        position = {str(i): row for row, i in enumerate(vectors["id"])}
        rows = [position[i] for i in self.listings["id"]]
        self.text, self.photo = (vectors[k][rows].astype(np.float32) for k in ("text", "photo"))
        self.has_photo = vectors["has_photo"][rows]
        self.read_text = SentenceTransformer(str(vectors["text_model"]), device="cpu")
        self.read_photo = SentenceTransformer(str(vectors["query_photo_model"]), device="cpu")

    def scores(self, sentence):
        text = self.text @ self.read_text.encode("query: " + sentence, normalize_embeddings=True)
        photo = self.photo @ self.read_photo.encode(sentence, normalize_embeddings=True)
        known = photo[self.has_photo]
        photo = np.where(self.has_photo, (photo - known.mean()) / known.std(), 0.0)
        return (text - text.mean()) / text.std() + photo

    def find(self, sentence, max_price, guests, area, how_many=5):
        d = self.listings
        keep = np.array([(max_price is None or p <= max_price) and g >= guests and (area is None or a == area)
                         for p, g, a in zip(d["price"], d["guests"], d["area"])])
        order = [int(i) for i in np.argsort(-self.scores(sentence)) if keep[i]][:how_many]
        return [{"name": d["name"][i], "price_per_night": d["price"][i], "guests": d["guests"][i], "area": d["area"][i],
                 "link": f"https://www.airbnb.com/rooms/{d['id'][i]}"} for i in order]


@lru_cache
def get_search():
    return ListingSearch()


def search_listings(sentence, max_price=None, guests=1, area=None):
    found = get_search().find(sentence, max_price, guests, find_area(area) if area else None)
    if not found:
        raise ValueError("No listing fits. Raise max_price, lower guests or remove the area.")
    return {"listings": found, "note": "Prices of September 2026. The best match comes first."}
