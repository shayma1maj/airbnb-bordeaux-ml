"""Prepares the files read by the online demo.

Run it once from the root of the project, `python -m demo.build_data`. It needs geopandas and sentence-transformers.
"""
import json
import re
import shutil
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from api.features import ACCENTS, from_inside_airbnb

SNAPSHOT = "2026-09-17"
URL = f"https://data.insideairbnb.com/france/nouvelle-aquitaine/bordeaux/{SNAPSHOT}/"
OUT = Path(__file__).resolve().parent / "data"
PHOTO_ADDRESS = "https://a0.muscache.com/"
WIDTH = 1000

EXAMPLES = [
    "a house with a pool for a family holiday",
    "petit appartement calme pour un étudiant",
    "cozy loft with exposed beams and brick walls",
    "view over the river",
    "maison avec jardin et barbecue",
    "bright flat with a terrace",
    "chambre romantique avec baignoire",
    "somewhere to swim in summer",
]


def download(name):
    path = Path("data") / Path(name).name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL + name, path)
    return path


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def make_map():
    """Districts of Bordeaux and towns around it, as SVG shapes."""
    geo = gpd.read_file(download("visualisations/neighbourhoods.geojson"))
    inside = geo["neighbourhood_group"].eq("Bordeaux")
    geo["area"] = geo["neighbourhood"].where(inside, geo["neighbourhood_group"]).replace(ACCENTS)
    geo = geo.assign(bordeaux=inside).dissolve("area", aggfunc="first")
    # the small buffer closes the gaps between the pieces of a town
    geo["geometry"] = geo.buffer(0.0004).buffer(-0.0004).simplify(0.0003)

    west, south, east, north = geo.total_bounds
    flat = np.cos(np.radians((south + north) / 2))
    scale = WIDTH / ((east - west) * flat)

    def point(x, y):
        return round((x - west) * flat * scale, 1), round((north - y) * scale, 1)

    areas = []
    for name, row in geo.iterrows():
        shapes = getattr(row.geometry, "geoms", [row.geometry])
        rings = [r for s in shapes for r in (s.exterior, *s.interiors) if r.length > 0.004]
        path = "".join("M" + "L".join(f"{a} {b}" for a, b in (point(*p[:2]) for p in ring.coords[:-1])) + "Z" for ring in rings)
        c = row.geometry.representative_point()
        areas.append({"name": name, "bordeaux": bool(row["bordeaux"]), "center": point(c.x, c.y), "path": path})
    write("areas.json", {"width": WIDTH, "height": round((north - south) * scale, 1), "areas": areas})
    print(f"Map: {len(areas)} areas")


def make_search():
    raw = pd.read_csv(download("data/listings.csv.gz"), low_memory=False)
    raw["price_eur"] = pd.to_numeric(raw["price"].astype("string").str.replace(r"[$,]", "", regex=True), errors="coerce")
    # same rules as the main notebook
    raw = raw[raw["price_eur"].notna()].drop_duplicates(["host_id", "name", "latitude", "longitude"])
    raw = raw[raw["price_eur"].between(15, 1000) & (raw["minimum_nights"] <= 365) & (raw["accommodates"] > 0)]

    emb = np.load("features/listing_embeddings.npz")
    position = pd.Series(np.arange(len(emb["id"])), index=emb["id"])
    raw = raw[raw["id"].isin(position.index)].reset_index(drop=True)
    rows = position.loc[raw["id"]].values
    text, photo, has_photo = (emb[k][rows] for k in ("text", "photo", "has_photo"))
    text, photo = text.astype(np.float32), photo.astype(np.float32)

    data = from_inside_airbnb(raw)
    names = raw["name"].fillna("").map(lambda t: re.sub(r"\s+", " ", t).strip())
    photos = [u.removeprefix(PHOTO_ADDRESS) if ok and isinstance(u, str) else "" for u, ok in zip(raw["picture_url"], has_photo)]
    write("listings.json", {
        "photo_address": PHOTO_ADDRESS, "id": raw["id"].astype(str).tolist(), "name": names.tolist(), "area": data["area"].tolist(),
        "room_type": data["room_type"].tolist(), "guests": data["accommodates"].astype(int).tolist(),
        "price": raw["price_eur"].round().astype(int).tolist(), "photo": photos,
    })

    # one byte per number, each column has its own scale
    scale = np.abs(photo).max(axis=0) / 127
    small = np.round(photo / scale).astype(np.int8)
    small.tofile(OUT / "photos.bin")

    def zscore(s, known=None):
        ref = s if known is None else s[known]
        z = (s - ref.mean()) / ref.std()
        return z if known is None else np.where(known, z, 0.0)

    # the example searches use the description and the photo with the same weight, like the notebook
    read_text = SentenceTransformer(str(emb["text_model"]), device="cpu")
    read_photo = SentenceTransformer(str(emb["query_photo_model"]), device="cpu")
    scores, check = [], []
    for query in EXAMPLES:
        q = read_photo.encode(query, normalize_embeddings=True)
        by_text = zscore(text @ read_text.encode("query: " + query, normalize_embeddings=True))
        by_photo = zscore(photo @ q, has_photo)
        scores.append(np.round((by_text + by_photo) / 2 * 1000).astype(np.int16))
        check.append({"query": query, "vector": [round(float(v), 4) for v in q[:6]],
                      "same_top_20": len(set(np.argsort(-by_photo)[:20]) & set(np.argsort(-zscore((small * scale) @ q, has_photo))[:20]))})
    np.concatenate(scores).tofile(OUT / "example_scores.bin")
    write("search.json", {"examples": EXAMPLES, "listings": len(raw), "photo_scale": [float(f"{s:.4g}") for s in scale]})
    print(f"Search: {len(raw)} listings, {has_photo.mean():.1%} with a photo")
    print(json.dumps(check, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_map()
    make_search()
    # the page reads the same model as the API
    for f in ("price_model.json", "price_model_info.json"):
        shutil.copy(Path("models") / f, OUT / f)
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:<20} {f.stat().st_size / 1e6:.2f} MB")
