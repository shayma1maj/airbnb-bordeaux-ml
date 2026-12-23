"""The online demo computes the price in JavaScript. It has to give the same answers as the API."""
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from api.features import AMENITIES
from api.model import get_model

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = """
import {{ readFileSync }} from "node:fs";
import {{ PriceModel }} from {module};
const read = (f) => JSON.parse(readFileSync(f, "utf8"));
const model = new PriceModel(read("models/price_model.json"), read("models/price_model_info.json"));
console.log(JSON.stringify(JSON.parse(readFileSync(0, "utf8")).map((l) => model.estimate(l))));
"""


def random_listing(rng, info):
    return {
        "area": rng.choice(sorted(info["areas"])), "room_type": rng.choice(info["room_types"]),
        "property_type": rng.choice(info["property_types"]), "accommodates": rng.randint(1, 16), "bedrooms": rng.randint(0, 8),
        "beds": rng.randint(1, 16), "bathrooms": rng.randint(0, 10) / 2, "shared_bathroom": rng.random() < 0.3,
        "minimum_nights": rng.choice([1, 2, 3, 7, 30, 90]), "amenities": rng.sample(sorted(AMENITIES), rng.randint(0, 12)),
    }


@pytest.mark.parametrize("name", ["price_model.json", "price_model_info.json"])
def test_same_model_as_the_api(name):
    assert (ROOT / "demo" / "data" / name).read_bytes() == (ROOT / "models" / name).read_bytes()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_same_answers_as_the_api():
    model, rng = get_model(), random.Random(0)
    listings = [random_listing(rng, model.info) for _ in range(300)]
    script = SCRIPT.format(module=json.dumps((ROOT / "demo" / "model.js").as_uri()))
    run = subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(listings), text=True, encoding="utf-8",
                         capture_output=True, cwd=ROOT, check=False)
    assert run.returncode == 0, run.stderr
    for listing, js in zip(listings, json.loads(run.stdout)):
        api = model.estimate(listing)
        for key in ("price", "low", "high", "starting_price"):
            assert js[key] == pytest.approx(api[key], abs=0.02), key
        effects = {e["feature"]: e["percent"] for e in js["effects"]}
        for e in api["effects"]:
            assert effects[e["feature"]] == pytest.approx(e["percent"], abs=0.12), e["feature"]
