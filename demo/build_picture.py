"""Draws the picture at the top of the README with the price model.

Run `python -m demo.build_picture`, it writes images/price_map.svg.
"""
import json
import re
from html import escape
from pathlib import Path

from api.model import get_model

ROOT = Path(__file__).resolve().parent.parent
HOME = {"area": "Chartrons - Grand Parc - Jardin Public", "room_type": "Entire home/apt", "property_type": "Entire rental unit",
        "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1, "shared_bathroom": False, "minimum_nights": 2, "amenities": []}
RAMP = [(205, 227, 252), (57, 143, 238), (13, 58, 122)]
INK, SOFT, ENAMEL, UP, DOWN, PICK = "#17202e", "#566173", "#14387a", "#1b64be", "#c2700a", "#ffb21a"
WIDTH, HEIGHT, MAP = 1200, 600, 640
VIEW = (560, 455, 280)  # left, top and size of the city on the map of the demo


def color(share):
    start, end, t = (*RAMP[:2], share * 2) if share < 0.5 else (*RAMP[1:], share * 2 - 1)
    return "#" + "".join(f"{round(a + (b - a) * t):02x}" for a, b in zip(start, end))


def text(x, y, content, size, fill=INK, weight=400, anchor="start"):
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(content)}</text>'


def draw():
    model, areas = get_model(), json.loads((ROOT / "demo" / "data" / "areas.json").read_text(encoding="utf-8"))["areas"]
    left, top, size = VIEW
    scale = HEIGHT / size
    prices = {a["name"]: model.estimate({**HOME, "area": a["name"]})["price"] for a in areas}
    low, high = min(prices.values()), max(prices.values())

    shapes, labels, chosen = [], [], ""
    for a in areas:
        share = (prices[a["name"]] - low) / (high - low)
        points = re.findall(r"([ML])([\d.]+) ([\d.]+)", a["path"])
        path = "".join(f"{c}{(float(x) - left) * scale:.0f} {(float(y) - top) * scale:.0f}" for c, x, y in points)
        x, y = ((c - o) * scale for c, o in zip(a["center"], (left, top)))
        shapes.append(f'<path d="{path}" fill="{color(share)}"/>')
        if a["name"] == HOME["area"]:
            chosen = f'<path d="{path}" fill="none" stroke="{PICK}" stroke-width="5"/>'
        if 30 < x < MAP - 30 and 25 < y < HEIGHT - 20:
            labels.append(text(x, y + 6, f"{prices[a['name']]:.0f} €", 17, "#fff" if share > 0.45 else INK, 600, "middle"))

    answer, x = model.estimate(HOME), MAP + 60
    right = [
        text(x, 62, "A flat for 4 with 2 bedrooms", 25, SOFT), text(x, 98, "in Chartrons", 25, SOFT),
        text(x, 190, f"{answer['price']:.0f} €", 88, ENAMEL, 700).replace("</text>", '<tspan font-size="25" font-weight="400" dx="14">a night</tspan></text>'),
        text(x, 232, f"Usually between {answer['low']:.0f} € and {answer['high']:.0f} €", 22, SOFT),
        text(x, 312, "Why this price", 24, ENAMEL, 640),
    ]
    effects = answer["effects"][:5]
    longest = max(abs(e["percent"]) for e in effects)
    for i, e in enumerate(effects):
        y, bar = 352 + i * 44, abs(e["percent"]) / longest * 210
        right += [text(x, y, e["feature"], 19), f'<rect x="{x + 180}" y="{y - 16}" width="{bar:.0f}" height="20" rx="3" fill="{UP if e["percent"] > 0 else DOWN}"/>',
                  text(x + 190 + bar, y, f"{e['percent']:+.0f}%", 19, INK, 600)]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" font-family="Archivo, Inter, Segoe UI, Helvetica, Arial, sans-serif">'
            f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#fff"/><clipPath id="map"><rect width="{MAP}" height="{HEIGHT}"/></clipPath>'
            f'<g clip-path="url(#map)" stroke="#fff" stroke-width="2" stroke-linejoin="round">{"".join(shapes)}{chosen}</g>{"".join(labels)}{"".join(right)}</svg>\n')


if __name__ == "__main__":
    out = ROOT / "images" / "price_map.svg"
    out.write_text(draw(), encoding="utf-8")
    print(f"Saved {out.relative_to(ROOT)}, {out.stat().st_size / 1e3:.0f} KB")
