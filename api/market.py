"""The limit on nights, and the activity of each district or town."""
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ACTIVITY_FILE = Path(__file__).resolve().parent.parent / "features" / "monthly_activity.csv"

# main homes only: 90 nights a year in the city of Bordeaux since January 2026, 120 by default in France
BORDEAUX_LIMIT, NATIONAL_LIMIT = 90, 120
RULE_CHECKED_ON = "2026-12-23"
SOURCE = ("https://www.bordeaux.fr/le-mag/seance-du-8-juillet-2025-la-location-saisonniere-limitee-a-90-jours-pour-soutenir-le")


def night_limit(price, nights, in_bordeaux, main_home, whole_home):
    if not whole_home:
        limit, note = None, "The limit does not apply to a room rented by a host who stays in the home."
    elif not main_home:
        limit, note = None, "The limit does not apply to a second home, but it may need a permit. Ask the town hall."
    elif in_bordeaux:
        limit, note = BORDEAUX_LIMIT, "Main home in the city of Bordeaux."
    else:
        limit, note = NATIONAL_LIMIT, "Default limit for a main home. A town can lower it, so ask the town hall."
    allowed = nights if limit is None else min(nights, limit)
    return {"limit": limit, "nights_allowed": allowed, "income_asked": round(price * nights, 2),
            "income_allowed": round(price * allowed, 2), "loss": round(price * (nights - allowed), 2),
            "note": note, "source": SOURCE, "checked_on": RULE_CHECKED_ON}


@lru_cache
def activity():
    table = defaultdict(dict)
    with open(ACTIVITY_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            months = table[r["area"]]
            months[r["month"]] = months.get(r["month"], 0) + int(r["reviews"])
    return dict(table)


def area_activity(area):
    months = activity()[area]
    # January to August, the months available for every year
    totals = {y: sum(n for m, n in months.items() if m[:4] == y and m[5:] <= "08") for y in ("2025", "2026")}
    change = round((totals["2026"] / totals["2025"] - 1) * 100, 1) if totals["2025"] else None
    return {"area": area, "reviews_2025": totals["2025"], "reviews_2026": totals["2026"], "change_percent": change,
            "period": "January to August", "months": dict(sorted(months.items()))}
