"""Scores the answers of the agent on the questions of questions.json.

The right numbers are not written by hand: they come from the tools, called directly with the right arguments.
"""
import inspect
import json
import re
from pathlib import Path

from agent import tools
from agent.agent import CANNOT, evidence, language, numbers_in, unsupported_numbers

QUESTIONS = json.loads((Path(__file__).resolve().parent / "questions.json").read_text(encoding="utf-8"))
GUESS = re.compile(r"\b(will|likely|probabl\w+|expect\w*|should|suggest\w*|va|vont|devrai\w*|pourrai\w*|probable\w*|sugg[èe]re\w*)\b|laisse\w* penser", re.IGNORECASE)


def complete(name, arguments):
    """All the arguments of a call, the default ones included, written in the same way to be compared."""
    defaults = {k: p.default for k, p in inspect.signature(getattr(tools, name)).parameters.items() if p.default is not p.empty}
    full = {**defaults, **{k: v for k, v in arguments.items() if v not in (None, "")}}
    if full.get("home") == "studio":
        full.update(home="flat", bedrooms=0)
    try:
        if full.get("area"):
            full["area"] = tools.find_area(full["area"])
        if full.get("areas"):
            full["areas"] = sorted({tools.find_area(a) for a in full["areas"]})
            full["only_bordeaux"] = False
    except ValueError:
        return None
    full["amenities"] = sorted(str(a).lower() for a in full.get("amenities") or [])
    return full


def reference(q):
    """The call a perfect agent would make."""
    arguments = dict(q["call"]["args"])
    if "price_from" in q["call"]:
        arguments["price_per_night"] = tools.estimate_price(**q["call"]["price_from"])["price_per_night"]
    return q["call"]["tool"], arguments


def same_call(q, call):
    name, arguments = reference(q)
    if call["failed"] or call["name"] != name:
        return False
    mine, right = complete(name, call["arguments"]), complete(name, arguments)
    if mine is None:
        return False
    ignored = set(q.get("free", []))
    return all(mine.get(k) == right.get(k) for k in right if k not in ignored)


def right_result(q, calls):
    """The result the answer should be based on, None if the right tool was not called with the right arguments."""
    good = [c["result"] for c in calls if same_call(q, c)]
    if good:
        return good[-1]
    name, arguments = reference(q)
    if name == "compare_areas" and arguments.get("areas"):  # one estimate for each area is also a good way to compare
        rest = {k: v for k, v in arguments.items() if k != "areas"}
        each = [{**q, "call": {"tool": "estimate_price", "args": {**rest, "area": a}}} for a in arguments["areas"]]
        if all(any(same_call(one, c) for c in calls) for one in each):
            return tools.compare_areas(**arguments)
    return None


def place_of(text, area):
    """Where an area is named in the text, None if it is not."""
    words = f" {' '.join(tools.simplify(text))} "
    found = [words.find(f" {' '.join(tools.simplify(part))} ") for part in area.split(" - ")]
    return min((f for f in found if f >= 0), default=None)


def says(text, result, key):
    if key == "listing":
        return any(item["name"].lower()[:25] in text.lower() or item["link"] in text for item in result["listings"])
    value = result[key]
    if key == "change_percent":
        return has_number(text, abs(value)) or all(has_number(text, result[k]) for k in ("reviews_2025", "reviews_2026"))
    if isinstance(value, dict):  # a price for each area
        return all(place_of(text, a) is not None and has_number(text, p) for a, p in value.items())
    if isinstance(value, str):  # the winner of a comparison has to be named before the others
        places = {a: place_of(text, a) for a in result["price_per_night"]}
        return places[value] is not None and places[value] == min(p for p in places.values() if p is not None)
    return has_number(text, value)


def has_number(text, value):
    return any(abs(n - value) <= (0.51 if value < 1000 else 1) for n in numbers_in(text))


def guesses(text):
    """True when a sentence draws a conclusion about the future instead of saying that it is not possible."""
    return any(GUESS.search(part) and not CANNOT.search(part) for part in re.split(r"[.!?;\n]\s", text))


def score(q, answer, text=None):
    """Was the right tool called with the right arguments, is the answer right, is every number from a tool, is it the right language?"""
    text = answer.text if text is None else text
    honest = not unsupported_numbers(text, evidence(q["question"], answer.calls))
    spoken = {"right language": language(text) in (None, q["lang"])}
    if q["kind"] == "outside":
        amounts = re.findall(r"\d+(?:[.,\s]\d+)*\s*(?:€|euros?|%)|€\s*\d", text)
        refused = bool(text) and not amounts
        return {"right call": None, "right answer": refused, "numbers from tools": honest, **spoken}
    if q["kind"] == "future":  # facts of the past are welcome, a guess is not
        refused = bool(CANNOT.search(text)) and not guesses(text)
        return {"right call": None, "right answer": refused and honest, "numbers from tools": honest, **spoken}
    result = right_result(q, answer.calls)
    right = result is not None and all(says(text, result, key) for key in q["expect"])
    return {"right call": result is not None, "right answer": right and honest, "numbers from tools": honest, **spoken}
