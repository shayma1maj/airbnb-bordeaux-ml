"""The language model is replaced by a script, so these tests need neither a GPU nor a download."""
import asyncio
import json

import pytest
from mcp import Client

from agent import tools
from agent.agent import Agent, language, numbers_in, unsupported_numbers
from agent.evaluate import QUESTIONS, reference, same_call, score
from agent.server import server
from api.model import get_model

FLAT = {"area": "Chartrons", "guests": 4, "bedrooms": 2, "home": "flat"}
CHARTRONS = "Chartrons - Grand Parc - Jardin Public"


class ScriptedAgent(Agent):
    """Gives the prepared messages one by one instead of calling a model."""

    def __init__(self, client, *messages):
        super().__init__(client)
        self.script, self.seen = list(messages), []

    async def chat(self, messages, schemas):
        self.seen = list(messages)
        return self.script.pop(0)


def call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def say(text):
    return {"role": "assistant", "content": text}


def ask(question, *messages):
    async def run():
        async with Client(server) as client:
            agent = ScriptedAgent(client, *messages)
            return agent, await agent.ask(question)
    return asyncio.run(run())


@pytest.mark.parametrize(("name", "area"), [
    ("les Chartrons", CHARTRONS), ("grand parc", CHARTRONS), ("merignac", "Mérignac"), ("St Augustin", "Saint Augustin - Tauzin - Alphonse Dupeux"),
    ("centre-ville", "Centre ville (Bordeaux)"), ("Pessac centre", "Pessac"), ("Bacalan", "Bordeaux Maritime"),
    ("Saint-Jean train station", "Bordeaux Sud"), ("quartier Saint-Pierre", "Centre ville (Bordeaux)"),
    ("quartier de la Bastide", "La Bastide"), ("Saint Médard", "Saint-Médard-en-Jalles"),
])
def test_areas_the_way_people_write_them(name, area):
    assert tools.find_area(name) == area


@pytest.mark.parametrize("name", ["Paris", "Bordeaux", "", "Saint", "Lyon 3"])
def test_other_places_are_refused(name):
    with pytest.raises(ValueError, match="area|districts"):
        tools.find_area(name)


def test_every_area_is_found_by_its_own_name():
    for area in get_model().info["areas"]:
        assert tools.find_area(area) == area


def test_same_price_as_the_api():
    listing = {"area": CHARTRONS, "room_type": "Entire home/apt", "property_type": "Entire rental unit", "accommodates": 4,
               "bedrooms": 2, "beds": 2, "bathrooms": 1, "shared_bathroom": False, "minimum_nights": 2, "amenities": []}
    assert tools.estimate_price(**FLAT)["price_per_night"] == round(get_model().estimate(listing)["price"])


def test_comparison_agrees_with_single_prices():
    answer = tools.compare_areas(guests=4, bedrooms=2)
    assert len(answer["price_per_night"]) == 35
    assert answer["price_per_night"][CHARTRONS] == tools.estimate_price(**FLAT)["price_per_night"]
    assert answer["price_per_night"][answer["cheapest"]] == min(answer["price_per_night"].values())


def test_server_explains_errors_to_the_model():
    async def run():
        async with Client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            return names, await client.call_tool("estimate_price", {"area": "Paris", "guests": 2, "home": "flat"})
    names, answer = asyncio.run(run())
    assert {"estimate_price", "compare_areas", "rental_limit", "area_activity"} <= names
    assert answer.is_error and "only covers these areas" in answer.content[0].text


def test_nothing_important_is_assumed_in_silence():
    """The kind of home and the main home change the answer, so the result says what was assumed when they are missing."""
    _, answer = ask("House for 6 in Eysines?", call("estimate_price", area="Eysines", guests=6),
                    call("estimate_price", area="Eysines", guests=6, home="house"), call("rental_limit", area="Eysines", nights=9, price_per_night=6),
                    say("Done."))
    flat, house, limit = (c["result"] for c in answer.calls)
    assert "for a flat" in flat["assumed"] and flat["home"]["kind"] == "flat"
    assert "assumed" not in house and house["home"]["kind"] == "house"
    assert "who lives there" in limit["assumed"] and limit["main_home"]


def test_values_that_small_models_send():
    _, answer = ask("Studio for 2 in Talence, 2 nights in my second home?", call("estimate_price", area="Talence", guests=2, home="studio", beds=""),
                    call("rental_limit", area="Talence", nights=2, price_per_night=2, main_home=False), say("Done."))
    studio, second_home = (c["result"] for c in answer.calls)
    assert studio["home"]["kind"] == "flat" and studio["home"]["bedrooms"] == 0
    assert "call again" in second_home["check"]
    q = {"call": {"tool": "estimate_price", "args": {"area": "Talence", "guests": 2, "bedrooms": 0}}}
    assert same_call(q, answer.calls[0])


def test_agent_uses_the_result_of_a_tool():
    price = tools.estimate_price(**FLAT)["price_per_night"]
    agent, answer = ask("Flat for 4, 2 bedrooms, Chartrons?", call("estimate_price", **FLAT), say(f"About {price} € a night."))
    assert answer.text == f"About {price} € a night." and not answer.unsupported
    assert answer.calls[0]["result"]["price_per_night"] == price
    assert agent.seen[-1]["role"] == "tool" and str(price) in agent.seen[-1]["content"]


def test_agent_corrects_an_invented_number():
    price = tools.estimate_price(**FLAT)["price_per_night"]
    agent, answer = ask("Flat for 4 in Chartrons?", call("estimate_price", **FLAT), say("About 999 € a night."), say(f"About {price} €."))
    assert answer.first_text == "About 999 € a night." and answer.text == f"About {price} €."
    assert "999" in agent.seen[-1]["content"]


def test_agent_cannot_give_an_invented_price_to_a_tool():
    limit = {"area": "Pessac", "nights": 100, "main_home": True}
    price = tools.estimate_price("Pessac", 2)["price_per_night"]
    _, answer = ask("Flat for 2 in Pessac, my main home, 100 nights. My income?", call("rental_limit", **limit, price_per_night=333),
                    call("estimate_price", area="Pessac", guests=2, home="flat"), call("rental_limit", **limit, price_per_night=price), say("Done."))
    assert [c["failed"] for c in answer.calls] == [True, False, False]
    assert answer.calls[2]["result"]["income_without_limit"] == 100 * price


def test_number_of_nights_is_not_a_price():
    limit = {"area": "Pessac", "nights": 130, "main_home": True}
    _, answer = ask("My main home in Pessac, 100 € a night, 130 nights?", call("rental_limit", **limit, price_per_night=130),
                    call("rental_limit", **limit, price_per_night=100), say("Done."))
    assert [c["failed"] for c in answer.calls] == [True, False]
    _, answer = ask("My main home in Pessac, 130 € a night, 130 nights?", call("rental_limit", **limit, price_per_night=130), say("Done."))
    assert not answer.calls[0]["failed"]


@pytest.mark.parametrize(("question", "accepted"), [
    ("I rent my flat in Pessac when I travel, 80 € a night, 99 nights.", False), ("J'habite à Pessac, 80 € la nuit, 99 nuits.", False),
    ("Second home in Pessac, 80 € a night, 99 nights.", True), ("Je n'habite pas mon appartement de Pessac : 80 € la nuit, 99 nuits.", True),
])
def test_a_second_home_has_to_be_in_the_question(question, accepted):
    _, answer = ask(question, call("rental_limit", area="Pessac", nights=99, price_per_night=80, main_home=False), say("Done."))
    assert answer.calls[0]["failed"] != accepted


def test_agent_answers_in_the_language_of_the_question():
    agent, answer = ask("Is the limit for me?", say("La limite est pour vous."), say("The limit is for you."))
    assert answer.first_text == "La limite est pour vous." and answer.text == "The limit is for you."
    assert "in English" in agent.seen[-1]["content"]


def test_agent_survives_a_tool_that_does_not_exist():
    _, answer = ask("Hello", call("book_a_flight"), say("I cannot do that."))
    assert answer.calls[0]["failed"] and answer.text == "I cannot do that."


def test_numbers_are_read_in_both_languages():
    assert numbers_in("10 800 € au lieu de 18\u202f000 €, soit 7,9 %") == [10800, 18000, 7.9]
    assert numbers_in("1,234 € or 12.5, see https://site.com/99") == [1234, 12.5]
    assert numbers_in("Two homes:\n1. **House**, 202 €\n 2. Villa, 211 €") == [202, 211]
    assert unsupported_numbers("148 €, between 102 and 210 €, 46 € more", [{"price": 148, "range": [102, 210]}]) == []
    assert unsupported_numbers("150 €", ["4 guests", {"price": 148}]) == [150]


def test_questions_have_a_right_answer():
    for q in [q for group in QUESTIONS.values() for q in group]:
        if q["kind"] == "outside":
            continue
        name, arguments = reference(q)
        if name != "search_listings":
            result = getattr(tools, name)(**arguments)
            assert all(key in result for key in q["expect"]), q["id"]
        assert same_call(q, {"name": name, "arguments": arguments, "failed": False}), q["id"]


def test_score():
    q = next(q for q in QUESTIONS["first test"] if q["id"] == "t17")  # Talence or Pessac
    name, arguments = reference(q)
    done = call(name, home="flat", **json.loads(json.dumps(arguments)))
    assert score(q, ask(q["question"], done, say("Talence is more expensive than Pessac."))[1])["right answer"]
    assert not score(q, ask(q["question"], done, say("Pessac is more expensive than Talence."))[1])["right answer"]
    assert not score(q, ask(q["question"], say("Talence."))[1])["right answer"]
    one_by_one = [call("estimate_price", area=a, guests=4, bedrooms=2, home="flat") for a in ("Talence", "Pessac")]
    assert score(q, ask(q["question"], *one_by_one, say("Talence is more expensive than Pessac."))[1])["right answer"]
    assert not score(q, ask(q["question"], one_by_one[0], say("Talence is more expensive than Pessac."))[1])["right call"]


def test_language_of_an_answer():
    assert language("Le prix est de 148 € pour une nuit aux Chartrons.") == "fr"
    assert language("The price of a night in La Bastide is 148 €.") == "en"
    assert language("99 € par nuit.") == "fr"
    assert language("148 €") is None
    for q in [q for group in QUESTIONS.values() for q in group]:
        assert language(q["question"]) in (None, q["lang"]), q["id"]
