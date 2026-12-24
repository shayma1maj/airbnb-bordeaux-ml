"""An assistant that answers questions about Airbnb homes in Bordeaux with the models of the project.

It runs an open model on the computer with Ollama, so there is no key and nothing to pay:

    ollama pull qwen3.5:9b
    python -m agent.agent "How much for a flat for 4 in Chartrons?"
"""
import asyncio
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx2 as httpx
from mcp import Client, MCPError, StdioServerParameters

ROOT = Path(__file__).resolve().parent.parent
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("AGENT_MODEL", "qwen3.5:9b")
MAX_STEPS = 6

SYSTEM = """You answer questions about Airbnb homes in Bordeaux (France) and the towns around it.

Rules:
- Every price, number of nights and percentage must come from a tool. Never guess one and never use what you already know.
- Call the tools straight away with what the user said and nothing more. Do not ask for more details: when something is missing, leave it empty, the tool uses a usual value and tells you which one. Say in your answer what was assumed.
- If the question needs two tools, call them one after the other. For example, estimate the price first, then apply the limit on nights. Say which price and how many nights you used.
- If a tool returns an error, read it, correct the call and try again. If it cannot be done, say so.
- The tools only know Airbnb homes around Bordeaux in 2026. For another city, hotels, or advice about buying or taxes, do not call a tool: say that you cannot answer and give no number.
- The tools know what happened, not what will happen. When the user asks how prices or the activity will move, say first that you cannot predict it. Then you can call area_activity and tell what already happened in 2026, without drawing a conclusion for the future.
- For a listing, always give its name, its price and its link.
- Answer in two or three short sentences, with prices in euros. A question in English gets an answer in English, a question in French gets an answer in French."""

FRENCH = {"le", "la", "les", "des", "une", "est", "pour", "vous", "et", "je", "avec", "dans", "sur", "pas", "votre", "par", "nuit"}
ENGLISH = {"the", "is", "for", "you", "and", "with", "of", "in", "your", "this", "not", "to", "are", "can", "per", "night"}
SECOND_HOME = re.compile(r"second|holiday|vacation|vacances|investment|locatif|(not|never|n't) live|n'(y )?(habite|vis) (pas|plus)"
                         r"|not my main|pas ma résidence", re.IGNORECASE)
# a question about what will happen: a time to come, a verb in the future, a movement of the prices
TIME = re.compile(r"next (year|summer|winter|spring|autumn|season|months?|years)|in \d+ years?|future|20(2[7-9]|[3-9]\d)|prochaine?s?\b"
                  r"|avenir|d'ici|dans \d+ (ans|mois)", re.IGNORECASE)
LATER = re.compile(r"\b(will|won't|gonna|going to|va|vont|\w+era|\w+eront)\b", re.IGNORECASE)
MOVE = re.compile(r"\b(go(ing)? (up|down)|ris(e|ing)|increas|decreas|grow|drop|fall|climb|monte(r|nt|ra|ront)?\b|augment|baiss|diminu|grimp|chut|évolu)",
                  re.IGNORECASE)
LEVEL = re.compile(r"price|cost|rate|expensive|cheap|chang|prix|tarif|coût|cher\b", re.IGNORECASE)
FORECAST = re.compile(r"forecast|predict|prévision|prévoir|prédi|pronosti", re.IGNORECASE)
CANNOT = re.compile(r"cannot|can't|can not|unable|not (able|possible)|impossible|no way to|not (know|predict)|don't know|pas possible|incapable"
                    r"|n(e |')(peu\w*|permet\w*|sai\w*|sav\w*|dis\w*|donn\w*) (donc )?pas", re.IGNORECASE)
HOMES = {"studio": r"studio", "guesthouse": r"guest ?house|maison d'hôtes?", "townhouse": r"town ?house|maison de ville", "villa": r"villa",
         "loft": r"loft", "house": r"house|maison", "flat": r"flat|apartment|appart(ement)?|T[1-6]"}
PRICE_OF_A_NIGHT = re.compile(r"(\d+(?:[.,]\d+)?) ?(?:€|euros?)? ?(?:a|per|each|the|/|la|par|chaque) ?(?:night|nuit)\b", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:[ \u00a0\u202f.,]\d+)*")


def to_number(text):
    text = re.sub(r"[ \u00a0\u202f]", " ", text)
    if re.fullmatch(r"\d{1,3}(?:[ .,]\d{3})+", text):
        return float(re.sub(r"[ .,]", "", text))
    return float(text.replace(" ", "").replace(",", ".")) if text.count(".") + text.count(",") <= 1 else None


def numbers_in(text):
    text = re.sub(r"https?://\S+|^\W*\d+[.)]\s", " ", text, flags=re.MULTILINE)  # without links and the numbers of a list
    found = (to_number(t) for t in NUMBER.findall(text))
    return [n for n in found if n is not None]


def numbers_of(value):
    """Every number inside a question, the arguments of a call or the result of a tool."""
    if isinstance(value, dict):
        return [n for part in (*value.keys(), *value.values()) for n in numbers_of(part)]
    if isinstance(value, list):
        return [n for part in value for n in numbers_of(part)]
    if isinstance(value, str):
        return numbers_in(value)
    return [] if value is None else [float(value)]


def is_known(number, known):
    return any(abs(number - k) <= max(0.51, 0.005 * k) for k in known)


def unsupported_numbers(answer, sources):
    """Numbers of the answer that are neither in the question nor in what the tools returned."""
    known = set(numbers_of(sources)) | {2025.0, 2026.0}
    known |= {abs(a - b) for a in known for b in known}  # "20 € more than in Pessac" is fine
    return [n for n in numbers_in(answer) if n > 3 and not is_known(n, known)]


def language(text):
    """"fr", "en", or None when the text is too short to know."""
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    french, english = (sum(w in known for w in words) for known in (FRENCH, ENGLISH))
    return None if french == english else "fr" if french > english else "en"


def evidence(question, calls):
    """Where a number may come from: the question and the results of the tools."""
    return [question] + [c["result"] for c in calls if not c["failed"]]


def made_up_price(question, calls, arguments):
    """Name of the argument when the model gives a tool a price that nobody gave it."""
    said = numbers_in(question)
    for n in numbers_in(str(arguments.get("nights", ""))):  # the 200 of "200 nights" is not a price
        if n in said:
            said.remove(n)
    known = said + numbers_of(evidence("", calls))
    for key in ("price_per_night", "max_price"):
        if any(not is_known(n, known) for n in numbers_in(str(arguments.get(key) or ""))):
            return key
    return None


def is_forecast(question):
    """Does one sentence of the question ask how things will move? Renting 90 nights next year is a plan, not a forecast."""
    for sentence in re.split(r"[.!?]\s", question):
        time, later, move, level = (bool(words.search(sentence)) for words in (TIME, LATER, MOVE, LEVEL))
        if FORECAST.search(sentence) or move and (time or later) or time and later and level:
            return True
    return False


def home_in(question):
    """The kind of home written in the question, None when there is none or when there are several."""
    kinds = []
    for kind, words in HOMES.items():  # "maison de ville" is removed before looking for "maison"
        question, times = re.subn(rf"\b({words})s?\b", " ", question, flags=re.IGNORECASE)
        kinds += [kind] * bool(times)
    if kinds == ["studio", "flat"]:
        return "studio"
    return kinds[0] if len(kinds) == 1 else None


def refuse(question, calls, name, arguments):
    """Why a call is not accepted, None when it is fine."""
    home, given = home_in(question), arguments.get("home") or "flat"
    fine = given == home or home == "studio" and str(arguments.get("bedrooms")) == "0"
    if arguments.get("private_room") and home not in ("flat", "house", "townhouse"):  # the only homes with rooms in the data
        fine = True
    if name in ("estimate_price", "compare_areas") and home and not fine:
        return f"Error: the question says {home}. Call again with home set to {home}."
    said, price = {to_number(n) for n in PRICE_OF_A_NIGHT.findall(question)}, numbers_in(str(arguments.get("price_per_night") or ""))
    if name == "rental_limit" and len(said) == 1 and price and not is_known(price[0], said):
        return f"Error: the user gave the price of a night, {said.pop():g} euros. Call again with this price_per_night."
    wrong = made_up_price(question, calls, arguments)
    if wrong:
        return (f"Error: {arguments[wrong]} is not a price given by the user or by a tool. Read the question again: "
                "if the user gave the price of a night, use it. If not, call estimate_price.")
    # saying that the limit does not apply when it does is the worst mistake, so a second home has to be written in the question
    if arguments.get("main_home") is False and not arguments.get("private_room") and not SECOND_HOME.search(question):
        return "Error: the user did not say that it is a second home. Call again with main_home true."
    return None


def to_correct(question, text, unsupported):
    """What the model has to change in its answer, None when it is fine."""
    if is_forecast(question) and not CANNOT.search(text):
        return ("Nobody can know this from the tools: they only know what already happened. Write the answer again. "
                "Say first that you cannot predict it, then only give what the tools said, without a conclusion for the future.")
    if unsupported:
        wrong = ", ".join(f"{n:g}" for n in unsupported)
        return (f"These numbers do not come from the tools: {wrong}. Write the answer again "
                "with only the numbers given by the tools, or call a tool to get them.")
    asked, answered = language(question), language(text)
    if asked and answered and asked != answered:
        return f"The question is in {'French' if asked == 'fr' else 'English'}. Write the same answer in this language."
    return None


@dataclass
class Answer:
    text: str = ""
    first_text: str = ""  # before the checks
    calls: list = field(default_factory=list)
    unsupported: list = field(default_factory=list)
    seconds: float = 0.0


class Agent:
    def __init__(self, tools, model=MODEL, url=OLLAMA, use_tools=True, system=SYSTEM):
        self.tools, self.model, self.url, self.use_tools, self.system = tools, model, url, use_tools, system

    async def chat(self, messages, schemas):
        body = {"model": self.model, "messages": messages, "stream": False, "think": False,
                "options": {"temperature": 0, "seed": 0, "num_ctx": 8192}}
        if schemas:
            body["tools"] = schemas
        async with httpx.AsyncClient(timeout=300) as http:
            reply = await http.post(f"{self.url}/api/chat", json=body)
        reply.raise_for_status()
        return reply.json()["message"]

    async def ask(self, question):
        start, answer = time.time(), Answer()
        schemas = []
        if self.use_tools:
            schemas = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
                       for t in (await self.tools.list_tools()).tools]
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": question}]
        for _ in range(MAX_STEPS):
            message = await self.chat(messages, schemas)
            messages.append(message)
            wanted = message.get("tool_calls") or []
            if wanted:
                for call in wanted:
                    messages.append(await self.run_tool(call["function"], answer, question))
                continue
            answer.text = (message.get("content") or "").strip()
            answer.unsupported = unsupported_numbers(answer.text, evidence(question, answer.calls))
            change = to_correct(question, answer.text, answer.unsupported)
            if answer.first_text or not change or not self.use_tools:
                break
            # one chance to correct the answer
            answer.first_text = answer.text
            messages.append({"role": "user", "content": change})
        answer.first_text = answer.first_text or answer.text
        answer.seconds = time.time() - start
        return answer

    async def run_tool(self, function, answer, question):
        name, arguments = function["name"], function.get("arguments") or {}
        refused = refuse(question, answer.calls, name, arguments)
        try:
            if refused:
                text, failed = refused, True
            else:
                result = await self.tools.call_tool(name, arguments)
                text, failed = result.content[0].text, bool(result.is_error)
        except MCPError as error:  # for example a tool that does not exist
            text, failed = f"Error: {error}", True
        answer.calls.append({"name": name, "arguments": arguments, "result": text if failed else json.loads(text), "failed": failed})
        return {"role": "tool", "tool_name": name, "content": text}


async def main(question):
    server = StdioServerParameters(command=sys.executable, args=["-m", "agent.server"], cwd=str(ROOT))
    async with Client(server) as tools:
        answer = await Agent(tools).ask(question)
    for call in answer.calls:
        print(f"[{call['name']}] {json.dumps(call['arguments'], ensure_ascii=False)}", file=sys.stderr)
    print(answer.text)
    if answer.unsupported:
        print("Be careful, these numbers do not come from the models:", answer.unsupported, file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "How much for a flat for 4 with 2 bedrooms in Chartrons?"))
