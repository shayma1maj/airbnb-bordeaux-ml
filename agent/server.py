"""MCP server of the project. Any assistant that speaks MCP can use the models with it.

Start it with `python -m agent.server`.
"""
import functools
import importlib.util
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BeforeValidator, Field

from agent import tools
from api.features import AMENITIES
from api.model import get_model

server = MCPServer("bordeaux-airbnb", version="1.0.0",
                   instructions="Prices of Airbnb homes in Bordeaux and the towns around it, the limit on nights for main homes, "
                                "the activity of each area and a search in the listings. Data from September 2026.")

Empty = BeforeValidator(lambda value: None if value == "" else value)  # small models send "" when they do not know
Area = Annotated[str, Field(description="Name of the place as the user wrote it. Small neighborhoods work too, such as Saint-Pierre, "
                                          "Quinconces, Bacalan, Bassins à flot or gare Saint-Jean. The areas covered are: "
                                          f"{', '.join(sorted(get_model().info['areas']))}")]
Guests = Annotated[int, Field(description="Number of guests the home can receive")]
Bedrooms = Annotated[int | None, Empty, Field(description="Number of bedrooms, 0 for a studio. Leave empty if the user did not say it")]
Beds = Annotated[int | None, Empty, Field(description="Number of beds. Leave empty if the user did not say it")]
Bathrooms = Annotated[float, Field(description="Number of bathrooms")]
Home = Annotated[Literal["flat", "studio", "house", "townhouse", "loft", "villa", "guesthouse"] | None, Empty,
                 Field(description="Kind of home. Fill it each time the user says it. In French, a T2 or a T3 is a flat")]
PrivateRoom = Annotated[bool, Field(description="True for a room in the home of the host, false for a whole home")]
MinimumNights = Annotated[int, Field(ge=1, le=365, description="Minimum stay asked by the host")]
Amenities = Annotated[list[str] | None, Field(description=f"Only the ones the user named, among: {', '.join(AMENITIES)}")]


NO_HOME = "The kind of home was not given, so this is for a flat. If the question says house, villa or another kind, call again with home."
SECOND_HOME = "There is no limit because main_home is false. If the question says that the host lives there, call again with main_home true."
CITY_AND_TOWNS = "This compares the city and the towns around it. If the question is only about the districts of Bordeaux, call again with only_bordeaux true."
CITY_ONLY = "This compares only the districts of the city. If the question is about the towns or the whole area, call again with only_bordeaux false."
NO_MAIN_HOME = "main_home was not given, so this is for a host who lives there. If the question says second home, call again with main_home false."


def studio(home, bedrooms):
    """A studio is a flat without a bedroom."""
    return ("flat", 0) if home == "studio" else (home, bedrooms)


def tool(function):
    """Registers a tool and gives its error messages to the model instead of hiding them."""
    @functools.wraps(function)
    def safe(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except ValueError as error:
            raise ToolError(str(error)) from error
    return server.tool()(safe)


@tool
def estimate_price(area: Area, guests: Guests, home: Home = None, bedrooms: Bedrooms = None, beds: Beds = None, bathrooms: Bathrooms = 1,
                   private_room: PrivateRoom = False, minimum_nights: MinimumNights = 2, amenities: Amenities = None) -> dict:
    """Estimate the price per night in euros of one home in one area, with the usual range and what pushes the price up or down."""
    home, bedrooms = studio(home, bedrooms)
    answer = tools.estimate_price(area, guests, bedrooms, beds, bathrooms, home or "flat", private_room, minimum_nights, amenities)
    return answer if home else {"assumed": NO_HOME, **answer}


@tool
def compare_areas(guests: Guests, home: Home = None, bedrooms: Bedrooms = None, beds: Beds = None, bathrooms: Bathrooms = 1,
                  private_room: PrivateRoom = False, minimum_nights: MinimumNights = 2, amenities: Amenities = None,
                  areas: Annotated[list[str] | None, Field(description="Areas to compare. Leave empty to compare all of them")] = None,
                  only_bordeaux: Annotated[bool, Field(description="True when the question is about the districts of the city itself: 'in Bordeaux', "
                                                                   "'which district', 'quel quartier'. False when it is about the whole area: "
                                                                   "'around Bordeaux', 'which town', 'quelle commune'")] = False,
                  ) -> dict:
    """Compare the price per night of the same home in several areas, and find the most expensive and the cheapest area."""
    home, bedrooms = studio(home, bedrooms)
    answer = tools.compare_areas(guests, bedrooms, beds, bathrooms, home or "flat", private_room, minimum_nights, amenities, areas, only_bordeaux)
    if not areas:
        answer = {"compared": CITY_ONLY if only_bordeaux else CITY_AND_TOWNS, **answer}
    return answer if home else {"assumed": NO_HOME, **answer}


@tool
def rental_limit(area: Area, nights: Annotated[int, Field(description="Number of nights the host would like to rent in one year")],
                 price_per_night: Annotated[float, Field(description="Price of one night in euros, not the number of nights. If the user did not give it, call estimate_price first")],
                 main_home: Annotated[bool | None, Empty, Field(
                     description="True when it is the home of the user: main home, 'I live there', 'I rent it when I travel', 'j'habite', "
                                 "'chez moi'. False only when the user says second home, holiday home or that they do not live there")] = None,
                 private_room: PrivateRoom = False) -> dict:
    """Apply the yearly limit on nights: how many nights the host can rent and the income with and without the limit."""
    answer = tools.rental_limit(area, nights, price_per_night, main_home is not False, private_room)
    if main_home is None:
        return {"assumed": NO_MAIN_HOME, **answer}
    return answer if main_home or private_room else {"check": SECOND_HOME, **answer}


@tool
def area_activity(area: Area) -> dict:
    """What already happened in an area: the activity in 2026 against 2025, measured by the guest reviews, and how the prices moved during 2026."""
    return tools.area_activity(area)


if importlib.util.find_spec("sentence_transformers"):
    @tool
    def search_listings(sentence: Annotated[str, Field(description="What the user is looking for, in their own words")],
                        max_price: Annotated[float | None, Field(description="Highest price per night in euros")] = None,
                        guests: Annotated[int, Field(description="Number of guests")] = 1,
                        area: Annotated[str | None, Field(description="Leave empty to search everywhere")] = None) -> dict:
        """Find real listings that match a sentence, with their price and link."""
        return tools.search_listings(sentence, max_price, guests, area)


if __name__ == "__main__":
    server.run()
