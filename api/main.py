"""API of the Bordeaux Airbnb project. Start it with `uvicorn api.main:app` and open /docs."""
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from api.features import AMENITIES
from api.market import activity, area_activity, night_limit
from api.model import PriceModel, get_model

app = FastAPI(title="Bordeaux Airbnb API", version="1.0.0",
              description="Estimates a price per night, applies the 90 night rule and gives the activity of each area. "
                          "Trained on public Inside Airbnb data. Estimates only, not legal advice.")
Model = Annotated[PriceModel, Depends(get_model)]


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "area": "Chartrons - Grand Parc - Jardin Public", "room_type": "Entire home/apt", "property_type": "Entire rental unit",
        "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1, "minimum_nights": 2,
        "amenities": ["wifi", "kitchen", "washer"]}]})

    area: str = Field(description="District of Bordeaux or town around it, see /options")
    room_type: str = "Entire home/apt"
    property_type: str = "Entire rental unit"
    accommodates: int = Field(ge=1, le=16, description="Number of guests")
    bedrooms: int = Field(ge=0, le=15)
    beds: int = Field(ge=1, le=30)
    bathrooms: float = Field(default=1, ge=0, le=10)
    shared_bathroom: bool = False
    minimum_nights: int = Field(default=2, ge=1, le=365)
    amenities: list[str] = []
    n_amenities: int | None = Field(default=None, ge=0, le=100, description="Total number of amenities, typical value if empty")
    latitude: float | None = Field(default=None, ge=44.7, le=45.1, description="Exact position, center of the area if empty")
    longitude: float | None = Field(default=None, ge=-0.9, le=-0.4)

    @model_validator(mode="after")
    def check(self):
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("give both latitude and longitude, or none of them")
        unknown = sorted(set(self.amenities) - set(AMENITIES))
        if unknown:
            raise ValueError(f"unknown amenities: {', '.join(unknown)}. Known: {', '.join(AMENITIES)}")
        return self


class Effect(BaseModel):
    feature: str
    percent: float


class Estimate(BaseModel):
    price: float
    low: float = Field(description="The range is made to hold 80% of the real prices. It holds 78% of them on the test set")
    high: float
    starting_price: float = Field(description="Price of an average listing, before the effects")
    effects: list[Effect] = Field(description="Effect of each feature on the price, biggest first")


class NightsQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area: str
    price: float = Field(gt=0, le=10000, description="Price per night")
    nights: int = Field(ge=0, le=365, description="Nights the host would like to rent in a year")
    main_home: bool = True
    whole_home: bool = True


class NightsAnswer(BaseModel):
    limit: int | None
    nights_allowed: int
    income_asked: float
    income_allowed: float
    loss: float
    note: str
    source: str
    checked_on: str


def check_choice(value, choices, name):
    if value not in choices:
        raise HTTPException(422, f"unknown {name}: {value}. See /options")


@app.get("/health")
def health(model: Model):
    return {"status": "ok", "data": model.info["snapshot"]}


@app.get("/options")
def options(model: Model):
    """Values accepted by the other routes."""
    i = model.info
    return {"areas": sorted(i["areas"]), "bordeaux_districts": i["bordeaux_districts"], "room_types": i["room_types"],
            "property_types": i["property_types"], "amenities": list(AMENITIES)}


@app.post("/price")
def price(listing: Listing, model: Model) -> Estimate:
    """Price per night, with a range and what pushes it up or down."""
    check_choice(listing.area, model.info["areas"], "area")
    check_choice(listing.room_type, model.info["room_types"], "room type")
    check_choice(listing.property_type, model.info["property_types"], "property type")
    return Estimate(**model.estimate(listing.model_dump()))


@app.post("/nights")
def nights(question: NightsQuestion, model: Model) -> NightsAnswer:
    """What the yearly limit on nights changes for a host."""
    check_choice(question.area, model.info["areas"], "area")
    in_bordeaux = question.area in model.info["bordeaux_districts"]
    return NightsAnswer(**night_limit(question.price, question.nights, in_bordeaux, question.main_home, question.whole_home))


@app.get("/activity/{area}")
def activity_of(area: str):
    """Guest reviews per month in an area, and the change between 2025 and 2026."""
    if area not in activity():
        raise HTTPException(404, f"unknown area: {area}. See /options")
    return area_activity(area)
