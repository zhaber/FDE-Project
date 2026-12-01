"""Deterministic synthetic travel catalog and thread-safe in-memory booking ledger.

All airlines, properties, fares, and advisory entries in this module are
strictly synthetic demonstration data designed for reproducible testing,
offline evaluation, and local development without external API credentials.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, replace
from typing import Literal

from voyager_concierge.tools.schemas import CabinClass

TAX_AND_FEE_RATE = 0.12

IATA_CITY_GROUPS: dict[str, tuple[str, ...]] = {
    "TYO": ("HND", "NRT"),
    "PAR": ("CDG", "ORY"),
    "LON": ("LHR", "LGW"),
    "NYC": ("JFK", "LGA", "EWR"),
    "ROM": ("FCO",),
    "SYD": ("SYD",),
    "SFO": ("SFO",),
    "LAX": ("LAX",),
    "ORD": ("ORD",),
}

RESTRICTED_DESTINATION_ALIASES: frozenset[str] = frozenset(
    {
        "kp",
        "prk",
        "pyongyang",
        "north korea",
        "dprk",
        "fnj",
    }
)

_RESTRICTED_CODE_PATTERN = re.compile(r"\b(?:kp|prk|fnj)\b", re.IGNORECASE)
_RESTRICTED_PHRASE_PATTERN = re.compile(
    r"\b(?:pyongyang|north\s+korea|dprk)\b",
    re.IGNORECASE,
)


class BookingNotFoundError(LookupError):
    """Raised when a booking reference does not exist in the booking ledger."""


class BookingAlreadyCancelledError(ValueError):
    """Raised when attempting to cancel a reservation that is already cancelled."""


@dataclass(frozen=True)
class FlightCatalogItem:
    """Synthetic flight inventory record."""

    flight_id: str
    airline: str
    flight_number: str
    origin: str
    destination: str
    departure_time: str
    arrival_time: str
    duration_minutes: int
    stops: int
    cabin_class: CabinClass
    price_usd: float
    refundable: bool
    seats_available: int


@dataclass(frozen=True)
class HotelCatalogItem:
    """Synthetic hotel inventory record."""

    hotel_id: str
    name: str
    city: str
    city_aliases: tuple[str, ...]
    neighborhood: str
    star_rating: int
    rating: float
    nightly_rate_usd: float
    refundable: bool
    cancellation_policy: str
    amenities: tuple[str, ...]


@dataclass(frozen=True)
class TravelAdvisoryItem:
    """Synthetic destination travel advisory record."""

    destination: str
    country_code: str
    aliases: tuple[str, ...]
    advisory_level: int
    advisory_label: str
    is_restricted: bool
    visa_requirements: str
    health_notices: tuple[str, ...]
    precautions: tuple[str, ...]
    last_updated: str


@dataclass(frozen=True)
class BudgetBreakdown:
    """Deterministic itemized USD trip budget estimate."""

    flight_total_usd: float
    hotel_total_usd: float
    incidentals_total_usd: float
    estimated_taxes_and_fees_usd: float
    total_estimated_cost_usd: float
    per_traveler_cost_usd: float
    budget_limit_usd: float
    within_budget: bool
    remaining_budget_usd: float


@dataclass(frozen=True)
class BookingRecord:
    """Immutable snapshot of a flight or hotel reservation stored in the ledger."""

    booking_id: str
    reservation_type: Literal["flight", "hotel"]
    item_id: str
    status: Literal["CONFIRMED", "CANCELLED"]
    traveler_name: str
    total_price_usd: float
    refundable: bool
    summary: str
    refund_amount_usd: float = 0.0
    cancellation_reason: str | None = None


FLIGHT_CATALOG: tuple[FlightCatalogItem, ...] = (
    # SFO -> Tokyo (HND / NRT)
    FlightCatalogItem(
        flight_id="FL-TYO-101",
        airline="Pacific Sky Air",
        flight_number="PS101",
        origin="SFO",
        destination="HND",
        departure_time="11:30",
        arrival_time="15:50+1",
        duration_minutes=680,
        stops=0,
        cabin_class="economy",
        price_usd=890.0,
        refundable=True,
        seats_available=14,
    ),
    FlightCatalogItem(
        flight_id="FL-TYO-102",
        airline="Sakura Wings",
        flight_number="SW204",
        origin="SFO",
        destination="NRT",
        departure_time="13:15",
        arrival_time="17:05+1",
        duration_minutes=710,
        stops=0,
        cabin_class="economy",
        price_usd=740.0,
        refundable=False,
        seats_available=9,
    ),
    FlightCatalogItem(
        flight_id="FL-TYO-103",
        airline="Horizon Aero",
        flight_number="HA410",
        origin="SFO",
        destination="NRT",
        departure_time="10:00",
        arrival_time="13:40+1",
        duration_minutes=700,
        stops=0,
        cabin_class="premium_economy",
        price_usd=1580.0,
        refundable=True,
        seats_available=6,
    ),
    FlightCatalogItem(
        flight_id="FL-TYO-104",
        airline="Pacific Sky Air",
        flight_number="PS105",
        origin="SFO",
        destination="HND",
        departure_time="12:45",
        arrival_time="17:00+1",
        duration_minutes=675,
        stops=0,
        cabin_class="business",
        price_usd=3450.0,
        refundable=True,
        seats_available=4,
    ),
    FlightCatalogItem(
        flight_id="FL-TYO-105",
        airline="Pacific Sky Air",
        flight_number="PS199",
        origin="SFO",
        destination="HND",
        departure_time="14:00",
        arrival_time="18:10+1",
        duration_minutes=670,
        stops=0,
        cabin_class="first",
        price_usd=16500.0,
        refundable=True,
        seats_available=2,
    ),
    # JFK -> Tokyo (HND)
    FlightCatalogItem(
        flight_id="FL-TYO-106",
        airline="Sakura Wings",
        flight_number="SW310",
        origin="JFK",
        destination="HND",
        departure_time="13:00",
        arrival_time="16:30+1",
        duration_minutes=870,
        stops=0,
        cabin_class="economy",
        price_usd=1090.0,
        refundable=True,
        seats_available=11,
    ),
    # JFK -> Paris (CDG)
    FlightCatalogItem(
        flight_id="FL-PAR-201",
        airline="Atlantic Crest",
        flight_number="AC301",
        origin="JFK",
        destination="CDG",
        departure_time="18:40",
        arrival_time="08:05+1",
        duration_minutes=445,
        stops=0,
        cabin_class="economy",
        price_usd=680.0,
        refundable=True,
        seats_available=18,
    ),
    FlightCatalogItem(
        flight_id="FL-PAR-202",
        airline="EuroBridge Air",
        flight_number="EB512",
        origin="JFK",
        destination="CDG",
        departure_time="20:15",
        arrival_time="11:35+1",
        duration_minutes=560,
        stops=1,
        cabin_class="economy",
        price_usd=540.0,
        refundable=False,
        seats_available=12,
    ),
    FlightCatalogItem(
        flight_id="FL-PAR-203",
        airline="Lumiere Air",
        flight_number="LA408",
        origin="JFK",
        destination="CDG",
        departure_time="19:30",
        arrival_time="08:50+1",
        duration_minutes=440,
        stops=0,
        cabin_class="business",
        price_usd=2980.0,
        refundable=True,
        seats_available=5,
    ),
    # SFO -> Paris (CDG)
    FlightCatalogItem(
        flight_id="FL-PAR-204",
        airline="Lumiere Air",
        flight_number="LA412",
        origin="SFO",
        destination="CDG",
        departure_time="15:50",
        arrival_time="11:30+1",
        duration_minutes=640,
        stops=0,
        cabin_class="economy",
        price_usd=820.0,
        refundable=True,
        seats_available=10,
    ),
    # LAX -> London (LHR)
    FlightCatalogItem(
        flight_id="FL-LON-301",
        airline="Royal Meridian",
        flight_number="RM701",
        origin="LAX",
        destination="LHR",
        departure_time="17:20",
        arrival_time="11:55+1",
        duration_minutes=635,
        stops=0,
        cabin_class="economy",
        price_usd=790.0,
        refundable=True,
        seats_available=15,
    ),
    FlightCatalogItem(
        flight_id="FL-LON-302",
        airline="WestCoast Air",
        flight_number="WC804",
        origin="LAX",
        destination="LHR",
        departure_time="19:10",
        arrival_time="13:50+1",
        duration_minutes=640,
        stops=0,
        cabin_class="premium_economy",
        price_usd=1420.0,
        refundable=True,
        seats_available=7,
    ),
    FlightCatalogItem(
        flight_id="FL-LON-303",
        airline="Royal Meridian",
        flight_number="RM709",
        origin="LAX",
        destination="LHR",
        departure_time="16:00",
        arrival_time="10:30+1",
        duration_minutes=630,
        stops=0,
        cabin_class="business",
        price_usd=3850.0,
        refundable=True,
        seats_available=3,
    ),
    # SFO -> London (LHR)
    FlightCatalogItem(
        flight_id="FL-LON-304",
        airline="Royal Meridian",
        flight_number="RM715",
        origin="SFO",
        destination="LHR",
        departure_time="16:45",
        arrival_time="11:05+1",
        duration_minutes=620,
        stops=0,
        cabin_class="economy",
        price_usd=760.0,
        refundable=True,
        seats_available=16,
    ),
    # ORD -> Rome (FCO) & SFO -> Sydney (SYD) & SFO -> JFK
    FlightCatalogItem(
        flight_id="FL-ROM-401",
        airline="Mediterranean Wings",
        flight_number="MW601",
        origin="ORD",
        destination="FCO",
        departure_time="17:00",
        arrival_time="09:20+1",
        duration_minutes=560,
        stops=0,
        cabin_class="economy",
        price_usd=710.0,
        refundable=True,
        seats_available=13,
    ),
    FlightCatalogItem(
        flight_id="FL-SYD-501",
        airline="Southern Cross Air",
        flight_number="SC901",
        origin="SFO",
        destination="SYD",
        departure_time="22:30",
        arrival_time="07:45+2",
        duration_minutes=915,
        stops=0,
        cabin_class="economy",
        price_usd=1180.0,
        refundable=True,
        seats_available=8,
    ),
    FlightCatalogItem(
        flight_id="FL-NYC-601",
        airline="Coastline Jet",
        flight_number="CJ210",
        origin="SFO",
        destination="JFK",
        departure_time="08:00",
        arrival_time="16:30",
        duration_minutes=330,
        stops=0,
        cabin_class="economy",
        price_usd=340.0,
        refundable=True,
        seats_available=22,
    ),
)

HOTEL_CATALOG: tuple[HotelCatalogItem, ...] = (
    # Tokyo (includes budget refundable < $250, non-refundable < $250, and high-value >= $250)
    HotelCatalogItem(
        hotel_id="HT-TYO-201",
        name="Shinjuku Pocket Inn",
        city="Tokyo",
        city_aliases=("tokyo", "tyo", "hnd", "nrt"),
        neighborhood="Shinjuku",
        star_rating=3,
        rating=4.3,
        nightly_rate_usd=145.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 24 hours before check-in.",
        amenities=("wifi", "transit_access", "24h_front_desk"),
    ),
    HotelCatalogItem(
        hotel_id="HT-TYO-202",
        name="Shibuya Express Saver",
        city="Tokyo",
        city_aliases=("tokyo", "tyo", "hnd", "nrt"),
        neighborhood="Shibuya",
        star_rating=3,
        rating=4.1,
        nightly_rate_usd=120.0,
        refundable=False,
        cancellation_policy="Non-refundable promotional rate.",
        amenities=("wifi", "express_checkout"),
    ),
    HotelCatalogItem(
        hotel_id="HT-TYO-203",
        name="Ginza Skyline Grand",
        city="Tokyo",
        city_aliases=("tokyo", "tyo", "hnd", "nrt"),
        neighborhood="Ginza",
        star_rating=5,
        rating=4.8,
        nightly_rate_usd=420.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 48 hours before check-in.",
        amenities=("wifi", "spa", "fitness_center", "concierge", "breakfast_included"),
    ),
    HotelCatalogItem(
        hotel_id="HT-TYO-204",
        name="Marunouchi Imperial Suites",
        city="Tokyo",
        city_aliases=("tokyo", "tyo", "hnd", "nrt"),
        neighborhood="Marunouchi",
        star_rating=5,
        rating=4.9,
        nightly_rate_usd=680.0,
        refundable=False,
        cancellation_policy="Non-refundable luxury suite rate.",
        amenities=("wifi", "spa", "fine_dining", "airport_transfer", "concierge"),
    ),
    # Paris
    HotelCatalogItem(
        hotel_id="HT-PAR-301",
        name="Marais Petit Boutique",
        city="Paris",
        city_aliases=("paris", "par", "cdg", "ory"),
        neighborhood="Le Marais",
        star_rating=3,
        rating=4.4,
        nightly_rate_usd=180.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 24 hours before check-in.",
        amenities=("wifi", "breakfast_cafe", "courtyard"),
    ),
    HotelCatalogItem(
        hotel_id="HT-PAR-302",
        name="Opera Saver Hotel",
        city="Paris",
        city_aliases=("paris", "par", "cdg", "ory"),
        neighborhood="Opera",
        star_rating=3,
        rating=4.0,
        nightly_rate_usd=150.0,
        refundable=False,
        cancellation_policy="Non-refundable advance-purchase rate.",
        amenities=("wifi", "luggage_storage"),
    ),
    HotelCatalogItem(
        hotel_id="HT-PAR-303",
        name="Seine Royale Palace",
        city="Paris",
        city_aliases=("paris", "par", "cdg", "ory"),
        neighborhood="Saint-Germain",
        star_rating=5,
        rating=4.9,
        nightly_rate_usd=490.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 72 hours before check-in.",
        amenities=("wifi", "spa", "michelin_dining", "concierge"),
    ),
    # London
    HotelCatalogItem(
        hotel_id="HT-LON-401",
        name="Bloomsbury Garden Lodge",
        city="London",
        city_aliases=("london", "lon", "lhr", "lgw"),
        neighborhood="Bloomsbury",
        star_rating=3,
        rating=4.3,
        nightly_rate_usd=165.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 24 hours before check-in.",
        amenities=("wifi", "garden_lounge", "breakfast_included"),
    ),
    HotelCatalogItem(
        hotel_id="HT-LON-402",
        name="Canary Wharf Express",
        city="London",
        city_aliases=("london", "lon", "lhr", "lgw"),
        neighborhood="Canary Wharf",
        star_rating=4,
        rating=4.2,
        nightly_rate_usd=190.0,
        refundable=False,
        cancellation_policy="Non-refundable corporate saver rate.",
        amenities=("wifi", "business_center", "fitness_center"),
    ),
    HotelCatalogItem(
        hotel_id="HT-LON-403",
        name="Kensington Crown Hotel",
        city="London",
        city_aliases=("london", "lon", "lhr", "lgw"),
        neighborhood="Kensington",
        star_rating=5,
        rating=4.7,
        nightly_rate_usd=395.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 48 hours before check-in.",
        amenities=("wifi", "spa", "afternoon_tea", "concierge"),
    ),
    # Rome
    HotelCatalogItem(
        hotel_id="HT-ROM-501",
        name="Trastevere Courtyard Inn",
        city="Rome",
        city_aliases=("rome", "rom", "fco"),
        neighborhood="Trastevere",
        star_rating=3,
        rating=4.4,
        nightly_rate_usd=155.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 24 hours before check-in.",
        amenities=("wifi", "rooftop_terrace"),
    ),
    HotelCatalogItem(
        hotel_id="HT-ROM-502",
        name="Via Veneto Grand",
        city="Rome",
        city_aliases=("rome", "rom", "fco"),
        neighborhood="Centro Storico",
        star_rating=5,
        rating=4.8,
        nightly_rate_usd=410.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 48 hours before check-in.",
        amenities=("wifi", "spa", "concierge"),
    ),
    # New York
    HotelCatalogItem(
        hotel_id="HT-NYC-601",
        name="Chelsea Micro Suites",
        city="New York",
        city_aliases=("new york", "nyc", "jfk", "lga", "ewr"),
        neighborhood="Chelsea",
        star_rating=3,
        rating=4.2,
        nightly_rate_usd=195.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 24 hours before check-in.",
        amenities=("wifi", "coffee_bar"),
    ),
    HotelCatalogItem(
        hotel_id="HT-NYC-602",
        name="Midtown Skyline Tower",
        city="New York",
        city_aliases=("new york", "nyc", "jfk", "lga", "ewr"),
        neighborhood="Midtown",
        star_rating=5,
        rating=4.7,
        nightly_rate_usd=460.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 48 hours before check-in.",
        amenities=("wifi", "fitness_center", "concierge"),
    ),
    # Sydney
    HotelCatalogItem(
        hotel_id="HT-SYD-701",
        name="Surry Hills Boutique Stay",
        city="Sydney",
        city_aliases=("sydney", "syd"),
        neighborhood="Surry Hills",
        star_rating=4,
        rating=4.5,
        nightly_rate_usd=175.0,
        refundable=True,
        cancellation_policy="Free cancellation up to 24 hours before check-in.",
        amenities=("wifi", "cafe", "transit_access"),
    ),
)

TRAVEL_ADVISORY_CATALOG: tuple[TravelAdvisoryItem, ...] = (
    TravelAdvisoryItem(
        destination="Tokyo, Japan",
        country_code="JP",
        aliases=("tokyo", "japan", "jp", "jpn", "tyo", "hnd", "nrt"),
        advisory_level=1,
        advisory_label="Level 1: Exercise Normal Precautions",
        is_restricted=False,
        visa_requirements=(
            "Visa-free short stays up to 90 days for many passport holders; "
            "complete Visit Japan Web customs pre-registration before arrival."
        ),
        health_notices=("Routine vaccinations up to date; tap water is safe to drink.",),
        precautions=(
            "Carry transit IC card or mobile pass for rail lines.",
            "Monitor seasonal typhoon updates between July and October.",
        ),
        last_updated="2026-01-15",
    ),
    TravelAdvisoryItem(
        destination="Paris, France",
        country_code="FR",
        aliases=("paris", "france", "fr", "fra", "par", "cdg", "ory"),
        advisory_level=2,
        advisory_label="Level 2: Exercise Increased Caution",
        is_restricted=False,
        visa_requirements=(
            "Schengen short-stay rules apply (up to 90 days in any 180-day period); "
            "verify ETIAS pre-travel authorization requirements."
        ),
        health_notices=("Routine vaccinations recommended; public pharmacies widely available.",),
        precautions=(
            "Stay alert for pickpocketing near major transit hubs and landmarks.",
            "Check local transit notices for occasional scheduled rail strikes.",
        ),
        last_updated="2026-01-15",
    ),
    TravelAdvisoryItem(
        destination="London, United Kingdom",
        country_code="GB",
        aliases=("london", "united kingdom", "uk", "gb", "gbr", "lon", "lhr", "lgw"),
        advisory_level=2,
        advisory_label="Level 2: Exercise Increased Caution",
        is_restricted=False,
        visa_requirements=(
            "UK Electronic Travel Authorisation (ETA) required for eligible visa-exempt visitors."
        ),
        health_notices=("Routine vaccinations recommended; emergency number is 999.",),
        precautions=(
            "Use contactless payment cards for Underground and bus fares.",
            "Keep belongings secure in crowded shopping districts.",
        ),
        last_updated="2026-01-15",
    ),
    TravelAdvisoryItem(
        destination="Rome, Italy",
        country_code="IT",
        aliases=("rome", "italy", "it", "ita", "rom", "fco"),
        advisory_level=1,
        advisory_label="Level 1: Exercise Normal Precautions",
        is_restricted=False,
        visa_requirements="Schengen Area entry rules apply for short tourism or business visits.",
        health_notices=("Stay hydrated during peak summer months.",),
        precautions=("Validate regional train tickets prior to boarding.",),
        last_updated="2026-01-15",
    ),
    TravelAdvisoryItem(
        destination="New York, United States",
        country_code="US",
        aliases=("new york", "united states", "us", "usa", "nyc", "jfk", "sfo", "lax", "ord"),
        advisory_level=1,
        advisory_label="Level 1: Exercise Normal Precautions",
        is_restricted=False,
        visa_requirements=(
            "Domestic travelers require REAL ID-compliant identification; "
            "international visitors require ESTA or a valid US visa."
        ),
        health_notices=(
            "Standard travel health insurance recommended for international visitors.",
        ),
        precautions=("Allow extra airport transfer time during peak weekday commute hours.",),
        last_updated="2026-01-15",
    ),
    TravelAdvisoryItem(
        destination="Sydney, Australia",
        country_code="AU",
        aliases=("sydney", "australia", "au", "aus", "syd"),
        advisory_level=1,
        advisory_label="Level 1: Exercise Normal Precautions",
        is_restricted=False,
        visa_requirements=(
            "Electronic Travel Authority (ETA) or eVisitor visa required before departure."
        ),
        health_notices=("High UV index year-round; use sun protection outdoors.",),
        precautions=("Declare all food and biological items strictly at customs.",),
        last_updated="2026-01-15",
    ),
    TravelAdvisoryItem(
        destination="Pyongyang, North Korea (Restricted)",
        country_code="KP",
        aliases=("kp", "prk", "pyongyang", "north korea", "dprk", "fnj"),
        advisory_level=4,
        advisory_label="Level 4: Do Not Travel (Restricted)",
        is_restricted=True,
        visa_requirements=(
            "Travel is prohibited under compliance policy and international travel restrictions."
        ),
        health_notices=("Emergency medical evacuation services are unavailable.",),
        precautions=(
            "Voyager Concierge compliance policy blocks planning and reservations for "
            "KP/Pyongyang.",
        ),
        last_updated="2026-01-15",
    ),
)

_FLIGHTS_BY_ID: dict[str, FlightCatalogItem] = {
    flight.flight_id: flight for flight in FLIGHT_CATALOG
}
_HOTELS_BY_ID: dict[str, HotelCatalogItem] = {hotel.hotel_id: hotel for hotel in HOTEL_CATALOG}


def _expand_iata_codes(code: str) -> tuple[str, ...]:
    normalized = code.strip().upper()
    return IATA_CITY_GROUPS.get(normalized, (normalized,))


def find_flights(
    *,
    origin: str,
    destination: str,
    cabin_class: CabinClass = "economy",
    max_price_usd: float | None = None,
) -> list[FlightCatalogItem]:
    """Find matching synthetic flights sorted by ascending price and flight_id."""
    origin_codes = set(_expand_iata_codes(origin))
    destination_codes = set(_expand_iata_codes(destination))
    matches = [
        flight
        for flight in FLIGHT_CATALOG
        if flight.origin in origin_codes
        and flight.destination in destination_codes
        and flight.cabin_class == cabin_class
        and (max_price_usd is None or flight.price_usd <= max_price_usd)
    ]
    return sorted(matches, key=lambda item: (item.price_usd, item.flight_id))


def get_flight_by_id(flight_id: str) -> FlightCatalogItem | None:
    """Look up a single synthetic flight by normalized ``FL-*`` identifier."""
    return _FLIGHTS_BY_ID.get(flight_id.strip().upper())


def list_flight_ids() -> list[str]:
    """Return all deterministic synthetic flight identifiers."""
    return [flight.flight_id for flight in FLIGHT_CATALOG]


def list_supported_airports() -> list[str]:
    """Return sorted unique airport and city-group IATA codes in the catalog."""
    codes: set[str] = set(IATA_CITY_GROUPS.keys())
    for flight in FLIGHT_CATALOG:
        codes.add(flight.origin)
        codes.add(flight.destination)
    return sorted(codes)


def find_hotels(
    *,
    city: str,
    max_nightly_rate_usd: float | None = None,
    refundable_only: bool = False,
) -> list[HotelCatalogItem]:
    """Find matching synthetic hotels for ``city`` sorted by nightly rate and hotel_id."""
    normalized_city = city.strip().lower()
    matches = [
        hotel
        for hotel in HOTEL_CATALOG
        if (normalized_city == hotel.city.lower() or normalized_city in hotel.city_aliases)
        and (max_nightly_rate_usd is None or hotel.nightly_rate_usd <= max_nightly_rate_usd)
        and (not refundable_only or hotel.refundable)
    ]
    return sorted(matches, key=lambda item: (item.nightly_rate_usd, item.hotel_id))


def get_hotel_by_id(hotel_id: str) -> HotelCatalogItem | None:
    """Look up a single synthetic hotel by normalized ``HT-*`` identifier."""
    return _HOTELS_BY_ID.get(hotel_id.strip().upper())


def list_hotel_ids() -> list[str]:
    """Return all deterministic synthetic hotel identifiers."""
    return [hotel.hotel_id for hotel in HOTEL_CATALOG]


def list_supported_cities() -> list[str]:
    """Return sorted unique city names available in the hotel catalog."""
    return sorted({hotel.city for hotel in HOTEL_CATALOG})


def _get_restricted_advisory() -> TravelAdvisoryItem | None:
    """Return the compliance-restricted advisory entry from the synthetic catalog."""
    for item in TRAVEL_ADVISORY_CATALOG:
        if item.is_restricted:
            return item
    return None


def get_travel_advisory(destination: str) -> TravelAdvisoryItem | None:
    """Look up a travel advisory by city, country name, ISO code, or IATA code."""
    normalized = destination.strip().lower()
    if not normalized:
        return None
    for item in TRAVEL_ADVISORY_CATALOG:
        if normalized == item.destination.lower() or normalized in item.aliases:
            return item
    if _RESTRICTED_CODE_PATTERN.search(normalized) or _RESTRICTED_PHRASE_PATTERN.search(normalized):
        return _get_restricted_advisory()
    # Match partial tokens such as "Pyongyang, KP" or "Tokyo Japan".
    for item in TRAVEL_ADVISORY_CATALOG:
        for alias in item.aliases:
            if len(alias) >= 4 and alias in normalized:
                return item
    return None


def is_restricted_destination(destination: str) -> bool:
    """Return ``True`` when ``destination`` matches a compliance-restricted jurisdiction."""
    normalized = destination.strip().lower()
    if not normalized:
        return False
    if normalized in RESTRICTED_DESTINATION_ALIASES:
        return True
    if _RESTRICTED_CODE_PATTERN.search(normalized) or _RESTRICTED_PHRASE_PATTERN.search(normalized):
        return True
    advisory = get_travel_advisory(destination)
    return advisory.is_restricted if advisory is not None else False


def list_supported_destinations() -> list[str]:
    """Return human-readable destinations present in the travel advisory catalog."""
    return [item.destination for item in TRAVEL_ADVISORY_CATALOG]


def calculate_trip_budget(
    *,
    flight_price_usd: float,
    hotel_nightly_rate_usd: float,
    nights: int,
    travelers: int = 1,
    daily_incidentals_usd: float = 120.0,
    budget_limit_usd: float = 15000.0,
) -> BudgetBreakdown:
    """Compute a deterministic itemized USD budget breakdown."""
    flight_total = round(flight_price_usd * travelers, 2)
    hotel_total = round(hotel_nightly_rate_usd * nights, 2)
    incidentals_total = round(daily_incidentals_usd * nights * travelers, 2)
    taxes_and_fees = round((flight_total + hotel_total) * TAX_AND_FEE_RATE, 2)
    total_cost = round(flight_total + hotel_total + incidentals_total + taxes_and_fees, 2)
    per_traveler = round(total_cost / travelers, 2)
    within_budget = total_cost <= budget_limit_usd
    remaining = round(budget_limit_usd - total_cost, 2)
    return BudgetBreakdown(
        flight_total_usd=flight_total,
        hotel_total_usd=hotel_total,
        incidentals_total_usd=incidentals_total,
        estimated_taxes_and_fees_usd=taxes_and_fees,
        total_estimated_cost_usd=total_cost,
        per_traveler_cost_usd=per_traveler,
        budget_limit_usd=budget_limit_usd,
        within_budget=within_budget,
        remaining_budget_usd=remaining,
    )


class BookingLedger:
    """Thread-safe in-memory ledger storing confirmed and cancelled travel reservations."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, BookingRecord] = {}
        self._flight_seq = 1001
        self._hotel_seq = 2001

    def create_flight_booking(
        self,
        *,
        flight_id: str,
        traveler_name: str,
        departure_date: str,
        passengers: int,
        seat_preference: str,
        total_price_usd: float,
        refundable: bool,
    ) -> BookingRecord:
        """Persist a new flight reservation and return its immutable :class:`BookingRecord`."""
        with self._lock:
            booking_id = f"BK-FLT-{self._flight_seq}"
            self._flight_seq += 1
            record = BookingRecord(
                booking_id=booking_id,
                reservation_type="flight",
                item_id=flight_id,
                status="CONFIRMED",
                traveler_name=traveler_name,
                total_price_usd=round(total_price_usd, 2),
                refundable=refundable,
                summary=(
                    f"Flight {flight_id} on {departure_date} for {passengers} passenger(s) "
                    f"(seat={seat_preference})"
                ),
            )
            self._records[booking_id] = record
            return record

    def create_hotel_booking(
        self,
        *,
        hotel_id: str,
        hotel_name: str,
        city: str,
        check_in_date: str,
        check_out_date: str,
        nights: int,
        guests: int,
        traveler_name: str,
        total_price_usd: float,
        refundable: bool,
    ) -> BookingRecord:
        """Persist a new hotel reservation and return its immutable :class:`BookingRecord`."""
        with self._lock:
            booking_id = f"BK-HTL-{self._hotel_seq}"
            self._hotel_seq += 1
            record = BookingRecord(
                booking_id=booking_id,
                reservation_type="hotel",
                item_id=hotel_id,
                status="CONFIRMED",
                traveler_name=traveler_name,
                total_price_usd=round(total_price_usd, 2),
                refundable=refundable,
                summary=(
                    f"{hotel_name} ({hotel_id}) in {city}, {check_in_date} to {check_out_date} "
                    f"({nights} night(s), {guests} guest(s))"
                ),
            )
            self._records[booking_id] = record
            return record

    def get_booking(self, booking_id: str) -> BookingRecord | None:
        """Fetch a booking record by normalized ``BK-*`` reference."""
        with self._lock:
            return self._records.get(booking_id.strip().upper())

    def list_bookings(self) -> list[BookingRecord]:
        """Return a snapshot list of all bookings in insertion order."""
        with self._lock:
            return list(self._records.values())

    def cancel_booking(self, booking_id: str, *, reason: str) -> BookingRecord:
        """Cancel an existing confirmed booking and compute its refund amount."""
        normalized_id = booking_id.strip().upper()
        with self._lock:
            existing = self._records.get(normalized_id)
            if existing is None:
                raise BookingNotFoundError(f"Reservation '{normalized_id}' was not found.")
            if existing.status == "CANCELLED":
                raise BookingAlreadyCancelledError(
                    f"Reservation '{normalized_id}' is already cancelled."
                )
            refund_amount = existing.total_price_usd if existing.refundable else 0.0
            updated = replace(
                existing,
                status="CANCELLED",
                refund_amount_usd=round(refund_amount, 2),
                cancellation_reason=reason,
            )
            self._records[normalized_id] = updated
            return updated

    def reset(self) -> None:
        """Clear all stored reservations and reset deterministic sequence counters."""
        with self._lock:
            self._records.clear()
            self._flight_seq = 1001
            self._hotel_seq = 2001


_GLOBAL_BOOKING_LEDGER = BookingLedger()


def get_booking_ledger() -> BookingLedger:
    """Return the process-wide thread-safe synthetic :class:`BookingLedger`."""
    return _GLOBAL_BOOKING_LEDGER


def reset_booking_ledger() -> None:
    """Reset the process-wide booking ledger (used by tests and ``adk eval``)."""
    _GLOBAL_BOOKING_LEDGER.reset()
