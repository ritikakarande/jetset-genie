"""Jetset Genie: can I leave the airport during this layover?

A language model reads messy input and writes the reply. Plain Python makes the
decision in between, so the time math is the same on every run and can be tested.

    text or itinerary image -> LayoverFacts -> assess() -> Assessment -> reply
            (model)                          (Python)                   (model)

Run `python jetset_genie.py --help` for the commands.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional

import requests
from pydantic import BaseModel, Field, ValidationError, field_validator

# ---------------------------------------------------------------------------
# Facts: what the reader has to produce
# ---------------------------------------------------------------------------


class LayoverFacts(BaseModel):
    """Everything needed to decide whether leaving the airport is possible.

    Anything not stated stays None. The engine treats "unknown" and "no" differently:
    assuming a traveler has no checked bag is how you strand them at baggage reclaim.
    """

    airport: Optional[str] = Field(None, description="Layover airport, IATA code or name, e.g. DOH or Heathrow.")
    arrival_local: Optional[str] = Field(
        None, description="Landing time at the layover airport, 'YYYY-MM-DD HH:MM', or 'HH:MM' if no date is given.")
    departure_local: Optional[str] = Field(
        None, description="Onward departure from the layover airport, same format as arrival_local.")
    stated_duration_hours: Optional[float] = Field(
        None, description="Layover length in hours, only if they state a length. 45 minutes is 0.75.")

    passport_nationality: Optional[str] = Field(
        None, description="Passport nationality, only if stated. Never infer it from the route or language.")
    entry_allowed: Optional[bool] = Field(
        None, description="True if they say they have a visa, are visa free or are a citizen. "
                          "False if they say they have no visa or cannot enter. Null if not mentioned.")
    has_checked_bags: Optional[bool] = Field(
        None, description="True if they have checked baggage, false if hand luggage only.")
    bags_tagged_through: Optional[bool] = Field(
        None, description="True if bags go to the final destination without being collected.")
    same_ticket: Optional[bool] = Field(None, description="True if both flights are on one booking.")
    willing_to_reclear_security: Optional[bool] = Field(
        None, description="True if they are fine going through security again, false if they refuse. "
                          "Null if not mentioned.")
    gate_buffer_minutes: Optional[int] = Field(
        None, description="Minutes before departure they insist on being back at the gate.")
    accessibility_needs: Optional[str] = Field(
        None, description="Anything affecting how fast they can move, e.g. uses a wheelchair.")

    interests: list[str] = Field(default_factory=list, description="What they want from the time.")
    energy_level: Optional[str] = Field(None, description="e.g. 'exhausted after a red-eye'.")
    dealbreakers: list[str] = Field(default_factory=list, description="Things they refuse, in their own words.")

    @field_validator("interests", "dealbreakers", mode="before")
    @classmethod
    def _null_to_empty(cls, value: Any) -> Any:
        return value or []  # small models send null instead of []


class Flight(BaseModel):
    from_airport: Optional[str] = Field(None, description="where this flight takes off")
    departs: Optional[str] = Field(None, description="its Depart time, 'YYYY-MM-DD HH:MM'")
    to_airport: Optional[str] = Field(None, description="where this flight lands")
    arrives: Optional[str] = Field(None, description="its Arrive time, 'YYYY-MM-DD HH:MM'")


class Itinerary(BaseModel):
    """What the vision model copies off a screenshot. Python works out the layover."""

    flights: list[Flight] = Field(description="every flight shown, in order")
    has_checked_bags: Optional[bool] = Field(None, description="true if checked baggage is shown, else null")
    bags_tagged_through: Optional[bool] = Field(None, description="true if it says tagged through, else null")

    def to_facts(self) -> LayoverFacts:
        """The layover is the longest gap between one flight landing and the next taking off."""
        best, best_gap = None, None
        for first, second in zip(self.flights, self.flights[1:], strict=False):
            facts = LayoverFacts(airport=first.to_airport, arrival_local=first.arrives,
                                 departure_local=second.departs, has_checked_bags=self.has_checked_bags,
                                 bags_tagged_through=self.bags_tagged_through)
            gap = layover_window(facts)[2]
            if best is None or (gap or 0) > (best_gap or 0):
                best, best_gap = facts, gap
        if best is None:
            raise ModelError("I could not find two flights in that image.")
        return best


# ---------------------------------------------------------------------------
# Airport reference data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Airport:
    """Typical minutes for each step. Conservative estimates, not live data."""

    code: str
    city: str
    to_city: int         # one way to the main sightseeing area
    immigration_in: int
    immigration_out: int
    security: int
    gate_buffer: int     # minimum time to be back before departure
    names: tuple[str, ...] = ()  # words that identify this airport on their own
    city_is_enough: bool = True  # False where the city has several major airports
    note: str = ""


AIRPORTS = {a.code: a for a in [
    Airport("AMS", "Amsterdam", 25, 30, 25, 20, 60, ("schiphol",)),
    Airport("CDG", "Paris", 50, 40, 30, 30, 90, ("gaulle", "roissy"), False),
    Airport("DOH", "Doha", 35, 30, 25, 20, 60, ("hamad",),
            note="Comfortable for a long wait, with quiet rooms, a pool and a gym in the transit area."),
    Airport("DXB", "Dubai", 40, 35, 30, 25, 75),
    Airport("FRA", "Frankfurt", 20, 35, 30, 25, 75),
    Airport("HKG", "Hong Kong", 40, 30, 25, 20, 60, ("lantau",)),
    Airport("HND", "Tokyo", 35, 35, 30, 25, 75, ("haneda",), False),
    Airport("ICN", "Seoul", 60, 35, 30, 20, 70, ("incheon",), False),
    Airport("IST", "Istanbul", 75, 40, 30, 25, 75,
            note="Very large. Walking between gates can take 20 minutes."),
    Airport("JFK", "New York", 60, 60, 40, 35, 120, ("kennedy",), False),
    Airport("LHR", "London", 45, 45, 35, 30, 90, ("heathrow",), False,
            note="Changing terminals can need a bus. Allow about 45 extra minutes if the flights "
                 "use different terminals."),
    Airport("NRT", "Tokyo", 65, 40, 30, 25, 75, ("narita",), False,
            note="Showers and rest areas in the terminal. Trains to the city stop late at night."),
    Airport("SIN", "Singapore", 35, 25, 20, 15, 60, ("changi",),
            note="Built for layovers, with gardens, a cinema and a pool airside. "
                 "Staying in is a good option here."),
]}

# Used when the airport is not in the table. Pessimistic on purpose.
UNKNOWN_AIRPORT = Airport("", "the city", 60, 45, 35, 30, 90)


def find_airport(text: Optional[str]) -> Optional[Airport]:
    """Match a code or name. Returns None rather than guessing between two airports."""
    if not text:
        return None
    if text.strip().upper() in AIRPORTS:
        return AIRPORTS[text.strip().upper()]

    in_parens = re.search(r"\(([A-Za-z]{3})\)", text)  # "Istanbul (IST)", "London Gatwick (LGW)"
    if in_parens:
        return AIRPORTS.get(in_parens.group(1).upper())

    words = re.findall(r"[a-z]+", text.lower())
    for airport in AIRPORTS.values():
        if any(name in words for name in airport.names):
            return airport
    # A bare city name only counts if nothing else is in there: "Istanbul Sabiha Gokcen" is not IST.
    rest = " ".join(w for w in words if w not in ("airport", "international", "intl"))
    for airport in AIRPORTS.values():
        if airport.city_is_enough and rest in (airport.city.lower(), f"{airport.city} {airport.code}".lower()):
            return airport
    return None


# ---------------------------------------------------------------------------
# Decision engine: no model, no network
# ---------------------------------------------------------------------------

DEPLANE_MINUTES = 20
BAG_RECLAIM_MINUTES = 30
ACCESSIBILITY_MINUTES = 30
MIN_WORTHWHILE_MINUTES = 90   # less than this outside is not worth the risk
COMFORTABLE_MINUTES = 180
CONFLICT_MINUTES = 30         # stated length and flight times may differ by this much

# How much worse each step gets on a bad day. Queues vary more than train rides do.
BAD_DAY = {"deplane": 1.8, "bags": 1.5, "immigration_in": 2.0, "travel": 1.6,
           "immigration_out": 1.8, "security": 2.0, "accessibility": 1.5}

LEAVE, TIGHT, STAY, NEED_INFO = "LEAVE", "TIGHT", "STAY", "NEED_INFO"


@dataclass
class Step:
    label: str
    typical: int
    bad_day: int
    side: str  # "out" before reaching the city, "back" after leaving it


@dataclass
class Assessment:
    decision: str
    headline: str
    gap_minutes: Optional[int] = None
    usable_typical: Optional[int] = None
    usable_bad_day: Optional[int] = None
    steps: list[Step] = field(default_factory=list)
    timeline: dict[str, str] = field(default_factory=dict)
    blockers: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    cautions: list[str] = field(default_factory=list)
    airport_note: str = ""

    def explain(self) -> str:
        lines = [f"{self.decision}: {self.headline}"]
        if self.steps:
            lines += ["", f"{'':<34}{'typical':>9}{'bad day':>9}",
                      f"{'layover':<34}{fmt_minutes(self.gap_minutes):>9}{fmt_minutes(self.gap_minutes):>9}"]
            lines += [f"{'  ' + s.label:<34}{-s.typical:>9}{-s.bad_day:>9}" for s in self.steps]
            lines.append(f"{'left for the city':<34}{fmt_minutes(self.usable_typical):>9}"
                         f"{fmt_minutes(self.usable_bad_day):>9}")
        if self.timeline:
            lines += ["", "Timeline:"] + [f"  {when:<17} {what}" for what, when in self.timeline.items()]
        for title, items in [("Ruled out because", self.blockers), ("Still need to know", self.questions),
                             ("Watch out", self.cautions)]:
            if items:
                lines += ["", f"{title}:"] + [f"  - {item}" for item in items]
        if self.airport_note:
            lines += ["", f"About this airport: {self.airport_note}"]
        return "\n".join(lines)


def fmt_minutes(minutes: Optional[int]) -> str:
    if minutes is None:
        return "unknown"
    hours, rest = divmod(abs(minutes), 60)
    return f"{'-' if minutes < 0 else ''}{hours}h {rest:02d}m"


def _parse_time(value: Optional[str]) -> tuple[Optional[datetime], bool]:
    """Return (time, has_date)."""
    text = (value or "").strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%d %b %Y %H:%M", "%d-%b-%Y %H:%M"):
        try:
            return datetime.strptime(text, fmt), True
        except ValueError:
            pass
    try:
        clock = datetime.strptime(text, "%H:%M")
        return datetime(2000, 1, 1, clock.hour, clock.minute), False
    except ValueError:
        return None, False


def layover_window(facts: LayoverFacts) -> tuple[Optional[datetime], Optional[datetime], Optional[int]]:
    """Return (arrive, depart, gap in minutes). Times without dates mean the next such time.

    If the stated length is clearly shorter than the flight times suggest, the stated length wins
    and the clock times are dropped. Being wrong in that direction does not miss a flight.
    """
    stated = None if facts.stated_duration_hours is None else round(facts.stated_duration_hours * 60)
    arrive, arrive_dated = _parse_time(facts.arrival_local)
    depart, depart_dated = _parse_time(facts.departure_local)
    if arrive and depart:
        if arrive_dated and not depart_dated:
            depart = datetime.combine(arrive.date(), depart.time())
        elif depart_dated and not arrive_dated:
            arrive = datetime.combine(depart.date(), arrive.time())
            if arrive >= depart:
                arrive -= timedelta(days=1)
        if not depart_dated and depart <= arrive:
            depart += timedelta(days=1)
        gap = int((depart - arrive).total_seconds() // 60)
        if stated is None or gap - stated <= CONFLICT_MINUTES:
            return arrive, depart, gap
    return None, None, stated


def _steps(facts: LayoverFacts, airport: Airport) -> list[Step]:
    def step(label: str, minutes: int, kind: str, side: str) -> Step:
        return Step(label, minutes, round(minutes * BAD_DAY[kind]), side)

    steps = [step("getting off the plane", DEPLANE_MINUTES, "deplane", "out"),
             step("immigration in", airport.immigration_in, "immigration_in", "out")]
    if facts.has_checked_bags and facts.bags_tagged_through is not True:
        steps.append(step("collecting checked bags", BAG_RECLAIM_MINUTES, "bags", "out"))
    steps += [step(f"travel to {airport.city}", airport.to_city, "travel", "out"),
              step("travel back", airport.to_city, "travel", "back")]
    if facts.accessibility_needs:
        steps.append(step("extra time for access needs", ACCESSIBILITY_MINUTES, "accessibility", "back"))
    steps += [step("immigration out", airport.immigration_out, "immigration_out", "back"),
              step("security again", airport.security, "security", "back")]
    # The buffer is a choice, not a queue, so it has no bad day. The traveler's own number
    # wins whenever it is stricter than the airport minimum.
    buffer = max(facts.gate_buffer_minutes or 0, airport.gate_buffer)
    steps.append(Step("back before departure", buffer, buffer, "back"))
    return steps


def _timeline(arrive: datetime, depart: datetime, steps: list[Step]) -> dict[str, str]:
    def clock(t: datetime) -> str:
        days = (t.date() - arrive.date()).days
        return t.strftime("%H:%M") + (" (next day)" if days == 1 else f" (+{days} days)" if days else "")

    out = sum(s.typical for s in steps if s.side == "out")
    back = sum(s.typical for s in steps if s.side == "back")
    back_bad = sum(s.bad_day for s in steps if s.side == "back")
    return {
        "land": clock(arrive),
        "reach the city": clock(arrive + timedelta(minutes=out)),
        "head back to be safe": clock(depart - timedelta(minutes=back_bad)),
        "last moment to head back": clock(depart - timedelta(minutes=back)),
        "onward flight": clock(depart),
    }


def _blockers(facts: LayoverFacts) -> list[str]:
    found = []
    if facts.entry_allowed is False:
        found.append("You said you cannot enter the country here, so leaving is not legal.")
    if facts.willing_to_reclear_security is False:
        found.append("You do not want to go through security again, and leaving requires it.")
    if facts.has_checked_bags and facts.bags_tagged_through is False:
        found.append("Your checked bags are not tagged through, so you would have them with you in the city. "
                     "You will need to collect and re-check them, so ask the airline how.")
    return found


def _questions(facts: LayoverFacts) -> list[str]:
    found = []
    if facts.entry_allowed is None:
        if facts.passport_nationality:
            found.append(f"Can you enter this country? (passport: {facts.passport_nationality}. "
                         "Check the official visa rules.)")
        else:
            found.append("What passport do you hold, and can you enter this country with it?")
    if facts.has_checked_bags is None:
        found.append("Do you have checked bags, and are they tagged through to your final destination?")
    elif facts.has_checked_bags and facts.bags_tagged_through is None:
        found.append("Are your checked bags tagged through to your final destination?")
    if facts.willing_to_reclear_security is None:
        found.append("Are you fine going through security again?")
    return found


def _cautions(facts: LayoverFacts, known_airport: bool, arrive: Optional[datetime],
              depart: Optional[datetime], gap: int) -> list[str]:
    found = []
    if not known_airport:
        found.append("This airport is not in the reference table (or the name fits several), "
                     "so pessimistic default times were used.")
    if facts.same_ticket is False:
        found.append("Separate tickets: bags usually need collecting and re-checking, and a missed "
                     "connection is on you.")
    if arrive and depart:
        if arrive.hour >= 20 or arrive.hour < 6 or depart.hour < 7:
            found.append("Part of this layover is overnight. Much of the city may be closed and "
                         "transport may not run.")
    stated = facts.stated_duration_hours
    if stated is not None and facts.arrival_local and facts.departure_local and (
            not arrive or stated * 60 - gap > CONFLICT_MINUTES):
        found.append(f"The {stated:g} hours you mentioned does not match the flight times. The shorter one "
                     "was used, so check both.")
    if re.search(r"exhaust|tired|red.?eye|jet.?lag", facts.energy_level or "", re.IGNORECASE):
        found.append("You sound tired, so the city may not be worth it even if the clock allows.")
    return found


def assess(facts: LayoverFacts) -> Assessment:
    """Decide whether leaving the airport is possible.

    Order matters: hard blockers end it, then the clock, then missing facts. A question is
    only asked when the answer could change the outcome.
    """
    arrive, depart, gap = layover_window(facts)
    if gap is None:
        return Assessment(NEED_INFO, "I need the length of the layover first.",
                          questions=["When do you land and when does the next flight leave?"])
    if gap <= 0:
        return Assessment(NEED_INFO, "Those times do not work: the next flight leaves before you land.",
                          questions=["Can you check the arrival and departure times?"])

    match = find_airport(facts.airport)
    airport = match or UNKNOWN_AIRPORT
    steps = _steps(facts, airport)
    typical = gap - sum(s.typical for s in steps)
    bad_day = gap - sum(s.bad_day for s in steps)
    result = Assessment(STAY, "", gap, typical, bad_day, steps,
                        blockers=_blockers(facts),
                        cautions=_cautions(facts, match is not None, arrive, depart, gap),
                        airport_note=airport.note)

    if result.blockers:
        result.headline = "Stay at the airport. Something you told me rules out leaving."
        return result
    if typical < MIN_WORTHWHILE_MINUTES:
        result.headline = ("There is not enough time to leave the airport." if typical <= 0 else
                           f"Only {fmt_minutes(typical)} in the city, which is not worth the risk.")
        return result

    if arrive and depart:
        result.timeline = _timeline(arrive, depart, steps)
    result.questions = _questions(facts)
    if not facts.airport:
        result.questions.insert(0, "Which airport is the layover at?")
    if result.questions:
        result.decision = NEED_INFO
        result.headline = f"The clock allows about {fmt_minutes(typical)} in {airport.city}, but I need to know more."
    elif typical >= COMFORTABLE_MINUTES and bad_day >= MIN_WORTHWHILE_MINUTES:
        result.decision = LEAVE
        result.headline = f"Yes, you have about {fmt_minutes(typical)} in {airport.city}."
    else:
        result.decision = TIGHT
        result.headline = (f"Possible but tight: about {fmt_minutes(typical)} in {airport.city}, "
                           + (f"or {fmt_minutes(bad_day)} on a bad day." if bad_day > 0 else
                              "and none at all on a bad day."))
    return result


# ---------------------------------------------------------------------------
# Models: anything that speaks the OpenAI chat format
# ---------------------------------------------------------------------------

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if "://" not in OLLAMA_HOST:
    OLLAMA_HOST = f"http://{OLLAMA_HOST}"

PREFERRED_LOCAL = ("qwen", "llama3", "mistral", "gemma", "phi")
VISION_HINTS = ("vision", "vl", "llava", "gemma3", "minicpm-v")


class ModelError(RuntimeError):
    """No model could answer."""


@dataclass
class Provider:
    name: str
    base_url: str
    model: str
    api_key: str = "not-needed"
    vision: bool = False


def find_providers() -> list[Provider]:
    """Every backend available right now. Local first, hosted only if a key is set."""
    try:
        reply = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        installed = [m["name"] for m in reply.json().get("models", [])]
    except (requests.RequestException, ValueError):
        installed = []

    def rank(model: str) -> int:
        if model == os.environ.get("JETSET_OLLAMA_MODEL"):
            return -1
        return next((i for i, p in enumerate(PREFERRED_LOCAL) if model.startswith(p)), len(PREFERRED_LOCAL))

    chat_models = [m for m in installed if "embed" not in m]
    found = [Provider(f"ollama:{m}", f"{OLLAMA_HOST}/v1", m, vision=any(h in m for h in VISION_HINTS))
             for m in sorted(chat_models, key=rank)]
    if os.environ.get("GROQ_API_KEY"):
        found.append(Provider("groq", "https://api.groq.com/openai/v1",
                              os.environ.get("JETSET_GROQ_MODEL", "openai/gpt-oss-120b"),
                              os.environ["GROQ_API_KEY"]))
    if os.environ.get("GEMINI_API_KEY"):
        found.append(Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
                              os.environ.get("JETSET_GEMINI_MODEL", "gemini-flash-latest"),
                              os.environ["GEMINI_API_KEY"], vision=True))
    return found


def complete(providers: list[Provider], messages: list[dict], *, json_mode: bool = False,
             tools: Optional[list[dict]] = None) -> dict:
    """Return the reply message from the first provider that works."""
    if not providers:
        raise ModelError("No model available. Start Ollama and pull a model, or set GROQ_API_KEY or "
                         "GEMINI_API_KEY. The `check` command works without a model.")
    errors = []
    for provider in providers:
        body: dict[str, Any] = {"model": provider.model, "messages": messages, "temperature": 0}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = tools
        try:
            reply = requests.post(f"{provider.base_url}/chat/completions", json=body, timeout=180,
                                  headers={"Authorization": f"Bearer {provider.api_key}"})
            if reply.status_code >= 400:
                raise ModelError(f"HTTP {reply.status_code}: {reply.text[:200]}")
            return reply.json()["choices"][0]["message"]
        except (requests.RequestException, ModelError, ValueError, LookupError) as error:
            errors.append(f"{provider.name}: {error}")
    raise ModelError("Every model failed.\n  " + "\n  ".join(errors))


# ---------------------------------------------------------------------------
# Reading and explaining
# ---------------------------------------------------------------------------

READER_PROMPT = """You extract facts about an airport layover from a traveler's message or itinerary.

Return ONLY a JSON object with these keys:
{fields}

Rules:
- If something is not stated, use null. Never guess it.
- Never infer nationality, visa status or baggage from the route, the airline or the language.
- Copy flight times as stated. Do not work out the layover length from them.
- Use the 24 hour clock."""

IMAGE_PROMPT = """Copy the flights from this itinerary into a JSON object like this, and return only that:
{example}

Copy each time from the line of the flight it belongs to. Use null for anything you cannot read."""

WRITER_PROMPT = """You are Jetset Genie, a friendly layover concierge. A rules engine has already decided
whether this traveler can leave the airport. Explain that decision to them in under 150 words.

- Never contradict the decision and never do your own arithmetic. Only use numbers you are given.
- LEAVE or TIGHT: say when to head back, then suggest the kind of thing that fits the time and
  their interests.
- STAY: say why, then suggest how to spend the time inside the terminal. Do not suggest leaving.
- NEED_INFO: ask the listed questions. Do not say yes or no yet.
- Respect dealbreakers and access needs.
- Do not name specific attractions, terminals, train lines, opening hours or visa rules you were not given."""


def _extract(schema: type[BaseModel], messages: list[dict], providers: list[Provider]) -> Any:
    """Ask for JSON, and give the model one chance to repair an invalid answer."""
    for attempt in range(2):
        raw = complete(providers, messages, json_mode=True).get("content") or ""
        try:
            return schema.model_validate_json(raw[raw.find("{"):raw.rfind("}") + 1])
        except ValidationError as error:
            if attempt == 1:
                raise ModelError(f"The model could not produce valid facts: {error}") from error
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That was not valid: {error}\nReturn only the corrected JSON."}]


CLOCK_TIME = re.compile(r"\d{1,2}[:.h]\d{2}|\d\s*[ap]\.?m\b|\b\d{4}\b|noon|midday|midnight|o'?clock", re.IGNORECASE)


def read_text(text: str, providers: list[Provider]) -> LayoverFacts:
    """Read a message. Small models sometimes make up flight times, so if the message has no
    clock time in it, any times that come back are thrown away."""
    fields = {name: f.description for name, f in LayoverFacts.model_fields.items()}
    facts = _extract(LayoverFacts, [
        {"role": "system", "content": READER_PROMPT.format(fields=json.dumps(fields, indent=1))},
        {"role": "user", "content": text}], providers)
    if not CLOCK_TIME.search(text):
        facts.arrival_local = facts.departure_local = None
    return facts


def read_image(path: str, note: str, providers: list[Provider]) -> LayoverFacts:
    """Read an itinerary or boarding pass screenshot. Needs a vision model."""
    from PIL import Image

    can_see = [p for p in providers if p.vision]
    if not can_see:
        raise ModelError("Reading an image needs a vision model, for example `ollama pull gemma3:4b`.")
    image = Image.open(path).convert("RGB")
    image.thumbnail((1280, 1280))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    example = {"flights": [{name: f.description for name, f in Flight.model_fields.items()}],
               **{name: Itinerary.model_fields[name].description
                  for name in ("has_checked_bags", "bags_tagged_through")}}
    facts = _extract(Itinerary, [{"role": "user", "content": [
        {"type": "text", "text": IMAGE_PROMPT.format(example=json.dumps(example, indent=1))},
        {"type": "image_url", "image_url": {"url": url}}]}], can_see).to_facts()
    return merge(facts, read_text(note, providers)) if note else facts


def merge(facts: LayoverFacts, update: LayoverFacts) -> LayoverFacts:
    """Add newly stated facts. Anything the update does not mention is kept."""
    return facts.model_copy(update={k: v for k, v in update.model_dump().items() if v not in (None, [])})


def write_reply(facts: LayoverFacts, result: Assessment, providers: list[Provider]) -> str:
    wanted = facts.model_dump_json(include={"interests", "energy_level", "dealbreakers", "accessibility_needs"})
    programs = transit_programs(facts.airport, result.gap_minutes) if facts.airport and result.gap_minutes else ""
    message = complete(providers, [
        {"role": "system", "content": WRITER_PROMPT},
        {"role": "user", "content": f"Decision:\n{result.explain()}\n\nTraveler: {wanted}\n\n{programs}"},
    ])
    return (message.get("content") or "").strip()


# ---------------------------------------------------------------------------
# Tools: shared by the chat agent and the MCP server
# ---------------------------------------------------------------------------

# (name, shortest layover in hours, longest, details). Last checked December 2026.
TRANSIT_PROGRAMS: dict[str, list[tuple[str, float, float, str]]] = {
    "DOH": [("Discover Qatar transit tours", 4, 24,
             "Paid guided tours of Doha for Qatar Airways transit passengers. Minimum time varies by tour.")],
    "DXB": [("Dubai Connect", 6, 26,
             "Free hotel on some Emirates connections, if no shorter connection was available. Book ahead.")],
    "ICN": [("Incheon transit tour", 4, 24, "Free guided tours for international transit passengers.")],
    "IST": [("Touristanbul", 6, 24, "Free guided city tour for Turkish Airlines international transit passengers."),
            ("Stopover in Istanbul", 20, 168,
             "Free hotel night on some Turkish Airlines round trips. Depends on fare class and country.")],
    "SIN": [("Free Singapore Tour", 5.5, 24, "Free guided tour for Changi transit passengers, at set times.")],
}


def assess_layover(**facts: Any) -> str:
    """Decide whether the traveler can leave the airport, with the full time breakdown."""
    return assess(LayoverFacts(**facts)).explain()


def transit_programs(airport: str, layover_minutes: Optional[int] = None) -> str:
    """List tours and hotels that a hub airport or its airline offers to transit passengers."""
    match = find_airport(airport)
    programs = TRANSIT_PROGRAMS.get(match.code, []) if match else []
    if not programs:
        return f"No transit program on file for {airport}. There may still be one, so ask the airline."
    lines = []
    for name, shortest, longest, details in programs:
        fits = layover_minutes is None or shortest * 60 <= layover_minutes <= longest * 60
        lines.append(f"- {name}: {details} Layover of {shortest:g} to {longest:g} hours."
                     + ("" if fits else " Does not fit this layover."))
    return "Transit programs:\n" + "\n".join(lines) + "\nTerms and entry rules change. Confirm before relying on one."


def search_disruptions(airport: str) -> str:
    """Search the web for recent strikes, closures or delays at an airport."""
    try:
        from ddgs import DDGS
    except ImportError:
        return "Search is not installed (pip install ddgs). Treat current conditions as unknown."
    match = find_airport(airport)
    name = f"{match.city} {match.names[0] if match.names else ''} {match.code}" if match else airport
    try:
        hits = list(DDGS().text(f"{name} airport strike delays closure", timelimit="w", max_results=5))
    except Exception as error:  # ddgs raises many types, and "no results" is one of them
        return f"Search returned nothing ({type(error).__name__}). Treat current conditions as unknown."
    if not hits:
        return "Nothing found. That is not the same as all clear, so check the airport's own updates."
    return "Unverified web results from the past week:\n" + "\n".join(
        f"- {h.get('title', '')}: {h.get('body', '')[:160]} ({h.get('href', '')})" for h in hits)


TOOLS: dict[str, Callable[..., str]] = {
    "assess_layover": assess_layover,
    "transit_programs": transit_programs,
    "search_disruptions": search_disruptions,
}


def _facts_parameters() -> dict:
    """LayoverFacts as a flat JSON schema. Small models handle this better than nested anyOf."""
    properties = {}
    for name, spec in LayoverFacts.model_json_schema()["properties"].items():
        kind = next((o for o in spec.get("anyOf", [spec]) if o.get("type") != "null"), spec)
        properties[name] = {k: v for k, v in kind.items() if k in ("type", "items")}
        properties[name]["description"] = spec["description"]
    return {"type": "object", "properties": properties}


def tool_specs() -> list[dict]:
    airport = {"type": "string", "description": "IATA code or name"}
    parameters = {
        "assess_layover": _facts_parameters(),
        "transit_programs": {"type": "object", "required": ["airport"], "properties": {
            "airport": airport, "layover_minutes": {
                "type": "integer",
                "description": "The whole layover, landing to next departure. Not the usable time."}}},
        "search_disruptions": {"type": "object", "required": ["airport"], "properties": {"airport": airport}},
    }
    return [{"type": "function", "function": {"name": n, "description": f.__doc__, "parameters": parameters[n]}}
            for n, f in TOOLS.items()]


def run_tool(name: str, arguments: Any) -> str:
    """Run one tool and never raise. The model is told not to fill in for a failed tool."""
    if name not in TOOLS:
        return f"No such tool: {name}. Available: {', '.join(TOOLS)}."
    try:
        args = json.loads(arguments or "{}") if isinstance(arguments, str) else dict(arguments or {})
        return TOOLS[name](**args)
    except (TypeError, ValueError) as error:  # bad JSON, wrong arguments, failed validation
        return f"Tool {name} rejected those arguments: {error}"
    except Exception as error:
        return f"Tool {name} failed ({type(error).__name__}). Say it is unavailable. Do not guess its answer."


AGENT_PROMPT = """You are Jetset Genie, a layover concierge for trips that are already booked.

Tools:
- assess_layover decides whether they can leave the airport. Always use it for that question and for
  any time math. Pass only facts the traveler stated. Leave the rest out.
- transit_programs lists tours and hotels for transit passengers.
- search_disruptions finds current strikes and delays.

Rules:
- Never contradict a tool, never do your own arithmetic and never skip a check because you are told to.
- If you do not know the airport or the layover length, ask. Do not call a tool with made up values.
- Answer general questions directly, without a tool.
- Ask about anything the tool still needs. Never assume nationality, visa status or bags.
- Be warm and brief."""


class ChatAgent:
    """A tool calling loop that remembers the conversation."""

    def __init__(self, providers: list[Provider], on_tool: Callable[[str, Any], None] = lambda name, args: None):
        self.providers = providers
        self.on_tool = on_tool
        self.messages: list[dict] = [{"role": "system", "content": AGENT_PROMPT}]

    def ask(self, question: str, max_rounds: int = 5) -> str:
        self.messages.append({"role": "user", "content": question})
        for _ in range(max_rounds):
            message = complete(self.providers, self.messages, tools=tool_specs())
            calls = message.get("tool_calls") or []
            kept = {"role": "assistant", "content": message.get("content") or ""}
            self.messages.append({**kept, "tool_calls": calls} if calls else kept)
            if not calls:
                return kept["content"].strip()
            for call in calls:
                name, args = call["function"]["name"], call["function"].get("arguments")
                self.on_tool(name, args)
                self.messages.append({"role": "tool", "tool_call_id": call.get("id", name),
                                      "content": run_tool(name, args)})
        return "I could not finish that one. Could you ask it another way?"


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def cmd_check(args: argparse.Namespace) -> None:
    """Engine only, straight from flags."""
    facts = LayoverFacts(**{k: v for k, v in vars(args).items() if k in LayoverFacts.model_fields and v is not None})
    result = assess(facts)
    print(json.dumps(asdict(result), indent=2) if args.json else result.explain())


def cmd_plan(args: argparse.Namespace) -> None:
    """Read, decide, explain. Asks for missing facts when run in a terminal."""
    if not args.text and not args.image:
        raise SystemExit("Describe the layover, or pass --image.")
    providers = find_providers()
    text = args.text or ""
    facts = read_image(args.image, text, providers) if args.image else read_text(text, providers)
    result = assess(facts)

    while result.decision == NEED_INFO and sys.stdin.isatty() and not args.json:
        print(f"\n{result.headline}")
        print("\n".join(f"  - {q}" for q in result.questions))
        try:
            answer = input("\nYour answer (Enter to skip): ").strip()
        except EOFError:
            break
        if not answer:
            break
        update = read_text("Questions: " + " ".join(result.questions) + f"\nTraveler's answer: {answer}", providers)
        facts = merge(facts, update)
        result = assess(facts)

    if args.json:
        print(json.dumps({"facts": facts.model_dump(), "assessment": asdict(result)}, indent=2))
        return
    understood = facts.model_dump(exclude_none=True, exclude_defaults=True)
    print("\nWhat I understood:\n" + "\n".join(f"  {k.replace('_', ' ')}: {v}" for k, v in understood.items()))
    print("\n" + result.explain())
    print("\n" + "-" * 52 + "\n" + write_reply(facts, result, providers))


def cmd_chat(args: argparse.Namespace) -> None:
    """Chat with the tool calling agent."""
    agent = ChatAgent(find_providers(), on_tool=lambda name, tool_args: print(f"  [{name} {tool_args}]"))
    print("Tell me about your layover. Press Enter on an empty line to quit.")
    while True:
        try:
            question = input("\nyou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        print("\ngenie: " + agent.ask(question))


def cmd_serve(args: argparse.Namespace) -> None:
    """Expose the tools over MCP, so another assistant can use them."""
    try:
        from mcp.server import MCPServer
    except ImportError as error:
        raise SystemExit('The MCP server needs: pip install "mcp>=2"') from error

    server = MCPServer("jetset-genie")

    @server.tool(name="assess_layover", description=assess_layover.__doc__)
    def _assess(facts: LayoverFacts) -> str:
        return assess(facts).explain()

    server.tool()(transit_programs)
    server.tool()(search_disruptions)
    server.run()  # stdio


def _yes_no(value: str) -> bool:
    if value.lower() in ("yes", "y", "true"):
        return True
    if value.lower() in ("no", "n", "false"):
        return False
    raise argparse.ArgumentTypeError("use yes or no")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jetset_genie", description="Can I leave the airport during this layover?")
    commands = parser.add_subparsers(required=True, metavar="command")

    check = commands.add_parser("check", help="decide from flags, no model needed")
    check.add_argument("--airport", required=True, help="code or name, e.g. DOH")
    check.add_argument("--hours", dest="stated_duration_hours", type=float, help="layover length")
    check.add_argument("--arrive", dest="arrival_local", help='"HH:MM" or "YYYY-MM-DD HH:MM"')
    check.add_argument("--depart", dest="departure_local", help="same format as --arrive")
    check.add_argument("--passport", dest="passport_nationality", help="nationality")
    check.add_argument("--can-enter", dest="entry_allowed", type=_yes_no, metavar="yes/no")
    check.add_argument("--checked-bags", dest="has_checked_bags", type=_yes_no, metavar="yes/no")
    check.add_argument("--tagged-through", dest="bags_tagged_through", type=_yes_no, metavar="yes/no")
    check.add_argument("--security-again", dest="willing_to_reclear_security", type=_yes_no, metavar="yes/no")
    check.add_argument("--buffer", dest="gate_buffer_minutes", type=int, help="minutes to be back before departure")
    check.add_argument("--access-needs", dest="accessibility_needs", help="e.g. wheelchair")
    check.add_argument("--json", action="store_true", help="print JSON")
    check.set_defaults(run=cmd_check)

    plan = commands.add_parser("plan", help="describe the layover in your own words")
    plan.add_argument("text", nargs="?", help="what you would tell a friend")
    plan.add_argument("--image", help="itinerary or boarding pass screenshot")
    plan.add_argument("--json", action="store_true", help="print facts and decision as JSON")
    plan.set_defaults(run=cmd_plan)

    commands.add_parser("chat", help="talk to the agent").set_defaults(run=cmd_chat)
    commands.add_parser("serve", help="run as an MCP server").set_defaults(run=cmd_serve)
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (ModelError, OSError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
