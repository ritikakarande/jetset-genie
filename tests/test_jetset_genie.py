"""Tests run offline. Models are replaced with scripted replies."""

import json

import pytest

import jetset_genie as jg
from evals import DECISION_CASES
from jetset_genie import LEAVE, NEED_INFO, STAY, TIGHT, LayoverFacts, assess, find_airport

CLEAR = dict(passport_nationality="India", entry_allowed=True, has_checked_bags=False,
             willing_to_reclear_security=True)


def facts(**kwargs):
    return LayoverFacts(**{**CLEAR, **kwargs})


# --- decisions ---

@pytest.mark.parametrize("text, given, expected", DECISION_CASES, ids=[c[0][:40] for c in DECISION_CASES])
def test_known_decisions(text, given, expected):
    assert assess(LayoverFacts(**given)).decision == expected


@pytest.mark.parametrize("blocker", [
    dict(willing_to_reclear_security=False),
    dict(entry_allowed=False),
    dict(has_checked_bags=True, bags_tagged_through=False),
])
def test_blocker_beats_a_long_layover(blocker):
    result = assess(facts(airport="IST", stated_duration_hours=20, **blocker))
    assert result.decision == STAY and result.blockers


def test_travelers_own_buffer_is_respected():
    normal = assess(facts(airport="LHR", stated_duration_hours=8))
    strict = assess(facts(airport="LHR", stated_duration_hours=8, gate_buffer_minutes=180))
    lax = assess(facts(airport="LHR", stated_duration_hours=8, gate_buffer_minutes=10))
    assert normal.usable_typical - strict.usable_typical == 90
    assert lax.usable_typical == normal.usable_typical  # cannot go below the airport minimum


@pytest.mark.parametrize("missing", ["entry_allowed", "has_checked_bags", "willing_to_reclear_security"])
def test_unknown_facts_become_questions(missing):
    result = assess(facts(airport="IST", stated_duration_hours=12, **{missing: None}))
    assert result.decision == NEED_INFO and len(result.questions) == 1


def test_unknown_bag_tagging_is_asked_about():
    result = assess(facts(airport="IST", stated_duration_hours=12, has_checked_bags=True))
    assert result.decision == NEED_INFO and "tagged" in result.questions[0]


def test_no_questions_when_the_clock_already_says_no():
    result = assess(LayoverFacts(airport="FRA", stated_duration_hours=1.5))
    assert result.decision == STAY and not result.questions


def test_missing_airport_is_asked_about():
    result = assess(facts(stated_duration_hours=12))
    assert result.decision == NEED_INFO and "airport" in result.questions[0]


def test_bad_day_can_downgrade_to_tight():
    # 3h+ in the city normally, but under the 90 minute floor on a bad day
    result = assess(facts(airport="LHR", stated_duration_hours=8.5))
    assert result.usable_typical >= 180 and result.usable_bad_day < 90
    assert result.decision == TIGHT


def test_access_needs_cost_time():
    plain = assess(facts(airport="SIN", stated_duration_hours=9))
    slower = assess(facts(airport="SIN", stated_duration_hours=9, accessibility_needs="wheelchair"))
    assert slower.usable_typical < plain.usable_typical


# --- times ---

def test_timeline_matches_the_usable_time():
    result = assess(facts(airport="IST", arrival_local="2026-03-12 08:00", departure_local="2026-03-12 20:00"))
    assert result.decision == LEAVE
    assert result.timeline["reach the city"] == "10:15"
    assert result.timeline["last moment to head back"] == "16:35"
    assert result.usable_typical == 6 * 60 + 20  # 10:15 to 16:35


def test_times_without_a_date_roll_over_midnight():
    result = assess(facts(airport="DOH", arrival_local="18:05", departure_local="02:15"))
    assert result.gap_minutes == 490
    assert result.timeline["onward flight"] == "02:15 (next day)"
    assert any("overnight" in c for c in result.cautions)


@pytest.mark.parametrize("arrive, depart", [("2026-03-12 22:00", "06:00"), ("22:00", "2026-03-13 06:00")])
def test_one_dated_and_one_undated_time(arrive, depart):
    assert assess(facts(airport="DOH", arrival_local=arrive, departure_local=depart)).gap_minutes == 480


@pytest.mark.parametrize("bad", [
    dict(arrival_local="2026-03-12 20:00", departure_local="2026-03-12 08:00"),
    dict(stated_duration_hours=-3),
    dict(stated_duration_hours=0),
])
def test_impossible_times_are_questioned(bad):
    assert assess(facts(airport="IST", **bad)).decision == NEED_INFO


@pytest.mark.parametrize("depart, hours, expected_gap", [("23:00", 7, 420), ("13:00", 9, 300)])
def test_shorter_length_wins_a_conflict(depart, hours, expected_gap):
    result = assess(facts(airport="AMS", arrival_local="08:00", departure_local=depart, stated_duration_hours=hours))
    assert result.gap_minutes == expected_gap
    assert any("does not match" in c for c in result.cautions)


def test_rounded_length_is_not_a_conflict():
    result = assess(facts(airport="DOH", arrival_local="18:05", departure_local="02:15", stated_duration_hours=8))
    assert result.gap_minutes == 490 and not any("does not match" in c for c in result.cautions)


# --- airports ---

@pytest.mark.parametrize("text, code", [
    ("doh", "DOH"), ("London Heathrow", "LHR"), ("Tokyo Haneda", "HND"), ("Tokyo Narita Airport", "NRT"),
    ("Istanbul Airport", "IST"), ("Singapore Changi", "SIN"), ("Istanbul (IST)", "IST"),
])
def test_airport_names(text, code):
    assert find_airport(text).code == code


@pytest.mark.parametrize("text", [None, "", "Tokyo", "London", "London Gatwick", "LGW", "London Gatwick (LGW)",
                                  "Istanbul Sabiha Gokcen", "business lounge"])
def test_ambiguous_or_unknown_airports_are_not_guessed(text):
    assert find_airport(text) is None


# --- reading, with a scripted model ---

@pytest.fixture
def scripted(monkeypatch):
    """Replace the model with a list of replies. Returns what was sent to it."""
    def install(*replies):
        queue, sent = list(replies), []

        def fake(providers, messages, **kwargs):
            sent.append(list(messages))
            return queue.pop(0)
        monkeypatch.setattr(jg, "complete", fake)
        return sent
    return install


def test_reader_accepts_fenced_json_and_nulls(scripted):
    scripted({"content": '```json\n{"airport": "DOH", "interests": null}\n```'})
    assert jg.read_text("hi", []).airport == "DOH"


INVENTED = {"content": '{"arrival_local": "2023-10-05 14:00", "departure_local": "2023-10-06 09:00"}'}


def test_made_up_flight_times_are_dropped(scripted):
    scripted(INVENTED)
    assert jg.read_text("A long layover at Schiphol, maybe 5 hours", []).arrival_local is None


@pytest.mark.parametrize("text", ["land 14:00, leave 09:00", "land at 2 pm", "land 1400 leave 0900", "land at noon"])
def test_real_flight_times_are_kept(scripted, text):
    scripted(INVENTED)
    assert jg.read_text(text, []).arrival_local


def test_reader_repairs_once(scripted):
    sent = scripted({"content": '{"stated_duration_hours": "a while"}'}, {"content": '{"stated_duration_hours": 5}'})
    assert jg.read_text("hi", []).stated_duration_hours == 5
    assert "not valid" in sent[1][-1]["content"]


def test_reader_gives_up_after_one_repair(scripted):
    scripted({"content": "no"}, {"content": "still no"})
    with pytest.raises(jg.ModelError):
        jg.read_text("hi", [])


def test_image_needs_a_vision_model():
    with pytest.raises(jg.ModelError, match="vision"):
        jg.read_image("x.png", "", [jg.Provider("text only", "", "")])


def test_image_layover_is_worked_out_in_python(scripted, tmp_path):
    from PIL import Image
    path = tmp_path / "trip.png"
    Image.new("RGB", (50, 50)).save(path)
    flights = [dict(from_airport="IAD", to_airport="DOH", departs="2026-11-14 22:10", arrives="2026-11-15 18:05"),
               dict(from_airport="DOH", to_airport="BKK", departs="16-Nov-2026 02:15", arrives="2026-11-16 12:45")]
    scripted({"content": json.dumps({"flights": flights, "bags_tagged_through": True})},
             {"content": '{"passport_nationality": "Indian"}'})
    result = jg.read_image(str(path), "Indian passport", [jg.Provider("v", "", "", vision=True)])
    assert (result.airport, result.passport_nationality, result.bags_tagged_through) == ("DOH", "Indian", True)
    assert assess(result).gap_minutes == 490


def test_image_with_one_flight_is_an_error():
    with pytest.raises(jg.ModelError, match="two flights"):
        jg.Itinerary(flights=[jg.Flight()]).to_facts()


# --- providers ---

class Reply:
    def __init__(self, status, body):
        self.status_code, self.text, self._body = status, str(body), body

    def json(self):
        return self._body


def test_falls_back_to_the_next_provider(monkeypatch):
    replies = {"http://a/chat/completions": Reply(429, "quota"),
               "http://b/chat/completions": Reply(200, {"choices": [{"message": {"content": "hi"}}]})}
    monkeypatch.setattr(jg.requests, "post", lambda url, **kwargs: replies[url])
    a, b = jg.Provider("a", "http://a", "m"), jg.Provider("b", "http://b", "m")
    assert jg.complete([a, b], [])["content"] == "hi"
    with pytest.raises(jg.ModelError, match="429"):
        jg.complete([a], [])


def test_no_provider_is_a_clear_error():
    with pytest.raises(jg.ModelError, match="No model available"):
        jg.complete([], [])


# --- tools and agent ---

def test_agent_runs_a_tool_and_keeps_the_conversation(scripted):
    args = json.dumps({"airport": "LHR", "stated_duration_hours": 5, "gate_buffer_minutes": 180})
    sent = scripted({"content": None, "tool_calls": [{"id": "1", "function": {"name": "assess_layover",
                                                                              "arguments": args}}]},
                    {"content": "Stay put."}, {"content": "Yes, still."})
    used = []
    agent = jg.ChatAgent([], on_tool=lambda name, _: used.append(name))
    assert agent.ask("5 hours at Heathrow?") == "Stay put."
    assert used == ["assess_layover"] and sent[1][-1]["content"].startswith("STAY")
    agent.ask("Really?")
    assert any(m["content"] == "5 hours at Heathrow?" for m in sent[2])


def test_agent_stops_looping(scripted):
    call = {"content": "", "tool_calls": [{"id": "1", "function": {"name": "nope", "arguments": "{}"}}]}
    scripted(*[call] * 3)
    assert "could not finish" in jg.ChatAgent([]).ask("hi", max_rounds=3)


def test_broken_tools_report_instead_of_raising(monkeypatch):
    def explode(**kwargs):
        raise ConnectionError("down")
    monkeypatch.setitem(jg.TOOLS, "search_disruptions", explode)
    assert "Do not guess" in jg.run_tool("search_disruptions", '{"airport": "LHR"}')
    assert "No such tool" in jg.run_tool("book_hotel", "{}")
    assert "rejected" in jg.run_tool("transit_programs", '{"wrong": 1}')
    assert "rejected" in jg.run_tool("assess_layover", "{not json")
    assert "rejected" in jg.run_tool("assess_layover", '{"stated_duration_hours": "long"}')


def test_transit_programs_check_the_length():
    assert "Does not fit" in jg.transit_programs("Changi", 5 * 60)
    assert "Does not fit" not in jg.transit_programs("SIN", 6 * 60)
    assert "No transit program on file" in jg.transit_programs("AMS")


def test_tool_schema_is_flat_and_complete():
    parameters = jg.tool_specs()[0]["function"]["parameters"]["properties"]
    assert set(parameters) == set(LayoverFacts.model_fields)
    assert all("type" in p for p in parameters.values())


# --- command line ---

def test_check_command(capsys):
    jg.main("check --airport AMS --hours 5 --can-enter yes --checked-bags no --security-again yes --json".split())
    assert json.loads(capsys.readouterr().out)["decision"] == TIGHT
