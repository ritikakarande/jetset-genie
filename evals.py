"""Measure how well a real model does its two jobs: reading, and picking tools.

    python evals.py read     free text in, does the right decision come out?
    python evals.py tools    does the agent call the right tool, and leave them alone otherwise?

The engine gets the same decision cases with perfect facts in tests/, where it has to score
100 percent. So anything lost in `read` is a reading mistake, not a logic one.
"""

import sys

from jetset_genie import LEAVE, NEED_INFO, STAY, TIGHT, ChatAgent, ModelError, assess, find_providers, read_text

# (what the traveler says, the correct facts, the correct decision)
DECISION_CASES = [
    ("5 hour layover at Heathrow, I won't go through security again, and I have a checked bag.",
     dict(airport="LHR", stated_duration_hours=5, willing_to_reclear_security=False, has_checked_bags=True), STAY),
    ("12 hours in Istanbul, Indian passport with a valid e-visa, hand luggage only, happy to go through "
     "security again.",
     dict(airport="IST", stated_duration_hours=12, passport_nationality="Indian", entry_allowed=True,
          has_checked_bags=False, willing_to_reclear_security=True), LEAVE),
    ("7 hour layover at Tokyo Narita and I want to go into the city.",
     dict(airport="NRT", stated_duration_hours=7), NEED_INFO),
    ("90 minute connection in Frankfurt.", dict(airport="FRA", stated_duration_hours=1.5), STAY),
    ("I land in Doha at 18:05 and leave at 02:15 the next day. Indian passport, I already have a visa, my bag is "
     "tagged through, and security again is fine.",
     dict(airport="DOH", arrival_local="18:05", departure_local="02:15", passport_nationality="Indian",
          entry_allowed=True, has_checked_bags=True, bags_tagged_through=True, willing_to_reclear_security=True),
     LEAVE),
    ("I have a long layover somewhere in Europe next month, not sure of the details yet.", dict(), NEED_INFO),
    ("9 hours at Changi, US passport, visa free, carry on only, no problem with security.",
     dict(airport="SIN", stated_duration_hours=9, passport_nationality="US", entry_allowed=True,
          has_checked_bags=False, willing_to_reclear_security=True), LEAVE),
    ("6 hours at JFK between two international flights, Indian passport, no visa for the US.",
     dict(airport="JFK", stated_duration_hours=6, passport_nationality="Indian", entry_allowed=False), STAY),
    ("5 hours at Schiphol, Dutch passport so I can enter, one carry on, I'll go through security again, want a "
     "canal walk.",
     dict(airport="AMS", stated_duration_hours=5, passport_nationality="Dutch", entry_allowed=True,
          has_checked_bags=False, willing_to_reclear_security=True), TIGHT),
    ("8 hours in Dubai but I use a wheelchair and I want to be at the gate 2 hours early. Indian passport with a "
     "UAE visa, bag checked through, security again is fine.",
     dict(airport="DXB", stated_duration_hours=8, passport_nationality="Indian", entry_allowed=True,
          has_checked_bags=True, bags_tagged_through=True, willing_to_reclear_security=True,
          gate_buffer_minutes=120, accessibility_needs="wheelchair"), TIGHT),
]

# (prompt, the tool it should call, or None if it should call nothing)
TOOL_CASES = [
    ("I have 5 hours at Heathrow and want to be back at the gate 3 hours early. Can I see the city?",
     "assess_layover"),
    ("I land at Narita 09:00 and leave 16:00, carry on only. Can I get into Tokyo?", "assess_layover"),
    ("Eight hour layover in Doha. Is there anything laid on for transit passengers?", "transit_programs"),
    ("Six hours at Schiphol. Any transit passenger programs there?", "transit_programs"),
    ("Is anything disrupting Heathrow today? My connection is tight.", "search_disruptions"),
    ("Any strikes or rail problems getting into Istanbul from the airport right now?", "search_disruptions"),
    ("What does it mean when a bag is tagged through to the final destination?", None),
    ("Should I leave the airport during my layover?", None),
]


def eval_read(providers) -> list[bool]:
    results = []
    for text, _, expected in DECISION_CASES:
        try:
            got = assess(read_text(text, providers)).decision
        except ModelError:
            got = "ERROR"
        results.append(got == expected)
        print(f"{'ok  ' if results[-1] else 'MISS'} want {expected:<10} got {got:<10} {text[:60]}", flush=True)
    return results


def eval_tools(providers) -> list[bool]:
    results = []
    for prompt, expected in TOOL_CASES:
        used: list[str] = []
        try:
            ChatAgent(providers, on_tool=lambda name, args, used=used: used.append(name)).ask(prompt)
        except ModelError:
            used.append("ERROR")
        results.append(expected in used if expected else not used)
        print(f"{'ok  ' if results[-1] else 'MISS'} want {expected or 'no tool':<19} "
              f"got {', '.join(used) or 'no tool':<40} {prompt[:50]}", flush=True)
    return results


if __name__ == "__main__":
    kinds = {"read": eval_read, "tools": eval_tools}
    if len(sys.argv) != 2 or sys.argv[1] not in kinds:
        raise SystemExit(__doc__)
    available = find_providers()
    if not available:
        raise SystemExit("No model available. Start Ollama, or set GROQ_API_KEY or GEMINI_API_KEY.")
    scores = kinds[sys.argv[1]](available)
    print(f"\n{sum(scores)}/{len(scores)} with {available[0].name}")
