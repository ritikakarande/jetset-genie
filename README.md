# Jetset Genie

**Can I leave the airport during this layover, and when do I have to head back?**

Trip planners help you pick a destination. Nobody plans the 8 hours stuck between two flights, so
people either waste them at the gate or head into the city without counting immigration, security
and the ride back. Jetset Genie takes a plain description or an itinerary screenshot and gives you
a decision with the arithmetic shown.

```
$ python jetset_genie.py check --airport IST --arrive 08:00 --depart 20:00 \
    --can-enter yes --checked-bags no --security-again yes

LEAVE: Yes, you have about 6h 20m in Istanbul.

                                    typical  bad day
layover                             12h 00m  12h 00m
  getting off the plane                 -20      -36
  immigration in                        -40      -80
  travel to Istanbul                    -75     -120
  travel back                           -75     -120
  immigration out                       -30      -54
  security again                        -25      -50
  back before departure                 -75      -75
left for the city                    6h 20m   3h 05m

Timeline:
  08:00             land
  10:15             reach the city
  15:01             head back to be safe
  16:35             last moment to head back
  20:00             onward flight
```

## The idea: the model never makes the decision

The answer is arithmetic plus rules, and language models are unreliable at both. So the work is split:

```
your message or screenshot  ->  facts  ->  decision  ->  friendly reply
                          model        Python       model
```

- **The model reads.** It turns messy text into a validated set of facts, and gets one chance to
  repair an invalid answer.
- **Python decides.** Same input, same answer, covered by tests. It returns `LEAVE`, `TIGHT`,
  `STAY` or `NEED_INFO`.
- **The model explains.** It is told the decision and may not change it. The decision is always
  printed first, so you can see it for yourself.

What the engine is careful about:

- **Unknown is not "no".** If you never mentioned your passport or your bags, it asks.
- **Your own buffer wins.** If you want to be back 3 hours early, that comes off the clock.
- **There are two columns for a reason.** Queues vary, so you see a typical day and a bad day.
- **It does not trust the model's times.** In testing, a local 7B model turned a "5 hour layover"
  into a made up 19 hour one. Clock times are now thrown away if your message had none, and if two
  lengths disagree, the shorter one is used.
- **Screenshots are copied, not interpreted.** The vision model only lists the flights. Python finds
  the gap between them, because the model kept picking the wrong time.

## Setup

Needs Python 3.10 or newer.

```
pip install -e .
```

`check` works right away. The other commands need a model. The default is a local one through
[Ollama](https://ollama.com), so there is no API key and your travel details stay on your machine:

```
ollama pull qwen2.5:7b     # text
ollama pull gemma3:4b      # only for reading screenshots
```

You can also set `GROQ_API_KEY` or `GEMINI_API_KEY`. Hosted models are used when no local model
answers, and in that case your message is sent to that provider.

## Commands

| Command | What it does |
|---|---|
| `python jetset_genie.py check --airport DOH --hours 8` | Decide from flags. No model. |
| `python jetset_genie.py plan "7 hours at Narita, can I see Tokyo?"` | Describe it in your own words. Asks for anything missing. |
| `python jetset_genie.py plan --image trip.png` | Read an itinerary screenshot. |
| `python jetset_genie.py chat` | Talk to an agent that can also look up transit tours and search for strikes and delays. |
| `python jetset_genie.py serve` | Offer the same three tools to other assistants over MCP. Needs `pip install -e ".[mcp]"`. |

`check` and `plan` take `--json`.

## Tests and evals

```
pip install -e ".[dev]"
pytest                    # offline, under a second
python evals.py read      # needs a model
python evals.py tools     # needs a model
```

The tests check the engine on ten layovers with known answers. The evals run the same ten as free
text through a real model, so anything lost there is a reading mistake and not a logic one.

| Eval | `qwen2.5:7b`, running locally |
|---|---|
| Free text to the right decision | 9 of 10 |
| Calls the right tool, or none when none is needed | 8 of 8 |

The one miss was a safe one: it asked a question the traveler had already answered. Scores can move
by a case or so between runs.

These sets are small and I wrote them myself. They catch regressions. They do not prove much more.

## Limits

- Airport times are my own conservative estimates for 13 airports, not live data. Other airports
  get pessimistic defaults and a warning.
- It asks whether you can enter the country. It does not know visa rules.
- It does not track flights, so a delayed arrival changes the answer.
- Transit tour details were checked in December 2026 and will go out of date.

Check with your airline before you rely on it.
