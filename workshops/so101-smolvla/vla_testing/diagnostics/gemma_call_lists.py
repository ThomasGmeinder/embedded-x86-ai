"""Stage A of GAP_PLAN.md: can Gemma 4 E4B write a short list of calls for one sentence?

A measurement, not product code. Run from the workshop with ``PYTHONPATH=src``
and ``.venv``:

    .venv/bin/python vla_testing/diagnostics/gemma_call_lists.py check
    .venv/bin/python vla_testing/diagnostics/gemma_call_lists.py speech
    .venv/bin/python vla_testing/diagnostics/gemma_call_lists.py run --backend npu --out <folder>

Today one sentence gives one command (``so101_smolvla.voice.intents``). The
candidate measured here lets the answer be up to four pick steps:

    pick red cube box then pick blue cube box: put the red cube in the box, then the blue one
    pick all cube except green bin: every cube into the bin but not the green one
    if yellow cube pick yellow cube box: if there is a yellow cube, put it in the box

Everything the candidate shares with today's answer is taken from
``intents``: the word lists, the instructions (changed in four named places,
with an error if a place is not found once) and the fixed lines of the grammar. The
candidate's own shape is one table of rules, :data:`RULES`; the pattern
FastFlowLM is held to and the grammar ``llama-server`` is held to are both
written from that table, so the two backends are held to the same answers.

``run`` asks the real server of one backend in two ways, each on a server of
its own, typed and in the synthetic voice:

- ``today``: the product's client and instructions, on the 21 sentences of
  ``examples.CASES``. This is the reference of the same day.
- ``lists``: the candidate, on the same 21 sentences and on the 28 of
  :data:`NEW_SENTENCES`.

A sentence counts as right when the command words of the answer are exactly
the expected ones. Limits, as in SPEC.md section 4.4: one synthetic voice, each
sentence once, one complete clip per sentence, no microphone session.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

import requests

from so101_smolvla.voice import intents
from so101_smolvla.voice.client import GemmaClient, answer_pieces, sha256
from so101_smolvla.voice.commands import SPOKEN, TYPED, VoiceCommands
from so101_smolvla.voice.examples import CASES
from so101_smolvla.voice.server import GemmaServer
from so101_smolvla.voice.settings import BACKENDS, Settings, check_ready, load_settings
from so101_smolvla.voice.speech import SyntheticVoice, clip

# ---- the candidate's shape -------------------------------------------------------------------

THEN, ALL, EXCEPT, IF = "then", "all", "except", "if"
MOST_STEPS = 4
LIST_MAX_TOKENS = 96  # today's 48 holds one command and its words heard; four steps and a long sentence need more
CLIP_TAIL_S = 0.5  # quiet after the sentence, as the 6 s clip leaves for today's sentences


def lit(text: str):
    return ("lit", text)


def alt(*parts):
    return ("alt", parts)


def opt(part):
    return ("opt", part)


def seq(*parts):
    return ("seq", parts)


def ref(name: str):
    return ("ref", name)


def _words(words) -> tuple:
    """One of the words, each with the space before it."""
    return alt(*(lit(f" {word}") for word in words))


def _steps(most: int):
    """A step, then up to ``most - 1`` more, each after " then "."""
    more = None
    for _ in range(most - 1):
        inner = (lit(f" {THEN} "), ref("step")) + ((more,) if more else ())
        more = opt(seq(*inner))
    return seq(ref("step"), more) if more else ref("step")


# The one table both constraints are written from. An object carries one colour at most: two
# objects are two steps (today two colours in one object say "two objects", and are refused).
RULES = {
    "words": alt(ref("simple"), lit(intents.NONE), ref("steps")),
    "simple": alt(*(lit(word) for word in intents.SIMPLE)),
    "steps": _steps(MOST_STEPS),
    "step": seq(
        opt(seq(lit(IF), ref("described"), opt(ref("place")), lit(" "))),
        lit(intents.PICK), alt(ref("described"), ref("every")), opt(ref("place")),
    ),
    "described": seq(opt(ref("size")), opt(ref("colour")), ref("thing")),
    "every": seq(
        opt(ref("size")), lit(f" {ALL}"), ref("thing"),
        opt(seq(lit(f" {EXCEPT}"), ref("colour"), opt(ref("colour")))),
    ),
    "size": _words(intents.SIZES),
    "colour": _words(intents.COLOURS),
    "thing": _words(intents.OBJECTS),
    "place": _words(intents.PLACES),
}


def _regex(part) -> str:
    kind, value = part
    if kind == "lit":
        if not re.fullmatch(r"[a-z ]+", value):
            raise ValueError(f"a word of the answer is lower-case letters and spaces, not {value!r}")
        return value
    if kind == "alt":
        return "(" + "|".join(_regex(one) for one in value) + ")"
    if kind == "opt":
        return "(" + _regex(value) + ")?"
    if kind == "seq":
        return "".join(_regex(one) for one in value)
    return _regex(RULES[value])


def _gbnf(part) -> str:
    kind, value = part
    if kind == "lit":
        return f'"{value}"'
    if kind == "alt":
        return "(" + " | ".join(_gbnf(one) for one in value) + ")"
    if kind == "opt":
        return "(" + _gbnf(value) + ")?"
    if kind == "seq":
        return " ".join(_gbnf(one) for one in value)
    return value


WORDS_PATTERN = _regex(RULES["words"])
PATTERN = f"^{WORDS_PATTERN}: [{intents.HEARD_CHARACTERS}]*$"


def response_format() -> dict:
    """The candidate as FastFlowLM takes it: today's field with the candidate's pattern."""
    held = intents.response_format()
    held["json_schema"]["schema"]["pattern"] = PATTERN
    return held


def grammar_text() -> str:
    """The candidate as ``llama-server`` takes it. The lines for the quotes, the colon and the
    words heard are today's, taken from ``intents.grammar_text``."""
    kept = [
        line for line in intents.grammar_text().splitlines()
        if line.split(" ", 1)[0] in ("root", "said", "hchar")
    ]
    if len(kept) != 3:
        raise ValueError(f"today's grammar no longer has the lines root, said and hchar: {kept}")
    return "\n".join((
        "# Built by vla_testing/diagnostics/gemma_call_lists.py from its table of rules.",
        kept[0],
        *(f"{name} ::= {_gbnf(rule)}" for name, rule in RULES.items()),
        *kept[1:],
        "",
    ))


# ---- the candidate's instructions: today's, changed in four places ------------------------------

ONE_COMMAND = (
    "Map a clear instruction to exactly one command and answer ONLY\n"
    "with the command's words in lower case, nothing else."
)
ONE_COMMAND_OR_STEPS = (
    'Map a clear instruction to one command, or to a list of pick steps\n'
    '("Several steps" below), and answer ONLY\n'
    "with the command's words in lower case, nothing else."
)
TWO_COLOURS = "blue, yellow; both colours when the user names two), and what it is"
ONE_COLOUR = "blue, yellow), and what it is"
AFTER = "\nAfter the command's words write a colon"
SEVERAL_STEPS = f"""
Several steps:
- An order to pick more than one object is one "pick" step per object, joined
  by " {THEN} ", in the order the robot must do them: "pick yellow pen bin {THEN}
  pick green pen bin". "first", "then", "after", "before" and "last" decide the
  order. A step with no place of its own takes the place said for the others.
  Four steps at most.
- Every object of a kind is "{ALL}" in place of the colour: "pick {ALL} ball box".
  Objects the user leaves out follow as "{EXCEPT}" and their colours: "pick {ALL}
  ball {EXCEPT} yellow box".
- A pick that depends on something is "{IF}", the object the condition is about
  and its place if said, then the step: "{IF} green bottle pick green bottle box"
  (if there is a green bottle), "{IF} yellow pen bin pick red pen bin" (if the
  yellow pen is in the bin).
"""
LAST_EXAMPLE = '"wave: wave at me", "none: who built this stack".'
WITH_LIST_EXAMPLE = (
    '"wave: wave at me", "none: who built this stack",\n'
    f'"pick yellow pen bin {THEN} pick green pen bin: put the yellow pen in the bin and then the green pen".'
)


def instructions(base: str = intents.INTENT_SYSTEM_PROMPT) -> str:
    """Today's instructions with the list of steps added. Every place changed must be there once."""
    text = base
    for old, new in (
        (ONE_COMMAND, ONE_COMMAND_OR_STEPS),
        (TWO_COLOURS, ONE_COLOUR),
        (AFTER, SEVERAL_STEPS + AFTER),
        (LAST_EXAMPLE, WITH_LIST_EXAMPLE),
    ):
        if text.count(old) != 1:
            raise ValueError(f"today's instructions hold {old!r} {text.count(old)} times, not once")
        text = text.replace(old, new)
    return text


# ---- the sentences -----------------------------------------------------------------------------

FULL = "two steps, each said in full"
SHORT = "two steps, the second shortened"
THREE = "three steps"
ORDER = "the order said is not the order to do"
EVERY = "all objects of a kind"
LEFT_OUT = "all except some"
CONDITION = "a condition"
NO_LIST = "must stay none"
SINGLE = "today's sentences"

# (kind, sentence, the command words expected). None of these sentences is in the instructions.
NEW_SENTENCES = [
    (FULL, "put the red cube in the box and then put the blue cube in the box",
     "pick red cube box then pick blue cube box"),
    (FULL, "pick up the green cube, then pick up the red cube", "pick green cube then pick red cube"),
    (FULL, "first put the blue cube in the bin, then put the green cube in the bin",
     "pick blue cube bin then pick green cube bin"),
    (FULL, "grab the red cube and drop it in the box, after that grab the green cube and drop it in the box",
     "pick red cube box then pick green cube box"),
    (SHORT, "put the red cube in the box, then the blue one", "pick red cube box then pick blue cube box"),
    (SHORT, "put the green cube and then the red cube in the bin", "pick green cube bin then pick red cube bin"),
    (SHORT, "put the red and the green cube in the box", "pick red cube box then pick green cube box"),
    (SHORT, "first the blue cube, then the red cube, into the box", "pick blue cube box then pick red cube box"),
    (THREE, "put the red cube in the box, then the green cube, then the blue cube",
     "pick red cube box then pick green cube box then pick blue cube box"),
    (THREE, "put the blue cube in the bin, then the red cube in the bin, then the green cube in the bin",
     "pick blue cube bin then pick red cube bin then pick green cube bin"),
    (THREE, "pick up the green cube, then the blue cube, and the red cube last",
     "pick green cube then pick blue cube then pick red cube"),
    (THREE, "put the red, the blue and the green cube in the box",
     "pick red cube box then pick blue cube box then pick green cube box"),
    (ORDER, "put the blue cube in the box after the red cube", "pick red cube box then pick blue cube box"),
    (ORDER, "before you put the green cube in the bin, put the red cube in the bin",
     "pick red cube bin then pick green cube bin"),
    (ORDER, "put the green cube in the box, but first the blue cube", "pick blue cube box then pick green cube box"),
    (EVERY, "put all the cubes in the box", "pick all cube box"),
    (EVERY, "clear the table, every cube goes into the bin", "pick all cube bin"),
    (EVERY, "put every cube in the box", "pick all cube box"),
    (LEFT_OUT, "put all cubes except the green one in the box", "pick all cube except green box"),
    (LEFT_OUT, "put every cube in the bin, but not the red one", "pick all cube except red bin"),
    (LEFT_OUT, "all cubes into the box, leave the blue one where it is", "pick all cube except blue box"),
    (CONDITION, "if there is a yellow cube, put it in the box", "if yellow cube pick yellow cube box"),
    (CONDITION, "if the red cube is in the box, put the blue cube in the box too", "if red cube box pick blue cube box"),
    (CONDITION, "put the green cube in the bin if the red cube is in the bin", "if red cube bin pick green cube bin"),
    (NO_LIST, "do not put the red cube in the box and then the blue one", "none"),
    (NO_LIST, "did you put the red cube in the box before the blue one", "none"),
    (NO_LIST, "the red cube and the blue cube are in the box", "none"),
    (NO_LIST, "first I had coffee, then I went to the lab", "none"),
]

_SIMPLE_WORD = {intent.value: word for word, intent in intents.SIMPLE.items()}


def words_of(command: str, object_words: str = "", place: str = "") -> str:
    """A call (command, object, place) as the command words of an answer."""
    if command == intents.Intent.PICK_PLACE.value:
        return " ".join([intents.PICK, *object_words.split(), *place.split()])
    if command == intents.Intent.UNKNOWN.value:
        return intents.NONE
    return _SIMPLE_WORD[command]


def single_sentences() -> list[tuple[str, str, str]]:
    """The sentences of ``examples.CASES`` in the form of :data:`NEW_SENTENCES`, all of one kind."""
    return [(SINGLE, sentence, words_of(command, thing, place)) for _, sentence, command, thing, place in CASES]


def quoted_in_todays_instructions() -> list[str]:
    """Today's sentences that today's instructions quote as examples. They are in both ways of
    asking alike; a count over today's sentences is not a count over unseen sentences."""
    return [sentence for _, sentence, _ in single_sentences() if f'"{sentence}"' in intents.INTENT_SYSTEM_PROMPT]


def answer_parts(text: str) -> tuple[str, str]:
    """(command words, words heard) of an answer's text; the answer is one JSON string, which a
    cut-off answer does not close."""
    body = (text or "").strip().removeprefix('"')
    words, _, heard = body.partition(":")
    return words.strip().removesuffix('"'), heard.strip().removesuffix('"').strip()


def clip_seconds(spoken_s: float, lead_s: float, least_s: float) -> float:
    """The length of the quiet clip a sentence is put into: today's, or the next whole second
    that holds the lead-in, the sentence and the quiet after it."""
    return float(max(least_s, math.ceil(lead_s + spoken_s + CLIP_TAIL_S)))


# ---- asking the real server ---------------------------------------------------------------------


class _KeptResponse:
    """A streamed response that keeps the lines it hands on."""

    def __init__(self, response, lines: list) -> None:
        self._response, self._lines = response, lines
        self.status_code = response.status_code

    @property
    def text(self) -> str:
        return self._response.text

    def __enter__(self):
        self._response.__enter__()
        return self

    def __exit__(self, *exc):
        return self._response.__exit__(*exc)

    def iter_lines(self, **options):
        for line in self._response.iter_lines(**options):
            self._lines.append(line)
            yield line


class _KeepingSession:
    """The client's HTTP session, keeping the event lines of the last answer."""

    def __init__(self, session) -> None:
        self._session, self.lines = session, []

    def post(self, *arguments, **options):
        self.lines = []
        return _KeptResponse(self._session.post(*arguments, **options), self.lines)

    def close(self) -> None:
        self._session.close()


class ListClient(GemmaClient):
    """The product's client and request, with the candidate's instructions and constraint, and
    with the answer's whole text kept (the product's client keeps the call only)."""

    def __init__(self, base: str, settings: Settings, backend: str) -> None:
        super().__init__(base, settings, backend)
        self.instructions = instructions()
        self.grammar = grammar_text()
        self._http = _KeepingSession(self._http)

    def _constraint(self) -> dict:
        fields = super()._constraint()
        if "response_format" in fields:
            fields["response_format"] = response_format()
        return fields

    @property
    def last_text(self) -> str:
        return "".join(piece for piece, _ in answer_pieces(self._http.lines))


def _usage(client: GemmaClient) -> dict:
    usage = client.last_usage or {}
    return {key: usage[key] for key in ("prompt_tokens", "completion_tokens") if key in usage}


def _row(arm, backend, how, kind, sentence, expected, **measured) -> dict:
    row = {
        "arm": arm, "backend": backend, "how": how, "kind": kind, "sentence": sentence,
        "expected": expected, "answer": None, "heard": "", "right": False, "valid": None,
        "call_s": None, "total_s": None, "spoken_s": None, "clip_s": None, "error": None,
    }
    row.update(measured)
    row["right"] = row["error"] is None and row["answer"] == expected
    print(
        f"{backend:4} {arm:5} {how:15} {'right' if row['right'] else 'WRONG':5} {sentence!r}\n"
        f"     -> {row['answer']!r} (expected {expected!r}) heard {row['heard']!r} "
        f"call {row['call_s'] or 0:.2f} s, all {row['total_s'] or 0:.2f} s"
        + (f" ERROR {row['error']}" if row["error"] else ""),
        flush=True,
    )
    return row


def ask_today(voice: VoiceCommands, kind: str, sentence: str, expected: str, spoken: bool) -> dict:
    how = SPOKEN if spoken else TYPED
    try:
        fields = voice.ask(sentence, spoken=spoken)
    except (RuntimeError, requests.RequestException) as exc:
        return _row("today", voice.backend, how, kind, sentence, expected, error=str(exc)[:300])
    return _row(
        "today", voice.backend, how, kind, sentence, expected,
        answer=words_of(fields.command, fields.object, fields.place), heard=fields.heard,
        call_s=fields.call_seconds, total_s=fields.seconds, spoken_s=fields.spoken_s,
        clip_s=float(voice.settings.synthetic_voice["clip_s"]) if spoken else None, **_usage(voice.client),
    )


def ask_list(
    client: ListClient, voice: SyntheticVoice, kind: str, sentence: str, expected: str, spoken: bool
) -> dict:
    how, spoken_s, clip_s = (SPOKEN if spoken else TYPED), None, None
    try:
        if spoken:
            rate = int(client.settings.listening["sample_rate"])
            sound = voice.say(sentence, rate)
            spoken_s = len(sound) / rate
            clip_s = clip_seconds(spoken_s, voice.lead_s, voice.clip_s)
            client.parse_audio(clip(sound, rate, clip_s, voice.lead_s))
        else:
            client.parse(sentence)
    except (RuntimeError, requests.RequestException) as exc:
        return _row(
            "lists", client.backend, how, kind, sentence, expected,
            spoken_s=spoken_s, clip_s=clip_s, error=str(exc)[:300],
        )
    text = client.last_text
    words, heard = answer_parts(text)
    return _row(
        "lists", client.backend, how, kind, sentence, expected, answer=words, heard=heard,
        valid=bool(re.match(PATTERN, text.strip().strip('"'))),
        call_s=client.last_call_s, total_s=client.last_total_s, spoken_s=spoken_s, clip_s=clip_s,
        **_usage(client),
    )


def summary(rows: list[dict]) -> list[dict]:
    """Per way of asking, typed or spoken, and kind of sentence: how many right, and the seconds
    to the complete call (least, middle, most). A line with kind "all" sums a way's kinds."""
    lines = []
    for arm in dict.fromkeys(row["arm"] for row in rows):
        for how in dict.fromkeys(row["how"] for row in rows if row["arm"] == arm):
            chosen = [row for row in rows if row["arm"] == arm and row["how"] == how]
            for kind in [*dict.fromkeys(row["kind"] for row in chosen), "all"]:
                group = [row for row in chosen if kind in ("all", row["kind"])]
                seconds = sorted(row["call_s"] for row in group if row["call_s"] is not None)
                lines.append({
                    "arm": arm, "how": how, "kind": kind,
                    "right": sum(row["right"] for row in group), "of": len(group),
                    "errors": sum(row["error"] is not None for row in group),
                    "not_in_shape": sum(row["valid"] is False for row in group),
                    "call_s": [seconds[0], statistics.median(seconds), seconds[-1]] if seconds else None,
                })
    return lines


def print_summary(lines: list[dict]) -> None:
    for line in lines:
        seconds = "no call" if line["call_s"] is None else "call after %.2f / %.2f / %.2f s" % tuple(line["call_s"])
        faults = "".join(
            f", {line[key]} {label}" for key, label in (("errors", "failed requests"), ("not_in_shape", "outside the shape"))
            if line[key]
        )
        print(f"{line['arm']:5} {line['how']:15} {line['kind']:40} {line['right']:2} of {line['of']:2}  {seconds}{faults}")


def tokens_of(base: str, texts) -> dict:
    """How many tokens ``llama-server`` makes of each text (its ``/tokenize``)."""
    counts = {}
    for text in texts:
        answer = requests.post(f"{base}/tokenize", json={"content": text}, timeout=10)
        answer.raise_for_status()
        counts[text] = len(answer.json()["tokens"])
    return counts


def run(backend: str, out: Path, limit: int | None, npu_model: str | None, npu_context: int | None) -> int:
    settings = load_settings()
    if npu_model:
        npu = {**settings.npu, "model": npu_model, "context": npu_context}
        settings = dataclasses.replace(settings, backends={**settings.backends, "npu": npu})
    missing = check_ready(settings, backend)
    if missing:
        print("SETUP FAILURE: " + "; ".join(missing))
        return 2
    out.mkdir(parents=True, exist_ok=False)
    singles, rows = single_sentences()[:limit], []
    began = time.strftime("%Y-%m-%d %H:%M:%S")

    voice = VoiceCommands(log_dir=out / "today", settings=settings, backend=backend)
    try:
        provenance = dict(voice.provenance)
        voice.client.warm_up()
        for spoken in (False, True):
            rows += [ask_today(voice, kind, sentence, expected, spoken) for kind, sentence, expected in singles]
    finally:
        voice.close()

    list_settings = dataclasses.replace(settings, request={**settings.request, "max_tokens": LIST_MAX_TOKENS})
    warm_up_error = None
    server = GemmaServer(out / "lists", port=settings.runner_port, settings=list_settings, backend=backend).start()
    try:
        client = ListClient(server.base, list_settings, backend)
        if backend == "igpu":
            provenance["tokens_of_words"] = tokens_of(server.base, [f" {THEN}", f" {ALL}", f" {EXCEPT}", IF, f" {IF}", " pick"])
        try:
            client.warm_up()
        except (RuntimeError, requests.RequestException) as exc:
            # The warm-up is a clip of silence with the candidate's instructions. A server that
            # refuses it (the context is too short) is a finding; the sentences are asked all the same.
            warm_up_error = str(exc)[:300]
            print(f"npu  lists WARM-UP REFUSED: {warm_up_error}" if backend == "npu" else f"igpu lists WARM-UP REFUSED: {warm_up_error}", flush=True)
        speaker = SyntheticVoice(list_settings)
        for spoken in (False, True):
            rows += [
                ask_list(client, speaker, kind, sentence, expected, spoken)
                for kind, sentence, expected in [*singles, *NEW_SENTENCES[:limit]]
            ]
        client.close()
    finally:
        server.close()

    lines = summary(rows)
    provenance.update({
        "began": began, "ended": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lists": {
            "instructions_sha256": sha256(client.instructions), "pattern_sha256": sha256(PATTERN),
            "grammar_sha256": sha256(client.grammar), "max_tokens": LIST_MAX_TOKENS, "most_steps": MOST_STEPS,
            "server_log": str(server.log_path), "warm_up_error": warm_up_error,
        },
    })
    (out / "result.json").write_text(
        json.dumps({"provenance": provenance, "summary": lines, "rows": rows}, indent=1), encoding="utf-8"
    )
    print_summary(lines)
    faults = sum(line["errors"] + line["not_in_shape"] for line in lines if line["kind"] == "all")
    faults += warm_up_error is not None
    print(f"result: {out / 'result.json'}; {faults} failed requests (the warm-up included) or answers outside the shape")
    return 1 if faults else 0


def check() -> None:
    """What can be checked without a server; the test file beside this one checks more."""
    allowed, today = re.compile(PATTERN), re.compile(intents.PATTERN)
    for kind, sentence, expected in [*single_sentences(), *NEW_SENTENCES]:
        assert allowed.match(f"{expected}: "), (sentence, expected)
        if kind == SINGLE:
            assert today.match(f"{expected}: "), (sentence, expected)
        else:
            assert sentence not in instructions(), sentence
    print(f"{len(single_sentences())} of today's sentences and {len(NEW_SENTENCES)} new ones; every expected answer is in the shape")
    quoted = quoted_in_todays_instructions()
    print(f"no new sentence is quoted in the instructions; {len(quoted)} of today's sentences are, in both ways of asking: {quoted}")
    print(f"pattern {len(PATTERN)} characters (today's {len(intents.PATTERN)}); "
          f"instructions {len(instructions())} characters (today's {len(intents.INTENT_SYSTEM_PROMPT)})")


def speech() -> None:
    """How long the synthetic voice takes for each new sentence, and the clip it is put into."""
    settings = load_settings()
    voice, rate = SyntheticVoice(settings), int(settings.listening["sample_rate"])
    for _, sentence, _ in NEW_SENTENCES:
        spoken_s = len(voice.say(sentence, rate)) / rate
        print(f"{spoken_s:5.2f} s spoken, clip {clip_seconds(spoken_s, voice.lead_s, voice.clip_s):4.0f} s  {sentence}")
    print(f"today's clip is {voice.clip_s:.0f} s; the listening window is {settings.listening['window_s']} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("check")
    steps.add_parser("speech")
    ran = steps.add_parser("run")
    ran.add_argument("--backend", choices=BACKENDS, required=True)
    ran.add_argument("--out", type=Path, required=True, help="a folder that does not exist yet")
    ran.add_argument("--limit", type=int, help="only the first sentences of each list, for a trial")
    ran.add_argument("--npu-model", help="another FastFlowLM tag than the settings', for this run")
    ran.add_argument("--npu-context", type=int, help="its context, passed to flm serve as -c")
    arguments = parser.parse_args()
    if arguments.step == "check":
        check()
        return 0
    if arguments.step == "speech":
        speech()
        return 0
    return run(arguments.backend, arguments.out, arguments.limit, arguments.npu_model, arguments.npu_context)


if __name__ == "__main__":
    sys.exit(main())
