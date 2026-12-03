"""The parts of gemma_call_lists.py that need no Gemma server. Not in the suite (it is a
diagnostic's test); run from the workshop:

    env PYTHONPATH=src .venv/bin/python -m pytest vla_testing/diagnostics/test_gemma_call_lists.py -v --tb=short
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import gemma_call_lists as lists
from so101_smolvla.voice import intents
from so101_smolvla.voice.examples import CASES
from so101_smolvla.voice.settings import load_settings

ALLOWED = re.compile(lists.PATTERN)
TODAY = re.compile(intents.PATTERN)


def _one_colour_picks() -> list[str]:
    """Every pick answer of today with one colour at most."""
    return [
        " ".join(word for word in (intents.PICK, size, colour, thing, place) if word)
        for size in ("", *intents.SIZES) for colour in ("", *intents.COLOURS)
        for thing in intents.OBJECTS for place in ("", *intents.PLACES)
    ]


def test_a_single_command_of_today_is_in_the_candidate_except_an_object_of_two_colours():
    picks = _one_colour_picks()
    assert len(picks) == 3 * 5 * 5 * 3
    for words in [*intents.SIMPLE, intents.NONE, *picks]:
        assert TODAY.match(f"{words}: ") and ALLOWED.match(f"{words}: some words heard, it's 1."), words
    # Two colours in one object are today's way to write "two objects"; the candidate writes two steps.
    assert TODAY.match("pick red green cube box: ") and not ALLOWED.match("pick red green cube box: ")
    assert ALLOWED.match("pick red cube box then pick green cube box: ")


@pytest.mark.parametrize("words", [
    "pick red cube box then pick blue cube box",
    "pick ball then pick small yellow bottle bin then pick pen then pick large cylinder box",
    "pick all cube box",
    "pick small all cube",
    "pick all cube except green box",
    "pick all cube except green red bin",
    "if yellow cube pick yellow cube box",
    "if red cube box pick blue cube box then pick all ball except blue",
])
def test_the_lists_the_candidate_allows(words):
    assert ALLOWED.match(f"{words}: ") and not TODAY.match(f"{words}: ")


@pytest.mark.parametrize("words", [
    "pick ball then pick ball then pick ball then pick ball then pick ball",  # five steps
    "pick red cube box then",
    "pick red cube box then stop",
    "stop then pick red cube",
    "pick red cube except green",  # "except" belongs to "all"
    "pick all cube except green red blue",  # two colours left out at most
    "pick all red cube",
    "if yellow cube",
    "if pick yellow cube",
    "pick yellow cube if yellow cube",
    "Pick red cube",
    "pick red cube  box",
    "pick box",
])
def test_what_the_candidate_does_not_allow(words):
    assert not ALLOWED.match(f"{words}: ")


def _as_pattern(rules: dict, name: str) -> str:
    """A rule of the grammar's text read as a pattern: the quoted words as they are, a rule's name
    replaced by that rule, and the brackets, bars and question marks kept."""
    return "".join(
        token[1:-1] if token.startswith('"') else _as_pattern(rules, token) if token.isalpha() else token
        for token in re.findall(r'"[^"]*"|[a-z]+|[()|?]', rules[name])
    )


def test_the_pattern_and_the_grammar_are_written_from_the_same_rules():
    grammar = lists.grammar_text()
    rules = {
        name.strip(): text for name, text in
        (line.split(" ::= ", 1) for line in grammar.splitlines() if " ::= " in line)
    }
    assert set(rules) == {"root", "said", "hchar", *lists.RULES}
    # The grammar's own text, read back as a pattern, is the pattern FastFlowLM is held to.
    assert _as_pattern(rules, "words") == lists.WORDS_PATTERN
    # The fixed lines are today's.
    today = intents.grammar_text()
    for name in ("root", "said", "hchar"):
        assert next(line for line in grammar.splitlines() if line.startswith(name)) in today
    # Every word of the lists stands in both, with the space the answer has before it.
    for word in (*intents.SIZES, *intents.COLOURS, *intents.OBJECTS, *intents.PLACES):
        assert f'" {word}"' in grammar and f" {word}" in lists.PATTERN, word
    for word in (*intents.SIMPLE, intents.NONE, intents.PICK, lists.IF):
        assert f'"{word}"' in grammar and word in lists.PATTERN, word
    for word in (lists.THEN, lists.ALL, lists.EXCEPT):
        assert f" {word}" in grammar and f" {word}" in lists.PATTERN, word
    assert lists.response_format() == {
        "type": "json_schema",
        "json_schema": {"name": "command", "schema": {"type": "string", "pattern": lists.PATTERN}},
    }
    assert intents.response_format()["json_schema"]["schema"]["pattern"] == intents.PATTERN  # today's is not touched


def test_the_instructions_are_todays_with_the_steps_added_and_a_changed_base_is_refused():
    text = lists.instructions()
    assert "exactly one command" not in text and "both colours when the user names two" not in text
    assert "Several steps:" in text and text.index("Several steps:") < text.index("After the command's words write a colon")
    for word in (lists.THEN, lists.ALL, lists.EXCEPT, lists.IF):
        assert f'"{word}"' in text or f'" {word} "' in text, word
    # Everything else is today's text: taking the additions out again gives it back.
    back = text
    for old, new in (
        (lists.ONE_COMMAND, lists.ONE_COMMAND_OR_STEPS), (lists.TWO_COLOURS, lists.ONE_COLOUR),
        (lists.AFTER, lists.SEVERAL_STEPS + lists.AFTER), (lists.LAST_EXAMPLE, lists.WITH_LIST_EXAMPLE),
    ):
        back = back.replace(new, old)
    assert back == intents.INTENT_SYSTEM_PROMPT
    # Every example answer in the added text is in the shape.
    for example in re.findall(r'"((?:pick|if) [a-z\s]+)"', lists.SEVERAL_STEPS):
        assert ALLOWED.match(" ".join(example.split()) + ": "), example
    assert ALLOWED.match(lists.WITH_LIST_EXAMPLE.split('"')[-2].replace("\n", " "))
    with pytest.raises(ValueError, match="not once"):
        lists.instructions(intents.INTENT_SYSTEM_PROMPT.replace("exactly one command", "one command"))


def test_every_sentence_has_an_expected_answer_in_the_shape_and_is_no_example_of_the_instructions():
    singles = lists.single_sentences()
    assert [sentence for _, sentence, _ in singles] == [case[1] for case in CASES]
    assert lists.words_of("pick_place", "small red cube", "box") == "pick small red cube box"
    assert lists.words_of("pick_place", "ball") == "pick ball"
    assert lists.words_of("unknown") == "none" and lists.words_of("learn_stack") == "learn"
    sentences = [sentence for _, sentence, _ in [*singles, *lists.NEW_SENTENCES]]
    assert len(set(sentences)) == len(sentences) == len(CASES) + 28
    for kind, sentence, expected in [*singles, *lists.NEW_SENTENCES]:
        assert ALLOWED.match(f"{expected}: "), (sentence, expected)
        assert (kind == lists.SINGLE) == bool(TODAY.match(f"{expected}: ")) or expected == "none", sentence
    # No new sentence is in the instructions. Some of today's are quoted there as examples, in both
    # ways of asking alike; which ones is read from the text, not assumed.
    assert not [sentence for _, sentence, _ in lists.NEW_SENTENCES if sentence in lists.instructions()]
    quoted = lists.quoted_in_todays_instructions()
    assert quoted and set(quoted) < {sentence for _, sentence, _ in singles}
    assert all(f'"{sentence}"' in lists.instructions() for sentence in quoted)
    kinds = [kind for kind, _, _ in lists.NEW_SENTENCES]
    assert {kind: kinds.count(kind) for kind in dict.fromkeys(kinds)} == {
        lists.FULL: 4, lists.SHORT: 4, lists.THREE: 4, lists.ORDER: 3, lists.EVERY: 3,
        lists.LEFT_OUT: 3, lists.CONDITION: 3, lists.NO_LIST: 4,
    }
    lists.check()  # the script's own check holds as well


def test_an_answers_text_is_read_whole_or_cut_off_and_the_clip_grows_by_whole_seconds():
    assert lists.answer_parts('"pick red cube box then pick blue cube box: put the red one, then the blue one"') == (
        "pick red cube box then pick blue cube box", "put the red one, then the blue one",
    )
    assert lists.answer_parts('"stop: stop robot') == ("stop", "stop robot")  # cut off: no closing quote
    assert lists.answer_parts('"none: "') == ("none", "")
    assert lists.answer_parts('"pick red') == ("pick red", "")  # cut off inside the command words
    assert lists.answer_parts("") == ("", "")
    assert lists.clip_seconds(2.0, 0.5, 6.0) == 6.0  # today's clip holds it
    assert lists.clip_seconds(5.0, 0.5, 6.0) == 6.0
    assert lists.clip_seconds(5.2, 0.5, 6.0) == 7.0  # 0.5 lead-in, 5.2 spoken, 0.5 quiet: over 6
    assert lists.clip_seconds(8.4, 0.5, 6.0) == 10.0


ANSWER = '"pick red cube box then pick blue cube box: put the red cube in the box, then the blue one"'


class StandIn:
    """A server that takes one chat request after another and writes ANSWER as a stream of events."""

    def __init__(self) -> None:
        stand_in = self
        self.requests: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                stand_in.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in re.findall(r".{1,7}", ANSWER):
                    self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n")
                usage = {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 700, "completion_tokens": 30}}
                self.wfile.write(b"data: " + json.dumps(usage).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, *_):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def close(self) -> None:
        self.server.shutdown()
        self.thread.join()


@pytest.mark.parametrize("backend", ["npu", "igpu"])
def test_the_list_client_sends_the_candidate_in_the_products_request_and_keeps_the_whole_answer(backend):
    settings = load_settings()
    stand_in = StandIn()
    client = lists.ListClient(stand_in.base, settings, backend)
    try:
        client.parse("put the red cube in the box, then the blue one")
        request = stand_in.requests[0]
        assert request["messages"][0] == {"role": "system", "content": lists.instructions()}
        assert request["messages"][1]["content"] == "put the red cube in the box, then the blue one"
        assert request["stream"] is True and request["temperature"] == settings.request["temperature"]
        if backend == "igpu":
            assert request["grammar"] == lists.grammar_text() and "response_format" not in request
            assert request["chat_template_kwargs"] == {"enable_thinking": False}
        else:
            assert request["response_format"] == lists.response_format() and "grammar" not in request
            assert request["think"] is False and request["model"] == settings.npu["model"]
        # The whole text is kept, and the product's clock says when the list was complete.
        assert client.last_text == ANSWER
        assert lists.answer_parts(client.last_text)[0] == "pick red cube box then pick blue cube box"
        assert 0 < client.last_call_s <= client.last_total_s
        assert client.last_usage == {"prompt_tokens": 700, "completion_tokens": 30}

        # One row of the measurement through the same client: typed, right, in the shape.
        row = lists.ask_list(
            client, None, lists.SHORT, "put the red cube in the box, then the blue one",
            "pick red cube box then pick blue cube box", spoken=False,
        )
        assert row["right"] and row["valid"] and row["error"] is None and row["arm"] == "lists"
        assert row["heard"] == "put the red cube in the box, then the blue one"
        assert row["prompt_tokens"] == 700 and row["completion_tokens"] == 30
        wrong = lists.ask_list(client, None, lists.EVERY, "put all the cubes in the box", "pick all cube box", spoken=False)
        assert not wrong["right"] and wrong["valid"] and wrong["answer"] == row["answer"]
        assert len(stand_in.requests) == 3
    finally:
        client.close()
        stand_in.close()


def test_a_request_the_server_refuses_is_a_row_with_its_error_and_never_right():
    class Refusing(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"error": "Max length reached!"}'
            self.send_response(400)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Refusing)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = lists.ListClient("http://127.0.0.1:%d" % server.server_address[1], load_settings(), "npu")
    try:
        row = lists.ask_list(client, None, lists.EVERY, "put every cube in the box", "pick all cube box", spoken=False)
    finally:
        client.close()
        server.shutdown()
        thread.join()
    assert not row["right"] and row["answer"] is None and "400" in row["error"] and "Max length" in row["error"]
    lines = lists.summary([row])
    assert [(line["kind"], line["right"], line["of"], line["errors"], line["call_s"]) for line in lines] == [
        (lists.EVERY, 0, 1, 1, None), ("all", 0, 1, 1, None),
    ]


def test_the_summary_counts_per_way_and_kind_and_names_answers_outside_the_shape():
    def row(arm, how, kind, right, call_s, valid=None):
        return {"arm": arm, "how": how, "kind": kind, "right": right, "call_s": call_s, "valid": valid, "error": None}

    rows = [
        row("today", "typed", lists.SINGLE, True, 1.0), row("today", "typed", lists.SINGLE, False, 3.0),
        row("lists", "typed", lists.SINGLE, True, 2.0, True), row("lists", "typed", lists.FULL, True, 4.0, True),
        row("lists", "typed", lists.FULL, False, 6.0, False), row("lists", "synthetic voice", lists.FULL, True, 5.0, True),
    ]
    got = {(line["arm"], line["how"], line["kind"]): line for line in lists.summary(rows)}
    assert list(got) == [
        ("today", "typed", lists.SINGLE), ("today", "typed", "all"),
        ("lists", "typed", lists.SINGLE), ("lists", "typed", lists.FULL), ("lists", "typed", "all"),
        ("lists", "synthetic voice", lists.FULL), ("lists", "synthetic voice", "all"),
    ]
    assert (got["today", "typed", "all"]["right"], got["today", "typed", "all"]["of"]) == (1, 2)
    assert got["today", "typed", "all"]["call_s"] == [1.0, 2.0, 3.0]
    assert (got["lists", "typed", lists.FULL]["right"], got["lists", "typed", lists.FULL]["not_in_shape"]) == (1, 1)
    assert got["lists", "typed", "all"]["call_s"] == [2.0, 4.0, 6.0] and got["lists", "typed", "all"]["not_in_shape"] == 1
    lists.print_summary(list(got.values()))
