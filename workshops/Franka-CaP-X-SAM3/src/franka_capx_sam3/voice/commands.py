"""The commands Gemma answers with, as plain words: the instructions, the answer's shape, its decoding.

Adapted from commands.py of the project listening_and_seeing, commit 1777151.
From that file: the answer's shape (one JSON string of plain words, held to
them by a pattern), ``response_format``, ``call_so_far`` and ``readable``.
This workshop's own: the words, the instructions (``PROMPT``) and ``parse``.

Gemma writes its answer token by token on the NPU, and a command can only be
delivered when it is written. So the answer is the fewest tokens that say it:
one line of words, each of which is a single entry of the vocabulary of the
tokenizer FastFlowLM ships with gemma4e-flash:e4b (checked 2026-12-12 in its
tokenizer.json: stack, new, stop, none, and red and green with the space
before them):

    stack red green   -> stack(cube: red, on: green)   the red cube goes on the green cube
    stack green red   -> stack(cube: green, on: red)   the green cube goes on the red cube
    stack red         -> stack(cube: red)              only the cube to move has been said so far
    new               -> new_scene                     lay the two cubes out anew
    stop              -> stop
    none              -> no command

There are two cubes, a red one and a green one, and nothing else can be said.
A stack command names the cube that is moved and then the cube it is put on.
The answer without the second cube exists for the sentence that is not
finished when a window of sound ends ("stack the red cube", pause, "on the
green cube"): continuous.CommandFilter holds such an answer back and asks
about the whole sentence. A stack command that stays without its second cube
is not something the robot can do: ``complete`` says so, and whoever receives
the command refuses it.

A call is (command, cube, on): the command's name for the demo, the colour of
the cube that is moved, the colour of the cube it is put on; the last two are
empty for the commands without parameters.
"""
from __future__ import annotations

# What Gemma writes -> the command's name for the demo.
SIMPLE = {'new': 'new_scene', 'stop': 'stop'}
STACK_WORD, STACK = 'stack', 'stack'
NONE, UNKNOWN = 'none', 'unknown'
CUBES = ('red', 'green')

PROMPT = """\
You are the command router for a robot arm on a crowded floor. Other people
are talking. Ignore background conversation, a second speaker, questions,
quotes, negations, and anything not addressed to the robot: those are
"none". Map a clear instruction to exactly one command and answer ONLY
with the command's words in lower case, nothing else.
First decide whether the speaker orders the robot to do something now.
A sentence that says NOT to do something ("do not stack the cubes",
"don't move the red cube", "never mind") is "none". A question ("which
cube is on top", "is the red cube on the green cube", "can it stack them")
is "none". A remark about things ("the stack looks nice", "the cube is
red") is "none".

On the table lie two cubes: a red cube and a green cube.

Commands:
- "stack": the user orders the robot to put one cube on top of the other
  ("stack the red cube on the green cube", "put the green cube on the red
  one", "place red on top of green"). Answer "stack", then the colour of
  the cube that is moved, then the colour of the cube it is put on.
  Examples: "stack the red cube on the green cube" is "stack red green";
  "put the green cube on top of the red cube" is "stack green red"; "put
  red on green" is "stack red green". If the user has named only the cube
  to move and not yet the cube to put it on ("stack the red cube", "put
  the green cube"), answer "stack" and that one colour: "stack red",
  "stack green". An order to stack that names no colour ("stack the
  cubes", "stack them") is "none".
- "new": the user orders a new scene: the two cubes laid out anew at other
  places ("new scene", "give me a new scene", "shuffle the cubes", "lay
  the cubes out again", "another layout").
- "stop": the user orders the robot to stop moving ("stop", "stop robot",
  "robot stop", "stop the robot", "stop now"). This is the emergency
  command: when in doubt between "stop" and "none" for such an order,
  answer "stop". Talk about stopping that is not an order to the robot
  ("stop talking", "don't stop", "why did it stop") is "none".
- "none": anything else.
"""

# stack red( green)?|stack green( red)?: the cube that is moved, then, if said, the other one.
PATTERN = '^(%s|%s|%s)$' % ('|'.join(SIMPLE), NONE, '|'.join(
    '%s %s( %s)?' % (STACK_WORD, moved, '| '.join(cube for cube in CUBES if cube != moved)) for moved in CUBES))


def response_format() -> dict:
    """The ``response_format`` field of the request: FastFlowLM holds the answer to one JSON
    string of the allowed words (1.0.10 or later)."""
    return {'type': 'json_schema', 'json_schema': {'name': 'command', 'schema': {
        'type': 'string', 'pattern': PATTERN}}}


def parse(words: str) -> tuple[str, str, str] | None:
    """(command, cube, on) of a complete answer's words; None when the words are no allowed
    answer. The same cube twice ("stack red red") is no allowed answer."""
    parts = words.split()
    if words != ' '.join(parts):
        return None
    if len(parts) == 1 and parts[0] in SIMPLE:
        return SIMPLE[parts[0]], '', ''
    if parts == [NONE]:
        return UNKNOWN, '', ''
    if len(parts) not in (2, 3) or parts[0] != STACK_WORD or parts[1] not in CUBES:
        return None
    on = parts[2] if len(parts) == 3 else ''
    if on and (on not in CUBES or on == parts[1]):
        return None
    return STACK, parts[1], on


def complete(call: tuple[str, str, str]) -> bool:
    """Whether the call says everything the demo needs to act on it: a stack command without
    the cube to put the other one on does not."""
    return call[0] != STACK or bool(call[2])


def call_so_far(text: str) -> tuple[str, str, str] | None:
    """The call once the answer's text so far settles it; None before.

    The answer is a JSON string: an opening quote, the words, a closing quote.
    A command without parameters is settled by its word, which is one token
    and the beginning of no other answer. A stack command is settled by the
    closing quote: until then the second cube can still follow.
    """
    text = text.strip()
    if not text.startswith('"'):
        return None
    words = text[1:]
    if words.endswith('"'):
        return parse(words[:-1])
    word = words.strip()
    if word in SIMPLE or word == NONE:
        return parse(word)
    return None


def readable(call: tuple[str, str, str]) -> str:
    """A call as a person reads it: stack(cube: red, on: green)."""
    command, cube, on = call
    arguments = ', '.join('%s: %s' % pair for pair in (('cube', cube), ('on', on)) if pair[1])
    return '%s(%s)' % (command, arguments)
