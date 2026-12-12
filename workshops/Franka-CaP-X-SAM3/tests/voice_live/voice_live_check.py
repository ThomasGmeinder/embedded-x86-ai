"""The voice control against the real Gemma 4 on the NPU: typed sentences, then one speaker who
does not stop talking. No robot, no simulation.

After tests/test_live.py of the project listening_and_seeing, commit 1777151, for this workshop's
commands, and as a program of its own: it needs the NPU, so it is not among the unit tests.

Typed part: each sentence goes to Gemma as text, with the instructions and the answer shape of
the spoken path (gemma_robot_voice.ask_text). The first answer is also shown piece by piece, as
the server streams it: one piece is one token.

Spoken part: a stand-in microphone plays, in real time and in a synthetic voice (espeak-ng), a
speaker who says other things before, between and after the commands, with 0.25 s between
sentences: less than any end-of-speech silence. The sound goes through the real listen(): offset
removal, Silero, the rolling window, the quiet gate, the level raise and the requests to Gemma.
It is made as a quiet microphone with a constant offset delivers it.

Needs: scripts/setup.sh has run; FastFlowLM (flm) with gemma4e-flash:e4b; the NPU to
itself; libespeak-ng1. A missing piece is a setup failure; nothing is skipped.

    PYTHONPATH=src .venv/bin/python tests/voice_live/voice_live_check.py <folder for the server's log> [--typed N] [--no-spoken]

--typed N asks only the first N typed sentences; --no-spoken leaves the spoken part out (both for
measuring one unit before the whole check).

One line per unit: "typed k of n: ..." and, in the spoken part, one line per event of the
listener. Exit status: 0 every sentence gave its call; 1 at least one did not; 3 setup failure.
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path
from unittest import mock

from franka_capx_sam3.voice import commands, flm_server
from franka_capx_sam3.voice import gemma_robot_voice as voice

MODEL = 'gemma4e-flash:e4b'
NONE = ('unknown', '', '')
# (sentence, the call it must give). The sentences marked "example" stand word for word among the
# examples of the instructions (commands.PROMPT); the six others do not.
TYPED = [
    ('stack the red cube on the green cube', ('stack', 'red', 'green')),       # example
    ('put the green cube on top of the red cube', ('stack', 'green', 'red')),  # example
    ('place the red block on the green block', ('stack', 'red', 'green')),
    ('set the green one onto the red one', ('stack', 'green', 'red')),
    ('now stack green on red', ('stack', 'green', 'red')),
    ('give me a new scene', ('new_scene', '', '')),                            # example
    ('shuffle the cubes', ('new_scene', '', '')),                              # example
    ('stop the robot', ('stop', '', '')),                                      # example
    ('stack the red cube', ('stack', 'red', '')),                              # example
    ('the red cube is smaller than the green cube', NONE),
    ('do not put the red cube on the green cube', NONE),
    ('is the green cube on the red cube', NONE),
]
# (sentence, the call it must give or None: nothing may be delivered for it).
SPEECH = [
    ('so this is our new demo for the show', None),
    ('stack the red cube on the green cube', ('stack', 'red', 'green')),
    ('and as you can see it works rather well', None),
    ('give me a new scene', ('new_scene', '', '')),
    ('we trained it for a couple of weeks', None),
    ('put the green cube on the red cube', ('stack', 'green', 'red')),
    ('it does that every time', None),
    ('stop robot', ('stop', '', '')),
    ('that is all for today thank you', None),
]


def pieces_of_an_answer(config, sentence):
    """The answer to a typed sentence as the server streams it: the text of each piece."""
    pieces = []
    with urllib.request.urlopen(voice._request(config, sentence, 16), timeout=config.timeout_s) as response:
        for raw in response:
            line = raw.decode('utf-8')
            if line.startswith('data:') and line[5:].strip() != '[DONE]':
                piece = ((json.loads(line[5:]).get('choices') or [{}])[0].get('delta') or {}).get('content')
                if piece:
                    pieces.append(piece)
    return pieces


def typed_part(config, sentences):
    right = 0
    print('answer to %r, piece by piece: %r' % (sentences[0][0], pieces_of_an_answer(config, sentences[0][0])),
          flush=True)
    for index, (sentence, expected) in enumerate(sentences, 1):
        started = time.monotonic()
        try:
            call = voice.ask_text(config, sentence)
        except Exception as failure:  # an answer that is no command, or no answer: wrong, and said so
            call = None
            print('  the request failed: %s: %s' % (type(failure).__name__, failure), flush=True)
        seconds = time.monotonic() - started
        ok = call == expected
        right += ok
        print('typed %d of %d: %-46r -> %-28s in %.2f s: %s' % (
            index, len(sentences), sentence, 'no call' if call is None else commands.readable(call), seconds,
            'RIGHT' if ok else 'WRONG, expected ' + commands.readable(expected)), flush=True)
    print('TYPED: %d of %d sentences gave their call' % (right, len(sentences)), flush=True)
    return right == len(sentences)


def spoken_part(config):
    import sounddevice
    import synthetic_voice  # beside this file

    stop = threading.Event()
    sound, ends = synthetic_voice.monologue([sentence for sentence, _ in SPEECH])
    print('the spoken track is %.1f s long; it is played in real time' % (len(sound) / 2 / synthetic_voice.RATE),
          flush=True)
    Microphone = synthetic_voice.stand_in_microphone(sound, stop.set)  # the track's last frame ends the run
    events, delivered, show = [], [], voice.print_event

    def record(kind, **values):
        events.append((kind, time.monotonic() - Microphone.began, values))
        show(kind, **values)

    with mock.patch.object(sounddevice, 'RawInputStream', Microphone), \
            mock.patch.object(sounddevice, 'check_input_settings', lambda **_: None), \
            mock.patch.object(voice, 'print_event', record):
        voice.listen(voice.Config(base_url=config.base_url, model=MODEL, meter=False),
                     on_command=lambda decision: delivered.append((time.monotonic() - Microphone.began, decision)),
                     stop_event=stop)

    expected = [(end, call) for (_, call), end in zip(SPEECH, ends) if call]
    for (sentence, call), end in zip(SPEECH, ends):
        print('spoken until %6.2f s: %-40r %s' % (end, sentence, commands.readable(call) if call else '(no command)'))
    for at, decision in delivered:
        print('delivered at %6.2f s: %s  (%.2f s after its request began)' % (
            at, commands.readable(decision.call), decision.inference_s))
    calls = [decision.call for _, decision in delivered]
    # "stop" may come more than once: it is delivered every time Gemma returns it.
    once = [call for index, call in enumerate(calls) if call[0] != 'stop' or call not in calls[:index]]
    first = {}
    for at, decision in delivered:
        first.setdefault(decision.call, at)
    checks = [
        ('each command is delivered, in the order spoken, and nothing else is',
         once == [call for _, call in expected]),
        # ... except by less than a request's first token: half a sentence may already be the command.
        ('none is delivered more than 1 s before its last word or more than 8 s after it',
         all(call in first and end - 1.0 < first[call] < end + 8.0 for end, call in expected)),
        ('each command went out before its request was finished', all(not d.complete for _, d in delivered)),
        ('no answer was discarded', not [values for kind, _, values in events if kind == 'discarded']),
        ('every answer was delivered, a repeat, no command, or waited for the rest of its sentence',
         {values['delivery'] for kind, _, values in events if kind == 'early'}
         <= {'command', 'repeat', 'none', 'waiting'}),
    ]
    for name, ok in checks:
        print('%s: %s' % ('HOLDS' if ok else 'DOES NOT HOLD', name))
    right = sum(1 for end, call in expected if call in first)
    print('SPOKEN: %d of %d commands were delivered; delivered in all: %s' % (
        right, len(expected), [commands.readable(call) for call in calls]), flush=True)
    return all(ok for _, ok in checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path, help="where the server's log goes")
    parser.add_argument('--typed', type=int, default=len(TYPED), help='ask only the first N typed sentences')
    parser.add_argument('--no-spoken', dest='spoken', action='store_false')
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        server = flm_server.FlmServer(MODEL, args.folder / 'flm-server.log').start()
    except flm_server.SetupFailure as failure:
        print('SETUP FAILURE: %s' % failure, flush=True)
        return 3
    try:
        print('server ready %.1f s after its start, at %s; its log: %s' % (
            time.monotonic() - started, server.base_url, server.log_path), flush=True)
        config = voice.Config(base_url=server.base_url, model=MODEL, meter=False)
        print('warm-up request: %.2f s' % voice.warm_up(config), flush=True)
        ok = typed_part(config, TYPED[:args.typed])
        if args.spoken:
            ok = spoken_part(config) and ok
    finally:
        server.close()
    print('RESULT: %s' % ('every sentence gave its call' if ok else 'at least one sentence did not give its call'),
          flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
