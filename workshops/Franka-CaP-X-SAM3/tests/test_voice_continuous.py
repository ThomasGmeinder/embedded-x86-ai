"""RollingAudio and CommandFilter of the voice package: no server, no microphone.

Copied from tests/test_continuous.py of the project listening_and_seeing,
commit 1777151. Changed: the imports name this workshop's package, and
``load_tests`` at the end hands the test functions, which are written for
pytest there, to unittest, this workshop's test runner. The commands in the
tests are the reference's (pick_place and others): what is tested is the
filter, whatever the command is called. The stack command's own tests are in
test_voice_commands.py.
"""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from franka_capx_sam3.voice.continuous import AudioWindow, CommandFilter, RollingAudio  # noqa: E402

RATE = 16000
FRAME = b'\x01\x00' * (RATE * 20 // 1000)


def fed(audio, speech_flags, start=0.0):
    for index, is_speech in enumerate(speech_flags):
        audio.feed(bytes([index % 256]) * len(FRAME), is_speech, start + index * 0.02)


def test_the_newest_window_is_handed_out_once_speech_has_arrived():
    audio = RollingAudio(RATE, window_s=0.2, min_voice_ms=40)  # ten frames; two speech frames wake
    fed(audio, [False] * 12 + [True, True])
    window = audio.next_window()  # returns at once: the speech is there
    assert len(window.pcm) == 10 * len(FRAME)                   # the last ten frames, not more
    assert window.pcm[-len(FRAME):] == bytes([13]) * len(FRAME)  # ending with the newest one
    assert abs(window.end - 13 * 0.02) < 1e-9 and abs(window.start - (4 * 0.02 - 0.02)) < 1e-9


def test_the_wait_ends_on_new_speech_only_and_not_on_silence_or_a_click():
    audio = RollingAudio(RATE, window_s=0.2, min_voice_ms=40)
    fed(audio, [True, True])
    assert audio.next_window() is not None
    got, done = [], threading.Event()

    def ask():
        got.append(audio.next_window())
        done.set()

    threading.Thread(target=ask, daemon=True).start()
    fed(audio, [False] * 20 + [True], start=1.0)  # the old speech, silence and one speech frame (a click)
    assert not done.is_set()
    fed(audio, [True], start=2.0)  # the second speech frame: the wait ends on this feed
    assert done.wait(5) and abs(got[0].end - 2.0) < 1e-9


def test_close_ends_the_wait_and_reset_forgets_the_sound():
    audio = RollingAudio(RATE, window_s=0.2, min_voice_ms=40)
    fed(audio, [True, True])
    audio.reset()
    got, done = [], threading.Event()

    def ask():
        got.append(audio.next_window())
        done.set()

    threading.Thread(target=ask, daemon=True).start()
    assert not done.is_set()  # the speech before the reset wakes nothing
    audio.close()
    assert done.wait(5) and got == [None]
    assert audio.window_since(0.0) is None


def test_the_sound_since_a_moment_is_handed_out_at_once_as_far_as_the_history_holds_it():
    audio = RollingAudio(RATE, window_s=0.2, min_voice_ms=40, history_s=0.6)  # windows of 10 frames, 30 kept
    fed(audio, [True] * 40)
    first = audio.next_window()
    assert len(first.pcm) == 10 * len(FRAME)
    fed(audio, [False] * 5, start=40 * 0.02)  # silence after it: nothing new to wake on
    again = audio.window_since(first.start)   # still returns at once: from the same start to now
    assert len(again.pcm) == 15 * len(FRAME) and abs(again.start - first.start) < 1e-9
    assert abs(again.end - 44 * 0.02) < 1e-9
    upto = audio.window_since(first.start, first.end + 0.04)  # two frames more than the first window
    assert len(upto.pcm) == 12 * len(FRAME) and abs(upto.end - 41 * 0.02) < 1e-9
    assert len(audio.window_since(-1.0).pcm) == 30 * len(FRAME)  # no more than the history
    audio.reset()
    assert audio.window_since(first.start) is None               # an overflow threw the sound away
    assert audio.window_since(again.end) is None                 # nothing after the newest frame


def test_a_sentence_held_back_by_the_cut_is_handed_out_whole_after_its_pause_without_more_speech():
    import numpy as np
    from franka_capx_sam3.voice.gemma_robot_voice import up_to_last_pause
    frame = RATE * 20 // 1000
    loud = np.round(3000 * np.sin(2 * np.pi * 300 * np.arange(frame) / RATE)).astype('<i2').tobytes()
    quiet = bytes(2 * frame)
    audio = RollingAudio(RATE, window_s=3.0, min_voice_ms=40,
                         end_at_pause=lambda pcm: up_to_last_pause(pcm, RATE))
    clock = iter(range(10 ** 6))

    def say(pcm, frames, is_speech):
        for _ in range(frames):
            audio.feed(pcm, is_speech, next(clock) * 0.02)

    # A sentence (0.6 s), a pause (0.3 s), a second sentence (0.6 s), and 0.1 s after its last word
    # Gemma is free: the window is cut at the pause, the second sentence is not in it.
    say(loud, 30, True), say(quiet, 15, False), say(loud, 30, True), say(quiet, 5, False)
    first = audio.next_window()
    assert len(first.pcm) == 45 * len(loud) and abs(first.end - 44 * 0.02) < 1e-9  # the first sentence and its pause
    got, done = [], threading.Event()

    def ask():
        got.append(audio.next_window())
        done.set()

    threading.Thread(target=ask, daemon=True).start()
    # (0.1 s is five frames; four more make 0.18 s.)
    say(quiet, 4, False)   # 0.18 s after the last word: not yet a pause
    assert not done.is_set()
    say(quiet, 1, False)   # 0.2 s: the pause after the held-back sentence, and nobody has said more
    assert done.wait(5)
    assert len(got[0].pcm) == 85 * len(loud)  # both sentences, whole
    assert got[0].pcm[45 * len(loud):75 * len(loud)] == loud * 30
    # Nothing is held back now: silence alone wakes nothing.
    done.clear()
    threading.Thread(target=ask, daemon=True).start()
    say(quiet, 30, False)
    assert not done.is_set()
    audio.close()
    assert done.wait(5)


def test_a_window_that_holds_nothing_new_before_its_cut_is_not_handed_out_again():
    import numpy as np
    from franka_capx_sam3.voice.gemma_robot_voice import up_to_last_pause
    frame = RATE * 20 // 1000
    loud = np.round(3000 * np.sin(2 * np.pi * 300 * np.arange(frame) / RATE)).astype('<i2').tobytes()
    quiet = bytes(2 * frame)
    audio = RollingAudio(RATE, window_s=3.0, min_voice_ms=40,
                         end_at_pause=lambda pcm: up_to_last_pause(pcm, RATE))
    clock = iter(range(10 ** 6))

    def say(pcm, frames, is_speech):
        for _ in range(frames):
            audio.feed(pcm, is_speech, next(clock) * 0.02)

    say(loud, 30, True), say(quiet, 15, False), say(loud, 10, True)  # a sentence, a pause, the next one begins
    first = audio.next_window()
    assert len(first.pcm) == 45 * len(loud)  # cut at the pause
    got, done = [], threading.Event()

    def ask():
        got.append(audio.next_window())
        done.set()

    threading.Thread(target=ask, daemon=True).start()
    say(loud, 40, True)   # the speaker goes on, without a pause: a window now would end at the same cut
    assert not done.is_set()
    say(quiet, 15, False), say(loud, 5, True)  # a new pause, and speech after it: now there is something new
    assert done.wait(5)
    assert len(got[0].pcm) == 110 * len(loud) and got[0].end > first.end  # up to the new pause
    audio.close()


def test_the_first_syllable_of_a_sentence_wakes_nothing_its_pause_or_enough_speech_does():
    audio = RollingAudio(RATE, window_s=3.0, min_voice_ms=100, pause_ms=200, enough_speech_ms=1000)
    got, done = [], threading.Event()

    def ask():
        got.append(audio.next_window())
        done.set()

    threading.Thread(target=ask, daemon=True).start()
    fed(audio, [False] * 20 + [True] * 30)             # 0.6 s of a sentence: Gemma is idle, and still nothing is sent
    assert not done.is_set()
    fed(audio, [False] * 9, start=50 * 0.02)           # 0.18 s after its last word: not yet a pause
    assert not done.is_set()
    fed(audio, [False], start=59 * 0.02)               # 0.2 s: the sentence and its pause are handed out
    assert done.wait(5) and abs(got[0].end - 59 * 0.02) < 1e-9
    assert len(got[0].pcm) == 60 * len(FRAME)          # everything so far, the whole sentence in it

    # After a silence, someone who talks on without a pause: enough talk ends the wait too.
    done.clear()
    threading.Thread(target=ask, daemon=True).start()
    fed(audio, [False] * 50 + [True] * 49, start=2.0)  # a second of silence, then 0.98 s of speech
    assert not done.is_set()
    fed(audio, [True], start=2.0 + 99 * 0.02)          # 1 s of talk
    assert done.wait(5) and abs(got[1].end - (2.0 + 99 * 0.02)) < 1e-9
    audio.close()


def test_a_sentence_soon_after_another_is_not_held_back():
    audio = RollingAudio(RATE, window_s=3.0, min_voice_ms=100, pause_ms=200, enough_speech_ms=1000)
    fed(audio, [True] * 30 + [False] * 10)             # a sentence and its pause, in a quiet room
    assert audio.next_window() is not None
    got, done = [], threading.Event()

    def ask():
        got.append(audio.next_window())
        done.set()

    threading.Thread(target=ask, daemon=True).start()
    fed(audio, [False] * 20 + [True] * 4, start=40 * 0.02)   # 0.6 s later the next one begins: no silence between
    assert not done.is_set()
    fed(audio, [True], start=64 * 0.02)                # 100 ms of it: sent at once, as without the setting
    assert done.wait(5)
    audio.close()


def test_where_the_talk_never_stops_every_bit_of_new_speech_ends_the_wait_as_without_the_setting():
    audio = RollingAudio(RATE, window_s=3.0, min_voice_ms=100, pause_ms=200, enough_speech_ms=1000)
    # Talk that the detector takes for speech only now and then (a quiet second voice): three
    # frames of speech, five without, on and on. No gap is a pause, so the talk goes on.
    talk = ([True] * 3 + [False] * 5) * 10      # 1.6 s, of which 0.6 s count as speech
    fed(audio, talk)
    first = audio.next_window()                  # at once: the talk has gone on for more than a second
    assert first is not None
    got, done = [], threading.Event()

    def ask():
        got.append(audio.next_window())
        done.set()

    threading.Thread(target=ask, daemon=True).start()
    fed(audio, [True] * 3 + [False] * 5 + [True], start=1.6)   # 80 ms of new speech: not yet
    assert not done.is_set()
    fed(audio, [True], start=1.6 + 9 * 0.02)                   # 100 ms: sent, though far less than a second is new
    assert done.wait(5)
    audio.close()


def test_a_click_followed_by_silence_still_wakes_nothing_with_enough_speech_set():
    audio = RollingAudio(RATE, window_s=3.0, min_voice_ms=100, pause_ms=200, enough_speech_ms=1000)
    got, done = [], threading.Event()

    def ask():
        got.append(audio.next_window())
        done.set()

    threading.Thread(target=ask, daemon=True).start()
    fed(audio, [True] * 4 + [False] * 50)              # 80 ms of sound, then a second of silence
    assert not done.is_set()
    audio.close()
    assert done.wait(5) and got == [None]


def window(start, end):
    return AudioWindow('w', b'', RATE, start, end)


def test_a_command_is_delivered_once_while_windows_overlap_and_again_after():
    calls, learn = CommandFilter(), ('learn_stack', '', '')
    assert calls.judge(learn, window(0, 3)) == 'command'
    assert calls.judge(learn, window(1, 4)) == 'repeat'      # begins before the delivering window ended
    assert calls.judge(('unknown', '', ''), window(2, 5)) == 'none'
    assert calls.judge(learn, window(2.9, 5.9)) == 'repeat'  # still overlaps the delivering window
    assert calls.judge(learn, window(3, 6)) == 'command'     # no longer holds that sound: said again
    assert calls.judge(('rebuild_stack', '', ''), window(3.5, 6.5)) == 'command'  # another command


def test_a_command_with_arguments_is_delivered_when_the_next_answer_gives_the_same_call():
    calls = CommandFilter()
    half, whole = ('pick_place', 'red cube', ''), ('pick_place', 'red cube', 'box')
    assert calls.judge(half, window(0, 3)) == 'pending'      # the window ended in the middle of the sentence
    assert calls.judge(whole, window(0, 5)) == 'pending'     # other arguments: not the same call
    assert calls.judge(whole, window(0, 7)) == 'command'     # twice in a row
    # What is left of the sentence in later windows gives other arguments: held back by the command's name.
    assert calls.judge(('pick_place', 'cube', 'box'), window(4, 7.5)) == 'repeat'
    assert calls.judge(('pick_place', 'cube', 'box'), window(5, 8)) == 'repeat'
    # An answer in between ends the pending call.
    assert calls.judge(whole, window(8, 11)) == 'pending'
    assert calls.judge(('unknown', '', ''), window(8, 12)) == 'none'
    assert calls.judge(whole, window(9, 12)) == 'pending'


def test_a_pick_command_without_a_place_waits_when_the_speaker_went_on_and_the_whole_sentence_takes_its_place():
    calls = CommandFilter(confirm=(), extend=('pick_place',))
    half, whole = ('pick_place', 'small red cube', ''), ('pick_place', 'small red cube', 'box')
    cut = AudioWindow('w', b'', RATE, 0.0, 1.8, cut=True)      # the speaker went on after this window
    assert calls.judge(half, cut) == 'waiting' and calls.waiting_since() == 0.0
    # The next window is asked about from the first one's start; its answer is the whole sentence.
    assert calls.released_by(whole) is None
    assert calls.judge(whole, window(0.0, 3.6)) == 'command' and calls.waiting_since() is None
    assert calls.judge(whole, window(1.0, 4.0)) == 'repeat'   # and it is delivered once


def test_a_waiting_pick_command_is_delivered_after_all_when_the_sentence_went_on_as_something_else():
    calls = CommandFilter(confirm=(), extend=('pick_place',))
    half = ('pick_place', 'ball', '')
    cut = AudioWindow('w', b'', RATE, 0.0, 1.5, cut=True)
    assert calls.judge(half, cut) == 'waiting'
    released = calls.released_by(('unknown', '', ''))          # what followed was other talk
    assert released == (half, cut) and calls.waiting_since() is None
    assert calls.judge(('unknown', '', ''), window(0.0, 3.5)) == 'none'
    assert calls.judge(half, window(1.0, 4.0)) == 'repeat'     # it counts as delivered from its own window


def test_a_pick_command_without_a_place_followed_by_a_pause_is_delivered_at_once_and_only_one_answer_is_waited_for():
    calls = CommandFilter(confirm=(), extend=('pick_place',))
    half = ('pick_place', 'ball', '')
    assert calls.judge(half, window(0, 3)) == 'command'        # the window was not cut: nobody went on
    again = AudioWindow('w', b'', RATE, 5.0, 6.5, cut=True)
    assert calls.judge(half, again) == 'waiting'
    still_cut = AudioWindow('w', b'', RATE, 5.0, 8.0, cut=True)
    assert calls.released_by(half) is None
    assert calls.judge(half, still_cut) == 'command'           # the second answer is delivered, cut or not


def test_the_sound_from_an_earlier_start_is_put_in_front_of_a_window_without_changing_what_comes_next():
    audio = RollingAudio(RATE, window_s=0.2, min_voice_ms=40, history_s=0.6)  # windows of 10 frames, 30 kept
    fed(audio, [True] * 20)
    first = audio.next_window()                                 # frames 10 to 19
    fed(audio, [True] * 10, start=20 * 0.02)
    second = audio.next_window()                                # frames 20 to 29
    whole = audio.from_start(first.start, second)
    assert len(whole.pcm) == 20 * len(FRAME) and whole.pcm == first.pcm + second.pcm
    assert abs(whole.start - first.start) < 1e-9 and whole.end == second.end and whole.id == second.id
    assert audio.from_start(second.start, second) is second    # nothing earlier asked for: the window itself
    assert len(audio.from_start(-1.0, second).pcm) == 30 * len(FRAME)  # no more than the history holds


def test_stop_is_delivered_every_time():
    calls, stop = CommandFilter(), ('stop', '', '')
    assert calls.judge(stop, window(0, 3)) == calls.judge(stop, window(1, 4)) == 'command'


def load_tests(loader, tests, pattern):
    """The test functions above, in the order they are written, as unittest tests."""
    return unittest.TestSuite(unittest.FunctionTestCase(function, description=name)
                              for name, function in list(globals().items())
                              if name.startswith('test_') and callable(function))
