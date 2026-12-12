"""voice/gemma_robot_voice without FastFlowLM and without a microphone: the pure steps of the
capture path, the reading of Gemma's answer, and the request itself against a stand-in server
on a real loopback socket.

The first two classes are tests/test_units.py of the project listening_and_seeing, commit
1777151, written for unittest (this workshop's test runner) and, where an answer is read, for
this workshop's words. The third class is this workshop's: it proves what is sent and how the
answer is read; that Gemma understands a sentence is proven only by the live test.
"""
import base64
import io
import json
import sys
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from franka_capx_sam3.voice import commands  # noqa: E402
from franka_capx_sam3.voice.gemma_robot_voice import (  # noqa: E402
    AUDIO_INSTRUCTION, AudioWindow, Config, Decision, OffsetRemover, ask_text, at_level, dbfs, foreground,
    from_first_pause, infer, read_answer, up_to_last_pause, warm_up, wav_bytes,
)


class CapturePathTest(unittest.TestCase):
    def test_the_microphones_constant_offset_is_taken_out_and_the_speech_is_left(self):
        for rate in (16000, 48000):
            with self.subTest(rate=rate):
                frame = rate * 20 // 1000
                time_s = np.arange(rate) / rate
                tone = 2000 * np.sin(2 * np.pi * 300 * time_s)  # in the range of speech
                samples = np.round(tone + 1028).astype('<i2')  # a microphone whose samples lie around +1028
                frames = [samples[i:i + frame].tobytes() for i in range(0, rate, frame)]
                remover = OffsetRemover(rate)
                cleaned = np.concatenate([np.frombuffer(remover.feed(f), '<i2') for f in frames]).astype(float)
                self.assertLess(abs(cleaned[rate // 2:].mean()), 2)  # the offset is gone
                self.assertLess(abs(np.abs(cleaned[rate // 2:]).max() - 2000), 30)  # the tone is as loud as it was
                self.assertLess(np.abs(cleaned[:frame]).max(), 2100)  # no thump: it starts settled on the first sample
                # Silence with the offset reads as silence, not as -30 dBFS; and again after a reset.
                quiet = OffsetRemover(rate)
                offset_only = np.full(frame, 1028, '<i2').tobytes()
                self.assertGreater(dbfs(offset_only), -31)
                self.assertLess(dbfs(quiet.feed(offset_only)), -90)
                quiet.reset()
                self.assertLess(dbfs(quiet.feed(np.full(frame, -500, '<i2').tobytes())), -90)

    def test_a_window_is_sent_at_a_fixed_level_and_silence_is_not_blown_up(self):
        time_s = np.arange(16000) / 16000
        speech = np.round(300 * np.sin(2 * np.pi * 300 * time_s)).astype('<i2')  # quiet: about -40 dBFS
        loud = np.frombuffer(at_level(speech.tobytes(), 0.5, 100), '<i2')
        self.assertLess(abs(int(np.abs(loud).max()) - 16384), 200)  # half of full scale
        capped = np.frombuffer(at_level(speech.tobytes(), 0.5, 20), '<i2')
        self.assertLess(abs(int(np.abs(capped).max()) - 6000), 20)  # the gain has a ceiling
        clicked = speech.copy()
        clicked[100] = 32000  # one click does not set the scale; it is clipped
        out = np.frombuffer(at_level(clicked.tobytes(), 0.5, 100), '<i2')
        self.assertLess(abs(int(np.abs(out[200:]).max()) - 16384), 400)
        self.assertEqual(out[100], 32767)
        self.assertEqual(at_level(bytes(640), 0.5, 20), bytes(640))
        self.assertEqual(at_level(b'', 0.5, 20), b'')

    def test_what_is_much_quieter_than_the_loud_speech_of_a_window_is_silenced(self):
        time_s = np.arange(16000) / 16000
        tone = np.sin(2 * np.pi * 300 * time_s)
        talk, command = np.round(300 * tone).astype('<i2'), np.round(3000 * tone).astype('<i2')  # 20 dB apart
        window = np.concatenate([talk, command, talk]).tobytes()  # 1 s of each
        out = np.frombuffer(foreground(window, 16000, 8), '<i2').reshape(-1, 320)
        kept = np.abs(out).max(axis=1) > 0
        self.assertTrue(kept[50:100].all())                           # the command stays, whole
        self.assertFalse(kept[:44].any() or kept[106:].any())         # the talk is gone, but for 100 ms beside the command
        self.assertTrue(kept[45:50].all() and kept[100:105].all())
        self.assertTrue(np.array_equal(out[50:100].reshape(-1), command))  # and it is not changed
        # Talk alone is the loudest there is: it stays. A gate of 0 changes nothing.
        alone = talk.tobytes()
        self.assertEqual(foreground(alone, 16000, 8), alone)
        self.assertEqual(foreground(window, 16000, 0), window)
        self.assertEqual(foreground(b'', 16000, 8), b'')

    def test_a_window_is_sent_up_to_the_loud_speakers_last_pause(self):
        tone = np.sin(2 * np.pi * 300 * np.arange(16000) / 16000)
        loud, talk = np.round(3000 * tone).astype('<i2'), np.round(300 * tone).astype('<i2')  # 20 dB apart
        soft = np.round(950 * tone).astype('<i2')  # 10 dB under the loud speech: an unstressed syllable

        def cut(*parts):  # (samples, seconds) one after the other -> seconds of the window that are sent
            window = np.concatenate([samples[:int(seconds * 16000)] for samples, seconds in parts]).tobytes()
            sent = up_to_last_pause(window, 16000)
            self.assertTrue(window.startswith(sent))
            return len(sent) / 2 / 16000

        # A sentence, a pause of 0.24 s (background talk goes on in it), the beginning of the next
        # sentence: sent up to the end of the pause.
        self.assertAlmostEqual(cut((loud, 1.0), (talk, 0.24), (loud, 0.6)), 1.24)
        # The last pause counts, not an earlier one.
        self.assertAlmostEqual(cut((loud, 0.6), (talk, 0.24), (loud, 0.6), (talk, 0.24), (loud, 0.4)), 1.68)
        # A dip shorter than 200 ms is inside a word, and a quiet syllable is no pause: no cut. No pause: no cut.
        self.assertAlmostEqual(cut((loud, 1.0), (talk, 0.1), (loud, 0.6)), 1.7)
        self.assertAlmostEqual(cut((loud, 1.0), (soft, 0.4), (loud, 0.6)), 2.0)
        self.assertAlmostEqual(cut((loud, 1.0),), 1.0)
        # The window ends in a pause (the speaker has stopped): sent whole.
        self.assertAlmostEqual(cut((loud, 1.0), (talk, 0.5)), 1.5)
        # Less than half a second would be left: sent whole.
        self.assertAlmostEqual(cut((loud, 0.2), (talk, 0.24), (loud, 1.0)), 1.44)
        window = np.concatenate([loud, talk[:4000], loud[:8000]]).tobytes()
        self.assertEqual(up_to_last_pause(window, 16000, 0), window)
        self.assertEqual(up_to_last_pause(b'', 16000), b'')

    def test_a_window_that_begins_inside_speech_is_sent_from_its_first_pause(self):
        tone = np.sin(2 * np.pi * 300 * np.arange(32000) / 16000)
        loud, talk = np.round(3000 * tone).astype('<i2'), np.round(300 * tone).astype('<i2')  # 20 dB apart

        def sent_from(*parts):  # (samples, seconds) one after the other -> the second from which the window is sent
            window = np.concatenate([samples[:int(seconds * 16000)] for samples, seconds in parts]).tobytes()
            sent = from_first_pause(window, 16000)
            self.assertTrue(window.endswith(sent))
            return (len(window) - len(sent)) / 2 / 16000

        # The tail of a sentence (0.18 s), a pause of 0.24 s, the command: sent from the middle of the pause's first 0.2 s.
        self.assertAlmostEqual(sent_from((loud, 0.18), (talk, 0.24), (loud, 1.6)), 0.18 + 0.1)
        # It begins in a pause, or holds no pause: sent whole.
        self.assertEqual(sent_from((talk, 0.3), (loud, 1.0), (talk, 0.3), (loud, 1.0)), 0)
        self.assertEqual(sent_from((loud, 2.0),), 0)
        # Only a pause at its end, or less than half a second after the pause: sent whole.
        self.assertEqual(sent_from((loud, 1.5), (talk, 0.6)), 0)
        self.assertEqual(sent_from((loud, 1.0), (talk, 0.24), (loud, 0.3)), 0)
        self.assertEqual(from_first_pause(b'', 16000), b'')

    def test_the_settings_refuse_what_cannot_work(self):
        config = Config()
        self.assertEqual((config.min_dbfs, config.window_s, config.quiet_gate_db), (-60.0, 3.0, 8.0))
        for gone in ('end_silence_ms', 'pre_roll_ms', 'hop_s', 'cooldown_s', 'heard'):  # nothing waits for silence or a clock
            self.assertFalse(hasattr(config, gone))
        for wrong in ({'sample_rate': 44100}, {'window_s': 30}, {'window_s': 0.5},
                      {'min_voice_ms': 0}, {'min_dbfs': 5}, {'vad_threshold': 1.0}, {'quiet_gate_db': -1},
                      {'sent_peak': 0}, {'most_gain': 0.5}, {'max_age_s': 0}, {'window_s': 1.01}):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                Config(**wrong)

    def test_a_48_khz_window_is_sent_as_16_khz(self):
        window = AudioWindow('id', np.zeros(48000, '<i2').tobytes(), 48000, 0.0, 1.0)
        with wave.open(io.BytesIO(wav_bytes(window))) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getnframes()), (16000, 1, 16000))


def sse(*tokens, done=True):
    """An answer as the server writes it: one event per token, then the end."""
    lines = []
    for token in tokens:
        lines += [b'data: ' + json.dumps({'choices': [{'delta': {'content': token}}]}).encode(), b'']
    lines += [b'data: ' + json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]}).encode(), b'']
    return lines + ([b'data: [DONE]', b''] if done else [])


class ReadAnswerTest(unittest.TestCase):
    def call_and_its_moment(self, *tokens):
        """(the call, the number of the token after which the call was announced)."""
        lines = []
        for token in tokens:
            lines += [b'data: ' + json.dumps({'choices': [{'delta': {'content': token}}]}).encode(), b'']
        lines += [b'data: [DONE]', b'']
        consumed, announced = [], []

        def counting():
            for line in lines:
                consumed.append(line)
                yield line

        call = read_answer(counting(), lambda settled: announced.append((settled, len(consumed) // 2 + 1)))
        self.assertEqual(len(announced), 1)  # the call comes once
        self.assertEqual(announced[0][0], call)
        return call, announced[0][1]

    def test_a_command_without_parameters_comes_on_its_word_before_the_closing_quote(self):
        self.assertEqual(self.call_and_its_moment('"', 'stop', '"'), (('stop', '', ''), 2))
        self.assertEqual(self.call_and_its_moment('"', 'new', '"'), (('new_scene', '', ''), 2))
        self.assertEqual(self.call_and_its_moment('"none"'), (('unknown', '', ''), 1))

    def test_a_stack_command_comes_on_the_closing_quote_until_then_the_second_cube_can_follow(self):
        self.assertEqual(self.call_and_its_moment('"', 'stack', ' red', ' green', '"'),
                         (('stack', 'red', 'green'), 5))
        self.assertEqual(self.call_and_its_moment('"', 'stack', ' green', ' red', '"'),
                         (('stack', 'green', 'red'), 5))
        self.assertEqual(self.call_and_its_moment('"', 'stack', ' red', '"'), (('stack', 'red', ''), 4))

    def test_an_answer_that_ends_early_or_turns_into_another_or_is_an_error_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'No command in the answer'):
            read_answer(sse('"', 'stack', ' red'))  # the answer ended before its call was settled
        with self.assertRaisesRegex(ValueError, 'another than announced'):
            read_answer(sse('"', 'stop', ' it', '"'))  # announced as stop, completed as something else
        with self.assertRaisesRegex(ValueError, 'No command in the answer'):
            read_answer(sse('"', 'stack', ' red', ' red', '"'))  # the same cube twice is no command
        with self.assertRaisesRegex(RuntimeError, 'no model'):
            read_answer([b'data: {"error": "no model"}', b''])


class StandInServer:
    """Answers every POST with the given tokens as an event stream, on a loopback socket of its
    own, and keeps what was asked. Not FastFlowLM: it proves the request and the reading only."""

    def __init__(self, tokens, content_type='text/event-stream'):
        asked = self.asked = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                asked.append((self.path, dict(self.headers), json.loads(body)))
                answer = b'\n'.join(sse(*tokens)) + b'\n'
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.config = Config(base_url='http://127.0.0.1:%d/v1' % self.server.server_address[1], timeout_s=5.0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


class RequestTest(unittest.TestCase):
    def server(self, *tokens, **settings):
        server = StandInServer(tokens, **settings)
        self.addCleanup(server.close)
        return server

    def asked_once(self, server):
        self.assertEqual(len(server.asked), 1)
        path, headers, payload = server.asked[0]
        self.assertEqual(path, '/v1/chat/completions')
        self.assertEqual(headers['Accept'], 'text/event-stream')
        # The answer is held to the allowed words, streamed, without thinking, and short.
        self.assertEqual({key: payload[key] for key in ('model', 'stream', 'think', 'temperature', 'max_tokens')},
                         {'model': 'gemma4e-flash:e4b', 'stream': True, 'think': False, 'temperature': 0,
                          'max_tokens': 16})
        self.assertEqual(payload['response_format'], commands.response_format())
        system, user = payload['messages']
        self.assertEqual(system, {'role': 'system', 'content': commands.PROMPT})
        self.assertEqual(user['role'], 'user')
        return user['content']

    def test_a_typed_sentence_is_asked_with_the_same_instructions_and_answer_shape(self):
        server = self.server('"', 'stack', ' green', ' red', '"')
        self.assertEqual(ask_text(server.config, 'put the green cube on the red cube'), ('stack', 'green', 'red'))
        self.assertEqual(self.asked_once(server), 'put the green cube on the red cube')

    def test_a_window_of_sound_is_sent_as_a_16_khz_wav_and_the_call_is_announced_before_the_decision(self):
        server = self.server('"', 'stack', ' red', ' green', '"')
        tone = np.round(3000 * np.sin(2 * np.pi * 300 * np.arange(16000) / 16000)).astype('<i2')
        window = AudioWindow('w1', tone.tobytes(), 16000, 10.0, 11.0)
        announced = []
        decision = infer(server.config, window, lambda call, seconds: announced.append((call, seconds)))
        self.assertIsInstance(decision, Decision)
        self.assertEqual(decision.call, ('stack', 'red', 'green'))
        self.assertIs(decision.window, window)  # the window as it was captured, not as it was sent
        self.assertTrue(decision.complete)
        self.assertEqual([call for call, _ in announced], [('stack', 'red', 'green')])
        self.assertGreaterEqual(announced[0][1], 0.0)
        self.assertLessEqual(announced[0][1], decision.inference_s)
        text, sound = self.asked_once(server)
        self.assertEqual(text, {'type': 'text', 'text': AUDIO_INSTRUCTION})
        self.assertEqual(sound['type'], 'input_audio')
        self.assertEqual(sound['input_audio']['format'], 'wav')
        with wave.open(io.BytesIO(base64.b64decode(sound['input_audio']['data']))) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()),
                             (16000, 1, 2, 16000))

    def test_the_warm_up_is_one_request_whose_answer_is_read_to_its_end(self):
        server = self.server('"', 'none', '"')
        self.assertGreaterEqual(warm_up(server.config), 0.0)
        self.assertEqual(self.asked_once(server), 'hello')

    def test_an_answer_that_is_no_event_stream_is_refused(self):
        server = self.server('"', 'stop', '"', content_type='application/json')
        window = AudioWindow('w1', bytes(32000), 16000, 0.0, 1.0)
        with self.assertRaisesRegex(ValueError, 'did not return an SSE text stream'):
            infer(server.config, window)


if __name__ == '__main__':
    unittest.main()
