"""Hands-free robot commands with FastFlowLM Gemma audio input, without an end-of-speech event.

Copied from gemma_robot_voice.py of the project listening_and_seeing, commit
1777151. Changed in this workshop: commands and continuous are imported from
this package; the commands are the cube-stacking demo's (commands.py), so the
command that can wait for the rest of its sentence is "stack"; ``ask_text``
is added for a typed sentence; ``listen`` takes two more callbacks, for a
program that shows the microphone itself (``on_frame``: the level of every
frame and whether it counts as speech; ``on_event``: the events in the place
of the JSON lines on stdout); this text names the workshop's setup script
and its commands. ``talking_url`` is the reference's hook for its voice-first
proxy, which this workshop does not have: it stays None here. The
measurements in the comments are the reference's.

Ubuntu / Strix Halo setup, from the workshop folder:
  sudo apt install libportaudio2
  bash scripts/setup.sh
  flm pull gemma4e-flash:e4b
  flm serve gemma4e-flash:e4b --pmode turbo
The Silero VAD model must exist as silero_vad.onnx beside this file;
scripts/setup.sh downloads it.
In another terminal:
  PYTHONPATH=src .venv/bin/python -m franka_capx_sam3.voice.gemma_robot_voice --list-devices
  PYTHONPATH=src .venv/bin/python -m franka_capx_sam3.voice.gemma_robot_voice --device 2

Made for a trade-show floor, where someone is always talking: nothing waits
for the speaker to stop. The microphone is read continuously. Gemma answers
one request at a time, and the moment it has finished one it gets the newest
--window-s seconds of sound, as long as speech has arrived that no earlier
window held. In a quiet room no request is sent; while people talk the
requests follow each other without a gap. One exception keeps a request from
being wasted: when someone begins to speak after a second of silence, the
first window waits for the speaker's next short pause, or for
--enough-speech-ms of talk, so that it holds more than the first syllable.

Before anything else a constant offset is taken out of the microphone's
samples (some microphones deliver samples around +1000 instead of 0). The
streaming Silero VAD (a small neural network, MIT licensed) and a level gate
in dBFS decide whether a frame is speech; that only decides whether there is
something to send. A window is sent with everything silenced that is much
quieter than its loudest speech (--quiet-gate-db: talk in the background),
and raised to a fixed level: Gemma hears quiet sound worse.

The commands are those of the cube-stacking demo. Gemma answers with the
fewest tokens that say one (commands.py): a line of plain words such as
"stop", "new" or "stack red green", held to the allowed words by a JSON
schema, because it writes only about 15 tokens a second. The cubes are a
closed list (red, green). Gemma's answer streams back. A command is
delivered the moment it is settled ("early" event): a command without
parameters by its word, a stack command by the end of the answer.

Overlapping windows hold the same sentence several times, and a window can
end in the middle of a sentence. continuous.CommandFilter decides what is
delivered: a command once per spoken sentence ("repeat" event otherwise),
"stop" every time. A window is sent only up to the loud speaker's last short
pause, so that it does not end inside a sentence; what follows the pause is
in the next window. A stack command without the cube to put the other one on,
from a window after which the speaker went on ("stack the red cube", pause,
"on the green cube"), is not delivered at once ("waiting"): the next window is
asked about with the sound from that window's start, and its answer is
delivered.

Console: JSON events on stdout; voice meter and status on stderr.
Import: listen(Config(), on_command=your_callback, stop_event=threading.Event())
The callback receives a Decision; enqueue it into your application and enforce
task-state readiness there. No robot actions are executed by this script.
listen() blocks; the callback runs on its caller's thread and must not block.

If your microphone requires 48 kHz, use --sample-rate 48000. Windows are
resampled to 16 kHz before submission. No audio is saved to disk.

API reference: https://fastflowlm.com/docs/instructions/server/openapi/
"""
from __future__ import annotations

import argparse
from array import array
import base64
from dataclasses import dataclass
import importlib.util
import io
import json
import logging
import math
import os
import queue
import sys
import threading
import time
from typing import Callable
import urllib.request
import wave

from . import commands
from .continuous import FRAME_MS, AudioWindow, CommandFilter, RollingAudio

LOG = logging.getLogger('gemma_robot_voice')
OUTPUT_LOCK = threading.Lock()
OFFSET_CORNER_HZ = 13   # corner of the high-pass that removes the microphone's offset; far below speech
VAD_RATE = 16000       # Silero model input rate; capture rates must be multiples
VAD_CHUNK = 512        # Model inference chunk in samples (32 ms at 16 kHz)
VAD_CONTEXT = 64       # Samples of context prepended to each inference chunk
AUDIO_INSTRUCTION = 'Classify the spoken robot instruction in this audio.'  # the reference's


@dataclass(frozen=True)
class Config:
    base_url: str = 'http://127.0.0.1:52625/v1'
    model: str = 'gemma4e-flash:e4b'
    device: int | str | None = None
    sample_rate: int = 16000
    # A frame quieter than this is not speech, whatever the VAD says; of the sound with the
    # microphone's offset taken out. -60 leaves the decision to the VAD.
    min_dbfs: float = -60.0
    vad_threshold: float = 0.5
    vad_model: str | None = None
    # The newest sound Gemma gets each time. 3 s: Gemma follows the speech a window begins
    # with, so a shorter window loses fewer commands to other people's talk (measured: with
    # a second voice 20 dB under the command a 5 s window lost 3 of 4 commands, a 3 s window
    # 1 of 4). A longer window is not slower: 0.95 s to the first token at 2 s and at 6 s.
    window_s: float = 3.0
    min_voice_ms: int = 100      # less new speech than this (a click) sends nothing
    # When someone begins to speak in a quiet room, the first window is sent when the speaker's
    # next short pause has come, or when the talk has gone on this long. Sent at once, a window
    # taken while Gemma is idle holds the first syllable of a sentence only, and the sentence then
    # waits for that request's end. Longer than a short command; where someone always talks it
    # changes nothing (continuous.RollingAudio).
    enough_speech_ms: int = 2500
    # What is quieter than the window's loud speech by more than this is silenced before the
    # window is sent: talk in the background. 0 turns it off.
    quiet_gate_db: float = 8.0
    sent_peak: float = 0.5       # a window is sent with its loud samples at this share of full scale,
    most_gain: float = 20.0      # raised by this factor at most
    # Where to say that someone is talking and that the talk has ended (a second of silence):
    # the voice-first proxy's address for it (voice_first.py of the reference), which lets no other request to
    # the model through while someone talks. None: nobody is told.
    talking_url: str | None = None
    max_age_s: float = 10.0      # an answer for sound older than this is discarded
    timeout_s: float = 30.0
    meter: bool = True

    def __post_init__(self):
        if self.sample_rate not in (16000, 32000, 48000):
            raise ValueError('sample_rate must be 16000, 32000, or 48000')
        if not 1 <= self.window_s <= 9:
            # 9 s of sound is 225 of the flash model's 1,024 tokens, beside the instructions
            # (750 tokens for the reference's instructions).
            raise ValueError('Require 1 <= window_s <= 9')
        if not 0 < self.min_voice_ms <= self.enough_speech_ms <= self.window_s * 1000:
            raise ValueError('Require 0 < min_voice_ms <= enough_speech_ms <= one window')
        if not -100 <= self.min_dbfs <= 0 or not 0 < self.vad_threshold < 1:
            raise ValueError('Invalid level threshold or VAD threshold')
        if not 0 < self.sent_peak <= 1 or self.most_gain < 1 or self.quiet_gate_db < 0:
            raise ValueError('Invalid sent level, gain or quiet gate')
        if self.max_age_s <= 0 or self.timeout_s <= 0:
            raise ValueError('Invalid age or timeout')
        if abs(self.window_s * 1000 / FRAME_MS - round(self.window_s * 1000 / FRAME_MS)) > 1e-6:
            raise ValueError('window_s must be a multiple of 20 ms')


@dataclass(frozen=True)
class Decision:
    command: str
    object: str  # for "stack": the colour of the cube that is moved
    place: str   # for "stack": the colour of the cube it is put on; empty when it was not said
    window: AudioWindow
    inference_s: float
    # False: the command's part of the answer is written and the rest is not read yet;
    # inference_s is the time to that moment.
    complete: bool = True

    @property
    def call(self) -> tuple[str, str, str]:
        return self.command, self.object, self.place


def dbfs(pcm: bytes) -> float:
    values = array('h', pcm)  # native little-endian on the target AMD x86 machine
    rms = math.sqrt(sum(x*x for x in values) / max(1, len(values)))
    return 20 * math.log10(max(rms / 32768, 1e-6))


class OffsetRemover:
    """Take a constant offset out of the microphone's samples, frame after frame.

    Some microphones deliver samples around a constant instead of around 0
    (measured on a Strix Halo laptop's built-in microphone: +1028, which alone
    reads -30 dBFS while the room is at -60). With the offset in, every frame
    reads about that level whatever is said, so a level gate never closes, and
    the offset is in the sound the VAD and Gemma get. A first-order high-pass
    with its corner at OFFSET_CORNER_HZ; it starts settled on the first sample,
    so there is no thump.
    """

    def __init__(self, sample_rate: int):
        from scipy.signal import lfilter, lfilter_zi
        self._lfilter, self._lfilter_zi = lfilter, lfilter_zi
        self._b = (1.0, -1.0)
        self._a = (1.0, -(1.0 - 2 * math.pi * OFFSET_CORNER_HZ / sample_rate))
        self._state = None

    def reset(self):
        """Settle anew on the next first sample, after a discontinuity."""
        self._state = None

    def feed(self, pcm: bytes) -> bytes:
        import numpy as np
        samples = np.frombuffer(pcm, dtype='<i2').astype(np.float64)
        if self._state is None:
            self._state = self._lfilter_zi(self._b, self._a) * samples[0]
        cleaned, self._state = self._lfilter(self._b, self._a, samples, zi=self._state)
        return np.clip(np.rint(cleaned), -32768, 32767).astype('<i2').tobytes()


def _loud_frames(pcm: bytes, sample_rate: int, gate_db: float):
    """(the samples as whole 20 ms frames, which of them are within gate_db of the loud speech)."""
    import numpy as np
    frame = sample_rate * FRAME_MS // 1000
    samples = np.frombuffer(pcm, dtype='<i2')
    whole = len(samples) // frame
    frames = samples[:whole * frame].astype(np.float64).reshape(whole, frame)
    level = 20 * np.log10(np.maximum(np.sqrt((frames ** 2).mean(axis=1)) / 32768, 1e-6))
    return frames, level >= np.percentile(level, 95) - gate_db


PAUSE_DB = 16.0  # a pause is this much quieter than the loud speech: an unstressed syllable is not


def up_to_last_pause(pcm: bytes, sample_rate: int, gate_db: float = PAUSE_DB, min_pause_ms: int = 200,
                     least_ms: int = 500) -> bytes:
    """The window up to the loud speaker's last pause, so that it does not end inside a sentence.

    A window is cut from the microphone at the moment Gemma is free, wherever
    the speaker is: "put the red cube" is then a command of its own, with the
    place missing (measured). A pause is min_pause_ms in a row that are quieter
    than the window's loud speech by more than gate_db (16 dB: at 8 dB the quiet
    syllables inside a sentence counted as pauses, and a window cut there gave
    "red apple" for "red cube"); what follows the last one is left for the next
    window, which holds it whole. This looks back at
    pauses that have happened; it waits for none. A window that ends in a
    pause, or holds none, or would keep less than least_ms, is sent as it is.
    """
    frame = sample_rate * FRAME_MS // 1000
    if gate_db <= 0 or len(pcm) < 2 * frame:
        return pcm
    _, loud = _loud_frames(pcm, sample_rate, gate_db)
    need, quiet_run = max(1, round(min_pause_ms / FRAME_MS)), 0
    if not loud[-need:].any():
        return pcm  # it ends in a pause
    for index in range(len(loud) - 1, -1, -1):
        quiet_run = 0 if loud[index] else quiet_run + 1
        if quiet_run == need:
            keep = index + need  # up to the end of that pause
            return pcm[:keep * frame * 2] if keep * FRAME_MS >= least_ms else pcm
    return pcm


def from_first_pause(pcm: bytes, sample_rate: int, gate_db: float = PAUSE_DB, min_pause_ms: int = 200,
                     least_ms: int = 500) -> bytes:
    """The window from the loud speaker's first pause on, when it begins inside speech.

    A rolling window begins wherever the sound of three seconds ago was: often
    in the last word of the sentence before the command. Gemma follows what a
    window begins with (measured: the same command, whole in both windows, was
    answered with 0.18 s of the previous word before it and not with 0.16 s).
    A window that begins inside loud speech is sent from the end of the first
    pause in it; one that begins in a pause, holds none, or would keep less
    than least_ms, is sent as it is.
    """
    frame = sample_rate * FRAME_MS // 1000
    if gate_db <= 0 or len(pcm) < 2 * frame:
        return pcm
    _, loud = _loud_frames(pcm, sample_rate, gate_db)
    need, quiet_run = max(1, round(min_pause_ms / FRAME_MS)), 0
    if not loud[:need].any():
        return pcm  # it begins in a pause
    for index, is_loud in enumerate(loud):
        quiet_run = 0 if is_loud else quiet_run + 1
        if quiet_run == need:
            rest = len(loud) - (index + 1)
            # Half of the pause stays in front: a sentence that starts at a clip's first sample is heard badly.
            start = index + 1 - need // 2
            return pcm[start * frame * 2:] if rest * FRAME_MS >= least_ms and loud[index + 1:].any() else pcm
    return pcm


def foreground(pcm: bytes, sample_rate: int, gate_db: float, hang_ms: int = 100) -> bytes:
    """Silence what is much quieter than the window's loud speech: talk in the background.

    Gemma follows the speech a clip begins with, also when a command spoken
    later in it is much louder (measured: a second voice 20 dB under the
    command, 5 of 10 commands right; with this gate at 8 dB, 8 of 10). A 20 ms
    frame stays when its level is within gate_db of the level one frame in
    twenty exceeds, or when such a frame lies within hang_ms of it (the quiet
    sounds inside a word); every other frame becomes silence. A window that
    holds background talk alone keeps it: it is then the loudest speech there
    is, and Gemma answers "unknown" to it.
    """
    import numpy as np
    frame = sample_rate * FRAME_MS // 1000
    if gate_db <= 0 or len(pcm) < 2 * frame:
        return pcm
    frames, loud = _loud_frames(pcm, sample_rate, gate_db)
    hang = max(0, round(hang_ms / FRAME_MS))
    keep = np.convolve(loud, np.ones(2 * hang + 1), 'same') > 0
    return (frames * keep[:, None]).astype('<i2').tobytes() + pcm[len(frames) * frame * 2:]


def at_level(pcm: bytes, peak: float, most_gain: float) -> bytes:
    """Scale the sound so that its loud samples reach `peak` of full scale, by `most_gain` at most.

    Gemma hears quiet sound worse (measured: at a tenth of a normal level it
    took one colour word for another). "Loud" is the level one sample in a
    thousand exceeds, so a click does not set the scale; what exceeds full
    scale afterwards is clipped. Silence stays silence: the gain has a ceiling.
    """
    import numpy as np
    samples = np.frombuffer(pcm, dtype='<i2').astype(np.float64)
    loud = float(np.percentile(np.abs(samples), 99.9)) if samples.size else 0.0
    if loud <= 0.0:
        return pcm
    gain = min(most_gain, peak * 32767 / loud)
    return np.clip(np.rint(samples * gain), -32768, 32767).astype('<i2').tobytes()


def wav_bytes(window):
    pcm = window.pcm
    if window.sample_rate != 16000:
        import numpy as np
        from scipy.signal import resample_poly
        divisor = math.gcd(window.sample_rate, 16000)
        audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        audio = resample_poly(audio, 16000 // divisor, window.sample_rate // divisor)
        pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype('<i2').tobytes()
    output = io.BytesIO()
    with wave.open(output, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)
    return output.getvalue()


def find_vad_model(path: str | None) -> str:
    """Resolve the Silero VAD model: explicit --vad-model, the vendored file
    beside this script, or the data directory of the installed silero-vad
    package (which hard-requires torch only when actually imported)."""
    if path:
        return path
    beside = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'silero_vad.onnx')
    if os.path.isfile(beside):
        return beside
    spec = importlib.util.find_spec('silero_vad')
    if spec and spec.submodule_search_locations:
        packaged = os.path.join(list(spec.submodule_search_locations)[0],
                                'data', 'silero_vad.onnx')
        if os.path.isfile(packaged):
            return packaged
    return beside


class SileroVAD:
    """Streaming Silero VAD on CPU through onnxruntime.

    feed() accepts 20 ms int16 PCM frames at the capture rate. Capture rates
    that are multiples of 16 kHz are decimated by taking every n-th sample,
    matching the reference implementation. The model runs one inference per
    512 samples (32 ms at 16 kHz) with carried recurrent state and a
    64-sample context, so consecutive frames share the newest probability.
    """

    def __init__(self, model_path: str, threshold: float):
        import numpy as np
        import onnxruntime
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f'Silero VAD model not found: {model_path}. '
                'Run scripts/setup.sh or pass --vad-model <path>.')
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            model_path, providers=('CPUExecutionProvider',), sess_options=options)
        inputs = {item.name for item in self._session.get_inputs()}
        if inputs != {'input', 'state', 'sr'}:
            raise ValueError(f'Unsupported Silero VAD model: needs inputs '
                             f"('input', 'state', 'sr'), found {sorted(inputs)}")
        self._outputs = tuple(item.name for item in self._session.get_outputs())
        self.threshold = threshold
        self._buffer = np.zeros(0, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(VAD_CONTEXT, dtype=np.float32)
        self.prob = 0.0

    def reset(self):
        """Clear state after a discontinuity such as a device overflow."""
        import numpy as np
        self._buffer = np.zeros(0, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(VAD_CONTEXT, dtype=np.float32)
        self.prob = 0.0

    def feed(self, pcm: bytes, sample_rate: int) -> float:
        """Feed one 20 ms frame; return the newest speech probability."""
        import numpy as np
        samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        stride = max(1, sample_rate // VAD_RATE)
        if stride > 1:
            samples = samples[::stride]
        self._buffer = np.concatenate((self._buffer, samples))
        while self._buffer.size >= VAD_CHUNK:
            chunk = self._buffer[:VAD_CHUNK]
            audio = np.concatenate((self._context, chunk))[np.newaxis]
            outputs = self._session.run(self._outputs, {
                'input': audio, 'state': self._state,
                'sr': np.array(VAD_RATE, np.int64)})
            self._state, self._context, self.prob = \
                outputs[1], chunk[-VAD_CONTEXT:], float(outputs[0].reshape(-1)[0])
            self._buffer = self._buffer[VAD_CHUNK:]
        return self.prob


def read_answer(lines, on_call=None):
    """Read Gemma's answer as it is written (an OpenAI-style event stream).

    on_call(call) is called once, the moment the call is settled
    (commands.call_so_far): a command without parameters by its word, a stack
    command by the answer's closing quote. The rest, a token or two, is read
    to its end. Returns the call. An answer that ends before its call is
    settled, or whose complete text is another call, raises ValueError.
    """
    text, call = '', None
    for raw in lines:
        line = raw.decode('utf-8') if isinstance(raw, bytes) else raw
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            break
        event = json.loads(data)
        if 'error' in event:
            raise RuntimeError(str(event['error']))
        token = ((event.get('choices') or [{}])[0].get('delta') or {}).get('content') or ''
        if not isinstance(token, str):
            raise ValueError('Invalid content delta')
        text += token
        if call is None:
            call = commands.call_so_far(text)
            if call is not None and on_call is not None:
                on_call(call)
    if call is None or commands.call_so_far(text) != call:
        raise ValueError(f'No command in the answer, or another than announced: {text!r}')
    return call


def _request(config, user_content, max_tokens):
    payload = {
        'model': config.model, 'stream': True, 'think': False,
        'temperature': 0, 'max_tokens': max_tokens,
        'response_format': commands.response_format(),
        'messages': [{'role': 'system', 'content': commands.PROMPT},
                     {'role': 'user', 'content': user_content}],
    }
    headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
    if os.environ.get('FLM_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['FLM_API_KEY']
    return urllib.request.Request(config.base_url.rstrip('/') + '/chat/completions',
                                  json.dumps(payload).encode(), headers, method='POST')


def infer(config, window, on_call=None):
    """One request for one window. on_call(call, seconds) is called the moment the call is
    settled, with the seconds since the request began. Returns the Decision; inference_s is
    the whole request."""
    pcm = from_first_pause(window.pcm, window.sample_rate)
    pcm = at_level(foreground(pcm, window.sample_rate, config.quiet_gate_db),
                   config.sent_peak, config.most_gain)
    sound = AudioWindow(window.id, pcm, window.sample_rate, window.start, window.end)
    content = [{'type': 'text', 'text': AUDIO_INSTRUCTION},
               {'type': 'input_audio', 'input_audio': {
                   'data': base64.b64encode(wav_bytes(sound)).decode('ascii'), 'format': 'wav'}}]
    started = time.monotonic()
    early = None if on_call is None else (lambda call: on_call(call, time.monotonic() - started))
    with urllib.request.urlopen(_request(config, content, 16), timeout=config.timeout_s) as response:
        if 'text/event-stream' not in response.headers.get('Content-Type', ''):
            raise ValueError('Server did not return an SSE text stream')
        call = read_answer(response, early)
    return Decision(*call, window, time.monotonic() - started)


def warm_up(config, build=None) -> float:
    """One request whose answer is thrown away; return the seconds it took.

    The first request to a freshly started server pays for the instructions
    being read into the model (measured on FastFlowLM: 3.4 s against 1.3 s for
    a later one). Paid here, at the start, not at the first spoken command:
    after it the first command takes what a later one takes (measured
    2026-11-30: 1.29 s against 1.29 and 1.25 s; tests/test_live_warm_up.py).
    The answer is read to its end, so the server is left with nothing to
    cancel. ``build`` makes the request in _request's place: a server with
    several slots gets one request for each (llama_server.warm_up_every_slot).
    """
    started = time.monotonic()
    request = (build or _request)(config, 'hello', 16)
    with urllib.request.urlopen(request, timeout=config.timeout_s) as response:
        read_answer(response)
    return time.monotonic() - started


def ask_text(config, sentence: str) -> tuple[str, str, str]:
    """The call for a typed sentence in the place of a spoken one: the same instructions and
    the same answer shape, no sound. (Added in this workshop.)"""
    with urllib.request.urlopen(_request(config, sentence, 16), timeout=config.timeout_s) as response:
        return read_answer(response)


def say_talking(url: str, talking: bool, timeout_s: float = 2.0) -> None:
    """Tell the voice-first proxy that someone is talking, or that the talk has ended. A proxy
    that cannot be reached is logged, not fatal: the voice control goes on without it."""
    try:
        post = urllib.request.Request(url, json.dumps({'talking': talking}).encode(),
                                      {'Content-Type': 'application/json'}, method='POST')
        urllib.request.urlopen(post, timeout=timeout_s).close()
    except OSError as exc:
        LOG.warning('Could not say "talking: %s" to %s: %s', talking, url, exc)


def tell_talking(url: str, audio, signals) -> None:
    """Runs in a thread of its own, so that the capture loop never waits for the proxy. Every
    item of ``signals`` only says that the talk has begun or ended: what is sent is the
    buffer's state at that moment. None ends the thread."""
    while signals.get() is not None:
        say_talking(url, audio.talking)


def offer_latest(target, item):
    while True:
        try:
            target.put_nowait(item)
            return
        except queue.Full:
            try:
                target.get_nowait()
            except queue.Empty:
                pass


def print_event(kind, **values):
    with OUTPUT_LOCK:
        print(json.dumps({'type': kind, **values}, ensure_ascii=False), flush=True)


def listen(config=Config(), on_command: Callable[[Decision], None] | None = None,
           stop_event: threading.Event | None = None,
           on_frame: Callable[[float, bool], None] | None = None,
           on_event: Callable[..., None] | None = None):
    """``on_frame(level in dBFS, counts as speech)`` is called for every 20 ms frame and
    ``on_event(kind, **values)`` with every event in the place of ``print_event``; both run on
    this function's thread and must not block. (Both added in this workshop.)"""
    import sounddevice as sd
    report = on_event or print_event
    sd.check_input_settings(device=config.device, samplerate=config.sample_rate,
                            channels=1, dtype='int16')
    stop = stop_event if stop_event is not None else threading.Event()
    # The buffer cuts each window at the speaker's last pause and knows what it held back.
    # A change of "someone is talking" is put here as a bare signal; a thread tells the proxy.
    talk_signals = queue.Queue(maxsize=1)
    # Twice the window is kept: a sentence that goes on after a window's cut is asked about whole.
    audio = RollingAudio(config.sample_rate, config.window_s, config.min_voice_ms,
                         history_s=2 * config.window_s,
                         end_at_pause=lambda pcm: up_to_last_pause(pcm, config.sample_rate),
                         enough_speech_ms=config.enough_speech_ms,
                         on_talk_change=(lambda: offer_latest(talk_signals, True)) if config.talking_url else None)
    if config.talking_url:
        threading.Thread(target=tell_talking, args=(config.talking_url, audio, talk_signals),
                         name='gemma-talking', daemon=True).start()
    offset = OffsetRemover(config.sample_rate)  # fails here without scipy
    vad = SileroVAD(find_vad_model(config.vad_model), config.vad_threshold)
    # Used by the worker only: it judges every answer, in order. No command waits for a second
    # answer (confirm=()): a window ends at the speaker's last pause, not inside a sentence.
    # With one exception (extend): a stack command without the cube to put the other one on, when
    # the speaker went on after the window's cut ("stack the red cube", pause, "on the green
    # cube"). It waits for the next window, which is then asked about from this one's start.
    calls = CommandFilter(confirm=(), extend=(commands.STACK,))
    results = queue.Queue(maxsize=8)  # (kind, Decision, verdict), at most two per request
    invalid_before = [-math.inf]
    callback = on_command or (lambda d: report(
        'command', command=d.command, object=d.object, place=d.place, window_id=d.window.id))

    def worker():
        try:
            LOG.info('Model warmed up with one request, %.1f s', warm_up(config))
        except Exception as exc:
            # Not fatal: the first spoken command then pays for it, or shows the same error.
            LOG.warning('Warm-up request failed (%s); is the server running at %s?',
                        exc, config.base_url)
        while True:
            window = audio.next_window()  # blocks until there is speech no window held
            if window is None or stop.is_set():
                return
            since = calls.waiting_since()
            if since is not None:  # a command waits for the rest of its sentence: ask about it whole
                window = audio.from_start(since, window)
            verdict = []

            def call_settled(call, seconds, window=window, verdict=verdict):
                released = calls.released_by(call)
                if released is not None:  # the sentence did not go on as a stack command: deliver the first one
                    offer_latest(results, ('early', Decision(*released[0], released[1], seconds, complete=False),
                                           'command'))
                verdict.append(calls.judge(call, window))
                offer_latest(results, ('early', Decision(*call, window, seconds, complete=False), verdict[0]))
            try:
                decision = infer(config, window, call_settled)
            except Exception as exc:
                if not stop.is_set():
                    LOG.error('Inference failed: %s', exc)
                continue
            offer_latest(results, ('decision', decision, verdict[0]))

    background = threading.Thread(target=worker, name='gemma-audio', daemon=True)
    background.start()
    samples = config.sample_rate * FRAME_MS // 1000
    last_meter = 0.0
    try:
        # latency='low': the sound library's default for input is its 'high' figure
        # (40 ms against 20 ms on a Strix Halo laptop's built-in microphone).
        with sd.RawInputStream(samplerate=config.sample_rate, blocksize=samples, channels=1,
                               dtype='int16', device=config.device, latency='low') as stream:
            LOG.info('Continuous capture: the newest %.1f s go to Gemma whenever it is free; '
                     'no end-of-speech event', config.window_s)
            while not stop.is_set():
                buffer, overflow = stream.read(samples)
                now = time.monotonic()
                if overflow:
                    # Invalidate in-flight data by capture-time boundary.
                    invalid_before[0] = now
                    audio.reset()
                    vad.reset()
                    offset.reset()
                    LOG.warning('Audio overflow: reset context and invalidated old results')
                    continue
                # The offset comes out first: the level, the VAD and Gemma get the sound itself.
                pcm = offset.feed(bytes(buffer))
                level = dbfs(pcm)
                prob = vad.feed(pcm, config.sample_rate)
                qualified = prob >= config.vad_threshold and level >= config.min_dbfs
                audio.feed(pcm, qualified, now)  # wakes the worker when it waits for speech
                if on_frame is not None:
                    on_frame(level, qualified)
                if config.meter and now - last_meter >= .2:
                    bars = '#' * max(0, min(30, round((level + 60) / 2)))
                    print(f'\rMic {level:6.1f} dBFS [{bars:<30}] '
                          f'gate {config.min_dbfs:.1f} VAD={prob:.2f} active={int(qualified)}   ',
                          file=sys.stderr, end='', flush=True)
                    last_meter = now
                while not stop.is_set():
                    try:
                        kind, decision, verdict = results.get_nowait()
                    except queue.Empty:
                        break
                    window = decision.window
                    if window.start < invalid_before[0] or now - window.end > config.max_age_s:
                        report('discarded', window_id=window.id, reason='stale_or_interrupted')
                        continue
                    # 'early': the call is settled, the command is delivered on it. 'decision':
                    # the request is finished. 'delivery' is the filter's verdict on the call.
                    values = dict(window_id=window.id, command=decision.command, object=decision.object,
                                  place=decision.place, delivery=verdict,
                                  inference_s=round(decision.inference_s, 3),
                                  since_window_end_s=round(now - window.end, 3))
                    if kind == 'decision':
                        report('decision', **values)
                    else:
                        report('early', **values)
                        if verdict == 'command':
                            callback(decision)
    finally:
        stop.set()
        audio.close()  # ends the worker's wait for speech
        background.join(timeout=.2)
        if config.talking_url:
            offer_latest(talk_signals, None)  # ends the thread that tells the proxy
            say_talking(config.talking_url, False)  # nobody listens any more: the proxy must not go on waiting
        if config.meter:
            print(file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--list-devices', action='store_true')
    parser.add_argument('--device')
    parser.add_argument('--base-url', default=Config.base_url)
    parser.add_argument('--model', default=Config.model)
    parser.add_argument('--sample-rate', type=int, choices=(16000, 32000, 48000), default=16000)
    parser.add_argument('--min-dbfs', type=float, default=Config.min_dbfs,
                        help='Level gate in dBFS, of the sound without the microphone offset '
                             '(default leaves the decision to the VAD)')
    parser.add_argument('--vad-threshold', type=float, default=0.5,
                        help='Silero speech probability gate (0..1; lower accepts more noise)')
    parser.add_argument('--vad-model', default=None,
                        help='Path to silero_vad.onnx (default: beside this script)')
    parser.add_argument('--window-s', type=float, default=Config.window_s,
                        help='Seconds of the newest sound Gemma gets each time; must hold a command')
    parser.add_argument('--enough-speech-ms', type=int, default=Config.enough_speech_ms,
                        help='In a quiet room the first window of a sentence is sent after the '
                             "speaker's next short pause, or when the talk has gone on this long")
    parser.add_argument('--quiet-gate-db', type=float, default=Config.quiet_gate_db,
                        help='Silence what is quieter than the loud speech of a window by more than '
                             'this many dB (talk in the background); 0 turns it off')
    parser.add_argument('--talking-url', default=None,
                        help="The voice-first proxy's address for 'someone is talking' "
                             '(http://127.0.0.1:52626/voice/talking): while someone talks it lets '
                             'no other request to the model through')
    parser.add_argument('--max-age-s', type=float, default=10)
    parser.add_argument('--no-meter', dest='meter', action='store_false')
    args = vars(parser.parse_args())
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    if args.pop('list_devices'):
        import sounddevice as sd
        print(sd.query_devices())
        return 0
    if args['device'] and args['device'].isdigit():
        args['device'] = int(args['device'])
    try:
        listen(Config(**args))
    except KeyboardInterrupt:
        LOG.info('Stopped')
    except Exception as exc:
        LOG.error('%s: %s', type(exc).__name__, exc)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
