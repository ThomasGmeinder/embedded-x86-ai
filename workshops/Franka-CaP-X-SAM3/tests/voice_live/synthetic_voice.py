"""Synthetic speech for the live check of the voice control: sentences, background talk, a stand-in microphone.

Copied from synthetic_voice.py of the project listening_and_seeing, commit
1777151. Changed: espeak_once.py lies beside this file, and this text.

The sound is made as a quiet microphone with a constant offset delivers it:
samples around +1028, speech at a tenth of full scale. espeak-ng (a speech
synthesiser, libespeak-ng1) speaks; ``espeak_once.py`` runs it in a
process per sentence, so the same sentence is the same sound every time.
"""
from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
from scipy.signal import resample_poly

RATE = 16000
OFFSET = 1028          # the constant a quiet built-in microphone was measured to add to its samples
SPEECH_PEAK = 0.1      # of full scale: quiet speech
ESPEAK_ONCE = Path(__file__).resolve().parent / 'espeak_once.py'
# Unrelated talk for the second voice; no sentence of it is an instruction to a robot.
TALK = ('the weather was really quite nice last weekend', 'did you see the football match yesterday evening',
        'I think we should get some lunch soon', 'my train was late again this morning',
        'we are flying back on friday afternoon', 'the coffee at the other booth is much better')


def spoken(text: str, voice: str = 'en-us', peak: float = SPEECH_PEAK) -> np.ndarray:
    """The sentence in espeak-ng's voice at 16 kHz, trimmed, its loudest sample at ``peak`` of full scale."""
    ran = subprocess.run([sys.executable, str(ESPEAK_ONCE), 'libespeak-ng.so.1', voice, '150', text],
                         capture_output=True, timeout=60)
    if ran.returncode != 0 or len(ran.stdout) <= 4:
        raise RuntimeError('SETUP FAILURE: espeak-ng gave no sound: ' + ran.stderr.decode('utf-8', 'replace'))
    rate = struct.unpack('<I', ran.stdout[:4])[0]
    sound = np.frombuffer(ran.stdout[4:], '<i2').astype(np.float64)
    loud = np.flatnonzero(np.abs(sound) > 0.01 * np.abs(sound).max())
    sound = resample_poly(sound[loud[0]:loud[-1] + 1], RATE, rate)
    return sound * (peak * 32767 / np.abs(sound).max())


def talk(samples: int, peak: float, voice: str = 'en-gb-x-rp') -> np.ndarray:
    """``samples`` of a second voice that talks without a pause longer than 0.15 s."""
    one_round = np.concatenate([np.concatenate([spoken(sentence, voice, peak), np.zeros(int(0.15 * RATE))])
                                for sentence in TALK])
    return np.resize(one_round, samples)


def as_microphone(sound: np.ndarray) -> bytes:
    """Float samples as the microphone's 16-bit samples, with its constant offset."""
    return np.clip(np.round(sound + OFFSET), -32768, 32767).astype('<i2').tobytes()


def track(sentences, every_s: float, lead_s: float = 1.5, tail_s: float = 8.0, talk_peak: float | None = None):
    """One sentence every ``every_s`` seconds, then ``tail_s`` without a sentence; a second voice
    talks all through it when ``talk_peak`` is given. Returns (the microphone's bytes, the second
    at which each sentence's last word ends)."""
    sounds = [spoken(sentence) for sentence in sentences]
    total = int((lead_s + every_s * len(sounds) + tail_s) * RATE)
    mix, ends = np.zeros(total), []
    for index, sound in enumerate(sounds):
        if len(sound) > every_s * RATE:
            raise ValueError(f'{sentences[index]!r} is longer than {every_s} s')
        start = int((lead_s + every_s * index) * RATE)
        mix[start:start + len(sound)] += sound
        ends.append((start + len(sound)) / RATE)
    if talk_peak:
        mix += talk(total, talk_peak)
    return as_microphone(mix), ends


def monologue(sentences, gap_s: float = 0.25, lead_s: float = 1.0, tail_s: float = 8.0):
    """One speaker saying the sentences one after the other with ``gap_s`` between them, shorter
    than any end-of-speech silence; then ``tail_s`` of quiet. Returns (the microphone's bytes,
    the second at which each sentence's last word ends)."""
    pieces, ends, at = [np.zeros(int(lead_s * RATE))], [], int(lead_s * RATE)
    for sentence in sentences:
        sound = spoken(sentence)
        pieces += [sound, np.zeros(int(gap_s * RATE))]
        at += len(sound)
        ends.append(at / RATE)
        at += int(gap_s * RATE)
    return as_microphone(np.concatenate(pieces + [np.zeros(int(tail_s * RATE))])), ends


def stand_in_microphone(pcm: bytes, on_end):
    """A class that stands in for ``sounddevice.RawInputStream``: ``pcm`` in 20 ms frames at the
    pace of the sample clock, as a device delivers it. ``on_end()`` is called once, when the
    track's last frame has been handed out; after it the microphone delivers its offset alone.
    The class's ``began`` is the monotonic time of the first frame."""

    class Microphone:
        began = None

        def __init__(self, **settings):
            if settings['samplerate'] != RATE:
                raise ValueError('the stand-in microphone delivers 16 kHz')
            self.position, self.ended = 0, False

        def __enter__(self):
            Microphone.began = time.monotonic()
            return self

        def __exit__(self, *_):
            return False

        def read(self, samples):
            self.position += samples
            rest = Microphone.began + self.position / RATE - time.monotonic()
            if rest > 0:
                time.sleep(rest)  # the device's own clock
            chunk = pcm[(self.position - samples) * 2:self.position * 2]
            if len(chunk) < samples * 2:
                chunk += np.full(samples - len(chunk) // 2, OFFSET, '<i2').tobytes()
                if not self.ended:
                    self.ended = True
                    on_end()
            return chunk, False

    return Microphone
