"""The demo's one picture: what happens, in the order in which it happens.

Pure drawing, no state and no threads: ``compose`` takes an immutable
:class:`Snapshot` of the run, the transcript lines, the :class:`VoiceLevel`,
the clock and the camera's newest frame, and returns one picture.

- Across the top, the five stages of one run in their order, each done, under
  way (with its seconds counting) or still to come:
  1 scene (the two cubes are laid out before anything is asked),
  2 command (Gemma hears which cube goes on which),
  3 program (the program writer writes the whole program; the arm has not
    moved yet),
  4 robot (the program runs: it asks SAM 3 where the cubes are and moves the
    arm; no new program is written while it runs),
  5 check (the simulation's own rule says whether the cube is stacked).
- Left, a live view of the simulation for the person who watches: a camera
  that shows the whole arm. The program never gets that picture, and the
  caption says so. Beside it, the robot's camera: the newest picture a step
  of the program logged, which is the camera frame the program gave to
  SAM 3, with the mask SAM 3 found for the cube asked for. (The robot's
  camera looks down on the table from across it; the arm at its start pose
  is above that picture's edge.) That picture shows the
  scene at that step. Once the run is over it is darkened and its caption
  says "earlier", so that it is not taken for the scene as the run left it
  (a program may ask SAM 3 for the second cube while the arm holds the first).
- Below them the program's text, as the writer writes it and as it then runs.
- Right, the voice meter (the frame level, green while Silero counts the
  frame as speech), the status line, the program's steps in the order they
  ran, and the transcript.

After the reference's demo_console.py (workshop SO-101_SmolVLA_SAM3, commit
a155311): the same split into a snapshot and a pure ``compose``, the same
panel colours, voice meter and transcript. The tiles and the stage strip are
this demo's. Drawn with Pillow alone.
"""

from __future__ import annotations

import io
import textwrap
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

# The stages of one run, in their order.
SCENE, COMMAND, PROGRAM, ROBOT, CHECK = "scene", "command", "program", "robot", "check"
STAGES = (SCENE, COMMAND, PROGRAM, ROBOT, CHECK)
# Per stage: its title in the strip and two lines that say who does what.
STAGE_TEXT = {
    SCENE: ("1  SCENE", "the two cubes are laid out", "at random: look, then choose"),
    COMMAND: ("2  COMMAND", "Gemma 4 on the NPU hears", "which cube goes on which"),
    PROGRAM: ("3  PROGRAM", "the program writer writes it", "whole, before the arm moves"),
    ROBOT: ("4  ROBOT", "the program runs: SAM 3 finds", "the cubes, the arm moves"),
    CHECK: ("5  CHECK", "the simulation's own rule", "says whether it is stacked"),
}
# How a run ended (Snapshot.over); "" while none has ended.
COMPLETE, ERROR, STOPPED_RUN = "complete", "error", "stopped"

FRAME_SIZE = (1280, 800)  # width, height
STRIP_H = 86
BOX_W, BOX_GAP = 240, 16
CAPTION_H = 20
TILE = 400  # the side of the two square pictures
LEFT_W = 2 * TILE
PROGRAM_Y = STRIP_H + CAPTION_H + TILE
PANEL_X, PANEL_W = LEFT_W, FRAME_SIZE[0] - LEFT_W
PROGRAM_LINE_H = 13
STEP_LINES = 14
# The brightness of a step's picture once its run is over (1 is the picture as it was logged).
PAST_BRIGHTNESS = 0.4
# The voice meter goes red when no frame arrived for this long.
SILENT_AFTER_S = 2.0
# Colours (RGB).
BACK = (18, 18, 22)
PANEL = (28, 28, 32)
TEXT = (235, 235, 235)
DIM = (120, 120, 128)
GREEN = (80, 200, 100)
RED = (220, 70, 70)
YELLOW = (230, 200, 60)
CYAN = (90, 200, 220)
PLACEHOLDER = (60, 60, 66)
ACTIVE_FILL = (58, 52, 24)
TRANSCRIPT_COLOURS = {"you": TEXT, "call": CYAN, "note": DIM, "error": RED}
WRAP_AT = 60  # characters of the small font that fit the panel's width
STOPPED = "stopped; run the live cell again"


@dataclass(frozen=True)
class VoiceLevel:
    """The microphone as the listener last reported it."""

    available: bool = False  # the microphone streams
    error: str | None = None  # why it does not, when it does not
    level: float = 0.0  # 0..1, from the frame's level
    speaking: bool = False  # Silero counted the frame as speech
    time: float = 0.0  # monotonic seconds of the last frame


@dataclass(frozen=True)
class Step:
    """One step the running program logged: a call of one of CaP-X's functions."""

    index: int
    tool: str
    text: str


@dataclass(frozen=True)
class CameraView:
    """The camera's newest frame as the reader holds it."""

    number: int = 0
    picture: Image.Image | None = None
    error: str | None = None  # why no more frames come


@dataclass(frozen=True)
class Snapshot:
    """The run as it stands, replaced whole by its one owner (demo.DemoSession)."""

    status: str  # one line: what is happening
    stage: str = SCENE  # the stage under way; when `over`, the stage in which the run ended
    began: float = 0.0  # monotonic seconds at which that stage began
    took: tuple = ()  # (stage, seconds or None) of every finished stage
    over: str = ""  # how the run ended: COMPLETE, ERROR or STOPPED_RUN; "" while none has
    order: tuple | None = None  # (the cube that is moved, the cube it is put on)
    writer: str = ""  # the program writer's name, as the server gives it
    program: str = ""  # the program's text so far
    thinking: str = ""  # the end of what the writer thought before the program, when it sends that
    steps: tuple = ()  # Step, in the order the program made them
    picture: Image.Image | None = None  # the newest picture a step logged
    picture_text: str = ""  # which step that picture is from and what it shows
    stacked: bool | None = None  # the check's answer
    reward: float | None = None


def _font(size: int, names: tuple) -> ImageFont.ImageFont:
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


FONT = _font(15, ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "LiberationSans-Bold.ttf"))
SMALL = _font(13, ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"))
TINY = _font(12, ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"))
MONO = _font(11, ("DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"))


def stage_states(snapshot: Snapshot, now: float) -> tuple:
    """(state, seconds) of each stage in order. state is "done" (seconds: how long it took, or
    None when that was not measured), "active" (seconds: how long it has been under way),
    "failed" or "stopped" (the stage in which the run ended that way), or "pending"."""
    took = dict(snapshot.took)
    states = []
    for stage in STAGES:
        if stage in took:
            states.append(("done", took[stage]))
        elif stage != snapshot.stage:
            states.append(("pending", None))
        elif snapshot.over == ERROR:
            states.append(("failed", None))
        elif snapshot.over == STOPPED_RUN:
            states.append(("stopped", None))
        elif snapshot.over:
            states.append(("done", None))
        else:
            states.append(("active", max(0.0, now - snapshot.began)))
    return tuple(states)


def stage_line(snapshot: Snapshot, stage: str, state: str, seconds: float | None) -> tuple[str, tuple]:
    """The third line of a stage's box and its colour."""
    if state == "pending":
        return "to come", DIM
    if state == "failed":
        return "failed", RED
    if state == "stopped":
        return "stopped", YELLOW
    if state == "active":
        if stage == COMMAND:
            return "waiting for your command", YELLOW
        return f"now: {seconds:.0f} s", YELLOW
    if stage == COMMAND and snapshot.order:
        said = "%s on %s" % snapshot.order
        return (said if seconds is None else f"{said}  ({seconds:.1f} s)"), GREEN
    if stage == CHECK and snapshot.stacked is not None:
        return ("STACKED", GREEN) if snapshot.stacked else ("NOT stacked", RED)
    return ("done" if seconds is None else f"done in {seconds:.1f} s"), GREEN


def _fit(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> str:
    """The text, cut with "..." when it is wider than `width` pixels."""
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "...", font=font) > width:
        text = text[:-1]
    return text + "..."


def _strip(draw: ImageDraw.ImageDraw, snapshot: Snapshot, now: float) -> None:
    x = (FRAME_SIZE[0] - len(STAGES) * BOX_W - (len(STAGES) - 1) * BOX_GAP) // 2
    for stage, (state, seconds) in zip(STAGES, stage_states(snapshot, now)):
        title, first, second = STAGE_TEXT[stage]
        line, colour = stage_line(snapshot, stage, state, seconds)
        edge = {"done": colour, "active": YELLOW, "failed": RED, "stopped": YELLOW}.get(state, PLACEHOLDER)
        draw.rectangle([x, 6, x + BOX_W, STRIP_H - 6], fill=ACTIVE_FILL if state == "active" else PANEL,
                       outline=edge, width=2 if state != "pending" else 1)
        ink = DIM if state == "pending" else TEXT
        draw.text((x + 10, 11), title, font=FONT, fill=ink)
        draw.text((x + 10, 31), first, font=TINY, fill=DIM if state == "pending" else (200, 200, 205))
        draw.text((x + 10, 45), second, font=TINY, fill=DIM if state == "pending" else (200, 200, 205))
        draw.text((x + 10, 61), _fit(draw, line, SMALL, BOX_W - 20), font=SMALL, fill=colour)
        if stage != STAGES[-1]:  # the arrow to the next stage
            ax, ay = x + BOX_W + 3, STRIP_H // 2
            draw.polygon([(ax, ay - 6), (ax + BOX_GAP - 6, ay), (ax, ay + 6)], fill=edge)
        x += BOX_W + BOX_GAP


def _tile(image: Image.Image, draw: ImageDraw.ImageDraw, x: int, caption: str, picture: Image.Image | None,
          missing: str, colour: tuple = TEXT) -> None:
    """One captioned square picture; a dark placeholder with a line of text when there is none."""
    draw.rectangle([x, STRIP_H, x + TILE - 1, STRIP_H + CAPTION_H - 1], fill=PANEL)
    draw.text((x + 8, STRIP_H + 2), _fit(draw, caption, SMALL, TILE - 16), font=SMALL, fill=colour)
    top = STRIP_H + CAPTION_H
    if picture is None:
        draw.rectangle([x, top, x + TILE - 1, top + TILE - 1], fill=PLACEHOLDER)
        draw.text((x + 12, top + TILE // 2 - 8), _fit(draw, missing, SMALL, TILE - 24), font=SMALL, fill=DIM)
        return
    fitted = ImageOps.contain(picture, (TILE, TILE))
    draw.rectangle([x, top, x + TILE - 1, top + TILE - 1], fill=BACK)
    image.paste(fitted, (x + (TILE - fitted.width) // 2, top + (TILE - fitted.height) // 2))


def live_caption(camera: CameraView) -> tuple[str, str, tuple]:
    """(caption, the line shown while there is no picture, the caption's colour) of the live
    tile. The caption says whom the picture is for: it comes from a camera that shows the whole
    arm, and the program and SAM 3 never get it. (Which camera that is, the demo's server
    decides; this text does not name it.)"""
    if camera.error:
        return f"LIVE view for you: ended ({camera.error})", "no live picture", RED
    return f"LIVE view for you (not the robot's camera), frame {camera.number}", "no live picture yet", TEXT


def step_picture(snapshot: Snapshot) -> tuple[str, Image.Image | None, tuple]:
    """(caption, picture, the caption's colour) of the tile beside the live one. While the run is
    under way: the newest picture a step logged, as it was logged. Once the run is over, in
    whatever way: the same picture darkened, and the caption says that it is from earlier. The
    picture shows the scene at its step, not the scene as the run left it. Before a step logged
    one, the caption says what will stand there: the robot's camera, the picture SAM 3 gets."""
    if snapshot.picture is None:
        return snapshot.picture_text or "ROBOT'S CAMERA: what SAM 3 gets, with its mask", None, TEXT
    text = snapshot.picture_text or "a step of the program"
    if snapshot.over:
        return f"earlier, at {text}", ImageEnhance.Brightness(snapshot.picture).enhance(PAST_BRIGHTNESS), DIM
    return text, snapshot.picture, CYAN


def step_line(step: Step) -> str:
    """One line for a step: its number, the function, and the newest line of what it logged."""
    lines = [line.strip() for line in step.text.replace("**", "").splitlines() if line.strip()]
    return f"{step.index:>2}  {step.tool}" + (f": {lines[-1]}" if lines else "")


def program_lines(snapshot: Snapshot, room: int) -> tuple[list, int]:
    """(the lines of the program pane, each with its colour; how many lines above them are not
    shown). While only the writer's thinking has come, its end is shown, dim."""
    if snapshot.program:
        lines = [(line, TEXT) for line in snapshot.program.splitlines()]
    elif snapshot.thinking:
        lines = [(line, DIM) for line in textwrap.wrap(snapshot.thinking, 56)]
    else:
        return [], 0
    hidden = max(0, len(lines) - room)
    return lines[hidden:], hidden


def _program(draw: ImageDraw.ImageDraw, snapshot: Snapshot) -> None:
    draw.rectangle([0, PROGRAM_Y, LEFT_W - 1, FRAME_SIZE[1] - 1], fill=PANEL)
    writer = f" written by {snapshot.writer}" if snapshot.writer else ""
    if snapshot.stage == PROGRAM and not snapshot.over:
        state, colour = ("being written" if snapshot.program else "the writer thinks"), YELLOW
    elif snapshot.stage == ROBOT and not snapshot.over:
        state, colour = "running; it is not written again while it runs", CYAN
    elif snapshot.program:
        state, colour = "as it ran", DIM
    else:
        state, colour = "none yet: it is written after the command", DIM
    draw.text((8, PROGRAM_Y + 4), "PROGRAM" + writer, font=FONT, fill=TEXT)
    draw.text((16 + draw.textlength("PROGRAM" + writer, font=FONT), PROGRAM_Y + 6), state, font=SMALL, fill=colour)
    per_column = (FRAME_SIZE[1] - PROGRAM_Y - 28) // PROGRAM_LINE_H
    lines, hidden = program_lines(snapshot, 2 * per_column)
    if hidden:
        draw.text((LEFT_W - 190, PROGRAM_Y + 6), f"(its first {hidden} lines are not shown)", font=TINY, fill=DIM)
    for index, (line, ink) in enumerate(lines):
        column, row = divmod(index, per_column)
        x = 8 + column * TILE
        draw.text((x, PROGRAM_Y + 26 + row * PROGRAM_LINE_H), _fit(draw, line, MONO, TILE - 16), font=MONO, fill=ink)


def _bar(draw: ImageDraw.ImageDraw, rect: tuple, share: float, colour: tuple) -> None:
    x, y, w, h = rect
    draw.rectangle([x, y, x + w, y + h], outline=DIM, width=1)
    fill = int(round(max(0.0, min(1.0, share)) * (w - 2)))
    if fill > 0:
        draw.rectangle([x + 1, y + 1, x + 1 + fill, y + h - 1], fill=colour)


def voice_state(voice: VoiceLevel, now: float, stopped: bool = False) -> tuple[str, tuple]:
    """The one line beside "VOICE" and its colour. ``stopped``: the picture was closed and no
    longer follows the microphone, whatever the last frame said."""
    if stopped:
        return STOPPED, YELLOW
    if not voice.available:
        return (f"no microphone: {voice.error}" if voice.error else "no microphone; type a command"), RED
    if now - voice.time > SILENT_AFTER_S:
        return "no microphone signal", RED
    if voice.speaking:
        return "hearing you", GREEN
    return "listening", DIM


def _panel(draw: ImageDraw.ImageDraw, snapshot: Snapshot, transcript: tuple, voice: VoiceLevel, now: float,
           stopped: bool) -> None:
    x, right = PANEL_X + 16, FRAME_SIZE[0] - 16
    draw.rectangle([PANEL_X, STRIP_H, FRAME_SIZE[0] - 1, FRAME_SIZE[1] - 1], fill=PANEL)
    # Voice
    y = STRIP_H + 8
    draw.text((x, y), "VOICE", font=FONT, fill=TEXT)
    state, colour = voice_state(voice, now, stopped)
    draw.text((x + 64, y + 2), _fit(draw, state, SMALL, right - x - 64), font=SMALL, fill=colour)
    if voice.available and not stopped:
        _bar(draw, (x, y + 24, right - x, 10), voice.level, GREEN if voice.speaking else DIM)
    # Status
    y += 46
    draw.line([x, y, right, y], fill=DIM, width=1)
    draw.text((x, y + 8), "STATUS", font=FONT, fill=TEXT)
    if stopped:
        status, colour = "the picture is stopped", YELLOW
    else:
        status = snapshot.status
        colour = RED if snapshot.over == ERROR or snapshot.stacked is False else GREEN if snapshot.stacked else CYAN
    for index, line in enumerate(textwrap.wrap(status, WRAP_AT)[:2]):
        draw.text((x, y + 30 + index * 17), line, font=SMALL, fill=colour)
    # The program's steps
    y += 70
    draw.line([x, y, right, y], fill=DIM, width=1)
    draw.text((x, y + 8), "STEPS OF THE PROGRAM", font=FONT, fill=TEXT)
    hidden = max(0, len(snapshot.steps) - STEP_LINES)
    if hidden:
        draw.text((x + 210, y + 10), f"(the first {hidden} are not shown)", font=TINY, fill=DIM)
    if not snapshot.steps:
        draw.text((x, y + 30), "none yet: the program has not run", font=SMALL, fill=DIM)
    running = snapshot.stage == ROBOT and not snapshot.over
    for index, step in enumerate(snapshot.steps[hidden:]):
        newest = running and step is snapshot.steps[-1]
        ink = YELLOW if newest else CYAN if step.tool.startswith("SAM3") else TEXT
        draw.text((x, y + 30 + index * 17), _fit(draw, step_line(step), SMALL, right - x), font=SMALL, fill=ink)
    # Transcript
    y += 34 + STEP_LINES * 17
    draw.line([x, y, right, y], fill=DIM, width=1)
    draw.text((x, y + 8), "TRANSCRIPT", font=FONT, fill=TEXT)
    y += 30
    # Long lines wrap; the newest lines win the room.
    wrapped = [
        (line, kind)
        for text, kind in transcript
        for line in (textwrap.wrap(text, WRAP_AT, subsequent_indent="    ") or [""])
    ]
    room = max(0, (FRAME_SIZE[1] - 8 - y) // 18)
    for text, kind in wrapped[-room:] if room else []:
        draw.text((x, y), text, font=SMALL, fill=TRANSCRIPT_COLOURS.get(kind, TEXT))
        y += 18


def compose(snapshot: Snapshot, transcript: tuple, voice: VoiceLevel, now: float,
            camera: CameraView = CameraView(), stopped: bool = False) -> Image.Image:
    """The whole picture. ``stopped``: the last picture of a closed view, which says so instead
    of a voice state that no longer holds."""
    image = Image.new("RGB", FRAME_SIZE, BACK)
    draw = ImageDraw.Draw(image)
    _strip(draw, snapshot, now)
    caption, missing, colour = live_caption(camera)
    _tile(image, draw, 0, caption, camera.picture, missing, colour)
    caption, logged, colour = step_picture(snapshot)
    _tile(image, draw, TILE, caption, logged, "no picture yet: the program has not asked SAM 3", colour)
    _program(draw, snapshot)
    _panel(draw, snapshot, transcript, voice, now, stopped)
    return image


def jpeg(image: Image.Image, quality: int = 80) -> bytes:
    """The picture as JPEG bytes, for the page's stream."""
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=quality)
    return out.getvalue()
