"""Progress lines of the workshop's jobs.

Every job prints one line per unit of work. The line begins with "[progress]"; the
watcher on the computer (scripts/progress_watch.py) waits for these lines and stops a
job whose next line is overdue. Each line gives the three figures a reader needs:
units done of the total, time elapsed, and the projected end as a clock time.
"""

from __future__ import annotations

import datetime
import time

PREFIX = '[progress]'


class Progress:
    """Counts units of work and prints one progress line per call of `done`."""

    def __init__(self, total: int, unit: str, clock=time.time):
        self.total = total
        self.unit = unit
        self._clock = clock
        self.start_s = clock()
        self.count = 0

    def line(self, note: str = '') -> str:
        elapsed = self._clock() - self.start_s
        text = f'{PREFIX} {self.unit} {self.count} of {self.total} | {elapsed:.0f} s elapsed'
        if 0 < self.count < self.total:
            end = self.start_s + elapsed / self.count * self.total
            text += f' | projected end {datetime.datetime.fromtimestamp(end).strftime("%H:%M:%S")}'
        return text + (f' | {note}' if note else '')

    def done(self, note: str = '', units: int = 1) -> None:
        self.count += units
        print(self.line(note), flush=True)


def stage(text: str) -> None:
    """A progress line for a step that is not one of a counted series (a load, a check)."""
    print(f'{PREFIX} {text}', flush=True)
