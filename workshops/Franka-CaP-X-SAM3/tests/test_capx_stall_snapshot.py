"""Tests of scripts/capx_stall_snapshot.py: its wait for a folder to appear
uses real kernel events on a real folder. They prove that an existing entry
is seen at once, that a later one is seen when it is created, that a missing
one ends at the time limit, and that a different name does not count.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_stall_snapshot as watch  # noqa: E402


class WaitForChildTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(lambda: os.path.isdir(self.folder) and os.rmdir(self.folder))

    def test_an_entry_that_exists_is_seen_at_once(self):
        os.mkdir(os.path.join(self.folder, "aaa_done_flag"))
        self.addCleanup(os.rmdir, os.path.join(self.folder, "aaa_done_flag"))
        started = time.monotonic()
        self.assertTrue(watch.wait_for_child(self.folder, "aaa_done_flag", 5.0))
        self.assertLess(time.monotonic() - started, 1.0)

    def test_an_entry_created_later_is_seen_when_the_kernel_reports_it(self):
        target = os.path.join(self.folder, "aaa_done_flag")
        self.addCleanup(lambda: os.path.isdir(target) and os.rmdir(target))
        timer = threading.Timer(0.3, os.mkdir, args=(target,))
        timer.start()
        self.addCleanup(timer.join)
        self.assertTrue(watch.wait_for_child(self.folder, "aaa_done_flag", 10.0))

    def test_an_entry_that_never_appears_fails_at_the_time_limit(self):
        started = time.monotonic()
        self.assertFalse(watch.wait_for_child(self.folder, "aaa_done_flag", 0.3))
        self.assertGreaterEqual(time.monotonic() - started, 0.25)

    def test_an_entry_that_was_there_before_is_not_taken_when_asked_not_to(self):
        os.mkdir(os.path.join(self.folder, "franka_run"))
        self.addCleanup(os.rmdir, os.path.join(self.folder, "franka_run"))
        self.assertFalse(watch.wait_for_child(self.folder, "franka_run", 0.3, existing_counts=False))

    def test_another_name_does_not_count(self):
        other = os.path.join(self.folder, "summaries.txt")
        self.addCleanup(lambda: os.path.exists(other) and os.remove(other))
        timer = threading.Timer(0.2, lambda: Path(other).write_text("x"))
        timer.start()
        self.addCleanup(timer.join)
        self.assertFalse(watch.wait_for_child(self.folder, "aaa_done_flag", 0.8))


if __name__ == "__main__":
    unittest.main()
