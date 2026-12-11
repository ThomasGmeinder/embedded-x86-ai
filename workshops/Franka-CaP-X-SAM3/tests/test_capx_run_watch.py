"""Tests of scripts/capx_run_watch.py. They use real folders and real kernel
file events, a stand-in that writes files the way CaP-X does, and a stand-in
process with a child in place of CaP-X, to prove:
- the watcher takes events in the order the kernel reports them, loses none
  that arrive together, and gives up at its limit;
- a file written into a trial folder that already exists is reported (the
  case that made the watcher stop a healthy run on 2026-12-04);
- the progress lines say which trial started, was saved and ended, with the
  count and the projected end;
- the watch loop reports a stall only when nothing is written within the
  limit, and ends cleanly on CaP-X's completion flag;
- the code that stops leftover CaP-X children kills the children of the
  CaP-X process and nothing else.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import argparse
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_run_watch as run_watch  # noqa: E402
from capx_run_watch import Event  # noqa: E402

FOLDER_A = "trial_05_sandboxrc_0_reward_0.002_taskcompleted_0"
FOLDER_B = "trial_05_sandboxrc_0_reward_0.003_taskcompleted_0"
FOLDER_DONE = "trial_01_sandboxrc_0_reward_1.000_taskcompleted_1"


class FolderEventsTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_the_next_accepted_entry_is_returned_and_others_are_skipped(self):
        events = run_watch.FolderEvents(self.folder)
        self.addCleanup(events.close)
        timer = threading.Timer(0.2, lambda: (os.mkdir(os.path.join(self.folder, "other")),
                                              os.mkdir(os.path.join(self.folder, "trial_01_x"))))
        timer.start()
        self.addCleanup(timer.join)
        event = events.next(10.0, lambda e: e.name.startswith("trial_"))
        self.assertEqual(event, Event("", "trial_01_x", True, False, False))

    def test_entries_created_before_the_wait_are_not_lost(self):
        events = run_watch.FolderEvents(self.folder)
        self.addCleanup(events.close)
        os.mkdir(os.path.join(self.folder, "trial_01_a"))
        os.mkdir(os.path.join(self.folder, "trial_02_b"))
        self.assertEqual(events.next(5.0).name, "trial_01_a")
        self.assertEqual(events.next(5.0).name, "trial_02_b")

    def test_no_accepted_entry_gives_none_at_the_limit(self):
        events = run_watch.FolderEvents(self.folder)
        self.addCleanup(events.close)
        started = time.monotonic()
        self.assertIsNone(events.next(0.3, lambda e: e.name.startswith("trial_")))
        self.assertGreaterEqual(time.monotonic() - started, 0.25)

    def test_a_file_written_into_a_folder_that_already_exists_is_reported(self):
        events = run_watch.FolderEvents(self.folder)
        self.addCleanup(events.close)
        os.mkdir(os.path.join(self.folder, FOLDER_A))
        self.assertEqual(events.next(5.0), Event("", FOLDER_A, True, False, False))
        events.add(FOLDER_A)
        summary = Path(self.folder) / FOLDER_A / "summary.txt"
        summary.write_text("first save")
        self.assertEqual(events.next(5.0, lambda e: e.closed), Event(FOLDER_A, "summary.txt", False, True, False))
        # A later turn with the same reward: the folder and the file exist already.
        summary.write_text("second save")
        self.assertEqual(events.next(5.0, lambda e: e.closed), Event(FOLDER_A, "summary.txt", False, True, False))

    def test_a_file_written_and_closed_in_the_watched_folder_is_reported(self):
        events = run_watch.FolderEvents(self.folder)
        self.addCleanup(events.close)
        (Path(self.folder) / "initial_prompt.txt").write_text("prompt")
        self.assertEqual(events.next(5.0, lambda e: e.closed), Event("", "initial_prompt.txt", False, True, False))


class RunProgressTest(unittest.TestCase):
    def test_the_lines_of_a_trial_that_reuses_a_folder(self):
        progress = run_watch.RunProgress(trials=10)
        closed = lambda folder, name: Event(folder, name, False, True, False)  # noqa: E731
        self.assertEqual(progress.line(closed("", "initial_prompt.txt"), 1000.0),
                         "trial start 1 of 10: CaP-X wrote the trial's first prompt")
        self.assertEqual(progress.line(closed("", "all_responses.json"), 1003.0),
                         "the trial's first program is there")
        self.assertEqual(progress.line(Event("", FOLDER_A, True, False, False), 1010.0),
                         "new result folder (trial 05, reward 0.002, task completed 0)")
        self.assertEqual(progress.line(closed(FOLDER_A, "summary.txt"), 1010.0),
                         "turn saved (trial 05, reward 0.002, task completed 0)")
        self.assertEqual(progress.line(closed(FOLDER_B, "summary.txt"), 1030.0),
                         "turn saved (trial 05, reward 0.003, task completed 0)")
        # The turn that made no new folder on 2026-12-04: it is a line of its own.
        self.assertEqual(progress.line(closed(FOLDER_A, "summary.txt"), 1060.0),
                         "turn saved (trial 05, reward 0.002, task completed 0)")

    def test_a_run_of_a_fixed_program_starts_its_trials_with_the_oracle_code_file(self):
        progress = run_watch.RunProgress(trials=10)
        self.assertEqual(progress.line(Event("", "oracle_code.py", False, True, False), 1000.0),
                         "trial start 1 of 10: CaP-X wrote the trial's fixed program (oracle code, no writer)")
        line = progress.line(Event(FOLDER_DONE, "video_combined.mp4", False, True, False), 1030.0)
        self.assertIn("ended 1 of 10, task completed in 1; 30 s since the first trial started", line)

    def test_a_folder_of_a_program_that_raised_an_error_says_so(self):
        progress = run_watch.RunProgress()
        folder = "trial_08_sandboxrc_1_reward_0.004_taskcompleted_0"
        self.assertEqual(progress.line(Event("", folder, True, False, False), 1.0),
                         "new result folder (trial 08, reward 0.004, task completed 0, the program raised an error)")

    def test_a_trial_end_is_counted_once_with_elapsed_time_and_projected_end(self):
        progress = run_watch.RunProgress(trials=10)
        progress.line(Event("", "initial_prompt.txt", False, True, False), 1000.0)
        line = progress.line(Event(FOLDER_DONE, "video_combined.mp4", False, True, False), 1020.0)
        self.assertEqual(
            line,
            "trial ended (trial 01, reward 1.000, task completed 1); ended 1 of 10, task completed in 1; "
            f"20 s since the first trial started; projected end of the trials {run_watch._clock(1200.0)}",
        )
        # The same video file reported again (created, then closed) is no second trial.
        self.assertIsNone(progress.line(Event(FOLDER_DONE, "video_combined.mp4", False, True, False), 1021.0))
        line = progress.line(Event(FOLDER_A, "video_combined.mp4", False, False, True), 1100.0)
        self.assertIn("ended 2 of 10, task completed in 1; 100 s since the first trial started", line)

    def test_files_that_mark_no_step_give_no_line(self):
        progress = run_watch.RunProgress()
        self.assertIsNone(progress.line(Event(FOLDER_A, "code.py", False, True, False), 1.0))
        self.assertIsNone(progress.line(Event("", "initial_prompt.txt", False, False, False), 1.0))
        self.assertIsNone(progress.line(Event(FOLDER_A, "video_combined.mp4", False, False, False), 1.0))


class WatchLoopTest(unittest.TestCase):
    """The watch loop against a stand-in that writes what CaP-X writes. The
    image name matches no container, so the docker commands find nothing."""

    def setUp(self):
        self.parent = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.parent, True)
        self.results = Path(self.parent) / "results"

    def _watch(self, writer, between):
        args = argparse.Namespace(parent=self.parent, results="results",
                                  snapshot=os.path.join(self.parent, "snapshot.txt"), trials=2,
                                  first=10.0, between=between, stop=1.0, image="no-such-image-for-this-test")
        thread = threading.Thread(target=writer)
        output = io.StringIO()
        thread.start()
        try:
            with contextlib.redirect_stdout(output):
                status = run_watch.watch(args)
        finally:
            thread.join()
        return status, output.getvalue()

    def _one_trial(self, folder, gap_s):
        """The writes of one trial with three saves, the third into the folder
        of the first, each after gap_s of work."""
        time.sleep(gap_s)
        (self.results / "initial_prompt.txt").write_text("prompt")
        time.sleep(gap_s)
        (self.results / "all_responses.json").write_text("[]")
        for name in (folder, FOLDER_B, folder):
            time.sleep(gap_s)
            (self.results / name).mkdir(exist_ok=True)
            (self.results / name / "summary.txt").write_text("saved")
        time.sleep(gap_s)
        (self.results / folder / "video_combined.mp4").write_bytes(b"video")

    def test_a_run_whose_turns_reuse_a_folder_is_not_called_stalled_and_ends_on_the_flag(self):
        def writer():
            time.sleep(0.2)
            self.results.mkdir()
            self._one_trial(FOLDER_A, 0.3)
            time.sleep(0.3)
            (self.results / "aaa_done_flag").mkdir()

        # Every gap between two writes (0.3 s) is far inside the limit (5 s).
        status, output = self._watch(writer, between=5.0)
        self.assertEqual(status, 0, output)
        self.assertNotIn("STALLED", output)
        self.assertIn("trial start 1 of 2", output)
        self.assertIn("trial ended (trial 05, reward 0.002, task completed 0); ended 1 of 2", output)
        self.assertIn("completion flag written by CaP-X: 1 trials started, 1 ended, task completed in 0", output)

    def test_a_trial_whose_video_is_there_before_its_folder_is_watched_is_counted_once(self):
        def writer():
            time.sleep(0.2)
            self.results.mkdir()
            time.sleep(0.2)
            (self.results / "initial_prompt.txt").write_text("prompt")
            # The folder is moved in with the video already in it, so no event
            # for the video itself can reach the watcher.
            staged = Path(self.parent) / "staged"
            staged.mkdir()
            (staged / "video_combined.mp4").write_bytes(b"video")
            os.rename(staged, self.results / FOLDER_DONE)
            time.sleep(0.3)
            (self.results / "aaa_done_flag").mkdir()

        status, output = self._watch(writer, between=5.0)
        self.assertEqual(status, 0, output)
        self.assertEqual(output.count("trial ended"), 1, output)
        self.assertIn("ended 1 of 2, task completed in 1", output)

    def test_no_write_within_the_limit_is_a_stall_with_its_own_exit_status(self):
        def writer():
            time.sleep(0.2)
            self.results.mkdir()
            time.sleep(0.2)
            (self.results / "initial_prompt.txt").write_text("prompt")
            # Then nothing more is written.

        status, output = self._watch(writer, between=1.0)
        self.assertEqual(status, run_watch.STALL_EXIT, output)
        self.assertIn("trial start 1 of 2", output)
        self.assertIn("STALLED: CaP-X wrote no file for 1 s", output)
        self.assertIn("1 trials started, 0 ended", output)

    def test_no_results_folder_within_the_limit_is_a_stall(self):
        args = argparse.Namespace(parent=self.parent, results="results",
                                  snapshot=os.path.join(self.parent, "snapshot.txt"), trials=2,
                                  first=0.5, between=0.5, stop=1.0, image="no-such-image-for-this-test")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = run_watch.watch(args)
        self.assertEqual(status, run_watch.STALL_EXIT)
        self.assertIn("STALLED: no results folder within 0.5 s", output.getvalue())


class KillCapxChildrenTest(unittest.TestCase):
    def test_only_the_children_of_the_capx_process_are_killed(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, True)
        launch = Path(folder) / "launch.py"
        # The stand-in has a command line that holds launch.py and one child
        # (sleep). It reports the child's process number, then waits for the
        # child and reports how it ended: that report is the event the test waits for.
        launch.write_text(
            "import subprocess, sys, time\n"
            "child = subprocess.Popen(['sleep', '60'])\n"
            "print(child.pid, flush=True)\n"
            "print('child ended', child.wait(), flush=True)\n"
            "time.sleep(60)\n"
        )
        stand_in = subprocess.Popen([sys.executable, str(launch)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(stand_in.stdout.close)
        self.addCleanup(stand_in.wait)
        self.addCleanup(lambda: stand_in.kill())
        watchdog = threading.Timer(30.0, stand_in.kill)  # ends a hung test instead of hanging it
        watchdog.start()
        self.addCleanup(watchdog.cancel)
        child_pid = int(stand_in.stdout.readline())
        unrelated = subprocess.Popen(["sleep", "60"])
        self.addCleanup(lambda: unrelated.kill())

        result = subprocess.run(
            [sys.executable, "-"], input=run_watch.KILL_CHILDREN_OF_CAPX,
            capture_output=True, text=True, timeout=60,
        )
        self.assertIn(f"killed children of CaP-X: [{child_pid}]", result.stdout, result.stderr)
        # The stand-in's report of its child's end: -9 means SIGKILL.
        self.assertEqual(stand_in.stdout.readline().strip(), "child ended -9")
        self.assertIsNone(unrelated.poll())


if __name__ == "__main__":
    unittest.main()
