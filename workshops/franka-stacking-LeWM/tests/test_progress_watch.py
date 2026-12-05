"""Tests of the stall watcher (scripts/progress_watch.py) and of the progress lines it waits for."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import progress_watch  # noqa: E402
from franka_lewm.progress import PREFIX, Progress  # noqa: E402

WATCHER = str(Path(progress_watch.__file__))


def test_progress_line_has_count_elapsed_and_projected_end():
    now = [1000.0]
    progress = Progress(4, 'episode', clock=lambda: now[0])
    now[0] = 1010.0
    progress.count = 1
    line = progress.line('stacked')
    assert line.startswith(f'{PREFIX} episode 1 of 4 | 10 s elapsed | projected end ')
    assert line.endswith('| stacked')
    progress.count = 4
    assert 'projected end' not in progress.line()


def test_watch_moves_the_bound_only_on_progress_lines():
    watch = progress_watch.Watch(progress_watch.DEFAULT_PROGRESS, first_s=5, between_s=2, now_s=100.0)
    assert watch.deadline_s == 105.0
    assert watch.feed(b'some output\npart', 101.0) == ['some output']
    assert watch.deadline_s == 105.0 and watch.progress_lines == 0
    assert watch.feed(b'ial\n[progress] episode 1 of 2\n', 102.0) == ['partial', '[progress] episode 1 of 2']
    assert watch.deadline_s == 104.0 and watch.progress_lines == 1
    # a redrawn progress bar: the last state of the line counts
    watch.feed(b'bar 10%\rbar 20%\r[progress] step 50 of 100\n', 103.0)
    assert watch.progress_lines == 2
    watch.feed(b'no line break at the end', 103.5)
    assert watch.rest() == ['no line break at the end']


def _run(script: str, tmp_path, *options):
    log = tmp_path / 'job.log'
    job = subprocess.Popen(['bash', '-c', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    watcher = subprocess.run([sys.executable, WATCHER, '--log', str(log), *options],
                             stdin=job.stdout, capture_output=True, text=True, timeout=30)
    job.stdout.close()
    job.wait(timeout=30)
    return watcher.returncode, log.read_text()


def test_watcher_passes_a_job_that_reports_progress(tmp_path):
    code, log = _run('echo start; echo "[progress] unit 1 of 2"; echo "[progress] unit 2 of 2"; echo done',
                     tmp_path, '--first', '20', '--between', '20')
    assert code == 0
    assert log.splitlines() == ['start', '[progress] unit 1 of 2', '[progress] unit 2 of 2', 'done']


def test_watcher_stops_a_job_whose_progress_line_is_overdue(tmp_path):
    marker = tmp_path / 'stopped'
    pid_file = tmp_path / 'pid'
    # The job prints one progress line and then waits for a signal that never comes by itself;
    # the watcher's stop command ends it. Output that is not a progress line does not move the bound.
    script = f'echo $$ > {pid_file}; echo "[progress] unit 1 of 2"; echo other output; exec sleep 600'
    stop = f'bash -c "touch {marker}; kill $(cat {pid_file})"'
    code, log = _run(script, tmp_path, '--first', '20', '--between', '1', '--stop', stop,
                     '--diagnose', 'echo state-of-the-processes')
    assert code == progress_watch.STALL_EXIT
    assert marker.exists()
    assert 'STALLED: no progress line arrived while waiting for progress line 2 (bound 1 s)' in log
    assert 'process state: state-of-the-processes' in log


def test_watcher_reports_a_job_that_never_reports_progress(tmp_path):
    pid_file = tmp_path / 'pid'
    script = f'echo $$ > {pid_file}; echo no progress here; exec sleep 600'
    code, log = _run(script, tmp_path, '--first', '1', '--between', '20',
                     '--stop', f'bash -c "kill $(cat {pid_file})"')
    assert code == progress_watch.STALL_EXIT
    assert 'the first progress line (bound 1 s)' in log


@pytest.mark.parametrize('pattern,line,expected', [
    (progress_watch.DEFAULT_PROGRESS, '[progress] x', True),
    (progress_watch.DEFAULT_PROGRESS, 'text [progress] x', False),
    (r'(PASSED|FAILED|ERROR|SKIPPED)', 'tests/test_a.py::test_b PASSED [ 50%]', True),
])
def test_progress_patterns(pattern, line, expected):
    watch = progress_watch.Watch(pattern, 1, 1, 0.0)
    watch.feed(line.encode() + b'\n', 0.5)
    assert (watch.progress_lines == 1) is expected
