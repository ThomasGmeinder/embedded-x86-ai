"""Checks of scripts/job.sh, run ON THE COMPUTER (job.sh needs tmux, which the container does not have).

    python3 -m unittest -v tests/host/job_sh_check.py        (from the workshop folder)

The file's name does not begin with "test_", so that pytest in the container does not pick it up.
Every case starts one real job through job.sh and reads the status job.sh returns, the exit
file and the log. Each case leaves its run folder runs/jobcheck-...; they hold a few lines each.
"""

import subprocess
import tempfile
import unittest
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[2]
JOB = str(WORKSHOP / 'scripts' / 'job.sh')


def run_job(name: str, command: str, limit: int = 20, first: int = 10, between: int = 10, stop: str = ''):
    options = ['--name', name, '--limit', str(limit), '--first', str(first), '--between', str(between)]
    if stop:
        options += ['--stop', stop]
    done = subprocess.run([JOB, *options, '--', 'bash', '-c', command], capture_output=True, text=True, timeout=90,
                          stdin=subprocess.DEVNULL)
    folder = None
    for line in done.stdout.splitlines():
        if line.startswith('exit file:'):
            folder = Path(line.split(':', 1)[1].strip()).parent
    if folder is None:
        raise AssertionError(f'job.sh did not name its exit file:\n{done.stdout}\n{done.stderr}')
    return done.returncode, (folder / 'exit').read_text().strip(), (folder / 'job.log').read_text()


class JobShCheck(unittest.TestCase):
    def test_a_job_that_reports_progress_and_ends_well_returns_0(self):
        code, exit_file, log = run_job('jobcheck-pass', 'echo "[progress] unit 1 of 1"')
        self.assertEqual((code, exit_file), (0, '0'))
        self.assertIn('[job] ended', log)

    def test_the_status_of_a_failing_command_is_kept(self):
        code, exit_file, _ = run_job('jobcheck-fail', 'echo "[progress] unit 1 of 1"; exit 5')
        self.assertEqual((code, exit_file), (5, '5'))

    def test_a_job_without_its_progress_line_is_stopped_and_returns_9(self):
        with tempfile.TemporaryDirectory() as folder:
            pid_file = Path(folder) / 'pid'
            # a job that hangs: it prints no progress line and would wait for ten minutes
            code, exit_file, log = run_job('jobcheck-stall', f'echo $$ > {pid_file}; echo started; exec sleep 600',
                                           first=1, stop=f'bash -c "kill $(cat {pid_file})"')
        self.assertEqual((code, exit_file), (9, '9'))
        self.assertIn('STALLED: no progress line arrived while waiting for the first progress line', log)
        self.assertIn('[job] STALLED', log)

    def test_a_job_that_passes_its_time_limit_returns_8(self):
        # progress is reported, so the watcher is content; the time limit ends the job
        code, exit_file, log = run_job('jobcheck-limit', 'echo "[progress] unit 1 of 2"; exec sleep 600',
                                       limit=2, first=10, between=600)
        self.assertEqual((code, exit_file), (8, '8'))
        self.assertIn('[job] TIME LIMIT', log)


if __name__ == '__main__':
    unittest.main()
