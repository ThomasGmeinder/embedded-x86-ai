"""voice/flm_server.FlmServer: starting, awaiting and stopping a server of one's own. No
FastFlowLM: the program that is started is a stand-in, a Python script that prints the server's
readiness line and then stays alive.

After tests/test_flm_server.py of the project listening_and_seeing, commit
1777151: the same cases, written for unittest, this workshop's test runner.

(The stand-in is run by this Python interpreter, not as a program of its own: the folder for
temporary files may not allow running programs, and a stand-in named ``flm`` there would
silently give way to the real one.)

This workshop's own cases, for ``ends_with_starter`` (the user's failure of 12 December 2026: a
restarted kernel left Gemma's server behind and the next start was refused beside it):
- a server whose starter is killed is ended by Linux, and one started without
  ``ends_with_starter`` is left (the starter is another process here, killed with SIGKILL);
- a server that a real notebook kernel started stays from one cell to the next and has ended
  when the kernel was restarted the way JupyterLab restarts it (tests/kernel_restart_driver.py,
  run with the workshop's .venv, which has Jupyter's packages);
- without ``setpriv`` such a start is a setup failure.
"""
import os
import select
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / 'src'))

from franka_capx_sam3.voice import flm_server  # noqa: E402
from franka_capx_sam3.voice.flm_server import FlmServer, SetupFailure  # noqa: E402

READY = ('import sys, time\n'
         'print("[FLM]  WebServer started on port %s with 10 I/O threads" % sys.argv[5], flush=True)\n'
         'time.sleep(600)\n')
ENDS_AT_ONCE = 'import sys\nprint("no NPU found", flush=True)\nsys.exit(3)\n'
CLOSES_ITS_OUTPUT_AND_LINGERS = ('import time\nprint("no NPU found", flush=True)\n'
                                 '__import__("os").close(1); __import__("os").close(2)\ntime.sleep(600)\n')


class FlmServerTest(unittest.TestCase):
    """FlmServer starts a stand-in: "<this python> serve <model> --host ... --port N ...", with
    ``serve`` a script in the working folder. No other server counts as running, whatever really
    runs on this machine."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.put(READY)
        here = os.getcwd()
        os.chdir(self.folder)
        self.addCleanup(os.chdir, here)
        self.patch(flm_server.shutil, 'which', lambda name: sys.executable if name == 'flm' else None)
        self.patch(flm_server, 'other_servers', lambda: [])

    def put(self, script):
        (self.folder / 'serve').write_text(script)

    def patch(self, owner, name, value):
        patcher = mock.patch.object(owner, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_start_returns_on_the_servers_readiness_line_and_close_ends_the_server(self):
        server = FlmServer('a-model', self.folder / 'server.log').start()
        try:
            self.assertEqual(server.base_url, f'http://127.0.0.1:{server.port}/v1')
            self.assertIsNone(server.process.poll())
            self.assertEqual((self.folder / 'server.log').read_text(),
                             f'[FLM]  WebServer started on port {server.port} with 10 I/O threads\n')
            process = server.process
        finally:
            server.close()
        self.assertIsNotNone(process.poll())
        self.assertIsNone(server.process)
        server.close()  # closing again does nothing

    def test_the_server_is_started_in_a_session_of_its_own_only_when_asked_for(self):
        with FlmServer('a-model', self.folder / 'plain.log') as plain:
            # This process's session: a kernel would end it with itself.
            self.assertEqual(os.getsid(plain.process.pid), os.getsid(0))
        with FlmServer('a-model', self.folder / 'own.log', own_session=True) as own:
            self.assertEqual(os.getsid(own.process.pid), own.process.pid)
            self.assertNotEqual(own.process.pid, os.getsid(0))
            process = own.process
        self.assertIsNotNone(process.poll())  # still ended by close()

    def test_a_server_that_does_not_print_its_readiness_line_is_a_setup_failure(self):
        """Whether it ends at once, or closes its output and lingers: it never became ready."""
        for name, script in (('ends at once', ENDS_AT_ONCE), ('lingers', CLOSES_ITS_OUTPUT_AND_LINGERS)):
            with self.subTest(name):
                self.put(script)
                server = FlmServer('a-model', self.folder / 'server.log')
                with self.assertRaisesRegex(SetupFailure, 'did not become ready; its log: .*server.log'):
                    server.start()
                self.assertIn('no NPU found', (self.folder / 'server.log').read_text())
                # It was stopped, and nothing points at it.
                self.assertIsNone(server.process)
                self.assertIsNone(server.base_url)

    def test_no_server_is_started_beside_another_one_or_without_the_program(self):
        self.patch(flm_server, 'other_servers', lambda: ['flm serve another-model --port 1234'])
        with self.assertRaisesRegex(
                SetupFailure, 'another flm serve is running and would share the NPU.*--port 1234'):
            FlmServer('a-model', self.folder / 'server.log').start()
        self.patch(flm_server, 'other_servers', lambda: [])
        self.patch(flm_server.shutil, 'which', lambda name: None)
        with self.assertRaisesRegex(SetupFailure, 'no flm on the PATH'):
            FlmServer('a-model', self.folder / 'server.log').start()

    def test_a_server_that_is_to_end_with_its_starter_is_not_started_without_setpriv(self):
        # setUp's stand-in for shutil.which knows "flm" only.
        server = FlmServer('a-model', self.folder / 'server.log', own_session=True, ends_with_starter=True)
        with self.assertRaisesRegex(SetupFailure, 'no setpriv on the PATH'):
            server.start()
        self.assertIsNone(server.process)


# The bound of each wait of the tests below, as in tests/test_demo_session.py. Measured on
# 12 December 2026 with a real kernel (runs/kernel-restart-1/cases.log): a server's end was known
# 0.12 s and 0.22 s after a restart was asked for, the restart included.
LIMIT_S = 10
# A starter of its own: it starts the stand-in server the way the demo starts Gemma's (a session
# of its own), prints the server's process number and then stays until it is killed.
STARTER = (
    'import sys\n'
    'from franka_capx_sam3.voice import flm_server\n'
    'which = flm_server.shutil.which\n'
    'flm_server.shutil.which = lambda name: sys.executable if name == "flm" else which(name)\n'
    'flm_server.other_servers = lambda: []\n'
    'server = flm_server.FlmServer("a-model", "server.log", own_session=True,\n'
    '                              ends_with_starter=sys.argv[1] == "ends-with-starter").start()\n'
    'print(server.process.pid, flush=True)\n'
    'sys.stdin.read()\n')


def has_ended(pidfd: int, wait_s: float) -> bool:
    """A process's pidfd becomes readable when the process has ended: one wait of at most
    ``wait_s`` for that; with 0, whether it has ended now."""
    return bool(select.select([pidfd], [], [], wait_s)[0])


@unittest.skipUnless(hasattr(os, 'pidfd_open'), 'os.pidfd_open is needed (Linux 5.3, Python 3.9)')
class AServerWhoseStarterIsEnded(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / 'serve').write_text(READY)

    def end(self, pidfd: int) -> None:
        if not has_ended(pidfd, 0):
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            has_ended(pidfd, LIMIT_S)
        os.close(pidfd)

    def started_by_a_process_that_is_then_killed(self, how: str) -> int:
        """The pidfd of a stand-in server whose starter was killed with SIGKILL."""
        starter = subprocess.Popen(
            [sys.executable, '-c', STARTER, how], cwd=self.folder, text=True,
            env={**os.environ, 'PYTHONPATH': str(WORKSHOP / 'src')}, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.addCleanup(starter.stdout.close)
        self.addCleanup(starter.stdin.close)
        self.addCleanup(starter.wait)
        self.addCleanup(starter.kill)
        said = starter.stdout.readline()  # the server's process number, or nothing when the start failed
        self.assertTrue(said.strip().isdigit(), f'the starter did not start a server; it said {said!r}')
        server = os.pidfd_open(int(said))
        self.addCleanup(self.end, server)
        self.assertFalse(has_ended(server, 0), 'the server ended before its starter was killed')
        starter.kill()
        starter.wait()
        return server

    def test_a_server_that_ends_with_its_starter_is_ended_by_linux_when_the_starter_is_killed(self):
        server = self.started_by_a_process_that_is_then_killed('ends-with-starter')
        self.assertTrue(has_ended(server, LIMIT_S), 'the server is still running after its starter was killed')

    def test_a_server_started_without_it_is_left_when_its_starter_is_killed(self):
        # What happened to the user: the state right after the starter's end is known.
        server = self.started_by_a_process_that_is_then_killed('plain')
        self.assertFalse(has_ended(server, 0))

    def test_a_server_started_in_a_notebook_kernel_stays_between_cells_and_has_ended_after_a_restart(self):
        python = WORKSHOP / '.venv' / 'bin' / 'python'
        if not python.exists():
            self.skipTest("the workshop's .venv is not set up: run scripts/setup.sh")
        done = subprocess.run([str(python), str(WORKSHOP / 'tests' / 'kernel_restart_driver.py'),
                               str(WORKSHOP / 'src'), str(self.folder)],
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(done.returncode, 0, done.stdout)
        facts = [line for line in done.stdout.splitlines() if line.startswith('FACT ')]
        self.assertEqual(facts, ['FACT the cell ran in the thread MainThread',
                                 'FACT in the next cell the server runs: True',
                                 'FACT after the restart the server has ended: True'], done.stdout)


if __name__ == '__main__':
    unittest.main()
