"""voice/flm_server.FlmServer: starting, awaiting and stopping a server of one's own. No
FastFlowLM: the program that is started is a stand-in, a Python script that prints the server's
readiness line and then stays alive.

After tests/test_flm_server.py of the project listening_and_seeing, commit
1777151: the same cases, written for unittest, this workshop's test runner.

(The stand-in is run by this Python interpreter, not as a program of its own: the folder for
temporary files may not allow running programs, and a stand-in named ``flm`` there would
silently give way to the real one.)
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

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


if __name__ == '__main__':
    unittest.main()
