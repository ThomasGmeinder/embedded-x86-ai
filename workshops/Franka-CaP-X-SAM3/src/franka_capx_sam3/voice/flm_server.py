# Copied from flm_server.py of the project listening_and_seeing, commit 1777151. Changed here:
# this note, and ``ends_with_starter`` (12 December 2026; FlmServer's text says why).
# The other measurements in its comments are that project's.
"""A FastFlowLM server of one's own, for the tests and the measurement: started, awaited, stopped.

The NPU answers one request at a time and two ``flm serve`` processes slow
each other down (measured 2026-11-26: a request that takes 1.7 to 2.2 s alone
took 4.3 to 5.7 s beside a second server at work). So a server is not
started while another one runs: that is a setup failure, not a result.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading

READY_LINE = 'WebServer started on port'


class SetupFailure(RuntimeError):
    """What must be put right before a run; never a result of the run."""


def other_servers() -> list[str]:
    """The command lines of the ``flm serve`` processes that run now."""
    found = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            words = (entry / 'cmdline').read_bytes().decode('utf-8', 'replace').split('\0')
        except OSError:
            continue  # the process ended meanwhile
        if words and os.path.basename(words[0]) == 'flm' and 'serve' in words[1:]:
            found.append(' '.join(word for word in words if word))
    return found


class FlmServer:
    """``flm serve <model> --pmode turbo`` on a free port; its output goes to ``log_path``.

    ``start()`` returns when the server has printed its own readiness line and
    raises SetupFailure when it does not. ``beside`` names servers of the same
    run that are allowed to be running (the measurement's second server).

    ``own_session`` starts the server in a session of its own. A notebook needs
    that: a Jupyter kernel that is asked to end ends the child processes of its
    own session itself, and is then ended from outside before it has run what
    was registered for its end (measured 2026-11-28 with any child process: the
    kernel ended after 2.6 s and ran no atexit function; with the child in a
    session of its own after 0.1 s, with them run). An interrupt of a cell does
    not reach such a server either. The caller must then stop the server itself.

    ``ends_with_starter`` makes Linux end the server when its starter ends, however that
    happens. A caller that is ended from outside stops nothing itself: on 12 December 2026 a
    notebook kernel was restarted with its demo up, the server of the old kernel stayed, and
    the new kernel's start was refused beside it. The server is then started through
    ``setpriv --pdeathsig TERM`` (util-linux), which sets the parent-death signal and becomes
    ``flm``: Linux sends the server SIGTERM when the thread that started it ends. Measured on
    that day with a real kernel of the notebook's kind and a stand-in server, each in a session
    of its own: without it the server was left by a restart of an idle kernel, by a restart of a
    busy one and by a killed kernel; with it the server had ended in all three, and it stayed
    from one cell to the next (cells run in the kernel's main thread). So ``start()`` must be
    called from a thread that lives as long as the server is wanted.
    """

    def __init__(self, model: str, log_path, ready_timeout_s: float = 90, beside: tuple['FlmServer', ...] = (),
                 own_session: bool = False, ends_with_starter: bool = False):
        self.model, self.log_path, self.ready_timeout_s, self.beside = model, Path(log_path), ready_timeout_s, beside
        self.own_session, self.ends_with_starter = own_session, ends_with_starter
        self.process = None
        self.base_url = None

    def start(self) -> 'FlmServer':
        flm = shutil.which('flm')
        if flm is None:
            raise SetupFailure(f'no flm on the PATH: install FastFlowLM and run "flm pull {self.model}"')
        guard = []
        if self.ends_with_starter:
            setpriv = shutil.which('setpriv')
            if setpriv is None:
                raise SetupFailure('no setpriv on the PATH (package util-linux): without it the server '
                                   'would be left behind when its starter is ended')
            guard = [setpriv, '--pdeathsig', 'TERM']
        mine = {f'--port {server.port}' for server in self.beside}
        others = [line for line in other_servers() if not any(port in line for port in mine)]
        if others:
            raise SetupFailure('another flm serve is running and would share the NPU; stop it first: '
                               + ' | '.join(others))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        self.process = subprocess.Popen(
            guard + [flm, 'serve', self.model, '--host', '127.0.0.1', '--port', str(self.port), '--pmode', 'turbo'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace',
            start_new_session=self.own_session)
        woken, ready_lines = threading.Event(), []

        def relay(process=self.process):
            with open(self.log_path, 'w', encoding='utf-8') as log:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if READY_LINE in line:
                        ready_lines.append(line)  # before the wake-up: what start() decides by
                        woken.set()
            woken.set()  # the server's output ended: it is ending without having become ready, or after it

        threading.Thread(target=relay, daemon=True).start()
        # One bounded wait for the server's own readiness line (measured: 4 to 10 s). Whether the server is
        # ready is decided by that line alone. (Asking the process whether it has ended is no answer at the
        # moment its output ends: it may not have ended yet, and a server that never became ready then passed.)
        if not woken.wait(self.ready_timeout_s) or not ready_lines:
            self.close()
            raise SetupFailure(f'flm serve {self.model} did not become ready; its log: {self.log_path}')
        self.base_url = f'http://127.0.0.1:{self.port}/v1'
        return self

    def close(self) -> None:
        if self.process is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
        self.process = None

    def __enter__(self) -> 'FlmServer':
        return self.start()

    def __exit__(self, *_) -> bool:
        self.close()
        return False
