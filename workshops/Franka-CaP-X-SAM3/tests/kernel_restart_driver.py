"""A real notebook kernel starts a stand-in for Gemma's server and is then restarted.

Run by tests/test_voice_flm_server.py with the workshop's .venv (Jupyter's packages are there,
not in the interpreter that runs the unit tests):

    .venv/bin/python tests/kernel_restart_driver.py <the workshop's src folder> <a folder with the stand-in "serve">

The kernel is started and restarted through jupyter_client's KernelManager, as JupyterLab's
server does it (jupyter_server/services/kernels/handlers.py calls restart_kernel(kernel_id);
that is now=False: an interrupt, a shutdown request, then SIGTERM and SIGKILL when the kernel
does not end). A cell starts the stand-in the way the demo starts Gemma's server
(``own_session=True, ends_with_starter=True``); a second cell asks whether it still runs; then the
kernel is restarted and the stand-in's end is awaited on its pidfd.

Prints one line "FACT ..." per thing found; the test compares those lines. Exit status 0 when it
ran through, whatever it found.

Every wait is one wait with a bound: for an answer of the kernel, and for the stand-in's end.
"""
import os
import select
import signal
import sys

from jupyter_client.manager import KernelManager

LIMIT_S = 10  # the bound of each wait, as in tests/test_voice_flm_server.py (its text says what was measured)

START = '''
import sys, threading
sys.path.insert(0, {src!r})
from franka_capx_sam3.voice import flm_server
which = flm_server.shutil.which
flm_server.shutil.which = lambda name: sys.executable if name == "flm" else which(name)
flm_server.other_servers = lambda: []
server = flm_server.FlmServer("a-model", "server.log", own_session=True, ends_with_starter=True).start()
print(server.process.pid, threading.current_thread().name)
'''


def cell(client, code: str) -> str:
    """Runs one cell; returns what it printed. A cell that fails ends the driver with its error."""
    said = []

    def hook(message):
        kind, content = message["msg_type"], message["content"]
        if kind == "stream":
            said.append(content["text"])
        elif kind == "error":
            said.append(f"{content['ename']}: {content['evalue']}")

    reply = client.execute_interactive(code, timeout=LIMIT_S, output_hook=hook)
    text = "".join(said).strip()
    if reply["content"]["status"] != "ok":
        raise SystemExit(f"a cell failed: {text}")
    return text


def main(src: str, folder: str) -> int:
    manager = KernelManager()  # the kernel "python3": this interpreter with ipykernel, as the notebook's kernel
    manager.start_kernel(cwd=folder)
    client = manager.client()
    client.start_channels()
    server = None
    try:
        client.wait_for_ready(timeout=LIMIT_S)
        pid, thread = cell(client, START.format(src=src)).split()
        server = os.pidfd_open(int(pid))
        print(f"FACT the cell ran in the thread {thread}", flush=True)
        print(f"FACT in the next cell the server runs: {cell(client, 'print(server.process.poll() is None)')}", flush=True)
        manager.restart_kernel(now=False)
        ended = bool(select.select([server], [], [], LIMIT_S)[0])
        print(f"FACT after the restart the server has ended: {ended}", flush=True)
        return 0
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
        if server is not None and not select.select([server], [], [], 0)[0]:
            signal.pidfd_send_signal(server, signal.SIGTERM)  # nothing is left behind by a failing test


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
