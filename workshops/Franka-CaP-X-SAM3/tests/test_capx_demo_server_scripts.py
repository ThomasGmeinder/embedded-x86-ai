"""Tests of the shell side of the live demo's server: scripts/capx_host_checks.sh
(the port and container checks that the batch launcher and capx_demo_server.sh
share) and the words the scripts accept. The checks are run here in a real
bash with stand-ins for `ss` and `docker` (bash functions of those names), so
that what they do with each answer is tested without asking this computer.
That the server really starts and stops is proved by starting and stopping
it (README, "Live demo").

They prove:
- a port that something listens on at 127.0.0.1 is refused by name, a free
  port and a port that only begins with the same digits are not, and a
  computer without `ss`, or with an `ss` that fails, is a setup failure;
- a port that must be closed is refused when something listens on it at any
  address (127.0.0.1, all addresses written as 0.0.0.0, * or [::]), passes
  when only a port with more digits listens, and a missing or failing `ss`
  is a setup failure there too;
- a running container of the image is refused, none is accepted, and a
  Docker that does not answer is a setup failure, not "no container";
- both launchers take these checks from the shared file and hold no copy;
- the in-container script takes the word "serve" in place of the number of
  trials only with the kind demo, takes the kind demo only with "serve",
  and a number outside 1 to 10 is still refused;
- both the in-container script and the batch launcher take the word
  reference-program only with one of the two demo kinds, in any order with
  solver-patch, and refuse any other word after the kind;
- capx_demo_server.sh accepts start, stop and status and nothing else;
- "stop", run in a real bash with stand-ins for `tmux` and `docker`: it
  begins to wait for the session's end event before it asks Docker to stop
  the container, and reports the exit status the exit file holds; it fails
  when the event does not come within the limit, when Docker's stop fails,
  when the session names no run, and with a container that ended with
  another status than 0; it says "incomplete" when no exit file is there;
  without a container it ends the session and waits for no event; and the
  session's process signals that event after it has written the exit file,
  under the name formed in one place;
- the server start is the demo's: both scripts name the two settings files
  alike, the computer's side copies the scene, the tasks and the web server
  launcher into the container's folder and asks port 8080 before the start
  and after the ready line, and no start of CaP-X's web server as released
  (which opens port 8080) is left in either script.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[1]
SCRIPTS = WORKSHOP / "scripts"
CHECKS = SCRIPTS / "capx_host_checks.sh"
BASH = shutil.which("bash")


class HostChecksTest(unittest.TestCase):
    def setUp(self):
        # An empty folder as the whole search path: the real `ss` and `docker` cannot be reached.
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)

    def check(self, call, stand_ins=""):
        """Runs one check in a real bash. The stand-ins are bash functions named like the
        programs they stand for (this computer's /tmp does not let a program file run)."""
        done = subprocess.run([BASH, "-c", f'{stand_ins}\n. "{CHECKS}"; {call}'], env={"PATH": self.folder},
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30)
        return done.returncode, done.stdout.strip(), done.stderr.strip()

    # What `ss -ltn` prints.
    LISTENING = ("ss() {\n"
                 "echo \"asked: $*\" >&2\n"
                 "echo 'State  Recv-Q Send-Q Local Address:Port  Peer Address:Port'\n"
                 "echo 'LISTEN 0      511        127.0.0.1:8132       0.0.0.0:*'\n"
                 "echo 'LISTEN 0      4096         0.0.0.0:22         0.0.0.0:*'\n"
                 "echo 'LISTEN 0      511        127.0.0.1:81149      0.0.0.0:*'\n"
                 "}")

    def test_a_port_in_use_is_refused_by_name_and_a_free_one_is_not(self):
        # The sockets are asked for once, with the listening TCP sockets as numbers.
        self.assertEqual(self.check("ports_must_be_free 8200 8132 8116", self.LISTENING),
                         (3, "SETUP FAILURE: port 8132 is already in use; stop what uses it first", "asked: -ltn"))

    def test_free_ports_pass_also_when_another_port_begins_with_the_same_digits(self):
        # 81149 listens; 8114 does not. Port 22 listens on all addresses, which the check does not look at.
        self.assertEqual(self.check("ports_must_be_free 8200 8114 813 22", self.LISTENING), (0, "", "asked: -ltn"))

    def test_a_computer_without_ss_is_a_setup_failure(self):
        self.assertEqual(self.check("ports_must_be_free 8200"), (3, "SETUP FAILURE: ss is missing", ""))

    def test_an_ss_that_fails_is_a_setup_failure_and_not_nothing_listens(self):
        self.assertEqual(self.check("ports_must_be_free 8200", "ss() { echo 'cannot open netlink socket' >&2; return 1; }"),
                         (3, "SETUP FAILURE: ss -ltn failed; which ports are in use is not known", "cannot open netlink socket"))

    # What `ss -ltn` prints when sockets listen on all addresses, in the three ways ss writes that.
    OPEN = ("ss() {\n"
            "echo \"asked: $*\" >&2\n"
            "echo 'State  Recv-Q Send-Q Local Address:Port  Peer Address:Port'\n"
            "echo 'LISTEN 0      128          0.0.0.0:8080       0.0.0.0:*'\n"
            "echo 'LISTEN 0      128                *:8081             *:*'\n"
            "echo 'LISTEN 0      128             [::]:8082          [::]:*'\n"
            "echo 'LISTEN 0      511        127.0.0.1:8083       0.0.0.0:*'\n"
            "echo 'LISTEN 0      128          0.0.0.0:18084      0.0.0.0:*'\n"
            "}")

    def test_a_port_that_must_be_closed_is_refused_on_whatever_address_something_listens(self):
        for port in ("8080", "8081", "8082", "8083"):
            self.assertEqual(self.check(f"ports_must_be_closed 8084 {port}", self.OPEN),
                             (3, f"SETUP FAILURE: something listens on port {port} (asked for every address of this computer)",
                              "asked: -ltn"), port)

    def test_a_closed_port_passes_also_when_a_port_with_more_digits_listens(self):
        # 18084 listens; 8084 and 808 do not. The peer column's "*" is no port.
        self.assertEqual(self.check("ports_must_be_closed 8084 808 1808", self.OPEN), (0, "", "asked: -ltn"))
        # Unlike ports_must_be_free, which looks at 127.0.0.1 only and lets 8080 on 0.0.0.0 pass.
        self.assertEqual(self.check("ports_must_be_free 8080", self.OPEN), (0, "", "asked: -ltn"))

    def test_for_a_port_that_must_be_closed_a_missing_or_failing_ss_is_a_setup_failure(self):
        self.assertEqual(self.check("ports_must_be_closed 8080"), (3, "SETUP FAILURE: ss is missing", ""))
        self.assertEqual(self.check("ports_must_be_closed 8080", "ss() { echo 'cannot open netlink socket' >&2; return 1; }"),
                         (3, "SETUP FAILURE: ss -ltn failed; which ports are in use is not known", "cannot open netlink socket"))

    def test_a_running_container_of_the_image_is_refused_and_none_is_accepted(self):
        self.assertEqual(self.check("no_container_of_image ryzerdocker", 'docker() { echo "asked: $*" >&2; echo 738575a2f401; }'),
                         (3, "SETUP FAILURE: a container of the image ryzerdocker is already running; stop it first",
                          "asked: ps -q --filter ancestor=ryzerdocker"))
        self.assertEqual(self.check("no_container_of_image ryzerdocker", "docker() { return 0; }"), (0, "", ""))

    def test_a_docker_that_does_not_answer_is_a_setup_failure_and_not_no_container(self):
        self.assertEqual(self.check("no_container_of_image ryzerdocker", "docker() { echo 'permission denied' >&2; return 1; }"),
                         (3, "SETUP FAILURE: Docker does not answer for this user (docker ps failed); start Docker first",
                          "permission denied"))

    def test_both_launchers_take_the_checks_from_the_shared_file_and_hold_no_copy(self):
        for name in ("capx_cubes_gemini_writer_gemma_pictures.sh", "capx_demo_server.sh"):
            text = (SCRIPTS / name).read_text()
            self.assertIn('. "$here/capx_host_checks.sh" || exit 3', text, name)
            self.assertIn("ports_must_be_free ", text, name)
            self.assertIn("no_container_of_image ", text, name)
            self.assertNotIn("ss -ltn", text, name)
            self.assertNotIn("already in use", text, name)
            # The pattern with which the shared file looks for a port on any address.
            self.assertNotIn('":$port "', text, name)
        self.assertEqual(CHECKS.read_text().count("ss -ltn)"), 1)

    def test_the_server_start_is_the_demos_with_port_8080_asked_before_and_after(self):
        host = (SCRIPTS / "capx_demo_server.sh").read_text()
        container = (SCRIPTS / "capx_cubes_gemini_writer_in_ryzers.sh").read_text()
        # Both scripts name the two settings files alike.
        self.assertIn('orders="red-on-green green-on-red"', host)
        self.assertIn("/ryzers/cap-x/outputs/run-logs/$run-settings-$order.yaml", host)
        self.assertIn("for order in red-on-green green-on-red; do", container)
        self.assertIn('"$logs/$run-settings-$order.yaml"', container)
        self.assertIn('logs=/ryzers/cap-x/outputs/run-logs\n', container)
        self.assertIn('config="$logs/$run-settings-red-on-green.yaml"', container)
        self.assertIn('config_green="$logs/$run-settings-green-on-red.yaml"', container)
        # The computer's side copies what the container's side loads from /root/.cache.
        copied = host[host.index('    cp "$container_script"'):host.index('"$ryzers_folder/llamacpp_cache/"')]
        for variable, file in (("scene_module", "capx_demo_scene.py"), ("tasks_module", "capx_demo_tasks.py"),
                               ("server_launcher", "capx_demo_server_in_ryzers.py")):
            self.assertIn(f'{variable}="$here/{file}"', host)
            self.assertIn(f'"${variable}"', copied)
            self.assertIn(f"{variable}=/root/.cache/{file}", container)
            self.assertTrue((SCRIPTS / file).is_file(), file)
        self.assertIn('python3 "$server_launcher" 8200 ', container)
        # Port 8080: asked before the container starts and again after its ready line.
        self.assertIn("viewer_port=8080", host)
        start = host[host.index("\nstart)\n"):host.index("\nrun-in-session)\n")]
        before, _, after = start.partition('*"DEMO SERVER READY"*)')
        self.assertEqual(before.count('ports_must_be_closed "$viewer_port"'), 1)
        self.assertLess(before.index('ports_must_be_closed "$viewer_port"'), before.index("tmux new-session"))
        self.assertEqual(after.count('ports_must_be_closed "$viewer_port"'), 1)
        self.assertIn('bash "$here/capx_demo_server.sh" stop\n        exit 4',
                      after[after.index('ports_must_be_closed "$viewer_port"'):])
        # No start of CaP-X's web server as released is left, and no settings but the demo's.
        for text in (host, container):
            self.assertNotIn("capx.web.server ", text)
            self.assertNotIn("-m capx.web", text)
        self.assertIn("\nkind=demo\n", host)
        self.assertNotIn("kind=gpt-oss-fixes", host)


class WordsTest(unittest.TestCase):
    def run_script(self, name, *words, folder=SCRIPTS):
        done = subprocess.run([BASH, str(folder / name), *words], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=30)
        return done.returncode, done.stdout

    def run_host_script(self, name, *words):
        """A script of the computer's side, run as a copy of the scripts folder beside an empty
        third_party/Ryzers. Both such scripts find the Ryzers clone before they read their words,
        and git ignores that clone: a fresh copy of the repository has none, and the scripts would
        end with status 3 there before any word is looked at."""
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        shutil.copytree(SCRIPTS, folder / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        (folder / "third_party" / "Ryzers").mkdir(parents=True)
        return self.run_script(name, *words, folder=folder / "scripts")

    def test_serve_and_the_kind_demo_are_taken_only_together(self):
        script = "capx_cubes_gemini_writer_in_ryzers.sh"
        for words in (("serve",), ("serve", "run"), ("serve", "run", "results"), ("serve", "run", "results", "capx"),
                      ("serve", "run", "results", "measure-truth"), ("serve", "run", "results", "gpt-oss-fixes"),
                      ("serve", "run", "results", "gpt-oss-fixes", "solver-patch"),
                      ("serve", "run", "results", "demo-red-on-green", "solver-patch"),
                      ("serve", "run", "red,green", "demo", "other"),
                      ("serve", "run", "red,green", "demo", "reference-program"),
                      ("1", "run", "red,green", "demo"), ("1", "run", "red,green", "demo", "solver-patch")):
            status, printed = self.run_script(script, *words)
            self.assertEqual(status, 2, words)
            self.assertTrue(printed.startswith("usage: "), words)
        # Together the words are accepted: the script goes on to its readiness check, which fails
        # on this computer because it is not the container.
        for words in (("serve", "run", "red,green", "demo", "solver-patch"), ("serve", "run", "red,green", "demo")):
            status, printed = self.run_script(script, *words)
            self.assertEqual(status, 3, words)
            self.assertNotIn("usage: ", printed)
            self.assertIn("SETUP FAILURE", printed)

    def test_a_number_of_trials_outside_1_to_10_is_still_refused(self):
        for trials in ("0", "11", "", "two", "1x"):
            status, printed = self.run_script("capx_cubes_gemini_writer_in_ryzers.sh", trials, "run", "results", "gpt-oss-fixes")
            self.assertEqual(status, 2, trials)
            self.assertTrue(printed.startswith("usage: "), trials)

    def test_reference_program_is_taken_only_with_a_demo_kind(self):
        script = "capx_cubes_gemini_writer_in_ryzers.sh"
        for words in (("1", "run", "results", "gpt-oss-fixes", "reference-program"),
                      ("1", "run", "results", "measure-truth-top-grasp", "solver-patch", "reference-program"),
                      ("1", "run", "results", "demo-green-on-red", "reference"),
                      ("serve", "run", "results", "demo-green-on-red"),
                      ("serve", "run", "results", "gpt-oss-fixes", "reference-program")):
            status, printed = self.run_script(script, *words)
            self.assertEqual(status, 2, words)
            self.assertTrue(printed.startswith("usage: "), words)
        # Accepted, in either order with solver-patch: the script goes on to its readiness check,
        # which fails on this computer because it is not the container.
        for words in (("1", "run", "results", "demo-green-on-red", "reference-program"),
                      ("1", "run", "results", "demo-red-on-green", "solver-patch", "reference-program"),
                      ("1", "run", "results", "demo-green-on-red", "reference-program", "solver-patch"),
                      ("1", "run", "results", "demo-red-on-green")):
            status, printed = self.run_script(script, *words)
            self.assertEqual(status, 3, words)
            self.assertNotIn("usage: ", printed)
            self.assertIn("SETUP FAILURE", printed)

    def test_the_batch_launcher_refuses_words_it_does_not_know_before_it_checks_anything(self):
        script = "capx_cubes_gemini_writer_gemma_pictures.sh"
        for words in (("1", "600", "gpt-oss-fixes", "reference-program"),
                      ("1", "600", "measure-truth", "reference-program"),
                      ("1", "600", "demo-green-on-red", "other"),
                      ("1", "600", "demo-green-on-red", "solver-patch", "reference"),
                      ("1", "600", "measure-truth", "solver-patch")):
            status, printed = self.run_host_script(script, *words)
            self.assertEqual(status, 2, words)
            self.assertTrue(printed.startswith("usage: "), words)
            self.assertNotIn("readiness check", printed)

    def test_the_demo_server_script_accepts_start_stop_and_status_and_nothing_else(self):
        for words in ((), ("restart",), ("serve",)):
            status, printed = self.run_host_script("capx_demo_server.sh", *words)
            self.assertEqual(status, 2, words)
            self.assertIn("start|stop|status", printed)
        text = (SCRIPTS / "capx_demo_server.sh").read_text()
        for word in ("start)", "stop)", "status)"):
            self.assertIn("\n" + word + "\n", text)


class StopTest(unittest.TestCase):
    """"stop" of capx_demo_server.sh, run in a real bash on a copy of the script in a folder of
    its own, with bash functions in place of `tmux` and `docker`. The session's end event is a
    named pipe here: the stand-in for `tmux wait-for <event>` blocks until something is written
    into it, as tmux blocks until the event is signalled. In the copy the limit for that event
    is 1 s instead of 4 s; what happens at the limit is the same."""

    RUN = "demo-test"
    EVENT = "capx-demo-server-ended-demo-test"
    STAND_INS = r'''
tmux() {
    echo "tmux $*" >> "$CALLS"
    case "$1" in
        has-session) return 0 ;;
        show-environment) echo "CAPX_DEMO_RUN=$RUN_NAMED" ;;
        wait-for)
            if [ "$2" = -S ]; then echo signalled > "$EVENT_PIPE"; return 0; fi
            read -r _ < "$EVENT_PIPE" ;;
        kill-session) return 0 ;;
        *) return 1 ;;
    esac
}
docker() {
    echo "docker $*" >> "$CALLS"
    case "$1" in
        ps) [ -z "$CONTAINER" ] || echo "$CONTAINER" ;;
        stop) eval "$ON_DOCKER_STOP" ;;
    esac
}
export -f tmux docker
'''
    # What the session's process does when the container has stopped: it writes the exit file, then signals.
    SESSION_ENDS = 'echo {status} > "$EXIT_FILE"; echo signalled > "$EVENT_PIPE"'

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, True)
        (self.folder / "scripts").mkdir()
        (self.folder / "third_party" / "Ryzers").mkdir(parents=True)
        (self.folder / "runs" / self.RUN).mkdir(parents=True)
        text = (SCRIPTS / "capx_demo_server.sh").read_text()
        self.assertEqual(text.count("\nsession_end_limit=4\n"), 1)
        self.script = self.folder / "scripts" / "capx_demo_server.sh"
        self.script.write_text(text.replace("\nsession_end_limit=4\n", "\nsession_end_limit=1\n"))
        shutil.copy(CHECKS, self.folder / "scripts")
        self.calls = self.folder / "calls"
        self.calls.write_text("")
        self.pipe = self.folder / "event"
        os.mkfifo(self.pipe)

    def stop(self, on_docker_stop, container="9493fcf5c86a", run_named=RUN):
        environment = dict(os.environ, CALLS=str(self.calls), EVENT_PIPE=str(self.pipe),
                           EXIT_FILE=str(self.folder / "runs" / self.RUN / "exit"), RUN_NAMED=run_named,
                           CONTAINER=container, ON_DOCKER_STOP=on_docker_stop)
        done = subprocess.run([BASH, "-c", f'{self.STAND_INS}\nbash "{self.script}" stop'], env=environment,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30)
        return done.returncode, done.stdout, self.calls.read_text().splitlines()

    def test_stop_waits_for_the_sessions_end_event_and_reports_the_exit_file(self):
        # The stand-in for Docker's stop can only write into the pipe once the script's wait reads
        # from it: this run ends only because the wait began before Docker was asked to stop.
        status, printed, calls = self.stop(self.SESSION_ENDS.format(status=0))
        self.assertEqual(status, 0, printed)
        self.assertIn(f"run {self.RUN}: the container ended with exit status 0", printed)
        self.assertIn(f"tmux wait-for {self.EVENT}", calls)
        self.assertIn("docker stop --timeout 32 9493fcf5c86a", calls)
        # Nothing asks for the session's process number, and nothing signals the event from this side.
        self.assertFalse([call for call in calls if "display-message" in call or "wait-for -S" in call], calls)

    def test_a_container_that_ended_with_another_status_fails_with_5(self):
        status, printed, _ = self.stop(self.SESSION_ENDS.format(status=7))
        self.assertEqual(status, 5, printed)
        self.assertIn("the container ended with exit status 7", printed)

    def test_stop_fails_when_the_event_does_not_come_and_ends_its_own_wait(self):
        status, printed, calls = self.stop("true")
        self.assertEqual(status, 4, printed)
        self.assertIn("FAILED: the session had not said that it ended 1 s after the container stopped "
                      f"(event {self.EVENT})", printed)
        self.assertEqual(calls[-1], f"tmux wait-for -S {self.EVENT}")

    def test_stop_fails_when_dockers_stop_fails_and_ends_its_own_wait(self):
        status, printed, calls = self.stop("return 1")
        self.assertEqual(status, 4, printed)
        self.assertIn("FAILED: docker stop failed", printed)
        # Docker's stop fails at once, so the wait that the script began in the background may note
        # its call before or after this signal: the signal is asked for, not its place in the record.
        self.assertIn(f"tmux wait-for -S {self.EVENT}", calls)

    def test_an_event_without_an_exit_file_is_incomplete(self):
        # tmux also wakes the wait when its server ends; only the exit file says how the container ended.
        status, printed, _ = self.stop('echo signalled > "$EVENT_PIPE"')
        self.assertEqual(status, 6, printed)
        self.assertIn(f"INCOMPLETE: no exit file in runs/{self.RUN}/", printed)

    def test_without_a_container_the_session_is_ended_and_no_event_is_waited_for(self):
        status, printed, calls = self.stop("true", container="")
        self.assertEqual(status, 6, printed)
        self.assertIn("no container of the image ryzerdocker is running; ending the session", printed)
        self.assertIn("tmux kill-session -t =capx-demo-server", calls)
        self.assertFalse([call for call in calls if "wait-for" in call or call.startswith("docker stop")], calls)

    def test_a_session_that_names_no_run_is_left_as_it_is(self):
        status, printed, calls = self.stop("true", run_named="")
        self.assertEqual(status, 4, printed)
        self.assertIn("FAILED: the session capx-demo-server names no run", printed)
        self.assertFalse([call for call in calls if call.startswith("docker")], calls)

    def test_the_sessions_process_signals_the_event_after_it_has_written_the_exit_file(self):
        text = (SCRIPTS / "capx_demo_server.sh").read_text()
        session = text[text.index("\nrun-in-session)\n"):text.index("\nstop)\n")]
        written = session.index('printf \'%s\\n\' "$code" > "$logs/exit"')
        signalled = session.index('tmux wait-for -S "$(ended_event_of_run "$run")"')
        self.assertLess(written, signalled)
        self.assertLess(signalled, session.index('exit "$code"'))
        # The event's name is formed in one place, and "stop" takes it from there.
        self.assertEqual(text.count("%s-ended-%s"), 1)
        self.assertNotIn("$session-ended", text)
        self.assertIn("ended_event_of_run() { printf '%s-ended-%s\\n' \"$session\" \"$1\"; }", text)
        self.assertIn('ended_event="$(ended_event_of_run "$run")"', text)
        # The stop does not wait for a process number to disappear.
        self.assertNotIn("tail --pid", text[text.index("\nstop)\n"):text.index("\nstatus)\n")])


if __name__ == "__main__":
    unittest.main()
