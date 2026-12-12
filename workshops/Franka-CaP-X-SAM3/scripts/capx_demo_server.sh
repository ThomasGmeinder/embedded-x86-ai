#!/usr/bin/env bash
# Starts and stops the server side of the live cube stacking demo. It runs ON
# THE COMPUTER, not in a container.
#
#   scripts/capx_demo_server.sh start       start the container and return when its web server listens
#   scripts/capx_demo_server.sh stop        stop the container and return when it has ended
#   scripts/capx_demo_server.sh status      say whether it is up, still starting or not up, and for which run
#   scripts/capx_demo_server.sh wait-ready  for a start whose caller is gone: return when its web server listens
#
# What "start" brings up, all inside one container of the image ryzerdocker
# (built by AMD's Ryzers package capx from github.com/capgym/cap-x, commit
# 53e9966), by capx_cubes_gemini_writer_in_ryzers.sh with the word "serve":
# - GPT-OSS-20B on llama.cpp at http://127.0.0.1:8132, which writes the
#   program of a trial;
# - CaP-X's three model servers (SAM 3 on 8114, Contact-GraspNet on 8115,
#   PyRoKI on 8116), started by CaP-X's own launcher;
# - the demo's web server at http://127.0.0.1:8200: CaP-X's own web
#   application, started by capx_demo_server_in_ryzers.py, which builds the
#   cube scene and draws its first layout before any trial and adds three
#   addresses for the demo (/demo/camera, /demo/scene, /demo/new-scene). A
#   trial is started by a request to it (src/franka_capx_sam3/capx_client.py)
#   that names the settings file of the wanted order, and it sends what
#   happens in the trial as events over a WebSocket.
# The settings are those of the two demo kinds with solver-patch
# (demo-red-on-green and demo-green-on-red in capx_stack_check_config.py; see
# capx_cubes_gemini_writer_gemma_pictures.sh for their batch runs): no picture
# model, no relay, no request to Google, no key.
#
# Ryzers runs a container with --network=host, so all these ports are this
# computer's own. The five servers above are bound to 127.0.0.1 and cannot be
# reached from another computer.
# CaP-X's 3D viewer (viser) is not started. CaP-X's web application asks for
# it with every trial (capx/web/async_trial_runner.py lines 131-134), and
# CaP-X's simulation would then listen on port 8080 on all of this computer's
# network interfaces without a login (the web server's log of the run
# demo-20261212-114607, which ran CaP-X's web server as released, says
# "server listening on 0.0.0.0:8080"). The demo's scene answers that request
# with "no viewer" in the place CaP-X's simulation has for it
# (capx_demo_scene.py, _init_viser_debug); nothing of CaP-X is changed for
# it. "start" refuses to start while something listens on port 8080, and
# after the web server is ready it asks again: if something listens there
# then, it stops the container and fails.
#
# The container runs in the tmux session capx-demo-server (it needs a
# terminal: Ryzers starts it with "docker run -it"). That session is the one
# record that this script's container runs; it also holds the run's name.
# Whether the web server in it listens is said by the container's ready line
# (see ready_line), not by the session. The
# logs of this side are in runs/<run name>/ in this workshop folder:
# container.log (everything the container prints), record.txt, and exit (the
# exit status of the container, written when it has ended). When the exit
# file is written, the session's process signals the tmux event
# capx-demo-server-ended-<run name>; "stop" waits for that event. The
# container writes its own logs to packages/robotics/capx/outputs/run-logs/.
set -u

here="$(cd "$(dirname "$0")" && pwd)"
ryzers_folder="$(cd "$here/../third_party/Ryzers" && pwd)" || exit 3
runs_base="$here/../runs"
generator="$here/capx_stack_check_config.py"
container_script="$here/capx_cubes_gemini_writer_in_ryzers.sh"
fixes_module="$here/capx_franka_api_with_fixes.py"
scene_module="$here/capx_demo_scene.py"
tasks_module="$here/capx_demo_tasks.py"
server_launcher="$here/capx_demo_server_in_ryzers.py"
solver_patch="$here/../issues/capx-goto-pose-repeat-solver.patch"
solver_patch_script="$here/capx_solver_patch_in_ryzers.sh"
ryzers="$here/../.venv-ryzers/bin/ryzers"
# The port and container checks, shared with capx_cubes_gemini_writer_gemma_pictures.sh.
. "$here/capx_host_checks.sh" || exit 3

session=capx-demo-server
image=ryzerdocker
# Both orders of the two cubes, one settings file each, with this workshop's
# patch of CaP-X's goto_pose as in the measured batch runs.
kind=demo
orders="red-on-green green-on-red"
change=solver-patch
# The port CaP-X's 3D viewer would listen on (see the text at the top).
viewer_port=8080

# Until the in-container script's line "DEMO SERVER READY". That script bounds
# each of its stages itself and ends when one fails (the program writer 73 s,
# CaP-X's model servers 52 s, the demo's web server 16 s; the measurements
# are written next to each limit there), and this wait ends when the
# container ends. Before the first of those stages the batch run of
# 12 December 2026 needed under 1 s
# (runs/capx-gpt-oss-fixes-solver-patch-20261212-111710: the run's name holds
# 11:17:10, container.log says "started-10:17:10" for the program writer; the
# container's clock is one hour behind), x 2 = 2 s.
# Limit = 73 + 52 + 16 + 2. (The first start of this form took 36 s in all,
# runs/demo-20261212-125027/record.txt: started 12:50:27, ready 12:51:03.)
ready_limit=143
# CaP-X's launcher ends its servers on SIGTERM and needs at most 16 s for it
# by its own code (capx/serving/launch_servers.py: it looks for the signal
# once a second, gives the servers 10 s, and waits 5 s after killing one).
# Docker waits twice that before it kills the container. (The first stop, of
# a server that ran no trial at that moment, took 1.94 s in all, see below; a
# stop while a trial runs is not measured, so the bound from the code stays.)
stop_limit=32
# From the container's end until the session's process has written the exit
# file and signalled its end. The first stop on 12 December 2026 (run
# demo-20261212-114607) took 1.94 s from the request to the session's end,
# container stop included (asked 11:51:12.33, returned 11:51:14.27); the
# session's end alone is a part of that. Limit = 1.94 s x 2, rounded up.
session_end_limit=4

usage="usage: $0 start|stop|status|wait-ready"

session_is_up() { tmux has-session -t "=$session" 2>/dev/null; }

# The in-container script's own word that the demo's web server listens. It
# is the one authority for "ready": "start" and "wait-ready" wait for this
# line in the container's log, and "status" looks for it there.
ready_line="DEMO SERVER READY"

# Whether the container of a run has printed its ready line.
run_is_ready() { [ -n "$1" ] && grep -q -- "$ready_line" "$runs_base/$1/container.log" 2>/dev/null; }

# The name of the tmux event with which the session's process of a run says
# that it has written the exit file. The one place that forms this name.
# (The stop of the run demo-20261212-130216 waited instead until the
# process's number was gone, and failed: the process had written the exit
# file and ended at 13:07:37, but tmux, its parent, had not collected it
# more than 38 s later, and until then the number stays in use.)
ended_event_of_run() { printf '%s-ended-%s\n' "$session" "$1"; }

# The process that runs in the session, or nothing when the session is gone.
# A pane is named "=<session>:"; for "=<session>" without the colon tmux 3.4
# prints an empty line and still ends with status 0 (found on 12 December 2026).
pane_pid_of_session() { tmux display-message -p -t "=$session:" '#{pane_pid}' 2>/dev/null; }

# The run's name that the session holds, or nothing.
run_of_session() {
    local line
    line="$(tmux show-environment -t "=$session" CAPX_DEMO_RUN 2>/dev/null)" || return 1
    printf '%s\n' "${line#CAPX_DEMO_RUN=}"
}

# One line per order with the path that the order's settings file has in the
# container; a trial request names it. The in-container script writes the
# files under these names (capx_cubes_gemini_writer_in_ryzers.sh, kind demo).
print_settings_files() {
    local run="$1" order
    for order in $orders; do
        echo "settings file for a ${order//-/ } trial request (its path in the container): /ryzers/cap-x/outputs/run-logs/$run-settings-$order.yaml"
    done
}

# The second half of a start, for the run that the session holds: waits until
# the container has printed its ready line, then asks port 8080 again.
# "start" runs it right after it has started the session. "wait-ready" runs
# it for a start whose caller is gone. (On 12 December 2026 a notebook's
# kernel was restarted 6 s after it had begun a start, at 15:31:55. The
# container went on starting; the next start found the session, took the
# server for ready, and its camera reader was refused by a web server that
# listened only from 15:32:32 on.)
# Returns 0 when the web server listens and port 8080 is closed. Otherwise it
# has said why, has stopped a container that still ran, and returns 4.
finish_start() {
    local run="$1" logs="$runs_base/$1" pane_pid ready=no line
    pane_pid="$(pane_pid_of_session)"
    if [ -z "$pane_pid" ]; then
        # The session has ended already (its exit file says how), or tmux did not name its process.
        echo "FAILED: tmux names no process for the session $session"
    else
        # One blocking read of everything the container prints, from the
        # log's first line. It ends at the in-container script's ready line,
        # when the session's process ends, or at the limit. (When tmux
        # collects an ended process late, see ended_event_of_run, a start
        # that failed is reported at the limit and not at once; what is
        # reported is the same.) For "wait-ready" the limit counts from its
        # own beginning: it is the bound of this one read, and a stage that
        # stalls ends the container, and with it this read, by the limits
        # of the in-container script.
        while IFS= read -r line; do
            printf '%s\n' "$line"
            case "$line" in
                *"$ready_line"*) ready=yes; break ;;
            esac
        done < <(timeout "$ready_limit" tail --pid="$pane_pid" -n +1 -f "$logs/container.log")
    fi
    if [ "$ready" != yes ]; then
        echo "FAILED: the web server was not ready within $ready_limit s, or the container ended before (its log: runs/$run/container.log)"
        if session_is_up; then
            echo "stopping the container that did not get ready"
            bash "$here/capx_demo_server.sh" stop
        elif [ -f "$logs/exit" ]; then
            echo "the container had ended with exit status $(cat "$logs/exit")"
        fi
        return 4
    fi
    date +ready-%H:%M:%S
    echo "ready: $(date +%Y-%m-%d_%H:%M:%S)" >> "$logs/record.txt"
    # The cube scene exists now (the web server builds it before it listens),
    # and CaP-X's trials use that one scene. If CaP-X's 3D viewer had been
    # started with it, it would listen now.
    if ! ports_must_be_closed "$viewer_port"; then
        echo "FAILED: port $viewer_port was closed before the start and is open now: CaP-X's 3D viewer, or something else in the container, listens on it"
        echo "port $viewer_port: OPEN after the start; the server was stopped for it" >> "$logs/record.txt"
        echo "stopping the container"
        bash "$here/capx_demo_server.sh" stop
        return 4
    fi
    echo "port $viewer_port: nothing listens on it after the start (asked for every address of this computer)" | tee -a "$logs/record.txt"
    echo "web server:   http://127.0.0.1:8200 (CaP-X's web application with the demo's addresses; this computer only)"
    print_settings_files "$run"
    echo "stop it with: $0 stop"
}

case "${1:-}" in
start)
    echo "================ readiness check ================"
    for tool in tmux docker python3; do
        if ! command -v "$tool" >/dev/null; then echo "SETUP FAILURE: $tool is missing"; exit 3; fi
    done
    for file in "$ryzers" "$generator" "$container_script" "$fixes_module" "$scene_module" "$tasks_module" \
                "$server_launcher" "$solver_patch" "$solver_patch_script"; do
        if [ ! -f "$file" ]; then echo "SETUP FAILURE: $file is missing"; exit 3; fi
    done
    if session_is_up; then
        echo "SETUP FAILURE: this script's server is already up (tmux session $session, run $(run_of_session)); stop it first: $0 stop"
        exit 3
    fi
    # The program writer, the demo's web server and CaP-X's three model servers.
    ports_must_be_free 8132 8200 8114 8115 8116 || exit 3
    # Asked before the start, so that what listens there afterwards can only
    # come from this container.
    ports_must_be_closed "$viewer_port" || exit 3
    no_container_of_image "$image" || exit 3
    # The two results folder names, red on green first, with a comma between.
    results_names=""
    for order in $orders; do
        name="$(python3 "$generator" results-name "demo-$order" "$change")" || exit 3
        results_names="${results_names:+$results_names,}$name"
    done
    run="demo-$(date +%Y%m%d-%H%M%S)"
    logs="$runs_base/$run"
    mkdir -p "$logs" || exit 3
    logs="$(cd "$logs" && pwd)" || exit 3
    container_log="$logs/container.log"
    {
        echo "run:              $run"
        echo "what it is:       the live demo's server side: CaP-X's web application on 127.0.0.1:8200 with the cube scene drawn ahead, one trial at a time on request"
        echo "kind of settings: demo-red-on-green and demo-green-on-red, each with $change"
        echo "program writer:   gpt-oss-20b (ggml-org/gpt-oss-20b-GGUF), llama.cpp inside the container on 127.0.0.1:8132"
        echo "CaP-X's 3D viewer: not started; port $viewer_port is asked before the start and after the web server is ready"
        print_settings_files "$run"
        echo "results:          packages/robotics/capx/outputs/<one of: ${results_names//,/, }>/gpt-oss-20b/<time stamp of each trial>/"
        echo "started: $(date +%Y-%m-%d_%H:%M:%S)"
    } > "$logs/record.txt" || exit 3
    cp "$container_script" "$generator" "$fixes_module" "$scene_module" "$tasks_module" "$server_launcher" \
        "$solver_patch_script" "$solver_patch" "$ryzers_folder/llamacpp_cache/" || exit 3
    echo "run:          $run"
    echo "logs:         runs/$run/ (this side), packages/robotics/capx/outputs/run-logs/ (the container)"
    echo "limit:        $ready_limit s until the web server listens"

    echo "================ container: program writer, CaP-X's model servers, the demo's web server ================"
    date +started-%H:%M:%S
    # The log exists before the session starts, so that reading it below
    # cannot begin before the file is there.
    : > "$container_log" || exit 3
    tmux new-session -d -s "$session" -x 200 -y 50 \
        "$(printf 'bash %q run-in-session %q %q' "$here/capx_demo_server.sh" "$run" "$results_names")" || {
        echo "FAILED: tmux did not start the session $session"; exit 4; }
    tmux set-environment -t "=$session" CAPX_DEMO_RUN "$run" 2>/dev/null
    finish_start "$run" || exit 4
    ;;

wait-ready)
    # For a start whose caller is gone (see finish_start): returns when the
    # web server of the run that the session holds listens. On a server that
    # is ready already it returns at once, after asking port 8080 again.
    if ! session_is_up; then
        echo "not up (no tmux session $session)"
        exit 1
    fi
    run="$(run_of_session)" || run=""
    if [ -z "$run" ]; then
        echo "FAILED: the session $session names no run; end it with: $0 stop"
        exit 4
    fi
    echo "================ waiting for the start of the run $run ================"
    echo "limit:        $ready_limit s until the web server listens"
    finish_start "$run" || exit 4
    ;;

run-in-session)
    # Not for a person: "start" runs this inside the tmux session. It is the
    # owner of the container's exit status.
    run="${2:-}"
    results_names="${3:-}"
    if [ -z "$run" ] || [ -z "$results_names" ]; then echo "$usage"; exit 2; fi
    logs="$runs_base/$run"
    cd "$ryzers_folder" || exit 3
    "$ryzers" run --name "$image" \
        "bash /root/.cache/capx_cubes_gemini_writer_in_ryzers.sh serve $run $results_names $kind $change" 2>&1 \
        | tee "$logs/container.log"
    code="${PIPESTATUS[0]}"
    echo "ended: $(date +%Y-%m-%d_%H:%M:%S) exit status $code" >> "$logs/record.txt"
    printf '%s\n' "$code" > "$logs/exit"
    # The exit file is written: say so to whoever waits for this run's end ("stop").
    tmux wait-for -S "$(ended_event_of_run "$run")"
    exit "$code"
    ;;

stop)
    if ! session_is_up; then
        echo "this script's server is not up (no tmux session $session)"
        exit 0
    fi
    run="$(run_of_session)" || run=""
    if [ -z "$run" ]; then
        echo "FAILED: the session $session names no run; the session is left as it is"
        exit 4
    fi
    ended_event="$(ended_event_of_run "$run")"
    if ! containers="$(docker ps -q --filter "ancestor=$image")"; then
        echo "FAILED: Docker does not answer (docker ps failed); the session $session is left as it is"
        exit 4
    fi
    date +stopping-%H:%M:%S
    if [ -n "$containers" ]; then
        # The wait for the session's end event begins before the container is
        # asked to stop, so the event cannot come when nobody waits for it.
        # tmux also wakes this wait when its server ends with the last
        # session; how the container ended is read from the exit file below.
        exec {ended}< <(tmux wait-for "$ended_event" && echo ended)
        # Returns when the container has stopped. The in-container script
        # ends its programs on the signal and ends with status 0.
        # shellcheck disable=SC2086  # one container id per word
        if ! docker stop --timeout "$stop_limit" $containers; then
            echo "FAILED: docker stop failed"
            tmux wait-for -S "$ended_event" 2>/dev/null  # ends this script's own wait
            exit 4
        fi
        # One bounded read of that wait's answer.
        answer=""
        read -r -t "$session_end_limit" answer <&"$ended"
        exec {ended}<&-
        if [ "$answer" != ended ]; then
            tmux wait-for -S "$ended_event" 2>/dev/null  # ends this script's own wait
            echo "FAILED: the session had not said that it ended $session_end_limit s after the container stopped (event $ended_event)"
            exit 4
        fi
    else
        echo "no container of the image $image is running; ending the session"
        tmux kill-session -t "=$session"
    fi
    date +stopped-%H:%M:%S
    if [ -n "$run" ] && [ -f "$runs_base/$run/exit" ]; then
        code="$(cat "$runs_base/$run/exit")"
        echo "run $run: the container ended with exit status $code (0 = it ended its programs on the stop request)"
        [ "$code" = 0 ] || exit 5
    else
        echo "INCOMPLETE: no exit file in runs/$run/; how the container ended is not known"
        exit 6
    fi
    ;;

status)
    # 0: the web server listens. 7: the container runs and its web server
    # does not listen yet. 1: no container of this script runs.
    if ! session_is_up; then
        echo "not up (no tmux session $session)"
        exit 1
    fi
    run="$(run_of_session)" || run=""
    if ! run_is_ready "$run"; then
        echo "starting: tmux session $session, run $run, logs runs/$run/; its web server does not listen yet (wait for it with: $0 wait-ready)"
        exit 7
    fi
    echo "up: tmux session $session, run $run, logs runs/$run/"
    print_settings_files "$run"
    ;;

*)
    echo "$usage"
    exit 2
    ;;
esac
