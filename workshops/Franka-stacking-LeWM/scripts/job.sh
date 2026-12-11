#!/usr/bin/env bash
# Runs one command on the computer as a bounded, detached job and waits for it.
#
# What a job gets:
# - a tmux session of its own (tmux server socket "franka-lewm"), so that the
#   job does not end when the terminal or the session that started it ends;
# - a folder runs/<job name>-<date>-<time>/ with the live log (job.log), the
#   exit file (exit, the job's final status) and the script that was run;
# - a time limit, enforced by "timeout --foreground"; standard input closed;
# - a watcher (progress_watch.py) that copies the output to the log and stops
#   the job when its next progress line is overdue.
#
# This script then follows the log until the job's last line and blocks on the
# job's completion event (tmux wait-for). Nothing here sleeps or polls.
#
# Final status: the command's own exit status, or 8 (time limit passed),
# 9 (stalled: a progress line was overdue), 10 (the watcher itself failed).
#
# usage: job.sh --name NAME --limit SECONDS --first SECONDS --between SECONDS
#               [--progress REGEX] [--diagnose "command"] [--stop "command"] -- command...
#   --first / --between   bounds for the first progress line and from one to the next
#   --progress            what a progress line looks like (default: begins with "[progress]")
#   --diagnose            run when the job is stalled, before it is stopped; output goes to the log
#   --stop                run when the job is stalled or passes its time limit
set -u
here="$(cd "$(dirname "$0")" && pwd)"
workshop="$(cd "$here/.." && pwd)"
t=(tmux -L franka-lewm)

name=""; limit=""; first=""; between=""; progress='^\[progress\]'; diagnose=""; stop=""
while [ $# -gt 0 ]; do
    case "$1" in
        --name) name="$2"; shift 2 ;;
        --limit) limit="$2"; shift 2 ;;
        --first) first="$2"; shift 2 ;;
        --between) between="$2"; shift 2 ;;
        --progress) progress="$2"; shift 2 ;;
        --diagnose) diagnose="$2"; shift 2 ;;
        --stop) stop="$2"; shift 2 ;;
        --) shift; break ;;
        *) echo "job.sh: unknown option $1"; exit 2 ;;
    esac
done
for value in "$limit" "$first" "$between"; do
    case "$value" in ''|*[!0-9]*) echo "job.sh: --limit, --first and --between must be whole seconds"; exit 2 ;; esac
done
case "$name" in ''|*[!A-Za-z0-9_-]*) echo "job.sh: --name must be letters, digits, - and _"; exit 2 ;; esac
if [ $# -eq 0 ]; then echo "job.sh: no command given"; exit 2; fi
if ! command -v tmux >/dev/null; then echo "SETUP FAILURE: tmux is missing"; exit 3; fi

run="$name-$(date +%Y%m%d-%H%M%S)"
folder="$workshop/runs/$run"
log="$folder/job.log"
exit_file="$folder/exit"
script="$folder/job.sh"
if [ -e "$folder" ]; then echo "SETUP FAILURE: $folder already exists"; exit 3; fi
mkdir -p "$folder" || exit 3
: > "$log"

{
    echo '#!/usr/bin/env bash'
    printf 'cd %q || exit 97\n' "$PWD"
    printf 'log=%q; exit_file=%q; limit=%q; stop=%q\n' "$log" "$exit_file" "$limit" "$stop"
    # The command can read the name of its run (and so of its folder under runs/).
    printf 'export JOB_RUN=%q\n' "$run"
    printf 'echo "[job] started $(date +%%Y-%%m-%%d_%%H:%%M:%%S): %s, time limit %s s, first progress line within %s s, then every %s s" >> "$log"\n' \
        "$run" "$limit" "$first" "$between"
    echo 'start_s=$(date +%s)'
    printf 'timeout --foreground --kill-after=30 "$limit" '
    printf '%q ' "$@"
    printf '< /dev/null 2>&1 | python3 -u %q --log "$log" --first %q --between %q --progress %q --diagnose %q --stop "$stop"\n' \
        "$here/progress_watch.py" "$first" "$between" "$progress" "$diagnose"
    # Both statuses are taken in ONE command: the next command already replaces PIPESTATUS.
    echo 'statuses=("${PIPESTATUS[@]}"); code=${statuses[0]}; watch=${statuses[1]}'
    echo 'elapsed=$(( $(date +%s) - start_s ))'
    echo 'if [ "$watch" -eq 9 ]; then'
    echo '    echo "[job] STALLED: a progress line was overdue and the job was stopped (the command ended with status $code)" >> "$log"; code=9'
    echo 'elif [ "$code" -eq 124 ] || { [ "$code" -eq 137 ] && [ "$elapsed" -ge $((limit - 1)) ]; }; then'
    echo '    echo "[job] TIME LIMIT: the job passed its $limit s limit and is reported as failed" >> "$log"'
    echo '    [ -n "$stop" ] && bash -c "$stop" >> "$log" 2>&1'
    echo '    code=8'
    echo 'elif [ "$watch" -ne 0 ]; then'
    echo '    echo "[job] WATCHER FAILED with status $watch (the command ended with status $code); the job has no trusted progress record" >> "$log"; code=10'
    echo 'fi'
    echo 'printf "%s\n" "$code" > "$exit_file"'
    echo 'echo "[job] ended $(date +%Y-%m-%d_%H:%M:%S): exit status $code after $elapsed s" >> "$log"'
    printf 'tmux -L franka-lewm wait-for -S %q\n' "$run-finished"
} > "$script"
bash -n "$script" || { echo "SETUP FAILURE: $script is not valid shell"; exit 3; }

echo "job:          $run"
echo "tmux session: $run (server socket franka-lewm)"
echo "live log:     $log"
echo "exit file:    $exit_file"
# The server is kept alive without sessions, so that a completion signal sent
# before the wait below connects is not lost with an exiting server.
"${t[@]}" start-server \; set-option -g exit-empty off
"${t[@]}" new-session -d -s "$run" "bash $script" || { echo "SETUP FAILURE: the tmux session did not start"; exit 3; }

# Follow the log up to the job's own last line. The bound of each read is the
# job's time limit plus the time the job may take to stop.
coproc FOLLOW { tail -n +1 -f "$log"; }
follow_pid=$FOLLOW_PID
ended=no
while IFS= read -r -t $((limit + 120)) line <&"${FOLLOW[0]}"; do
    printf '%s\n' "$line"
    case "$line" in "[job] ended "*) ended=yes; break ;; esac
done
kill "$follow_pid" 2>/dev/null
wait "$follow_pid" 2>/dev/null
if [ "$ended" != yes ]; then
    echo "INCOMPLETE: the job's last line did not arrive within its time limit plus 120 s; see $log"
    exit 3
fi
"${t[@]}" wait-for "$run-finished"
if [ ! -s "$exit_file" ]; then
    echo "INCOMPLETE: the completion event arrived but $exit_file is missing or empty"
    exit 3
fi
exit "$(cat "$exit_file")"
