#!/usr/bin/env bash
# Checks of this computer that the launchers of this workshop share
# (capx_cubes_gemini_writer_gemma_pictures.sh for the batch runs,
# capx_demo_server.sh for the live demo). It is sourced, not run:
#
#   . "$here/capx_host_checks.sh"
#
# Each check prints one line "SETUP FAILURE: ..." and returns 3 when it does
# not hold, and returns 0 when it does. The caller decides what follows,
# usually: ports_must_be_free 8132 8200 || exit 3

# listening_sockets
# Prints this computer's listening TCP sockets with their numbers, as
# "ss -ltn" does. The one place that asks for them. An "ss" that is missing
# or fails is a setup failure: its empty answer must not pass as "nothing
# listens". Then the function prints that one line in place of the sockets
# and returns 3.
listening_sockets() {
    local listening
    if ! command -v ss >/dev/null; then
        echo "SETUP FAILURE: ss is missing"
        return 3
    fi
    if ! listening="$(ss -ltn)"; then
        echo "SETUP FAILURE: ss -ltn failed; which ports are in use is not known"
        return 3
    fi
    printf '%s\n' "$listening"
}

# ports_must_be_free <port> [<port> ...]
# Ryzers runs every container with --network=host, so a server inside the
# container listens on this computer's own ports. A port that something else
# already listens on at 127.0.0.1 would make that server fail to start, or
# would let a client talk to the wrong program.
# The listening sockets are asked for once, for all ports.
ports_must_be_free() {
    local port listening
    listening="$(listening_sockets)" || { printf '%s\n' "$listening"; return 3; }
    for port in "$@"; do
        case "$listening" in
            *"127.0.0.1:$port "*)
                echo "SETUP FAILURE: port $port is already in use; stop what uses it first"
                return 3 ;;
        esac
    done
    return 0
}

# ports_must_be_closed <port> [<port> ...]
# For a port that nothing may listen on at any of this computer's addresses
# (127.0.0.1, one network interface, or all of them as 0.0.0.0, * or [::]).
# The live demo asks this for port 8080, on which CaP-X's 3D viewer would
# listen on all network interfaces without a login if it were started.
# The listening sockets are asked for once, for all ports.
ports_must_be_closed() {
    local port listening
    listening="$(listening_sockets)" || { printf '%s\n' "$listening"; return 3; }
    for port in "$@"; do
        case "$listening" in
            *":$port "*)
                echo "SETUP FAILURE: something listens on port $port (asked for every address of this computer)"
                return 3 ;;
        esac
    done
    return 0
}

# no_container_of_image <image>
# One container of the image at a time: a second one would use the same ports,
# and the watcher of a batch run could not tell the two apart. A Docker that
# does not answer is a setup failure too; an empty answer from a failed
# "docker ps" must not pass as "no container".
no_container_of_image() {
    local image="$1" containers
    if ! containers="$(docker ps -q --filter "ancestor=$image")"; then
        echo "SETUP FAILURE: Docker does not answer for this user (docker ps failed); start Docker first"
        return 3
    fi
    if [ -n "$containers" ]; then
        echo "SETUP FAILURE: a container of the image $image is already running; stop it first"
        return 3
    fi
    return 0
}
