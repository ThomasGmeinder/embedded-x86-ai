#!/usr/bin/env bash
# Runs the workshop's tests in the container, as a bounded job. It runs ON THE COMPUTER.
#
# usage: run_tests.sh [pytest arguments, default: all of /workshop/tests]
#
# Each test prints one line (PASSED, FAILED, ERROR or SKIPPED); those lines are
# the job's progress lines.
#
# Limits (rule: measured time x 2). They are given as environment variables so
# that a run with other tests names its own measurement:
#   TESTS_LIMIT_S    whole job
#   TESTS_FIRST_S    start of the container and of Python up to the first test line
#   TESTS_BETWEEN_S  longest gap between two test lines
set -u
here="$(cd "$(dirname "$0")" && pwd)"
if [ $# -eq 0 ]; then set -- /workshop/tests; fi
exec "$here/run_in_container.sh" --progress '(PASSED|FAILED|ERROR|SKIPPED)' tests \
    "${TESTS_LIMIT_S:?set TESTS_LIMIT_S (measured time x 2)}" \
    "${TESTS_FIRST_S:?set TESTS_FIRST_S (measured time x 2)}" \
    "${TESTS_BETWEEN_S:?set TESTS_BETWEEN_S (measured time x 2)}" \
    python3 -m pytest -p no:cacheprovider -v --tb=short "$@"
