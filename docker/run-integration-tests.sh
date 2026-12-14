#!/bin/sh
# Runs the Stable Retro integration tests inside the container.
#
# The script is copied into the container by StableRetroContainerTest: the project sources are
# copied to /build (they are NOT bind-mounted), so the host never sees the Linux build output
# and the test does not depend on the Docker Desktop file sharing.
#
# Two runs are attempted:
#   1. offline (-o): uses the Maven repository baked into the image, no network needed;
#   2. online: fallback when the image is older than the pom.xml (a new dependency would not
#      be in the offline repository yet).
#
# The last line is the marker the host test waits for, so it must always be printed.
#
# NOTE: this script is executed inside the container: it MUST keep the LF line endings.
# A shebang with CRLF makes the container fail with "exec format error".
set -u

cd /build

# The "run-integration" profile is what enables the tests tagged with "integration"
# (the default build excludes them).
MVN_ARGS="-B -Prun-integration -Dtest=StableRetroEnvIT test"

echo "=== project layout ==="
ls -l /build
echo "--- sources ---"
ls -l /build/src

echo "=== running the integration tests (offline) ==="
mvn -o $MVN_ARGS
status=$?

if [ "$status" -ne 0 ]; then
    echo "=== the offline run failed (exit code $status): retrying with network access ==="
    mvn $MVN_ARGS
    status=$?
fi

echo "RL_INTEGRATION_TESTS_FINISHED exit=$status"
exit $status
