#!/bin/sh
set -e

# In the root of the project, execute: docker build -f docker/Dockerfile -t java-rl-dqn-to-rainbow:latest .
#
# JAVA_OPTS carries the PARAMETERS of the agent (for instance -Dagent.framesLimit=2000000).
# They are passed to Maven itself: the `exec:java` goal runs in the same JVM, so every
# -D becomes a system property of the agent.
#
# The JVM options of the Maven JVM (the heap, the collector) go to MAVEN_OPTS, NOT to
# JAVA_OPTS: Maven does not accept "-Xmx..." on its command line (it reads it as "-X",
# the debug flag, followed by a bogus lifecycle phase) and it drops every "-D" that
# comes after it.
case "${JAVA_OPTS}" in
    *-Xmx*)
        echo "WARNING: -Xmx belongs to MAVEN_OPTS, not to JAVA_OPTS (Maven would drop the -D options)." >&2
        ;;
esac

if [ "$#" -eq 0 ]; then
    exec mvn -o -B -q ${JAVA_OPTS} compile exec:java \
        -Dexec.mainClass="${MAIN_CLASS:?MAIN_CLASS not defined}"
fi

exec "$@"
