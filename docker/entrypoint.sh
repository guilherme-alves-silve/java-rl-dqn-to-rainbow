#!/bin/sh
set -e

# In the root of the project, execute: docker build -f docker/Dockerfile -t java-rl-dqn-to-rainbow:latest .
if [ "$#" -eq 0 ]; then
    exec mvn -o -B -q compile exec:java \
        -Dexec.mainClass="${MAIN_CLASS:?MAIN_CLASS not defined}"
fi

exec "$@"
