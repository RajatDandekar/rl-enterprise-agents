#!/usr/bin/env bash
# usage: ./launch.sh TAG modal-run-args...   (detached Modal run, log in logs/TAG.log)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
tag=$1; shift
nohup .venv/bin/modal run --detach "$@" > "logs/$tag.log" 2>&1 &
echo "launched $tag (pid $!)"
