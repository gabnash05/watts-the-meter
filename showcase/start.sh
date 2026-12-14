#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python=.local-data/training/detector-env/bin/python
if [[ ! -x "$python" || ! -f showcase/dist/index.html ]]; then
  echo "Run bash showcase/setup.sh before starting the application." >&2
  exit 1
fi
exec "$python" -B showcase/server.py "$@"
