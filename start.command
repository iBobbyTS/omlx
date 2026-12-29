#!/bin/zsh
set -eu
cd "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
    echo "Missing .venv/bin/python. See README.md for the M4 Max setup." >&2
    exit 1
fi
exec .venv/bin/python -B -m m4max.serve "$@"
