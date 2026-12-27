#!/bin/bash
# Double-click: phone camera. In a terminal, options go through: mac/START.command --source phone --fast
cd "$(dirname "$0")/.." || exit 1
(sleep 8; open http://127.0.0.1:8000) &
[ $# -eq 0 ] && set -- --source phone
PYTHONPATH=backend exec caffeinate -dims .venv/bin/python -m capqc.main "$@"
