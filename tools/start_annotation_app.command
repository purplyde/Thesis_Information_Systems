#!/bin/zsh
cd "$(dirname "$0")/.." || exit 1
exec ./ma_env/bin/python tools/annotation_app/server.py --open
