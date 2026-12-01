#!/bin/zsh
cd "$(dirname "$0")/.." || exit 1
exec ./ma_env/bin/python tools/review_app/server.py --open
