#!/bin/bash
set -e
cd "$(dirname "$0")"
if ! command -v python3.12 >/dev/null; then
    echo 'Cần cài Python 3.12 từ python.org trước khi chạy. Có thể mở README.md để biết chi tiết.'
    exit 1
fi
[ -x .venv/bin/python ] || python3.12 -m venv .venv
source .venv/bin/activate
if ! cmp -s requirements-dev.txt .venv/installed.txt; then
  python -m pip install -r requirements-dev.txt
  cp requirements-dev.txt .venv/installed.txt
fi
( for i in {1..50}; do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        open http://127.0.0.1:8000/demo; break
    fi
    sleep 1
  done ) &
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
