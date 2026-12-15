#!/usr/bin/env bash
# Publish latest_scan.json and 0dte_sent_slots.txt onto origin/main.
# A newer snapshot already on main is kept. Slot lines are unioned so the
# 8:45 run and the 9:30 run do not erase each other.
set -euo pipefail
cd "$(dirname "$0")/.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

stage_local() {
  if [ -f latest_scan.json ]; then
    cp latest_scan.json "$tmp/local_scan.json"
  else
    : > "$tmp/local_scan.json"
  fi
  if [ -f 0dte_sent_slots.txt ]; then
    cp 0dte_sent_slots.txt "$tmp/local_slots.txt"
  else
    : > "$tmp/local_slots.txt"
  fi
}

apply_onto_main() {
  git fetch --depth=1 origin main
  if ! git show origin/main:latest_scan.json > "$tmp/remote_scan.json" 2>/dev/null; then
    : > "$tmp/remote_scan.json"
  fi
  if ! git show origin/main:0dte_sent_slots.txt > "$tmp/remote_slots.txt" 2>/dev/null; then
    : > "$tmp/remote_slots.txt"
  fi
  git checkout -f -B main origin/main
  python3 - "$tmp" << 'PY'
import sys
from pathlib import Path
from scanner_time import prefer_newer_snapshot, union_slot_lines

scratch = Path(sys.argv[1])
local_scan = (scratch / "local_scan.json").read_text(encoding="utf-8")
remote_scan = (scratch / "remote_scan.json").read_text(encoding="utf-8")
chosen = prefer_newer_snapshot(local_scan, remote_scan)
if chosen.strip():
    Path("latest_scan.json").write_text(chosen, encoding="utf-8")
local_slots = (scratch / "local_slots.txt").read_text(encoding="utf-8")
remote_slots = (scratch / "remote_slots.txt").read_text(encoding="utf-8")
merged = union_slot_lines(local_slots, remote_slots)
if merged:
    Path("0dte_sent_slots.txt").write_text(merged, encoding="utf-8")
PY
  if [ -f latest_scan.json ]; then
    git add -- latest_scan.json
  fi
  if [ -f 0dte_sent_slots.txt ]; then
    git add -- 0dte_sent_slots.txt
  fi
}

commit_if_needed() {
  git config user.name "0DTE Scanner Bot"
  git config user.email "noreply@github.com"
  if git diff --staged --quiet; then
    echo "Scan results unchanged."
    return 1
  fi
  git commit -m "chore: update scan results [skip ci]"
  return 0
}

stage_local
apply_onto_main
if ! commit_if_needed; then
  exit 0
fi
if git push origin HEAD:main; then
  exit 0
fi
echo "Push rejected; retrying once."
stage_local
apply_onto_main
if ! commit_if_needed; then
  exit 0
fi
git push origin HEAD:main
