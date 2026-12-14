#!/usr/bin/env bash
# Put orb_sent_on.txt on main. A push that loses a race retries once.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f orb_sent_on.txt ]; then
  echo "No ORB marker to publish."
  exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp orb_sent_on.txt "$tmp/orb_sent_on.txt"

publish_once() {
  cp "$tmp/orb_sent_on.txt" "$tmp/marker.txt"
  git fetch --depth=1 origin main
  git checkout -f -B main origin/main
  cp "$tmp/marker.txt" orb_sent_on.txt
  git config user.name "ORB Scanner Bot"
  git config user.email "noreply@github.com"
  git add -- orb_sent_on.txt
  if git diff --staged --quiet; then
    echo "ORB marker unchanged."
    return 1
  fi
  git commit -m "chore: record ORB alert sent [skip ci]"
  return 0
}

if ! publish_once; then
  exit 0
fi
if git push origin HEAD:main; then
  exit 0
fi
echo "Push rejected; retrying once."
if ! publish_once; then
  exit 0
fi
git push origin HEAD:main
