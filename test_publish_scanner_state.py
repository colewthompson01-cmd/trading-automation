"""The publish scripts share one main branch between the morning jobs."""

import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _git(repo, *args, check=True):
    env = os.environ.copy()
    env.update({
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    })
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=check,
        capture_output=True,
        text=True,
        env=env,
    )


def _init_bare(path):
    path.mkdir()
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(path)],
        check=True,
        capture_output=True,
    )


def _clone(bare, dest):
    subprocess.run(
        ["git", "clone", str(bare), str(dest)],
        check=True,
        capture_output=True,
    )
    _git(dest, "config", "user.name", "Test")
    _git(dest, "config", "user.email", "test@example.com")
    _git(dest, "config", "commit.gpgsign", "false")


def _start_repo(bare, dest):
    """First commit has to be created locally. Cloning an empty bare repo fails."""
    subprocess.run(
        ["git", "init", "-b", "main", str(dest)],
        check=True,
        capture_output=True,
    )
    _git(dest, "config", "user.name", "Test")
    _git(dest, "config", "user.email", "test@example.com")
    _git(dest, "config", "commit.gpgsign", "false")
    _git(dest, "remote", "add", "origin", str(bare))


def _commit_all(repo, message):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    _git(repo, "push", "origin", "HEAD:main")


def test_0dte_publish_keeps_the_newer_snapshot_and_both_slots(tmp_path):
    bare = tmp_path / "bare.git"
    _init_bare(bare)
    seed = tmp_path / "seed"
    _start_repo(bare, seed)
    shutil.copy(ROOT / "scanner_time.py", seed / "scanner_time.py")
    (seed / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "publish_0dte_scan.sh", seed / "scripts" / "publish_0dte_scan.sh")
    (seed / "latest_scan.json").write_text(
        json.dumps({"generated_at": "2026-12-14T08:00:00-06:00", "go_count": 0}),
        encoding="utf-8",
    )
    _commit_all(seed, "seed")

    other = tmp_path / "other"
    _clone(bare, other)
    (other / "latest_scan.json").write_text(
        json.dumps({"generated_at": "2026-12-14T09:30:00-06:00", "go_count": 2}),
        encoding="utf-8",
    )
    (other / "0dte_sent_slots.txt").write_text("2026-12-14 09:30\n", encoding="utf-8")
    _commit_all(other, "nine thirty")

    worker = tmp_path / "worker"
    _clone(bare, worker)
    _git(worker, "reset", "--hard", "HEAD~1")
    (worker / "latest_scan.json").write_text(
        json.dumps({"generated_at": "2026-12-14T08:45:00-06:00", "go_count": 1}),
        encoding="utf-8",
    )
    (worker / "0dte_sent_slots.txt").write_text("2026-12-14 08:45\n", encoding="utf-8")
    subprocess.run(["bash", "scripts/publish_0dte_scan.sh"], cwd=worker, check=True, capture_output=True, text=True)

    shown = _git(bare, "show", "main:latest_scan.json")
    assert json.loads(shown.stdout)["generated_at"] == "2026-12-14T09:30:00-06:00"
    slots = _git(bare, "show", "main:0dte_sent_slots.txt").stdout
    assert "2026-12-14 08:45" in slots
    assert "2026-12-14 09:30" in slots

    # A later 8:45 retry must not put the older snapshot back, but a newer
    # scan from the worker replaces the 9:30 file.
    (worker / "latest_scan.json").write_text(
        json.dumps({"generated_at": "2026-12-14T09:40:00-06:00", "go_count": 3}),
        encoding="utf-8",
    )
    subprocess.run(["bash", "scripts/publish_0dte_scan.sh"], cwd=worker, check=True, capture_output=True, text=True)
    shown = _git(bare, "show", "main:latest_scan.json")
    assert json.loads(shown.stdout)["go_count"] == 3


def test_orb_marker_publishes_once(tmp_path):
    bare = tmp_path / "bare.git"
    _init_bare(bare)
    seed = tmp_path / "seed"
    _start_repo(bare, seed)
    (seed / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "publish_orb_marker.sh", seed / "scripts" / "publish_orb_marker.sh")
    (seed / "README").write_text("seed\n", encoding="utf-8")
    _commit_all(seed, "seed")

    worker = tmp_path / "worker"
    _clone(bare, worker)
    (worker / "orb_sent_on.txt").write_text("2026-12-14\n", encoding="utf-8")
    subprocess.run(["bash", "scripts/publish_orb_marker.sh"], cwd=worker, check=True, capture_output=True, text=True)
    assert _git(bare, "show", "main:orb_sent_on.txt").stdout == "2026-12-14\n"
    before = _git(bare, "rev-parse", "main").stdout

    subprocess.run(["bash", "scripts/publish_orb_marker.sh"], cwd=worker, check=True, capture_output=True, text=True)
    assert _git(bare, "rev-parse", "main").stdout == before
