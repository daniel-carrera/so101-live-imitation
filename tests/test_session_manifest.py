#!/usr/bin/env python3
"""The session manifest: it names the code, flags uncommitted changes, and keeps the layout as it was."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.session_manifest import (
    describe, fingerprint, finish_manifest, git_state, read_manifest, write_manifest,
)

REPO = Path(__file__).resolve().parents[1]
LAYOUT = REPO / "config" / "layouts" / "cube_6_3.json"


def _repo(tmp: Path) -> Path:
    """A throwaway git repository with one committed file."""
    repo = tmp / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("config", "user.email", "test@example.invalid")
    run("config", "user.name", "Test")
    (repo / "code.py").write_text("x = 1\n")
    run("add", "code.py")
    run("commit", "-q", "-m", "first")
    return repo


def test_clean_repo_is_named_by_its_commit():
    with tempfile.TemporaryDirectory() as tmp:
        repo = _repo(Path(tmp))
        state = git_state(repo)
        assert len(state["commit"]) == 40 and state["uncommitted"] is False and state["changed_files"] == []


def test_uncommitted_change_is_flagged_and_saved():
    with tempfile.TemporaryDirectory() as tmp:
        repo = _repo(Path(tmp))
        (repo / "code.py").write_text("x = 2\n")
        (repo / "new_untracked.txt").write_text("not code\n")       # untracked files do not count as a change
        session = Path(tmp) / "s1"
        manifest = write_manifest(session, {}, repo=repo)
        assert manifest["git"]["uncommitted"] is True and manifest["git"]["changed_files"] == ["code.py"]
        diff = (session / "uncommitted.diff").read_text()
        assert "-x = 1" in diff and "+x = 2" in diff
        assert "uncommitted changes" in describe(manifest)


def test_outside_a_repository_it_still_writes():
    with tempfile.TemporaryDirectory() as tmp:
        manifest = write_manifest(Path(tmp) / "s1", {}, repo=Path(tmp))
        assert manifest["git"]["commit"] is None and "no git" in describe(manifest)


def test_layout_is_copied_and_fingerprinted():
    with tempfile.TemporaryDirectory() as tmp:
        layout = Path(tmp) / "layout.json"
        layout.write_text(LAYOUT.read_text())
        session = Path(tmp) / "s1"
        manifest = write_manifest(session, {}, layout_path=layout, repo=REPO)
        assert manifest["layout"]["name"] == "cube_6_3" and manifest["layout"]["fingerprint"] == fingerprint(LAYOUT)
        layout.write_text(layout.read_text().replace("cube_6_3", "changed_later"))
        assert json.loads((session / "layout.json").read_text())["name"] == "cube_6_3"   # the session's copy is as it was
        assert fingerprint(layout) != manifest["layout"]["fingerprint"]


def test_settings_purpose_and_finish():
    with tempfile.TemporaryDirectory() as tmp:
        session = Path(tmp) / "s1"
        write_manifest(session, {"hz": 20.0, "root": Path("/x/y"), "idx": None}, purpose="baseline", note="first try",
                       model={"picture_px": 140}, repo=REPO)
        first = read_manifest(session)
        assert first["settings"] == {"hz": 20.0, "root": "/x/y", "idx": None}
        assert first["purpose"] == "baseline" and first["note"] == "first try" and first["model"] == {"picture_px": 140}
        assert first["complete"] is False and first["ended"] is None      # a crashed session stays like this
        done = finish_manifest(session, episodes=3, successes=2)
        assert done["complete"] is True and done["ended"] and done["results"] == {"episodes": 3, "successes": 2}
        assert read_manifest(Path(tmp) / "missing") is None


def test_missing_files_give_no_fingerprint():
    assert fingerprint(None) is None and fingerprint("/no/such/file") is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all session-manifest tests passed")
