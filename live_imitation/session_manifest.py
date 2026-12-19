"""What a session ran on: the code, the layout, the settings and the table reference.

Written to <session>/manifest.json when a session starts and completed when it ends, so that any result
can be tied back to the exact code and setup that produced it. If the code had uncommitted changes, the
difference from the last commit is saved next to it (uncommitted.diff).

Nothing here touches the arm, the cameras or the GPU.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = "manifest.json"


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=5)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    return out.stdout.rstrip("\n")


def git_state(repo: Path = REPO) -> dict:
    """The commit the code is on, and whether tracked files differ from it."""
    try:
        changed = [line[3:] for line in _git(repo, "status", "--porcelain").splitlines() if not line.startswith("??")]
        return {
            "commit": _git(repo, "rev-parse", "HEAD"),
            "short": _git(repo, "rev-parse", "--short", "HEAD"),
            "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
            "describe": _git(repo, "describe", "--tags", "--always"),
            "uncommitted": bool(changed),
            "changed_files": changed,
        }
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as err:
        return {"commit": None, "error": str(err)}


def fingerprint(path: Path | str | None) -> str | None:
    """A short hash of a file's bytes: two sessions used the same file exactly when these match."""
    if path is None or not Path(path).exists():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _plain(value):
    """Settings as JSON: paths become text, everything else is left alone."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def write_manifest(
    session_dir: Path,
    settings: dict,
    *,
    purpose: str = "unspecified",
    note: str = "",
    layout_path: Path | None = None,
    reference_path: Path | None = None,
    geometry_path: Path | None = None,
    model: dict | None = None,
    repo: Path = REPO,
) -> dict:
    """Record what this session runs on. Call once, before the first episode."""
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    git = git_state(repo)
    if git.get("uncommitted"):
        try:
            (session_dir / "uncommitted.diff").write_text(_git(repo, "diff", "HEAD") + "\n")
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            pass

    layout = None
    if layout_path is not None and Path(layout_path).exists():
        shutil.copyfile(layout_path, session_dir / "layout.json")  # the layout as it was, even if the file changes later
        layout = {
            "file": str(layout_path),
            "name": json.loads(Path(layout_path).read_text()).get("name"),
            "fingerprint": fingerprint(layout_path),
        }

    manifest = {
        "session": session_dir.name,
        "started": datetime.now().isoformat(timespec="seconds"),
        "ended": None,
        "complete": False,
        "purpose": purpose,
        "note": note,
        "git": git,
        "layout": layout,
        "table_reference": {"file": str(reference_path), "fingerprint": fingerprint(reference_path)} if reference_path else None,
        "table_geometry": {"file": str(geometry_path), "fingerprint": fingerprint(geometry_path)} if geometry_path else None,
        "model": model or {},
        "settings": _plain(settings),
        "command": sys.argv,
        "python": platform.python_version(),
        "machine": platform.platform(),
    }
    (session_dir / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def finish_manifest(session_dir: Path, **results) -> dict:
    """Mark the session as ended and add its headline results. A session without this crashed or was killed."""
    path = Path(session_dir) / MANIFEST
    manifest = json.loads(path.read_text())
    manifest.update(ended=datetime.now().isoformat(timespec="seconds"), complete=True, results=_plain(results))
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_manifest(session_dir: Path) -> dict | None:
    path = Path(session_dir) / MANIFEST
    return json.loads(path.read_text()) if path.exists() else None


def describe(manifest: dict) -> str:
    """One line for the terminal and for session lists."""
    git = manifest.get("git") or {}
    code = git.get("short") or "no git"
    if git.get("uncommitted"):
        code += " + uncommitted changes"
    layout = (manifest.get("layout") or {}).get("name") or "no layout"
    return f"{manifest['session']}  purpose={manifest.get('purpose')}  code={code}  layout={layout}"
