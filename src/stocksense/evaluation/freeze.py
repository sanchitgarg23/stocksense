"""The frozen Phase 3 selection, and the check that it is committed and tagged.

`make train` writes the frozen selection file (tracked in git). It is then
committed and tagged (evaluation.frozen_tag). `make compare` opens windows
4-6 only if the tag exists and the file on disk is byte-identical to the
tagged version; the backtest then also requires each model's settings to
equal its frozen settings.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from stocksense.config import Config


class FrozenSelectionError(RuntimeError):
    """The frozen selection is missing, untagged or has changed since it was tagged."""


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False)


def write_frozen(cfg: Config, frozen: dict[str, Any]) -> Path:
    path = cfg.evaluation.frozen_selection_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(frozen, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def read_tagged_file(path: Path, tag: str, what: str) -> bytes:
    """The file's bytes, if the tag exists and the file is byte-identical to the tagged version."""
    if not path.exists():
        raise FrozenSelectionError(f"No {what} at {path}. Create it, commit it and tag the commit '{tag}'.")
    top = _git(["rev-parse", "--show-toplevel"], path.parent)
    if top.returncode != 0:
        raise FrozenSelectionError(f"{path} is not inside a git repository, so its tag cannot be checked.")
    root = Path(top.stdout.decode().strip())
    if _git(["rev-parse", "-q", "--verify", f"refs/tags/{tag}"], root).returncode != 0:
        raise FrozenSelectionError(f"Git tag '{tag}' does not exist. Commit the {what} and tag it first.")
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    tagged = _git(["show", f"{tag}:{rel}"], root)
    if tagged.returncode != 0:
        raise FrozenSelectionError(f"'{rel}' is not in the commit tagged '{tag}'.")
    if tagged.stdout != path.read_bytes():
        raise FrozenSelectionError(f"'{rel}' differs from the version tagged '{tag}'. Windows 4-6 stay locked.")
    return tagged.stdout


def load_verified_frozen(cfg: Config) -> dict[str, Any]:
    """Return the frozen selection, or raise if it is not exactly the tagged version."""
    path = cfg.evaluation.frozen_selection_file
    if not path.exists():
        raise FrozenSelectionError(f"No frozen selection at {path}. Run `make train`, commit it and tag it '{cfg.evaluation.frozen_tag}'.")
    return json.loads(read_tagged_file(path, cfg.evaluation.frozen_tag, "frozen selection").decode())
