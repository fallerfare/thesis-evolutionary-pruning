"""Code provenance for every run record (N4 / I10).

The three configuration hashes identify a *configuration*.  They cannot identify
the code that executed it: a fix to the search or to a baseline changes results
while every hash stays the same.  Every run therefore also records the git
commit, whether the working tree was dirty, and a hash of the uncommitted diff,
so a result can be traced to an exact revision even when the tree is not clean.

Nothing here is hashed into ``build_hash``/``search_hash``/``eval_hash``: adding
provenance must not invalidate stored databases.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_CACHE: dict | None = None


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(("git",) + args, cwd=str(_REPO), capture_output=True, text=True,
                             timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout


def git_state(fresh: bool = False) -> dict:
    """Commit, branch, dirty flag and a hash of the uncommitted diff."""
    global _CACHE
    if _CACHE is not None and not fresh:
        return dict(_CACHE)
    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    diff = _git("diff", "HEAD")
    state = {
        "commit": (commit or "").strip() or None,
        "branch": (branch or "").strip() or None,
        "dirty": bool((status or "").strip()),
        "worktree_sha256": (hashlib.sha256((diff or "").encode("utf-8")).hexdigest()
                            if (status or "").strip() else None),
        "repo": str(_REPO),
    }
    _CACHE = dict(state)
    return state
