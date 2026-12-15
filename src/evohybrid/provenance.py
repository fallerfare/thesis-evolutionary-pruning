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


def peak_memory() -> dict:
    """Peak host working-set and CUDA allocation of this process (E.3/H4).

    Shared by the grid runner and experiment 6.1 so a claim that every run
    records peak memory is true of every driver, not only one of them.  CUDA
    counters are relative to the last ``torch.cuda.reset_peak_memory_stats``.
    """
    out = {}
    try:
        import ctypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        fn = getattr(ctypes.windll.psapi, "GetProcessMemoryInfo", None) or \
            getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo")
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        fn.restype = ctypes.c_int
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = fn(handle, ctypes.byref(pmc), pmc.cb)
        out["peak_working_set_gb"] = pmc.PeakWorkingSetSize / 2 ** 30 if ok else None
    except Exception:  # non-Windows or blocked API
        out["peak_working_set_gb"] = None
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency of the runs
        return out
    if torch.cuda.is_available():
        out["peak_vram_alloc_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        out["peak_vram_reserved_gb"] = torch.cuda.max_memory_reserved() / 2 ** 30
    return out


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
