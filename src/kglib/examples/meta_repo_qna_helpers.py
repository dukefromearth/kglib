from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Iterable


def git_sha(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()
    except Exception:
        return None


def hash_files(repo_root: Path, files: Iterable[Path]) -> str:
    h = hashlib.sha256()
    for path in sorted(files):
        try:
            h.update(path.relative_to(repo_root).as_posix().encode())
            h.update(path.read_bytes())
        except Exception:
            continue
    return h.hexdigest()
