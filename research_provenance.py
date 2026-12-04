"""Best-effort Git provenance; deployed source trees need not contain .git."""
import logging
import re
import subprocess
from pathlib import Path


def get_git_commit(project_root, logger=None):
    """Return a real Git commit or 'unknown'; metadata must not prevent training."""
    log = logger or logging.getLogger(__name__)
    try:
        root = Path(project_root).resolve()
        # A Git worktree uses a .git file, while a normal clone uses a directory.
        # Do not accidentally report the commit of an unrelated parent repository.
        if not (root / ".git").exists():
            log.warning("Git metadata unavailable: no .git in %s; continuing with git_commit=unknown", root)
            return "unknown"
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", commit):
            log.warning("Unexpected Git commit value; continuing with git_commit=unknown")
            return "unknown"
        return commit.lower()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        log.warning("Git metadata unavailable (%s); continuing with git_commit=unknown", exc)
        return "unknown"
