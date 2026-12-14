"""Workspace Service for isolated directory allocations and lifecycle."""

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

_VALID_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class WorkspaceService:
    """Allocates, resolves, and purges local disk workspace directories."""

    def __init__(self, root_dir: Optional[Path] = None):
        settings = get_settings()
        self.root_dir = (root_dir or settings.workspaces_root).resolve()

    @staticmethod
    def _validate_task_id(task_id: str) -> str:
        if not isinstance(task_id, str):
            raise ValueError("task_id must be a string")
        cleaned = task_id.strip()
        if (
            not cleaned
            or "\x00" in cleaned
            or "/" in cleaned
            or "\\" in cleaned
            or cleaned in (".", "..")
            or ".." in cleaned
            or os.path.isabs(cleaned)
            or not _VALID_TASK_ID_RE.match(cleaned)
        ):
            raise ValueError(f"Invalid task_id for workspace path: {task_id!r}")
        return cleaned

    def get_task_workspace_path(self, task_id: str) -> Path:
        """Derive and validate absolute workspace directory path strictly inside root_dir."""
        safe_task_id = self._validate_task_id(task_id)
        root = self.root_dir.resolve()
        candidate = (root / safe_task_id).resolve()
        if candidate == root or not candidate.is_relative_to(root):
            raise ValueError(
                f"Workspace path '{candidate}' escapes configured root '{root}'"
            )
        return candidate

    def allocate_workspace(self, task_id: str) -> Path:
        """Create a fresh workspace directory for a task."""
        path = self.get_task_workspace_path(task_id)
        if path.exists():
            try:
                shutil.rmtree(path)
            except OSError as exc:
                logger.warning(f"Failed removing pre-existing workspace at {path}: {exc}")
                raise
        path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Allocated workspace at {path}")
        return path

    def purge_workspace(self, task_id: str) -> None:
        """Delete task workspace from disk."""
        path = self.get_task_workspace_path(task_id)
        if path.exists():
            try:
                shutil.rmtree(path)
                logger.info(f"Purged workspace at {path}")
            except OSError as exc:
                logger.warning(f"Failed purging workspace at {path}: {exc}")
