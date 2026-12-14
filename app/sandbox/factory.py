"""Sandbox Factory with Docker availability check and fallback."""

import asyncio
import logging
from pathlib import Path
from typing import Optional

from app.config.settings import Settings, get_settings
from app.sandbox.base import BaseSandbox
from app.sandbox.docker import DockerSandbox
from app.sandbox.local import LocalSubprocessSandbox

logger = logging.getLogger(__name__)
DEFAULT_DOCKER_PING_TIMEOUT_SECONDS = 5.0


class SandboxUnavailableError(RuntimeError):
    """Raised when an isolated Docker sandbox is required/preferred but unavailable."""


def is_docker_available(timeout_seconds: float = DEFAULT_DOCKER_PING_TIMEOUT_SECONDS) -> bool:
    """Check if Docker daemon is reachable and responding within a bounded timeout."""
    try:
        import docker
        client = docker.from_env(timeout=timeout_seconds)
        try:
            client.ping()
            return True
        finally:
            if hasattr(client, "close"):
                client.close()
    except Exception:
        return False


def get_sandbox(
    workspace_path: Path,
    prefer_docker: bool = True,
    image_name: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> BaseSandbox:
    """Return DockerSandbox when available, or fail closed unless dev fallback is explicitly enabled."""
    resolved_settings = settings or get_settings()
    docker_preferred = prefer_docker and resolved_settings.require_docker_sandbox

    if docker_preferred and is_docker_available():
        logger.info("Instantiating DockerSandbox.")
        return DockerSandbox(workspace_path=workspace_path, image_name=image_name)

    if (
        resolved_settings.app_env == "development"
        and resolved_settings.allow_local_sandbox_fallback
    ):
        logger.warning(
            "SECURITY WARNING: Docker sandbox unavailable or disabled (app_env=%s); "
            "falling back to unsandboxed LocalSubprocessSandbox because "
            "allow_local_sandbox_fallback=True is explicitly enabled.",
            resolved_settings.app_env,
        )
        return LocalSubprocessSandbox(workspace_path=workspace_path)

    if not docker_preferred:
        raise SandboxUnavailableError(
            "Docker sandbox was disabled, and local subprocess fallback is not permitted "
            f"(app_env={resolved_settings.app_env!r}, "
            f"allow_local_sandbox_fallback={resolved_settings.allow_local_sandbox_fallback})."
        )

    raise SandboxUnavailableError(
        "Docker daemon is unavailable and local subprocess fallback is disabled "
        f"(app_env={resolved_settings.app_env!r}, "
        f"allow_local_sandbox_fallback={resolved_settings.allow_local_sandbox_fallback}). "
        "Start Docker, or in development only, explicitly set allow_local_sandbox_fallback=True."
    )


async def aget_sandbox(
    workspace_path: Path,
    prefer_docker: bool = True,
    image_name: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> BaseSandbox:
    """Asynchronously resolve sandbox without blocking the event loop on Docker daemon IPC."""
    return await asyncio.to_thread(
        get_sandbox,
        workspace_path=workspace_path,
        prefer_docker=prefer_docker,
        image_name=image_name,
        settings=settings,
    )
