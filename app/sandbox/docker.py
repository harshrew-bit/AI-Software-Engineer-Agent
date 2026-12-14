"""Docker-based Sandbox for Isolated Execution."""

import asyncio
import logging
import os
import shlex
import stat
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

from app.config import get_settings
from app.sandbox.base import BaseSandbox, ExecutionResult
from app.sandbox.policies import (
    DEFAULT_TIMEOUT_SECONDS,
    sanitize_environment,
    truncate_output,
    validate_command_safety,
)

logger = logging.getLogger(__name__)


class DockerSandbox(BaseSandbox):
    """Containerized sandbox executing commands inside an isolated Docker container."""

    def __init__(
        self,
        workspace_path: Path,
        image_name: Optional[str] = None,
        memory_limit: Optional[str] = None,
        cpu_limit: Optional[float] = None,
    ):
        self.workspace_path = workspace_path.resolve()
        settings = get_settings()
        self.image_name = image_name or settings.docker_sandbox_image
        self.memory_limit = memory_limit or settings.sandbox_memory_limit
        self.cpu_limit = cpu_limit or settings.sandbox_cpu_limit
        self.container_id: Optional[str] = None
        self._docker_client = None
        self._state_lock = threading.Lock()
        self._generation: int = 0
        self._cleanup_task: Optional[asyncio.Task[None]] = None
        self._owner_loop: Optional[asyncio.AbstractEventLoop] = None
        self._cleanup_in_progress: bool = False

    def _bind_or_check_loop(self) -> asyncio.AbstractEventLoop:
        """Bind this sandbox instance to a single event loop and reject cross-loop use."""
        current_loop = asyncio.get_running_loop()
        with self._state_lock:
            if self._owner_loop is None:
                self._owner_loop = current_loop
            elif self._owner_loop is not current_loop:
                raise RuntimeError(
                    "DockerSandbox instance cannot be used or cleaned up across different event loops"
                )
        return current_loop

    def _get_docker_client(self):
        """Retrieve Docker client."""
        if self._docker_client is None:
            with self._state_lock:
                if self._docker_client is None:
                    import docker
                    self._docker_client = docker.from_env(timeout=30)
        return self._docker_client

    def _sync_remove_container(self, container_id: str) -> None:
        """Synchronously force-remove a container by ID (runs in worker thread)."""
        client = self._get_docker_client()
        try:
            container = client.containers.get(container_id)
            container.remove(force=True)
            logger.info(f"Removed Docker sandbox container: {container_id[:12]}")
        except Exception as exc:
            # Treat already-removed containers (docker.errors.NotFound) as cleanly gone
            if exc.__class__.__name__ == "NotFound" or "404" in str(exc):
                logger.info(f"Docker sandbox container already removed: {container_id[:12]}")
                return
            raise

    def _ensure_container_running(self) -> str:
        """Create and start container if not already active, guarding against startup/cleanup races."""
        client = self._get_docker_client()

        with self._state_lock:
            if self._cleanup_in_progress or (
                self._cleanup_task is not None and not self._cleanup_task.done()
            ):
                raise RuntimeError("DockerSandbox cleanup is still in progress")
            my_gen = self._generation
            existing_id = self.container_id

        if existing_id:
            try:
                container = client.containers.get(existing_id)
                if container.status == "running":
                    with self._state_lock:
                        if self._generation == my_gen and self.container_id == existing_id:
                            return existing_id
            except Exception:
                with self._state_lock:
                    if self.container_id == existing_id:
                        self.container_id = None

        # Create new ephemeral container with dropped capabilities and isolated volume.
        # If .git exists as a real directory, mount it read-only at /workspace/.git.
        volumes = {
            str(self.workspace_path): {
                "bind": "/workspace",
                "mode": "rw",
            }
        }
        git_dir = self.workspace_path / ".git"
        try:
            git_st = os.lstat(git_dir)
        except FileNotFoundError:
            git_st = None
        if git_st is not None:
            if stat.S_ISLNK(git_st.st_mode) or not stat.S_ISDIR(git_st.st_mode):
                raise ValueError(
                    f"Unsafe .git entry in workspace '{self.workspace_path}': must be a real directory"
                )
            volumes[str(git_dir.resolve())] = {
                "bind": "/workspace/.git",
                "mode": "ro",
            }

        nano_cpus = int(self.cpu_limit * 1e9)
        container = client.containers.run(
            image=self.image_name,
            command="tail -f /dev/null",  # Keep container alive
            detach=True,
            working_dir="/workspace",
            volumes=volumes,
            mem_limit=self.memory_limit,
            nano_cpus=nano_cpus,
            pids_limit=256,
            labels={"managed_by": "ai-swe-agent"},
            cap_drop=["ALL"],
            security_opt=["no-new-privileges:true"],
            network_mode="bridge",
        )

        # Verify cleanup was not triggered while containers.run() was executing
        with self._state_lock:
            if self._generation != my_gen or self._cleanup_in_progress:
                stale_id = container.id
                self._state_lock.release()
                try:
                    self._sync_remove_container(stale_id)
                except Exception as rm_err:
                    logger.warning(f"Failed removing superseded container {stale_id}: {rm_err}")
                finally:
                    self._state_lock.acquire()
                raise RuntimeError("DockerSandbox cleanup occurred during container startup")
            self.container_id = container.id

        logger.info(f"Spawned Docker sandbox container: {container.id[:12]}")
        return container.id

    async def run_command(
        self,
        command: Union[str, Sequence[str]],
        working_dir: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> ExecutionResult:
        """Execute command inside the Docker container with timeout and policy checks."""
        self._bind_or_check_loop()
        timeout = timeout_seconds or DEFAULT_TIMEOUT_SECONDS
        is_argv = isinstance(command, (list, tuple))
        if is_argv and not command:
            return ExecutionResult(
                command="",
                exit_code=126,
                stdout="",
                stderr="Empty command argument list.",
                timed_out=False,
            )
        command_str = shlex.join([str(c) for c in command]) if is_argv else str(command)

        # Validate command against dangerous host/kernel attacks
        try:
            validate_command_safety(command_str)
        except ValueError as err:
            return ExecutionResult(
                command=command_str,
                exit_code=126,
                stdout="",
                stderr=str(err),
                timed_out=False,
            )

        safe_env = sanitize_environment(env, allow_safe_system_paths=False)
        workdir = "/workspace" if not working_dir else f"/workspace/{working_dir.lstrip('/')}"

        start_time = time.perf_counter()
        try:
            # Run all blocking Docker SDK operations in a worker thread
            container_id = await asyncio.to_thread(self._ensure_container_running)

            # Exec run (preferring direct argv exec without /bin/sh -c for argv commands)
            exec_cmd = [str(c) for c in command] if is_argv else ["/bin/sh", "-c", command_str]

            def _exec():
                client = self._get_docker_client()
                container = client.containers.get(container_id)
                return container.exec_run(
                    cmd=exec_cmd,
                    workdir=workdir,
                    environment=safe_env,
                    demux=True,
                )

            exec_task = asyncio.to_thread(_exec)
            exec_res = await asyncio.wait_for(exec_task, timeout=float(timeout))
            exit_code = exec_res.exit_code

            stdout_bytes, stderr_bytes = exec_res.output
            stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
            stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
            timed_out = False

        except asyncio.CancelledError:
            try:
                await self.cleanup()
            except Exception as cleanup_err:
                logger.warning(f"Docker sandbox cleanup failed after cancellation: {cleanup_err}")
            raise

        except asyncio.TimeoutError:
            exit_code = 124
            stdout = ""
            stderr = f"Command timed out after {timeout} seconds inside Docker sandbox."
            timed_out = True
            # Recreate container to clean up any stuck processes
            try:
                await self.cleanup()
            except Exception as cleanup_err:
                logger.warning(f"Docker sandbox cleanup failed after timeout: {cleanup_err}")

        except Exception as e:
            logger.error(f"Docker sandbox execution error: {e}")
            return ExecutionResult(
                command=command_str,
                exit_code=1,
                stdout="",
                stderr=f"Docker sandbox error: {str(e)}",
                timed_out=False,
            )

        execution_time_ms = (time.perf_counter() - start_time) * 1000.0

        return ExecutionResult(
            command=command_str,
            exit_code=exit_code,
            stdout=truncate_output(stdout),
            stderr=truncate_output(stderr),
            execution_time_ms=execution_time_ms,
            timed_out=timed_out,
        )

    async def _remove_container(self, container_id: str) -> None:
        """Remove container off the event loop; clear container_id only after confirmed removal."""
        try:
            await asyncio.to_thread(self._sync_remove_container, container_id)
            with self._state_lock:
                if self.container_id == container_id:
                    self.container_id = None
        except Exception as e:
            logger.warning(f"Error removing container {container_id}: {e}")
            raise
        finally:
            with self._state_lock:
                self._cleanup_in_progress = False

    async def cleanup(self, *, timeout_seconds: float = 10.0) -> None:
        """Idempotently stop and remove the Docker sandbox container with bounded wait."""
        current_loop = self._bind_or_check_loop()
        with self._state_lock:
            self._generation += 1
            cid = self.container_id
            if self._cleanup_task is not None and not self._cleanup_task.done():
                cleanup_task = self._cleanup_task
            else:
                if not cid:
                    return
                self._cleanup_in_progress = True
                cleanup_task = current_loop.create_task(
                    self._remove_container(cid),
                    name=f"docker-sandbox-cleanup-{cid[:12]}",
                )
                cleanup_task.add_done_callback(
                    lambda t: t.exception() if not t.cancelled() else None
                )
                self._cleanup_task = cleanup_task

        await asyncio.wait_for(asyncio.shield(cleanup_task), timeout=timeout_seconds)
