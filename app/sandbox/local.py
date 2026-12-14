"""Local Subprocess Sandbox with strict boundary and policy enforcement."""

import asyncio
import logging
import os
import shlex
import signal
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

from app.sandbox.base import BaseSandbox, ExecutionResult
from app.sandbox.policies import (
    DEFAULT_TIMEOUT_SECONDS,
    sanitize_environment,
    truncate_output,
    validate_command_safety,
)

logger = logging.getLogger(__name__)


class LocalSubprocessSandbox(BaseSandbox):
    """Secure local execution fallback strictly bounded to the workspace directory."""

    def __init__(self, workspace_path: Path):
        self.workspace_path = workspace_path.resolve()
        if not self.workspace_path.exists():
            self.workspace_path.mkdir(parents=True, exist_ok=True)

    async def _terminate_process_tree(
        self,
        process: asyncio.subprocess.Process,
        *,
        grace_seconds: float = 0.5,
    ) -> None:
        """Terminate a subprocess and its entire POSIX process group cleanly, then reap it."""
        if process.returncode is not None:
            return

        pid = getattr(process, "pid", None)
        owned_pgid: Optional[int] = None
        if os.name == "posix" and hasattr(os, "killpg") and isinstance(pid, int) and pid > 0:
            try:
                pgid = os.getpgid(pid)
                if pgid == pid:
                    owned_pgid = pgid
            except (ProcessLookupError, PermissionError, OSError):
                owned_pgid = None

        def _signal_pg_or_process(sig: int) -> None:
            if owned_pgid is not None:
                try:
                    os.killpg(owned_pgid, sig)
                    return
                except (ProcessLookupError, PermissionError, OSError):
                    pass
            if process.returncode is not None:
                return
            try:
                if sig == signal.SIGTERM:
                    process.terminate()
                else:
                    process.kill()
            except ProcessLookupError:
                pass

        try:
            _signal_pg_or_process(signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), timeout=grace_seconds)
            except asyncio.TimeoutError:
                pass

            # Always send SIGKILL to the owned process group even if the direct child
            # already exited on SIGTERM, so SIGTERM-ignoring grandchildren cannot survive.
            if owned_pgid is not None:
                try:
                    os.killpg(owned_pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
            elif process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

            if process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    logger.warning("Timed out waiting for killed process %s to exit", pid)
        except Exception as kill_err:
            logger.warning(f"Error terminating process tree: {kill_err}")

    async def run_command(
        self,
        command: Union[str, Sequence[str]],
        working_dir: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> ExecutionResult:
        """Run command in local subprocess with security policies."""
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

        # 1. Validate against forbidden malicious patterns
        try:
            validate_command_safety(command_str)
        except ValueError as err:
            return ExecutionResult(
                command=command_str,
                exit_code=126,  # Command cannot execute
                stdout="",
                stderr=str(err),
                timed_out=False,
            )

        # 2. Determine and validate working directory
        cwd = self.workspace_path
        if working_dir:
            target_cwd = (self.workspace_path / working_dir).resolve()
            try:
                target_cwd.relative_to(self.workspace_path)
                cwd = target_cwd
            except ValueError:
                return ExecutionResult(
                    command=command_str,
                    exit_code=1,
                    stdout="",
                    stderr=f"Security Error: working_dir '{working_dir}' escapes workspace boundary.",
                    timed_out=False,
                )

        # 3. Sanitize environment variables
        safe_env = sanitize_environment(env)

        # 4. Execute asynchronously with strict timeout (preferring exec without shell for argv)
        start_time = time.perf_counter()
        timed_out = False
        subprocess_kwargs: Dict[str, object] = {
            "cwd": str(cwd),
            "env": safe_env,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if os.name == "posix":
            subprocess_kwargs["start_new_session"] = True

        process: Optional[asyncio.subprocess.Process] = None
        try:
            if is_argv:
                process = await asyncio.create_subprocess_exec(
                    *[str(c) for c in command],
                    **subprocess_kwargs,  # type: ignore[arg-type]
                )
            else:
                process = await asyncio.create_subprocess_shell(
                    command_str,
                    **subprocess_kwargs,  # type: ignore[arg-type]
                )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    process.communicate(), timeout=float(timeout)
                )
                exit_code = process.returncode or 0
                stdout = stdout_bytes.decode("utf-8", errors="replace")
                stderr = stderr_bytes.decode("utf-8", errors="replace")
            except asyncio.CancelledError:
                await self._terminate_process_tree(process)
                raise
            except asyncio.TimeoutError:
                timed_out = True
                await self._terminate_process_tree(process)
                exit_code = 124  # Standard timeout exit code
                stdout = ""
                stderr = f"Command timed out after {timeout} seconds."

        except asyncio.CancelledError:
            if process is not None and process.returncode is None:
                await self._terminate_process_tree(process)
            raise
        except Exception as e:
            logger.error(f"Execution failed: {e}")
            return ExecutionResult(
                command=command_str,
                exit_code=1,
                stdout="",
                stderr=f"Subprocess invocation error: {str(e)}",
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

    async def cleanup(self) -> None:
        """Local sandbox cleanup (no container to destroy)."""
        pass
