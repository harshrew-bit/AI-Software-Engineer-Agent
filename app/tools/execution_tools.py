"""Sandboxed execution tools for running commands and tests."""

import re
import shlex
from typing import List, Optional
from pydantic import BaseModel, Field

from app.models.enums import ToolCategory
from app.repository.git_manager import GitWorkspaceError
from app.tools.base import BaseTool, ToolExecutionContext, ToolResult


# --- Run Command Tool ---
class RunCommandInput(BaseModel):
    command: str = Field(..., description="Shell command to execute inside the sandbox")
    working_dir: Optional[str] = Field(default=None, description="Optional relative directory")
    timeout_seconds: Optional[int] = Field(default=None, description="Optional custom timeout in seconds")


class RunCommandTool(BaseTool):
    name = "run_command"
    description = "Execute a shell command inside the secure sandbox environment. This is a protected action."
    category = ToolCategory.EXECUTION
    args_schema = RunCommandInput
    is_dangerous = True  # Arbitrary shell execution requires approval

    async def _run(self, args: RunCommandInput, context: ToolExecutionContext) -> ToolResult:
        try:
            res = await context.sandbox.run_command(
                command=args.command,
                working_dir=args.working_dir,
                timeout_seconds=args.timeout_seconds,
            )

            output_combined = ""
            if res.stdout:
                output_combined += f"--- STDOUT ---\n{res.stdout}\n"
            if res.stderr:
                output_combined += f"--- STDERR ---\n{res.stderr}\n"

            status_str = "SUCCESS" if res.is_success else "FAILED"
            summary = (
                f"Command: `{args.command}`\n"
                f"Exit Code: {res.exit_code} ({status_str})\n"
                f"Execution Time: {res.execution_time_ms:.1f} ms\n\n"
                f"{output_combined.strip() or '(No output)'}"
            )

            return ToolResult(
                tool_name=self.name,
                success=res.is_success,
                output=summary if res.is_success else None,
                error=summary if not res.is_success else None,
                exit_code=res.exit_code,
                execution_time_ms=res.execution_time_ms,
                metadata={"timed_out": res.timed_out},
            )
        except Exception as e:
            return ToolResult(tool_name=self.name, success=False, error=str(e))


# --- Run Tests Tool ---
class RunTestsInput(BaseModel):
    test_command: Optional[str] = Field(
        default=None,
        description="Explicit test command (e.g. 'pytest', 'python -m unittest', 'npm test'). If omitted, auto-detects.",
    )
    test_path: Optional[str] = Field(default=None, description="Optional specific test file or directory path")


_SHELL_META_RE = re.compile(r"[;&|`$><\n\r\x00]")


class RunTestsTool(BaseTool):
    name = "run_tests"
    description = "Execute test suites inside the sandbox and parse test pass/fail metrics."
    category = ToolCategory.EXECUTION
    args_schema = RunTestsInput
    is_dangerous = False

    def _validate_safe_test_path(self, raw_path: str, context: ToolExecutionContext) -> str:
        """Validate test_path stays inside workspace, outside .git, and has no shell/option chars."""
        cleaned = raw_path.strip()
        if not cleaned or cleaned.startswith("-") or _SHELL_META_RE.search(cleaned):
            raise ValueError(f"Unsafe test_path: {raw_path!r}")
        resolved = context.git_manager.validate_safe_path(cleaned)
        rel = resolved.relative_to(context.workspace_path.resolve()).as_posix()
        return rel

    def _detect_test_argv(self, context: ToolExecutionContext) -> List[str]:
        """Inspect repository files to auto-detect a predefined safe test command argv."""
        ws = context.workspace_path
        if (ws / "pytest.ini").exists() or (ws / "pyproject.toml").exists() or (ws / "tests").exists():
            return ["pytest", "-v"]
        if any(ws.glob("test_*.py")) or any(ws.glob("*_test.py")):
            return ["pytest", "-v"]
        req_file = ws / "requirements.txt"
        if req_file.exists():
            try:
                if "pytest" in req_file.read_text(encoding="utf-8", errors="ignore"):
                    return ["pytest", "-v"]
            except Exception:
                pass
        if (ws / "package.json").exists():
            return ["npm", "test"]
        if (ws / "Cargo.toml").exists():
            return ["cargo", "test"]
        if (ws / "go.mod").exists():
            return ["go", "test", "./..."]
        return ["python", "-m", "unittest", "discover"]

    def _build_predefined_test_argv(
        self, args: RunTestsInput, context: ToolExecutionContext
    ) -> Optional[List[str]]:
        """Parse and validate predefined test commands into an argv array; return None for custom commands."""
        rel_test_path: Optional[str] = None
        if args.test_path is not None:
            rel_test_path = self._validate_safe_test_path(args.test_path, context)

        if not args.test_command:
            argv = self._detect_test_argv(context)
            if rel_test_path:
                if argv == ["go", "test", "./..."]:
                    argv = ["go", "test", rel_test_path]
                else:
                    argv.append(rel_test_path)
            return argv

        raw_cmd = args.test_command.strip()
        if not raw_cmd or _SHELL_META_RE.search(raw_cmd):
            return None
        try:
            tokens = shlex.split(raw_cmd)
        except ValueError:
            return None
        if not tokens:
            return None

        # Exact predefined non-pytest commands (no arbitrary flags/args allowed)
        if tokens in (
            ["npm", "test"],
            ["cargo", "test"],
            ["go", "test", "./..."],
            ["python", "-m", "unittest", "discover"],
            ["python3", "-m", "unittest", "discover"],
        ):
            if rel_test_path:
                if tokens[0] == "go":
                    return ["go", "test", rel_test_path]
                return [*tokens, rel_test_path]
            return tokens

        # Restricted pytest runner: pytest [-v|-q] [safe_test_path] or python[3] -m pytest [-v|-q] [safe_test_path]
        prefix: Optional[List[str]] = None
        rest: List[str] = []
        if tokens[0] == "pytest":
            prefix = ["pytest"]
            rest = tokens[1:]
        elif len(tokens) >= 3 and tokens[0] in ("python", "python3") and tokens[1:3] == ["-m", "pytest"]:
            prefix = tokens[:3]
            rest = tokens[3:]

        if prefix is None:
            return None

        flags: List[str] = []
        path_arg: Optional[str] = None
        for tok in rest:
            if tok in ("-v", "-q"):
                flags.append(tok)
            elif tok.startswith("-"):
                return None
            elif path_arg is None:
                try:
                    path_arg = self._validate_safe_test_path(tok, context)
                except Exception:
                    return None
            else:
                return None

        argv = [*prefix, *flags]
        if path_arg is not None:
            argv.append(path_arg)
        if rel_test_path is not None:
            argv.append(rel_test_path)
        return argv

    def requires_approval(self, args: RunTestsInput, context: ToolExecutionContext) -> bool:
        """Require approval for custom/non-predefined test commands; predefined safe runners do not."""
        try:
            return self._build_predefined_test_argv(args, context) is None
        except (ValueError, GitWorkspaceError):
            # Invalid test_path will fail closed in _run without executing anything.
            return False

    def _parse_pytest_output(self, stdout: str):
        """Extract test summary metrics from pytest output."""
        passed = 0
        failed = 0
        errors = 0

        # Regex for '5 passed, 2 failed, 1 error in 1.23s'
        match = re.search(r"=+\s*(.*?)\s+in\s+[\d\.]+s\s*=+", stdout)
        if match:
            summary_str = match.group(1)
            p_match = re.search(r"(\d+)\s+passed", summary_str)
            f_match = re.search(r"(\d+)\s+failed", summary_str)
            e_match = re.search(r"(\d+)\s+error", summary_str)

            if p_match:
                passed = int(p_match.group(1))
            if f_match:
                failed = int(f_match.group(1))
            if e_match:
                errors = int(e_match.group(1))

        return passed, failed, errors

    async def _run(self, args: RunTestsInput, context: ToolExecutionContext) -> ToolResult:
        try:
            argv = self._build_predefined_test_argv(args, context)
            if argv is not None:
                cmd_str = shlex.join(argv)
                res = await context.sandbox.run_command(command=argv)
            else:
                if args.test_path is not None:
                    self._validate_safe_test_path(args.test_path, context)
                cmd_str = (args.test_command or "").strip()
                if args.test_path:
                    cmd_str = f"{cmd_str} {shlex.quote(args.test_path.strip())}"
                res = await context.sandbox.run_command(command=cmd_str)

            passed, failed, errors = self._parse_pytest_output(res.stdout)
            total = passed + failed + errors

            output_summary = (
                f"Test Command: `{cmd_str}`\n"
                f"Status: {'PASSED' if res.is_success else 'FAILED'}\n"
                f"Exit Code: {res.exit_code}\n"
                f"Metrics: {passed} passed, {failed} failed, {errors} errors (Total: {total})\n\n"
                f"--- STDOUT ---\n{res.stdout}\n"
            )
            if res.stderr:
                output_summary += f"\n--- STDERR ---\n{res.stderr}\n"

            return ToolResult(
                tool_name=self.name,
                success=res.is_success,
                output=output_summary if res.is_success else None,
                error=output_summary if not res.is_success else None,
                exit_code=res.exit_code,
                execution_time_ms=res.execution_time_ms,
                metadata={
                    "command": cmd_str,
                    "passed": passed,
                    "failed": failed,
                    "errors": errors,
                    "total": total,
                    "is_success": res.is_success,
                },
            )
        except Exception as e:
            return ToolResult(tool_name=self.name, success=False, error=str(e))
