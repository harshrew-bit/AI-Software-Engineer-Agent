"""File editing tools with safety verification and diff tracking."""

import os
import stat
from pathlib import Path
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field

from app.models.enums import ToolCategory
from app.tools.base import (
    _CURRENT_EXECUTION_APPROVED,
    BaseTool,
    ToolExecutionContext,
    ToolResult,
)


def _open_workspace_parent_fd(
    raw_file_path: str,
    workspace_path: Path,
    *,
    create_missing: bool = False,
) -> Tuple[int, str]:
    """Open unresolved target's parent directory via descriptor-relative O_NOFOLLOW traversal inside workspace_path."""
    ws_root = workspace_path.resolve()
    raw_p = Path(raw_file_path)
    if raw_p.is_absolute():
        abs_p = Path(os.path.abspath(raw_file_path))
        rel = None
        for base in (Path(os.path.abspath(workspace_path)), ws_root):
            try:
                rel = abs_p.relative_to(base)
                break
            except ValueError:
                continue
        if rel is None:
            raise ValueError(f"Path '{raw_file_path}' escapes workspace '{workspace_path}'.")
    else:
        norm = os.path.normpath(raw_file_path)
        rel = Path(norm)
        if not rel.parts or rel.parts[0] in ("", ".", "..") or ".." in rel.parts:
            raise ValueError(f"Invalid relative workspace path: '{raw_file_path}'.")

    if not rel.parts:
        raise ValueError("Target path cannot be the workspace root directory.")

    o_dir = getattr(os, "O_DIRECTORY", 0)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open(ws_root, os.O_RDONLY | o_dir | o_nofollow)
    try:
        for part in rel.parts[:-1]:
            if create_missing:
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                except FileExistsError:
                    pass
            next_fd = os.open(part, os.O_RDONLY | o_dir | o_nofollow, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd, rel.parts[-1]
    except Exception:
        os.close(cur_fd)
        raise


# --- Create File Tool ---
class CreateFileInput(BaseModel):
    file_path: str = Field(..., description="Relative path for the new file")
    content: str = Field(..., description="Exact content to write into the file")
    overwrite: bool = Field(default=False, description="Whether to overwrite if file already exists")


class CreateFileTool(BaseTool):
    name = "create_file"
    description = "Create a new file in the workspace, automatically creating any parent directories."
    category = ToolCategory.EDITING
    args_schema = CreateFileInput
    is_dangerous = False

    def requires_approval(self, args: CreateFileInput, context: ToolExecutionContext) -> bool:
        """Require approval only when overwriting an existing file."""
        if not args.overwrite:
            return False
        try:
            target_path = context.git_manager.validate_safe_path(args.file_path)
            return os.path.lexists(target_path)
        except Exception:
            return False

    async def _run(self, args: CreateFileInput, context: ToolExecutionContext) -> ToolResult:
        parent_fd = -1
        try:
            context.git_manager.validate_safe_path(args.file_path)
            parent_fd, filename = _open_workspace_parent_fd(
                args.file_path,
                context.workspace_path,
                create_missing=True,
            )

            nofollow = getattr(os, "O_NOFOLLOW", 0)
            overwrite_authorized = (
                args.overwrite
                and (
                    not context.settings.require_human_approval_for_destructive_actions
                    or _CURRENT_EXECUTION_APPROVED.get()
                )
            )
            if overwrite_authorized:
                flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | nofollow
            else:
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow

            try:
                fd = os.open(filename, flags, 0o644, dir_fd=parent_fd)
            except FileExistsError:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error=f"File '{args.file_path}' already exists. Set overwrite=True to replace it.",
                )

            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"Target '{args.file_path}' is not a regular file.")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fd = -1
                    fh.write(args.content)
            finally:
                if fd >= 0:
                    os.close(fd)

            line_count = len(args.content.splitlines())
            return ToolResult(
                tool_name=self.name,
                success=True,
                output=f"Successfully created '{args.file_path}' ({line_count} lines).",
                metadata={"file_path": args.file_path, "line_count": line_count},
            )
        except Exception as e:
            return ToolResult(tool_name=self.name, success=False, error=str(e))
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)


# --- Modify File Tool ---
class ReplacementChunk(BaseModel):
    old_content: str = Field(..., description="Exact string in the file to be replaced")
    new_content: str = Field(..., description="Replacement text")
    start_line: Optional[int] = Field(default=None, description="Optional starting line hint (1-indexed)")
    end_line: Optional[int] = Field(default=None, description="Optional ending line hint (1-indexed)")


class ModifyFileInput(BaseModel):
    file_path: str = Field(..., description="Relative path of file to modify")
    replacements: List[ReplacementChunk] = Field(
        ..., description="List of search and replacement chunks"
    )


class ModifyFileTool(BaseTool):
    name = "modify_file"
    description = (
        "Modify an existing file using precise replacement chunks. "
        "old_content must match the file content exactly."
    )
    category = ToolCategory.EDITING
    args_schema = ModifyFileInput
    is_dangerous = False

    async def _run(self, args: ModifyFileInput, context: ToolExecutionContext) -> ToolResult:
        parent_fd = -1
        file_fd = -1
        try:
            context.git_manager.validate_safe_path(args.file_path)
            parent_fd, filename = _open_workspace_parent_fd(
                args.file_path,
                context.workspace_path,
                create_missing=False,
            )
            nofollow = getattr(os, "O_NOFOLLOW", 0)
            try:
                file_fd = os.open(filename, os.O_RDWR | nofollow, dir_fd=parent_fd)
            except FileNotFoundError:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error=f"File '{args.file_path}' does not exist or is not a file.",
                )

            st = os.fstat(file_fd)
            if not stat.S_ISREG(st.st_mode):
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error=f"File '{args.file_path}' does not exist or is not a file.",
                )

            raw_bytes = bytearray()
            while True:
                chunk_bytes = os.read(file_fd, 65536)
                if not chunk_bytes:
                    break
                raw_bytes.extend(chunk_bytes)
            current_content = bytes(raw_bytes).decode("utf-8")
            updated_content = current_content

            for idx, chunk in enumerate(args.replacements, start=1):
                if chunk.old_content not in updated_content:
                    return ToolResult(
                        tool_name=self.name,
                        success=False,
                        error=(
                            f"Replacement chunk #{idx} failed: old_content was not found in '{args.file_path}'. "
                            f"Make sure whitespace, indentation, and characters match the file exactly."
                        ),
                    )

                count = updated_content.count(chunk.old_content)
                if count > 1:
                    return ToolResult(
                        tool_name=self.name,
                        success=False,
                        error=(
                            f"Replacement chunk #{idx} matched {count} times in '{args.file_path}'. "
                            f"Include more surrounding context lines in old_content to make the match unique."
                        ),
                    )

                updated_content = updated_content.replace(chunk.old_content, chunk.new_content, 1)

            encoded = updated_content.encode("utf-8")
            os.lseek(file_fd, 0, os.SEEK_SET)
            os.ftruncate(file_fd, 0)
            written = 0
            while written < len(encoded):
                written += os.write(file_fd, encoded[written:])

            return ToolResult(
                tool_name=self.name,
                success=True,
                output=f"Successfully applied {len(args.replacements)} replacement(s) to '{args.file_path}'.",
                metadata={"file_path": args.file_path, "replacements_count": len(args.replacements)},
            )
        except Exception as e:
            return ToolResult(tool_name=self.name, success=False, error=str(e))
        finally:
            if file_fd >= 0:
                os.close(file_fd)
            if parent_fd >= 0:
                os.close(parent_fd)


# --- Delete File Tool ---
class DeleteFileInput(BaseModel):
    file_path: str = Field(..., description="Relative path of file to delete")


class DeleteFileTool(BaseTool):
    name = "delete_file"
    description = "Delete a file from the repository. This is a protected action."
    category = ToolCategory.EDITING
    args_schema = DeleteFileInput
    is_dangerous = True  # Triggers HITL approval checkpoint

    async def _run(self, args: DeleteFileInput, context: ToolExecutionContext) -> ToolResult:
        parent_fd = -1
        try:
            context.git_manager.validate_safe_path(args.file_path)
            parent_fd, filename = _open_workspace_parent_fd(
                args.file_path,
                context.workspace_path,
                create_missing=False,
            )
            try:
                st = os.lstat(filename, dir_fd=parent_fd)
            except FileNotFoundError:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error=f"File '{args.file_path}' does not exist.",
                )

            if stat.S_ISLNK(st.st_mode):
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error=f"Refusing to delete symlink '{args.file_path}'.",
                )
            if stat.S_ISREG(st.st_mode):
                os.unlink(filename, dir_fd=parent_fd)
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    output=f"Successfully deleted file '{args.file_path}'.",
                )
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=f"'{args.file_path}' is a directory, not a file.",
            )
        except Exception as e:
            return ToolResult(tool_name=self.name, success=False, error=str(e))
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)
