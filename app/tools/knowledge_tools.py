"""Read-only knowledge graph retrieval tools backed by KnowledgeService."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.knowledge.service import (
    ModuleKnowledgeQueryResult,
    RelatedTestsQueryResult,
    RepoArchitectureQueryResult,
    SymbolQueryResult,
    _bound_context_text,
)
from app.models.enums import ToolCategory
from app.tools.base import (
    BaseTool,
    CodingKnowledgeState,
    ToolExecutionContext,
    ToolResult,
)

_DOCSTRING_PREVIEW_MAX_CHARS = 200
_PARAMS_PREVIEW_CAP = 8
_SPECIFIERS_PREVIEW_CAP = 3
_EVIDENCE_PREVIEW_CAP = 3


class _StrictKnowledgeInput(BaseModel):
    """Flat strict input base rejecting server-controlled or unknown tool arguments."""

    model_config = ConfigDict(extra="forbid")


class GetRepoArchitectureInput(_StrictKnowledgeInput):
    """Input schema for get_repo_architecture."""

    section: Literal["summary", "modules", "dependencies", "unresolved_imports"] = Field(
        default="summary",
        description="Which slice of repository knowledge to inspect.",
    )
    test_only: Optional[bool] = Field(
        default=None,
        description=(
            "When section='modules', optionally filter to only test modules (True) "
            "or production modules (False)."
        ),
    )
    limit: int = Field(default=30, ge=1, le=50, description="Maximum items to return.")
    offset: int = Field(default=0, ge=0, le=1000, description="Pagination offset.")


class InspectModuleKnowledgeInput(_StrictKnowledgeInput):
    """Input schema for inspect_module_knowledge."""

    file_path: str = Field(
        ...,
        min_length=1,
        description="Workspace-relative POSIX file path of the module.",
    )
    include_symbols: bool = Field(
        default=True,
        description="Include symbols defined in the module.",
    )
    include_imports: bool = Field(
        default=True,
        description="Include outgoing direct and unresolved imports.",
    )
    include_reverse_importers: bool = Field(
        default=True,
        description="Include modules that import this file.",
    )
    include_external_imports: bool = Field(
        default=True,
        description="Include external dependency imports.",
    )
    limit: int = Field(
        default=25,
        ge=1,
        le=50,
        description="Maximum entries per subsection.",
    )


class FindSymbolsInput(_StrictKnowledgeInput):
    """Input schema for find_symbols."""

    qualified_name: Optional[str] = Field(
        default=None,
        description="Exact symbol qualified name (mutually exclusive with qualified_name_prefix).",
    )
    qualified_name_prefix: Optional[str] = Field(
        default=None,
        description="Qualified-name prefix, e.g. 'app.services.' (mutually exclusive with qualified_name).",
    )
    file_path: Optional[str] = Field(
        default=None,
        description="Optional workspace-relative file path filter.",
    )
    limit: int = Field(default=25, ge=1, le=50, description="Maximum symbols to return.")
    offset: int = Field(default=0, ge=0, le=1000, description="Pagination offset.")

    @model_validator(mode="after")
    def _validate_filters(self) -> FindSymbolsInput:
        if self.qualified_name is not None and not self.qualified_name.strip():
            raise ValueError("qualified_name must be non-empty when provided.")
        if (
            self.qualified_name_prefix is not None
            and not self.qualified_name_prefix.strip()
        ):
            raise ValueError("qualified_name_prefix must be non-empty when provided.")
        if self.file_path is not None and not self.file_path.strip():
            raise ValueError("file_path must be non-empty when provided.")
        if (
            self.qualified_name is not None
            and self.qualified_name_prefix is not None
        ):
            raise ValueError(
                "Specify at most one of 'qualified_name' or 'qualified_name_prefix'."
            )
        if (
            self.qualified_name is None
            and self.qualified_name_prefix is None
            and self.file_path is None
        ):
            raise ValueError(
                "At least one filter (qualified_name, qualified_name_prefix, or file_path) is required."
            )
        return self


class FindRelatedTestsInput(_StrictKnowledgeInput):
    """Input schema for find_related_tests."""

    file_path: str = Field(
        ...,
        min_length=1,
        description="Workspace-relative POSIX file path to find related tests for.",
    )
    min_confidence: Literal["all", "high", "medium"] = Field(
        default="all",
        description="Minimum confidence threshold ('high', 'medium' includes high+medium, or 'all').",
    )
    limit: int = Field(
        default=25,
        ge=1,
        le=50,
        description="Maximum test matches to return.",
    )


def _preview_docstring(raw: Optional[str]) -> Optional[str]:
    """Return single-line collapsed docstring preview capped to _DOCSTRING_PREVIEW_MAX_CHARS."""
    if not raw:
        return None
    collapsed = " ".join(raw.split())
    if not collapsed:
        return None
    if len(collapsed) <= _DOCSTRING_PREVIEW_MAX_CHARS:
        return collapsed
    return collapsed[: _DOCSTRING_PREVIEW_MAX_CHARS - 3].rstrip() + "..."


def _format_param_preview(params: List[str]) -> str:
    """Format symbol parameter list preview bounded to _PARAMS_PREVIEW_CAP."""
    if not params:
        return ""
    head = ", ".join(params[:_PARAMS_PREVIEW_CAP])
    if len(params) > _PARAMS_PREVIEW_CAP:
        return f"{head}, ... (+{len(params) - _PARAMS_PREVIEW_CAP} more)"
    return head


def _resolve_knowledge_execution(
    tool_name: str,
    context: ToolExecutionContext,
) -> Tuple[Optional[Tuple[Any, str, bool]], Optional[ToolResult]]:
    """Verify server-supplied knowledge context and refresh permission before querying."""
    if not context.settings.knowledge_enabled:
        return None, ToolResult(
            tool_name=tool_name,
            success=False,
            error=(
                "Knowledge retrieval is disabled in settings. "
                "Continue with list_files, read_file, search_code, and inspect_directory."
            ),
            metadata={"reason": "knowledge_disabled"},
        )

    service = context.knowledge_service
    if service is None:
        return None, ToolResult(
            tool_name=tool_name,
            success=False,
            error=(
                "KnowledgeService is unavailable for this task. "
                "Continue with list_files, read_file, search_code, and inspect_directory."
            ),
            metadata={"reason": "knowledge_unavailable"},
        )

    kstate: Optional[CodingKnowledgeState] = context.knowledge_state
    if kstate is not None:
        active_snapshot_id = kstate.snapshot_id
    else:
        active_snapshot_id = context.knowledge_snapshot_id
    if (
        not active_snapshot_id
        or not isinstance(active_snapshot_id, str)
        or not active_snapshot_id.strip()
    ):
        return None, ToolResult(
            tool_name=tool_name,
            success=False,
            error=(
                "No active knowledge snapshot is available for this task. "
                "Continue with list_files, read_file, search_code, and inspect_directory."
            ),
            metadata={"reason": "snapshot_missing"},
        )

    if kstate is not None:
        allow_refresh = (
            bool(context.settings.knowledge_refresh_on_stale)
            and not kstate.refresh_blocked
            and kstate.coding_refreshes_used < kstate.max_coding_refreshes
        )
    else:
        allow_refresh = bool(context.settings.knowledge_refresh_on_stale)

    return (service, active_snapshot_id, allow_refresh), None


def _apply_result_state_updates(context: ToolExecutionContext, result: Any) -> int:
    """Propagate consumed refresh budget, refreshed snapshot IDs, and block state back to context."""
    consumed = int(getattr(result, "refreshes_consumed", 0) or 0)
    kstate = context.knowledge_state
    reason = getattr(result, "reason", None)
    freshness = getattr(result, "freshness", None)
    res_snapshot_id = getattr(result, "snapshot_id", None)
    res_fingerprint = getattr(result, "content_fingerprint", None)

    if kstate is not None:
        if consumed > 0:
            kstate.coding_refreshes_used += consumed
        if reason == "refresh_failed":
            kstate.refresh_blocked = True
        elif freshness in ("verified_live", "refreshed"):
            if res_snapshot_id:
                kstate.snapshot_id = res_snapshot_id
                context.knowledge_snapshot_id = res_snapshot_id
            if res_fingerprint:
                kstate.content_fingerprint = res_fingerprint
            kstate.workspace_hint = "clean"
            kstate.refresh_blocked = False
    elif getattr(result, "refreshed", False) and res_snapshot_id:
        context.knowledge_snapshot_id = res_snapshot_id

    return consumed


def _build_failure_tool_result(
    tool_name: str,
    context: ToolExecutionContext,
    result: Any,
    consumed: int,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> ToolResult:
    """Translate a failed KnowledgeService result into a clear fail-closed ToolResult."""
    reason = getattr(result, "reason", None) or getattr(result, "freshness", "unavailable")
    kstate = context.knowledge_state
    error_text = getattr(result, "error", None)

    if reason == "stale_exhausted":
        if kstate is not None and kstate.refresh_blocked:
            message = (
                "Knowledge refresh failed after workspace edits; snapshot is unavailable. "
                "Continue with read_file, search_code, and list_files."
            )
        elif (
            kstate is not None
            and kstate.coding_refreshes_used >= kstate.max_coding_refreshes
        ):
            message = (
                f"Knowledge refresh budget exhausted "
                f"({kstate.coding_refreshes_used}/{kstate.max_coding_refreshes}). "
                "Continue using read_file, search_code, list_files, modify_file, and run_tests."
            )
        else:
            message = (
                error_text
                or "Knowledge snapshot is stale and refresh is disabled. "
                "Continue using read_file, search_code, and list_files."
            )
    elif reason == "refresh_failed":
        message = (
            error_text
            or "Knowledge refresh failed after workspace edits; snapshot is unavailable. "
            "Continue with read_file, search_code, and list_files."
        )
    else:
        message = error_text or f"Knowledge query failed ({reason})."

    metadata: Dict[str, Any] = {
        "snapshot_id": getattr(result, "snapshot_id", None),
        "freshness": getattr(result, "freshness", "unavailable"),
        "reason": reason,
        "refreshed": bool(getattr(result, "refreshed", False)),
        "refreshes_consumed": consumed,
    }
    if extra_meta:
        metadata.update(extra_meta)

    return ToolResult(
        tool_name=tool_name,
        success=False,
        error=message,
        metadata=metadata,
    )


async def _execute_knowledge_call(
    tool_name: str,
    context: ToolExecutionContext,
    invoke_fn: Callable[[Any, str, bool], Awaitable[Any]],
    format_sections_fn: Callable[[Any], List[str]],
    build_success_meta_fn: Callable[[Any, int], Dict[str, Any]],
    failure_extra_meta: Optional[Dict[str, Any]] = None,
) -> ToolResult:
    """Run shared KnowledgeService dispatch, state updates, formatting, and output bounding."""
    resolved, early_err = _resolve_knowledge_execution(tool_name, context)
    if early_err is not None:
        return early_err
    assert resolved is not None
    service, active_snapshot_id, allow_refresh = resolved

    try:
        res = await invoke_fn(service, active_snapshot_id, allow_refresh)
    except asyncio.CancelledError:
        raise
    except TimeoutError as exc:
        detail = str(exc).strip()
        msg = (
            f"Knowledge query timed out: {detail}"
            if detail
            else "Knowledge query timed out."
        )
        return ToolResult(
            tool_name=tool_name,
            success=False,
            error=msg,
            metadata={"reason": "query_timeout"},
        )
    except ValueError as exc:
        return ToolResult(
            tool_name=tool_name,
            success=False,
            error=str(exc),
            metadata={"reason": "invalid_input"},
        )
    except Exception as exc:
        return ToolResult(
            tool_name=tool_name,
            success=False,
            error=f"Knowledge query failed: {exc}",
            metadata={"reason": "query_error"},
        )

    consumed = _apply_result_state_updates(context, res)
    if not res.success:
        return _build_failure_tool_result(
            tool_name,
            context,
            res,
            consumed,
            extra_meta=failure_extra_meta,
        )

    sections = format_sections_fn(res)
    output = _bound_context_text(sections, context.settings.knowledge_tool_max_chars)
    metadata = build_success_meta_fn(res, consumed)
    return ToolResult(
        tool_name=tool_name,
        success=True,
        output=output,
        metadata=metadata,
    )


class GetRepoArchitectureTool(BaseTool):
    """Retrieve repository architecture overview, modules, dependencies, or unresolved imports."""

    name = "get_repo_architecture"
    description = (
        "Inspect repository architecture summary, paginated modules (optionally filtered to test/prod), "
        "frameworks and dependencies, or unresolved/ambiguous imports from the verified knowledge graph."
    )
    category = ToolCategory.KNOWLEDGE
    args_schema = GetRepoArchitectureInput
    is_dangerous = False

    async def _run(
        self,
        args: GetRepoArchitectureInput,
        context: ToolExecutionContext,
    ) -> ToolResult:
        def _format_sections(res: RepoArchitectureQueryResult) -> List[str]:
            header = (
                f"# Repository Architecture ({res.section})\n"
                f"- Snapshot ID: {res.snapshot_id}\n"
                f"- Freshness: {res.freshness}"
            )
            sections: List[str] = [header]

            if res.section == "summary":
                repo = res.repository
                repo_line = (
                    f"- Repository: {repo.name} ({repo.id}), branch={repo.default_branch or 'unknown'}, "
                    f"commit={repo.commit_sha or 'uncommitted'}"
                    if repo is not None
                    else "- Repository: unavailable"
                )
                counts_line = (
                    f"- Counts: files={res.total_files}, modules={res.total_modules} "
                    f"(prod={res.prod_module_count}, test={res.test_module_count}), "
                    f"symbols={res.total_symbols}, dependencies={len(res.dependencies)}, "
                    f"configurations={len(res.configurations)}"
                )
                fw_line = (
                    "- Frameworks: "
                    + (", ".join(f"{fw.name} ({fw.category})" for fw in res.frameworks[:20]) or "none detected")
                )
                cfg_line = (
                    "- Configurations: "
                    + (
                        ", ".join(f"{c.file_path} [{c.file_type}]" for c in res.configurations[:20])
                        or "none"
                    )
                )
                sections.append("\n".join([repo_line, counts_line, fw_line, cfg_line]))
                return sections

            if res.section == "modules":
                lines = [
                    f"## Modules (returned={res.returned}, offset={res.offset}, truncated={res.truncated})"
                ]
                if not res.modules:
                    lines.append("No matching modules found.")
                else:
                    for mod in res.modules:
                        role = "test" if mod.is_test_file else "prod"
                        err_note = f", parse_error={mod.parse_error}" if mod.parse_error else ""
                        lines.append(
                            f"- {mod.file_path} ({mod.module_name}, lines={mod.line_count or 0}, {role}{err_note})"
                        )
                sections.append("\n".join(lines))
                return sections

            if res.section == "dependencies":
                fw_text = (
                    ", ".join(f"{fw.name} ({fw.category})" for fw in res.frameworks)
                    or "none detected"
                )
                cfg_text = (
                    ", ".join(f"{c.file_path} [{c.file_type}]" for c in res.configurations)
                    or "none"
                )
                lines = [
                    f"- Frameworks: {fw_text}",
                    f"- Configurations: {cfg_text}",
                    (
                        f"## External Dependencies (returned={res.returned}, offset={res.offset}, "
                        f"total={res.total_available}, truncated={res.truncated})"
                    ),
                ]
                if not res.dependencies:
                    lines.append("No matching external dependencies found.")
                else:
                    for dep in res.dependencies:
                        specs = ", ".join(
                            f"{s.source_file}:{s.specifier or '*'}"
                            for s in dep.specifiers[:_SPECIFIERS_PREVIEW_CAP]
                        )
                        if len(dep.specifiers) > _SPECIFIERS_PREVIEW_CAP:
                            specs += f", ... (+{len(dep.specifiers) - _SPECIFIERS_PREVIEW_CAP} more)"
                        spec_note = f" [{specs}]" if specs else ""
                        lines.append(f"- {dep.normalized_name} ({dep.ecosystem}){spec_note}")
                sections.append("\n".join(lines))
                return sections

            # section == "unresolved_imports"
            lines = [
                f"## Unresolved & Ambiguous Imports (returned={res.returned}, offset={res.offset}, truncated={res.truncated})"
            ]
            if not res.unresolved_imports:
                lines.append("No unresolved or ambiguous imports found.")
            else:
                for rec in res.unresolved_imports:
                    reason = rec.resolution.unresolved_reason or rec.resolution.target_kind
                    cand_note = (
                        f"; candidates={rec.resolution.candidate_target_ids}"
                        if rec.resolution.candidate_target_ids
                        else ""
                    )
                    lines.append(
                        f"- {rec.source_file_path}: {rec.resolution.imported_name} "
                        f"[{rec.resolution.target_kind}: {reason}{cand_note}]"
                    )
            sections.append("\n".join(lines))
            return sections

        def _build_meta(res: RepoArchitectureQueryResult, consumed: int) -> Dict[str, Any]:
            meta: Dict[str, Any] = {
                "snapshot_id": res.snapshot_id,
                "freshness": res.freshness,
                "refreshed": res.refreshed,
                "refreshes_consumed": consumed,
                "section": res.section,
                "returned": res.returned,
                "limit": res.limit,
                "offset": res.offset,
                "truncated": res.truncated,
            }
            if res.total_available is not None:
                meta["total_available"] = res.total_available
            return meta

        return await _execute_knowledge_call(
            self.name,
            context,
            lambda ks, snap_id, allow_refresh: ks.query_repo_architecture(
                context.workspace_path,
                snap_id,
                section=args.section,
                test_only=args.test_only,
                limit=args.limit,
                offset=args.offset,
                task_id=context.task_id,
                refresh_on_stale=allow_refresh,
            ),
            _format_sections,
            _build_meta,
            failure_extra_meta={"section": args.section},
        )


class InspectModuleKnowledgeTool(BaseTool):
    """Inspect a tracked Python module's metadata, defined symbols, imports, and reverse importers."""

    name = "inspect_module_knowledge"
    description = (
        "Inspect a Python module's metadata, defined symbols, outgoing internal/external/unresolved imports, "
        "and reverse importers (blast radius) from the verified knowledge graph."
    )
    category = ToolCategory.KNOWLEDGE
    args_schema = InspectModuleKnowledgeInput
    is_dangerous = False

    async def _run(
        self,
        args: InspectModuleKnowledgeInput,
        context: ToolExecutionContext,
    ) -> ToolResult:
        def _format_sections(res: ModuleKnowledgeQueryResult) -> List[str]:
            mod = res.module
            assert mod is not None
            header_lines = [
                f"# Module: {mod.file_path} ({mod.module_name})",
                f"- Snapshot ID: {res.snapshot_id}",
                f"- Freshness: {res.freshness}",
                f"- Details: language={mod.language}, lines={mod.line_count or 0}, is_test={mod.is_test_file}",
            ]
            if mod.parse_error:
                header_lines.append(f"- Parse Error: {mod.parse_error}")
            doc_preview = _preview_docstring(mod.docstring)
            if doc_preview:
                header_lines.append(f"- Docstring: {doc_preview}")
            sections: List[str] = ["\n".join(header_lines)]

            if args.include_symbols:
                sym_lines = [
                    f"## Defined Symbols (returned={len(res.symbols)}, truncated={res.symbols_truncated})"
                ]
                if not res.symbols:
                    sym_lines.append("No symbols found in module.")
                else:
                    for sym in res.symbols:
                        params = _format_param_preview(sym.parameters)
                        span = (
                            f"@L{sym.start_line}-{sym.end_line}"
                            if sym.end_line
                            else f"@L{sym.start_line}"
                        )
                        sym_lines.append(f"- {sym.kind} {sym.qualified_name}({params}) {span}")
                sections.append("\n".join(sym_lines))

            if args.include_imports:
                imp_lines = [
                    f"## Direct Imports (returned={len(res.direct_imports)}, truncated={res.direct_imports_truncated})"
                ]
                if not res.direct_imports:
                    imp_lines.append("No resolved direct imports.")
                else:
                    for item in res.direct_imports:
                        names_note = (
                            f"; names={', '.join(item.imported_names)}"
                            if item.imported_names
                            else ""
                        )
                        imp_lines.append(
                            f"- -> {item.target_path_or_name} ({item.target_entity_type}{names_note})"
                        )
                if res.unresolved_imports:
                    imp_lines.append(
                        f"## Unresolved/Ambiguous Imports (returned={len(res.unresolved_imports)}, "
                        f"truncated={res.unresolved_imports_truncated})"
                    )
                    for rec in res.unresolved_imports:
                        reason = rec.resolution.unresolved_reason or rec.resolution.target_kind
                        cand_note = (
                            f"; candidates={rec.resolution.candidate_target_ids}"
                            if rec.resolution.candidate_target_ids
                            else ""
                        )
                        imp_lines.append(
                            f"- ? {rec.resolution.imported_name} [{rec.resolution.target_kind}: {reason}{cand_note}]"
                        )
                sections.append("\n".join(imp_lines))

            if args.include_reverse_importers:
                rev_lines = [
                    f"## Reverse Importers (returned={len(res.reverse_importers)}, "
                    f"truncated={res.reverse_importers_truncated})"
                ]
                if not res.reverse_importers:
                    rev_lines.append("No modules import this file.")
                else:
                    for imp_mod in res.reverse_importers:
                        rev_lines.append(f"- <- {imp_mod.file_path} ({imp_mod.module_name})")
                sections.append("\n".join(rev_lines))

            return sections

        def _build_meta(res: ModuleKnowledgeQueryResult, consumed: int) -> Dict[str, Any]:
            return {
                "snapshot_id": res.snapshot_id,
                "freshness": res.freshness,
                "refreshed": res.refreshed,
                "refreshes_consumed": consumed,
                "file_path": res.file_path,
                "symbol_count": len(res.symbols),
                "symbols_truncated": res.symbols_truncated,
                "direct_import_count": len(res.direct_imports),
                "direct_imports_truncated": res.direct_imports_truncated,
                "unresolved_import_count": len(res.unresolved_imports),
                "unresolved_imports_truncated": res.unresolved_imports_truncated,
                "reverse_importer_count": len(res.reverse_importers),
                "reverse_importers_truncated": res.reverse_importers_truncated,
                "limit": res.limit,
            }

        return await _execute_knowledge_call(
            self.name,
            context,
            lambda ks, snap_id, allow_refresh: ks.inspect_module_knowledge(
                context.workspace_path,
                snap_id,
                args.file_path,
                include_symbols=args.include_symbols,
                include_imports=args.include_imports,
                include_reverse_importers=args.include_reverse_importers,
                include_external_imports=args.include_external_imports,
                limit=args.limit,
                task_id=context.task_id,
                refresh_on_stale=allow_refresh,
            ),
            _format_sections,
            _build_meta,
            failure_extra_meta={"file_path": args.file_path},
        )


class FindSymbolsTool(BaseTool):
    """Search repository Python symbols by exact qualified name, prefix, or file path."""

    name = "find_symbols"
    description = (
        "Find Python classes, functions, or methods by exact qualified_name, qualified_name_prefix, "
        "or file_path using the verified knowledge graph."
    )
    category = ToolCategory.KNOWLEDGE
    args_schema = FindSymbolsInput
    is_dangerous = False

    async def _run(
        self,
        args: FindSymbolsInput,
        context: ToolExecutionContext,
    ) -> ToolResult:
        def _format_sections(res: SymbolQueryResult) -> List[str]:
            lines = [
                f"# Symbol Search (returned={res.returned}, offset={res.offset}, truncated={res.truncated})",
                f"- Snapshot ID: {res.snapshot_id}",
                f"- Freshness: {res.freshness}",
            ]
            if not res.symbols:
                lines.append("No matching symbols found.")
            else:
                for sym in res.symbols:
                    params = _format_param_preview(sym.parameters)
                    span = (
                        f"@L{sym.start_line}-{sym.end_line}"
                        if sym.end_line
                        else f"@L{sym.start_line}"
                    )
                    lines.append(
                        f"- {sym.kind} {sym.qualified_name}({params}) | "
                        f"{sym.provenance.source_file}{span}"
                    )
            return ["\n".join(lines)]

        def _build_meta(res: SymbolQueryResult, consumed: int) -> Dict[str, Any]:
            return {
                "snapshot_id": res.snapshot_id,
                "freshness": res.freshness,
                "refreshed": res.refreshed,
                "refreshes_consumed": consumed,
                "returned": res.returned,
                "limit": res.limit,
                "offset": res.offset,
                "truncated": res.truncated,
            }

        return await _execute_knowledge_call(
            self.name,
            context,
            lambda ks, snap_id, allow_refresh: ks.query_symbols(
                context.workspace_path,
                snap_id,
                file_path=args.file_path,
                qualified_name=args.qualified_name,
                qualified_name_prefix=args.qualified_name_prefix,
                limit=args.limit,
                offset=args.offset,
                task_id=context.task_id,
                refresh_on_stale=allow_refresh,
            ),
            _format_sections,
            _build_meta,
        )


class FindRelatedTestsTool(BaseTool):
    """Find test functions/modules linked to a target source file with confidence and evidence."""

    name = "find_related_tests"
    description = (
        "Find tests exercising a target file or its symbols, including confidence levels and "
        "deterministic test-evidence rationales, from the verified knowledge graph."
    )
    category = ToolCategory.KNOWLEDGE
    args_schema = FindRelatedTestsInput
    is_dangerous = False

    async def _run(
        self,
        args: FindRelatedTestsInput,
        context: ToolExecutionContext,
    ) -> ToolResult:
        def _format_sections(res: RelatedTestsQueryResult) -> List[str]:
            lines = [
                f"# Related Tests for {res.file_path} (min_confidence={res.min_confidence}, "
                f"returned={res.returned}, truncated={res.truncated})",
                f"- Snapshot ID: {res.snapshot_id}",
                f"- Freshness: {res.freshness}",
            ]
            if not res.matches:
                lines.append("No matching related tests found.")
            else:
                for match in res.matches:
                    target_label = match.target_qualified_name or match.target_file_path
                    evidence_summary = "; ".join(
                        f"{ev.evidence_type}:{ev.rule}"
                        for ev in match.evidence_records[:_EVIDENCE_PREVIEW_CAP]
                    )
                    if len(match.evidence_records) > _EVIDENCE_PREVIEW_CAP:
                        evidence_summary += (
                            f"; ... (+{len(match.evidence_records) - _EVIDENCE_PREVIEW_CAP} more)"
                        )
                    lines.append(
                        f"- {match.test_file_path} :: {match.test_symbol.qualified_name}@L{match.test_symbol.start_line} "
                        f"-> {match.target_entity_type}:{target_label} "
                        f"[confidence={match.confidence}; evidence={evidence_summary}]"
                    )
            return ["\n".join(lines)]

        def _build_meta(res: RelatedTestsQueryResult, consumed: int) -> Dict[str, Any]:
            return {
                "snapshot_id": res.snapshot_id,
                "freshness": res.freshness,
                "refreshed": res.refreshed,
                "refreshes_consumed": consumed,
                "file_path": res.file_path,
                "min_confidence": res.min_confidence,
                "returned": res.returned,
                "limit": res.limit,
                "truncated": res.truncated,
            }

        return await _execute_knowledge_call(
            self.name,
            context,
            lambda ks, snap_id, allow_refresh: ks.query_related_tests(
                context.workspace_path,
                snap_id,
                args.file_path,
                min_confidence=args.min_confidence,
                limit=args.limit,
                task_id=context.task_id,
                refresh_on_stale=allow_refresh,
            ),
            _format_sections,
            _build_meta,
            failure_extra_meta={"file_path": args.file_path},
        )


__all__ = [
    "FindRelatedTestsInput",
    "FindRelatedTestsTool",
    "FindSymbolsInput",
    "FindSymbolsTool",
    "GetRepoArchitectureInput",
    "GetRepoArchitectureTool",
    "InspectModuleKnowledgeInput",
    "InspectModuleKnowledgeTool",
]
