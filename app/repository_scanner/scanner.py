"""Main deterministic repository scanner orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from app.repository_scanner.config_analyzer import analyze_configs, detect_frameworks
from app.repository_scanner.file_discovery import discover_files
from app.repository_scanner.models import (
    LanguageStat,
    PythonModuleInfo,
    RepositoryRootMetadata,
    RepositoryScanResult,
    ScanConfig,
    ScanFileIdentity,
    ScanWarning,
)
from app.repository_scanner.python_parser import parse_python_file


class RepositoryScanner:
    """Standalone, deterministic, zero-LLM repository structural scanner."""

    def __init__(self, config: Optional[ScanConfig] = None):
        self.config = config or ScanConfig()

    def scan(self, repo_path: str | Path) -> RepositoryScanResult:
        """Scan a local repository directory and return structured metadata."""
        root = Path(repo_path)
        if not root.exists():
            raise FileNotFoundError(f"Repository path does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Repository path is not a directory: {root}")

        resolved_root = root.resolve()

        # 1. File discovery
        file_identities: Dict[str, ScanFileIdentity] = {}
        discovered_files, discovery_warnings = discover_files(
            resolved_root,
            self.config,
            out_identities=file_identities,
        )

        # 2. Language statistics
        lang_counts: Dict[str, int] = {}
        lang_bytes: Dict[str, int] = {}
        total_bytes = 0
        skipped_count = 0

        for df in discovered_files:
            total_bytes += df.size_bytes
            if df.skipped_reason is not None:
                skipped_count += 1
            if df.language:
                lang_counts[df.language] = lang_counts.get(df.language, 0) + 1
                lang_bytes[df.language] = lang_bytes.get(df.language, 0) + df.size_bytes

        language_stats = [
            LanguageStat(
                language=lang,
                file_count=lang_counts[lang],
                total_bytes=lang_bytes[lang],
            )
            for lang in sorted(lang_counts.keys(), key=lambda k: (-lang_counts[k], k))
        ]

        # 3. Python AST analysis
        python_modules: List[PythonModuleInfo] = []
        parser_warnings: List[ScanWarning] = []
        for df in discovered_files:
            if df.extension == ".py" and df.skipped_reason is None:
                mod_info, mod_warnings = parse_python_file(
                    resolved_root,
                    df.path,
                    max_bytes=self.config.max_file_size_bytes,
                    follow_symlinks=self.config.follow_symlinks,
                )
                python_modules.append(mod_info)
                parser_warnings.extend(mod_warnings)

        python_modules.sort(key=lambda m: m.file_path)

        # 4. Configuration & dependency analysis
        config_files, dependencies, config_warnings = analyze_configs(
            resolved_root,
            discovered_files,
            max_bytes=self.config.max_file_size_bytes,
            follow_symlinks=self.config.follow_symlinks,
        )

        # 5. Framework detection
        frameworks = detect_frameworks(dependencies, python_modules)

        # 6. Test file inventory
        test_files = sorted(df.path for df in discovered_files if df.is_test_file)

        all_warnings = [*discovery_warnings, *parser_warnings, *config_warnings]

        return RepositoryScanResult(
            root=RepositoryRootMetadata(
                root_path=str(resolved_root),
                repo_name=resolved_root.name,
                total_files_discovered=len(discovered_files),
                total_bytes=total_bytes,
                skipped_files_count=skipped_count,
            ),
            files=discovered_files,
            language_stats=language_stats,
            frameworks=frameworks,
            python_modules=python_modules,
            dependencies=dependencies,
            config_files=config_files,
            test_files=test_files,
            warnings=all_warnings,
            file_identities=file_identities,
        )
