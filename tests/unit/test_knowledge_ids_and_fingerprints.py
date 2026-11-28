"""Unit tests for M2B.2a deterministic IDs, Git metadata, fingerprints, and directory hierarchy."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

from app.knowledge.fingerprints import (
    GitMetadata,
    SnapshotConsistencyError,
    build_directory_hierarchy,
    build_repository_entity,
    compute_content_fingerprint,
    compute_file_fingerprints,
    extract_git_metadata,
)
from app.knowledge.ids import (
    encode_id_path,
    make_configuration_id,
    make_dependency_id,
    make_directory_id,
    make_edge_id,
    make_framework_id,
    make_import_observation_id,
    make_import_resolution_id,
    make_module_id,
    make_repository_id,
    make_snapshot_id,
    make_symbol_id,
    normalize_remote_slug,
    sanitize_remote_url,
)
from app.knowledge.schema import FileFingerprint
from app.repository_scanner.models import DiscoveredFile, ScanConfig
from app.repository_scanner.scanner import RepositoryScanner


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> str:
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial")
    return _git(repo, "rev-parse", "HEAD")


def test_remote_url_normalization_and_local_repo_id_fallback(tmp_path: Path):
    """Verify SSH/HTTPS remote normalization, credential stripping, and local fallback."""
    ssh_id = make_repository_id(tmp_path, "git@github.com:Example-Org/Calc-Service.git")
    https_id = make_repository_id(tmp_path, "https://token:secret@github.com/example-org/calc-service/")
    ssh_scheme_id = make_repository_id(tmp_path, "ssh://git@github.com/Example-Org/Calc-Service.git")

    assert ssh_id == "repo:git:github.com/example-org/calc-service"
    assert https_id == ssh_id
    assert ssh_scheme_id == ssh_id

    # Remote URL sanitization: username+password, username-only, no credentials, SSH, invalid port
    assert (
        sanitize_remote_url("https://user:secret@github.com/org/repo.git")
        == "https://github.com/org/repo.git"
    )
    assert (
        sanitize_remote_url("https://x-access-token@github.com/org/repo.git")
        == "https://github.com/org/repo.git"
    )
    assert (
        sanitize_remote_url("ssh://git@github.com:2222/org/repo.git")
        == "ssh://github.com:2222/org/repo.git"
    )
    assert (
        sanitize_remote_url("https://github.com:8443/org/repo.git")
        == "https://github.com:8443/org/repo.git"
    )
    assert (
        sanitize_remote_url("git@github.com:Example-Org/Calc-Service.git")
        == "git@github.com:Example-Org/Calc-Service.git"
    )
    invalid_port_sanitized = sanitize_remote_url("https://user:secret@github.com:notaport/org/repo.git")
    assert invalid_port_sanitized == "https://github.com:notaport/org/repo.git"
    assert "secret" not in (invalid_port_sanitized or "")
    assert "user" not in (invalid_port_sanitized or "")
    assert normalize_remote_slug("https://user:secret@github.com:notaport/org/repo.git") is None

    assert normalize_remote_slug("file:///tmp/local/repo") is None
    local_id = make_repository_id(tmp_path, "file:///tmp/local/repo")
    expected_digest = hashlib.sha256(str(tmp_path.resolve()).encode("utf-8")).hexdigest()[:12]
    assert local_id == f"repo:local:{expected_digest}"
    assert make_repository_id(tmp_path, None) == local_id
    assert make_repository_id(tmp_path, "https://user:secret@github.com:notaport/org/repo.git") == local_id


def test_path_escaping_and_all_deterministic_ids(tmp_path: Path):
    """Verify safe path escaping and all M2A.11 entity/edge/snapshot ID formats."""
    encoded = encode_id_path("app/my file#1:v2%.py")
    assert encoded == "app/my%20file%231%3Av2%25.py"
    assert "/" in encoded

    repo_id = "repo:git:github.com/example/calc"
    dir_id = make_directory_id(repo_id, "app/sub dir")
    mod_id = make_module_id(repo_id, "app/calc#1.py")
    sym1 = make_symbol_id(repo_id, "app/calc#1.py", "Calculator.add")
    sym2 = make_symbol_id(repo_id, "app/calc#1.py", "Calculator.add", occurrence_index=2)
    cfg_id = make_configuration_id(repo_id, "pyproject.toml")
    dep_id = make_dependency_id(repo_id, "python", "pydantic")
    fw_id = make_framework_id(repo_id, "fastapi")
    imp_id = make_import_observation_id(mod_id, line_number=3, ordinal=1)
    res_id = make_import_resolution_id(imp_id, binding_ordinal=0)

    assert dir_id == f"dir:{repo_id}:app/sub%20dir"
    assert mod_id == f"mod:{repo_id}:app/calc%231.py"
    assert sym1 == f"sym:{repo_id}:app/calc%231.py#Calculator.add"
    assert sym2 == f"sym:{repo_id}:app/calc%231.py#Calculator.add@2"
    assert cfg_id == f"cfg:{repo_id}:pyproject.toml"
    assert dep_id == f"dep:{repo_id}:python:pydantic"
    assert fw_id == f"fw:{repo_id}:fastapi"
    assert imp_id == f"imp:{mod_id}:L3:1"
    assert res_id == f"res:{imp_id}:0"

    assert make_edge_id("CONTAINS", repo_id, dir_id) == f"edge:CONTAINS:{repo_id}->{dir_id}"
    assert (
        make_edge_id("IMPORTS", mod_id, dep_id, observation_id=imp_id)
        == f"edge:IMPORTS:{mod_id}->{dep_id}#{imp_id}"
    )
    with pytest.raises(ValueError):
        make_edge_id("IMPORTS", mod_id, dep_id)

    snap_id = make_snapshot_id(repo_id, "dirty", "a" * 64, "1.0.0", "0.1.0")
    assert snap_id == f"snap:{repo_id}:dirty:{'a' * 64}:1.0.0:0.1.0"


def test_git_metadata_clean_dirty_and_default_branch(tmp_path: Path):
    """Verify clean/dirty detection, remote URL, and strict default_branch handling."""
    sha = _init_git_repo(tmp_path)
    _git(tmp_path, "remote", "add", "origin", "https://github.com/example/demo.git")

    # Without refs/remotes/origin/HEAD, default_branch must stay None (never checked-out branch)
    meta_no_default = extract_git_metadata(tmp_path)
    assert meta_no_default.is_git_repo is True
    assert meta_no_default.commit_sha == sha
    assert meta_no_default.commit_or_dirty == sha
    assert meta_no_default.is_dirty is False
    assert meta_no_default.remote_url == "https://github.com/example/demo.git"
    assert meta_no_default.default_branch is None

    # Configure refs/remotes/origin/HEAD -> refs/remotes/origin/main
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", sha)
    _git(tmp_path, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    meta_clean = extract_git_metadata(tmp_path)
    assert meta_clean.default_branch == "main"
    assert meta_clean.commit_or_dirty == sha

    # Dirty working tree
    (tmp_path / "dirty.txt").write_text("untracked\n", encoding="utf-8")
    meta_dirty = extract_git_metadata(tmp_path)
    assert meta_dirty.is_dirty is True
    assert meta_dirty.commit_sha == sha
    assert meta_dirty.commit_or_dirty == "dirty"


def test_git_metadata_non_git_and_missing_git_executable(tmp_path: Path, monkeypatch):
    """Verify non-Git directory and missing git executable return nogit safely."""
    meta = extract_git_metadata(tmp_path)
    assert meta == GitMetadata(
        is_git_repo=False,
        remote_url=None,
        default_branch=None,
        commit_sha=None,
        commit_or_dirty="nogit",
        is_dirty=None,
    )

    def _raise_not_found(*args, **kwargs):
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(subprocess, "run", _raise_not_found)
    meta_missing = extract_git_metadata(tmp_path)
    assert meta_missing.is_git_repo is False
    assert meta_missing.commit_or_dirty == "nogit"
    assert meta_missing.commit_sha is None


def test_file_fingerprints_all_statuses_and_no_empty_hash_for_unreadable(tmp_path: Path):
    """Verify hashed, skipped_binary, skipped_oversized, and unreadable statuses."""
    (tmp_path / "ok.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "img.bin").write_bytes(b"\x00\x01\x02\x03")
    (tmp_path / "big.txt").write_text("x" * 200, encoding="utf-8")
    unreadable = tmp_path / "secret.txt"
    unreadable.write_text("secret", encoding="utf-8")
    os.chmod(unreadable, 0o000)

    try:
        cfg = ScanConfig(max_file_size_bytes=50)
        scan = RepositoryScanner(cfg).scan(tmp_path)
        fps = compute_file_fingerprints(
            tmp_path,
            scan.files,
            cfg,
            file_identities=scan.file_identities,
        )
        by_path = {fp.file_path: fp for fp in fps}

        assert by_path["ok.py"].content_status == "hashed"
        assert by_path["ok.py"].file_sha256 == hashlib.sha256(b"print('hi')\n").hexdigest()

        assert by_path["img.bin"].content_status == "skipped_binary"
        assert by_path["img.bin"].file_sha256 is None

        assert by_path["big.txt"].content_status == "skipped_oversized"
        assert by_path["big.txt"].file_sha256 is None

        if os.geteuid() != 0:
            assert by_path["secret.txt"].content_status == "unreadable"
            assert by_path["secret.txt"].file_sha256 is None
    finally:
        os.chmod(unreadable, 0o644)

    empty_sha = hashlib.sha256(b"").hexdigest()
    for fp in fps:
        if fp.content_status != "hashed":
            assert fp.file_sha256 is None
            assert fp.file_sha256 != empty_sha


def test_file_fingerprints_symlink_escape_and_mutation_rejected(tmp_path: Path):
    """Verify symlink escape and file mutation between scan and hashing raise SnapshotConsistencyError."""
    outside = tmp_path.parent / "outside_secret.txt"
    outside.write_text("outside", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")

    cfg = ScanConfig(max_file_size_bytes=50)
    scan = RepositoryScanner(cfg).scan(repo)

    # Omitting required file_identities raises TypeError; None raises SnapshotConsistencyError
    with pytest.raises(TypeError):
        compute_file_fingerprints(repo, scan.files, cfg)  # type: ignore[call-arg]
    with pytest.raises(SnapshotConsistencyError, match="file_identities mapping is required"):
        compute_file_fingerprints(repo, scan.files, cfg, file_identities=None)  # type: ignore[arg-type]

    # Mutate size between scan and hashing
    (repo / "a.py").write_text("x = 123456\n", encoding="utf-8")
    with pytest.raises(SnapshotConsistencyError, match="changed filesystem metadata|changed size"):
        compute_file_fingerprints(repo, scan.files, cfg, file_identities=scan.file_identities)

    # Replace file with symlink escaping repo_root
    (repo / "a.py").unlink()
    (repo / "a.py").symlink_to(outside)
    with pytest.raises(SnapshotConsistencyError, match="Unsafe path"):
        compute_file_fingerprints(repo, scan.files, cfg, file_identities=scan.file_identities)


def test_content_fingerprint_determinism_and_sensitivity():
    """Verify content_fingerprint is deterministic and sensitive to all changes."""
    base = [
        FileFingerprint(
            file_path="a.py",
            size_bytes=10,
            content_status="hashed",
            file_sha256="1" * 64,
        ),
        FileFingerprint(
            file_path="b.bin",
            size_bytes=20,
            content_status="skipped_binary",
            file_sha256=None,
        ),
    ]
    digest_base = compute_content_fingerprint(base)
    digest_reversed = compute_content_fingerprint(list(reversed(base)))
    assert digest_base == digest_reversed
    assert len(digest_base) == 64

    # Addition
    assert compute_content_fingerprint(
        [*base, FileFingerprint(file_path="c.py", size_bytes=5, content_status="hashed", file_sha256="2" * 64)]
    ) != digest_base
    # Removal
    assert compute_content_fingerprint([base[0]]) != digest_base
    # Content change
    assert compute_content_fingerprint(
        [
            FileFingerprint(file_path="a.py", size_bytes=10, content_status="hashed", file_sha256="9" * 64),
            base[1],
        ]
    ) != digest_base
    # Status change on skipped file
    assert compute_content_fingerprint(
        [
            base[0],
            FileFingerprint(file_path="b.bin", size_bytes=20, content_status="unreadable", file_sha256=None),
        ]
    ) != digest_base


def test_repository_and_directory_hierarchy_determinism(tmp_path: Path):
    """Verify RepositoryEntity, DirectoryEntity hierarchy, CONTAINS edges, and determinism."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (tmp_path / "app" / "api").mkdir(parents=True)
    (tmp_path / "app" / "api" / "routes.py").write_text("def f(): pass\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_routes.py").write_text("def test_f(): pass\n", encoding="utf-8")

    scan1 = RepositoryScanner().scan(tmp_path)
    scan2 = RepositoryScanner().scan(tmp_path)

    git1 = extract_git_metadata(tmp_path)
    git2 = extract_git_metadata(tmp_path)

    repo1 = build_repository_entity(tmp_path, scan1, git1)
    repo2 = build_repository_entity(tmp_path, scan2, git2)
    assert repo1.model_dump_json() == repo2.model_dump_json()

    dirs1, edges1 = build_directory_hierarchy(repo1, scan1.files, commit_sha=git1.commit_sha)
    dirs2, edges2 = build_directory_hierarchy(repo2, scan2.files, commit_sha=git2.commit_sha)

    assert [d.model_dump_json() for d in dirs1] == [d.model_dump_json() for d in dirs2]
    assert [e.model_dump_json() for e in edges1] == [e.model_dump_json() for e in edges2]

    # No empty-path DirectoryEntity
    assert all(d.path != "" for d in dirs1)
    assert [d.path for d in dirs1] == ["app", "app/api", "tests"]

    by_path = {d.path: d for d in dirs1}
    assert by_path["app"].parent_dir_id is None
    assert by_path["tests"].parent_dir_id is None
    assert by_path["app/api"].parent_dir_id == by_path["app"].id

    # Root-level dirs contained by RepositoryEntity; nested dir contained by parent DirectoryEntity
    edge_pairs = {(e.source_id, e.target_id, e.relation_type) for e in edges1}
    assert (repo1.id, by_path["app"].id, "CONTAINS") in edge_pairs
    assert (repo1.id, by_path["tests"].id, "CONTAINS") in edge_pairs
    assert (by_path["app"].id, by_path["app/api"].id, "CONTAINS") in edge_pairs

    # M2B.2a boundary: no ConfigurationEntity or config CONTAINS edges emitted
    assert all(e.target_id.startswith("dir:") for e in edges1)


def test_file_fingerprints_same_size_mutation_replacement_and_in_read_change(tmp_path: Path, monkeypatch):
    """Verify same-size mutation, identical-size file replacement, and mid-read change are rejected."""
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    cfg = ScanConfig(max_file_size_bytes=500)
    scan = RepositoryScanner(cfg).scan(repo)
    assert "a.py" in scan.file_identities
    assert scan.file_identities["a.py"].st_ctime_ns == target.stat().st_ctime_ns
    # Internal file_identities must not leak into RepositoryScanResult serialization
    assert "file_identities" not in scan.model_dump()

    # 1. Normal unchanged file fingerprinting with file_identities succeeds
    fps = compute_file_fingerprints(repo, scan.files, cfg, file_identities=scan.file_identities)
    assert len(fps) == 1
    assert fps[0].content_status == "hashed"
    assert fps[0].file_sha256 == hashlib.sha256(b"x = 1\n").hexdigest()

    # 2. Same-size content modification with restored mtime is detected via ctime_ns
    orig_stat = target.stat()
    target.write_text("x = 2\n", encoding="utf-8")
    os.utime(target, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    if target.stat().st_ctime_ns != scan.file_identities["a.py"].st_ctime_ns:
        with pytest.raises(SnapshotConsistencyError, match="changed filesystem metadata"):
            compute_file_fingerprints(repo, scan.files, cfg, file_identities=scan.file_identities)

    # 2b. Same-size content modification with updated mtime is also detected
    os.utime(target, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns + 1_000_000))
    with pytest.raises(SnapshotConsistencyError, match="changed filesystem metadata"):
        compute_file_fingerprints(repo, scan.files, cfg, file_identities=scan.file_identities)

    # 3. File replacement with another file of identical size (different inode)
    scan2 = RepositoryScanner(cfg).scan(repo)
    replacement = tmp_path / "replacement.py"
    replacement.write_text("x = 3\n", encoding="utf-8")
    os.replace(replacement, target)
    os.utime(target, ns=(scan2.file_identities["a.py"].st_mtime_ns, scan2.file_identities["a.py"].st_mtime_ns))
    with pytest.raises(SnapshotConsistencyError, match="changed filesystem metadata"):
        compute_file_fingerprints(repo, scan2.files, cfg, file_identities=scan2.file_identities)

    # 4. File mutation during the fingerprint read itself (st_before != st_after)
    scan3 = RepositoryScanner(cfg).scan(repo)
    real_stat = target.stat()
    mutated_stat = os.stat_result(
        (
            real_stat.st_mode,
            real_stat.st_ino,
            real_stat.st_dev,
            real_stat.st_nlink,
            real_stat.st_uid,
            real_stat.st_gid,
            real_stat.st_size,
            real_stat.st_atime,
            real_stat.st_mtime + 1,
            real_stat.st_ctime,
        )
    )
    import app.knowledge.fingerprints as fp_mod

    monkeypatch.setattr(
        fp_mod,
        "safe_read_bytes_with_stat",
        lambda **kwargs: (b"x = 3\n", real_stat, mutated_stat),
    )
    with pytest.raises(SnapshotConsistencyError, match="modified during fingerprinting read"):
        compute_file_fingerprints(repo, scan3.files, cfg, file_identities=scan3.file_identities)

    # 4b. ctime-only mutation during the fingerprint read itself
    mutated_ctime_stat = os.stat_result(
        (
            real_stat.st_mode,
            real_stat.st_ino,
            real_stat.st_dev,
            real_stat.st_nlink,
            real_stat.st_uid,
            real_stat.st_gid,
            real_stat.st_size,
            real_stat.st_atime,
            real_stat.st_mtime,
            real_stat.st_ctime + 1,
        )
    )
    monkeypatch.setattr(
        fp_mod,
        "safe_read_bytes_with_stat",
        lambda **kwargs: (b"x = 3\n", real_stat, mutated_ctime_stat),
    )
    with pytest.raises(SnapshotConsistencyError, match="modified during fingerprinting read"):
        compute_file_fingerprints(repo, scan3.files, cfg, file_identities=scan3.file_identities)


def test_discovery_mutation_and_skipped_file_identity_validation(tmp_path: Path, monkeypatch):
    """Verify discovery-read mutation, skipped-file identity validation, and missing-identity handling."""
    import app.repository_scanner.file_discovery as fd_mod

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "img.bin").write_bytes(b"\x00\x01\x02\x03")
    (repo / "big.txt").write_text("a" * 120, encoding="utf-8")
    locked = repo / "locked.txt"
    locked.write_text("secret", encoding="utf-8")
    os.chmod(locked, 0o000)

    try:
        cfg = ScanConfig(max_file_size_bytes=50)
        scan = RepositoryScanner(cfg).scan(repo)
        assert "ok.py" in scan.file_identities
        assert "img.bin" in scan.file_identities
        assert "big.txt" in scan.file_identities
        if os.geteuid() != 0:
            assert "locked.txt" not in scan.file_identities

        # 1. Unchanged files of every supported status pass with file_identities
        fps = compute_file_fingerprints(repo, scan.files, cfg, file_identities=scan.file_identities)
        by_path = {fp.file_path: fp for fp in fps}
        assert by_path["ok.py"].content_status == "hashed"
        assert by_path["img.bin"].content_status == "skipped_binary"
        assert by_path["big.txt"].content_status == "skipped_oversized"
        if os.geteuid() != 0:
            assert by_path["locked.txt"].content_status == "unreadable"

        # 2. Missing identity entry when a mapping is supplied raises SnapshotConsistencyError
        partial_identities = {k: v for k, v in scan.file_identities.items() if k != "img.bin"}
        with pytest.raises(SnapshotConsistencyError, match="Missing scan identity"):
            compute_file_fingerprints(repo, scan.files, cfg, file_identities=partial_identities)

        # 3. Same-size replacement of a binary file after scanning
        bin_rep = tmp_path / "img_rep.bin"
        bin_rep.write_bytes(b"\x00\x09\x08\x07")
        os.replace(bin_rep, repo / "img.bin")
        with pytest.raises(SnapshotConsistencyError, match="changed filesystem metadata"):
            compute_file_fingerprints(repo, scan.files, cfg, file_identities=scan.file_identities)

        # Restore clean scan, then test same-size replacement of an oversized file
        scan2 = RepositoryScanner(cfg).scan(repo)
        big_rep = tmp_path / "big_rep.txt"
        big_rep.write_text("b" * 120, encoding="utf-8")
        os.replace(big_rep, repo / "big.txt")
        with pytest.raises(SnapshotConsistencyError, match="changed filesystem metadata"):
            compute_file_fingerprints(repo, scan2.files, cfg, file_identities=scan2.file_identities)

        # 4. Mutation during discovery read (st_before != st_after inside _inspect_discovered_file)
        disc_repo = tmp_path / "disc_mut"
        disc_repo.mkdir()
        (disc_repo / "mutated.py").write_text("x = 1\n", encoding="utf-8")
        real_fstat = os.fstat
        fstat_calls = {"count": 0}

        def _mutating_fstat(fd_arg: int) -> os.stat_result:
            st = real_fstat(fd_arg)
            fstat_calls["count"] += 1
            if fstat_calls["count"] == 2:
                return os.stat_result(
                    (
                        st.st_mode,
                        st.st_ino,
                        st.st_dev,
                        st.st_nlink,
                        st.st_uid,
                        st.st_gid,
                        st.st_size,
                        st.st_atime,
                        st.st_mtime + 1,
                        st.st_ctime,
                    )
                )
            return st

        monkeypatch.setattr(fd_mod.os, "fstat", _mutating_fstat)
        identities: dict = {}
        discovered, warnings = fd_mod.discover_files(disc_repo, cfg, out_identities=identities)
        assert len(discovered) == 1
        assert discovered[0].path == "mutated.py"
        assert discovered[0].skipped_reason == "unreadable"
        assert "mutated.py" not in identities
        assert any(w.file_path == "mutated.py" for w in warnings)
    finally:
        os.chmod(locked, 0o644)
