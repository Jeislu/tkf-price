"""升级保护与恢复契约；所有下载、依赖安装和运行时自检均使用隔离替身。"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

import tkf_price.updater as updater

OLD_SHA = "1" * 40
NEW_SHA = "2" * 40


def _source_install(root: Path, *, published: bool = True) -> dict[str, bytes]:
    files = {
        "src/tkf_price/main.py": b"# previous program\n",
        "src/tkf_price/obsolete.py": b"# retired program\n",
        "pyproject.toml": b'[project]\nname = "tkf-price"\n',
        "config.default.yaml": b"default: old\n",
    }
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    (root / ".source_manifest.json").write_text(
        json.dumps({"schema_version": 1, "commit": OLD_SHA, "published": published,
                    "files": {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}}),
        encoding="utf-8",
    )
    (root / "data").mkdir()
    (root / "data/.installed_commit").write_text(OLD_SHA, encoding="utf-8")
    (root / "data/prices.db").write_bytes(b"user database")
    (root / "config.yaml").write_bytes(b"user configuration")
    return _files(root)


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _archive(*, changed_dependencies: bool = False) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("package/src/tkf_price/main.py", "# next program\n")
        archive.writestr("package/src/tkf_price/added.py", "# added program\n")
        archive.writestr("package/config.default.yaml", "default: new\n")
        project = '[project]\nname = "tkf-price"\n'
        if changed_dependencies:
            project += 'dependencies = ["new-dependency"]\n'
        archive.writestr("package/pyproject.toml", project)
    return stream.getvalue()


@pytest.mark.parametrize("failure", ["dirty", "status_error", "git_missing", "git_timeout", "diverged", "wrong_branch"])
def test_git_failure_never_falls_back_to_zip(tmp_path: Path, monkeypatch, failure: str) -> None:
    before = _source_install(tmp_path)
    (tmp_path / ".git").mkdir()

    def git(command, **kwargs):
        if failure == "git_missing":
            raise FileNotFoundError("git unavailable")
        if failure == "git_timeout":
            raise subprocess.TimeoutExpired(command, 5)
        if "status" in command:
            return subprocess.CompletedProcess(command, int(failure == "status_error"),
                                               " M src/tkf_price/main.py\n" if failure == "dirty" else "", "")
        if "symbolic-ref" in command:
            return subprocess.CompletedProcess(command, 0, "feature\n" if failure == "wrong_branch" else "main\n", "")
        if "pull" in command:
            return subprocess.CompletedProcess(command, 1, "", "cannot fast-forward")
        return subprocess.CompletedProcess(command, 0, OLD_SHA + "\n", "")

    monkeypatch.setattr(updater.subprocess, "run", git)
    monkeypatch.setattr(updater, "_download_archive_zip", lambda **kw: pytest.fail("Git failure downloaded ZIP"))
    with pytest.raises(RuntimeError):
        updater.apply_hot_update(tmp_path, target_sha=NEW_SHA)
    assert _files(tmp_path) == before


@pytest.mark.parametrize("failure", ["dependencies", "self_check"])
def test_git_validation_failure_restores_previous_head_and_marker(tmp_path: Path, monkeypatch, failure: str) -> None:
    before = _source_install(tmp_path)
    (tmp_path / ".git").mkdir()
    current_sha = OLD_SHA

    def git(command, **kwargs):
        nonlocal current_sha
        output = ""
        if "rev-parse" in command:
            output = current_sha + "\n"
        elif "symbolic-ref" in command:
            output = "main\n"
        elif "pull" in command:
            current_sha = NEW_SHA
            (tmp_path / "src/tkf_price/main.py").write_bytes(b"# updated through Git\n")
            (tmp_path / "pyproject.toml").write_bytes(b"new dependency declaration")
        elif "reset" in command:
            assert command[-2:] == ["--keep", OLD_SHA]
            current_sha = OLD_SHA
            for name in ("src/tkf_price/main.py", "pyproject.toml"):
                (tmp_path / name).write_bytes(before[name])
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(updater.subprocess, "run", git)
    monkeypatch.setattr(updater, "_refresh_editable_deps", lambda root: failure != "dependencies")
    monkeypatch.setattr(updater, "_run_source_self_check", lambda root: failure != "self_check")
    monkeypatch.setattr(updater, "_download_archive_zip", lambda **kw: pytest.fail("Git validation downloaded ZIP"))
    result = updater.apply_hot_update(tmp_path, target_sha=NEW_SHA)
    assert not result.updated and "恢复" in result.message
    after = _files(tmp_path)
    assert ".source_dependency_repair.json" in after and "--verify-recovery" in result.message
    del after[".source_dependency_repair.json"]
    assert current_sha == OLD_SHA and after == before


@pytest.mark.parametrize("change", ["unknown", "unpublished", "modified", "added", "removed", "incomplete", "symlink"])
def test_untrusted_or_modified_source_distribution_is_preserved(tmp_path: Path, monkeypatch, change: str) -> None:
    _source_install(tmp_path, published=change != "unpublished")
    if change == "unknown":
        (tmp_path / ".source_manifest.json").unlink()
    elif change == "modified":
        (tmp_path / "src/tkf_price/main.py").write_text("# my changes\n", encoding="utf-8")
    elif change == "added":
        (tmp_path / "src/tkf_price/local.py").write_text("# my module\n", encoding="utf-8")
    elif change == "removed":
        (tmp_path / "src/tkf_price/obsolete.py").unlink()
    elif change == "incomplete":
        manifest = json.loads((tmp_path / ".source_manifest.json").read_text(encoding="utf-8"))
        manifest["files"].pop("src/tkf_price/main.py")
        (tmp_path / ".source_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    elif change == "symlink":
        original = tmp_path / "src/tkf_price/main.py"
        original.rename(tmp_path / "private.py")
        original.symlink_to(tmp_path / "private.py")
    before = _files(tmp_path)
    monkeypatch.setattr(updater, "_download_archive_zip", lambda **kw: pytest.fail("unsafe source downloaded ZIP"))
    with pytest.raises(RuntimeError):
        updater.apply_hot_update(tmp_path, target_sha=NEW_SHA)
    assert _files(tmp_path) == before


def test_clean_published_source_updates_and_records_exact_new_baseline(tmp_path: Path, monkeypatch) -> None:
    _source_install(tmp_path)
    captured = []
    monkeypatch.setattr(updater, "_download_archive_zip", lambda **kw: captured.append(kw) or _archive())
    monkeypatch.setattr(updater, "_run_source_self_check", lambda root: True)
    result = updater.apply_hot_update(tmp_path, target_sha=NEW_SHA)
    assert result.updated and result.new_sha == NEW_SHA
    assert captured[0]["branch"] == NEW_SHA  # 固定已检查的提交，避免查询与下载之间分支变化。
    assert (tmp_path / "src/tkf_price/main.py").read_bytes() == b"# next program\n"
    assert not (tmp_path / "src/tkf_price/obsolete.py").exists()
    assert (tmp_path / "src/tkf_price/added.py").is_file()
    assert (tmp_path / "data/.installed_commit").read_text(encoding="utf-8") == NEW_SHA
    manifest = json.loads((tmp_path / ".source_manifest.json").read_text(encoding="utf-8"))
    assert manifest["commit"] == NEW_SHA and manifest["published"] is True
    assert manifest["files"]["src/tkf_price/main.py"] == hashlib.sha256(b"# next program\n").hexdigest()
    assert (tmp_path / "data/prices.db").read_bytes() == b"user database"
    assert (tmp_path / "config.yaml").read_bytes() == b"user configuration"


@pytest.mark.parametrize("failure", ["dependencies", "self_check", "copy"])
def test_source_failure_restores_all_managed_files_and_original_markers(tmp_path: Path, monkeypatch, failure: str) -> None:
    before = _source_install(tmp_path)
    monkeypatch.setattr(updater, "_download_archive_zip", lambda **kw: _archive(changed_dependencies=True))
    monkeypatch.setattr(updater, "_refresh_editable_deps", lambda root: failure != "dependencies")
    monkeypatch.setattr(updater, "_run_source_self_check", lambda root: failure != "self_check")
    if failure == "copy":
        copy_file = updater._copy_file_retry

        def fail_after_first_file(source, destination, **kw):
            if source.name == "main.py":
                raise PermissionError("locked file")
            return copy_file(source, destination, **kw)

        monkeypatch.setattr(updater, "_copy_file_retry", fail_after_first_file)
    result = updater.apply_hot_update(tmp_path, target_sha=NEW_SHA)
    assert not result.updated and "恢复" in result.message
    after = _files(tmp_path)
    if failure != "copy":
        assert ".source_dependency_repair.json" in after and "--verify-recovery" in result.message
        del after[".source_dependency_repair.json"]
    assert after == before


@pytest.mark.parametrize("phase", ["dependencies", "self_check"])
def test_source_subprocess_timeout_restores_previous_files_and_markers(tmp_path: Path, monkeypatch, phase: str) -> None:
    before = _source_install(tmp_path)
    monkeypatch.setattr(updater, "_download_archive_zip", lambda **kw: _archive(changed_dependencies=True))
    monkeypatch.setattr(updater.shutil, "which", lambda name: "/tools/uv")

    def run(command, **kwargs):
        is_self_check = "--self-check" in command
        if is_self_check == (phase == "self_check"):
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(updater.subprocess, "run", run)
    result = updater.apply_hot_update(tmp_path, target_sha=NEW_SHA)
    assert not result.updated and "恢复" in result.message
    assert ("依赖安装失败" if phase == "dependencies" else "自检失败") in result.message
    after = _files(tmp_path)
    assert ".source_dependency_repair.json" in after and "--verify-recovery" in result.message
    del after[".source_dependency_repair.json"]
    assert after == before


def test_manifest_creation_defaults_to_unpublished(tmp_path: Path) -> None:
    _source_install(tmp_path)
    updater.write_source_manifest(tmp_path, OLD_SHA)
    manifest = json.loads((tmp_path / ".source_manifest.json").read_text(encoding="utf-8"))
    assert manifest["published"] is False


def _interrupt_source_update(root: Path, monkeypatch) -> dict[str, bytes]:
    before = _source_install(root)
    monkeypatch.setattr(updater, "_download_archive_zip", lambda **kw: _archive())
    copy_file = updater._copy_file_retry

    def interrupted_copy(source, destination, **kw):
        copy_file(source, destination, **kw)
        if source.name == "main.py":
            raise KeyboardInterrupt("controlled process interruption after atomic replacement")

    monkeypatch.setattr(updater, "_copy_file_retry", interrupted_copy)
    with pytest.raises(KeyboardInterrupt):
        updater.apply_hot_update(root, target_sha=NEW_SHA)
    assert (root / ".source_update/journal.json").is_file()
    assert (root / "src/tkf_price/main.py").read_bytes() == b"# next program\n"
    return before


def test_interrupted_source_update_recovers_from_disk_on_next_start(tmp_path: Path, monkeypatch) -> None:
    before = _interrupt_source_update(tmp_path, monkeypatch)
    assert updater.recover_source_update(tmp_path)
    assert _files(tmp_path) == before
    assert not (tmp_path / ".source_update").exists()
    assert updater.recover_source_update(tmp_path) is False


def test_update_check_recovers_interrupted_install_before_comparing_version(tmp_path: Path, monkeypatch) -> None:
    before = _interrupt_source_update(tmp_path, monkeypatch)
    monkeypatch.setattr(updater, "_fetch_remote_head", lambda **kw: (OLD_SHA, "baseline", ""))
    result = updater.check_for_updates(tmp_path, tmp_path / "data")
    assert not result.has_update and result.local_sha == OLD_SHA
    assert _files(tmp_path) == before


def test_dependency_risk_is_persisted_before_installer_starts(tmp_path: Path, monkeypatch) -> None:
    before = _source_install(tmp_path)
    monkeypatch.setattr(updater, "_download_archive_zip", lambda **kw: _archive(changed_dependencies=True))

    def interrupted_installer(root):
        journal = json.loads((root / ".source_update/journal.json").read_text(encoding="utf-8"))
        assert journal["dependencies_may_have_changed"] is True
        raise KeyboardInterrupt("controlled interruption after installer entry")

    monkeypatch.setattr(updater, "_refresh_editable_deps", interrupted_installer)
    with pytest.raises(KeyboardInterrupt):
        updater.apply_hot_update(tmp_path, target_sha=NEW_SHA)
    assert updater.recover_source_update(tmp_path)
    after = _files(tmp_path)
    assert ".source_dependency_repair.json" in after
    del after[".source_dependency_repair.json"]
    assert after == before
    with pytest.raises(RuntimeError, match="verify-recovery"):
        updater.apply_hot_update(tmp_path, target_sha=NEW_SHA)


@pytest.mark.parametrize("mutation", ["user_edit", "unsafe_journal_path", "symlink"])
def test_recovery_preserves_user_changes_and_rejects_unsafe_paths(tmp_path: Path, monkeypatch, mutation: str) -> None:
    _interrupt_source_update(tmp_path, monkeypatch)
    if mutation == "user_edit":
        (tmp_path / "src/tkf_price/main.py").write_bytes(b"# user rescued and edited the file\n")
    elif mutation == "unsafe_journal_path":
        journal_path = tmp_path / ".source_update/journal.json"
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        journal["old_files"]["../outside.txt"] = "a" * 64
        journal_path.write_text(json.dumps(journal), encoding="utf-8")
    else:
        target = tmp_path / "src/tkf_price/main.py"
        target.unlink()
        (tmp_path / "outside.txt").write_bytes(b"outside user data")
        target.symlink_to(tmp_path / "outside.txt")
    before = _files(tmp_path)
    with pytest.raises(RuntimeError):
        updater.recover_source_update(tmp_path)
    assert _files(tmp_path) == before


@pytest.mark.parametrize("installer", ["uv", "pip"])
@pytest.mark.parametrize("failure", ["nonzero", "timeout", "missing_executable"])
def test_dependency_installer_failure_is_reported(tmp_path: Path, monkeypatch, installer: str, failure: str) -> None:
    monkeypatch.setattr(updater.shutil, "which", lambda name: "/tools/uv" if installer == "uv" else None)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if failure == "missing_executable":
            raise FileNotFoundError(command[0])
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(updater.subprocess, "run", run)
    assert updater._refresh_editable_deps(tmp_path) is False
    assert "--no-deps" not in calls[0]


@pytest.mark.parametrize("failure", ["nonzero", "timeout", "missing_executable"])
def test_source_self_check_uses_updated_source_and_reports_failure(tmp_path: Path, monkeypatch, failure: str) -> None:
    captured = []

    def run(command, **kwargs):
        captured.append((command, kwargs))
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if failure == "missing_executable":
            raise FileNotFoundError(command[0])
        return subprocess.CompletedProcess(command, 2)

    monkeypatch.setattr(updater.subprocess, "run", run)
    assert updater._run_source_self_check(tmp_path) is False
    command, options = captured[0]
    assert command[-3:] == ["-m", "tkf_price.main", "--self-check"]
    assert options["env"]["PYTHONPATH"].split(__import__("os").pathsep)[0] == str(tmp_path / "src")
