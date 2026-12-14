"""纯标准库启动层：隔离进程、稳定屏障、无真实安装或下载。"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BOOTSTRAP = Path(__file__).resolve().parents[1] / "tkf_source_bootstrap.py"


def _interrupted_install(root: Path, *, dependencies_changed: bool = False) -> tuple[dict[str, bytes], dict]:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(BOOTSTRAP, root / BOOTSTRAP.name)
    config = (
        b"from pathlib import Path\n"
        b"class Data:\n def resolved_data_dir(self): return Path.cwd() / 'data'\n"
        b"class Config:\n data = Data()\n"
        b"def load_config(): return Config()\n"
    )
    files = {"src/tkf_price/__init__.py": b"",
             "src/tkf_price/config.py": config,
             "src/tkf_price/main.py": (
                 b"from pathlib import Path\nimport tkf_source_bootstrap as boot\n"
                 b"def main(argv=None):\n boot.recover_source_update(Path.cwd(), Path.cwd() / 'data')\n print('APP_STARTED')\n return 0\n"
                 b"if __name__ == '__main__': raise SystemExit(main())\n"),
             "pyproject.toml": b"[project]\nname='isolated-fixture'\n",
             ".source_manifest.json": b"{}"}
    broken = b"raise ImportError('partially updated dependency contract')\n"
    transaction = root / ".source_update"
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        backup = transaction / "backup" / name
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(body)
    (root / "src/tkf_price/config.py").write_bytes(broken)
    (root / "data").mkdir()
    (root / "data/.installed_commit").write_bytes(b"1" * 40)
    old = {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}
    new = dict(old)
    new["src/tkf_price/config.py"] = hashlib.sha256(broken).hexdigest()
    journal = {"schema_version": 1, "state": "pending", "commit": "2" * 40,
               "old_files": old, "new_files": new, "old_marker": (b"1" * 40).hex(),
               "dependencies_may_have_changed": dependencies_changed,
               "data_dir_sha256": hashlib.sha256(str(root / "data").encode()).hexdigest()}
    (transaction / "owner").write_bytes(b"tkf-price-source-update-v1\n")
    (transaction / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
    return files, journal


def _environment(root: Path) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}


def _replace_fixture_source(root: Path, name: str, body: bytes) -> None:
    (root / name).write_bytes(body)
    transaction = root / ".source_update"
    (transaction / "backup" / name).write_bytes(body)
    journal_path = transaction / "journal.json"
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(body).hexdigest()
    journal["old_files"][name] = digest
    journal["new_files"][name] = digest
    journal_path.write_text(json.dumps(journal), encoding="utf-8")


def test_stdlib_entry_restores_before_importing_broken_application(tmp_path: Path) -> None:
    original, _ = _interrupted_install(tmp_path)
    app = tmp_path / "src/tkf_price/main.py"
    app.write_bytes(b"from tkf_price.config import load_config\n" + original["src/tkf_price/main.py"])
    transaction = tmp_path / ".source_update"
    journal = json.loads((transaction / "journal.json").read_text(encoding="utf-8"))
    # main 在当前版本保持有效；故障专门来自 config 导入契约。
    main_body = app.read_bytes()
    original["src/tkf_price/main.py"] = main_body
    (transaction / "backup/src/tkf_price/main.py").write_bytes(main_body)
    journal["old_files"]["src/tkf_price/main.py"] = hashlib.sha256(main_body).hexdigest()
    journal["new_files"]["src/tkf_price/main.py"] = hashlib.sha256(main_body).hexdigest()
    (transaction / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
    failed = subprocess.run([sys.executable, "-m", "tkf_price.main"], cwd=tmp_path,
                            env=_environment(tmp_path), capture_output=True, text=True, timeout=10)
    assert failed.returncode != 0 and "partially updated" in failed.stderr
    recovered = subprocess.run([sys.executable, str(tmp_path / BOOTSTRAP.name), "--module", "tkf_price.main"],
                               cwd=tmp_path, env=_environment(tmp_path), capture_output=True, text=True, timeout=10)
    assert recovered.returncode == 0, recovered.stderr
    assert "APP_STARTED" in recovered.stdout
    assert (tmp_path / "src/tkf_price/config.py").read_bytes() == original["src/tkf_price/config.py"]
    assert not transaction.exists()


def test_real_package_import_guard_restores_and_requires_clean_restart(tmp_path: Path) -> None:
    original, _ = _interrupted_install(tmp_path)
    real_init = (BOOTSTRAP.parent / "src/tkf_price/__init__.py").read_bytes()
    _replace_fixture_source(tmp_path, "src/tkf_price/__init__.py", real_init)
    command = (
        "from pathlib import Path\nimport tkf_price\n"
        "with tkf_price._source_import_guard():\n from tkf_price.config import load_config\n"
        "cfg = load_config()\n"
        "tkf_price._SOURCE_BOOTSTRAP.recover_source_update(Path.cwd(), cfg.data.resolved_data_dir())\n"
        "print('CONFIG_IMPORTED')\n"
    )
    first = subprocess.run([sys.executable, "-c", command], cwd=tmp_path, env=_environment(tmp_path),
                           capture_output=True, text=True, timeout=10)
    assert first.returncode != 0 and "重新启动" in first.stderr
    assert "CONFIG_IMPORTED" not in first.stdout
    assert (tmp_path / "src/tkf_price/config.py").read_bytes() == original["src/tkf_price/config.py"]
    second = subprocess.run([sys.executable, "-c", command], cwd=tmp_path, env=_environment(tmp_path),
                            capture_output=True, text=True, timeout=10)
    assert second.returncode == 0, second.stderr
    assert "CONFIG_IMPORTED" in second.stdout
    assert not (tmp_path / ".source_update").exists()


def test_active_process_transaction_is_never_recovered_until_lock_owner_exits(tmp_path: Path) -> None:
    original, _ = _interrupted_install(tmp_path)
    command = (
        "from pathlib import Path; import tkf_source_bootstrap as boot; import sys\n"
        "with boot.source_guard(Path.cwd()):\n print('LOCKED', flush=True)\n sys.stdin.readline()\n"
    )
    owner = subprocess.Popen([sys.executable, "-c", command], cwd=tmp_path, env=_environment(tmp_path),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert owner.stdout is not None and owner.stdout.readline().strip() == "LOCKED"
        before = (tmp_path / "src/tkf_price/config.py").read_bytes()
        blocked = subprocess.run([sys.executable, str(tmp_path / BOOTSTRAP.name), "--recover-only", "--data-dir", str(tmp_path / "data")],
                                 cwd=tmp_path, env=_environment(tmp_path), capture_output=True, text=True, timeout=10)
        assert blocked.returncode == 75
        assert (tmp_path / "src/tkf_price/config.py").read_bytes() == before
        assert (tmp_path / ".source_update/journal.json").is_file()
        owner.communicate("release\n", timeout=10)
        assert owner.returncode == 0
        recovered = subprocess.run([sys.executable, str(tmp_path / BOOTSTRAP.name), "--recover-only", "--data-dir", str(tmp_path / "data")],
                                   cwd=tmp_path, env=_environment(tmp_path), capture_output=True, text=True, timeout=10)
        assert recovered.returncode == 0, recovered.stderr
        assert (tmp_path / "src/tkf_price/config.py").read_bytes() == original["src/tkf_price/config.py"]
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.communicate(timeout=10)


def test_interruption_after_dependency_install_requires_explicit_repair_verification(tmp_path: Path) -> None:
    original, _ = _interrupted_install(tmp_path, dependencies_changed=True)
    launched = subprocess.run([sys.executable, str(tmp_path / BOOTSTRAP.name), "--module", "tkf_price.main"],
                              cwd=tmp_path, env=_environment(tmp_path), capture_output=True, text=True, timeout=10)
    assert launched.returncode == 78
    assert "依赖" in launched.stderr and "--verify-recovery" in launched.stderr
    assert (tmp_path / "src/tkf_price/config.py").read_bytes() == original["src/tkf_price/config.py"]
    assert (tmp_path / ".source_dependency_repair.json").is_file()
    verified = subprocess.run([sys.executable, str(tmp_path / BOOTSTRAP.name), "--verify-recovery"],
                              cwd=tmp_path, env=_environment(tmp_path), capture_output=True, text=True, timeout=10)
    assert verified.returncode == 0, verified.stderr
    assert not (tmp_path / ".source_dependency_repair.json").exists()


@pytest.mark.parametrize("failure", ["nonzero", "timeout"])
def test_verify_recovery_failure_or_timeout_never_clears_repair_flag(tmp_path: Path, failure: str) -> None:
    _interrupted_install(tmp_path, dependencies_changed=True)
    failed_app = b"import sys\ndef main(argv=None): return 17\nif __name__ == '__main__': raise SystemExit(main())\n"
    _replace_fixture_source(tmp_path, "src/tkf_price/main.py", failed_app)
    flag = tmp_path / ".source_dependency_repair.json"
    flag.write_text(json.dumps({"requires_verification": True, "reason": "interrupted_dependency_install"}), encoding="utf-8")
    if failure == "nonzero":
        command = [sys.executable, str(tmp_path / BOOTSTRAP.name), "--verify-recovery"]
    else:
        script = (
            "import subprocess\nimport tkf_source_bootstrap as boot\n"
            "def expired(command, **kwargs):\n raise subprocess.TimeoutExpired(command, kwargs['timeout'])\n"
            "boot.subprocess.run = expired\n"
            "raise SystemExit(boot.main(['--verify-recovery']))\n"
        )
        command = [sys.executable, "-c", script]
    result = subprocess.run(command, cwd=tmp_path, env=_environment(tmp_path),
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 78
    assert ("超时" if failure == "timeout" else "失败") in result.stderr
    assert "--verify-recovery" in result.stderr
    assert flag.is_file() and json.loads(flag.read_text(encoding="utf-8"))["requires_verification"] is True


def test_source_batch_routes_start_and_update_through_bootstrap_and_keeps_cache_check() -> None:
    raw = (BOOTSTRAP.parent / "一键启动.bat").read_bytes()
    assert b"\n" not in raw.replace(b"\r\n", b"")
    batch = raw.decode("utf-8")
    labels = [line for line in batch.splitlines() if line.startswith(":")]
    assert len(labels) == len(set(labels))
    source = batch[batch.index("\r\n:source_mode\r\n"):]
    assert source.index("tkf_source_bootstrap.py") < source.index("pip install")
    assert "--module tkf_price.updater -- --auto" in source
    assert "--module tkf_price.cli.sync -- --check-cache" in source
    assert "--module tkf_price.main" in source
    assert '"%PYW_EXE%" -m tkf_price.main' not in source


@pytest.mark.parametrize("phase", ["copying", "dependencies", "self_check"])
def test_two_auto_entries_do_not_restore_an_active_writer(tmp_path: Path, phase: str) -> None:
    """使用隔离的旧版更新入口替身验证固定入口整段持锁；安装阶段不调用安装器。"""
    original, journal = _interrupted_install(tmp_path)
    (tmp_path / "src/tkf_price/config.py").write_bytes(original["src/tkf_price/config.py"])
    shutil.rmtree(tmp_path / ".source_update")
    writer = (
        b"import json, os, sys\nfrom pathlib import Path\nimport tkf_source_bootstrap as boot\n"
        b"def main(argv=None):\n"
        b" assert argv == ['--auto']\n"
        b" root = Path.cwd()\n"
        b" seed = json.loads((root / '.fixture_transaction_seed.json').read_text())\n"
        b" transaction = root / '.source_update'\n"
        b" for name, body in seed['files'].items():\n"
        b"  boot._write_bytes_atomic(transaction / 'backup' / name, bytes.fromhex(body))\n"
        b" boot._write_bytes_atomic(transaction / 'owner', b'tkf-price-source-update-v1\\n')\n"
        b" boot._write_bytes_atomic(transaction / 'journal.json', json.dumps(seed['journal']).encode())\n"
        b" boot._write_bytes_atomic(root / 'src/tkf_price/config.py', bytes.fromhex(seed['broken']))\n"
        b" print('ACTIVE', flush=True)\n"
        b" sys.stdin.readline()\n"
        b" os._exit(23)\n"
    )
    name = "src/tkf_price/updater.py"
    original[name] = writer
    (tmp_path / name).write_bytes(writer)
    digest = hashlib.sha256(writer).hexdigest()
    journal["old_files"][name] = digest
    journal["new_files"][name] = digest
    journal["dependencies_may_have_changed"] = phase != "copying"
    seed = {"files": {name: body.hex() for name, body in original.items()}, "journal": journal,
            "broken": b"raise ImportError('partially updated dependency contract')\n".hex()}
    (tmp_path / ".fixture_transaction_seed.json").write_text(json.dumps(seed), encoding="utf-8")
    command = [sys.executable, str(tmp_path / BOOTSTRAP.name), "--module", "tkf_price.updater", "--", "--auto"]
    owner = subprocess.Popen(command, cwd=tmp_path, env=_environment(tmp_path), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert owner.stdout is not None and owner.stdout.readline().strip() == "ACTIVE"
        before = (tmp_path / "src/tkf_price/config.py").read_bytes()
        second = subprocess.run(command, cwd=tmp_path, env=_environment(tmp_path), capture_output=True, text=True, timeout=10)
        assert second.returncode == 75
        assert (tmp_path / "src/tkf_price/config.py").read_bytes() == before
        owner.communicate("interrupt\n", timeout=10)
        assert owner.returncode == 23
        recovered = subprocess.run([sys.executable, str(tmp_path / BOOTSTRAP.name), "--recover-only", "--data-dir", str(tmp_path / "data")],
                                   cwd=tmp_path, env=_environment(tmp_path), capture_output=True, text=True, timeout=10)
        assert recovered.returncode == (0 if phase == "copying" else 78), recovered.stderr
        assert (tmp_path / "src/tkf_price/config.py").read_bytes() == original["src/tkf_price/config.py"]
        assert (tmp_path / ".source_dependency_repair.json").exists() is (phase != "copying")
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.communicate(timeout=10)


def test_both_batches_use_explicit_partial_state_and_fixed_source_sync_entry():
    main = (BOOTSTRAP.parent / "一键启动.bat").read_text(encoding="utf-8")
    for label in ("release_launch", "source_launch"):
        assert f'if "%ERRORLEVEL%"=="4" goto :{label}_partial' in main
        assert f":{label}_partial\necho [部分可用]" in main
    raw = (BOOTSTRAP.parent / "一键更新物价与图标.bat").read_bytes()
    assert b"\n" not in raw.replace(b"\r\n", b"")
    cmd = raw.decode("utf-8").replace("\r\n", "\n")
    assert '"%PY_EXE%" "%~dp0tkf_source_bootstrap.py" --module tkf_price.cli.sync -- %SYNC_ARGS%' in cmd
    assert 'if exist "%SYNC_EXE%" goto :run_release' in cmd
    assert '"%SYNC_EXE%" %SYNC_ARGS%' in cmd
    assert 'set "SYNC_ARGS=--prices-only --force"' in cmd and 'set "SYNC_ARGS=--force"' in cmd
    for code, label in [(4, "partial"), (2, "text_only"), (75, "recovery")]:
        assert cmd.index(f'if "%SYNC_RC%"=="{code}" goto :{label}') < cmd.index("echo [同步完成]")
        block = cmd.split(f"\n:{label}\n", 1)[1].split("\n\n")[0]
        assert "同步完成" not in block and "goto :finish" in block
    assert "exit /b %SYNC_RC%" in cmd
