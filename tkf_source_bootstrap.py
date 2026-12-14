"""固定源码启动/恢复入口；只依赖标准库，不能经热更新替换本文件。"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)
SOURCE_MANIFEST_NAME = ".source_manifest.json"
_SOURCE_TRANSACTION_DIR = ".source_update"
_SOURCE_TRANSACTION_OWNER = b"tkf-price-source-update-v1\n"
_SYNC_ROOT_FILES = ("config.default.yaml", "pyproject.toml", "README.md", "一键启动.bat", "一键更新物价与图标.bat")
DEPENDENCY_REPAIR_NAME = ".source_dependency_repair.json"
_LOCKS: dict[str, list] = {}
_LOCK_MUTEX = threading.RLock()


class SourceUpdateBusy(RuntimeError):
    pass


class DependencyRepairRequired(RuntimeError):
    pass


def is_update_probe() -> bool:
    return os.environ.get("TKF_UPDATE_SELF_CHECK") == "1" and "--self-check" in sys.argv


@contextmanager
def source_guard(app_dir: Path):
    """同一安装目录的跨进程排它锁；持有者退出后由 OS 自动释放。"""
    key = os.path.normcase(str(app_dir.resolve()))
    identity = threading.get_ident()
    with _LOCK_MUTEX:
        held = _LOCKS.get(key)
        if held is not None:
            if held[2] != identity:
                raise SourceUpdateBusy("另一个线程正在更新或恢复源码，请稍后重试")
            held[1] += 1
        else:
            lock_dir = Path(tempfile.gettempdir()) / "tkf-price-source-locks"
            if lock_dir.is_symlink():
                raise RuntimeError("源码锁目录不能是符号链接")
            lock_dir.mkdir(mode=0o700, exist_ok=True)
            lock_path = lock_dir / (hashlib.sha256(key.encode("utf-8")).hexdigest() + ".lock")
            if lock_path.is_symlink():
                raise RuntimeError("源码锁文件不能是符号链接")
            flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(lock_path, flags, 0o600)
            lock_file = os.fdopen(descriptor, "r+b", buffering=0)
            try:
                if os.fstat(descriptor).st_nlink != 1:
                    raise RuntimeError("源码锁文件不能有硬链接")
                if os.fstat(descriptor).st_size == 0:
                    lock_file.write(b"0")
                lock_file.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                lock_file.close()
                raise SourceUpdateBusy("另一个进程正在更新或恢复源码，当前启动已安全停止") from exc
            except Exception:
                lock_file.close()
                raise
            _LOCKS[key] = [lock_file, 1, identity]
    try:
        yield
    finally:
        with _LOCK_MUTEX:
            held = _LOCKS[key]
            held[1] -= 1
            if held[1] == 0:
                lock_file = held[0]
                lock_file.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                lock_file.close()
                del _LOCKS[key]


def require_verified_dependencies(app_dir: Path) -> None:
    if (app_dir / DEPENDENCY_REPAIR_NAME).exists():
        raise DependencyRepairRequired(
            "源码已完成保护或恢复，但中断时依赖可能已改变。请先按当前 pyproject.toml 修复依赖，"
            "再运行 python tkf_source_bootstrap.py --verify-recovery；验证前不启动应用。"
        )


def clear_dependency_repair(app_dir: Path) -> None:
    """仅在旧依赖重新安装且运行时自检成功后调用。"""
    flag = app_dir / DEPENDENCY_REPAIR_NAME
    if flag.is_symlink():
        raise RuntimeError("依赖修复标志不能是符号链接")
    flag.unlink(missing_ok=True)


def mark_dependency_change(app_dir: Path) -> None:
    """在启动安装器前持久记录风险；Git 更新也使用同一修复标志。"""
    journal_path = app_dir / _SOURCE_TRANSACTION_DIR / "journal.json"
    if journal_path.is_file():
        if journal_path.is_symlink():
            raise RuntimeError("升级事务标志不能是符号链接")
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        journal["dependencies_may_have_changed"] = True
        _write_bytes_atomic(journal_path, json.dumps(journal, sort_keys=True).encode("utf-8"))
    else:
        flag = app_dir / DEPENDENCY_REPAIR_NAME
        if flag.is_symlink():
            raise RuntimeError("依赖修复标志不能是符号链接")
        _write_bytes_atomic(flag, b'{"requires_verification":true,"reason":"dependency_install_started"}\n')


@contextmanager
def source_import_guard(app_dir: Path):
    """在任何 tkf_price / 第三方导入前恢复源码，并保护整个导入阶段。"""
    if is_update_probe():
        yield
        return
    with source_guard(app_dir):
        recovered = recover_source_update(app_dir)
        require_verified_dependencies(app_dir)
        if recovered and "tkf_price" in sys.modules:
            raise RuntimeError("源码已恢复；当前进程可能已导入半更新模块，请通过 tkf_source_bootstrap.py 重新启动")
        yield


def _marker_path(data_dir: Path) -> Path:
    return data_dir / ".installed_commit"


def _write_bytes_atomic(path: Path, body: bytes, *, temp_dir: Path | None = None) -> None:
    """同目录临时文件落盘后替换，进程退出不会留下半个 Python 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if temp_dir is not None:
        if temp_dir.is_symlink():
            raise RuntimeError("原子更新暂存目录不能为符号链接")
        temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=temp_dir or path.parent, prefix=".tkf_write_", delete=False) as output:
        temporary = Path(output.name)
        output.write(body)
        output.flush()
        os.fsync(output.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)



def _checked_managed_path(root: Path, name: str) -> Path:
    if root.is_symlink():
        raise RuntimeError("升级恢复目录不能是符号链接")
    if not isinstance(name, str):
        raise RuntimeError("升级恢复路径必须为字符串")
    parts = name.split("/")
    if (not name or "\\" in name or ":" in name or any(part in ("", ".", "..") for part in parts)
            or not (name in (*_SYNC_ROOT_FILES, SOURCE_MANIFEST_NAME) or (parts[0] == "src" and len(parts) > 1))
            or "__pycache__" in parts):
        raise RuntimeError("升级恢复清单包含非法受管路径")
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise RuntimeError("升级恢复目标包含符号链接，已保护本地文件")
    return path



def _recover_source_update_locked(app_dir: Path, data_dir: Path | None = None) -> bool:
    """启动时恢复中断的源码事务；拒绝覆盖中断后出现的用户修改。"""
    if is_update_probe():
        return False  # 当前更新的验证子进程必须检查新版，恢复由正常启动负责。
    root = app_dir.resolve()
    ddir = data_dir.resolve() if data_dir is not None else None
    transaction = root / _SOURCE_TRANSACTION_DIR
    if not transaction.exists() and not transaction.is_symlink():
        return False
    if transaction.is_symlink() or not transaction.is_dir():
        raise RuntimeError("升级恢复目录无效，已保护本地文件")
    owner = transaction / "owner"
    journal_path = transaction / "journal.json"
    if owner.is_symlink() or not owner.is_file() or owner.read_bytes() != _SOURCE_TRANSACTION_OWNER:
        raise RuntimeError("未知升级恢复目录，请保留后人工检查")
    if not journal_path.exists():
        shutil.rmtree(transaction)  # 备份未完成，尚未开始修改任何源文件。
        return False
    if journal_path.is_symlink():
        raise RuntimeError("升级恢复标志不能为符号链接")
    if (transaction / "backup").is_symlink() or (transaction / "staged").is_symlink():
        raise RuntimeError("升级恢复备份或暂存目录不能为符号链接")
    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        if journal.get("schema_version") != 1 or journal.get("state") not in ("pending", "source_restored", "committed"):
            raise ValueError("未知事务版本或状态")
        if journal["state"] == "committed":
            shutil.rmtree(transaction)
            return False
        if ddir is not None and journal.get("data_dir_sha256") != hashlib.sha256(str(ddir).encode("utf-8")).hexdigest():
            raise ValueError("数据目录与中断事务不一致")
        old_files, new_files = journal["old_files"], journal["new_files"]
        restore_sources = journal["state"] == "pending"
        if not isinstance(old_files, dict) or not isinstance(new_files, dict) or not old_files:
            raise ValueError("备份清单不完整")
        for files in (old_files, new_files):
            for name, digest in files.items():
                _checked_managed_path(root, name)
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("文件摘要无效")
        for name, digest in old_files.items():
            backup = _checked_managed_path(transaction / "backup", name)
            if not backup.is_file() or hashlib.sha256(backup.read_bytes()).hexdigest() != digest:
                raise ValueError("磁盘备份损坏或缺失")
        for path in (root / "src").rglob("*"):
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            name = path.relative_to(root).as_posix()
            if path.is_symlink() or (path.is_file() and name not in old_files and name not in new_files):
                raise ValueError("中断后存在新增用户源码，请先保留修改")
        for name in set(old_files) | set(new_files):
            current = _checked_managed_path(root, name)
            digest = hashlib.sha256(current.read_bytes()).hexdigest() if current.is_file() else None
            allowed = {old_files.get(name), new_files.get(name)} if restore_sources else {old_files.get(name)}
            if digest not in allowed:
                raise ValueError(f"中断后文件已被修改：{name}")
        commit = journal.get("commit", "")
        old_marker_hex = journal.get("old_marker")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("目标版本标记无效")
        old_marker = bytes.fromhex(old_marker_hex) if isinstance(old_marker_hex, str) and len(old_marker_hex) <= 512 else None
        if old_marker_hex is not None and (old_marker is None or not re.fullmatch(rb"[0-9a-f]{40}\s*", old_marker)):
            raise ValueError("旧版本标记无效")
        marker = _marker_path(ddir) if ddir is not None else None
        if marker is not None:
            if marker.is_symlink() or (marker.exists() and marker.read_bytes() not in (old_marker, commit.encode("ascii"))):
                raise ValueError("中断后版本标记已被修改")
        if journal.get("dependencies_may_have_changed") and (root / DEPENDENCY_REPAIR_NAME).is_symlink():
            raise ValueError("依赖修复标志不能是符号链接")
        # 以上校验全部通过后才恢复；从磁盘备份读取，重试同一恢复操作仍然安全。
        if restore_sources:
            for name in old_files:
                _write_bytes_atomic(_checked_managed_path(root, name), (transaction / "backup" / name).read_bytes(), temp_dir=transaction / "staged")
            for name in set(new_files) - set(old_files):
                _checked_managed_path(root, name).unlink(missing_ok=True)
        if journal.get("dependencies_may_have_changed"):
            flag = root / DEPENDENCY_REPAIR_NAME
            if flag.is_symlink():
                raise ValueError("依赖修复标志不能是符号链接")
            _write_bytes_atomic(flag, json.dumps({"requires_verification": True,
                                               "reason": "interrupted_dependency_install"}).encode("utf-8"))
        journal["state"] = "source_restored"
        _write_bytes_atomic(journal_path, json.dumps(journal, sort_keys=True).encode("utf-8"))
        if marker is None:
            return restore_sources  # 不从 journal 猜测任意数据路径；安全加载配置后再恢复标记。
        if old_marker is None:
            marker.unlink(missing_ok=True)
        else:
            _write_bytes_atomic(marker, old_marker)
        shutil.rmtree(transaction)
        logger.warning("已从磁盘备份恢复中断前的源码和版本标记")
        return restore_sources
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"源码更新恢复未完成，备份保留于 {transaction}：{exc}") from exc


def recover_source_update(app_dir: Path, data_dir: Path | None = None) -> bool:
    if is_update_probe():
        return False
    with source_guard(app_dir):
        return _recover_source_update_locked(app_dir, data_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="tkf-price 固定源码启动与恢复入口")
    parser.add_argument("--module", choices=("tkf_price.main", "tkf_price.updater", "tkf_price.cli.sync"))
    parser.add_argument("--recover-only", action="store_true")
    parser.add_argument("--verify-recovery", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--config", type=Path, help="仅恢复验证时显式指定应用配置")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    source_path = str(root / "src")
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    if args.config is not None and "--config" not in arguments:
        arguments = ["--config", str(args.config), *arguments]
    try:
        with source_guard(root):
            recover_source_update(root, args.data_dir)
            if args.recover_only:
                require_verified_dependencies(root)
                return 0
            if not args.verify_recovery:
                require_verified_dependencies(root)
            if args.verify_recovery:
                # 正常启动由实际 CLI 解析自己的 --config，不在引导层猜测数据目录。
                config_module = importlib.import_module("tkf_price.config")
                cfg = config_module.load_config(args.config) if args.config is not None else config_module.load_config()
                data_dir = args.data_dir or cfg.data.resolved_data_dir()
                recover_source_update(root, data_dir)
                env = {**os.environ, "PYTHONPATH": source_path, "TKF_UPDATE_SELF_CHECK": "1", "QT_QPA_PLATFORM": "offscreen"}
                check_args = ["--self-check"] + (["--config", str(args.config)] if args.config is not None else [])
                try:
                    result = subprocess.run([sys.executable, "-m", "tkf_price.main", *check_args],
                                            cwd=root, env=env, check=False, timeout=60)
                except subprocess.TimeoutExpired as exc:
                    raise DependencyRepairRequired("恢复后自检超时，依赖修复标志已保留；请修复后重试 --verify-recovery") from exc
                if result.returncode != 0:
                    raise DependencyRepairRequired("恢复后自检失败，依赖修复标志已保留；请修复后重试 --verify-recovery")
                clear_dependency_repair(root)
                return 0
            if not args.module:
                parser.error("需要 --module、--recover-only 或 --verify-recovery")
            module = importlib.import_module(args.module)
            if args.module != "tkf_price.main":
                return int(module.main(arguments) or 0)  # 更新/同步入口整段受锁保护，旧版模块也适用。
        return int(module.main(arguments) or 0)
    except SourceUpdateBusy as exc:
        print(str(exc), file=sys.stderr)
        return 75
    except DependencyRepairRequired as exc:
        print(str(exc), file=sys.stderr)
        return 78
    except ImportError as exc:
        print(f"源码已保护，但依赖导入失败：{exc}；请修复后重试 --verify-recovery", file=sys.stderr)
        return 78
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"源码启动已停止：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # 保持后续 updater 导入与入口共用同一份可重入锁状态。
    sys.modules["tkf_source_bootstrap"] = sys.modules[__name__]
    raise SystemExit(main())

