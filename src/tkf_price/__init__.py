"""逃离塔科夫纯视觉物品价值悬浮窗。"""

import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path

__version__ = "0.10.0"


def _load_source_bootstrap():
    """仅源码目录提供固定恢复入口。独立包和常规 wheel 不操作源码目录。"""
    package_dir = Path(__file__).resolve().parent
    if getattr(sys, "frozen", False) or package_dir.parent.name != "src":
        return None
    root = package_dir.parent.parent
    path = root / "tkf_source_bootstrap.py"
    if path.is_symlink():
        raise RuntimeError("源码启动入口不能是符号链接")
    if not path.is_file():
        if (root / ".source_update").exists():
            raise RuntimeError("检测到中断的更新，缺少固定恢复入口。请保留该目录并恢复完整源码包。")
        return None
    name = path.stem
    if module := sys.modules.get(name):
        if Path(module.__file__).resolve() != path:
            raise RuntimeError("源码启动模块路径不一致")
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    if not spec or not spec.loader:
        raise RuntimeError("无法读取源码启动入口")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


_SOURCE_BOOTSTRAP = _load_source_bootstrap()


def _source_import_guard():
    if _SOURCE_BOOTSTRAP is None:
        return nullcontext()
    return _SOURCE_BOOTSTRAP.source_import_guard(Path(__file__).resolve().parents[2])
