"""Windows 独立版瘦身打包脚本（共享 `_internal/` 多 EXE + 无用 Qt/FFmpeg/OCR 引擎裁剪 + UTF-8 ZIP 校验）。

用法（Windows x64）：
    uv run --with pyinstaller python scripts/build_windows_release.py --smoke-test

核心瘦身策略（保持 100% 零功能退化）：
1. 通过 PyInstaller `MERGE` + 单一 `COLLECT` 让 `tkf-price.exe`（无黑框 GUI）与 `tkf-sync.exe`（控制台同步工具）
   共享同一份 `_internal/` 目录，彻底消除旧版 `--onefile tkf-sync.exe` 重复打包 `cv2 + onnxruntime + numpy` 造成的 ~100 MB 冗余；
2. 仅保留程序实际使用的 `PySide6`（`QtCore` / `QtGui` / `QtWidgets`）与必要平台/图片插件，裁剪 `QtQml` / `QtQuick` /
   `QtOpenGL` / `QtDesigner` / `QtPdf` / `QtSql` / `QtNetwork` / `opengl32sw.dll` / `icudtl.dat` 等无用组件；
3. 剔除未使用的 `opencv_videoio_ffmpeg*.dll` 视频解码库与 `rapidocr` 非 ONNXRuntime 后端（paddle/pytorch/openvino/tensorrt/mnn）
   及本机缓存 `.onnx`（所有核心模型均由 `ModelRegistry` 统一校验托管在用户 `data/models/` 目录中）；
4. 严格按 UTF-8（`flag_bits & 0x800`）打包 ZIP 并校验中文 `.bat` 脚本 CRLF 换行与 SHA-256。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

# 明确未使用的 Python 模块（PyInstaller excludes）
PYINSTALLER_EXCLUDES: tuple[str, ...] = (
    # 测试与开发工具
    "pytest",
    "_pytest",
    "ruff",
    "unittest",
    "pydoc",
    "doctest",
    "tkinter",
    "_tkinter",
    "IPython",
    "matplotlib",
    "scipy",
    # 重型非运行时深度学习框架（严禁进入分发包）
    "torch",
    "torchvision",
    "torchaudio",
    "paddle",
    "paddlepaddle",
    "openvino",
    "tensorrt",
    "MNN",
    "ultralytics",
    # RapidOCR 非 ONNXRuntime 推理后端（本项目固定 CPUExecutionProvider）
    "rapidocr.inference_engine.paddle",
    "rapidocr.inference_engine.pytorch",
    "rapidocr.inference_engine.openvino",
    "rapidocr.inference_engine.tensorrt",
    "rapidocr.inference_engine.mnn",
    # 未使用的 PySide6 子模块（仅保留 QtCore / QtGui / QtWidgets）
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtBluetooth",
    "PySide6.QtCharts",
    "PySide6.QtConcurrent",
    "PySide6.QtDBus",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtHelp",
    "PySide6.QtHttpServer",
    "PySide6.QtLocation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtNetwork",
    "PySide6.QtNetworkAuth",
    "PySide6.QtNfc",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtPrintSupport",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuickTest",
    "PySide6.QtQuickWidgets",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtSensors",
    "PySide6.QtSerialBus",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtStateMachine",
    "PySide6.QtSvgWidgets",
    "PySide6.QtTest",
    "PySide6.QtTextToSpeech",
    "PySide6.QtUiTools",
    "PySide6.QtWebChannel",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
)

# 精确剔除的无用二进制与资源前缀/文件名（小写比对）
_DROP_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "opengl32sw.dll",
        "icudtl.dat",
        "qt6pdf.dll",
        "qt6network.dll",
        "qt6sql.dll",
        "qt6opengl.dll",
        "qt6openglwidgets.dll",
        "qt6designer.dll",
        "qt6designercomponents.dll",
        "qt6printsupport.dll",
        "qt6xml.dll",
        "qt6dbus.dll",
        "qt6test.dll",
        "qt6multimedia.dll",
        "qt6multimediawidgets.dll",
        "qt6shadertools.dll",
        "qt6webchannel.dll",
        "qt6websockets.dll",
        "qt6help.dll",
        "qt6uitools.dll",
        "qt6concurrent.dll",
        "qt6statemachine.dll",
        "qt6charts.dll",
        "qmlls.exe",
        "qmlformat.exe",
        "qmlimportscanner.exe",
        "qmllint.exe",
        "qmltyperegistrar.exe",
        "assistant.exe",
        "designer.exe",
        "linguist.exe",
        "lrelease.exe",
        "lupdate.exe",
        "qpdf.dll",
        "qtiff.dll",
        "qicns.dll",
        "qtga.dll",
        "qwbmp.dll",
    }
)

_DROP_NAME_PREFIXES: tuple[str, ...] = (
    "opencv_videoio_ffmpeg",
    "qt6quick",
    "qt6qml",
    "qt6labs",
    "qt63d",
    "qt6virtualkeyboard",
    "qt6webengine",
)

_DROP_PATH_FRAGMENTS: tuple[str, ...] = (
    "/pyside6/qml/",
    "/pyside6/plugins/qmltooling/",
    "/pyside6/plugins/sqldrivers/",
    "/pyside6/plugins/multimedia/",
    "/pyside6/plugins/networkinformation/",
    "/pyside6/plugins/tls/",
    "/pyside6/plugins/sceneparsers/",
    "/pyside6/plugins/renderers/",
    "/pyside6/plugins/geometryloaders/",
    "/pyside6/plugins/position/",
    "/pyside6/plugins/sensors/",
    "/pyside6/plugins/webview/",
    "/pyside6/plugins/designer/",
    "/pyside6/plugins/assetimporters/",
    "/pyside6/plugins/generic/",
    "/pyside6/plugins/printsupport/",
    "/pyside6/plugins/canbus/",
    "/pyside6/plugins/texttospeech/",
    "/pyside6/plugins/platforminputcontexts/",
    "/pyside6/plugins/virtualkeyboard/",
    "/rapidocr/inference_engine/paddle/",
    "/rapidocr/inference_engine/pytorch/",
    "/rapidocr/inference_engine/openvino/",
    "/rapidocr/inference_engine/tensorrt/",
    "/rapidocr/inference_engine/mnn/",
)


def should_drop_artifact(dest_name: str) -> bool:
    """判断 PyInstaller TOC 条目（二进制或数据文件）是否属于安全可剔除的冗余产物。"""
    norm = "/" + dest_name.replace("\\", "/").lstrip("/").lower()
    base = norm.rsplit("/", 1)[-1]

    # 推理模型统一由 ModelRegistry 校验下载，依赖包自带的示例模型也不随程序分发。
    if base.endswith(".onnx"):
        return True

    # PySide6 多语言翻译文件仅保留简体中文基础包
    if "/pyside6/translations/" in norm:
        return base != "qtbase_zh_cn.qm"

    if base in _DROP_EXACT_NAMES:
        return True
    if any(base.startswith(pfx) for pfx in _DROP_NAME_PREFIXES):
        return True
    if any(frag in norm for frag in _DROP_PATH_FRAGMENTS):
        return True
    return False


def render_pyinstaller_spec(repo_root: Path) -> str:
    """生成支持 `tkf-price.exe` + `tkf-sync.exe` 共享 `_internal/` 的 PyInstaller spec 文本。"""
    root_posix = repo_root.resolve().as_posix()
    excludes_repr = repr(list(PYINSTALLER_EXCLUDES))
    drop_exact_repr = repr(sorted(_DROP_EXACT_NAMES))
    drop_prefixes_repr = repr(list(_DROP_NAME_PREFIXES))
    drop_frags_repr = repr(list(_DROP_PATH_FRAGMENTS))

    return f'''# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

REPO_ROOT = Path({root_posix!r})
EXCLUDES = {excludes_repr}
_DROP_EXACT = set({drop_exact_repr})
_DROP_PREFIXES = tuple({drop_prefixes_repr})
_DROP_FRAGS = tuple({drop_frags_repr})


def _should_drop(dest_name: str) -> bool:
    norm = "/" + dest_name.replace("\\\\", "/").lstrip("/").lower()
    base = norm.rsplit("/", 1)[-1]
    if base.endswith(".onnx"):
        return True
    if "/pyside6/translations/" in norm:
        return base != "qtbase_zh_cn.qm"
    if base in _DROP_EXACT:
        return True
    if any(base.startswith(p) for p in _DROP_PREFIXES):
        return True
    if any(f in norm for f in _DROP_FRAGS):
        return True
    return False


def _filter_toc(toc):
    return [entry for entry in toc if not _should_drop(entry[0])]


extra_datas = [(str(REPO_ROOT / "config.default.yaml"), ".")] + collect_data_files("tkf_price")
extra_binaries = []
extra_hidden = []

# RapidOCR 仅收集 YAML/配置与 ONNXRuntime/Det/Rec/Utils 所需子模块，避免打包 5 套无用引擎
for d in collect_data_files("rapidocr"):
    if not _should_drop(d[1] + "/" + Path(d[0]).name):
        extra_datas.append(d)
for mod in collect_submodules(
    "rapidocr",
    filter=lambda name: not any(
        name.startswith(bad)
        for bad in (
            "rapidocr.inference_engine.paddle",
            "rapidocr.inference_engine.pytorch",
            "rapidocr.inference_engine.openvino",
            "rapidocr.inference_engine.tensorrt",
            "rapidocr.inference_engine.mnn",
        )
    ),
):
    extra_hidden.append(mod)

for pkg in ("onnxruntime", "comtypes", "dxcam", "mss"):
    try:
        d, b, h = collect_all(pkg)
        extra_datas.extend(d)
        extra_binaries.extend(b)
        extra_hidden.extend(h)
    except Exception:
        pass

block_cipher = None

a_price = Analysis(
    [str(REPO_ROOT / "src" / "tkf_price" / "main.py")],
    pathex=[str(REPO_ROOT / "src")],
    binaries=extra_binaries,
    datas=extra_datas,
    hiddenimports=extra_hidden,
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes=EXCLUDES,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

a_sync = Analysis(
    [str(REPO_ROOT / "src" / "tkf_price" / "cli" / "sync.py")],
    pathex=[str(REPO_ROOT / "src")],
    binaries=[],
    datas=[(str(REPO_ROOT / "config.default.yaml"), ".")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes=EXCLUDES,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

MERGE(
    (a_price, "tkf-price", "tkf-price"),
    (a_sync, "tkf-sync", "tkf-sync"),
)

for an in (a_price, a_sync):
    an.binaries = _filter_toc(an.binaries)
    an.datas = _filter_toc(an.datas)

pyz_price = PYZ(a_price.pure, a_price.zipped_data, cipher=block_cipher)
pyz_sync = PYZ(a_sync.pure, a_sync.zipped_data, cipher=block_cipher)

exe_price = EXE(
    pyz_price,
    a_price.scripts,
    [],
    exclude_binaries=True,
    name="tkf-price",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

exe_sync = EXE(
    pyz_sync,
    a_sync.scripts,
    [],
    exclude_binaries=True,
    name="tkf-sync",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe_price,
    a_price.binaries,
    a_price.zipfiles,
    a_price.datas,
    exe_sync,
    a_sync.binaries,
    a_sync.zipfiles,
    a_sync.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="tkf-price",
)
'''


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def bundled_maps() -> dict[str, Path]:
    """以随附的地图索引为白名单，避免打包用户放在 maps 下的其他文件。"""
    root = ROOT_DIR / "maps"
    index = root / "README.md"
    if root.is_symlink() or index.is_symlink() or not index.is_file():
        raise RuntimeError("缺少随附地图索引 maps/README.md")
    names = re.findall(r"^- \[[^\n]+?\]\(([^()\n]+\.(?:jpg|png))\)$",
                       index.read_text(encoding="utf-8"), re.MULTILINE)
    if len(names) != 44 or len(set(names)) != 44:
        raise RuntimeError("地图索引必须包含 44 张不同的随附地图")
    assets = {"maps/README.md": index}
    for name in names:
        path = root / name
        if (not re.fullmatch(r"[^./\\:][^/\\:]*/[^./\\:][^/\\:]*", name)
                or path.parent.is_symlink() or path.is_symlink()
                or not path.is_file() or not path.stat().st_size):
            raise RuntimeError(f"随附地图缺失或路径无效: {name}")
        assets[f"maps/{name}"] = path
    return assets


def package_utf8_zip(src_dir: Path, zip_path: Path) -> str:
    """全部校验通过后才替换目标，避免向用户留下半成品。"""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=zip_path.parent) as temp:
        candidate = Path(temp) / "candidate.zip"
        _write_verified_zip(src_dir, candidate)
        digest = _compute_sha256(candidate)
        candidate.replace(zip_path)
        return digest


def _write_verified_zip(src_dir: Path, zip_path: Path) -> None:

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(src_dir).as_posix()
            if rel.lower().endswith(".onnx"):
                raise RuntimeError(f"安装包不应包含 ONNX 模型: {rel}")
            info = zipfile.ZipInfo(rel)
            info.compress_type = zipfile.ZIP_STORED if rel.startswith("maps/") else zipfile.ZIP_DEFLATED
            # 若包含非 ASCII 字符则强制置 UTF-8 文件名标志 (bit 11 = 0x800)
            if not rel.isascii():
                info.flag_bits |= 0x800
            st = file_path.stat()
            info.external_attr = (st.st_mode & 0xFFFF) << 16
            zf.writestr(info, file_path.read_bytes())

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC 校验失败: {bad}")
        infos = {i.filename: i for i in zf.infolist()}
        for bat in ("一键启动.bat", "一键更新物价与图标.bat"):
            if bat not in infos:
                raise RuntimeError(f"ZIP 缺少关键启动脚本: {bat}")
            if (infos[bat].flag_bits & 0x800) == 0:
                raise RuntimeError(f"ZIP 中 {bat} 缺少 UTF-8 标志位 (0x800)")
            raw = zf.read(bat)
            if b"\r\n" not in raw or b"\n" in raw.replace(b"\r\n", b""):
                raise RuntimeError(f"{bat} 非纯 CRLF 换行，Windows CMD 可能解析乱码")
        for req_exe in ("tkf-price.exe", "tkf-sync.exe"):
            if req_exe not in infos:
                raise RuntimeError(f"ZIP 缺少核心可执行文件: {req_exe}")
        for required in ("config.default.yaml", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            if required not in infos:
                raise RuntimeError(f"ZIP 缺少必要资源: {required}")

        assets = bundled_maps()
        if {name for name in infos if name.startswith("maps/")} != set(assets):
            raise RuntimeError("ZIP 随附地图清单与索引不一致")
        for name, source in assets.items():
            if hashlib.sha256(zf.read(name)).hexdigest() != _compute_sha256(source):
                raise RuntimeError(f"ZIP 随附地图内容不一致: {name}")


def run_smoke_test(dist_dir: Path) -> None:
    """对打包产物执行端到端离线冒烟验证（含 Qt/OpenCV/ONNXRuntime/RapidOCR 真实组件实例化自检）。"""
    sync_exe = dist_dir / "tkf-sync.exe"
    price_exe = dist_dir / "tkf-price.exe"
    smoke_env = {**os.environ, "PYTHONUTF8": "1", "QT_QPA_PLATFORM": "offscreen"}

    for exe, args in (
        (sync_exe, ["--version"]),
        (sync_exe, ["--help"]),
        (price_exe, ["--version"]),
        (price_exe, ["--self-check"]),
    ):
        proc = subprocess.run(
            [str(exe), *args],
            cwd=str(dist_dir),
            env=smoke_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"冒烟失败: {exe.name} {' '.join(args)} rc={proc.returncode}\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )
        if args == ["--help"] and "中文物价库" not in proc.stdout:
            raise RuntimeError(f"{exe.name} --help 未正确输出 UTF-8 中文帮助")
        first_line = (proc.stdout or proc.stderr).strip().splitlines()
        msg = first_line[0] if first_line else "rc=0"
        print(f"[SMOKE OK] {exe.name} {' '.join(args)} -> {msg}")


def validate_evaluation_assets(manifest: Path, baseline: Path, data_dir: Path) -> None:
    """发布门禁只使用显式提供的本地样本与已校验资源，不自动下载或生成基线。"""
    from tkf_price.data.model_registry import (
        DINOV2_SPEC,
        RAPIDOCR_DET_V4_SPEC,
        RAPIDOCR_REC_V6_SMALL_SPEC,
        RTMDET_4CLS_SPEC,
        verify_model_file,
    )

    if not manifest.is_file() or not baseline.is_file():
        raise RuntimeError("正式识别门禁缺少 manifest 或 baseline")
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise ValueError("manifest 不能为空")
        names: set[str] = set()
        polarities: set[bool] = set()
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("name") or entry["name"] in names:
                raise ValueError("样本名称缺失或重复")
            names.add(entry["name"])
            for field in ("path", "gt_path"):
                path = Path(entry.get(field) or "")
                if not path.is_absolute():
                    path = manifest.parent / path
                if not path.is_file():
                    raise ValueError(f"样本或自动真值文件缺失：{field}")
                if field == "gt_path":
                    truth = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(truth.get("is_negative"), bool) or not isinstance(truth.get("items"), list):
                        raise ValueError("自动真值结构不完整")
                    polarities.add(truth["is_negative"])
        if polarities != {False, True}:
            raise ValueError("正式识别门禁必须同时包含正负样本")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise RuntimeError(f"识别门禁样本无效：{exc}") from exc
    for name in ("tarkov_prices.db", "icon_index.npz", "deep_index.npz"):
        path = data_dir / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"识别门禁缺少本地资源：{name}")
    if not (data_dir / "icons").is_dir() or not any((data_dir / "icons").iterdir()):
        raise RuntimeError("识别门禁缺少本地图标目录")
    for spec in (DINOV2_SPEC, RTMDET_4CLS_SPEC, RAPIDOCR_DET_V4_SPEC, RAPIDOCR_REC_V6_SMALL_SPEC):
        if not verify_model_file(data_dir / "models" / spec.filename, spec):
            raise RuntimeError(f"识别门禁模型缺失或摘要不符：{spec.filename}")


def run_recognition_gate(manifest: Path, baseline: Path, data_dir: Path, report_dir: Path) -> dict:
    """运行当前源码的真实 E2E 识别，并核验新生成的门禁产物。"""
    from auto_gt_scorer import compare_reports

    validate_evaluation_assets(manifest, baseline, data_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    fresh_report = Path(tempfile.mkdtemp(prefix="recognition_", dir=report_dir))
    command = [sys.executable, str(ROOT_DIR / "scripts" / "eval_all_cases.py"),
               "--manifest", str(manifest.resolve()), "--baseline", str(baseline.resolve()),
               "--data-dir", str(data_dir.resolve()), "--out-dir", str(fresh_report),
               "--state-gate-mode", "e2e", "--detector", "rtmdet", "--no-renders", "--cold-start-check"]
    try:
        proc = subprocess.run(command, cwd=str(ROOT_DIR), check=False, timeout=1800)
        if proc.returncode != 0:
            raise RuntimeError(f"识别门禁未通过 (rc={proc.returncode})")
        gate = json.loads((fresh_report / "regression_gate.json").read_text(encoding="utf-8"))
        score = json.loads((fresh_report / "price_score_e2e.json").read_text(encoding="utf-8"))
        base_score = json.loads(baseline.read_text(encoding="utf-8"))
        checked = compare_reports(base_score, score)
        if gate.get("passed") is not True or not checked["passed"] or score.get("run_kind") != "regression":
            raise RuntimeError(f"识别门禁证据无效：{checked['reasons']}")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"识别门禁未取得有效证据：{exc}") from exc
    return {"passed": True, "manifest_sha256": _compute_sha256(manifest),
            "baseline_sha256": _compute_sha256(baseline), "report_dir": str(fresh_report)}


def build_release(
    output_zip: Path,
    work_dir: Path | None = None,
    pyinstaller_exe: str | None = None,
    smoke_test: bool = False,
    *,
    eval_manifest: Path | None = None,
    eval_baseline: Path | None = None,
    eval_data_dir: Path | None = None,
    local_trial: bool = False,
) -> tuple[Path, str]:
    """执行完整瘦身构建并输出 `(zip_path, sha256)`。"""
    if local_trial:
        if "trial" not in output_zip.stem.lower():
            raise RuntimeError("本地试跑产物文件名必须包含 trial")
    elif eval_manifest is None or eval_baseline is None or eval_data_dir is None:
        raise RuntimeError("正式构建必须提供识别门禁 manifest、baseline 和本地资源目录")
    pyi = pyinstaller_exe or shutil.which("pyinstaller")
    if not pyi:
        cand = Path(sys.executable).parent / ("pyinstaller.exe" if os.name == "nt" else "pyinstaller")
        if cand.exists():
            pyi = str(cand)
    if not pyi:
        raise RuntimeError("未找到 pyinstaller，请先执行 `uv pip install pyinstaller`")

    cleanup_tmp = work_dir is None
    tmp_root = Path(tempfile.mkdtemp(prefix="tkf_build_")) if work_dir is None else Path(work_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        recognition_gate = None
        if not local_trial:
            assert eval_manifest is not None and eval_baseline is not None and eval_data_dir is not None
            recognition_gate = run_recognition_gate(eval_manifest, eval_baseline, eval_data_dir, tmp_root / "evaluation")
        spec_path = tmp_root / "tkf_price_slim.spec"
        spec_path.write_text(render_pyinstaller_spec(ROOT_DIR), encoding="utf-8")
        dist_root = tmp_root / "dist"
        build_root = tmp_root / "build"

        cmd = [
            pyi,
            "--noconfirm",
            "--clean",
            "--distpath",
            str(dist_root),
            "--workpath",
            str(build_root),
            str(spec_path),
        ]
        print("[BUILD] Running:", " ".join(cmd))
        proc = subprocess.run(cmd, cwd=str(ROOT_DIR), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"PyInstaller 构建失败 (rc={proc.returncode})")

        bundle_dir = dist_root / "tkf-price"
        for required in ("config.default.yaml", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            shutil.copy2(ROOT_DIR / required, bundle_dir / required)
        shutil.copy2(ROOT_DIR / "config.default.yaml", bundle_dir / "config.yaml")
        shutil.copy2(ROOT_DIR / "一键启动.bat", bundle_dir / "一键启动.bat")
        shutil.copy2(ROOT_DIR / "一键更新物价与图标.bat", bundle_dir / "一键更新物价与图标.bat")
        for name, source in bundled_maps().items():
            destination = bundle_dir / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        build_info = {"run_kind": "local_trial" if local_trial else "verified_release",
                      "recognition_gate_passed": recognition_gate is not None}
        if recognition_gate is not None:
            build_info.update({key: recognition_gate[key] for key in ("manifest_sha256", "baseline_sha256")})
        (bundle_dir / "build_info.json").write_text(json.dumps(build_info, indent=2) + "\n", encoding="utf-8")

        unpacked_bytes = sum(f.stat().st_size for f in bundle_dir.rglob("*") if f.is_file())
        print(f"[BUILD] Unpacked bundle size: {unpacked_bytes / 1e6:.2f} MB ({bundle_dir})")

        if smoke_test or not local_trial:
            run_smoke_test(bundle_dir)
            # 清理冒烟自检期间产生的临时日志目录，确保发布 ZIP 100% 干净零残留
            shutil.rmtree(bundle_dir / "data", ignore_errors=True)

        sha256 = package_utf8_zip(bundle_dir, output_zip)
        zip_bytes = output_zip.stat().st_size
        print(f"[PACK OK] {output_zip} | {zip_bytes:,} bytes ({zip_bytes / 1e6:.2f} MB) | SHA-256={sha256}")
        return output_zip, sha256
    finally:
        if cleanup_tmp:
            shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="构建 tkf-price Windows 瘦身独立版 ZIP")
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "tkf-price-windows-x64.zip",
        help="输出 ZIP 路径",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="临时构建目录（默认自动创建并在结束后清理）",
    )
    p.add_argument(
        "--pyinstaller",
        type=str,
        default=None,
        help="指定 pyinstaller 可执行文件路径",
    )
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="打包前执行 tkf-price.exe / tkf-sync.exe 离线冒烟测试",
    )
    p.add_argument("--eval-manifest", type=Path, help="正式发布识别门禁的自动真值样本清单")
    p.add_argument("--eval-baseline", type=Path, help="对应样本与版本的基线评分报告")
    p.add_argument("--eval-data-dir", type=Path, help="本地数据库、索引、图标和已校验模型目录")
    p.add_argument("--local-trial", action="store_true", help="明确跳过发布识别门禁，仅生成带 trial 名称的本地试跑包")
    args = p.parse_args(argv)
    build_release(
        output_zip=args.output,
        work_dir=args.work_dir,
        pyinstaller_exe=args.pyinstaller,
        smoke_test=args.smoke_test,
        eval_manifest=args.eval_manifest,
        eval_baseline=args.eval_baseline,
        eval_data_dir=args.eval_data_dir,
        local_trial=args.local_trial,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
