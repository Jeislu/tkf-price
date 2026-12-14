"""v0.7.0 回归测试：RapidOCR 模型统一安全托管、本地缓存原子迁移、包体瘦身过滤与工程清理。"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
from pathlib import Path

import pytest

from tkf_price import __version__
from tkf_price.data.model_registry import (
    MODEL_SPECS,
    RAPIDOCR_DET_V4_SPEC,
    RAPIDOCR_REC_V6_SMALL_SPEC,
    ModelSpec,
    ensure_model,
    verify_model_file,
)


def _load_build_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_windows_release.py"
    spec = importlib.util.spec_from_file_location("build_windows_release", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rapidocr_specs_registered_with_multi_mirrors_and_sha256() -> None:
    """RapidOCR 检测与识别模型必须已纳入 ModelRegistry，具备完整 64 位 SHA-256 与官方+镜像容灾列表。"""
    assert RAPIDOCR_DET_V4_SPEC.key in MODEL_SPECS
    assert RAPIDOCR_REC_V6_SMALL_SPEC.key in MODEL_SPECS

    for spec in (RAPIDOCR_DET_V4_SPEC, RAPIDOCR_REC_V6_SMALL_SPEC):
        assert len(spec.sha256) == 64
        assert spec.filename.endswith(".onnx")
        assert len(spec.urls) >= 3
        assert any("modelscope.cn" in u for u in spec.urls)
        assert any("github.com/Jeislu/tkf-price/releases/download/models-v2/" in u for u in spec.urls)


def test_model_registry_local_seed_adoption_and_tamper_rejection(tmp_path: Path) -> None:
    """本地旧缓存目录命中 SHA-256 一致的权重时零流量原子迁移；篡改文件必须拒收。"""
    payload = b"verified-onnx-payload-" * 100
    sha = hashlib.sha256(payload).hexdigest()
    spec = ModelSpec(
        key="test_seed_model",
        filename="sample_model.onnx",
        sha256=sha,
        min_bytes=100,
        urls=(),
        description="test",
    )

    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    target_dir = tmp_path / "models"

    # 1) 损坏/篡改种子绝不能迁移
    (seed_dir / spec.filename).write_bytes(b"corrupted-payload-" * 100)
    assert ensure_model(spec, target_dir, seed_dirs=(seed_dir,)) is None
    assert not (target_dir / spec.filename).exists()

    # 2) 合法 SHA-256 种子零网络原子迁移至 target_dir
    (seed_dir / spec.filename).write_bytes(payload)
    adopted = ensure_model(spec, target_dir, seed_dirs=(seed_dir,))
    assert adopted == target_dir / spec.filename
    assert verify_model_file(adopted, spec) is True


def test_ocr_engine_models_dir_passes_verified_paths_and_model_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """OcrEngine 指定 models_dir 时，必须透传 Global.model_root_dir 与已校验的 Det/Rec.model_path。"""
    import rapidocr

    import tkf_price.data.model_registry as reg
    from tkf_price.vision.ocr_engine import OcrEngine

    det_file = tmp_path / "ch_PP-OCRv4_det_mobile.onnx"
    rec_file = tmp_path / "PP-OCRv6_rec_small.onnx"
    det_file.write_bytes(b"det")
    rec_file.write_bytes(b"rec")

    monkeypatch.setattr(reg, "ensure_rapidocr_det_model", lambda *a, **kw: det_file)
    monkeypatch.setattr(reg, "ensure_rapidocr_rec_model", lambda *a, **kw: rec_file)

    captured: list[dict] = []

    class _FakeRapidOCR:
        def __init__(self, params=None):
            captured.append(dict(params or {}))
            self.text_det = object()
            self.text_rec = object()

        def __call__(self, img, use_det=True, use_cls=False, use_rec=True):
            return type("Res", (), {"txts": (), "scores": (), "boxes": None})()

    monkeypatch.setattr(rapidocr, "RapidOCR", _FakeRapidOCR)
    ocr = OcrEngine(enabled=True, models_dir=tmp_path)
    ocr.warm_up()
    assert ocr._init_failed is False
    assert len(captured) == 1
    p = captured[0]
    assert p["Global.model_root_dir"] == str(tmp_path)
    assert p["Det.model_path"] == str(det_file)
    assert p["Rec.model_path"] == str(rec_file)
    assert p["Det.limit_type"] == "max"
    assert p["Det.limit_side_len"] == 1280


def test_slim_release_packager_filters_and_spec_rendering(tmp_path: Path) -> None:
    """瘦身打包过滤规则必须剔除无用 Qt/FFmpeg/缓存 ONNX，但严格保留核心运行文件。"""
    mod = _load_build_script_module()

    # 必须剔除的冗余产物
    assert mod.should_drop_artifact("PySide6/opengl32sw.dll") is True
    assert mod.should_drop_artifact("PySide6/resources/icudtl.dat") is True
    assert mod.should_drop_artifact("PySide6/Qt6Quick.dll") is True
    assert mod.should_drop_artifact("PySide6/Qt6QmlModels.dll") is True
    assert mod.should_drop_artifact("PySide6/qml/QtQuick/qmldir") is True
    assert mod.should_drop_artifact("PySide6/translations/qtbase_fr.qm") is True
    assert mod.should_drop_artifact("cv2/opencv_videoio_ffmpeg4120_64.dll") is True
    assert mod.should_drop_artifact("rapidocr/models/PP-OCRv6_rec_small.onnx") is True
    assert mod.should_drop_artifact("rapidocr/inference_engine/pytorch/main.py") is True

    # 必须严格保留的核心运行文件
    assert mod.should_drop_artifact("PySide6/Qt6Core.dll") is False
    assert mod.should_drop_artifact("PySide6/Qt6Gui.dll") is False
    assert mod.should_drop_artifact("PySide6/Qt6Widgets.dll") is False
    assert mod.should_drop_artifact("PySide6/plugins/platforms/qwindows.dll") is False
    assert mod.should_drop_artifact("PySide6/plugins/platforms/qoffscreen.dll") is False
    assert mod.should_drop_artifact("PySide6/plugins/imageformats/qjpeg.dll") is False
    assert mod.should_drop_artifact("PySide6/translations/qtbase_zh_CN.qm") is False
    assert mod.should_drop_artifact("cv2/cv2.pyd") is False
    assert mod.should_drop_artifact("rapidocr/config.yaml") is False
    assert mod.should_drop_artifact("rapidocr/default_models.yaml") is False
    assert mod.should_drop_artifact("onnxruntime/capi/onnxruntime.dll") is False

    # spec 生成包含 MERGE 共享 _internal 与双 EXE
    spec_text = mod.render_pyinstaller_spec(tmp_path)
    assert "MERGE(" in spec_text
    assert 'name="tkf-price"' in spec_text
    assert 'name="tkf-sync"' in spec_text


def test_dynamic_user_agents_and_cli_version_flags() -> None:
    """核心客户端 User-Agent 与命令行 --version 必须随 __version__ 动态同步。"""
    from tkf_price.cli.sync import build_parser as sync_parser
    from tkf_price.config import DataConfig
    from tkf_price.data.tarkov_api import TarkovApiClient

    client = TarkovApiClient(DataConfig())
    assert __version__ in client._headers["User-Agent"]

    sp = sync_parser()
    version_actions = [a for a in sp._actions if "--version" in a.option_strings]
    assert len(version_actions) == 1
    assert __version__ in str(version_actions[0].version)


@pytest.mark.parametrize(("arg", "stream", "code", "expected"), [
    ("--help", "stdout", 0, "中文物价库"),
    ("--未知参数", "stderr", 2, "--未知参数"),
])
def test_sync_redirected_output_keeps_chinese_on_legacy_code_pages(monkeypatch, arg, stream, code, expected):
    from tkf_price.cli.sync import main

    raw = io.BytesIO()
    with io.TextIOWrapper(raw, encoding="cp1252", errors="strict") as output, monkeypatch.context() as patch:
        patch.setattr(sys, stream, output)
        with pytest.raises(SystemExit) as exc:
            main([arg])
        output.flush()
        assert exc.value.code == code
        assert expected in raw.getvalue().decode("utf-8")
