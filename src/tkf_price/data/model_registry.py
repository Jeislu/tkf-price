"""统一 ONNX 模型注册与安全分发模块（SHA-256 强校验 + 官方直连/国内镜像自动容灾）。

确保所有 Windows 用户在运行 `tkf-sync` 或 `.exe` 热更新后都能在 `data/models/` 中统一托管并校验
全部核心 ONNX 视觉与 OCR 模型（RTMDet-tiny / DINOv2-Small / RapidOCR PP-OCRv4 Det + PP-OCRv6 Rec），
避免版本更新覆盖 `_internal/` 后丢失模型或弱网静默退化。
"""

from __future__ import annotations

import hashlib
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import httpx

from tkf_price import __version__

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """单个托管 ONNX 模型的元数据与完整性约束。"""

    key: str
    filename: str
    sha256: str
    min_bytes: int
    urls: tuple[str, ...]
    description: str


DINOV2_SPEC = ModelSpec(
    key="dinov2_small_q8",
    filename="dinov2_small_q8.onnx",
    sha256="7cfc69bd1874d20b9dbecdab057f21aeac7b90c2f560bd0fb66af86c78024f62",
    min_bytes=10 * 1024 * 1024,
    urls=(
        "https://hf-mirror.com/onnx-community/dinov2-small-ONNX/resolve/main/onnx/model_quantized.onnx",
        "https://huggingface.co/onnx-community/dinov2-small-ONNX/resolve/main/onnx/model_quantized.onnx",
    ),
    description="DINOv2-Small INT8 深度视觉特征模型 (~23MB)",
)

RTMDET_4CLS_SPEC = ModelSpec(
    key="rtmdet_tiny_tarkov_4cls",
    filename="rtmdet_tiny_tarkov_4cls.onnx",
    sha256="6ff193154e23767df6ed9a7a075be8fdf8b2a0481a5a044d7056d3afdc47ff02",
    min_bytes=2_000_000,
    urls=(
        "https://github.com/Jeislu/tkf-price/releases/download/models-v2/rtmdet_tiny_tarkov_4cls.onnx",
        "https://ghfast.top/https://github.com/Jeislu/tkf-price/releases/download/models-v2/rtmdet_tiny_tarkov_4cls.onnx",
        "https://gh-proxy.com/https://github.com/Jeislu/tkf-price/releases/download/models-v2/rtmdet_tiny_tarkov_4cls.onnx",
    ),
    description="RTMDet-tiny Apache-2.0 塔科夫四类检测模型（物品格/弹窗/检视窗/简称文本框，FP32 ~22MB）",
)

RAPIDOCR_DET_V4_SPEC = ModelSpec(
    key="rapidocr_ppocrv4_det_mobile",
    filename="ch_PP-OCRv4_det_mobile.onnx",
    sha256="d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
    min_bytes=2_000_000,
    urls=(
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx",
        "https://github.com/Jeislu/tkf-price/releases/download/models-v2/ch_PP-OCRv4_det_mobile.onnx",
        "https://ghfast.top/https://github.com/Jeislu/tkf-price/releases/download/models-v2/ch_PP-OCRv4_det_mobile.onnx",
        "https://gh-proxy.com/https://github.com/Jeislu/tkf-price/releases/download/models-v2/ch_PP-OCRv4_det_mobile.onnx",
    ),
    description="RapidOCR PP-OCRv4 Mobile 文本检测模型 (Apache-2.0, ~4.7MB)",
)

RAPIDOCR_REC_V6_SMALL_SPEC = ModelSpec(
    key="rapidocr_ppocrv6_rec_small",
    filename="PP-OCRv6_rec_small.onnx",
    sha256="6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    min_bytes=10_000_000,
    urls=(
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
        "https://github.com/Jeislu/tkf-price/releases/download/models-v2/PP-OCRv6_rec_small.onnx",
        "https://ghfast.top/https://github.com/Jeislu/tkf-price/releases/download/models-v2/PP-OCRv6_rec_small.onnx",
        "https://gh-proxy.com/https://github.com/Jeislu/tkf-price/releases/download/models-v2/PP-OCRv6_rec_small.onnx",
    ),
    description="RapidOCR PP-OCRv6 Small 中英数文本识别模型 (Apache-2.0, ~21MB)",
)

YOLO_GRID_SPEC = ModelSpec(
    key="yolo11n_tarkov_grid",
    filename="yolo11n_tarkov_grid.onnx",
    sha256="33f941e7952e004ff73801a2a7d6970fd96ba2feb029438a03a78f54ea7f7df0",
    min_bytes=1_000_000,
    urls=(
        "https://github.com/Jeislu/tkf-price/releases/download/models-v1/yolo11n_tarkov_grid.onnx",
        "https://ghfast.top/https://github.com/Jeislu/tkf-price/releases/download/models-v1/yolo11n_tarkov_grid.onnx",
        "https://gh-proxy.com/https://github.com/Jeislu/tkf-price/releases/download/models-v1/yolo11n_tarkov_grid.onnx",
    ),
    description="[Legacy] YOLO11n ONNX 塔科夫物品格检测模型（已由 Apache-2.0 RTMDet-tiny 取代）",
)

MODEL_SPECS: dict[str, ModelSpec] = {
    DINOV2_SPEC.key: DINOV2_SPEC,
    RTMDET_4CLS_SPEC.key: RTMDET_4CLS_SPEC,
    RAPIDOCR_DET_V4_SPEC.key: RAPIDOCR_DET_V4_SPEC,
    RAPIDOCR_REC_V6_SMALL_SPEC.key: RAPIDOCR_REC_V6_SMALL_SPEC,
    YOLO_GRID_SPEC.key: YOLO_GRID_SPEC,
}


def compute_file_sha256(path: Path) -> str:
    """流式计算本地文件 SHA-256 十六进制摘要。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(262144), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_model_file(path: Path, spec: ModelSpec) -> bool:
    """校验模型文件存在、大小合法且 SHA-256 完整匹配。"""
    try:
        if not path.exists() or path.stat().st_size < spec.min_bytes:
            return False
        if not spec.sha256:
            return True
        return compute_file_sha256(path) == spec.sha256.lower()
    except OSError:
        return False


def _try_adopt_local_seed(
    spec: ModelSpec,
    model_path: Path,
    seed_dirs: tuple[Path, ...],
) -> bool:
    """若本地旧目录（如 rapidocr/models）已存在通过 SHA-256 校验的同名权重，原子迁移至统一模型目录免重复下载。"""
    for seed_dir in seed_dirs:
        try:
            cand = Path(seed_dir) / spec.filename
            if not cand.exists() or cand.resolve() == model_path.resolve():
                continue
            if not verify_model_file(cand, spec):
                continue
            tmp_path = model_path.with_suffix(".onnx.seed.tmp")
            shutil.copy2(cand, tmp_path)
            if verify_model_file(tmp_path, spec):
                tmp_path.replace(model_path)
                logger.info("已从本地缓存迁移并通过 SHA-256 校验: %s -> %s", cand, model_path)
                return True
            tmp_path.unlink(missing_ok=True)
        except OSError:
            continue
    return False


def ensure_model(
    spec: ModelSpec,
    models_dir: Path,
    timeout_sec: float = 120.0,
    seed_dirs: tuple[Path, ...] = (),
) -> Path | None:
    """确保指定 ONNX 模型在本地存在且通过 SHA-256 完整性校验；缺失或损坏则先尝试迁移本地已校验缓存，再按镜像优先级下载。"""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / spec.filename
    if verify_model_file(model_path, spec):
        return model_path
    if seed_dirs and _try_adopt_local_seed(spec, model_path, seed_dirs):
        return model_path

    had_existing_size_ok = False
    try:
        if model_path.exists():
            had_existing_size_ok = model_path.stat().st_size >= spec.min_bytes
            if had_existing_size_ok and spec.sha256:
                logger.warning(
                    "本地模型 %s SHA-256 与官方清单不一致，将尝试重新下载校验版本",
                    model_path.name,
                )
    except OSError:
        pass

    tmp_path = model_path.with_suffix(".onnx.tmp")
    headers = {"User-Agent": f"tkf-price-overlay/{__version__}"}
    for url in spec.urls:
        try:
            logger.info("正在下载 %s: %s", spec.description, url)
            digest = hashlib.sha256()
            written = 0
            timeout_cfg = httpx.Timeout(timeout_sec, connect=min(10.0, float(timeout_sec)))
            with httpx.Client(headers=headers, follow_redirects=True, timeout=timeout_cfg) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=131072):
                            if chunk:
                                fh.write(chunk)
                                digest.update(chunk)
                                written += len(chunk)
            if written < spec.min_bytes:
                raise ValueError(f"文件体积异常 ({written} < {spec.min_bytes})")
            actual_sha = digest.hexdigest().lower()
            if spec.sha256 and actual_sha != spec.sha256.lower():
                raise ValueError(
                    f"SHA-256 校验不通过 (expected={spec.sha256[:12]}..., actual={actual_sha[:12]}...)"
                )
            tmp_path.replace(model_path)
            logger.info(
                "%s 下载并通过 SHA-256 校验 (%.1f MB) -> %s",
                spec.key,
                written / 1e6,
                model_path,
            )
            return model_path
        except Exception as exc:
            logger.warning("从 %s 下载 %s 失败，尝试下一镜像: %s", url, spec.key, exc)
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    if had_existing_size_ok and model_path.exists():
        if spec.sha256 and not verify_model_file(model_path, spec):
            logger.warning(
                "本地模型 %s 未通过 SHA-256 完整性校验且镜像不可达，拒绝加载并隔离损坏文件",
                model_path.name,
            )
            try:
                model_path.unlink()
            except OSError:
                pass
            return None
        logger.warning("离线无法更新 %s，暂时沿用本地已有文件", model_path.name)
        return model_path
    logger.warning("未能下载 %s，将自动降级运行", spec.key)
    return None


def _default_rapidocr_seed_dirs() -> tuple[Path, ...]:
    """定位 rapidocr 包自带默认 models/ 目录，用于在首次迁移到 data/models/ 时免重复下载。"""
    try:
        import rapidocr

        ro_file = getattr(rapidocr, "__file__", None)
        if ro_file:
            cand = Path(ro_file).resolve().parent / "models"
            if cand.is_dir():
                return (cand,)
    except Exception:
        pass
    return ()


def ensure_dinov2_model(models_dir: Path, timeout_sec: float = 120.0) -> Path | None:
    """确保本地存在通过 SHA-256 校验的 DINOv2-Small INT8 ONNX 模型。"""
    return ensure_model(DINOV2_SPEC, models_dir, timeout_sec=timeout_sec)


def ensure_rtmdet_grid_model(models_dir: Path, timeout_sec: float = 120.0) -> Path | None:
    """确保本地存在通过 SHA-256 校验的 Apache-2.0 RTMDet-tiny 四类检测 ONNX 模型。"""
    return ensure_model(RTMDET_4CLS_SPEC, models_dir, timeout_sec=timeout_sec)


def ensure_rapidocr_det_model(
    models_dir: Path,
    timeout_sec: float = 90.0,
    seed_dirs: tuple[Path, ...] | None = None,
) -> Path | None:
    """确保本地 `data/models/` 存在通过 SHA-256 校验的 RapidOCR PP-OCRv4 Mobile 检测 ONNX 模型。"""
    seeds = _default_rapidocr_seed_dirs() if seed_dirs is None else seed_dirs
    return ensure_model(RAPIDOCR_DET_V4_SPEC, models_dir, timeout_sec=timeout_sec, seed_dirs=seeds)


def ensure_rapidocr_rec_model(
    models_dir: Path,
    timeout_sec: float = 120.0,
    seed_dirs: tuple[Path, ...] | None = None,
) -> Path | None:
    """确保本地 `data/models/` 存在通过 SHA-256 校验的 RapidOCR PP-OCRv6 Small 识别 ONNX 模型。"""
    seeds = _default_rapidocr_seed_dirs() if seed_dirs is None else seed_dirs
    return ensure_model(RAPIDOCR_REC_V6_SMALL_SPEC, models_dir, timeout_sec=timeout_sec, seed_dirs=seeds)


def ensure_rapidocr_models(
    models_dir: Path,
    timeout_sec: float = 120.0,
    seed_dirs: tuple[Path, ...] | None = None,
) -> tuple[Path | None, Path | None]:
    """统一校验并确保 RapidOCR 检测与识别模型落盘至 `data/models/`（防止 `.exe` 更新丢失模型）。"""
    seeds = _default_rapidocr_seed_dirs() if seed_dirs is None else seed_dirs
    det_path = ensure_rapidocr_det_model(models_dir, timeout_sec=min(timeout_sec, 90.0), seed_dirs=seeds)
    rec_path = ensure_rapidocr_rec_model(models_dir, timeout_sec=timeout_sec, seed_dirs=seeds)
    return det_path, rec_path


def ensure_yolo_grid_model(models_dir: Path, timeout_sec: float = 120.0) -> Path | None:
    """[Legacy] 兼容旧版调用入口；新安装请优先使用 `ensure_rtmdet_grid_model`。"""
    return ensure_model(YOLO_GRID_SPEC, models_dir, timeout_sec=timeout_sec)
