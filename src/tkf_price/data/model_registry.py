"""统一 ONNX 模型注册与安全分发模块（SHA-256 强校验 + 官方直连/国内镜像自动容灾）。

确保所有 Windows 用户在运行 `tkf-sync` 或热更新后都能自动获取并校验全部视觉模型，
避免 `data/models/*.onnx` 未随 git 分发导致静默退化（如丢失 YOLO11n 检测器）。
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx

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


def ensure_model(
    spec: ModelSpec,
    models_dir: Path,
    timeout_sec: float = 120.0,
) -> Path | None:
    """确保指定 ONNX 模型在本地存在且通过 SHA-256 完整性校验；缺失或损坏则自动按镜像优先级下载。"""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / spec.filename
    if verify_model_file(model_path, spec):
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
    headers = {"User-Agent": "tkf-price-overlay/0.4"}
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


def ensure_dinov2_model(models_dir: Path, timeout_sec: float = 120.0) -> Path | None:
    """确保本地存在通过 SHA-256 校验的 DINOv2-Small INT8 ONNX 模型。"""
    return ensure_model(DINOV2_SPEC, models_dir, timeout_sec=timeout_sec)


def ensure_rtmdet_grid_model(models_dir: Path, timeout_sec: float = 120.0) -> Path | None:
    """确保本地存在通过 SHA-256 校验的 Apache-2.0 RTMDet-tiny 四类检测 ONNX 模型。"""
    return ensure_model(RTMDET_4CLS_SPEC, models_dir, timeout_sec=timeout_sec)


def ensure_yolo_grid_model(models_dir: Path, timeout_sec: float = 120.0) -> Path | None:
    """[Legacy] 兼容旧版调用入口；新安装请优先使用 `ensure_rtmdet_grid_model`。"""
    return ensure_model(YOLO_GRID_SPEC, models_dir, timeout_sec=timeout_sec)
