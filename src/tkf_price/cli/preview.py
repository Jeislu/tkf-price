"""命令行工具 `tkf-preview`：离线截图识别测试与可视化标注预览（macOS / Windows 通用）。"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from tkf_price.capture.replay_capture import ImageReplayCaptureBackend
from tkf_price.config import AppConfig, load_config
from tkf_price.data.deep_embedder import DINOV2_MODEL_FILENAME, DeepVisualIndex
from tkf_price.data.icon_index import IconIndex
from tkf_price.data.price_db import PriceDatabase
from tkf_price.models import OverlayTag, RegionValueSummary
from tkf_price.overlay.annotator import render_tags_on_bgr
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _launch_gui_preview(
    bgr_frame: np.ndarray,
    tags: list[OverlayTag],
    cfg: AppConfig,
    cell_px: float,
    debug_boxes: bool,
    region_summaries: list[RegionValueSummary] | None = None,
) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPainter, QPixmap
    from PySide6.QtWidgets import QApplication, QWidget

    from tkf_price.overlay.renderer import paint_overlay_tags, paint_region_summaries

    class PreviewWindow(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("塔科夫物价悬浮窗 - 离线截图预览")
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(qimg)
            self.resize(min(w, 1600), min(h, 960))

        def paintEvent(self, event) -> None:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            sx = self.width() / float(self._pixmap.width())
            sy = self.height() / float(self._pixmap.height())
            scale = min(sx, sy)
            ox = (self.width() - self._pixmap.width() * scale) / 2.0
            oy = (self.height() - self._pixmap.height() * scale) / 2.0

            painter.fillRect(self.rect(), Qt.GlobalColor.black)
            painter.translate(ox, oy)
            painter.scale(scale, scale)
            painter.drawPixmap(0, 0, self._pixmap)
            paint_overlay_tags(
                painter=painter,
                tags=tags,
                display_cfg=cfg.display,
                cell_px=cell_px,
                debug_boxes=debug_boxes,
            )
            if region_summaries:
                paint_region_summaries(
                    painter=painter,
                    summaries=region_summaries,
                    display_cfg=cfg.display,
                    cell_px=cell_px,
                )
            painter.end()

    app = QApplication(sys.argv)
    win = PreviewWindow()
    win.show()
    app.exec()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="对本地塔科夫截图运行完整视觉识别与价签标注")
    p.add_argument("--image", required=True, help="输入截图路径（PNG / JPG）")
    p.add_argument("--out", default=None, help="保存标注结果 PNG 路径")
    p.add_argument("--config", default=None, help="自定义 config.yaml 路径")
    p.add_argument("--mode", choices=["pve"], default="pve", help=argparse.SUPPRESS)
    p.add_argument("--scan-mode", choices=["hotkey", "auto"], default="hotkey", help="扫描模式（默认 hotkey 高精度模式）")
    p.add_argument("--no-ocr", action="store_true", help="禁用 OCR，仅测试图标匹配")
    p.add_argument("--debug", action="store_true", help="显示调试边界框与识别来源/置信度")
    p.add_argument("--gui", action="store_true", help="打开 PySide6 可视化预览窗口")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    data_dir = cfg.data.resolved_data_dir()
    db = PriceDatabase(
        data_dir / "tarkov_prices.db",
        flea_deduct_fee=cfg.data.flea_deduct_fee,
        intel_center_level=cfg.data.intel_center_level,
        hideout_management_level=cfg.data.hideout_management_level,
    )
    icon_index = IconIndex.load(data_dir / "icon_index.npz")
    deep_index = DeepVisualIndex.load(
        data_dir / "deep_index.npz",
        data_dir / "models" / DINOV2_MODEL_FILENAME,
    )

    if db.item_count == 0 or icon_index.total_indexed == 0:
        logger.error("本地物价库或视觉索引尚未构建，请先运行: uv run tkf-sync")
        return 1

    # 离线单图预览跳过多帧稳定等待、状态门控与单帧 OCR 上限
    cfg.vision.stable_frames_required = 1
    cfg.vision.max_ocr_per_frame = 0
    pipeline = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=icon_index,
        deep_index=deep_index,
        ocr=OcrEngine(enabled=not args.no_ocr, models_dir=data_dir / "models"),
        skip_state_gate=True,
    )

    cap = ImageReplayCaptureBackend(args.image)
    grab = cap.grab()
    if args.scan_mode == "auto":
        out = pipeline.process_frame(grab.frame_bgr)
    else:
        out = pipeline.scan_snapshot_high_precision(grab.frame_bgr)

    logger.info(
        "识别完成：格距=%.1fpx，检测到 %d 个物品，渲染 %d 个价签，耗时 %.1f ms",
        out.cell_px,
        len(out.results),
        len(out.tags),
        out.elapsed_ms,
    )
    for idx, rec in enumerate(out.results, 1):
        name = rec.item.name if rec.item else "<未识别>"
        price = rec.item.best_price if rec.item else 0
        src = rec.item.best_source.value if rec.item else "-"
        logger.info(
            "  [%02d] (%dx%d @ %d,%d) %-22s | %7d₽ (%s) | via=%-8s conf=%.2f%s",
            idx,
            rec.cell.cols,
            rec.cell.rows,
            rec.cell.x,
            rec.cell.y,
            name[:22],
            price,
            src,
            rec.matched_via,
            rec.confidence,
            " [低置信度]" if rec.is_low_confidence else "",
        )

    if args.out:
        annotated = render_tags_on_bgr(
            grab.frame_bgr,
            out.tags,
            cfg.display,
            cell_px=out.cell_px,
            debug_boxes=args.debug,
            region_summaries=out.region_summaries,
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", annotated)
        if ok:
            out_path.write_bytes(buf.tobytes())
            logger.info("已输出标注截图: %s", out_path)

    if args.gui:
        _launch_gui_preview(
            grab.frame_bgr,
            out.tags,
            cfg,
            out.cell_px,
            args.debug,
            region_summaries=out.region_summaries,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
