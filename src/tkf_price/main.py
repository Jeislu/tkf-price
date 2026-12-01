"""主程序入口 `tkf-price`：Windows 实机混合识别悬浮窗运行时。"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtWidgets import QApplication

from tkf_price.capture.base import CaptureBackend
from tkf_price.config import AppConfig, load_config
from tkf_price.data.icon_index import IconIndex
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import TarkovApiClient
from tkf_price.overlay.renderer import PriceOverlayWindow
from tkf_price.overlay.tray import TrayController
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import FrameOutput, HybridVisionPipeline

logger = logging.getLogger(__name__)


def _configure_logging(log_dir: Path) -> None:
    """同时支持命令行输出与 Windows --windowed 打包版滚动日志文件（避免 stdout=None 丢失报错）。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            log_dir / "tkf_price.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
    ]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


class VisionWorker(QObject):
    """在独立后台线程运行截屏与视觉管线，确保 Qt UI 主线程零阻塞且全程线程安全。"""

    frame_ready = Signal(object, object)  # (WindowRect | None, FrameOutput | None)

    def __init__(
        self,
        cfg: AppConfig,
        capture: CaptureBackend,
        pipeline: HybridVisionPipeline,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.capture = capture
        self.pipeline = pipeline
        self._paused = False
        self._pending_reset = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
            if paused:
                self._pending_reset = True

    def request_reset(self) -> None:
        """跨线程安全请求清空视觉缓存（由工作线程在下一轮安全执行，杜绝并发修改字典）。"""
        with self._lock:
            self._pending_reset = True

    def stop(self) -> None:
        self._stop_event.set()

    def run_loop(self) -> None:
        logger.info("视觉识别后台线程已启动")
        while not self._stop_event.is_set():
            with self._lock:
                paused = self._paused
                need_reset = self._pending_reset
                self._pending_reset = False

            if need_reset:
                self.pipeline.reset()

            if paused:
                self.frame_ready.emit(None, None)
                self._stop_event.wait(0.25)
                continue

            try:
                grab = self.capture.grab()
            except Exception as exc:
                logger.warning("截屏异常，临时清空叠加层: %s", exc)
                self.pipeline.reset()
                self.frame_ready.emit(None, None)
                self._stop_event.wait(0.5)
                continue

            if grab is None or not grab.window_rect.is_foreground or grab.frame_bgr.size == 0:
                self.pipeline.reset()
                self.frame_ready.emit(grab.window_rect if grab else None, None)
                self._stop_event.wait(1.0 / max(1.0, self.cfg.vision.idle_fps))
                continue

            try:
                out = self.pipeline.process_frame(
                    bgr_frame=grab.frame_bgr,
                    cursor_pos=grab.cursor_rel_pos,
                    force_hover_scan=grab.manual_hotkey_pressed,
                )
            except Exception as exc:
                logger.exception("单帧视觉处理异常，自动跳过并保持运行: %s", exc)
                self._stop_event.wait(0.25)
                continue

            self.frame_ready.emit(grab.window_rect, out)

            target_fps = (
                self.cfg.vision.active_fps if out.inventory_open else self.cfg.vision.idle_fps
            )
            sleep_sec = max(0.02, (1.0 / max(1.0, target_fps)) - (out.elapsed_ms / 1000.0))
            self._stop_event.wait(sleep_sec)

        self.capture.close()
        logger.info("视觉识别后台线程已安全退出")


class TarkovPriceApp(QObject):
    """组装数据库、自动物价同步、视觉线程、悬浮窗与系统托盘。"""

    sync_finished = Signal(str)  # 后台物价刷新完成后通知 Qt 主线程刷新托盘状态

    def __init__(self, cfg: AppConfig) -> None:
        super().__init__()
        self.cfg = cfg
        data_dir = cfg.data.resolved_data_dir()
        _configure_logging(data_dir)
        self.db = PriceDatabase(data_dir / "tarkov_prices.db", mode=cfg.game.mode)
        self.api = TarkovApiClient(cfg.data)
        self.icon_index = IconIndex.load(data_dir / "icon_index.npz")

        self.pipeline = HybridVisionPipeline(
            cfg=cfg,
            db=self.db,
            icon_index=self.icon_index,
            ocr=OcrEngine(enabled=True),
        )

        self.overlay = PriceOverlayWindow(cfg.display)
        self._data_dir = data_dir
        self._sync_lock = threading.Lock()
        # 使用极小负值初始化，防止 Windows 刚开机 < 120s 时首次手动刷新误判冷却中
        self._last_sync_attempt_ts = -1e9
        self._paused = False

        if sys.platform != "win32":
            raise RuntimeError(
                "实机悬浮窗模式仅支持在 Windows 运行；在 macOS 上请使用 `tkf-preview --image <截图> --gui` 进行离线调试。"
            )
        from tkf_price.capture.win_capture import WindowsCaptureBackend

        self.capture = WindowsCaptureBackend(
            window_title=cfg.game.window_title,
            manual_hotkey=cfg.vision.manual_scan_hotkey,
        )

        self.worker_thread = QThread()
        self.worker = VisionWorker(cfg, self.capture, self.pipeline)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run_loop)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.sync_finished.connect(self._on_sync_finished)

        self.tray = TrayController(
            initial_mode=cfg.game.mode,
            on_toggle_pause=self._on_toggle_pause,
            on_switch_mode=self._on_switch_mode,
            on_refresh_prices=lambda: self.trigger_background_price_sync(manual=True),
            on_toggle_debug=self._on_toggle_debug,
            on_quit=self.shutdown,
        )
        self._update_tray_status()

        # 低频定时后台刷新物价（默认 60 分钟 + ±10% 随机抖动，防止规律高频访问被风控）
        self.refresh_timer = QTimer()
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.timeout.connect(self._on_scheduled_refresh)

    def _schedule_next_refresh(self) -> None:
        base_sec = max(10, self.cfg.data.price_refresh_minutes) * 60.0
        jitter = random.uniform(-0.10, 0.10) * base_sec
        interval_ms = int(max(600_000, (base_sec + jitter) * 1000.0))
        self.refresh_timer.start(interval_ms)

    def _on_scheduled_refresh(self) -> None:
        self.trigger_background_price_sync(manual=False)
        self._schedule_next_refresh()

    def start(self) -> None:
        # 后台静默预热 OCR ONNX 模型（带互斥锁防重复初始化）
        threading.Thread(target=self.pipeline.ocr.warm_up, daemon=True).start()
        self.worker_thread.start()
        self._schedule_next_refresh()

        if self.icon_index.total_indexed == 0:
            msg = "未检测到本地视觉索引 (data/icon_index.npz)，请先运行一次 tkf-sync.exe 完成首次图标与物价初始化。"
            logger.warning(msg)
            self.tray.show_message("首次运行提示", msg, duration_ms=6000)

        if not self.db.is_cache_fresh(self.cfg.data.min_refresh_interval_minutes):
            self.trigger_background_price_sync(manual=False)
        else:
            logger.info("本地 %s 物价库仍新鲜，启动跳过远端拉取", self.cfg.game.mode.upper())

    def _update_tray_status(self, extra: str = "") -> None:
        state = "已暂停" if self._paused else "运行中"
        mode = self.cfg.game.mode.upper()
        if self.icon_index.total_indexed == 0:
            base = f"{state} · {mode} · 缺少图标索引(请运行 tkf-sync)"
        else:
            base = f"{state} · {mode} · {self.db.item_count}件"
        if extra:
            base = f"{base} ({extra})"
        self.tray.update_status(base)

    def _try_reload_icon_index(self) -> None:
        """若用户事后运行了 tkf-sync.exe 生成 icon_index.npz，允许热加载无需重启。"""
        idx_path = self._data_dir / "icon_index.npz"
        if self.icon_index.total_indexed == 0 and idx_path.exists():
            reloaded = IconIndex.load(idx_path)
            if reloaded.total_indexed > 0:
                self.icon_index = reloaded
                self.pipeline.icon_index = reloaded
                self.worker.request_reset()
                logger.info("检测到新生成的视觉索引并已热加载 (%d 条)", reloaded.total_indexed)

    def _on_sync_finished(self, note: str) -> None:
        self._try_reload_icon_index()
        self._update_tray_status(extra=note)

    def _on_frame_ready(self, rect, out: FrameOutput | None) -> None:
        if rect is None or not rect.is_foreground:
            self.overlay.clear_tags()
            if self.overlay.isVisible():
                self.overlay.hide()
            return
        self.overlay.sync_to_window(rect)
        if out is None or not out.inventory_open:
            self.overlay.clear_tags()
        else:
            self.overlay.set_tags(out.tags, cell_px=out.cell_px)

    def _on_toggle_pause(self, paused: bool) -> None:
        self._paused = paused
        self.worker.set_paused(paused)
        if paused:
            self.overlay.clear_tags()
        self._update_tray_status()

    def _on_switch_mode(self, mode: str) -> None:
        if mode == self.cfg.game.mode:
            return
        self.cfg.game.mode = mode
        # PriceDatabase.reload 采用原子替换字典引用，再通知工作线程安全重置缓存
        self.db.reload(mode)
        self.worker.request_reset()
        self._update_tray_status()
        if self.db.item_count == 0:
            self.trigger_background_price_sync()

    def _on_toggle_debug(self, enabled: bool) -> None:
        self.overlay.debug_boxes = enabled
        self.overlay.update()

    def trigger_background_price_sync(self, manual: bool = False) -> None:
        now = time.monotonic()
        cooldown = max(30, self.cfg.data.manual_refresh_cooldown_sec)
        if manual and (now - self._last_sync_attempt_ts) < cooldown:
            remain = int(cooldown - (now - self._last_sync_attempt_ts))
            logger.info("手动刷新冷却中（剩余 %ds），避免频繁请求远端接口", remain)
            self.tray.show_message(
                "刷新冷却中",
                f"为防止触发接口限流，请在 {remain} 秒后再试。",
                duration_ms=2500,
            )
            return

        def _job() -> None:
            if not self._sync_lock.acquire(blocking=False):
                return
            self._last_sync_attempt_ts = time.monotonic()
            try:
                mode = self.cfg.game.mode
                etag = self.db.last_etag(mode)
                payload = self.api.fetch_items(
                    mode=mode,
                    lang=self.cfg.game.lang,
                    if_none_match=etag,
                )
                self.db.save_sync_payload(payload, mode=mode)
                if not payload.not_modified:
                    self.worker.request_reset()
                    logger.info("后台物价刷新成功 (%s, %d 条)", mode.upper(), len(payload.items))
                    self.sync_finished.emit("已更新")
                else:
                    self.sync_finished.emit("最新")
            except Exception as exc:
                logger.warning("后台物价刷新失败，继续使用本地缓存: %s", exc)
                self.sync_finished.emit("离线缓存")
            finally:
                self._sync_lock.release()

        threading.Thread(target=_job, daemon=True).start()

    def shutdown(self) -> None:
        self.refresh_timer.stop()
        self.worker.stop()
        self.worker_thread.quit()
        if not self.worker_thread.wait(3500):
            logger.warning("视觉工作线程退出超时，强制终止")
            self.worker_thread.terminate()
            self.worker_thread.wait(1000)
        self.overlay.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="逃离塔科夫纯视觉物品价值悬浮窗")
    parser.add_argument("--config", default=None, help="自定义 config.yaml 路径")
    parser.add_argument("--mode", choices=["pvp", "pve"], default=None, help="游戏模式")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.mode:
        cfg.game.mode = args.mode

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    runtime = TarkovPriceApp(cfg)
    runtime.start()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
