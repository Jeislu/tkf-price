"""主程序入口 `tkf-price`：Windows 实机混合识别悬浮窗运行时。"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import random
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtWidgets import QApplication

from tkf_price import __version__
from tkf_price.capture.base import CaptureBackend
from tkf_price.config import AppConfig, _runtime_app_dir, load_config, save_config
from tkf_price.data.deep_embedder import DINOV2_MODEL_FILENAME, DeepVisualIndex
from tkf_price.data.icon_index import IconIndex
from tkf_price.data.model_registry import (
    RTMDET_4CLS_SPEC,
    ensure_rtmdet_grid_model,
    verify_model_file,
)
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import format_price_zh
from tkf_price.data.tarkov_api import TarkovApiClient
from tkf_price.overlay.assistant_window import BattleAssistantWindow
from tkf_price.overlay.map_viewer import MapViewerWindow
from tkf_price.overlay.renderer import PriceOverlayWindow
from tkf_price.overlay.settings_dialog import SettingsDialog
from tkf_price.overlay.tray import TrayController
from tkf_price.updater import (
    apply_hot_update,
    check_for_updates,
    launch_frozen_update_helper,
    relaunch_current_process,
)
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import FrameOutput, HybridVisionPipeline
from tkf_price.vision.rtmdet_detector import RTMDET_MODEL_FILENAME, RtmDetGridDetector
from tkf_price.vision.yolo_detector import YOLO_MODEL_FILENAME, YoloGridDetector

logger = logging.getLogger(__name__)
_SINGLE_INSTANCE_MUTEX_NAME = "Local\\tkf-price-overlay-single-instance"
_ERROR_ALREADY_EXISTS = 183
_MUTEX_HANDLE: int | None = None


def _show_win_dialog(title: str, message: str, is_error: bool = True) -> None:
    """Windows --windowed / pythonw.exe 模式下通过原生弹窗向用户反馈启动错误或重复启动提示。"""
    if sys.platform != "win32":
        return
    try:
        from ctypes import wintypes

        flags = 0x10 if is_error else 0x40  # MB_ICONERROR | MB_ICONINFORMATION
        msgbox = ctypes.windll.user32.MessageBoxW
        msgbox.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
        msgbox.restype = ctypes.c_int
        msgbox(0, message, title, flags)
    except Exception:
        pass


def _acquire_single_instance_mutex() -> bool:
    """获取 Windows 命名互斥锁，防止用户多次双击启动重叠双悬浮窗与竞争 DXGI 截屏。"""
    global _MUTEX_HANDLE
    if sys.platform != "win32":
        return True
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.CreateMutexW(None, False, _SINGLE_INSTANCE_MUTEX_NAME)
        last_err = ctypes.get_last_error()
        if not handle:
            return True
        if last_err == _ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        _MUTEX_HANDLE = int(handle)
        return True
    except Exception:
        return True


def _release_single_instance_mutex() -> None:
    """热更新重启前释放单实例互斥锁，确保新拉起的进程不会被误判为重复启动。"""
    global _MUTEX_HANDLE
    if sys.platform != "win32" or not _MUTEX_HANDLE:
        return
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(_MUTEX_HANDLE)
    except Exception:
        pass
    finally:
        _MUTEX_HANDLE = None


def _configure_logging(log_dir: Path) -> Path:
    """同时支持命令行输出与 Windows --windowed 打包版滚动日志文件（避免 stdout=None 丢失报错）。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "tkf_price.log"
    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            log_path,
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
    return log_path


@dataclass
class LockedFrameSnapshot:
    """F2 锁屏展示时的轻量化画面指纹（<1ms 帧差校验，用于滚动/挪动物品时立刻失效旧价签）。"""

    frame_shape: tuple[int, int]  # (height, width)
    grid_thumb_gray: np.ndarray  # (24, 40) float32
    grid_mask: np.ndarray  # (24, 40) bool
    cell_refs: list[tuple[tuple[int, int, int, int], np.ndarray, float]] = field(
        default_factory=list
    )  # ((x, y, w, h), inner_12x12_f32, std_f32)
    initial_tip_rect: tuple[int, int, int, int] | None = None


def _build_cursor_tooltip_rect(
    cursor_pos: tuple[int, int] | None,
    fw: int,
    fh: int,
) -> tuple[int, int, int, int] | None:
    """构造宽对称鼠标 + 塔科夫中文长 Tooltip 屏蔽框，兼容向左/右/上/下弹出且防止移动鼠标误清锁屏。"""
    if cursor_pos is None:
        return None
    cx, cy = cursor_pos
    scale = max(0.75, fh / 1080.0)
    tx0 = max(0, int(round(cx - 520 * scale)))
    tx1 = min(fw, int(round(cx + 520 * scale)))
    ty0 = max(0, int(round(cy - 220 * scale)))
    ty1 = min(fh, int(round(cy + 220 * scale)))
    return (tx0, ty0, tx1, ty1)


def _rect_intersects(
    box: tuple[int, int, int, int],
    rect: tuple[int, int, int, int] | None,
) -> bool:
    if rect is None:
        return False
    x, y, w, h = box
    tx0, ty0, tx1, ty1 = rect
    return not (x + w <= tx0 or x >= tx1 or y + h <= ty0 or y >= ty1)


def _extract_cell_inner_patch(
    gray_frame: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[np.ndarray, float] | None:
    """提取物品格内缩 14% 区域的 12×12 灰度块与标准差（避开鼠标悬停高亮边框）。"""
    fh, fw = gray_frame.shape[:2]
    x, y, w, h = box
    dx = max(2, int(round(w * 0.14)))
    dy = max(2, int(round(h * 0.14)))
    x0 = max(0, x + dx)
    y0 = max(0, y + dy)
    x1 = min(fw, x + w - dx)
    y1 = min(fh, y + h - dy)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    patch = cv2.resize(gray_frame[y0:y1, x0:x1], (12, 12), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    return patch, float(np.std(patch))


def build_locked_snapshot(
    bgr_frame: np.ndarray,
    out: FrameOutput,
    cursor_pos: tuple[int, int] | None = None,
) -> LockedFrameSnapshot:
    """在 F2 锁屏成功时构建下采样网格指纹与已标格内部缩略块（记录初始光标 Tooltip 区域以防移开后误判）。"""
    fh, fw = bgr_frame.shape[:2]
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(gray, (40, 24), interpolation=cv2.INTER_AREA).astype(np.float32)

    grid_mask = np.zeros((24, 40), dtype=bool)
    for rec in out.results:
        c = rec.cell
        bx0 = max(0, int(c.x * 40 / max(1, fw)))
        by0 = max(0, int(c.y * 24 / max(1, fh)))
        bx1 = min(40, int((c.x + c.w) * 40 / max(1, fw)) + 1)
        by1 = min(24, int((c.y + c.h) * 24 / max(1, fh)) + 1)
        grid_mask[by0:by1, bx0:bx1] = True
    if not np.any(grid_mask):
        for t in out.tags:
            bx0 = max(0, int(t.x * 40 / max(1, fw)))
            by0 = max(0, int(t.y * 24 / max(1, fh)))
            bx1 = min(40, int((t.x + t.w) * 40 / max(1, fw)) + 1)
            by1 = min(24, int((t.y + t.h) * 24 / max(1, fh)) + 1)
            grid_mask[by0:by1, bx0:bx1] = True

    cell_refs: list[tuple[tuple[int, int, int, int], np.ndarray, float]] = []
    seen_boxes: set[tuple[int, int, int, int]] = set()
    for t in out.tags:
        box = (t.x, t.y, t.w, t.h)
        if box in seen_boxes:
            continue
        seen_boxes.add(box)
        extracted = _extract_cell_inner_patch(gray, box)
        if extracted is not None:
            cell_refs.append((box, extracted[0], extracted[1]))

    return LockedFrameSnapshot(
        frame_shape=(fh, fw),
        grid_thumb_gray=thumb,
        grid_mask=grid_mask,
        cell_refs=cell_refs,
        initial_tip_rect=_build_cursor_tooltip_rect(cursor_pos, fw, fh),
    )


def has_locked_frame_changed(
    snapshot: LockedFrameSnapshot,
    cur_bgr: np.ndarray,
    cursor_pos: tuple[int, int] | None = None,
) -> tuple[bool, str]:
    """检测锁屏期间背包是否发生滚动、弹窗切换或单个物品挪动/移除（屏蔽宽 Tooltip 与悬停兼容槽高亮）。"""
    if cur_bgr is None or cur_bgr.size == 0:
        return False, ""
    fh, fw = cur_bgr.shape[:2]
    if (fh, fw) != snapshot.frame_shape:
        return True, "resolution_changed"

    gray = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
    cur_thumb = cv2.resize(gray, (40, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    block_diff = np.abs(cur_thumb - snapshot.grid_thumb_gray)

    # 构造当前与建快照时的双鼠标 Tooltip 屏蔽框，避免旧 Tooltip 消散或宽中文 Tooltip 扫过时误清全屏价签
    tip_rect = _build_cursor_tooltip_rect(cursor_pos, fw, fh)
    unmasked_grid = snapshot.grid_mask.copy()
    for mask_rect in (tip_rect, snapshot.initial_tip_rect):
        if mask_rect is not None:
            tx0, ty0, tx1, ty1 = mask_rect
            bx0 = max(0, int(tx0 * 40 / max(1, fw)))
            by0 = max(0, int(ty0 * 24 / max(1, fh)))
            bx1 = min(40, int(tx1 * 40 / max(1, fw)) + 1)
            by1 = min(24, int(ty1 * 24 / max(1, fh)) + 1)
            unmasked_grid[by0:by1, bx0:bx1] = False

    # 1) 宏观区域变化检测：滚动条上下滚动、打开/关闭容器弹窗、切换页签
    if int(np.count_nonzero(unmasked_grid)) >= 4:
        changed_frac = float(np.mean(block_diff[unmasked_grid] > 7.5))
        if changed_frac >= 0.18:
            return True, f"grid_scroll_or_layout({changed_frac:.0%})"

    # 2) 单格结构变化检测：结合零均值 MAD + 归一化相关系数（抗悬停提亮与塔科夫兼容配件绿/黄高亮）
    for box, ref_patch, ref_std in snapshot.cell_refs:
        x, y, w, h = box
        extracted = _extract_cell_inner_patch(gray, box)
        if extracted is None:
            continue
        cur_patch, cur_std = extracted
        raw_mad = float(np.mean(np.abs(cur_patch - ref_patch)))
        if raw_mad < 9.0:
            continue
        ref_zm = ref_patch - float(np.mean(ref_patch))
        cur_zm = cur_patch - float(np.mean(cur_patch))
        struct_mad = float(np.mean(np.abs(cur_zm - ref_zm)))
        if struct_mad < 9.0:
            continue

        # 归一化结构相关性：同物品因悬停或兼容槽绿/黄高亮变亮时相关性仍 >=0.72，绝不误判为挪动物品！
        corr = 0.0
        if ref_std >= 4.0 and cur_std >= 4.5:
            denom = float(np.linalg.norm(ref_zm) * np.linalg.norm(cur_zm))
            if denom > 1e-6:
                corr = float(np.dot(ref_zm.ravel(), cur_zm.ravel()) / denom)

        cursor_inside = False
        if cursor_pos is not None:
            cx, cy = cursor_pos
            cursor_inside = x <= cx <= x + w and y <= cy <= y + h
        in_tip = _rect_intersects(box, tip_rect) or _rect_intersects(box, snapshot.initial_tip_rect)

        if not in_tip and struct_mad >= 14.0 and raw_mad >= 14.0 and (cur_std < 4.5 or corr < 0.72):
            return True, f"item_moved(struct={struct_mad:.1f},raw={raw_mad:.1f},corr={corr:.2f})"
        # 若玩家在光标正下方把物品 Ctrl+点击收走/丢弃，原格内直接变回低方差暗灰空格
        if cursor_inside and ref_std >= 10.0 and cur_std < 4.5 and struct_mad >= 9.0:
            return True, f"item_removed_under_cursor(std={ref_std:.1f}->{cur_std:.1f})"

    return False, ""


class VisionWorker(QObject):
    """在独立后台线程运行截屏与视觉管线（默认快捷键单次 <3s 高精度锁屏扫描，亦支持切换自动模式）。"""

    frame_ready = Signal(object, object)  # (WindowRect | None, FrameOutput | None)
    status_banner = Signal(object, str, int)  # (WindowRect | None, banner_text, auto_clear_ms)
    map_toggle_requested = Signal(bool)  # game_is_foreground
    assistant_toggle_requested = Signal(bool)  # game_is_foreground
    scan_recorded = Signal(object)  # FrameOutput（每次 F2 高精度扫描归档至战局助手历史）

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
        """跨线程安全请求清空视觉缓存与当前锁屏价签。"""
        with self._lock:
            self._pending_reset = True

    def stop(self) -> None:
        self._stop_event.set()

    def run_loop(self) -> None:
        logger.info("视觉识别后台线程已启动 (模式=%s)", self.cfg.vision.trigger_mode)
        locked_active = False
        locked_out: FrameOutput | None = None
        locked_snapshot: LockedFrameSnapshot | None = None
        locked_close_streak = 0
        locked_fg_miss_streak = 0
        locked_item_move_streak = 0
        locked_err_streak = 0
        last_close_check_ts = 0.0
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    paused = self._paused
                    need_reset = self._pending_reset
                    self._pending_reset = False

                if need_reset:
                    self.pipeline.reset()
                    if locked_active:
                        locked_active = False
                        locked_out = None
                        locked_snapshot = None
                        locked_close_streak = 0
                        locked_err_streak = 0
                        self.frame_ready.emit(None, None)
                        self.status_banner.emit(None, "", 0)

                if paused:
                    if locked_active:
                        locked_active = False
                        locked_out = None
                        locked_snapshot = None
                    if self.cfg.maps.enabled and hasattr(self.capture, "poll_map_hotkey"):
                        if self.capture.poll_map_hotkey():
                            rect_p = (
                                self.capture.get_foreground_window_rect()
                                if hasattr(self.capture, "get_foreground_window_rect")
                                else None
                            )
                            self.map_toggle_requested.emit(
                                bool(rect_p is not None and rect_p.is_foreground)
                            )
                    if self.cfg.assistant.enabled and hasattr(self.capture, "poll_assistant_hotkey"):
                        if self.capture.poll_assistant_hotkey():
                            rect_a = (
                                self.capture.get_foreground_window_rect()
                                if hasattr(self.capture, "get_foreground_window_rect")
                                else None
                            )
                            self.assistant_toggle_requested.emit(
                                bool(rect_a is not None and rect_a.is_foreground)
                            )
                    self.frame_ready.emit(None, None)
                    self.status_banner.emit(None, "", 0)
                    self._stop_event.wait(0.20)
                    continue

                trigger_mode = self.cfg.vision.trigger_mode.lower().strip()
                if trigger_mode != "auto" and hasattr(self.capture, "poll_hotkeys"):
                    # ===== 快捷键单次高精度扫描模式（默认推荐：平时零截屏零占用，按 F2 一次性 <3s 精扫并锁屏零闪烁） =====
                    scan_pressed, clear_pressed = self.capture.poll_hotkeys()
                    rect = self.capture.get_foreground_window_rect()
                    if self.cfg.maps.enabled and hasattr(self.capture, "poll_map_hotkey"):
                        if self.capture.poll_map_hotkey():
                            self.map_toggle_requested.emit(
                                bool(rect is not None and rect.is_foreground)
                            )
                    if self.cfg.assistant.enabled and hasattr(self.capture, "poll_assistant_hotkey"):
                        if self.capture.poll_assistant_hotkey():
                            self.assistant_toggle_requested.emit(
                                bool(rect is not None and rect.is_foreground)
                            )

                    if rect is None or not rect.is_foreground:
                        if locked_active:
                            locked_fg_miss_streak += 1
                            # 3 拍 (~360ms) 前台防抖，防止后台程序/系统通知瞬时抢焦点导致悬浮价签闪烁消失
                            if locked_fg_miss_streak >= 3:
                                locked_active = False
                                locked_out = None
                                locked_snapshot = None
                                locked_close_streak = 0
                                locked_fg_miss_streak = 0
                                locked_item_move_streak = 0
                                locked_err_streak = 0
                                self.frame_ready.emit(rect, None)
                                self.status_banner.emit(None, "", 0)
                        self._stop_event.wait(0.12)
                        continue
                    locked_fg_miss_streak = 0

                    if clear_pressed:
                        locked_active = False
                        locked_out = None
                        locked_snapshot = None
                        locked_close_streak = 0
                        locked_err_streak = 0
                        self.frame_ready.emit(rect, None)
                        self.status_banner.emit(None, "", 0)
                        self._stop_event.wait(0.05)
                        continue

                    if scan_pressed:
                        scan_hk = self.cfg.vision.scan_hotkey.upper()
                        clear_hk = self.cfg.vision.clear_hotkey.upper()
                        self.status_banner.emit(rect, "正在高精度扫描...", 0)
                        try:
                            grab = self.capture.grab_single_frame()
                        except Exception as exc:
                            logger.warning("快捷键抓帧失败: %s", exc)
                            self.status_banner.emit(rect, "抓帧失败，请确认游戏为无边框窗口", 2200)
                            self._stop_event.wait(0.15)
                            continue

                        if grab is None or not grab.window_rect.is_foreground or grab.frame_bgr.size == 0:
                            self.status_banner.emit(None, "", 0)
                            self._stop_event.wait(0.10)
                            continue

                        try:
                            out = self.pipeline.scan_snapshot_high_precision(
                                bgr_frame=grab.frame_bgr,
                                cursor_pos=grab.cursor_rel_pos,
                                max_budget_sec=self.cfg.vision.scan_timeout_sec,
                            )
                        except Exception as exc:
                            logger.exception("高精度快照扫描异常: %s", exc)
                            self.status_banner.emit(grab.window_rect, "扫描出错，请重试", 2200)
                            self._stop_event.wait(0.15)
                            continue

                        if out.tags:
                            locked_active = True
                            locked_out = out
                            # 扫描耗时 ~2s 期间鼠标或 Tooltip 可能已变化：优先用刚结束时的最新帧建锁屏基准，
                            # 避免 0.45s 后对比 2s 前旧帧导致不移动鼠标也秒清价签！
                            snap_frame = grab.frame_bgr
                            snap_cursor = grab.cursor_rel_pos
                            initial_snap = build_locked_snapshot(
                                snap_frame, out, cursor_pos=snap_cursor
                            )
                            try:
                                post_grab = self.capture.grab_single_frame()
                                if (
                                    post_grab is not None
                                    and post_grab.window_rect.is_foreground
                                    and post_grab.frame_bgr.shape == snap_frame.shape
                                ):
                                    macro_chg, macro_rsn = has_locked_frame_changed(
                                        initial_snap,
                                        post_grab.frame_bgr,
                                        cursor_pos=post_grab.cursor_rel_pos,
                                    )
                                    if not (macro_chg and macro_rsn.startswith("grid_scroll")):
                                        snap_frame = post_grab.frame_bgr
                                        snap_cursor = post_grab.cursor_rel_pos
                            except Exception:
                                pass
                            locked_snapshot = build_locked_snapshot(
                                snap_frame, out, cursor_pos=snap_cursor
                            )
                            locked_close_streak = 0
                            locked_fg_miss_streak = 0
                            locked_item_move_streak = 0
                            locked_err_streak = 0
                            last_close_check_ts = time.monotonic()
                            self.frame_ready.emit(grab.window_rect, out)
                            self.scan_recorded.emit(out)
                            missed_n = max(0, len(out.results) - len(out.tags))
                            miss_tip = f"，{missed_n}格可悬停精查" if missed_n > 0 else ""
                            grid_total = sum(
                                t.price
                                for t in out.tags
                                if t.price > 0
                                and (not t.is_low_confidence)
                                and t.matched_via not in ("inspect_weapon", "inspect_mod", "inspect_item")
                            )
                            wl_hits = sum(
                                1 for t in out.tags if t.is_wishlist and not t.is_low_confidence
                            )
                            wl_tip = f" · ★愿望单{wl_hits}" if wl_hits > 0 else ""
                            total_tip = (
                                f" · 总值 {format_price_zh(grid_total)}"
                                if (grid_total > 0 and len(out.tags) >= 2)
                                else ""
                            )
                            hint = f"扫描完成 · {len(out.tags)}/{len(out.results)}格{total_tip}{wl_tip} · {out.elapsed_ms / 1000.0:.1f}s{miss_tip}（{scan_hk}重扫 / {clear_hk}隐藏）"
                            self.status_banner.emit(grab.window_rect, hint, 2600)
                            stage_summary = ""
                            if getattr(out, "stage_ms", None):
                                stage_summary = " | stages=" + " ".join(
                                    f"{k}:{v:.0f}ms" for k, v in out.stage_ms.items() if v >= 1.0
                                )
                            cb_summary = ""
                            if getattr(out, "circuit_breakers", None):
                                active_cb = {
                                    k: v for k, v in out.circuit_breakers.items() if v > 0
                                }
                                if active_cb:
                                    cb_summary = f" | budget_cuts={active_cb}"
                            logger.info(
                                "快捷键高精度扫描完成: %d/%d 件高置信物品 (未识别 %d 格), 耗时 %.0f ms%s%s",
                                len(out.tags),
                                len(out.results),
                                missed_n,
                                out.elapsed_ms,
                                stage_summary,
                                cb_summary,
                            )
                        else:
                            locked_active = False
                            locked_out = None
                            locked_snapshot = None
                            self.frame_ready.emit(grab.window_rect, None)
                            self.status_banner.emit(
                                grab.window_rect,
                                f"未检测到可标价物品（请打开背包/仓库后按 {scan_hk}）",
                                2200,
                            )
                            logger.info(
                                "快捷键扫描未检出可标价物品: inventory_open=%s, results=%d, 耗时 %.0f ms | stages=%s",
                                out.inventory_open,
                                len(out.results),
                                out.elapsed_ms,
                                getattr(out, "stage_ms", {}),
                            )
                        self._stop_event.wait(0.05)
                        continue

                    # 锁屏展示期间：不做全屏重扫，每 0.45s 轻量检测：
                    # 1) 是否已退出背包；2) 仓库/背包是否滚动或挪动物品（立即清空避免错贴）；3) 悬停未标格按需 Tooltip 精查
                    if locked_active:
                        now = time.monotonic()
                        if (now - last_close_check_ts) >= 0.45:
                            last_close_check_ts = now
                            try:
                                chk = self.capture.grab_single_frame()
                                if chk is not None and chk.frame_bgr.size > 0:
                                    locked_err_streak = 0
                                    still_inv = self.pipeline.state_detector.detect_raw(
                                        chk.frame_bgr, already_active=True
                                    )
                                    if (
                                        (not still_inv)
                                        and self.pipeline.ocr.enabled
                                        and hasattr(self.pipeline.ocr, "is_active_gear_screen")
                                    ):
                                        still_inv = self.pipeline.ocr.is_active_gear_screen(
                                            chk.frame_bgr
                                        )
                                    pre_changed: tuple[bool, str] | None = None
                                    if (not still_inv) and locked_snapshot is not None:
                                        # Scav 战局结束 / 大幅武器检视窗遮挡导致 Canny 比例越界时：
                                        # 只要锁屏基准画面像素未发生滚动或变动，说明玩家仍停留在当前检视/结算界面，绝不误清！
                                        pre_changed = has_locked_frame_changed(
                                            locked_snapshot,
                                            chk.frame_bgr,
                                            cursor_pos=chk.cursor_rel_pos,
                                        )
                                        if not pre_changed[0]:
                                            still_inv = True
                                    if still_inv:
                                        locked_close_streak = 0
                                        if locked_snapshot is not None:
                                            changed, reason = (
                                                pre_changed
                                                if pre_changed is not None
                                                else has_locked_frame_changed(
                                                    locked_snapshot,
                                                    chk.frame_bgr,
                                                    cursor_pos=chk.cursor_rel_pos,
                                                )
                                            )
                                            if changed:
                                                is_macro = reason.startswith(
                                                    ("grid_scroll", "resolution_changed")
                                                )
                                                if is_macro:
                                                    locked_item_move_streak = 2
                                                else:
                                                    # 单格变化需连续 2 拍 (~0.9s) 确认，彻底消除鼠标扫过/Tooltip 瞬时遮挡误清全屏
                                                    locked_item_move_streak += 1
                                                if locked_item_move_streak >= 2:
                                                    logger.info(
                                                        "检测到背包滚动/物品变动 (%s)，已自动清空锁屏旧价签",
                                                        reason,
                                                    )
                                                    locked_active = False
                                                    locked_out = None
                                                    locked_snapshot = None
                                                    locked_close_streak = 0
                                                    locked_fg_miss_streak = 0
                                                    locked_item_move_streak = 0
                                                    self.frame_ready.emit(chk.window_rect, None)
                                                    self.status_banner.emit(None, "", 0)
                                                    continue
                                            else:
                                                locked_item_move_streak = 0
                                        if locked_out is not None and chk.cursor_rel_pos is not None:
                                            if self.pipeline.refine_locked_output_on_hover(
                                                chk.frame_bgr, locked_out, chk.cursor_rel_pos
                                            ):
                                                from dataclasses import replace as _dc_replace

                                                locked_snapshot = build_locked_snapshot(
                                                    chk.frame_bgr,
                                                    locked_out,
                                                    cursor_pos=chk.cursor_rel_pos,
                                                )
                                                locked_item_move_streak = 0
                                                self.frame_ready.emit(
                                                    chk.window_rect,
                                                    _dc_replace(
                                                        locked_out,
                                                        results=list(locked_out.results),
                                                        tags=list(locked_out.tags),
                                                        region_summaries=list(
                                                            locked_out.region_summaries
                                                        ),
                                                    ),
                                                )
                                    else:
                                        locked_close_streak += 1
                                        if locked_close_streak >= 2:
                                            locked_active = False
                                            locked_out = None
                                            locked_snapshot = None
                                            locked_close_streak = 0
                                            self.frame_ready.emit(rect, None)
                                            self.status_banner.emit(None, "", 0)
                            except Exception as exc:
                                locked_err_streak += 1
                                if locked_err_streak == 1 or locked_err_streak % 10 == 0:
                                    logger.warning(
                                        "锁屏状态巡检异常 (连续 %d 次): %s",
                                        locked_err_streak,
                                        exc,
                                    )
                    self._stop_event.wait(0.05)
                    continue

                # ===== 可选持续自动识别模式 (trigger_mode == "auto") =====
                locked_active = False
                try:
                    grab = self.capture.grab()
                except Exception as exc:
                    logger.warning("截屏异常，临时清空叠加层: %s", exc)
                    self.pipeline.reset()
                    self.frame_ready.emit(None, None)
                    self._stop_event.wait(0.5)
                    continue

                if self.cfg.maps.enabled and hasattr(self.capture, "poll_map_hotkey"):
                    if self.capture.poll_map_hotkey():
                        self.map_toggle_requested.emit(
                            bool(grab is not None and grab.window_rect.is_foreground)
                        )
                if self.cfg.assistant.enabled and hasattr(self.capture, "poll_assistant_hotkey"):
                    if self.capture.poll_assistant_hotkey():
                        self.assistant_toggle_requested.emit(
                            bool(grab is not None and grab.window_rect.is_foreground)
                        )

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
        finally:
            self.capture.close()
            logger.info("视觉识别后台线程已安全退出")


class TarkovPriceApp(QObject):
    """组装数据库、自动物价同步、视觉线程、悬浮窗、系统托盘与热更新。"""

    sync_finished = Signal(str)  # 后台物价刷新完成后通知 Qt 主线程刷新托盘状态
    update_notice = Signal(str, str, str)  # (title, body, tray_menu_label)
    update_restart_ready = Signal(str, str)  # (new_version_or_sha, helper_script_or_empty)

    def __init__(self, cfg: AppConfig, config_path: str | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self._config_path = config_path
        self._config_file = (
            Path(config_path) if config_path else (_runtime_app_dir() / "config.yaml")
        )
        self._config_mtime = (
            self._config_file.stat().st_mtime if self._config_file.exists() else 0.0
        )
        self._hot_reload_ticks = 0
        data_dir = cfg.data.resolved_data_dir()
        _configure_logging(data_dir)
        self.db = PriceDatabase(
            data_dir / "tarkov_prices.db",
            mode=cfg.game.mode,
            flea_price_strategy=cfg.data.flea_price_strategy,
            flea_deduct_fee=cfg.data.flea_deduct_fee,
            intel_center_level=cfg.data.intel_center_level,
        )
        self.api = TarkovApiClient(cfg.data)
        idx_path = data_dir / "icon_index.npz"
        self.icon_index = IconIndex.load(idx_path)
        self._icon_index_mtime = idx_path.stat().st_mtime if idx_path.exists() else 0.0
        deep_idx_path = data_dir / "deep_index.npz"
        deep_model_path = data_dir / "models" / DINOV2_MODEL_FILENAME
        self.deep_index = DeepVisualIndex.load(deep_idx_path, deep_model_path)
        self._deep_index_mtime = deep_idx_path.stat().st_mtime if deep_idx_path.exists() else 0.0
        rtmdet_model_path = data_dir / "models" / RTMDET_MODEL_FILENAME
        self._rtmdet_model_mtime = rtmdet_model_path.stat().st_mtime if rtmdet_model_path.exists() else 0.0
        yolo_model_path = data_dir / "models" / YOLO_MODEL_FILENAME
        self._yolo_model_mtime = yolo_model_path.stat().st_mtime if yolo_model_path.exists() else 0.0

        self.pipeline = HybridVisionPipeline(
            cfg=cfg,
            db=self.db,
            icon_index=self.icon_index,
            deep_index=self.deep_index,
            ocr=OcrEngine(enabled=True, models_dir=data_dir / "models"),
        )

        self.overlay = PriceOverlayWindow(cfg.display)
        self.map_viewer = MapViewerWindow(
            cfg.maps,
            state_file=data_dir / "ui_state.json",
            on_maps_dir_changed=self._on_map_viewer_dir_changed,
            cache_dir=data_dir / "maps_cache" / "tactical",
        )
        self.assistant_window = BattleAssistantWindow(
            cfg,
            self.db,
            icons_dir=data_dir / "icons",
            state_file=data_dir / "ui_state.json",
            on_wishlist_changed=self._on_assistant_wishlist_changed,
        )
        self._settings_dialog: SettingsDialog | None = None
        self._data_dir = data_dir
        self._sync_lock = threading.Lock()
        self._reload_lock = threading.Lock()
        self._update_lock = threading.Lock()
        # 使用极小负值初始化，防止 Windows 刚开机 < 120s 时首次手动刷新误判冷却中
        self._last_sync_attempt_ts = -1e9
        self._paused = False

        if sys.platform != "win32":
            raise RuntimeError(
                "实机悬浮窗模式仅支持在 Windows 运行；在 macOS 上请使用 `tkf-preview --image <截图> --gui` 进行离线调试。"
            )
        from tkf_price.capture.win_capture import WindowsCaptureBackend

        scan_hk = cfg.vision.scan_hotkey or cfg.vision.manual_scan_hotkey
        self.capture = WindowsCaptureBackend(
            window_title=cfg.game.window_title,
            manual_hotkey=scan_hk,
            clear_hotkey=cfg.vision.clear_hotkey,
            map_hotkey=cfg.maps.hotkey if cfg.maps.enabled else "",
            assistant_hotkey=cfg.assistant.hotkey if cfg.assistant.enabled else "",
        )

        self.worker_thread = QThread()
        self.worker = VisionWorker(cfg, self.capture, self.pipeline)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run_loop)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.status_banner.connect(self._on_status_banner)
        self.worker.map_toggle_requested.connect(self._on_map_toggle_requested)
        self.worker.assistant_toggle_requested.connect(self._on_assistant_toggle_requested)
        self.worker.scan_recorded.connect(self._on_scan_recorded)
        self.sync_finished.connect(self._on_sync_finished)
        self.update_notice.connect(self._on_update_notice)
        self.update_restart_ready.connect(self._on_update_restart_ready)

        self._banner_clear_timer = QTimer()
        self._banner_clear_timer.setSingleShot(True)
        self._banner_clear_timer.timeout.connect(self._clear_status_banner)

        self.tray = TrayController(
            initial_mode=cfg.game.mode,
            on_toggle_pause=self._on_toggle_pause,
            on_switch_mode=self._on_switch_mode,
            on_refresh_prices=lambda: self.trigger_background_price_sync(manual=True),
            on_toggle_debug=self._on_toggle_debug,
            on_quit=lambda: self.shutdown(quit_app=True),
            on_check_update=self.trigger_hot_update,
            initial_trigger_mode=cfg.vision.trigger_mode,
            scan_hotkey=scan_hk,
            map_hotkey=cfg.maps.hotkey if cfg.maps.enabled else "",
            assistant_hotkey=cfg.assistant.hotkey if cfg.assistant.enabled else "",
            on_switch_trigger_mode=self._on_switch_trigger_mode,
            on_toggle_map=self._on_toggle_map_from_tray,
            on_toggle_assistant=self._on_toggle_assistant_from_tray,
            on_open_settings=self._on_open_settings,
        )
        self._update_tray_status()

        # 低频定时后台刷新物价（默认 60 分钟 + ±10% 随机抖动，防止规律高频访问被风控）
        self.refresh_timer = QTimer()
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.timeout.connect(self._on_scheduled_refresh)

        # 配置与索引不停机热重载定时器（每 5 秒检查 config.yaml 变更，每 30 秒检查新视觉索引）
        self.hot_reload_timer = QTimer()
        self.hot_reload_timer.timeout.connect(self._on_hot_reload_tick)

    def _schedule_next_refresh(self) -> None:
        base_sec = max(10, self.cfg.data.price_refresh_minutes) * 60.0
        jitter = random.uniform(-0.10, 0.10) * base_sec
        interval_ms = int(max(600_000, (base_sec + jitter) * 1000.0))
        self.refresh_timer.start(interval_ms)

    def _on_scheduled_refresh(self) -> None:
        self.trigger_background_price_sync(manual=False)
        self._schedule_next_refresh()

    def start(self) -> None:
        # 后台静默预热 OCR、DINOv2 与 Apache-2.0 RTMDet-tiny 四类 ONNX 模型（SHA-256 自愈校验 + 原子热替换，先热本地回退防 180s 阻塞）
        def _warm_models() -> None:
            self.pipeline.ocr.warm_up()
            self.pipeline._get_ctc_scorer()
            if self.deep_index is not None:
                self.deep_index.warm_up()
            # 先就地预热已存在的本地旧 YOLO，避免弱网/未发布镜像下载期间 F2 首帧冷启动卡顿
            init_yolo = self.pipeline.yolo_detector
            if self.pipeline.rtmdet_detector is None and init_yolo is not None:
                init_yolo.warm_up()

            models_dir = self._data_dir / "models"
            rtm_path = models_dir / RTMDET_MODEL_FILENAME
            cur_rtm = self.pipeline.rtmdet_detector
            rtm_ok = False
            if cur_rtm is not None:
                if verify_model_file(rtm_path, RTMDET_4CLS_SPEC) and cur_rtm.warm_up():
                    rtm_ok = True
                else:
                    logger.warning("本地 RTMDet-tiny 模型未通过 SHA-256 或加载校验，尝试自动修复下载")
                    with self._reload_lock:
                        self.pipeline.rtmdet_detector = None
                        self._rtmdet_model_mtime = cur_rtm.model_mtime

            if not rtm_ok:
                try:
                    downloaded = ensure_rtmdet_grid_model(models_dir, timeout_sec=60.0)
                    if downloaded is not None and verify_model_file(downloaded, RTMDET_4CLS_SPEC):
                        cand = RtmDetGridDetector(downloaded)
                        if cand.warm_up():
                            with self._reload_lock:
                                self.pipeline.rtmdet_detector = cand
                                self.pipeline.yolo_detector = None
                                self._rtmdet_model_mtime = cand.model_mtime
                            self.worker.request_reset()
                            rtm_ok = True
                except Exception as exc:
                    logger.warning("后台补拉 RTMDet-tiny 四类检测模型失败（继续沿用本地回退路径）: %s", exc)

            if not rtm_ok:
                yolo_path = models_dir / YOLO_MODEL_FILENAME
                with self._reload_lock:
                    cur_yolo = self.pipeline.yolo_detector
                if cur_yolo is None and yolo_path.exists():
                    cand_y = YoloGridDetector(yolo_path)
                    if cand_y.warm_up():
                        with self._reload_lock:
                            if self.pipeline.rtmdet_detector is None:
                                self.pipeline.yolo_detector = cand_y
                                self._yolo_model_mtime = cand_y.model_mtime
                elif cur_yolo is not None:
                    cur_yolo.warm_up()

        threading.Thread(target=_warm_models, daemon=True).start()
        self.worker_thread.start()
        self._schedule_next_refresh()
        self.hot_reload_timer.start(5000)
        # 启动后静默在后台检测是否有新代码版本（超时 4s，断网零影响）
        threading.Thread(target=self._check_updates_silently, daemon=True).start()

        if self.icon_index.total_indexed == 0:
            msg = "未检测到本地视觉索引 (data/icon_index.npz)，请先运行一次 tkf-sync.exe 完成首次图标与物价初始化。"
            logger.warning(msg)
            self.tray.show_message("首次运行提示", msg, duration_ms=6000)

        if not self.db.is_cache_fresh(self.cfg.data.min_refresh_interval_minutes):
            self.trigger_background_price_sync(manual=False)
        elif not self.db.has_item_requirements(self.cfg.game.mode):
            logger.info("本地 %s 物价库已新鲜但缺少任务/藏身处需求表，后台静默补全...", self.cfg.game.mode.upper())
            threading.Thread(
                target=self._backfill_item_requirements_bg,
                args=(self.cfg.game.mode,),
                daemon=True,
            ).start()
        else:
            logger.info("本地 %s 物价库仍新鲜，启动跳过远端拉取", self.cfg.game.mode.upper())

    def _update_tray_status(self, extra: str = "") -> None:
        if self._paused:
            state = "已暂停"
        elif self.cfg.vision.trigger_mode.lower() != "auto":
            state = f"按 {self.cfg.vision.scan_hotkey.upper()} 扫描"
        else:
            state = "自动运行中"
        mode = self.cfg.game.mode.upper()
        if self.icon_index.total_indexed == 0:
            base = f"{state} · {mode} · 缺少图标索引(请运行 tkf-sync)"
        else:
            base = f"{state} · {mode} · {self.db.item_count}件"
        if extra:
            base = f"{base} ({extra})"
        self.tray.update_status(base)

    def _try_reload_icon_index(self) -> None:
        """在后台线程检测并热加载新生成/更新的视觉索引（不阻塞 Qt 主线程，复用已预热的 ONNX 会话）。"""
        if not self._reload_lock.acquire(blocking=False):
            return

        def _reload_bg() -> None:
            try:
                idx_path = self._data_dir / "icon_index.npz"
                if idx_path.exists():
                    try:
                        cur_mtime = idx_path.stat().st_mtime
                        if self.icon_index.total_indexed == 0 or cur_mtime > self._icon_index_mtime + 1e-6:
                            reloaded = IconIndex.load(idx_path)
                            if reloaded.total_indexed > 0:
                                self.icon_index = reloaded
                                self.pipeline.icon_index = reloaded
                                self._icon_index_mtime = cur_mtime
                                self.worker.request_reset()
                                logger.info("检测到新增/更新的视觉索引并已热加载 (%d 条)", reloaded.total_indexed)
                    except Exception as exc:
                        logger.warning("热加载像素视觉索引失败: %s", exc)

                deep_path = self._data_dir / "deep_index.npz"
                model_path = self._data_dir / "models" / DINOV2_MODEL_FILENAME
                if deep_path.exists() and model_path.exists():
                    try:
                        cur_dmtime = deep_path.stat().st_mtime
                        cur_mmtime = model_path.stat().st_mtime
                        old_emb = self.deep_index.embedder if self.deep_index is not None else None
                        # 若 ONNX 模型损坏已标记失败且模型文件未更新，则仅跳过 DINOv2 段而不中断后续检测器热加载
                        skip_deep = (
                            old_emb is not None
                            and old_emb.init_failed
                            and abs(cur_mmtime - old_emb.model_mtime) < 1e-6
                        )
                        if (not skip_deep) and (
                            (not self.deep_index.enabled) or cur_dmtime > self._deep_index_mtime + 1e-6
                        ):
                            reuse = (
                                old_emb
                                if (old_emb is not None and abs(cur_mmtime - old_emb.model_mtime) < 1e-6)
                                else None
                            )
                            reloaded_deep = DeepVisualIndex.load(
                                deep_path, model_path, reuse_embedder=reuse
                            )
                            if reloaded_deep.enabled:
                                reloaded_deep.warm_up()
                                if reloaded_deep.enabled:
                                    self.deep_index = reloaded_deep
                                    self.pipeline.deep_index = reloaded_deep
                                    self.pipeline.weapon_inspector.deep_index = reloaded_deep
                                    self._deep_index_mtime = cur_dmtime
                                    self.worker.request_reset()
                                    logger.info(
                                        "检测到新增/更新的 DINOv2 深度视觉索引并已热加载 (%d 条)",
                                        reloaded_deep.total_indexed,
                                    )
                                else:
                                    # 记录已损坏模型的 init_failed 状态，避免定时轮询反复重试
                                    self.deep_index = reloaded_deep
                    except Exception as exc:
                        logger.warning("热加载 DINOv2 深度视觉索引失败: %s", exc)

                rtmdet_path = self._data_dir / "models" / RTMDET_MODEL_FILENAME
                if rtmdet_path.exists():
                    try:
                        cur_rmtime = rtmdet_path.stat().st_mtime
                        old_rtm = self.pipeline.rtmdet_detector
                        skip_rtm = (
                            old_rtm is not None
                            and old_rtm.init_failed
                            and abs(cur_rmtime - old_rtm.model_mtime) < 1e-6
                        )
                        if (not skip_rtm) and (
                            (old_rtm is None and cur_rmtime > self._rtmdet_model_mtime + 1e-6)
                            or (old_rtm is not None and cur_rmtime > self._rtmdet_model_mtime + 1e-6)
                            or (old_rtm is None and self._rtmdet_model_mtime <= 0.0)
                        ):
                            if verify_model_file(rtmdet_path, RTMDET_4CLS_SPEC):
                                cand_rtm = RtmDetGridDetector(rtmdet_path)
                                if cand_rtm.warm_up():
                                    self.pipeline.rtmdet_detector = cand_rtm
                                    self.pipeline.yolo_detector = None
                                    self._rtmdet_model_mtime = cur_rmtime
                                    self.worker.request_reset()
                                    logger.info("检测到新增/更新的 Apache-2.0 RTMDet-tiny 四类检测模型并已热加载")
                                else:
                                    # 记录损坏文件 mtime 防止 5s 定时无限重试，且绝不覆盖有效旧实例或阻塞 YOLO 回退
                                    self._rtmdet_model_mtime = cur_rmtime
                            else:
                                self._rtmdet_model_mtime = cur_rmtime
                                logger.warning("跳过热加载未通过 SHA-256 校验的 RTMDet-tiny 模型")
                    except Exception as exc:
                        logger.warning("热加载 RTMDet-tiny 模型失败: %s", exc)

                yolo_path = self._data_dir / "models" / YOLO_MODEL_FILENAME
                rtm_active = (
                    self.pipeline.rtmdet_detector is not None
                    and not self.pipeline.rtmdet_detector.init_failed
                )
                if (not rtm_active) and yolo_path.exists():
                    try:
                        cur_ymtime = yolo_path.stat().st_mtime
                        old_yolo = self.pipeline.yolo_detector
                        skip_yolo = (
                            old_yolo is not None
                            and old_yolo.init_failed
                            and abs(cur_ymtime - old_yolo.model_mtime) < 1e-6
                        )
                        if (not skip_yolo) and (
                            old_yolo is None or cur_ymtime > self._yolo_model_mtime + 1e-6
                        ):
                            cand_yolo = YoloGridDetector(yolo_path)
                            if cand_yolo.warm_up():
                                self.pipeline.yolo_detector = cand_yolo
                                self._yolo_model_mtime = cur_ymtime
                                self.worker.request_reset()
                                logger.info("检测到新增/更新的 YOLO11n 物品格检测模型并已热加载")
                            else:
                                self._yolo_model_mtime = cur_ymtime
                    except Exception as exc:
                        logger.warning("热加载 YOLO11n 模型失败: %s", exc)
            finally:
                self._reload_lock.release()

        threading.Thread(target=_reload_bg, daemon=True).start()

    def _on_sync_finished(self, note: str) -> None:
        self._try_reload_icon_index()
        self.assistant_window.refresh_data()
        self._update_tray_status(extra=note)

    def _on_frame_ready(self, rect, out: FrameOutput | None) -> None:
        if rect is None or not rect.is_foreground:
            self.overlay.clear_tags()
            self.overlay.set_status_banner("")
            if self.overlay.isVisible():
                self.overlay.hide()
            return
        self.overlay.sync_to_window(rect)
        if out is None or not out.inventory_open:
            self.overlay.clear_tags()
        else:
            self.overlay.set_tags(
                out.tags,
                cell_px=out.cell_px,
                region_summaries=out.region_summaries,
            )

    def _on_status_banner(self, rect, text: str, auto_clear_ms: int) -> None:
        self._banner_clear_timer.stop()
        if rect is None or not rect.is_foreground or not text:
            self.overlay.set_status_banner("")
            if not self.overlay._tags and self.overlay.isVisible():
                self.overlay.hide()
            return
        self.overlay.sync_to_window(rect)
        self.overlay.set_status_banner(text)
        if auto_clear_ms > 0:
            self._banner_clear_timer.start(auto_clear_ms)

    def _clear_status_banner(self) -> None:
        self.overlay.set_status_banner("")
        if not self.overlay._tags and self.overlay.isVisible():
            self.overlay.hide()

    def _on_switch_trigger_mode(self, trigger_mode: str) -> None:
        if trigger_mode == self.cfg.vision.trigger_mode:
            return
        self.cfg.vision.trigger_mode = trigger_mode
        self.worker.request_reset()
        self.overlay.clear_tags()
        self.overlay.set_status_banner("")
        self._update_tray_status()
        if trigger_mode == "hotkey":
            hk = self.cfg.vision.scan_hotkey.upper()
            ck = self.cfg.vision.clear_hotkey.upper()
            self.tray.show_message(
                "已切换为快捷键高精度模式",
                f"打开背包/仓库后按 {hk} 一键全屏高精度扫描（<3s），按 {ck} 随时隐藏。",
                duration_ms=3000,
            )
        else:
            self.tray.show_message("已切换为自动识别模式", "打开背包后将自动持续识别并锁存静止物品。", duration_ms=2500)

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
        self.assistant_window.refresh_data()
        self._update_tray_status()
        if self.db.item_count == 0:
            self.trigger_background_price_sync()

    def _on_toggle_debug(self, enabled: bool) -> None:
        self.overlay.debug_boxes = enabled
        self.overlay.update()

    def _on_map_toggle_requested(self, game_is_foreground: bool) -> None:
        """全局快捷键 F4 回调：若小地图穿透锁定则先解锁交互；已打开则隐藏；未打开且游戏前台时呼出。"""
        if not self.cfg.maps.enabled:
            return
        if self.map_viewer.isVisible():
            self.map_viewer.toggle_visible()
        elif game_is_foreground:
            self.map_viewer.toggle_visible()

    def _on_toggle_map_from_tray(self) -> None:
        self.map_viewer.toggle_visible()

    def _on_assistant_toggle_requested(self, game_is_foreground: bool) -> None:
        """全局快捷键 F5 回调：游戏前台时呼出战局助手窗，已显示时再次按 F5 立即隐藏。"""
        if not self.cfg.assistant.enabled:
            return
        if self.assistant_window.isVisible():
            self.assistant_window.hide()
        elif game_is_foreground:
            self.assistant_window.toggle_visible()

    def _on_toggle_assistant_from_tray(self) -> None:
        self.assistant_window.toggle_visible()

    def _on_scan_recorded(self, out: FrameOutput) -> None:
        self.assistant_window.record_scan(
            out.tags,
            out.region_summaries,
            mode=self.cfg.game.mode,
            elapsed_ms=out.elapsed_ms,
        )

    def _on_assistant_wishlist_changed(self, new_wishlist: list[str]) -> None:
        self.cfg.display.wishlist_items = list(new_wishlist)
        self.overlay.display_cfg = self.cfg.display
        self.pipeline.cfg = self.cfg
        self.worker.request_reset()
        try:
            saved = save_config(self.cfg, self._config_file)
            self._config_mtime = saved.stat().st_mtime
        except Exception as exc:
            logger.warning("保存愿望单失败: %s", exc)

    def _on_map_viewer_dir_changed(self, new_dir: str) -> None:
        self.cfg.maps.maps_dir = new_dir
        try:
            saved = save_config(self.cfg, self._config_file)
            self._config_mtime = saved.stat().st_mtime
        except Exception as exc:
            logger.warning("保存自定义地图目录失败: %s", exc)

    def _on_open_settings(self) -> None:
        if self._settings_dialog is None:
            self._settings_dialog = SettingsDialog(
                cfg=self.cfg,
                config_file=self._config_file,
                on_saved=self._on_settings_saved,
            )
        else:
            self._settings_dialog.load_from_config(self.cfg)
        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    def _on_settings_saved(self, new_cfg: AppConfig) -> None:
        try:
            if self._config_file.exists():
                self._config_mtime = self._config_file.stat().st_mtime
        except OSError:
            pass
        self._apply_config(new_cfg, notify_title="设置已保存", notify_body="新配置已立即热生效，无需重启。")

    def _backfill_item_requirements_bg(self, mode: str) -> None:
        if not self._sync_lock.acquire(blocking=False):
            return
        try:
            reqs, ok = self.api.fetch_item_requirements(mode=mode)
            if reqs:
                self.db.save_item_requirements(reqs, mode=mode, mark_complete=ok)
                self.worker.request_reset()
                logger.info("已静默补全 %s 任务/藏身处需求角标 (%d 种物品)", mode.upper(), len(reqs))
        except Exception as exc:
            logger.warning("后台补全任务/藏身处需求表失败: %s", exc)
        finally:
            self._sync_lock.release()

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
                # 若旧库升级后尚无英文双语简称、武器配件兼容图谱或禁售弹药包拆包估价，忽略 ETag 触发一次完整同步自动补全
                has_full_meta = (
                    self.db.has_bilingual_names()
                    and self.db.has_weapon_mod_graph()
                    and self.db.has_unpacked_ammo_boxes(mode)
                )
                etag = self.db.last_etag(mode) if has_full_meta else None
                payload = self.api.fetch_items(
                    mode=mode,
                    lang=self.cfg.game.lang,
                    if_none_match=etag,
                )
                self.db.save_sync_payload(payload, mode=mode)
                if payload.not_modified and not self.db.has_item_requirements(mode):
                    reqs, reqs_ok = self.api.fetch_item_requirements(mode=mode)
                    if reqs:
                        self.db.save_item_requirements(reqs, mode=mode, mark_complete=reqs_ok)
                if not payload.not_modified:
                    self.worker.request_reset()
                    logger.info("后台物价刷新成功 (%s, %d 条)", mode.upper(), len(payload.items))
                    self.sync_finished.emit("已更新")
                else:
                    # 即使远端返回 304，若外部脚本刚更新过本地 SQLite/图标索引，手动刷新也应重置缓存立刻生效
                    if manual:
                        self.worker.request_reset()
                    self.sync_finished.emit("最新")
            except Exception as exc:
                logger.warning("后台物价刷新失败，继续使用本地缓存: %s", exc)
                self.sync_finished.emit("离线缓存")
            finally:
                self._sync_lock.release()

        threading.Thread(target=_job, daemon=True).start()

    def _on_hot_reload_tick(self) -> None:
        """每 5 秒检测 config.yaml 修改并即时热生效；每 30 秒顺带检查新生成的视觉索引。"""
        self._hot_reload_ticks += 1
        self._try_hot_reload_config()
        if self._hot_reload_ticks % 6 == 0:
            self._try_reload_icon_index()

    def _apply_config(
        self,
        new_cfg: AppConfig,
        *,
        notify_title: str = "配置热更新",
        notify_body: str = "检测到 config.yaml 修改，新设置已无需重启立即生效。",
    ) -> None:
        old_mode = self.cfg.game.mode
        self.cfg = new_cfg
        self.overlay.display_cfg = new_cfg.display
        self.pipeline.cfg = new_cfg
        self.pipeline.weapon_inspector.fused_confidence = new_cfg.vision.fused_confidence
        self.pipeline.grid_detector.resolution_preset = new_cfg.game.resolution
        self.pipeline.grid_detector.cell_px_override = new_cfg.game.cell_px_override
        self.pipeline.cache.stable_frames_required = max(1, new_cfg.vision.stable_frames_required)
        self.worker.cfg = new_cfg
        scan_hk = new_cfg.vision.scan_hotkey or new_cfg.vision.manual_scan_hotkey
        map_hk = new_cfg.maps.hotkey if new_cfg.maps.enabled else ""
        asst_hk = new_cfg.assistant.hotkey if new_cfg.assistant.enabled else ""
        if hasattr(self.capture, "set_hotkeys"):
            self.capture.set_hotkeys(scan_hk, new_cfg.vision.clear_hotkey, map_hk, asst_hk)
        self.map_viewer.apply_config(new_cfg.maps)
        if not new_cfg.maps.enabled and self.map_viewer.isVisible():
            self.map_viewer.hide()
        self.assistant_window.apply_config(new_cfg)
        if not new_cfg.assistant.enabled and self.assistant_window.isVisible():
            self.assistant_window.hide()
        self.tray.sync_preferences(
            mode=new_cfg.game.mode,
            trigger_mode=new_cfg.vision.trigger_mode,
            scan_hotkey=scan_hk,
            map_hotkey=map_hk,
            assistant_hotkey=asst_hk,
        )
        if new_cfg.game.mode != old_mode:
            self.db.reload(new_cfg.game.mode)
            if self.db.item_count == 0:
                self.trigger_background_price_sync(manual=False)
            elif not self.db.has_item_requirements(new_cfg.game.mode):
                threading.Thread(
                    target=self._backfill_item_requirements_bg,
                    args=(new_cfg.game.mode,),
                    daemon=True,
                ).start()
        self.db.configure_pricing(
            flea_price_strategy=new_cfg.data.flea_price_strategy,
            flea_deduct_fee=new_cfg.data.flea_deduct_fee,
            intel_center_level=new_cfg.data.intel_center_level,
        )
        self.worker.request_reset()
        self.overlay.update()
        self._update_tray_status(extra="配置已热重载")
        if notify_body:
            self.tray.show_message(notify_title, notify_body, duration_ms=2500)

    def _try_hot_reload_config(self) -> None:
        if not self._config_file.exists():
            return
        try:
            cur_mtime = self._config_file.stat().st_mtime
        except OSError:
            return
        if cur_mtime <= self._config_mtime + 1e-6:
            return
        try:
            new_cfg = load_config(self._config_path)
            self._config_mtime = cur_mtime
            self._apply_config(new_cfg)
            logger.info("检测到 config.yaml 变更，已完成不停机热重载")
        except Exception as exc:
            logger.warning("热重载 config.yaml 失败（继续沿用旧配置）: %s", exc)

    def _check_updates_silently(self) -> None:
        if not self.cfg.update.enabled:
            return
        try:
            res = check_for_updates(
                app_dir=_runtime_app_dir(),
                data_dir=self._data_dir,
                timeout_sec=4.0,
                force_if_unknown=False,
                repo=self.cfg.update.repo,
                branch=self.cfg.update.branch,
                github_token=self.cfg.update.github_token,
            )
            if res.has_update and res.short_remote:
                logger.info("检测到新版本: %s (%s)", res.short_remote, res.remote_message)
                self.update_notice.emit(
                    "发现新版本",
                    f"检测到最新版本 {res.short_remote}（{res.remote_message[:40]}），右键托盘点击「发现新版本」即可一键热更新并自动重启生效。",
                    f"发现新版本 {res.short_remote}（点击热更新）",
                )
        except Exception:
            pass

    def trigger_hot_update(self) -> None:
        """托盘菜单一键热更新代码（保留 data/、.venv/、config.yaml），完成后自动无缝重启生效。"""
        if not self._update_lock.acquire(blocking=False):
            self.tray.show_message("正在更新", "热更新任务正在后台进行中，请稍候...", duration_ms=2000)
            return

        self.tray.show_message("检查更新", "正在检查最新版本...", duration_ms=2000)

        def _job() -> None:
            try:
                ucfg = self.cfg.update
                chk = check_for_updates(
                    app_dir=_runtime_app_dir(),
                    data_dir=self._data_dir,
                    timeout_sec=6.0,
                    force_if_unknown=True,
                    repo=ucfg.repo,
                    branch=ucfg.branch,
                    github_token=ucfg.github_token,
                )
                if chk.error:
                    self.update_notice.emit("检查更新失败", chk.error, "检查并热更新程序")
                    return
                if not chk.has_update:
                    self.update_notice.emit(
                        "已是最新版本",
                        f"当前已是最新版本 ({chk.short_remote or chk.short_local})，无需更新。",
                        "检查并热更新程序",
                    )
                    return

                dl_tip = (
                    f"发现新版本 {chk.short_remote}，正在下载独立更新包（完成后自动替换重启，保留 data 与配置）..."
                    if chk.is_release_update
                    else f"发现新版本 {chk.short_remote}，正在下载并增量替换代码（保留本地物价与索引）..."
                )
                self.update_notice.emit(
                    "正在热更新",
                    dl_tip,
                    "正在下载热更新...",
                )
                applied = apply_hot_update(
                    app_dir=_runtime_app_dir(),
                    data_dir=self._data_dir,
                    target_sha=chk.remote_sha,
                    repo=ucfg.repo,
                    branch=ucfg.branch,
                    github_token=ucfg.github_token,
                    asset_url=chk.asset_url,
                    asset_sha256=chk.asset_sha256,
                )
                if not applied.updated:
                    self.update_notice.emit("更新提示", applied.message, "检查并热更新程序")
                    return
                self.update_restart_ready.emit(
                    applied.new_sha or chk.remote_sha,
                    applied.helper_script or "",
                )
            except Exception as exc:
                logger.warning("热更新失败: %s", exc)
                self.update_notice.emit("热更新失败", f"下载或应用更新失败：{exc}", "检查并热更新程序")
            finally:
                self._update_lock.release()

        threading.Thread(target=_job, daemon=True).start()

    def _on_update_notice(self, title: str, body: str, menu_label: str) -> None:
        if menu_label:
            self.tray.set_update_hint(menu_label)
        if body:
            self.tray.show_message(title, body, duration_ms=4000)

    def _on_update_restart_ready(self, new_sha: str, helper_script: str = "") -> None:
        short = (
            new_sha
            if (new_sha and new_sha.lower().startswith("v"))
            else (new_sha[:7] if new_sha else "latest")
        )
        if helper_script:
            logger.info("独立版更新包已就绪 (%s)，正在释放互斥锁并移交后台助手替换重启...", short)
            self.tray.show_message(
                "更新包已就绪",
                f"正在升级至 {short}，程序将自动退出替换并重启生效...",
                duration_ms=2500,
            )
            self.shutdown(quit_app=False)
            _release_single_instance_mutex()
            try:
                launch_frozen_update_helper(helper_script, parent_pid=os.getpid())
            except Exception as exc:
                logger.exception("启动独立版更新助手失败: %s", exc)
                _show_win_dialog(
                    "自动更新失败",
                    f"新版 {short} 已下载但未能启动替换助手（{exc}）。\n请从 GitHub Releases 手动下载覆盖。",
                    is_error=True,
                )
            app = QApplication.instance()
            if app is not None:
                app.quit()
            return

        logger.info("热更新完成 (%s)，正在释放互斥锁并自动重启生效...", short)
        self.tray.show_message("热更新完成", f"已更新至 {short}，正在自动重启生效...", duration_ms=2000)
        self.shutdown(quit_app=False)
        _release_single_instance_mutex()
        try:
            relaunch_current_process()
        except Exception as exc:
            logger.exception("自动重启失败: %s", exc)
            _show_win_dialog(
                "热更新已完成",
                f"代码已成功更新至 {short}，但自动重启未成功（{exc}）。\n请手动重新双击 一键启动.bat 启动新版。",
                is_error=False,
            )
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def shutdown(self, *, quit_app: bool = True) -> None:
        self.refresh_timer.stop()
        self.hot_reload_timer.stop()
        self._banner_clear_timer.stop()
        self.worker.stop()
        self.worker_thread.quit()
        if not self.worker_thread.wait(3500):
            logger.warning("视觉工作线程退出超时，强制终止")
            self.worker_thread.terminate()
            self.worker_thread.wait(1000)
        self.overlay.close()
        self.map_viewer.close()
        self.assistant_window.close()
        if self._settings_dialog is not None:
            self._settings_dialog.close()
        self.tray.hide()
        if quit_app:
            _release_single_instance_mutex()
            app = QApplication.instance()
            if app is not None:
                app.quit()


def _run_runtime_self_check() -> int:
    """无窗口离线自检：验证 Qt 核心界面、OpenCV、ONNXRuntime、RapidOCR 与截图依赖完整无缺失 DLL。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import mss  # noqa: F401
    import onnxruntime as ort
    import rapidfuzz  # noqa: F401
    import rapidocr  # noqa: F401
    from PySide6.QtCore import Qt  # noqa: F401
    from PySide6.QtSvg import QSvgRenderer  # noqa: F401

    if sys.platform == "win32":
        import dxcam  # noqa: F401

    cfg = load_config()
    probe = np.zeros((32, 32, 3), dtype=np.uint8)
    resized = cv2.resize(probe, (16, 16))
    if resized.shape != (16, 16, 3):
        raise RuntimeError(f"OpenCV 自检失败: {resized.shape}")
    providers = ort.get_available_providers()
    if "CPUExecutionProvider" not in providers:
        raise RuntimeError(f"ONNXRuntime 缺少 CPUExecutionProvider: {providers}")

    app = QApplication.instance() or QApplication([])
    overlay = PriceOverlayWindow(cfg.display)
    overlay.close()
    settings = SettingsDialog(cfg, config_file=_runtime_app_dir() / "config.yaml")
    settings.close()
    import tempfile

    viewer = MapViewerWindow(cfg.maps)
    viewer.close()
    with tempfile.TemporaryDirectory(prefix="tkf_selfcheck_", ignore_cleanup_errors=True) as td:
        tmp_db = PriceDatabase(Path(td) / "probe.db", mode=cfg.game.mode)
        assistant = BattleAssistantWindow(cfg, tmp_db)
        assistant.close()
        conn = getattr(tmp_db, "_conn", None)
        if conn is not None:
            conn.close()
    app.quit()
    msg = f"tkf-price {__version__} self-check OK (providers={providers})"
    logger.info(msg)
    print(msg)
    return 0


def main(argv: list[str] | None = None) -> int:
    # 尽早初始化日志文件与全局未捕获异常钩子，确保 --windowed / pythonw.exe 下任何启动错误都留痕并弹窗提醒
    early_log_path = _configure_logging(_runtime_app_dir() / "data")
    is_self_check = bool(argv and "--self-check" in argv) or ("--self-check" in sys.argv[1:])

    def _handle_uncaught(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("未捕获异常导致程序退出:\n%s", tb_text)
        if not is_self_check:
            _show_win_dialog(
                "tkf-price 运行异常",
                f"程序运行遇到异常并已停止：\n{exc_value}\n\n详细日志已保存至：\n{early_log_path}",
                is_error=True,
            )

    sys.excepthook = _handle_uncaught

    try:
        parser = argparse.ArgumentParser(description="逃离塔科夫纯视觉物品价值悬浮窗")
        parser.add_argument("--config", default=None, help="自定义 config.yaml 路径")
        parser.add_argument("--mode", choices=["pvp", "pve"], default=None, help="游戏模式")
        parser.add_argument("--version", action="version", version=f"tkf-price {__version__}")
        parser.add_argument(
            "--self-check",
            action="store_true",
            help="执行无窗口运行时依赖与 Qt 组件自检后退出（打包校验用）",
        )
        args = parser.parse_args(argv)

        if args.self_check:
            is_self_check = True
            return _run_runtime_self_check()

        if not _acquire_single_instance_mutex():
            logger.info("检测到 tkf-price 已在运行，取消重复启动")
            _show_win_dialog(
                "tkf-price 已在运行",
                "逃离塔科夫物品价值悬浮窗已经在后台运行中。\n请查看 Windows 右下角系统托盘图标（可能在 ^ 折叠菜单内）。",
                is_error=False,
            )
            return 0

        cfg = load_config(args.config)
        if args.mode:
            cfg.game.mode = args.mode

        app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
        runtime = TarkovPriceApp(cfg, config_path=args.config)
        runtime.start()
        return app.exec()
    except Exception as exc:
        logger.exception("tkf-price 启动失败")
        if is_self_check:
            print(f"self-check FAILED: {exc}", file=sys.stderr)
        else:
            _show_win_dialog(
                "tkf-price 启动失败",
                f"启动过程中发生错误：\n{exc}\n\n请查看日志文件排查：\n{early_log_path}",
                is_error=True,
            )
        return 1


if __name__ == "__main__":
    sys.exit(main())
