"""帧间局部差分缓存：静态格子 0ms 复用，自动过滤搜索转圈动画。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from tkf_price.models import GridCellBox, RecognitionResult


def compute_crop_fingerprint(bgr_crop: np.ndarray) -> np.ndarray:
    """计算轻量 12x12 下采样亮度+色彩指纹，用于极速帧间变化判断。"""
    small = cv2.resize(bgr_crop, (12, 12), interpolation=cv2.INTER_AREA)
    return small.astype(np.int16)


def compute_stack_corner_fingerprint(bgr_crop: np.ndarray) -> np.ndarray:
    """提取右下角堆叠数量区轻量指纹（检测子弹/现金原地拆分或合并数量变化）。"""
    h, w = bgr_crop.shape[:2]
    corner = bgr_crop[int(h * 0.70) :, int(w * 0.35) :]
    if corner.size == 0:
        return np.zeros((6, 10), dtype=np.int16)
    gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (10, 6), interpolation=cv2.INTER_AREA).astype(np.int16)


@dataclass
class _CacheEntry:
    fingerprint: np.ndarray
    corner_fp: np.ndarray
    stable_frames: int
    result: RecognitionResult | None
    last_seen_frame: int
    pending_visual: list | None = None
    last_cell: GridCellBox | None = None


class CellFrameCache:
    """按空间量化坐标缓存每个格子的识别结果、待补齐 OCR 的视觉初选与稳定性状态。"""

    def __init__(
        self,
        stable_frames_required: int = 2,
        diff_threshold: float = 5.5,
        ttl_frames: int = 12,
    ) -> None:
        self.stable_frames_required = max(1, stable_frames_required)
        self.diff_threshold = diff_threshold
        self.ttl_frames = ttl_frames
        self._entries: dict[tuple[int, int, int, int], _CacheEntry] = {}
        self._frame_seq = 0

    @staticmethod
    def _key_for_cell(cell: GridCellBox) -> tuple[int, int, int, int]:
        # 4px 空间量化，容忍窗口/滚动微小抖动
        return (cell.x // 4, cell.y // 4, cell.cols, cell.rows)

    def begin_frame(self) -> int:
        self._frame_seq += 1
        return self._frame_seq

    def clear(self) -> None:
        self._entries.clear()

    def any_stack_corner_changed(self, bgr_frame: np.ndarray, threshold: float = 2.5) -> bool:
        """极速校验已缓存的可堆叠格子右下角数字是否原地变动（防止全帧短路掩盖子弹/现金拆分）。"""
        fh, fw = bgr_frame.shape[:2]
        for entry in self._entries.values():
            res = entry.result
            cell = entry.last_cell
            if (
                res is None
                or cell is None
                or res.item is None
                or res.item.stack_max_size <= 1
            ):
                continue
            x0, y0 = max(0, cell.x), max(0, cell.y)
            x1, y1 = min(fw, cell.x + cell.w), min(fh, cell.y + cell.h)
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            cfp = compute_stack_corner_fingerprint(bgr_frame[y0:y1, x0:x1])
            if float(np.mean(np.abs(cfp - entry.corner_fp))) > threshold:
                return True
        return False

    def check_cell(
        self,
        cell: GridCellBox,
        bgr_crop: np.ndarray,
    ) -> tuple[str, RecognitionResult | None]:
        """检查格子状态，返回 (status, cached_result)：
        - "hit": 画面未变且已有最终识别结果，直接 0ms 复用
        - "need_ocr": 画面未变且已缓存视觉 Top-K 初选，仅需补跑 OCR（彻底消除 O(N^2) 重复视觉匹配！）
        - "unstable": 画面刚变化/正在搜索转圈，暂不触发识别
        - "need_recognize": 已连续稳定达标，需要执行完整视觉+OCR识别
        """
        key = self._key_for_cell(cell)
        fp = compute_crop_fingerprint(bgr_crop)
        cfp = compute_stack_corner_fingerprint(bgr_crop)
        entry = self._entries.get(key)

        if entry is None:
            entry = _CacheEntry(
                fingerprint=fp,
                corner_fp=cfp,
                stable_frames=1,
                result=None,
                last_seen_frame=self._frame_seq,
                last_cell=cell,
            )
            self._entries[key] = entry
            if self.stable_frames_required <= 1:
                return "need_recognize", None
            return "unstable", None

        mae = float(np.mean(np.abs(fp - entry.fingerprint)))
        entry.last_seen_frame = self._frame_seq
        entry.last_cell = cell

        # 若已缓存物品为可堆叠物品（子弹/现金），同时校验右下角数字区是否原地变化（如 60 发拆成 30 发）
        stack_changed = False
        if (
            entry.result is not None
            and entry.result.item is not None
            and entry.result.item.stack_max_size > 1
        ):
            corner_mae = float(np.mean(np.abs(cfp - entry.corner_fp)))
            if corner_mae > 2.5:
                stack_changed = True

        if mae <= self.diff_threshold and not stack_changed:
            entry.stable_frames += 1
            if entry.result is not None:
                # 同步最新几何坐标
                cached = RecognitionResult(
                    cell=cell,
                    item=entry.result.item,
                    confidence=entry.result.confidence,
                    is_low_confidence=entry.result.is_low_confidence,
                    matched_via="cache" if entry.result.matched_via != "hover_ocr" else "hover_ocr",
                    ocr_text=entry.result.ocr_text,
                    stack_count=entry.result.stack_count,
                )
                return "hit", cached
            if entry.pending_visual is not None:
                return "need_ocr", None
            if entry.stable_frames >= self.stable_frames_required:
                return "need_recognize", None
            return "unstable", None

        # 画面发生显著变化（物品移动、数量拆分、刚搜出、或搜索转圈中）
        entry.fingerprint = fp
        entry.corner_fp = cfp
        entry.stable_frames = 1
        entry.result = None
        entry.pending_visual = None
        if self.stable_frames_required <= 1:
            return "need_recognize", None
        return "unstable", None

    def get_pending_visual(self, cell: GridCellBox) -> list | None:
        entry = self._entries.get(self._key_for_cell(cell))
        return entry.pending_visual if entry is not None else None

    def store_pending_visual(self, cell: GridCellBox, visual_cands: list) -> None:
        entry = self._entries.get(self._key_for_cell(cell))
        if entry is not None:
            entry.pending_visual = visual_cands
            entry.last_cell = cell

    def store(self, result: RecognitionResult) -> None:
        key = self._key_for_cell(result.cell)
        entry = self._entries.get(key)
        if entry is not None:
            entry.result = result
            entry.pending_visual = None
            entry.last_cell = result.cell

    def upgrade_with_hover(self, result: RecognitionResult) -> None:
        """鼠标悬停精查成功后，覆盖写入缓存并锁定为高置信度结果。"""
        key = self._key_for_cell(result.cell)
        entry = self._entries.get(key)
        if entry is not None:
            entry.result = result

    def prune_stale(self) -> None:
        cutoff = self._frame_seq - self.ttl_frames
        stale = [k for k, v in self._entries.items() if v.last_seen_frame < cutoff]
        for k in stale:
            del self._entries[k]
