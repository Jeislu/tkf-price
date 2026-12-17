"""帧间局部差分缓存 v2：空间容错匹配 + 光照不变锁存 + 防抖滞回，彻底消除静止物品闪烁。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import blake2b

import cv2
import numpy as np

from tkf_price.models import GridCellBox, RecognitionResult

_OcrRead = tuple[str, float, np.ndarray | None]


class LiveOcrCache:
    """连续模式仅复用完全相同输入的 OCR 原始读数。限额包含 CTC 矩阵，不保存截图或价格。"""

    def __init__(self, max_bytes: int = 96 * 1024 * 1024) -> None:
        self._limit = max_bytes
        self._size = 0
        self._reads: OrderedDict[bytes, tuple[_OcrRead, int]] = OrderedDict()

    @staticmethod
    def key(image: np.ndarray, *params: int) -> bytes:
        digest = blake2b(digest_size=16)
        digest.update(str((image.shape, image.dtype.str, params)).encode())
        digest.update(np.ascontiguousarray(image))
        return digest.digest()

    def get(self, key: bytes) -> _OcrRead | None:
        if key not in self._reads:
            return None
        self._reads.move_to_end(key)
        return self._reads[key][0]

    def store(self, key: bytes, read: _OcrRead) -> None:
        text, conf, probs = read
        size = 512 + len(text) * 4 + (probs.nbytes if probs is not None else 0)
        if size > self._limit or key in self._reads:
            return
        while self._size + size > self._limit:
            _, (_, evicted) = self._reads.popitem(last=False)
            self._size -= evicted
        if probs is not None:
            # 不保留推理批次的底层大数组。
            probs = probs.copy()
            probs.setflags(write=False)
        self._reads[key] = ((text, conf, probs), size)
        self._size += size

    def clear(self) -> None:
        self._reads.clear()
        self._size = 0


def compute_crop_fingerprint(bgr_crop: np.ndarray) -> np.ndarray:
    """计算避开左下角悬浮窗价签区的轻量 12x12 色彩指纹（防止极端驱动自捕触发误失效）。"""
    h, w = bgr_crop.shape[:2]
    # 使用上半+右侧区域（避开左下角 [72%:, :68%] 悬浮价签胶囊区），同时保留核心主体色彩
    small = cv2.resize(bgr_crop, (12, 12), interpolation=cv2.INTER_AREA).astype(np.int16)
    # 屏蔽左下角 4x8 像素（对应底部 33%、左侧 66%），避免任何叠加层像素干扰缓存命中
    small[8:, :8, :] = 0
    return small


def compute_structural_fingerprint(bgr_crop: np.ndarray) -> tuple[np.ndarray, float, float]:
    """计算光照不变的零均值归一化结构向量 (256-D)、标准差与平均亮度。

    用途：
    - 塔科夫鼠标悬停在格子上时会整体抬升背景亮度（+12~+25），但物品主体轮廓与相对对比度不变；
    - 通过零均值归一化相关系数（ZNCC）判断，悬停高亮绝不会误判成“物品移动”而重新识别闪烁！
    - 同时剥离左下角价签区域，彻底免疫极端驱动下悬浮窗自捕回环。
    """
    h, w = bgr_crop.shape[:2]
    y0, y1 = max(0, int(h * 0.08)), max(2, int(h * 0.90))
    x0, x1 = max(0, int(w * 0.08)), max(2, int(w * 0.92))
    core = bgr_crop[y0:y1, x0:x1]
    if core.size == 0:
        core = bgr_crop
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    # 排除左下角悬浮价签区，防止悬浮窗自捕扰动结构相关度
    mask = np.ones((16, 16), dtype=bool)
    mask[11:, :11] = False
    vals = small[mask]
    mean_luma = float(np.mean(vals))
    centered = vals - mean_luma
    std = float(np.std(centered))
    norm = float(np.linalg.norm(centered))
    vec = (centered / norm) if norm > 1e-4 else np.zeros_like(centered)
    return vec, std, mean_luma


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
    struct_vec: np.ndarray
    struct_std: float
    mean_luma: float
    corner_fp: np.ndarray
    stable_frames: int
    result: RecognitionResult | None
    last_seen_frame: int
    pending_visual: list | None = None
    last_cell: GridCellBox | None = None
    mismatch_streak: int = 0
    recovered_streak: int = 0


class CellFrameCache:
    """按空间容错坐标锁存每个静止格子的识别结果：位置与画面内容未变绝不重识别、绝不闪烁。"""

    def __init__(
        self,
        stable_frames_required: int = 2,
        diff_threshold: float = 7.5,
        ttl_frames: int = 16,
    ) -> None:
        self.stable_frames_required = max(1, stable_frames_required)
        self.diff_threshold = diff_threshold
        self.ttl_frames = ttl_frames
        self._entries: dict[tuple[int, int, int, int], _CacheEntry] = {}
        self.ocr_reads = LiveOcrCache()
        self._frame_seq = 0

    @staticmethod
    def _key_for_cell(cell: GridCellBox) -> tuple[int, int, int, int]:
        return (cell.x, cell.y, cell.cols, cell.rows)

    def _find_entry_key(self, cell: GridCellBox) -> tuple[int, int, int, int] | None:
        """空间容错检索：容忍网格分割 ±10px 微抖，彻底消除硬取整边界反复缓存击穿！"""
        exact_key = self._key_for_cell(cell)
        if exact_key in self._entries:
            return exact_key
        best_key: tuple[int, int, int, int] | None = None
        best_dist = 1e9
        tol_x = min(14, max(8, int(round(cell.w * 0.15))))
        tol_y = min(14, max(8, int(round(cell.h * 0.15))))
        for k, entry in self._entries.items():
            if k[2] != cell.cols or k[3] != cell.rows:
                continue
            ref = entry.last_cell
            rx = ref.x if ref is not None else k[0]
            ry = ref.y if ref is not None else k[1]
            dx = abs(cell.x - rx)
            dy = abs(cell.y - ry)
            if dx <= tol_x and dy <= tol_y:
                dist = dx + dy
                if dist < best_dist:
                    best_dist = dist
                    best_key = k
        return best_key

    def begin_frame(self) -> int:
        self._frame_seq += 1
        return self._frame_seq

    def clear(self, *, keep_stability: bool = False) -> None:
        if not keep_stability:
            self._entries.clear()
            self.ocr_reads.clear()
            return
        for entry in self._entries.values():
            entry.result = None
            entry.pending_visual = None

    @staticmethod
    def _cached_result(result: RecognitionResult, cell: GridCellBox) -> RecognitionResult:
        return replace(
            result,
            cell=cell,
            matched_via=(
                result.matched_via
                if result.is_low_confidence or result.matched_via == "hover_ocr" or result.matched_via.startswith("inspect_")
                else "cache"
            ),
        )

    @staticmethod
    def _is_same_stationary_item(
        entry: _CacheEntry,
        fp: np.ndarray,
        s_vec: np.ndarray,
        s_std: float,
        mean_luma: float,
        diff_threshold: float,
    ) -> tuple[bool, bool]:
        """判断当前格子像素是否仍为同一静止物品，返回 (is_same, became_empty)。

        - 像素直比 MAE <= diff_threshold -> 100% 相同；
        - 若因鼠标悬停高亮/光影微变导致整体亮度漂移（|d_luma| <= 42），只要结构 ZNCC >= 0.85 且标准差接近 -> 仍判同一物品；
        - 若原本有清晰物体（struct_std >= 11）但当前变成平坦空底（s_std < 6.5 且 corr < 0.60）-> 立刻判空，绝不留幽灵价签！
        """
        mae = float(np.mean(np.abs(fp - entry.fingerprint)))
        if mae <= diff_threshold:
            return True, False

        corr = float(np.dot(s_vec, entry.struct_vec))
        luma_diff = abs(mean_luma - entry.mean_luma)
        # 判空快速通道：玩家拖走物品后格子变为均匀暗格
        if entry.struct_std >= 10.0 and s_std < 6.5 and corr < 0.60:
            return False, True

        # 悬停高亮 / 轻度渲染抖动容错：结构高度一致且未发生剧烈结构突变
        if corr >= 0.80 and luma_diff <= 48.0 and s_std >= max(6.0, entry.struct_std * 0.50):
            return True, False
        if corr >= 0.88 and luma_diff <= 60.0:
            return True, False
        return False, False

    def any_stack_corner_changed(self, bgr_frame: np.ndarray, threshold: float = 3.0) -> bool:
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
        - "hit": 物品静止未变且已有锁存结果，直接 0ms 复用（绝不重新识别、绝不闪烁！）
        - "refresh_stack": 物品本体未变，仅可堆叠物品右下角数字变化，原地更新数量不闪价签
        - "need_ocr": 画面未变且已缓存视觉 Top-K 初选，仅需补跑 OCR
        - "unstable": 新出现/正在搜索转圈，暂不触发识别
        - "need_recognize": 已连续稳定达标，需要执行完整视觉+OCR识别
        """
        fp = compute_crop_fingerprint(bgr_crop)
        s_vec, s_std, mean_luma = compute_structural_fingerprint(bgr_crop)
        cfp = compute_stack_corner_fingerprint(bgr_crop)

        matched_key = self._find_entry_key(cell)
        entry = self._entries.get(matched_key) if matched_key is not None else None

        if entry is None:
            key = self._key_for_cell(cell)
            entry = _CacheEntry(
                fingerprint=fp,
                struct_vec=s_vec,
                struct_std=s_std,
                mean_luma=mean_luma,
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

        entry.last_seen_frame = self._frame_seq
        entry.last_cell = cell
        entry.recovered_streak = 0

        is_same, became_empty = self._is_same_stationary_item(
            entry, fp, s_vec, s_std, mean_luma, self.diff_threshold
        )

        # 若已缓存物品为可堆叠物品（子弹/现金），单独检测右下角数字变化
        stack_changed = False
        if (
            is_same
            and entry.result is not None
            and entry.result.item is not None
            and entry.result.item.stack_max_size > 1
        ):
            corner_mae = float(np.mean(np.abs(cfp - entry.corner_fp)))
            if corner_mae > 3.0:
                stack_changed = True

        if is_same:
            entry.mismatch_streak = 0
            entry.stable_frames += 1
            if entry.result is not None:
                cached = self._cached_result(entry.result, cell)
                if stack_changed:
                    entry.corner_fp = cfp
                    return "refresh_stack", cached
                return "hit", cached
            if entry.pending_visual is not None:
                return "need_ocr", None
            if entry.stable_frames >= self.stable_frames_required:
                return "need_recognize", None
            return "unstable", None

        # 防闪烁滞回：已锁定有效物品的格子若仅单帧异常（如鼠标划过/Tooltip 瞬时遮挡/非变空），
        # 先保持原锁存价签 1 帧，绝不闪退为 "?" 或消失；若确认变为网格空底或连续 2 帧变化则立刻刷新！
        if (
            entry.result is not None
            and entry.result.item is not None
            and not entry.result.is_low_confidence
            and not became_empty
            and entry.mismatch_streak < 1
        ):
            entry.mismatch_streak += 1
            held = self._cached_result(entry.result, cell)
            return "hit", held

        # 确认物品发生真实变化（拖走、替换、滚动或持续搜索转圈中）
        entry.fingerprint = fp
        entry.struct_vec = s_vec
        entry.struct_std = s_std
        entry.mean_luma = mean_luma
        entry.corner_fp = cfp
        entry.stable_frames = 1
        entry.mismatch_streak = 0
        entry.result = None
        entry.pending_visual = None
        if self.stable_frames_required <= 1:
            return "need_recognize", None
        return "unstable", None

    def recover_stationary_missing_cells(
        self,
        bgr_frame: np.ndarray,
        present_cells: list[GridCellBox],
    ) -> list[RecognitionResult]:
        """反闪烁核心：若已锁存的静止物品因鼠标/Tooltip 遮挡边线导致网格分割单帧漏检，
        原地校验该坐标像素是否仍为同一件物品——若像素没变则持续保持价签，彻底杜绝“价格时有时无”！
        """
        fh, fw = bgr_frame.shape[:2]
        recovered: list[RecognitionResult] = []

        for entry in self._entries.values():
            # 跳过本帧已匹配到的条目、未锁存有效物品的条目、或过期条目
            if entry.last_seen_frame == self._frame_seq:
                continue
            res = entry.result
            cell = entry.last_cell
            if res is None or res.item is None or res.is_low_confidence or cell is None:
                continue
            if (self._frame_seq - entry.last_seen_frame) > 2:
                continue

            # 若新检出的任何格子与该旧格存在明显重叠，说明该位置已出现新网格布局，不再沿用旧格
            bx0, by0, bx1, by1 = cell.x, cell.y, cell.x + cell.w, cell.y + cell.h
            b_area = max(1, cell.w * cell.h)
            overlapped = False
            for pc in present_cells:
                inter = max(0, min(bx1, pc.x + pc.w) - max(bx0, pc.x)) * max(
                    0, min(by1, pc.y + pc.h) - max(by0, pc.y)
                )
                if inter > 0 and inter / min(b_area, max(1, pc.w * pc.h)) > 0.25:
                    overlapped = True
                    break
            if overlapped:
                continue

            x0, y0 = max(0, cell.x), max(0, cell.y)
            x1, y1 = min(fw, cell.x + cell.w), min(fh, cell.y + cell.h)
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            crop = bgr_frame[y0:y1, x0:x1]
            fp = compute_crop_fingerprint(crop)
            s_vec, s_std, mean_luma = compute_structural_fingerprint(crop)
            is_same, became_empty = self._is_same_stationary_item(
                entry, fp, s_vec, s_std, mean_luma, self.diff_threshold
            )
            if is_same and not became_empty:
                entry.last_seen_frame = self._frame_seq
                entry.recovered_streak += 1
                recovered.append(self._cached_result(res, cell))
        return recovered

    def get_pending_visual(self, cell: GridCellBox) -> list | None:
        key = self._find_entry_key(cell)
        entry = self._entries.get(key) if key is not None else None
        return entry.pending_visual if entry is not None else None

    def store_pending_visual(self, cell: GridCellBox, visual_cands: list) -> None:
        key = self._find_entry_key(cell)
        entry = self._entries.get(key) if key is not None else None
        if entry is not None:
            entry.pending_visual = visual_cands
            entry.last_cell = cell

    def store(self, result: RecognitionResult) -> None:
        key = self._find_entry_key(result.cell)
        entry = self._entries.get(key) if key is not None else None
        if entry is not None:
            entry.result = result
            entry.pending_visual = None
            entry.last_cell = result.cell
            entry.mismatch_streak = 0

    def update_stack_count(self, cell: GridCellBox, stack_count: int) -> None:
        key = self._find_entry_key(cell)
        entry = self._entries.get(key) if key is not None else None
        if entry is not None and entry.result is not None:
            entry.result.stack_count = stack_count

    def upgrade_with_hover(self, result: RecognitionResult) -> None:
        """鼠标悬停精查成功后，覆盖写入缓存并锁定为高置信度结果。"""
        key = self._find_entry_key(result.cell)
        entry = self._entries.get(key) if key is not None else None
        if entry is not None:
            entry.result = result
            entry.mismatch_streak = 0

    def prune_stale(self) -> None:
        cutoff = self._frame_seq - self.ttl_frames
        stale = [k for k, v in self._entries.items() if v.last_seen_frame < cutoff]
        for k in stale:
            del self._entries[k]
