"""自适应网格检测与多格物品连通分割 v4（分辨率自适应步长 + 区域相对边线阈值 + 矩形闭包 + 去网格纹理判空）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from tkf_price.models import GridCellBox

if TYPE_CHECKING:
    from tkf_price.vision.rtmdet_detector import RtmDetDetectionResult
    from tkf_price.vision.yolo_detector import YoloDetectionResult

# 支持 1080p（~63px）、2K（~84px）、21:9 带鱼屏（63/84px）与 4K（~126px）主流分辨率
BASE_CELL_RATIO = 63.0 / 1080.0
MIN_CELL_PX = 56
MAX_CELL_PX = 140

# 主流 1080p / 2K / 21:9 带鱼屏 / 4K 分辨率预设 -> 标准基准单格像素（严格随垂直分辨率 H 线性缩放：H * 63 / 1080）
RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "1080p": (1920, 1080),
    "1920x1080": (1920, 1080),
    "1728x1080": (1728, 1080),
    "1440x1080": (1440, 1080),
    "2560x1080": (2560, 1080),
    "1440p": (2560, 1440),
    "2k": (2560, 1440),
    "2560x1440": (2560, 1440),
    "2304x1440": (2304, 1440),
    "1920x1440": (1920, 1440),
    "3440x1440": (3440, 1440),
    "4k": (3840, 2160),
    "2160p": (3840, 2160),
    "3840x2160": (3840, 2160),
}
_RES_RE = re.compile(r"^\s*(\d{3,4})\s*[xX×]\s*(\d{3,4})\s*$")


def compute_ui_horizontal_bounds(frame_w: int, frame_h: int) -> tuple[int, int]:
    """返回塔科夫背包/仓库主 UI 的水平基准范围 `(ui_x0, ui_w)`。

    - 标准 4:3 / 16:10 / 16:9（纵横比 <= 1.85）：铺满整屏 `(0, frame_w)`；
    - 21:9 / 32:9 超宽带鱼屏（纵横比 > 1.85，如 2560×1080 / 3440×1440）：
      塔科夫原生将角色与仓库 UI 居中锚定在 16:9 中心画幅内，避免左右留白干扰区域划分与状态检测。
    """
    if frame_w <= 0 or frame_h <= 0:
        return 0, max(0, frame_w)
    if (frame_w / float(frame_h)) > 1.85:
        ui_w = min(frame_w, max(1, int(round(frame_h * 16.0 / 9.0))))
        ui_x0 = max(0, (frame_w - ui_w) // 2)
        return ui_x0, ui_w
    return 0, frame_w


def parse_resolution_expected_cell(resolution_preset: str) -> float | None:
    """解析用户配置的分辨率预设，返回对应理论单格像素；'auto' 返回 None。"""
    key = (resolution_preset or "auto").strip().lower()
    if not key or key == "auto":
        return None
    if key in RESOLUTION_PRESETS:
        _, h = RESOLUTION_PRESETS[key]
        return float(np.clip(h * BASE_CELL_RATIO, MIN_CELL_PX, MAX_CELL_PX))
    m = _RES_RE.match(key)
    if m:
        h = int(m.group(2))
        return float(np.clip(h * BASE_CELL_RATIO, MIN_CELL_PX, MAX_CELL_PX))
    return None


@dataclass(slots=True)
class DetectedGridRegion:
    x: int
    y: int
    w: int
    h: int
    cols: int
    rows: int
    xs: list[int]
    ys: list[int]


@dataclass
class GridDetectionOutput:
    cell_px: float
    regions: list[DetectedGridRegion]
    items: list[GridCellBox]


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class GridDetector:
    """从整屏或局部游戏截图中自适应定位背包/胸挂/仓库/搜索箱网格并精确切分物品。"""

    def __init__(
        self,
        resolution_preset: str = "auto",
        cell_px_override: float = 0.0,
        empty_blur_std_threshold: float = 7.5,
    ) -> None:
        self.resolution_preset = resolution_preset
        self.cell_px_override = float(cell_px_override or 0.0)
        self.empty_blur_std_threshold = empty_blur_std_threshold

    def detect(self, bgr_frame: np.ndarray) -> GridDetectionOutput:
        h, w = bgr_frame.shape[:2]
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        gray_f = gray.astype(np.float32)

        # 分辨率自适应脊谷采样步长（720p~1440p 边框锐利取 2px；4K 宽边框取 3px）
        ridge_stride = 2 if h <= 1800 else 3

        # 1. 快速提取分辨率自适应脊/谷与低饱和直边线
        raw_h, raw_v, border_h, border_v, rv_h, rv_v, sstep_h, sstep_v = (
            self._extract_border_skeleton(bgr_frame, gray, gray_f, stride=ridge_stride)
        )

        # 2. 按分辨率自适应直线核过滤噪点，结合预设/覆写精确锁定单格步长 cell_px
        preset_cell = parse_resolution_expected_cell(self.resolution_preset)
        if self.cell_px_override >= MIN_CELL_PX:
            cell_px = float(np.clip(self.cell_px_override, MIN_CELL_PX, MAX_CELL_PX))
        else:
            ref_cell = preset_cell or float(np.clip(h * BASE_CELL_RATIO, MIN_CELL_PX, MAX_CELL_PX))
            init_len = max(18, int(round(ref_cell * 0.44)))
            init_h = cv2.morphologyEx(
                raw_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (init_len, 1))
            )
            init_v = cv2.morphologyEx(
                raw_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, init_len))
            )
            cell_px = self._estimate_cell_pitch(
                init_h, init_v, w, h, preset_cell=preset_cell
            )

        # 3. 用与 cell_px 成比例的线核提取容器网格骨架；先屏蔽顶/底系统菜单条防止整屏连成单个超大连通域
        line_len = max(24, int(round(cell_px * 0.58)))
        h_mask = cv2.morphologyEx(
            raw_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1))
        )
        v_mask = cv2.morphologyEx(
            raw_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len))
        )
        if h >= 640:
            top_bar_cut = int(round(h * 0.052))
            bot_bar_cut = int(round(h * 0.935))
            h_mask[:top_bar_cut, :] = 0
            v_mask[:top_bar_cut, :] = 0
            h_mask[bot_bar_cut:, :] = 0
            v_mask[bot_bar_cut:, :] = 0

            # 切断纵贯全屏的纯白 UI 分栏滚动条（如 4:3/1440×1080 舔包界面的白色分栏滚动条），
            # 防止左/中/右三大面板跨栏粘连成超宽连通域吞没整个安全箱与穿戴槽（修复 extra_05 Kappa 7件 + Killa！）
            mid_y0, mid_y1 = int(round(h * 0.08)), int(round(h * 0.90))
            mid_g = gray[mid_y0:mid_y1, :]
            white_bar_cols = np.where(np.mean(mid_g >= 200, axis=0) >= 0.45)[0]
            if white_bar_cols.size > 0:
                pad_bar = max(5, int(round(cell_px * 0.10)))
                for bx in white_bar_cols:
                    x_lo = max(0, int(bx) - pad_bar)
                    x_hi = min(w, int(bx) + pad_bar + 1)
                    h_mask[:, x_lo:x_hi] = 0
                    v_mask[:, x_lo:x_hi] = 0
                # 仅在已存在全屏分栏白条时，同步切断左中栏交界 (22%..36% 屏宽) 的细长滚动槽，绝不误伤中右区背包格线
                tall_v_cols = np.where(np.mean(v_mask[mid_y0:mid_y1, :] > 0, axis=0) >= 0.68)[0]
                for tx in tall_v_cols:
                    if int(w * 0.22) <= int(tx) <= int(w * 0.36) and float(np.mean(mid_g[:, int(tx)] >= 170)) >= 0.18:
                        h_mask[:, max(0, int(tx) - 4) : min(w, int(tx) + 5)] = 0
                        v_mask[:, max(0, int(tx) - 4) : min(w, int(tx) + 5)] = 0

        # 3.5. 顶层容器弹窗 Z-Order 分层检测（如 钥匙收纳/物品箱 叠在背包或仓库上方时先抠出顶层弹窗防跨层粘连）
        popup_regions: list[DetectedGridRegion] = []
        active_popup_rects: list[tuple[int, int, int, int]] = []
        bg_h_mask = h_mask
        bg_v_mask = v_mask
        popups = self._detect_popup_windows(bgr_frame, gray, rv_h, rv_v, cell_px, w, h)
        if popups:
            bg_h_mask = h_mask.copy()
            bg_v_mask = v_mask.copy()
            for px, py, pw, ph, gy0 in popups:
                p_h = np.zeros_like(h_mask)
                p_v = np.zeros_like(v_mask)
                ix0, iy0 = max(0, px + 1), max(0, gy0)
                ix1, iy1 = min(w, px + pw - 1), min(h, py + ph - 1)
                if ix1 - ix0 >= int(cell_px * 1.5) and iy1 - iy0 >= int(cell_px * 1.5):
                    # 仅取未被更高 Z-Order 弹窗遮挡的可见区（完美支持 3 个重叠弹药箱分层提取！）
                    p_h[iy0:iy1, ix0:ix1] = bg_h_mask[iy0:iy1, ix0:ix1]
                    p_v[iy0:iy1, ix0:ix1] = bg_v_mask[iy0:iy1, ix0:ix1]
                    sub_regs = self._find_grid_regions(
                        gray, p_h, p_v, border_h, border_v, cell_px, w, h
                    )
                    if sub_regs:
                        popup_regions.extend(sub_regs)
                        active_popup_rects.append((px, py, pw, ph))
                        # 从背景及更低 Z 层挖空当前弹窗覆盖区，彻底杜绝跨层格线穿透！
                        bg_h_mask[py : py + ph, px : px + pw] = 0
                        bg_v_mask[py : py + ph, px : px + pw] = 0

        # 4. 对每个连通容器面板执行递归 X-Y 暗槽子口袋切分与相位锁定，并剔除嵌套伪小框
        bg_regions = self._find_grid_regions(
            gray, bg_h_mask, bg_v_mask, border_h, border_v, cell_px, w, h
        )
        regions = popup_regions + bg_regions

        # 5. 按 Z-Order 分层提取物品：先保留顶层弹窗全部物品，再剔除被弹窗遮挡的底层伪大框，防止底层吞并顶层！
        quickbar_y = int(round(h * 0.885)) if h >= 700 else h
        top_quickbar_y = int(round(h * 0.045)) if h >= 700 else 0
        # 4:3 屏快捷栏横向覆盖更宽，宽屏限定居中以免截断右侧仓库底行
        qb_x_min = 0.18 * w if (w / max(1, h)) < 1.50 else 0.22 * w
        qb_x_max = 0.84 * w if (w / max(1, h)) < 1.50 else 0.72 * w
        # 左侧左下角角色负重/血量/水分/能量 HUD 状态条区域（如 43.1/86 kg  440/440），绝非物品格
        status_hud_y = int(round(h * 0.815)) if h >= 700 else h
        status_hud_x = int(round(w * 0.34)) if w >= 1000 else 0

        def _is_popup_title_bar(b: GridCellBox) -> bool:
            """拦截未被顶层弹窗完全遮蔽的弹窗深灰标题栏（如 beg_11 弹药箱 'VSS' 标题栏被框成 5x1 幽灵枪械）。"""
            if b.rows != 1 or b.cols < 3 or b.h < 28 or b.w < 90:
                return False
            patch = gray[b.y : min(h, b.y + b.h), b.x : min(w, b.x + b.w)]
            if patch.size == 0 or patch.shape[0] < 24 or patch.shape[1] < 80:
                return False
            ph_p, pw_p = patch.shape
            row_means = patch.mean(axis=1)
            mid_lo = max(6, int(round(ph_p * 0.22)))
            mid_hi = min(ph_p - 4, int(round(ph_p * 0.62)))
            if mid_hi <= mid_lo:
                return False
            # 塔科夫弹窗标题栏特征：y∈[22%..62%] 存在贯通纯黑底分隔线 (mean<=8)，其上为均匀暗灰条 (mean<=48)，
            # 且右上角存在纯白/极亮 '×' 关闭按钮 (max>=220)
            dark_sep_rel = int(np.argmin(row_means[mid_lo:mid_hi]))
            dark_sep_y = mid_lo + dark_sep_rel
            if float(row_means[dark_sep_y]) > 9.0:
                return False
            top_strip = patch[max(1, dark_sep_y - 18) : dark_sep_y, :]
            if top_strip.size == 0 or float(top_strip.mean()) > 48.0 or float(top_strip.std()) > 45.0:
                return False
            tr_corner = patch[1 : dark_sep_y + 1, max(0, pw_p - max(24, int(round(cell_px * 0.45)))) :]
            return tr_corner.size > 0 and float(tr_corner.max()) >= 220.0

        def _extract_layer(layer_regs: list[DetectedGridRegion]) -> list[GridCellBox]:
            layer_items: list[GridCellBox] = []
            for reg in layer_regs:
                for box in self._extract_items_in_region(
                    bgr_frame, gray, gray_f, rv_h, rv_v, reg, cell_px
                ):
                    cy = box.y + box.h * 0.5
                    cx = box.x + box.w * 0.5
                    if box.y < top_quickbar_y:
                        continue
                    if cy >= quickbar_y and (qb_x_min <= cx <= qb_x_max):
                        continue
                    if reg.rows <= 2 and cy >= status_hud_y and cx <= status_hud_x:
                        continue
                    if _is_popup_title_bar(box):
                        continue
                    layer_items.append(box)
            return self._deduplicate_boxes(layer_items)

        popup_items = _extract_layer(popup_regions)
        bg_items_raw = _extract_layer(bg_regions)
        if active_popup_rects:
            bg_items: list[GridCellBox] = []
            for box in bg_items_raw:
                bx0, by0, bx1, by1 = box.x, box.y, box.x + box.w, box.y + box.h
                b_area = max(1, box.w * box.h)
                occluded = False
                for px, py, pw, ph in active_popup_rects:
                    inter = max(0, min(bx1, px + pw) - max(bx0, px)) * max(
                        0, min(by1, py + ph) - max(by0, py)
                    )
                    if inter > 0 and inter / min(b_area, max(1, pw * ph)) > 0.15:
                        occluded = True
                        break
                if not occluded:
                    bg_items.append(box)
        else:
            bg_items = bg_items_raw

        items = popup_items + bg_items
        return GridDetectionOutput(cell_px=cell_px, regions=regions, items=items)

    @staticmethod
    def _detect_popup_windows(
        bgr: np.ndarray,
        gray: np.ndarray,
        rv_h: np.ndarray,
        rv_v: np.ndarray,
        cell_px: float,
        frame_w: int,
        frame_h: int,
    ) -> list[tuple[int, int, int, int, int]]:
        """检测塔科夫浮动容器弹窗（如钥匙收纳/物品箱/垃圾箱），返回 [(x, y, w, h, grid_y0), ...]。

        塔科夫容器弹窗拥有极强几何指纹：
        1. 四周封闭的 1~2px 中性亮灰外框（gray 88~165，强脊高 rv >= 18），外侧紧贴纯黑阴影（<= 14）
        2. 顶部存在高度约 0.30~0.68 * cell_px 的暗色标题栏（中位灰度 18~55）及底部黑分隔线
        """
        if frame_w < 640 or frame_h < 480:
            return []
        b, g, r = cv2.split(bgr)
        max_c = np.maximum(np.maximum(b, g), r)
        min_c = np.minimum(np.minimum(b, g), r)
        # 1080p (~63px) 与 2K (~84px) 弹窗外框自适应脊高阈值（2K 粗边框取 15，1080p 细边框取 18）
        rv_min = 15.0 if cell_px >= 80.0 else 18.0
        bright_frame = (gray >= 75) & (gray <= 205) & ((max_c - min_c) <= 44)
        fh_mask = (bright_frame & (rv_h >= rv_min)).astype(np.uint8) * 255
        fv_mask = (bright_frame & (rv_v >= rv_min)).astype(np.uint8) * 255

        min_span = max(56, int(round(cell_px * 1.9)))
        fh_lines = cv2.morphologyEx(
            fh_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_span, 1))
        )
        fv_lines = cv2.morphologyEx(
            fv_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_span))
        )
        frame_mask = cv2.bitwise_or(fh_lines, fv_lines)
        # 随 cell_px 等比缩放膨胀核与边框探针宽（彻底修复 2K/4K 弹窗外框变粗导致检出为 0！）
        dk = max(5, 2 * int(round(cell_px / 22.0)) + 1)
        pad_d = dk // 2
        pb_in = max(4, int(round(cell_px * 0.07)))
        pb_out = max(2, int(round(cell_px * 0.04)))
        closed = cv2.dilate(frame_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (dk, dk)), iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        popups: list[tuple[int, int, int, int, int]] = []

        def _validate_popup_rect(
            px: int, py: int, pw: int, ph: int, allow_partial_side: bool = False
        ) -> tuple[int, int, int, int, int] | None:
            if pw < int(cell_px * 2.1) or ph < int(cell_px * 2.3):
                return None
            if pw > int(frame_w * 0.80) or ph > int(frame_h * 0.88):
                return None
            x0, x1 = max(0, px), min(frame_w, px + pw)
            y0, y1 = max(0, py), min(frame_h, py + ph)
            top_cov = float(np.mean(np.max(fh_mask[max(0, y0 - pb_out) : min(frame_h, y0 + pb_in), x0:x1], axis=0) > 0))
            bot_cov = float(np.mean(np.max(fh_mask[max(0, y1 - pb_in) : min(frame_h, y1 + pb_out), x0:x1], axis=0) > 0))
            left_cov = float(np.mean(np.max(fv_mask[y0:y1, max(0, x0 - pb_out) : min(frame_w, x0 + pb_in)], axis=1) > 0))
            right_cov = float(np.mean(np.max(fv_mask[y0:y1, max(0, x1 - pb_in) : min(frame_w, x1 + pb_out)], axis=1) > 0))
            if allow_partial_side:
                if top_cov < 0.72 or bot_cov < 0.55:
                    return None
                if max(left_cov, right_cov) < 0.72 or min(left_cov, right_cov) < 0.25:
                    return None
            else:
                if top_cov < 0.76 or bot_cov < 0.76:
                    return None
                if max(left_cov, right_cov) < 0.76 or min(left_cov, right_cov) < 0.35:
                    return None

            # 定位标题栏底部的纯黑分隔线（位于顶部下方 0.28~0.68 * cell_px 之间）
            h_lo = min(y1 - 1, y0 + max(10, int(round(cell_px * 0.28))))
            h_hi = min(y1 - 1, y0 + max(18, int(round(cell_px * 0.68))))
            if h_hi <= h_lo + 2:
                return None
            hdr_pad_x = max(6, int(round(cell_px * 0.10)))
            hdr_pad_y = max(3, int(round(cell_px * 0.05)))
            header_band = gray[y0 + hdr_pad_y : h_lo, x0 + hdr_pad_x : max(x0 + hdr_pad_x + 1, x1 - hdr_pad_x)]
            if header_band.size < 16:
                return None
            hdr_med = float(np.median(header_band))
            if not (12.0 <= hdr_med <= 60.0):
                return None

            sep_band = gray[h_lo:h_hi, x0 + hdr_pad_x : max(x0 + hdr_pad_x + 1, x1 - hdr_pad_x)]
            row_p75 = np.percentile(sep_band, 75, axis=1)
            best_sep_rel = int(np.argmin(row_p75))
            if float(row_p75[best_sep_rel]) > 24.0:
                return None
            grid_y0 = h_lo + best_sep_rel
            if (y1 - grid_y0) < int(cell_px * 1.8):
                return None
            # 2K 分辨率下真实容器弹窗标题栏右上角必带纯白 '×' 关闭按钮（tr_max >= 160），
            # 彻底杜绝 2K 左侧「主武器(背部)」槽位被误判为弹窗而挖空吞噬（修复 scale_03 AK-74N，零影响 1080p 左侧双主武器！）
            if cell_px >= 78.0:
                tr_w = max(20, int(round(cell_px * 0.55)))
                tr_patch = gray[y0 + 2 : grid_y0, max(x0, x1 - tr_w) : max(x0 + 1, x1 - 2)]
                if tr_patch.size == 0 or float(tr_patch.max()) < 160.0:
                    return None
            return (x0, y0, x1 - x0, y1 - y0, grid_y0)

        for cnt in contours:
            px, py, pw, ph = cv2.boundingRect(cnt)
            px += pad_d
            py += pad_d
            pw = max(1, pw - 2 * pad_d)
            ph = max(1, ph - 2 * pad_d)
            valid = _validate_popup_rect(px, py, pw, ph, allow_partial_side=False)
            if valid is not None:
                popups.append(valid)

        # 叠交多弹窗（如 3 个重叠弹药箱）外轮廓会熔成 L/阶梯形导致单轮廓校验失败；
        # 沿水平亮顶边 + 暗标题栏反向追踪独立弹窗矩形，按完整度降序（Z-Order）输出
        if True:
            n_hc, _, h_stats, _ = cv2.connectedComponentsWithStats(fh_lines, connectivity=8)
            h_segs: list[tuple[int, int, int]] = []
            for hi in range(1, n_hc):
                sx = int(h_stats[hi, cv2.CC_STAT_LEFT])
                sy = int(h_stats[hi, cv2.CC_STAT_TOP])
                sw = int(h_stats[hi, cv2.CC_STAT_WIDTH])
                if sw >= int(cell_px * 2.1) and sw <= int(frame_w * 0.78):
                    h_segs.append((sy, sx, sx + sw))
            # 合并相距 <= pb_in 的同 y 亮线，按顶边候选配对底边
            h_segs.sort()
            dedup_h: list[tuple[int, int, int]] = []
            for sy, sx0, sx1 in h_segs:
                if dedup_h and abs(sy - dedup_h[-1][0]) <= pb_in and abs(sx0 - dedup_h[-1][1]) <= pb_in * 2 and abs(sx1 - dedup_h[-1][2]) <= pb_in * 2:
                    py0, px0, px1 = dedup_h[-1]
                    dedup_h[-1] = (py0, min(px0, sx0), max(px1, sx1))
                else:
                    dedup_h.append((sy, sx0, sx1))
            for i_top, (ty, tx0, tx1) in enumerate(dedup_h):
                tw = tx1 - tx0
                if tw < int(cell_px * 2.1):
                    continue
                # 快速过滤：顶边下方必须紧邻暗色弹窗标题栏
                h_lo = min(frame_h - 1, ty + max(10, int(round(cell_px * 0.28))))
                if h_lo <= ty + 4:
                    continue
                hdr_slice = gray[ty + 3 : h_lo, tx0 + 6 : max(tx0 + 7, tx1 - 6)]
                if hdr_slice.size < 16 or not (12.0 <= float(np.median(hdr_slice)) <= 60.0):
                    continue
                # 寻找下方对齐的底边（宽度相近或左/右对齐且高度合理）
                best_cand: tuple[int, int, int, int, int] | None = None
                for by, bx0, bx1 in dedup_h[i_top + 1 :]:
                    ph = by - ty
                    if ph < int(cell_px * 2.3):
                        continue
                    if ph > int(frame_h * 0.85):
                        break
                    # 至少一侧 x 对齐（±pb_in*3）且重叠宽度 >= 0.55*tw
                    ov_w = min(tx1, bx1) - max(tx0, bx0)
                    if ov_w < tw * 0.55:
                        continue
                    if min(abs(bx0 - tx0), abs(bx1 - tx1)) > pb_in * 3:
                        continue
                    valid = _validate_popup_rect(tx0, ty, tw, ph, allow_partial_side=True)
                    if valid is not None:
                        best_cand = valid
                        break
                if best_cand is not None:
                    # 避免与已通过单轮廓检出的弹窗重复
                    cx, cy, cw, ch, _ = best_cand
                    if not any(
                        abs(cx - kx) <= pb_in * 3 and abs(cy - ky) <= pb_in * 3 and abs(cw - kw) <= pb_in * 4 and abs(ch - kh) <= pb_in * 4
                        for kx, ky, kw, kh, _ in popups
                    ):
                        popups.append(best_cand)

        # 按四边完整度（Z-Order 顶层优先）再按面积排序，并剔除被完全包含的嵌套假框
        def _z_score(cand: tuple[int, int, int, int, int]) -> tuple[float, int]:
            cx, cy, cw, ch, _ = cand
            x0, x1 = max(0, cx), min(frame_w, cx + cw)
            y0, y1 = max(0, cy), min(frame_h, cy + ch)
            tc = float(np.mean(np.max(fh_mask[max(0, y0 - pb_out) : min(frame_h, y0 + pb_in), x0:x1], axis=0) > 0))
            bc = float(np.mean(np.max(fh_mask[max(0, y1 - pb_in) : min(frame_h, y1 + pb_out), x0:x1], axis=0) > 0))
            lc = float(np.mean(np.max(fv_mask[y0:y1, max(0, x0 - pb_out) : min(frame_w, x0 + pb_in)], axis=1) > 0))
            rc = float(np.mean(np.max(fv_mask[y0:y1, max(0, x1 - pb_in) : min(frame_w, x1 + pb_out)], axis=1) > 0))
            return (round(tc + bc + lc + rc, 2), cw * ch)

        popups.sort(key=_z_score, reverse=True)
        kept: list[tuple[int, int, int, int, int]] = []
        for cand in popups:
            cx, cy, cw, ch, _ = cand
            if any(
                kx <= cx + pb_in * 2 and ky <= cy + pb_in * 2 and kx + kw >= cx + cw - pb_in * 2 and ky + kh >= cy + ch - pb_in * 2
                for kx, ky, kw, kh, _ in kept
            ):
                continue
            kept.append(cand)
        return kept

    @staticmethod
    def _extract_border_skeleton(
        bgr: np.ndarray,
        gray: np.ndarray,
        gray_f: np.ndarray,
        stride: int = 2,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """提取分辨率自适应脊谷边线与有符号阶跃图（一次性向量化计算）。"""
        b, g, r = cv2.split(bgr)
        max_c = np.maximum(np.maximum(b, g), r)
        min_c = np.minimum(np.minimum(b, g), r)
        # 除常规中性灰网格框外，放行塔科夫已投保装备的琥珀金与深橙细边框（兼容 0.12~0.16 全版本保险框），
        # 严控暖橙通道单调性（R > G > B）且后续须过脊谷直边过滤，避免误吸人物剪影/护甲纹理
        r_i = r.astype(np.int16)
        g_i = g.astype(np.int16)
        b_i = b.astype(np.int16)
        insured_gold = (
            (gray >= 55)
            & (gray <= 198)
            & (r_i >= g_i + 12)
            & (g_i >= b_i + 14)
            & ((max_c - min_c) <= 165)
        )
        neutral = ((gray <= 165) & ((max_c - min_c) <= 48)) | insured_gold

        d = max(2, int(stride))
        rv_h = np.zeros_like(gray_f)
        rv_v = np.zeros_like(gray_f)
        sstep_h = np.zeros_like(gray_f)
        sstep_v = np.zeros_like(gray_f)

        c_h = gray_f[d:-d, :]
        u_h = gray_f[: -2 * d, :]
        d_h = gray_f[2 * d :, :]
        rv_h[d:-d, :] = np.maximum(
            np.minimum(c_h - u_h, c_h - d_h),
            np.minimum(u_h - c_h, d_h - c_h),
        )
        sstep_h[d:-d, :] = d_h - u_h

        c_v = gray_f[:, d:-d]
        l_v = gray_f[:, : -2 * d]
        r_v = gray_f[:, 2 * d :]
        rv_v[:, d:-d] = np.maximum(
            np.minimum(c_v - l_v, c_v - r_v),
            np.minimum(l_v - c_v, r_v - c_v),
        )
        sstep_v[:, d:-d] = r_v - l_v

        # raw_h/raw_v 仅用单尺度锐利脊谷提取，防止 1440p+ 双尺度加宽峰拉偏 _estimate_cell_pitch 步长估计
        raw_h = (((rv_h >= 3.2) | (np.abs(sstep_h) >= 16.0)) & neutral).astype(np.uint8) * 255
        raw_v = (((rv_v >= 3.2) | (np.abs(sstep_v) >= 16.0)) & neutral).astype(np.uint8) * 255

        # 1440p+ 双壁亮格线宽达 3~4px，d=2 会在中线产生抵消；为 seam 测量与 border 掩码补融 d=3 多尺度脊谷
        if d == 2 and gray_f.shape[0] >= 1150:
            d3 = 3
            c3_h = gray_f[d3:-d3, :]
            u3_h = gray_f[: -2 * d3, :]
            d3_h = gray_f[2 * d3 :, :]
            rv3_h = np.maximum(
                np.minimum(c3_h - u3_h, c3_h - d3_h),
                np.minimum(u3_h - c3_h, d3_h - c3_h),
            )
            rv_h[d3:-d3, :] = np.maximum(rv_h[d3:-d3, :], rv3_h)

            c3_v = gray_f[:, d3:-d3]
            l3_v = gray_f[:, : -2 * d3]
            r3_v = gray_f[:, 2 * d3 :]
            rv3_v = np.maximum(
                np.minimum(c3_v - l3_v, c3_v - r3_v),
                np.minimum(l3_v - c3_v, r3_v - c3_v),
            )
            rv_v[:, d3:-d3] = np.maximum(rv_v[:, d3:-d3], rv3_v)

        border_h = ((rv_h >= 2.5) & neutral).astype(np.uint8) * 255
        border_v = ((rv_v >= 2.5) & neutral).astype(np.uint8) * 255
        return raw_h, raw_v, border_h, border_v, rv_h, rv_v, sstep_h, sstep_v

    @staticmethod
    def _estimate_cell_pitch(
        h_mask: np.ndarray,
        v_mask: np.ndarray,
        frame_w: int,
        frame_h: int,
        preset_cell: float | None = None,
    ) -> float:
        """多谐波梳状自相关 + 亚像素精炼估计基频单格步长 cell_px（专注 1080p 与 2K 含 4:3/16:10/裁剪图并抑制 2× 谐波锁频）。"""
        # 塔科夫标准 1080p / 2K 全屏（含 4:3 / 16:10 / 16:9，如 1440×1080 / 1728×1080 / 1920×1080 / 1920×1440 / 2304×1440 / 2560×1440）
        # 网格物理格距严格随垂直高度 H 线性缩放：H * 63 / 1080，直接按标准高度判定消除遗漏 16:10 2K (2304x1440) 等格距漂移！
        expected = preset_cell or float(np.clip(frame_h * BASE_CELL_RATIO, MIN_CELL_PX, MAX_CELL_PX))
        aspect = frame_w / max(1.0, float(frame_h))
        is_known_std = (1.25 <= aspect <= 2.45) and any(
            abs(frame_h - std_h) <= 12 for std_h in (1080, 1200, 1440, 1600, 2160)
        )

        h_proj = np.sum(h_mask > 0, axis=1).astype(np.float64)
        v_proj = np.sum(v_mask > 0, axis=0).astype(np.float64)

        k3 = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        h_s = np.convolve(h_proj, k3, mode="same")
        v_s = np.convolve(v_proj, k3, mode="same")

        if preset_cell is not None:
            min_lag = max(MIN_CELL_PX, int(round(preset_cell - 5)))
            max_lag = min(MAX_CELL_PX, int(round(preset_cell + 5)))
        elif is_known_std:
            # 标准全屏分辨率（720p/1080p/1440p/4K 含 4:3）物理格距严格等于 H*63/1080 ±3px，
            # 彻底杜绝 1/2 谐波塌陷（extra_05/beg_03）、2× 谐波锁频与 70px 胸挂黑缝劫持（beg_08）！
            tol_std = max(3, int(round(expected * 0.05)))
            min_lag = max(MIN_CELL_PX, int(round(expected - tol_std)))
            max_lag = min(MAX_CELL_PX, int(round(expected + tol_std)))
        else:
            # 几何下界：任何截图（含裁剪 1080p 图如 scale_06 1384×865）保留紧致上界，防止 max_lag 膨胀引发 +1px 格距漂移
            phys_min = int(round(min(frame_w / 1920.0, frame_h / 1080.0) * 63.0 * 0.88))
            min_lag = max(MIN_CELL_PX, phys_min)
            raw_exp = float(np.clip(frame_h * BASE_CELL_RATIO, 50.0, MAX_CELL_PX))
            upper_cap = int(round(raw_exp * 1.65))
            max_lag = min(MAX_CELL_PX, upper_cap, max(min_lag + 1, min(frame_w, frame_h) // 3))

        def ac(lag: int) -> float:
            if lag <= 0:
                return 0.0
            sh = float(np.dot(h_s[:-lag], h_s[lag:])) if lag < len(h_s) else 0.0
            sv = float(np.dot(v_s[:-lag], v_s[lag:])) if lag < len(v_s) else 0.0
            return sh + sv

        raw_ac = {lag: ac(lag) for lag in range(14, min(max_lag * 3 + 8, max(frame_w, frame_h)))}

        def prom(lag: int) -> float:
            """计算自相关局部尖峰突出度，区分锐利 1~2px 网格周期与宽面板低频隆起。"""
            c = raw_ac.get(lag, 0.0)
            if c <= 0.0:
                return 0.0
            bg = 0.5 * (raw_ac.get(lag - 5, c) + raw_ac.get(lag + 5, c))
            return max(0.0, c - bg)

        # 非标准/裁剪分辨率：统计真实相邻网格尖峰间距直方图（专克 extra_16 的 42px 2/3 伪谐波，保留 extra_14 的 34px 真实基频！）
        gap_hist = np.zeros(MAX_CELL_PX + 4, dtype=np.float64)
        if not is_known_std and preset_cell is None:
            for proj in (h_s, v_s):
                p_max = float(np.max(proj)) if proj.size else 0.0
                if p_max < 25.0:
                    continue
                th = max(20.0, p_max * 0.22)
                pks: list[int] = []
                i = 2
                n_p = len(proj) - 2
                while i < n_p:
                    if proj[i] >= th and proj[i] >= proj[i - 1] and proj[i] >= proj[i + 1]:
                        if not pks or (i - pks[-1]) >= 12:
                            pks.append(i)
                        elif proj[i] > proj[pks[-1]]:
                            pks[-1] = i
                    i += 1
                for idx_a in range(len(pks)):
                    for idx_b in range(idx_a + 1, min(len(pks), idx_a + 4)):
                        d = pks[idx_b] - pks[idx_a]
                        w_g = float(min(proj[pks[idx_a]], proj[pks[idx_b]]))
                        step_w = 1.0 if idx_b == idx_a + 1 else 0.25
                        if min_lag <= d <= max_lag:
                            gap_hist[d] += w_g * step_w
                        # 2×2 装备槽宽度（如 128px = 2×64px，或窗口模式 68px = 2×34px）反哺基频 d/2！
                        half_d = int(round(d * 0.5))
                        if idx_b == idx_a + 1 and min_lag <= half_d <= max_lag and d >= min_lag * 2:
                            gap_hist[half_d] += w_g * 0.65
            gap_hist = np.convolve(gap_hist, np.array([0.35, 0.75, 1.0, 0.75, 0.35]), mode="same")

        gap_max = float(np.max(gap_hist[min_lag : max_lag + 1])) if max_lag >= min_lag else 0.0

        best_lag = expected
        best_score = -1e18
        for lag in range(min_lag, max_lag + 1):
            a1 = raw_ac.get(lag, 0.0)
            a2 = raw_ac.get(lag * 2, 0.0)
            a3 = raw_ac.get(lag * 3, 0.0)
            p_comb = prom(lag) + 0.65 * prom(lag * 2) + 0.35 * prom(lag * 3)
            ahalf = max(
                raw_ac.get(lag // 2, 0.0),
                raw_ac.get((lag + 1) // 2, 0.0),
            )
            phalf = max(prom(lag // 2), prom((lag + 1) // 2))
            if (lag // 2) >= min_lag and a1 > 0.0 and (ahalf >= 0.70 * a1 or phalf >= 0.70 * max(1.0, prom(lag))):
                half_pen = 0.90 * ahalf + 1.8 * phalf
            else:
                half_pen = 0.20 * ahalf
            prom_w = 2.4 if not is_known_std else 1.2
            score = a1 + 0.50 * a2 + 0.24 * a3 + prom_w * p_comb - half_pen
            if gap_max > 0.0:
                score *= 0.60 + 0.90 * (gap_hist[lag] / gap_max)
            if is_known_std or preset_cell is not None:
                dist = abs(lag - expected) / max(1.0, expected)
                score *= 1.0 + 0.40 * float(np.exp(-0.5 * (dist / 0.04) ** 2))
            if score > best_score:
                best_score = score
                best_lag = float(lag)

        if raw_ac.get(int(round(best_lag)), 0.0) < 250.0:
            return expected

        # 亚像素微步长精炼：严格限制在 [min_lag, max_lag] 内
        best_sub = best_lag
        best_sub_val = -1.0
        for delta in (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0):
            cand = best_lag + delta
            if cand < min_lag or cand > max_lag:
                continue
            val = 0.0
            for mult, w_m in ((1, 1.0), (2, 0.65), (3, 0.45), (4, 0.30)):
                idx_m = int(round(cand * mult))
                val += w_m * raw_ac.get(idx_m, 0.0)
            if is_known_std or preset_cell is not None:
                dist = abs(cand - expected) / max(1.0, expected)
                val *= 1.0 + 0.12 * float(np.exp(-0.5 * (dist / 0.03) ** 2))
            if val > best_sub_val:
                best_sub_val = val
                best_sub = cand
        return best_sub

    def _find_grid_regions(
        self,
        gray: np.ndarray,
        h_mask: np.ndarray,
        v_mask: np.ndarray,
        border_h: np.ndarray,
        border_v: np.ndarray,
        cell_px: float,
        frame_w: int,
        frame_h: int,
    ) -> list[DetectedGridRegion]:
        """对连通容器骨架做递归暗槽子口袋拆分与相位锁定，自动兼容多口袋胸挂、多隔层背包与叠交弹窗。"""
        combined = cv2.bitwise_or(h_mask, v_mask)
        closed = cv2.morphologyEx(
            combined,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        )
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

        min_side = int(round(cell_px * 0.85))

        # 1) 收集连通块，对与右侧仓库碰边的超宽弹窗先拆左/右段；
        # 2) 对每个容器面板递归沿 3~14px 纯暗槽切开子口袋与容器图标槽（如 M2/TV-110/BlackRock/F5），
        #    彻底消除多口袋间 6~9px 黑缝导致的刚性步长漂移漏检！
        pre_rects: list[tuple[int, int, int, int]] = []
        for i in range(1, num_labels):
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            if w < min_side or h < min_side:
                continue
            if w > int(round(cell_px * 13.5)):
                stash_left = max(x, frame_w - int(round(cell_px * 10.8)))
                if stash_left < x + w - min_side:
                    pre_rects.append((stash_left, y, (x + w) - stash_left, h))
                popup_right = min(
                    x + w, max(stash_left + int(round(cell_px * 2.0)), x + int(round(w * 0.65)))
                )
                if popup_right - x >= min_side:
                    pre_rects.append((x, y, popup_right - x, h))
                if w <= int(round(cell_px * 21.5)):
                    pre_rects.append((x, y, w, h))
            else:
                pre_rects.append((x, y, w, h))

        cand_rects: list[tuple[int, int, int, int]] = []
        seen_rects: set[tuple[int, int, int, int]] = set()
        for rx, ry, rw, rh in pre_rects:
            for cr in self._xy_split_dark_gaps(gray, border_h, border_v, rx, ry, rw, rh, cell_px):
                if cr not in seen_rects:
                    seen_rects.add(cr)
                    cand_rects.append(cr)

        scored_regions: list[tuple[float, DetectedGridRegion]] = []
        for x, y, w, h in cand_rects:
            sub_v = v_mask[y : y + h, x : x + w]
            sub_h = h_mask[y : y + h, x : x + w]
            sub_bv = border_v[y : y + h, x : x + w]
            sub_bh = border_h[y : y + h, x : x + w]

            xs = self._lock_axis_ticks(sub_v, sub_bv, axis=0, origin=x, length=w, cell_px=cell_px)
            ys = self._lock_axis_ticks(sub_h, sub_bh, axis=1, origin=y, length=h, cell_px=cell_px)
            if len(xs) < 2 or len(ys) < 2:
                continue

            cols = len(xs) - 1
            rows = len(ys) - 1
            if cols > 22 or rows > 36:
                continue

            gx0, gx1 = xs[0], xs[-1]
            gy0, gy1 = ys[0], ys[-1]
            gw = max(1, gx1 - gx0)
            gh = max(1, gy1 - gy0)
            if gw > frame_w * 0.95 and gh > frame_h * 0.95:
                continue

            v_hits = [
                float(
                    np.mean(
                        np.max(
                            border_v[gy0:gy1, max(0, tx - 1) : min(frame_w, tx + 2)], axis=1
                        )
                        > 0
                    )
                )
                for tx in xs
            ]
            h_hits = [
                float(
                    np.mean(
                        np.max(
                            border_h[max(0, ty - 1) : min(frame_h, ty + 2), gx0:gx1], axis=0
                        )
                        > 0
                    )
                )
                for ty in ys
            ]
            v_mean = float(np.mean(v_hits))
            h_mean = float(np.mean(h_hits))
            v_outer = 0.5 * (v_hits[0] + v_hits[-1])
            h_outer = 0.5 * (h_hits[0] + h_hits[-1])
            out_min = min(v_hits[0], v_hits[-1], h_hits[0], h_hits[-1])
            # 超大区域门控：既要拦截跨越左侧装备栏/检视弹窗/多弹窗间缝隙的伪大框（含 15×7 跨栏伪框，外框残缺且内线稀疏），
            # 又要 100% 保活塞满 5×2/4×3/3×3 大件的真实 10×10 仓库（四条外框完整 v_outer/h_outer>=0.80, out_min>=0.60, 内线>=0.28）！
            if (cols >= 8 and rows >= 8) or (cols >= 12 and rows >= 5):
                dense_grid = v_mean >= 0.56 and h_mean >= 0.56
                strong_framed_stash = (
                    v_outer >= 0.80
                    and h_outer >= 0.80
                    and out_min >= 0.60
                    and v_mean >= 0.28
                    and h_mean >= 0.28
                )
                if not (dense_grid or strong_framed_stash):
                    continue
            elif cols >= 5 and rows >= 5:
                if v_mean < 0.28 or h_mean < 0.28:
                    continue
            elif cols == 1 and rows == 1:
                if v_outer < 0.48 or h_outer < 0.48:
                    continue
            else:
                if max(v_outer, v_mean) < 0.28 or max(h_outer, h_mean) < 0.28:
                    continue

            scored_regions.append(
                (
                    v_mean + h_mean,
                    DetectedGridRegion(
                        x=gx0,
                        y=gy0,
                        w=gw,
                        h=gh,
                        cols=cols,
                        rows=rows,
                        xs=xs,
                        ys=ys,
                    ),
                )
            )

        # 1) 对高度重合的同尺寸大区域做 IoU >= 0.70 去重（优先保留内部格线支撑更强的版本，
        #    彻底消除 cn_01 14×14 垃圾箱被重复处理 4 次浪费 230ms 及 beg_10/scale_07 重复大框！）
        # 2) 剔除完全嵌套在已有更大网格区域内部的 <=2 格伪小区域（杜绝 PSU 等方形物品外壳生成重叠 "?" 幽灵框）
        scored_regions.sort(key=lambda item: (item[1].w * item[1].h, item[0]), reverse=True)
        kept_scored: list[tuple[float, DetectedGridRegion]] = []
        for sup, reg in scored_regions:
            reg_area = max(1, reg.w * reg.h)
            is_dup = False
            replace_idx = -1
            for ki, (k_sup, big) in enumerate(kept_scored):
                ix0 = max(reg.x, big.x)
                iy0 = max(reg.y, big.y)
                ix1 = min(reg.x + reg.w, big.x + big.w)
                iy1 = min(reg.y + reg.h, big.y + big.h)
                inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                if inter <= 0:
                    continue
                if reg.cols * reg.rows <= 2:
                    if inter / reg_area >= 0.60:
                        is_dup = True
                        break
                else:
                    union = reg_area + max(1, big.w * big.h) - inter
                    if (inter / max(1, union)) >= 0.70:
                        is_dup = True
                        if sup > k_sup + 0.03:
                            replace_idx = ki
                        break
            if replace_idx >= 0:
                kept_scored[replace_idx] = (sup, reg)
            elif not is_dup:
                kept_scored.append((sup, reg))
        final_regs = [r for _, r in kept_scored]
        # 5. 仓库滚动底边半行 & 16:10 裁切最右半列精准外延（严格限定右侧主仓库 6<=cols<=11, rows>=8, x>=0.45*w，
        #    凭真实延续格线崖降严控零误框，直接救回 scale_04/extra_17/cn_07/beg_02/cn_04 右/底滚边真实物品！）
        for reg in final_regs:
            if 6 <= reg.cols <= 11 and reg.rows >= 8 and reg.x >= int(frame_w * 0.45):
                self._extend_clipped_stash_edges(reg, border_h, border_v, cell_px, frame_w, frame_h)
        return final_regs

    @staticmethod
    def _extend_clipped_stash_edges(
        reg: DetectedGridRegion,
        border_h: np.ndarray,
        border_v: np.ndarray,
        cell_px: float,
        frame_w: int,
        frame_h: int,
    ) -> None:
        """为大仓库面板沿真实网格线外延被视口/屏幕边缘裁切的最后半列或底行（严格校验格线延续与崖降，零幻觉）。"""
        # A) 右侧裁切半列（如 16:10 1728×1080 / 3456×2160 截屏的第 9 列 0.87*cell_px，水平格线 100% 延续至屏边）
        x_end = reg.xs[-1]
        rem_right = (frame_w - 1) - x_end
        if reg.cols < 10 and int(cell_px * 0.58) <= rem_right <= int(cell_px * 0.96):
            sample_xs = list(range(x_end + 8, frame_w - 3, max(4, int(round(cell_px * 0.12)))))
            if len(sample_xs) >= 2:
                h_covs = []
                for sx in sample_xs:
                    hits = sum(
                        1
                        for ty in reg.ys
                        if np.any(border_h[max(0, ty - 2) : min(frame_h, ty + 3), max(0, sx - 2) : min(frame_w, sx + 3)] > 0)
                    )
                    h_covs.append(hits / float(len(reg.ys)))
                if float(np.mean(h_covs)) >= 0.65 and h_covs[-1] >= 0.55:
                    reg.xs.append(frame_w - 1)
                    reg.cols += 1
                    reg.w = reg.xs[-1] - reg.xs[0]

        # B) 底部滚动裁切半行（如 1080p 仓库第 14 行 ~39px = 0.62*cell_px，垂直格线 100% 延续至视口底框后断崖跌落）
        y_end = reg.ys[-1]
        max_scan_dy = min((frame_h - 4) - y_end, int(round(cell_px * 0.90)))
        min_clip_dy = int(round(cell_px * 0.50))
        if max_scan_dy >= min_clip_dy + 6:
            step = max(2, int(round(cell_px * 0.04)))
            max_good_dy = 0
            bad_run = 0
            for dy in range(6, max_scan_dy + 1, step):
                sy = y_end + dy
                hits = sum(
                    1
                    for tx in reg.xs
                    if np.any(border_v[max(0, sy - 2) : min(frame_h, sy + 3), max(0, tx - 2) : min(frame_w, tx + 3)] > 0)
                )
                cov = hits / float(len(reg.xs))
                if cov >= 0.58:
                    max_good_dy = dy
                    bad_run = 0
                else:
                    bad_run += 1
                    if bad_run >= 2:
                        break
            if min_clip_dy <= max_good_dy <= int(round(cell_px * 0.88)):
                # 校验其下方紧邻 6..12px 确实发生断崖跌落（排除无限延伸噪声）
                drop_y = min(frame_h - 2, y_end + max_good_dy + max(6, int(round(cell_px * 0.12))))
                drop_hits = sum(
                    1
                    for tx in reg.xs
                    if np.any(border_v[max(0, drop_y - 2) : min(frame_h, drop_y + 3), max(0, tx - 2) : min(frame_w, tx + 3)] > 0)
                )
                if (drop_hits / float(len(reg.xs))) <= 0.42:
                    new_y_end = min(frame_h - 1, y_end + max_good_dy + 2)
                    reg.ys.append(new_y_end)
                    reg.rows += 1
                    reg.h = reg.ys[-1] - reg.ys[0]

    @staticmethod
    def _xy_split_dark_gaps(
        gray: np.ndarray,
        border_h: np.ndarray,
        border_v: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        cell_px: float,
        depth: int = 0,
    ) -> list[tuple[int, int, int, int]]:
        """沿塔科夫多口袋胸挂/背包/弹窗之间的 3~14px 纯暗槽递归做 X-Y 切分，使每个独立口袋回归精确均匀步长。"""
        min_side = int(round(cell_px * 0.85))
        if depth >= 6 or w < min_side or h < min_side:
            return [(x, y, w, h)]

        min_gap = max(3, int(round(cell_px * 0.035)))
        max_gutter_gap = max(14, int(round(cell_px * 0.32)))
        sub_g = gray[y : y + h, x : x + w]
        sub_bh = border_h[y : y + h, x : x + w] > 0
        sub_bv = border_v[y : y + h, x : x + w] > 0

        def _find_gutters(g_mat: np.ndarray, b_mat: np.ndarray, axis: int) -> list[tuple[int, int, float]]:
            n = g_mat.shape[0 if axis == 1 else 1]
            # 单个 2x2/2x1/1x2 装备槽（长度 <= 2.07*cell_px）内部绝不可能存在多口袋暗槽，直接跳过防误劈！
            # （两个 1x1 口袋夹 8px 暗槽总长 >= 2.09*cell_px，不受影响）
            if n <= int(round(cell_px * 2.07)):
                return []
            # 1) 经典暗槽（纯黑/深灰通道）
            dark = (np.mean(g_mat <= 19, axis=axis) >= 0.85) & (
                np.mean(g_mat <= 25, axis=axis) >= 0.93
            )
            b_proj = np.mean(b_mat, axis=axis)
            g_med = np.median(g_mat, axis=axis)
            if axis == 0:
                diff_along = np.abs(np.diff(g_mat.astype(np.int16), axis=0))
                smooth_line = np.mean(diff_along <= 6, axis=0) >= 0.84
            else:
                diff_along = np.abs(np.diff(g_mat.astype(np.int16), axis=1))
                smooth_line = np.mean(diff_along <= 6, axis=1) >= 0.84

            runs: list[tuple[int, int, float]] = []
            # A) 纯暗槽切分
            if np.any(dark):
                i = 0
                while i < n:
                    if not dark[i]:
                        i += 1
                        continue
                    j = i
                    while j < n and dark[j]:
                        j += 1
                    gap_w = j - i
                    if min_gap <= gap_w <= max_gutter_gap:
                        valid_width = True
                    elif gap_w > max_gutter_gap:
                        g_slice = g_mat[i:j, :] if axis == 1 else g_mat[:, i:j]
                        valid_width = float(np.mean(g_slice <= 17)) >= 0.96
                    else:
                        valid_width = False
                    if (
                        valid_width
                        and i >= int(cell_px * 0.78)
                        and (n - j) >= int(cell_px * 0.78)
                    ):
                        left_b = float(np.max(b_proj[max(0, i - 4) : min(n, i + 2)]))
                        right_b = float(np.max(b_proj[max(0, j - 2) : min(n, j + 4)]))
                        if left_b >= 0.28 and right_b >= 0.28 and (left_b + right_b) >= 0.64:
                            runs.append((i, j, left_b + right_b))
                    i = j

            # B) 双平行亮壁 + 极平滑半透明凹槽检测（专为 AVS/MPPV/Beta2/Kappa 在白天半透明背景下
            #    5~9px 子口袋缝隙设计：凹槽中线会产生谷脊 rv 使 b_proj 高达 0.75~0.96，故不可用 b_proj<=0.14 过滤；
            #    严控双壁间距 <= 0.15*cell_px 且双壁连续覆盖 >= 0.58，绝不误切多格大件内部的 11~14px 边缘留白！）
            wall_idxs = np.where((b_proj >= 0.58) & (g_med >= 74.0))[0]
            if wall_idxs.size >= 2:
                # 合并连续 1~2px 同壁像素，取最高 b_proj 代表点
                wall_peaks: list[int] = []
                wi = 0
                while wi < wall_idxs.size:
                    wj = wi + 1
                    while wj < wall_idxs.size and wall_idxs[wj] - wall_idxs[wj - 1] <= 2:
                        wj += 1
                    seg = wall_idxs[wi:wj]
                    best_w = int(seg[int(np.argmax(b_proj[seg]))])
                    wall_peaks.append(best_w)
                    wi = wj

                min_dw = max(4, int(round(cell_px * 0.065)))
                max_dw = max(9, int(round(cell_px * 0.15)))
                for k_w in range(len(wall_peaks) - 1):
                    w0, w1 = wall_peaks[k_w], wall_peaks[k_w + 1]
                    dw = w1 - w0
                    if not (min_dw <= dw <= max_dw):
                        continue
                    i0, j0 = w0 + 1, w1
                    if i0 < int(cell_px * 0.78) or (n - j0) < int(cell_px * 0.78):
                        continue
                    if any(not (j0 <= r0 or i0 >= r1) for r0, r1, _ in runs):
                        continue
                    # 槽内平滑且明显暗于两侧亮壁（至少暗 24 灰度级），且无高对比物品穿越
                    trough_med = float(np.median(g_med[i0:j0]))
                    wall_med = 0.5 * (float(g_med[w0]) + float(g_med[w1]))
                    if trough_med <= min(68.0, wall_med - 24.0) and float(np.mean(smooth_line[i0:j0])) >= 0.85:
                        runs.append((i0, j0, float(b_proj[w0] + b_proj[w1])))

            runs.sort(key=lambda r: r[0])
            return runs

        h_runs = _find_gutters(sub_g, sub_bh, axis=1)
        v_runs = _find_gutters(sub_g, sub_bv, axis=0)
        best_h = max(h_runs, key=lambda r: r[2]) if h_runs else None
        best_v = max(v_runs, key=lambda r: r[2]) if v_runs else None
        if best_h is None and best_v is None:
            return [(x, y, w, h)]

        out: list[tuple[int, int, int, int]] = []
        if best_h is not None and (best_v is None or best_h[2] >= best_v[2]):
            cur = 0
            for r0, r1, _ in h_runs:
                if r0 - cur >= min_side:
                    out.extend(
                        GridDetector._xy_split_dark_gaps(
                            gray, border_h, border_v, x, y + cur, w, r0 - cur, cell_px, depth + 1
                        )
                    )
                cur = r1
            if h - cur >= min_side:
                out.extend(
                    GridDetector._xy_split_dark_gaps(
                        gray, border_h, border_v, x, y + cur, w, h - cur, cell_px, depth + 1
                    )
                )
        else:
            cur = 0
            for c0, c1, _ in v_runs:
                if c0 - cur >= min_side:
                    out.extend(
                        GridDetector._xy_split_dark_gaps(
                            gray, border_h, border_v, x + cur, y, c0 - cur, h, cell_px, depth + 1
                        )
                    )
                cur = c1
            if w - cur >= min_side:
                out.extend(
                    GridDetector._xy_split_dark_gaps(
                        gray, border_h, border_v, x + cur, y, w - cur, h, cell_px, depth + 1
                    )
                )
        return out if out else [(x, y, w, h)]

    @staticmethod
    def _lock_axis_ticks(
        line_mask: np.ndarray,
        border_mask: np.ndarray,
        axis: int,
        origin: int,
        length: int,
        cell_px: float,
    ) -> list[int]:
        """在一维投影上搜索最优晶格相位 phase ∈ [0, cell_px)，并精对齐每条格线。"""
        proj = np.sum(line_mask > 0, axis=axis).astype(np.float64)
        b_proj = np.sum(border_mask > 0, axis=axis).astype(np.float64)
        combined_proj = proj * 1.5 + b_proj * 0.6
        if length < int(round(cell_px * 0.85)):
            return []

        smooth = np.convolve(combined_proj, np.array([0.3, 1.0, 0.3]), mode="same")
        best_phase = 0.0
        best_step = cell_px
        best_val = -1.0
        n_steps = max(20, int(round(cell_px * 2)))
        # 对宽/高 >= 4 格的容器面板同步微调局部步长 ±1.2px（0.3px 步进），向量化矩阵求值提速 ~8 倍（164ms -> <20ms）！
        step_candidates = (
            [cell_px + d for d in (-1.2, -0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2) if cell_px + d >= MIN_CELL_PX]
            if length >= cell_px * 3.8
            else [cell_px]
        )
        frac = np.arange(n_steps, dtype=np.float64) / float(n_steps)
        for cur_step in step_candidates:
            phases = frac * cur_step
            n_ticks = int(np.ceil(length / cur_step)) + 1
            k_arr = np.arange(n_ticks, dtype=np.float64)[None, :]
            pos_mat = phases[:, None] + k_arr * cur_step
            valid = pos_mat < float(length)
            idxs = np.clip(np.rint(pos_mat).astype(np.intp), 0, length - 1)
            scores = np.sum(np.where(valid, smooth[idxs], 0.0), axis=1)
            local_best_i = int(np.argmax(scores))
            local_val = float(scores[local_best_i])
            if local_val > best_val:
                best_val = local_val
                best_phase = float(phases[local_best_i])
                best_step = cur_step

        tol = max(2, int(round(best_step * 0.06)))
        raw_positions = np.arange(best_phase, length + 2.0, best_step)
        snapped: list[int] = []
        for pos in raw_positions:
            p_int = int(round(pos))
            if p_int < 0 or p_int >= length:
                continue
            lo = max(0, p_int - tol)
            hi = min(length, p_int + tol + 1)
            best_local = lo + int(np.argmax(combined_proj[lo:hi]))
            snapped.append(best_local if combined_proj[best_local] > 0 else p_int)

        if len(snapped) < 2:
            if abs(length - cell_px) <= cell_px * 0.22:
                edge_w = min(max(4, tol + 6), max(2, length // 3))
                left_t = int(np.argmax(combined_proj[:edge_w]))
                right_start = max(left_t + 1, length - edge_w)
                right_t = right_start + int(np.argmax(combined_proj[right_start:]))
                snapped = [
                    left_t if combined_proj[left_t] > 0 else 0,
                    right_t if combined_proj[right_t] > 0 else (length - 1),
                ]
            else:
                return []

        cross_len = line_mask.shape[axis]
        min_line_support = max(6.0, cross_len * 0.08)
        while len(snapped) >= 2 and combined_proj[snapped[0]] < min_line_support:
            if len(snapped) == 2:
                break
            snapped.pop(0)
        while len(snapped) >= 2 and combined_proj[snapped[-1]] < min_line_support:
            if len(snapped) == 2:
                break
            snapped.pop()

        if len(snapped) < 2:
            return []

        clean: list[int] = [snapped[0]]
        for t in snapped[1:]:
            if t - clean[-1] >= cell_px * 0.72:
                clean.append(t)
        if len(clean) < 2:
            return []
        return [origin + t for t in clean]

    @staticmethod
    def _measure_vertical_seam(
        rv_v: np.ndarray,
        gray_f: np.ndarray,
        bgr: np.ndarray,
        sx: int,
        y0: int,
        y1: int,
        allow_black_gap: bool = False,
        cell_px: float = 63.0,
    ) -> tuple[float, float, float, bool]:
        """在 sx ± r_win 窗口内极速测量最强竖直边线与两侧平底色阶跃（向量化排序替代 np.percentile，提速 ~8 倍）。"""
        fh, fw = rv_v.shape[:2]
        a = max(0, y0)
        b = min(fh, y1)
        n = b - a
        if n < 6 or sx < 4 or sx >= fw - 4:
            return 999.0, 1.0, 0.0, False

        gap_r = max(4, int(round(cell_px * 0.08)))
        brd_r = max(7, int(round(cell_px * 0.14)))
        idx80 = (n * 4) // 5
        idx20 = n // 5
        idx50 = n >> 1
        if allow_black_gap and sx >= brd_r + 1 and sx < fw - brd_r - 1:
            g_win = gray_f[a:b, sx - gap_r : sx + gap_r + 1]
            # 快速列最小值检查剪枝：只有存在明显暗列时才排序，95% 普通缝零排序开销！
            if float(g_win.mean(axis=0).min()) <= 20.0:
                g_sorted = np.sort(g_win, axis=0)
                col_p80 = g_sorted[idx80, :]
                best_blk = int(np.argmin(col_p80))
                if float(col_p80[best_blk]) <= 16.0:
                    idx10 = n // 10
                    idx90 = (n * 9) // 10
                    if float(g_sorted[idx90, best_blk] - g_sorted[idx10, best_blk]) <= 9.0:
                        near_rv = np.sort(rv_v[a:b, sx - brd_r : sx + brd_r + 1], axis=0)[idx50, :]
                        near_g = np.sort(gray_f[a:b, sx - brd_r : sx + brd_r + 1], axis=0)[idx50, :]
                        if float(near_rv.max()) >= 16.0 and float(near_g.max()) >= 44.0:
                            return 500.0, 1.0, 0.0, True

        r_win = 2 if cell_px < 72.0 else 3
        x_lo = max(0, sx - r_win)
        x_hi = min(fw, sx + r_win + 1)
        rv_block = rv_v[a:b, x_lo:x_hi]
        rv_sorted = np.sort(rv_block, axis=0)
        meds = rv_sorted[idx50, :]
        best_c = int(np.argmax(meds))
        best_med = float(meds[best_c])
        best_cov = float(np.count_nonzero(rv_block[:, best_c] >= 3.5)) / n
        g_col = np.sort(gray_f[a:b, x_lo + best_c])
        best_iqr = float(g_col[idx80] - g_col[idx20])

        has_tint_step = False
        off0 = max(3, int(round(cell_px * 0.07)))
        off1 = max(6, int(round(cell_px * 0.16)))
        if best_med < 20.0 and sx - off1 >= 0 and sx + off1 <= fw:
            if best_med >= 4.0 and best_cov >= 0.60:
                g_l = gray_f[a:b, sx - off1 : sx - off0].ravel()
                g_r = gray_f[a:b, sx + off0 : sx + off1].ravel()
                nl, nr = g_l.size, g_r.size
                if nl >= 12 and nr >= 12:
                    sl = np.sort(g_l)
                    sr = np.sort(g_r)
                    if float(sl[(nl * 4) // 5] - sl[nl // 5]) <= 14.0 and float(sr[(nr * 4) // 5] - sr[nr // 5]) <= 14.0:
                        c_l = bgr[a:b, sx - off1 : sx - off0].reshape(-1, 3).mean(axis=0)
                        c_r = bgr[a:b, sx + off0 : sx + off1].reshape(-1, 3).mean(axis=0)
                        if float(np.linalg.norm(c_l - c_r)) >= 18.0:
                            has_tint_step = True
            if not has_tint_step and best_med >= 0.0 and best_cov >= 0.14:
                # 悬停高亮阶跃边检测（先做 O(1) 均值预筛，99% 普通缝 0.002ms 直接短路跳过；
                # 要求 best_med>=0 且 best_cov>=0.14 防止切碎 Zhuk-6a/Altyn，并用 hi_p20>=72 精准识别悬停亮灰底如 beg_09 绿卡/黄卡与 beg_12 显卡！）
                sub_l = gray_f[a:b, sx - off1 : sx - off0]
                sub_r = gray_f[a:b, sx + off0 : sx + off1]
                m_l = float(sub_l.mean())
                m_r = float(sub_r.mean())
                if abs(m_r - m_l) >= 20.0 and max(m_l, m_r) >= 68.0 and min(m_l, m_r) <= 62.0:
                    rl = sub_l.mean(axis=1)
                    rr = sub_r.mean(axis=1)
                    diff_lr = rr - rl
                    med_l = float(np.median(rl))
                    med_r = float(np.median(rr))
                    if abs(med_r - med_l) >= 24.0:
                        same_sign_cov = float(
                            np.mean((diff_lr >= 18.0) if med_r > med_l else (diff_lr <= -18.0))
                        )
                        if same_sign_cov >= 0.72:
                            hi_arr = rr if med_r > med_l else rl
                            hi_s = np.sort(hi_arr)
                            hi_iqr = float(hi_s[(3 * n) // 4] - hi_s[n // 4])
                            hi_p20 = float(hi_s[n // 5])
                            if (
                                76.0 <= max(med_l, med_r) <= 115.0
                                and min(med_l, med_r) <= 56.0
                                and hi_iqr <= 12.0
                                and hi_p20 >= 72.0
                            ):
                                hi_bgr = (
                                    bgr[a:b, sx + off0 : sx + off1]
                                    if med_r > med_l
                                    else bgr[a:b, sx - off1 : sx - off0]
                                ).reshape(-1, 3).mean(axis=0)
                                if float(hi_bgr.max() - hi_bgr.min()) <= 20.0:
                                    has_tint_step = True

        return best_med, best_cov, best_iqr, has_tint_step

    @staticmethod
    def _measure_horizontal_seam(
        rv_h: np.ndarray,
        gray_f: np.ndarray,
        bgr: np.ndarray,
        sy: int,
        x0: int,
        x1: int,
        allow_black_gap: bool = False,
        cell_px: float = 63.0,
    ) -> tuple[float, float, float, bool]:
        """在 sy ± r_win 窗口内极速测量最强水平边线与两侧平底色阶跃（向量化排序替代 np.percentile，提速 ~8 倍）。"""
        fh, fw = rv_h.shape[:2]
        a = max(0, x0)
        b = min(fw, x1)
        n = b - a
        if n < 6 or sy < 4 or sy >= fh - 4:
            return 999.0, 1.0, 0.0, False

        gap_r = max(4, int(round(cell_px * 0.08)))
        brd_r = max(7, int(round(cell_px * 0.14)))
        idx80 = (n * 4) // 5
        idx20 = n // 5
        idx50 = n >> 1
        if allow_black_gap and sy >= brd_r + 1 and sy < fh - brd_r - 1:
            g_win = gray_f[sy - gap_r : sy + gap_r + 1, a:b]
            if float(g_win.mean(axis=1).min()) <= 20.0:
                g_sorted = np.sort(g_win, axis=1)
                row_p80 = g_sorted[:, idx80]
                best_blk = int(np.argmin(row_p80))
                if float(row_p80[best_blk]) <= 16.0:
                    idx10 = n // 10
                    idx90 = (n * 9) // 10
                    if float(g_sorted[best_blk, idx90] - g_sorted[best_blk, idx10]) <= 9.0:
                        near_rv = np.sort(rv_h[sy - brd_r : sy + brd_r + 1, a:b], axis=1)[:, idx50]
                        near_g = np.sort(gray_f[sy - brd_r : sy + brd_r + 1, a:b], axis=1)[:, idx50]
                        if float(near_rv.max()) >= 16.0 and float(near_g.max()) >= 44.0:
                            return 500.0, 1.0, 0.0, True

        r_win = 2 if cell_px < 72.0 else 3
        y_lo = max(0, sy - r_win)
        y_hi = min(fh, sy + r_win + 1)
        rv_block = rv_h[y_lo:y_hi, a:b]
        rv_sorted = np.sort(rv_block, axis=1)
        meds = rv_sorted[:, idx50]
        best_r = int(np.argmax(meds))
        best_med = float(meds[best_r])
        best_cov = float(np.count_nonzero(rv_block[best_r, :] >= 3.5)) / n
        g_row = np.sort(gray_f[y_lo + best_r, a:b])
        best_iqr = float(g_row[idx80] - g_row[idx20])

        has_tint_step = False
        off0 = max(3, int(round(cell_px * 0.07)))
        off1 = max(6, int(round(cell_px * 0.16)))
        if best_med < 20.0 and sy - off1 >= 0 and sy + off1 <= fh:
            if best_med >= 4.0 and best_cov >= 0.60:
                g_u = gray_f[sy - off1 : sy - off0, a:b].ravel()
                g_d = gray_f[sy + off0 : sy + off1, a:b].ravel()
                nu, nd = g_u.size, g_d.size
                if nu >= 12 and nd >= 12:
                    su = np.sort(g_u)
                    sd = np.sort(g_d)
                    if float(su[(nu * 4) // 5] - su[nu // 5]) <= 14.0 and float(sd[(nd * 4) // 5] - sd[nd // 5]) <= 14.0:
                        c_u = bgr[sy - off1 : sy - off0, a:b].reshape(-1, 3).mean(axis=0)
                        c_d = bgr[sy + off0 : sy + off1, a:b].reshape(-1, 3).mean(axis=0)
                        if float(np.linalg.norm(c_u - c_d)) >= 18.0:
                            has_tint_step = True
            if not has_tint_step and best_med >= -2.5:
                # 悬停高亮水平阶跃边检测（要求 best_med>=-2.5 防止切碎 cn_04 弹匣箱[med=-5.0]，同时保活 cn_08 悬停医疗箱底边[med=-1.0]
                # 与左侧装备槽/Prokill 边界，并用 hi_iqr<=12 + hi_p20>=72 保护 cn_03 玩偶与所有纹理大箱！）
                sub_u = gray_f[sy - off1 : sy - off0, a:b]
                sub_d = gray_f[sy + off0 : sy + off1, a:b]
                m_u = float(sub_u.mean())
                m_d = float(sub_d.mean())
                if abs(m_d - m_u) >= 20.0 and max(m_u, m_d) >= 68.0 and min(m_u, m_d) <= 62.0:
                    ru = sub_u.mean(axis=0)
                    rd = sub_d.mean(axis=0)
                    diff_ud = rd - ru
                    med_u = float(np.median(ru))
                    med_d = float(np.median(rd))
                    if abs(med_d - med_u) >= 24.0:
                        same_sign_cov = float(
                            np.mean((diff_ud >= 18.0) if med_d > med_u else (diff_ud <= -18.0))
                        )
                        if same_sign_cov >= 0.72:
                            hi_arr = rd if med_d > med_u else ru
                            hi_s = np.sort(hi_arr)
                            hi_iqr = float(hi_s[(3 * n) // 4] - hi_s[n // 4])
                            hi_p20 = float(hi_s[n // 5])
                            if (
                                76.0 <= max(med_u, med_d) <= 115.0
                                and min(med_u, med_d) <= 56.0
                                and hi_iqr <= 12.0
                                and hi_p20 >= 72.0
                            ):
                                hi_bgr = (
                                    bgr[sy + off0 : sy + off1, a:b]
                                    if med_d > med_u
                                    else bgr[sy - off1 : sy - off0, a:b]
                                ).reshape(-1, 3).mean(axis=0)
                                if float(hi_bgr.max() - hi_bgr.min()) <= 20.0:
                                    has_tint_step = True

        return best_med, best_cov, best_iqr, has_tint_step

    def _extract_items_in_region(
        self,
        bgr: np.ndarray,
        gray: np.ndarray,
        gray_f: np.ndarray,
        rv_h: np.ndarray,
        rv_v: np.ndarray,
        reg: DetectedGridRegion,
        cell_px: float,
    ) -> list[GridCellBox]:
        """区域自适应边线 + 矩形闭包合并多格物品 + 高斯去网纹判空。"""
        cols, rows = reg.cols, reg.rows
        cell_non_empty = np.zeros((rows, cols), dtype=bool)
        # 四边内缩 >= 14% 格宽，彻底隔离网格线/底部快捷栏边缘像素渗入空槽（消灭 MPX 5万 / SA-58 幽灵标！）
        pad = max(5, int(round(cell_px * 0.14)))
        tr_top_inset = max(4, int(round(cell_px * 0.07)))
        tr_bot_off = max(14, int(round(cell_px * 0.27)))
        tr_left_off = max(4, int(round(cell_px * 0.30)))
        tr_right_inset = max(3, int(round(cell_px * 0.05)))

        for r in range(rows):
            cell_h_r = reg.ys[r + 1] - reg.ys[r]
            pad_y = min(pad, max(3, int(round(cell_h_r * 0.12))))
            y0, y1 = reg.ys[r] + pad_y, reg.ys[r + 1] - pad_y
            if y1 <= y0 + 6:
                continue
            for c in range(cols):
                cell_w_c = reg.xs[c + 1] - reg.xs[c]
                pad_x = min(pad, max(3, int(round(cell_w_c * 0.12))))
                x0, x1 = reg.xs[c] + pad_x, reg.xs[c + 1] - pad_x
                if x1 <= x0 + 6:
                    continue
                tr_y0 = reg.ys[r] + tr_top_inset
                tr_y1 = min(reg.ys[r + 1] - 2, reg.ys[r] + tr_bot_off)
                tr_x0 = reg.xs[c] + tr_left_off
                tr_x1 = reg.xs[c + 1] - tr_right_inset
                tr_patch = (
                    gray[tr_y0:tr_y1, tr_x0:tr_x1]
                    if (tr_y1 > tr_y0 + 3 and tr_x1 > tr_x0 + 3)
                    else None
                )
                if not self._is_empty_cell(gray[y0:y1, x0:x1], tr_patch):
                    cell_non_empty[r, c] = True

        # 测量当前面板所有格线的脊高与均匀度，自适应标定该面板的真实外框强度 ref_rv
        seam_margin = max(4, int(round(cell_px * 0.14)))
        v_scores = [
            [
                self._measure_vertical_seam(
                    rv_v,
                    gray_f,
                    bgr,
                    reg.xs[c],
                    reg.ys[r] + seam_margin,
                    reg.ys[r + 1] - seam_margin,
                    allow_black_gap=(0 < c < cols),
                    cell_px=cell_px,
                )
                for c in range(cols + 1)
            ]
            for r in range(rows)
        ]
        h_scores = [
            [
                self._measure_horizontal_seam(
                    rv_h,
                    gray_f,
                    bgr,
                    reg.ys[r],
                    reg.xs[c] + seam_margin,
                    reg.xs[c + 1] - seam_margin,
                    allow_black_gap=(0 < r < rows),
                    cell_px=cell_px,
                )
                for c in range(cols)
            ]
            for r in range(rows + 1)
        ]

        has_clipped_bot = rows >= 8 and (reg.ys[-1] - reg.ys[-2]) < cell_px * 0.88
        has_clipped_right = cols >= 6 and (reg.xs[-1] - reg.xs[-2]) < cell_px * 0.94 and reg.xs[-1] >= gray.shape[1] - 3
        ref_rows = rows - 1 if has_clipped_bot else rows
        ref_cols = cols - 1 if has_clipped_right else cols
        strong_vals = [
            v_scores[r][c][0]
            for r in range(ref_rows)
            for c in range(ref_cols + 1)
            if 8.0 <= v_scores[r][c][0] < 500.0
        ] + [
            h_scores[r][c][0]
            for r in range(ref_rows + 1)
            for c in range(ref_cols)
            if 8.0 <= h_scores[r][c][0] < 500.0
        ]
        ref_rv = float(np.percentile(strong_vals, 75)) if strong_vals else 24.0
        # 1080p+ 高清自适应三级边线判定：严格按 ref_rv 比例并封顶（hi<=19, lo<=13.5），
        # 既切分低对比胸挂/背包，又不切碎 M4A1/垃圾箱内部淡格线
        crisp_th = max(20.0, ref_rv * 0.55)
        hi_th = float(np.clip(ref_rv * 0.34, 9.5, 19.0))
        lo_th = float(np.clip(ref_rv * 0.26, 7.5, 13.5))
        hi_cov = 0.62

        def _is_border(med: float, cov: float, iqr: float, tint_step: bool) -> bool:
            if med >= 500.0:
                return True
            if tint_step:
                return True
            if med >= crisp_th and cov >= 0.52 and iqr <= 22.0:
                return True
            if med >= hi_th and cov >= hi_cov:
                return True
            if med >= lo_th and cov >= 0.84 and iqr <= 10.0:
                return True
            return False

        v_border = np.array(
            [
                [
                    _is_border(*v_scores[r][c])
                    or (
                        (c == 0 or c == cols)
                        and v_scores[r][c][0] >= 6.0
                        and v_scores[r][c][1] >= 0.78
                        and v_scores[r][c][2] <= 4.0
                    )
                    for c in range(cols + 1)
                ]
                for r in range(rows)
            ],
            dtype=bool,
        )
        h_border = np.array(
            [
                [
                    _is_border(*h_scores[r][c])
                    or (
                        (r == 0 or r == rows)
                        and h_scores[r][c][0] >= 6.0
                        and h_scores[r][c][1] >= 0.78
                        and h_scores[r][c][2] <= 4.0
                    )
                    for c in range(cols)
                ]
                for r in range(rows + 1)
            ],
            dtype=bool,
        )
        # 对视口裁切的最后半行/最右半列，其外缘即视口边界，显式封口防止周长门控丢弃该半格
        if rows >= 6 and (reg.ys[-1] - reg.ys[-2]) < cell_px * 0.88:
            h_border[rows, :] = True
        if cols >= 6 and (reg.xs[-1] - reg.xs[-2]) < cell_px * 0.94 and reg.xs[-1] >= gray.shape[1] - 3:
            v_border[:, cols] = True

        # 共线边线缺口愈合：当整条容器分隔边线两侧均为高强度真边线（如垃圾箱与弹匣箱之间 32/32/33/12/50），
        # 中间仅有 1 格因简称文字或徽标遮挡掉至 med>=8，在并查集前先补齐该 1 格缺口，防止形成 L 型错连丢失整箱！
        h_heal = h_border.copy()
        for r in range(1, rows):
            for c in range(cols):
                if h_border[r, c]:
                    continue
                med, cov, _, _ = h_scores[r][c]
                if med < 8.0 or cov < 0.50:
                    continue
                left_strong = c > 0 and h_border[r, c - 1] and h_scores[r][c - 1][0] >= 22.0
                right_strong = c + 1 < cols and h_border[r, c + 1] and h_scores[r][c + 1][0] >= 22.0
                left_run = (
                    c >= 2
                    and left_strong
                    and h_border[r, c - 2]
                    and h_scores[r][c - 2][0] >= 22.0
                )
                right_run = (
                    c + 2 < cols
                    and right_strong
                    and h_border[r, c + 2]
                    and h_scores[r][c + 2][0] >= 22.0
                )
                if (left_strong and right_strong) or left_run or right_run:
                    h_heal[r, c] = True
        h_border = h_heal

        v_heal = v_border.copy()
        off0_h = max(3, int(round(cell_px * 0.07)))
        off1_h = max(6, int(round(cell_px * 0.16)))
        fh_g, fw_g = gray_f.shape[:2]
        for c in range(1, cols):
            sx_c = reg.xs[c]
            for r in range(rows):
                if v_border[r, c]:
                    continue
                med, cov, _, _ = v_scores[r][c]
                up_strong = r > 0 and v_border[r - 1, c] and v_scores[r - 1][c][0] >= 22.0
                dn_strong = r + 1 < rows and v_border[r + 1, c] and v_scores[r + 1][c][0] >= 22.0
                if med >= 8.0 and cov >= 0.50:
                    up_run = (
                        r >= 2
                        and up_strong
                        and v_border[r - 2, c]
                        and v_scores[r - 2][c][0] >= 22.0
                    )
                    dn_run = (
                        r + 2 < rows
                        and dn_strong
                        and v_border[r + 2, c]
                        and v_scores[r + 2][c][0] >= 22.0
                    )
                    if (up_strong and dn_strong) or up_run or dn_run:
                        v_heal[r, c] = True
                        continue
                # 悬停提示框/Tooltip 遮桥竖缝愈合（布局无关：仅作用于多列仓库/背包容器 cols>=4，不依赖屏幕宽度百分比，完美兼容 16:9 与 21:9 带鱼屏！）
                # 当同列紧邻上下段已存在超强真边线 (med>=35, cov>=0.90) 且当前格两侧呈现极强亮暗阶跃时补齐该段。
                adj_ultra = (
                    cols >= 4
                    and (
                        (r > 0 and v_border[r - 1, c] and v_scores[r - 1][c][0] >= 35.0 and v_scores[r - 1][c][1] >= 0.90)
                        or (r + 1 < rows and v_border[r + 1, c] and v_scores[r + 1][c][0] >= 35.0 and v_scores[r + 1][c][1] >= 0.90)
                    )
                )
                if adj_ultra and med >= 0.0 and cov >= 0.14 and sx_c - off1_h >= 0 and sx_c + off1_h <= fw_g:
                    ya = max(0, reg.ys[r] + seam_margin)
                    yb = min(fh_g, reg.ys[r + 1] - seam_margin)
                    if yb - ya >= 10:
                        rl = gray_f[ya:yb, sx_c - off1_h : sx_c - off0_h].mean(axis=1)
                        rr = gray_f[ya:yb, sx_c + off0_h : sx_c + off1_h].mean(axis=1)
                        ml, mr = float(np.median(rl)), float(np.median(rr))
                        if abs(mr - ml) >= 40.0 and max(ml, mr) >= 80.0 and min(ml, mr) <= 45.0:
                            diff_lr = rr - rl
                            scov = float(np.mean((diff_lr >= 24.0) if mr > ml else (diff_lr <= -24.0)))
                            if scov >= 0.72:
                                hs = np.sort(rr if mr > ml else rl)
                                nh = hs.size
                                if float(hs[nh // 5]) >= 76.0 and float(hs[(3 * nh) // 4] - hs[nh // 4]) <= 24.0:
                                    hi_bgr = (
                                        bgr[ya:yb, sx_c + off0_h : sx_c + off1_h]
                                        if mr > ml
                                        else bgr[ya:yb, sx_c - off1_h : sx_c - off0_h]
                                    ).reshape(-1, 3).mean(axis=0)
                                    if float(hi_bgr.max() - hi_bgr.min()) <= 22.0:
                                        v_heal[r, c] = True
        v_border = v_heal

        uf = _UnionFind(rows * cols)

        def idx(rr: int, cc: int) -> int:
            return rr * cols + cc

        def _should_block_empty_seam(
            ne_a: bool, ne_b: bool, med: float, cov: float, iqr: float
        ) -> bool:
            # 两个空格之间只要存在弱网格线（med >= 2.2，覆盖 >= 0.40）绝不连通（消灭 cn_06 空仓库 5 条假列），
            # 但对无任何格线（med < 2.2）的大件纯色机身内部（如坦克电池/暗色大箱）允许正常合并！
            if not ne_a and not ne_b:
                return med >= 2.2 and cov >= 0.40 and iqr <= 12.0
            if ne_a != ne_b:
                return med >= 7.5 and cov >= 0.62 and iqr <= 12.0
            return False

        for r in range(rows):
            for c in range(cols - 1):
                if v_border[r, c + 1]:
                    continue
                med, cov, iqr, _ = v_scores[r][c + 1]
                if _should_block_empty_seam(
                    bool(cell_non_empty[r, c]), bool(cell_non_empty[r, c + 1]), med, cov, iqr
                ):
                    v_border[r, c + 1] = True
                    continue
                uf.union(idx(r, c), idx(r, c + 1))

        for r in range(rows - 1):
            sy_r = reg.ys[r + 1]
            for c in range(cols):
                if h_border[r + 1, c]:
                    continue
                ne_a = bool(cell_non_empty[r, c])
                ne_b = bool(cell_non_empty[r + 1, c])
                med, cov, iqr, _ = h_scores[r + 1][c]
                if _should_block_empty_seam(ne_a, ne_b, med, cov, iqr):
                    h_border[r + 1, c] = True
                    continue
                # 多列仓库/背包容器（cols >= 4，不依赖屏幕百分比，完美兼容 21:9 带鱼屏）中有物格与紧邻纯空格之间存在强亮暗阶跃时封口！
                # 校验纯空格一侧的均匀性 (lo_iqr <= 8.0) 而非有物侧，避免红底悬停单格吞并下方空格。
                if (
                    ne_a != ne_b
                    and cols >= 4
                    and sy_r - off1_h >= 0
                    and sy_r + off1_h <= fh_g
                ):
                    xa = max(0, reg.xs[c] + seam_margin)
                    xb = min(fw_g, reg.xs[c + 1] - seam_margin)
                    if xb - xa >= 10:
                        ru = gray_f[sy_r - off1_h : sy_r - off0_h, xa:xb].mean(axis=0)
                        rd = gray_f[sy_r + off0_h : sy_r + off1_h, xa:xb].mean(axis=0)
                        mu, md = float(np.median(ru)), float(np.median(rd))
                        if abs(md - mu) >= 35.0 and max(mu, md) >= 72.0 and min(mu, md) <= 35.0:
                            diff_ud = rd - ru
                            scov = float(np.mean((diff_ud >= 22.0) if md > mu else (diff_ud <= -22.0)))
                            if scov >= 0.72:
                                ls = np.sort(ru if md > mu else rd)
                                nl = ls.size
                                if float(ls[(3 * nl) // 4] - ls[nl // 4]) <= 8.0:
                                    h_border[r + 1, c] = True
                                    continue
                uf.union(idx(r, c), idx(r + 1, c))

        # 迭代矩形闭包修复：塔科夫任何真实物品必为完整矩形；
        # 若多格物品内部偶然有 1~2 条物体自带直边触发假边线（如 4x4 垃圾箱顶盖竖筋 / 2x2 PSU 内部淡格线），
        # 自动愈合为完整矩形；但严禁暴力穿透“>=50% 格段为真边线”或“平均脊高>=14且含真边线”的真实容器分隔线（杜绝垃圾箱吞并弹匣箱！）
        for _ in range(3):
            groups: dict[int, list[tuple[int, int]]] = {}
            for r in range(rows):
                for c in range(cols):
                    groups.setdefault(uf.find(idx(r, c)), []).append((r, c))

            changed = False
            for cells in groups.values():
                if len(cells) <= 1:
                    continue
                r0 = min(r for r, _ in cells)
                r1 = max(r for r, _ in cells)
                c0 = min(c for _, c in cells)
                c1 = max(c for _, c in cells)
                sr = r1 - r0 + 1
                sc = c1 - c0 + 1
                if len(cells) == sr * sc or sr > 7 or sc > 10:
                    continue
                if len(cells) / float(sr * sc) < 0.55:
                    continue

                has_v_cut = False
                for cc in range(c0 + 1, c1 + 1):
                    hits = [bool(v_border[rr, cc]) for rr in range(r0, r1 + 1)]
                    if sum(hits) * 2 >= len(hits):
                        has_v_cut = True
                        break
                    if any(hits):
                        mean_rv = float(
                            np.mean([min(v_scores[rr][cc][0], 60.0) for rr in range(r0, r1 + 1)])
                        )
                        if mean_rv >= 14.0:
                            has_v_cut = True
                            break

                has_h_cut = False
                if not has_v_cut:
                    for rr in range(r0 + 1, r1 + 1):
                        hits = [bool(h_border[rr, cc]) for cc in range(c0, c1 + 1)]
                        if sum(hits) * 2 >= len(hits):
                            has_h_cut = True
                            break
                        if any(hits):
                            mean_rv = float(
                                np.mean([min(h_scores[rr][cc][0], 60.0) for cc in range(c0, c1 + 1)])
                            )
                            if mean_rv >= 14.0:
                                has_h_cut = True
                                break
                if not has_v_cut and not has_h_cut and self._box_has_valid_perimeter(
                    v_border, h_border, c0, r0, sc, sr, min_ratio=0.65
                ):
                    root = idx(r0, c0)
                    for rr in range(r0, r1 + 1):
                        for cc in range(c0, c1 + 1):
                            uf.union(root, idx(rr, cc))
                    changed = True
            if not changed:
                break

        groups = {}
        for r in range(rows):
            for c in range(cols):
                groups.setdefault(uf.find(idx(r, c)), []).append((r, c))

        boxes: list[GridCellBox] = []
        for cells in groups.values():
            if not any(cell_non_empty[r, c] for r, c in cells):
                continue
            for rect_c0, rect_r0, rect_sc, rect_sr in self._decompose_group_to_rects(
                cells, cell_non_empty, v_border, h_border, v_scores, h_scores
            ):
                rect_area = rect_sc * rect_sr
                if rect_area >= 4:
                    ne_cnt = int(
                        cell_non_empty[rect_r0 : rect_r0 + rect_sr, rect_c0 : rect_c0 + rect_sc].sum()
                    )
                    # 多格合并块至少 28% 格子非空（1×7 仅含 1 残片 = 14% 剔除，4×2 纯色坦克电池 = 37%+ 保留）
                    if (ne_cnt / float(rect_area)) < 0.28:
                        continue
                if self._box_has_valid_perimeter(
                    v_border, h_border, rect_c0, rect_r0, rect_sc, rect_sr, min_ratio=0.52
                ):
                    boxes.append(self._make_box(reg, rect_c0, rect_r0, rect_sc, rect_sr))
        return boxes

    @staticmethod
    def _decompose_group_to_rects(
        cells: list[tuple[int, int]],
        cell_non_empty: np.ndarray,
        v_border: np.ndarray,
        h_border: np.ndarray,
        v_scores: list[list[tuple[float, float, float, bool]]],
        h_scores: list[list[tuple[float, float, float, bool]]],
        depth: int = 0,
    ) -> list[tuple[int, int, int, int]]:
        """将因单条弱边线误连形成的 L/T 型非矩形连通块沿最强内部格线递归剖分为合法矩形。"""
        if not cells or not any(cell_non_empty[r, c] for r, c in cells):
            return []

        r_min = min(r for r, _ in cells)
        r_max = max(r for r, _ in cells)
        c_min = min(c for _, c in cells)
        c_max = max(c for _, c in cells)
        span_r = r_max - r_min + 1
        span_c = c_max - c_min + 1

        # 塔科夫不存在 6×4 / 8×7 等超大矩形物品（最大仅 5×7 背包或 10×2 超长枪械），超限连通块强制沿最强内缝继续剖分
        small_dim = min(span_c, span_r)
        large_dim = max(span_c, span_r)
        is_valid_tarkov_span = (
            (small_dim <= 2 and large_dim <= 10)
            or (small_dim <= 5 and large_dim <= 7)
        )
        if len(cells) == span_r * span_c and is_valid_tarkov_span:
            return [(c_min, r_min, span_c, span_r)]

        if depth >= 6 or len(cells) <= 1:
            return [(c, r, 1, 1) for r, c in cells if cell_non_empty[r, c]]

        cell_set = set(cells)
        best_score = -1.0
        best_cut: tuple[str, int] | None = None

        # 评估全部内部竖切线
        for cc in range(c_min + 1, c_max + 1):
            shared_rows = [
                rr for rr in range(r_min, r_max + 1) if (rr, cc - 1) in cell_set and (rr, cc) in cell_set
            ]
            # 切分线两端都必须包含实际单元；优先切开已有高边线占比/高脊高或凹凸拐角处
            left_has = any(c < cc for _, c in cells)
            right_has = any(c >= cc for _, c in cells)
            if not (left_has and right_has):
                continue
            if not shared_rows:
                best_cut = ("v", cc)
                best_score = 999.0
                break
            hit_ratio = sum(1 for rr in shared_rows if v_border[rr, cc]) / len(shared_rows)
            mean_rv = float(np.mean([min(v_scores[rr][cc][0], 60.0) for rr in shared_rows]))
            # 凹凸缺口几何加权：在拐角处切分可一步拆分 L 型块
            geom_bonus = 1.0 - (len(shared_rows) / float(span_r))
            score = hit_ratio * 2.5 + (mean_rv / 25.0) + geom_bonus * 1.4
            if score > best_score:
                best_score = score
                best_cut = ("v", cc)

        # 评估全部内部横切线
        if best_score < 999.0:
            for rr in range(r_min + 1, r_max + 1):
                shared_cols = [
                    cc for cc in range(c_min, c_max + 1) if (rr - 1, cc) in cell_set and (rr, cc) in cell_set
                ]
                top_has = any(r < rr for r, _ in cells)
                bot_has = any(r >= rr for r, _ in cells)
                if not (top_has and bot_has):
                    continue
                if not shared_cols:
                    best_cut = ("h", rr)
                    best_score = 999.0
                    break
                hit_ratio = sum(1 for cc in shared_cols if h_border[rr, cc]) / len(shared_cols)
                mean_rv = float(np.mean([min(h_scores[rr][cc][0], 60.0) for cc in shared_cols]))
                geom_bonus = 1.0 - (len(shared_cols) / float(span_c))
                score = hit_ratio * 2.5 + (mean_rv / 25.0) + geom_bonus * 1.4
                if score > best_score:
                    best_score = score
                    best_cut = ("h", rr)

        if best_cut is None:
            return [(c, r, 1, 1) for r, c in cells if cell_non_empty[r, c]]

        axis, pos = best_cut
        if axis == "v":
            part_a = [(r, c) for r, c in cells if c < pos]
            part_b = [(r, c) for r, c in cells if c >= pos]
        else:
            part_a = [(r, c) for r, c in cells if r < pos]
            part_b = [(r, c) for r, c in cells if r >= pos]

        out: list[tuple[int, int, int, int]] = []
        for part in (part_a, part_b):
            if part:
                out.extend(
                    GridDetector._decompose_group_to_rects(
                        part, cell_non_empty, v_border, h_border, v_scores, h_scores, depth + 1
                    )
                )
        return out

    @staticmethod
    def _box_has_valid_perimeter(
        v_border: np.ndarray,
        h_border: np.ndarray,
        c0: int,
        r0: int,
        cols: int,
        rows: int,
        min_ratio: float = 0.60,
    ) -> bool:
        """真实物品包围盒的四周应至少有 >= min_ratio 的外周格边存在真实网格线。"""
        top = h_border[r0, c0 : c0 + cols]
        bot = h_border[r0 + rows, c0 : c0 + cols]
        left = v_border[r0 : r0 + rows, c0]
        right = v_border[r0 : r0 + rows, c0 + cols]
        total_edges = len(top) + len(bot) + len(left) + len(right)
        hits = int(top.sum() + bot.sum() + left.sum() + right.sum())
        return (hits / max(1, total_edges)) >= min_ratio

    @staticmethod
    def _make_box(
        reg: DetectedGridRegion,
        c0: int,
        r0: int,
        cols: int,
        rows: int,
    ) -> GridCellBox:
        x = reg.xs[c0]
        y = reg.ys[r0]
        w = reg.xs[c0 + cols] - x
        h = reg.ys[r0 + rows] - y
        return GridCellBox(x=x, y=y, w=max(1, w), h=max(1, h), cols=cols, rows=rows)

    def _is_empty_cell(
        self,
        patch_gray: np.ndarray,
        top_right_gray: np.ndarray | None = None,
    ) -> bool:
        """判断单格内部是否为空格（5x5 高斯模糊彻底抹平仓库细密斜向网纹底图与平滑暗色渐变）。

        实测对比：
        - 塔科夫空仓库网纹格：模糊后 std ≈ 3.4~4.1，动态范围 p95-p5 ≈ 10~12，边缘密度 = 0.0000
        - 暗色胸挂/安全箱空格平滑渐变：模糊后 std ≈ 7.8~10.5，动态范围 20~31，边缘密度 = 0.0000
        - 实机实体物品（含最暗的 VPX/闪存/暗色握把）：模糊后 std >= 12~55，范围 >= 30~160，边缘密度 >= 0.015~0.28
        """
        blur = cv2.GaussianBlur(patch_gray, (5, 5), 0)
        b_std = float(np.std(blur))
        flat = np.sort(blur.ravel())
        nf = flat.size
        p5 = float(flat[nf // 20])
        p25 = float(flat[nf // 4])
        p95 = float(flat[(nf * 19) // 20])
        b_range = p95 - p5
        b_edges = cv2.Canny(blur, 22, 65)
        b_edge_ratio = float(np.count_nonzero(b_edges)) / max(1, nf)
        # 检查核心区域内相对暗底的前景像素占比，彻底拦截底栏/网格线微渗入导致的空槽误放行
        fg_ratio = float(np.count_nonzero(blur > (p25 + 16.0))) / max(1, nf)

        # 1. 宏观平坦且无边缘，或纯平滑暗色渐变（零物体轮廓 edge_ratio < 0.003），或无前景亮起直接判空
        is_flat_empty = (
            b_std < self.empty_blur_std_threshold and b_range < 22.0 and b_edge_ratio < 0.008
        )
        is_smooth_gradient_empty = b_edge_ratio < 0.003 and b_std < 12.0 and b_range < 34.0
        is_dark_no_fg = b_std < 8.5 and fg_ratio < 0.030 and b_range < 26.0
        if is_flat_empty or is_smooth_gradient_empty or is_dark_no_fg:
            # 仅当格内右上角安全区存在清晰明亮简称文字（且格内非纯黑均匀空底）时才保留
            if top_right_gray is not None and top_right_gray.size > 0:
                if float(np.mean(top_right_gray > 148)) >= 0.025 and b_std >= 4.8:
                    return False
            return True

        return False

    @staticmethod
    def _deduplicate_boxes(boxes: list[GridCellBox]) -> list[GridCellBox]:
        if len(boxes) <= 1:
            return boxes
        kept: list[GridCellBox] = []
        for box in sorted(boxes, key=lambda b: b.w * b.h, reverse=True):
            dup = False
            for prev in kept:
                ix0 = max(box.x, prev.x)
                iy0 = max(box.y, prev.y)
                ix1 = min(box.x + box.w, prev.x + prev.w)
                iy1 = min(box.y + box.h, prev.y + prev.h)
                inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                min_area = max(1, min(box.w * box.h, prev.w * prev.h))
                # 塔科夫真实网格物品彼此完全不相交；收紧至 0.25 彻底杜绝错位双区域给同一件物品贴多个价签
                if inter / min_area > 0.25:
                    dup = True
                    break
            if not dup:
                kept.append(box)
        return kept

    def fuse_with_yolo(
        self,
        bgr_frame: np.ndarray,
        classical_out: GridDetectionOutput,
        yolo_out: YoloDetectionResult,
    ) -> GridDetectionOutput:
        """Phase 2 混合融合：经典亚像素网格 + 零泄露合成训练 YOLO11n（拆并框 / 修切框 / 补漏框 / 屏蔽检视窗内部）。"""
        if bgr_frame is None or bgr_frame.size == 0 or (not yolo_out.items and not yolo_out.inspects):
            return classical_out

        fh, fw = bgr_frame.shape[:2]
        cpx = (
            float(classical_out.cell_px)
            if classical_out.cell_px >= MIN_CELL_PX
            else float(np.clip(fh * BASE_CELL_RATIO, MIN_CELL_PX, MAX_CELL_PX))
        )

        # 复用与经典检测器一致的塔科夫固定 UI 禁区（顶栏 / 底部快捷栏 / 左下角血量负重条）
        top_nav_y = int(round(fh * 0.048)) if fh >= 700 else 0
        quickbar_y = int(round(fh * 0.885)) if fh >= 700 else fh
        footer_y = int(round(fh * 0.915)) if fh >= 700 else fh
        qb_x_min = 0.18 * fw if (fw / max(1, fh)) < 1.50 else 0.22 * fw
        qb_x_max = 0.84 * fw if (fw / max(1, fh)) < 1.50 else 0.72 * fw
        status_hud_y = int(round(fh * 0.815)) if fh >= 700 else fh
        status_hud_x = int(round(fw * 0.34)) if fw >= 1000 else 0

        # 有效检视弹窗（物品/武器检视窗）：屏蔽其内部及明显跨骑边界 (>=15% 面积重叠) 的槽位，避免残字误判（留给 Phase 3 专属估价）
        valid_inspects = [
            ib
            for ib in yolo_out.inspects
            if ib.conf >= 0.55 and ib.w >= int(round(cpx * 5.0)) and ib.h >= int(round(cpx * 4.5))
        ]

        def _inter_area(ax: int, ay: int, aw: int, ah: int, bx: int, by: int, bw: int, bh: int) -> int:
            ix0 = max(ax, bx)
            iy0 = max(ay, by)
            ix1 = min(ax + aw, bx + bw)
            iy1 = min(ay + ah, by + bh)
            return max(0, ix1 - ix0) * max(0, iy1 - iy0)

        def _in_inspect(x: int, y: int, w: int, h: int) -> bool:
            area = max(1, w * h)
            return any(
                _inter_area(x, y, w, h, ib.x, ib.y, ib.w, ib.h) / area >= 0.15
                for ib in valid_inspects
            )

        # 1. 严格几何 + 内容非空过滤 YOLO 物品框（100% 剔除空格、暗影空装备槽、快捷栏、主播摄像头与非整数格杂框）
        valid_yolo: list[tuple[GridCellBox, float]] = []
        for yb in yolo_out.items:
            if yb.conf < 0.44:
                continue
            xc = yb.x + yb.w * 0.5
            yc = yb.y + yb.h * 0.5
            if yc < top_nav_y or yc > footer_y:
                continue
            if yc >= quickbar_y and qb_x_min <= xc <= qb_x_max:
                continue
            if yc >= status_hud_y and xc <= status_hud_x:
                continue
            if _in_inspect(yb.x, yb.y, yb.w, yb.h):
                continue

            cols_f = yb.w / cpx
            rows_f = yb.h / cpx
            cols = int(round(cols_f))
            rows = int(round(rows_f))
            if not (1 <= cols <= 8 and 1 <= rows <= 5):
                continue
            err_w = abs(yb.w - cols * cpx) / cpx
            err_h = abs(yb.h - rows * cpx) / cpx
            max_err = 0.22 if (cols == 1 and rows == 1) else 0.26
            if err_w > max_err or err_h > max_err:
                continue

            x0, y0 = max(0, yb.x), max(0, yb.y)
            x1, y1 = min(fw, yb.x + yb.w), min(fh, yb.y + yb.h)
            if x1 - x0 < 24 or y1 - y0 < 24:
                continue
            crop = bgr_frame[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            gray_c = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            margin = max(4, int(round(min(cw, ch) * 0.14)))
            inner_g = gray_c[margin : max(margin + 4, ch - margin), margin : max(margin + 4, cw - margin)]
            if inner_g.size < 16:
                continue
            tr_h = max(8, min(ch // 2, int(round(cpx * 0.26))))
            tr_g = gray_c[2:tr_h, int(cw * 0.25) : max(int(cw * 0.25) + 4, cw - 2)]
            if self._is_empty_cell(inner_g, tr_g):
                continue
            # 拦截无文字暗影斜纹空装备槽（如空面部装备/空枪套/空背部武器槽，其核心区亮度 95 分位仅 40~56）
            inner_bgr = crop[margin : max(margin + 4, ch - margin), margin : max(margin + 4, cw - margin)]
            inner_v = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
            if float(np.percentile(inner_v, 95)) < 65.0:
                continue

            valid_yolo.append(
                (GridCellBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0, cols=cols, rows=rows), yb.conf)
            )

        # 先剔除落入或明显跨骑高置信检视窗的经典误检框（即使 valid_yolo 为空也须执行）
        classical_boxes = [c for c in classical_out.items if not _in_inspect(c.x, c.y, c.w, c.h)]
        if not valid_yolo:
            if len(classical_boxes) == len(classical_out.items):
                return classical_out
            return GridDetectionOutput(cell_px=cpx, regions=classical_out.regions, items=classical_boxes)

        # 2. Case A：用高置信非重叠 YOLO 子框反拆经典『合并框』(MERGE)
        surviving_classical: list[GridCellBox] = []
        split_replacements: list[GridCellBox] = []
        used_yolo_idx: set[int] = set()
        for c in classical_boxes:
            c_area = max(1, c.w * c.h)
            if c.cols * c.rows >= 2:
                inside_y: list[tuple[int, GridCellBox, float]] = []
                for yi, (yb, yconf) in enumerate(valid_yolo):
                    if yconf < 0.48 or (yb.cols * yb.rows) >= (c.cols * c.rows):
                        continue
                    inter = _inter_area(c.x, c.y, c.w, c.h, yb.x, yb.y, yb.w, yb.h)
                    if inter / max(1, yb.w * yb.h) >= 0.68:
                        inside_y.append((yi, yb, yconf))
                # 选出彼此不重叠的子框集合
                picked: list[tuple[int, GridCellBox]] = []
                picked_area = 0
                for yi, yb, _ in inside_y:
                    if any(
                        _inter_area(yb.x, yb.y, yb.w, yb.h, pb.x, pb.y, pb.w, pb.h)
                        / max(1, min(yb.w * yb.h, pb.w * pb.h))
                        > 0.25
                        for _, pb in picked
                    ):
                        continue
                    picked.append((yi, yb))
                    picked_area += yb.w * yb.h
                if len(picked) >= 2 and (picked_area / c_area) >= 0.68:
                    for yi, yb in picked:
                        split_replacements.append(yb)
                        used_yolo_idx.add(yi)
                    continue
            surviving_classical.append(c)

        # 3. Case B：用高置信完整多格 YOLO 框修复经典『切片框』(SLICE，如 1×2 OFZ / 5×2 步枪被误切)
        dropped_c_idx: set[int] = set()
        unsliced_replacements: list[GridCellBox] = []
        for yi, (yb, yconf) in enumerate(valid_yolo):
            if yi in used_yolo_idx or yconf < 0.54 or (yb.cols * yb.rows) < 2:
                continue
            y_area = max(1, yb.w * yb.h)
            frag_indices: list[int] = []
            frag_area = 0
            for ci, c in enumerate(surviving_classical):
                if ci in dropped_c_idx or (c.cols * c.rows) >= (yb.cols * yb.rows):
                    continue
                inter = _inter_area(c.x, c.y, c.w, c.h, yb.x, yb.y, yb.w, yb.h)
                if inter / max(1, c.w * c.h) >= 0.72:
                    frag_indices.append(ci)
                    frag_area += c.w * c.h
            if len(frag_indices) >= 2 and (frag_area / y_area) >= 0.60:
                for ci in frag_indices:
                    dropped_c_idx.add(ci)
                unsliced_replacements.append(yb)
                used_yolo_idx.add(yi)

        final_boxes: list[GridCellBox] = [
            c for ci, c in enumerate(surviving_classical) if ci not in dropped_c_idx
        ]
        final_boxes.extend(split_replacements)
        final_boxes.extend(unsliced_replacements)

        # 4. Case C & D：经典已覆盖格保留亚像素原框，经典漏检格 (NO_BOX) 由高置信 YOLO 补齐！
        for yi, (yb, yconf) in enumerate(valid_yolo):
            if yi in used_yolo_idx or yconf < 0.48:
                continue
            overlaps_existing = False
            for fb in final_boxes:
                inter = _inter_area(yb.x, yb.y, yb.w, yb.h, fb.x, fb.y, fb.w, fb.h)
                if inter <= 0:
                    continue
                union = yb.w * yb.h + fb.w * fb.h - inter
                min_a = max(1, min(yb.w * yb.h, fb.w * fb.h))
                if (inter / max(1, union)) >= 0.30 or (inter / min_a) >= 0.42:
                    overlaps_existing = True
                    break
            if not overlaps_existing:
                final_boxes.append(yb)

        deduped = self._deduplicate_boxes(final_boxes)
        return GridDetectionOutput(cell_px=cpx, regions=classical_out.regions, items=deduped)

    def snap_from_detector(
        self,
        bgr_frame: np.ndarray,
        det_out: RtmDetDetectionResult,
    ) -> GridDetectionOutput:
        """Step 4B-5 轻量级热路径（~5–8ms）：直接由 Apache-2.0 四类检测器构建亚像素精吸附网格，彻底退役 163ms 经典全屏检测。"""
        if bgr_frame is None or bgr_frame.size == 0:
            return GridDetectionOutput(cell_px=63.0, regions=[], items=[])

        fh, fw = bgr_frame.shape[:2]
        preset_cell = parse_resolution_expected_cell(self.resolution_preset)
        ref_h = float(np.clip(fh * BASE_CELL_RATIO, MIN_CELL_PX, MAX_CELL_PX))
        ref_min = float(np.clip(min(fw / 1920.0, fh / 1080.0) * 63.0, MIN_CELL_PX, MAX_CELL_PX))
        valid_inspects_pre = [
            ib
            for ib in det_out.inspects
            if ib.conf >= 0.50
            and ib.w >= int(round(min(ref_h, ref_min) * 5.0))
            and ib.h >= int(round(min(ref_h, ref_min) * 4.5))
        ]
        if self.cell_px_override >= MIN_CELL_PX:
            cpx = float(np.clip(self.cell_px_override, MIN_CELL_PX, MAX_CELL_PX))
        elif preset_cell is not None:
            cpx = float(preset_cell)
        else:
            aspect = fw / max(1.0, float(fh))
            is_known_std = (1.25 <= aspect <= 2.45) and any(
                abs(fh - std_h) <= 12 for std_h in (1080, 1200, 1440, 1600, 2160)
            )
            single_sides: list[float] = []
            sq_sides: list[float] = []
            # 双锚点范围覆盖 16:10 (1920x1200/2560x1600 按宽缩放) 与拉伸 4:3/16:10 (1440x1080/2304x1440 按高缩放)
            lo_s = min(ref_h, ref_min) * 0.84
            hi_s = max(ref_h, ref_min) * 1.16
            for ib in det_out.items:
                if ib.conf < 0.45:
                    continue
                # 排除检视窗内部 1×1 配件槽（比主仓库单格略宽 3–4px），防止拉偏全局 cell_px
                ib_area = max(1, ib.w * ib.h)
                if any(
                    max(0, min(ib.x + ib.w, iv.x + iv.w) - max(ib.x, iv.x))
                    * max(0, min(ib.y + ib.h, iv.y + iv.h) - max(ib.y, iv.y))
                    / float(ib_area)
                    >= 0.15
                    for iv in valid_inspects_pre
                ):
                    continue
                if lo_s <= ib.w <= hi_s:
                    single_sides.append(float(ib.w))
                if lo_s <= ib.h <= hi_s:
                    single_sides.append(float(ib.h))
                if (
                    ib.conf >= 0.55
                    and MIN_CELL_PX <= ib.w <= MAX_CELL_PX
                    and MIN_CELL_PX <= ib.h <= MAX_CELL_PX
                    and 0.86 <= (ib.w / float(max(1, ib.h))) <= 1.16
                ):
                    sq_sides.append(0.5 * (float(ib.w) + float(ib.h)))
            if len(single_sides) >= 6:
                med_s = float(np.median(single_sides))
                chosen_ref = (
                    ref_h
                    if abs(med_s - ref_h) <= abs(med_s - ref_min)
                    else ref_min
                )
                # 塔科夫物品格外框含两侧 1px 边框（N*cpx + 1，如 1080p 单格 64px 对应 cpx=63.0）
                if abs((med_s - 1.0) - chosen_ref) < abs(med_s - chosen_ref):
                    med_s -= 1.0
                tol_cpx = 2.0 if is_known_std else 3.0
                cpx = float(np.clip(med_s, chosen_ref - tol_cpx, chosen_ref + tol_cpx))
            elif (not is_known_std) and len(sq_sides) >= 6:
                cpx = float(np.clip(float(np.median(sq_sides)) - 1.0, MIN_CELL_PX, MAX_CELL_PX))
            else:
                cpx = ref_h

        if not det_out.items:
            return GridDetectionOutput(cell_px=cpx, regions=[], items=[])

        # 塔科夫固定 UI 禁区（兼容 16:9 / 16:10 / 4:3 / 21:9 居中带鱼屏 / 4K）
        ui_x0, ui_w = compute_ui_horizontal_bounds(fw, fh)
        top_nav_y = int(round(fh * 0.048)) if fh >= 700 else 0
        quickbar_y = int(round(fh * 0.885)) if fh >= 700 else fh
        footer_y = int(round(fh * 0.915)) if fh >= 700 else fh
        ui_aspect = ui_w / float(max(1, fh))
        qb_x_min = ui_x0 + (0.18 * ui_w if ui_aspect < 1.50 else 0.22 * ui_w)
        qb_x_max = ui_x0 + (0.84 * ui_w if ui_aspect < 1.50 else 0.72 * ui_w)
        status_hud_y = int(round(fh * 0.815)) if fh >= 700 else fh
        status_hud_x = int(round(fw * 0.34)) if fw >= 1000 else 0

        valid_inspects = [
            ib
            for ib in det_out.inspects
            if ib.conf >= 0.55 and ib.w >= int(round(cpx * 5.0)) and ib.h >= int(round(cpx * 4.5))
        ]
        valid_popups = [
            pb
            for pb in det_out.popups
            if pb.conf >= 0.48 and pb.w >= int(round(cpx * 2.0)) and pb.h >= int(round(cpx * 2.0))
        ]

        def _inter_area(ax: int, ay: int, aw: int, ah: int, bx: int, by: int, bw: int, bh: int) -> int:
            ix0 = max(ax, bx)
            iy0 = max(ay, by)
            ix1 = min(ax + aw, bx + bw)
            iy1 = min(ay + ah, by + bh)
            return max(0, ix1 - ix0) * max(0, iy1 - iy0)

        def _in_inspect(x: int, y: int, w: int, h: int) -> bool:
            area = max(1, w * h)
            return any(
                _inter_area(x, y, w, h, ib.x, ib.y, ib.w, ib.h) / area >= 0.15
                for ib in valid_inspects
            )

        def _in_popup_layer(x: int, y: int, w: int, h: int) -> int:
            area = float(max(1, w * h))
            return 1 if any(
                _inter_area(x, y, w, h, pb.x, pb.y, pb.w, pb.h) / area >= 0.65
                for pb in valid_popups
            ) else 0

        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        shortnames = det_out.shortnames

        def _has_top_shortname(x0: int, y0: int, w: int, h: int) -> bool:
            top_lim = y0 + min(h, max(24.0, cpx * 0.50))
            for sb in shortnames:
                if sb.conf < 0.38:
                    continue
                cy = sb.y + sb.h * 0.5
                if cy < y0 - 2 or cy > top_lim:
                    continue
                inter = _inter_area(x0, y0, w, h, sb.x, sb.y, sb.w, sb.h)
                if inter / float(max(1, sb.w * sb.h)) >= 0.62:
                    return True
            return False

        def _score_neutral_axis(
            band_bgr: np.ndarray,
            is_start: bool,
        ) -> np.ndarray:
            """对 1D 轴带计算中性灰外框脊线分：剔除亮白滚动条 (>142) 与内缩 2px 投保金边 (chroma>30)，并救回金边外侧真实 1px 灰线。"""
            # band_bgr: (L+2, 3) float32 均值 (B, G, R)
            b_m = band_bgr[:, 0]
            g_m = band_bgr[:, 1]
            r_m = band_bgr[:, 2]
            gray_m = 0.114 * b_m + 0.587 * g_m + 0.299 * r_m
            chroma = np.maximum(np.maximum(b_m, g_m), r_m) - np.minimum(np.minimum(b_m, g_m), r_m)
            is_gold = (chroma > 30.0) & (r_m > g_m + 8.0) & (g_m > b_m + 8.0)

            mid_gray = gray_m[1:-1]
            mid_chroma = chroma[1:-1]
            ridge = mid_gray - 0.5 * (gray_m[:-2] + gray_m[2:])

            # 若真实 1px 灰线内侧紧邻亮金投保框，拉普拉斯脊会被金边抵消；用外侧单边阶跃救回真实外框
            inward_gold = is_gold[2:] if is_start else is_gold[:-2]
            outward_step = (mid_gray - gray_m[:-2]) if is_start else (mid_gray - gray_m[2:])
            rescued = np.where(inward_gold, np.maximum(ridge, 0.85 * outward_step), ridge)

            is_neutral = (mid_gray <= 142.0) & (mid_chroma <= 30.0)
            return np.where(is_neutral, rescued, -1e6)

        def _snap_axis_joint(
            p0: int,
            p1: int,
            limit: int,
            radius: int,
            get_band_bgr,
            enforce_span: bool,
        ) -> tuple[int, int]:
            """双边联合 1D 吸附：优先锁住匹配 N*cpx 步长的中性灰外框对，杜绝 63px -> 59~61px 内缩截字！"""
            lo0, hi0 = max(1, p0 - radius), min(limit - 2, p0 + radius)
            lo1, hi1 = max(1, p1 - radius), min(limit - 2, p1 + radius)
            if hi0 < lo0 or hi1 < lo1:
                return p0, p1
            sc0 = _score_neutral_axis(get_band_bgr(lo0 - 1, hi0 + 2), is_start=True)
            sc1 = _score_neutral_axis(get_band_bgr(lo1 - 1, hi1 + 2), is_start=False)

            cands0: list[tuple[int, float]] = [(p0, 0.0)]
            for idx in np.where(sc0 >= 8.0)[0]:
                cands0.append((lo0 + int(idx), float(sc0[int(idx)])))
            cands1: list[tuple[int, float]] = [(p1, 0.0)]
            for idx in np.where(sc1 >= 8.0)[0]:
                cands1.append((lo1 + int(idx), float(sc1[int(idx)])))

            raw_span = float(p1 - p0)
            exp_cells = max(1, int(round(raw_span / cpx)))
            exp_span = float(exp_cells) * cpx
            raw_err = abs(raw_span - exp_span)
            use_span = enforce_span and raw_err <= cpx * 0.28

            best_pair = (p0, p1)
            best_obj = -1e9
            for q0, s0 in cands0:
                for q1, s1 in cands1:
                    span = float(q1 - q0)
                    if span < 20.0:
                        continue
                    if use_span:
                        # 禁止在原框已贴合 N*cpx 时把物品框向内缩水超过 1.5px（彻底消除 59~61px 缩框）
                        if span < exp_span - 1.5 and span < raw_span - 1.0:
                            continue
                        err_px = abs(span - exp_span)
                        obj = s0 + s1 - 14.0 * err_px
                    else:
                        obj = s0 + s1
                    if obj > best_obj:
                        best_obj = obj
                        best_pair = (q0, q1)
            return best_pair

        def _snap_edge_1d(
            x0: int, y0: int, x1: int, y1: int, radius: int = 4, enforce_h_span: bool = True
        ) -> tuple[int, int, int, int]:
            """~0.03ms/框轻量 BGR 中性灰双边联合吸附：免疫亮白滚动条与内缩金边，保持亚像素 N*cpx 对齐。"""
            dx = max(4, (x1 - x0) // 6)
            dy = max(4, (y1 - y0) // 6)
            sx0, sx1 = min(x1 - 1, x0 + dx), max(x0 + 1, x1 - dx)
            sy0, sy1 = min(y1 - 1, y0 + dy), max(y0 + 1, y1 - dy)

            nx0, ny0, nx1, ny1 = x0, y0, x1, y1
            if sx1 - sx0 >= 8:
                ny0, ny1 = _snap_axis_joint(
                    y0,
                    y1,
                    fh,
                    radius,
                    lambda a, b: bgr_frame[a:b, sx0:sx1].mean(axis=1, dtype=np.float32),
                    enforce_span=enforce_h_span,
                )
            if sy1 - sy0 >= 8:
                nx0, nx1 = _snap_axis_joint(
                    x0,
                    x1,
                    fw,
                    radius,
                    lambda a, b: bgr_frame[sy0:sy1, a:b].mean(axis=0, dtype=np.float32),
                    enforce_span=True,
                )
            if nx1 - nx0 >= 20 and ny1 - ny0 >= 20:
                return nx0, ny0, nx1, ny1
            return x0, y0, x1, y1

        scroll_top_lim = max(top_nav_y + int(round(cpx * 0.35)), int(fh * 0.082))
        scroll_bot_lim = int(fh * 0.86)

        def _grid_dims(
            bw_i: int,
            bh_i: int,
            x0_i: int = -1,
            y0_i: int = -1,
            y1_i: int = -1,
            det_conf: float = 0.0,
        ) -> tuple[int, int, float, float, bool]:
            # 半开网格区间 [x0, x1) 与经典 GridDetector / IconIndex 完全像素对齐（N 格宽即 N*cpx）
            eff_w = max(1.0, float(bw_i))
            eff_h = max(1.0, float(bh_i))
            cols_f = eff_w / cpx
            rows_f = eff_h / cpx
            cols_i = int(round(cols_f))
            xc_i = (x0_i + bw_i * 0.5) if x0_i >= 0 else fw * 0.5
            # 严格收紧顶/底滚动边界范围（排除左侧独立装备栏），且仅当真有高度截短时才置 is_clip，
            # 绝不放行完整顶/底行的纵向越界合并框绕过 Pass 2 裁齐！
            at_scroll_edge = (
                det_conf >= 0.65
                and xc_i >= fw * 0.26
                and y0_i >= 0
                and y1_i >= 0
                and (y0_i <= scroll_top_lim or y1_i >= scroll_bot_lim)
            )
            single_clipped = 0.40 <= rows_f < 0.78
            rows_i = 1 if single_clipped else max(1, int(round(rows_f)))
            err_w_f = abs(eff_w - cols_i * cpx) / cpx
            err_h_f = abs(eff_h - rows_i * cpx) / cpx
            is_clip = single_clipped or (
                at_scroll_edge and 0.40 <= rows_f <= 4.75 and (rows_f < 0.82 or err_h_f > 0.18)
            )
            return cols_i, rows_i, err_w_f, err_h_f, is_clip

        def _validate_and_pack(
            det_conf: float, x0: int, y0: int, x1: int, y1: int
        ) -> tuple[int, float, GridCellBox] | None:
            bw_i = x1 - x0
            bh_i = y1 - y0
            if bw_i < 24 or bh_i < 24:
                return None
            if _in_inspect(x0, y0, bw_i, bh_i):
                return None
            cols_i, rows_i, err_w_f, err_h_f, is_clip = _grid_dims(
                bw_i, bh_i, x0_i=x0, y0_i=y0, y1_i=y1, det_conf=det_conf
            )
            if not (1 <= cols_i <= 10 and 1 <= rows_i <= 7):
                return None
            if min(cols_i, rows_i) > 5 or (min(cols_i, rows_i) > 2 and max(cols_i, rows_i) > 7):
                return None
            max_err = 0.24 if (cols_i == 1 and rows_i == 1) else 0.28
            if err_w_f > max_err or ((not is_clip) and err_h_f > max_err):
                return None

            crop = bgr_frame[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            gray_c = gray[y0:y1, x0:x1]
            margin = max(4, int(round(min(cw, ch) * 0.14)))
            inner_g = gray_c[
                margin : max(margin + 4, ch - margin), margin : max(margin + 4, cw - margin)
            ]
            if inner_g.size < 16:
                return None
            has_sn = _has_top_shortname(x0, y0, bw_i, bh_i)
            xc_box = x0 + bw_i * 0.5
            # 角色左侧独立装备栏（带 `[>]` 空槽图标）严格位于屏幕最左 26% 以内；中部胸挂/背包（0.30..0.48）绝不按空装备槽强杀暗色黑枪/握把！
            is_left_equip_area = xc_box < fw * 0.26
            if (not has_sn) or is_left_equip_area:
                tr_h = max(8, min(ch // 2, int(round(cpx * 0.26))))
                tr_g = gray_c[2:tr_h, int(cw * 0.25) : max(int(cw * 0.25) + 4, cw - 2)]
                if (not has_sn) and self._is_empty_cell(inner_g, tr_g):
                    return None
                inner_bgr = crop[
                    margin : max(margin + 4, ch - margin), margin : max(margin + 4, cw - margin)
                ]
                inner_v = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
                v_floor = 65.0 if is_left_equip_area else 40.0
                if float(np.percentile(inner_v, 95)) < v_floor:
                    return None

            in_popup = _in_popup_layer(x0, y0, bw_i, bh_i)
            return (
                in_popup,
                det_conf,
                GridCellBox(x=x0, y=y0, w=bw_i, h=bh_i, cols=cols_i, rows=rows_i),
            )

        wider_r = max(7, int(round(cpx * 0.14)))
        cand_boxes: list[tuple[int, float, GridCellBox]] = []
        bleed_candidates: list[tuple[int, float, int, int, int, int]] = []
        for det_b in det_out.items:
            if det_b.conf < 0.40:
                continue
            xc = det_b.x + det_b.w * 0.5
            yc = det_b.y + det_b.h * 0.5
            if yc < top_nav_y or yc > footer_y:
                continue
            if yc >= quickbar_y and qb_x_min <= xc <= qb_x_max:
                continue
            if yc >= status_hud_y and xc <= status_hud_x:
                continue
            if _in_inspect(det_b.x, det_b.y, det_b.w, det_b.h):
                continue

            x0 = max(0, det_b.x)
            y0 = max(0, det_b.y)
            x1 = min(fw, det_b.x + det_b.w)
            y1 = min(fh, det_b.y + det_b.h)
            if x1 - x0 < 24 or y1 - y0 < 24:
                continue

            _, _, _, _, pre_clip = _grid_dims(
                x1 - x0, y1 - y0, x0_i=x0, y0_i=y0, y1_i=y1, det_conf=det_b.conf
            )
            x0, y0, x1, y1 = _snap_edge_1d(x0, y0, x1, y1, radius=4, enforce_h_span=(not pre_clip))
            cols_i, rows_i, err_w_f, err_h_f, is_clip = _grid_dims(
                x1 - x0, y1 - y0, x0_i=x0, y0_i=y0, y1_i=y1, det_conf=det_b.conf
            )
            # 若 4px 轻吸附仍有 >0.09 格误差（如大箱右缘偏 6–8px），尝试 ±0.14*cpx 扩径仅当显著降低整格误差时采纳
            if err_w_f > 0.09 or ((not is_clip) and err_h_f > 0.09):
                wx0, wy0, wx1, wy1 = _snap_edge_1d(
                    x0, y0, x1, y1, radius=wider_r, enforce_h_span=(not is_clip)
                )
                _, _, w_ew, w_eh, w_clip = _grid_dims(
                    wx1 - wx0, wy1 - wy0, x0_i=wx0, y0_i=wy0, y1_i=wy1, det_conf=det_b.conf
                )
                cur_err = err_w_f + (0.0 if is_clip else err_h_f)
                new_err = w_ew + (0.0 if w_clip else w_eh)
                if new_err + 0.02 < cur_err:
                    x0, y0, x1, y1 = wx0, wy0, wx1, wy1
                    cols_i, rows_i, err_w_f, err_h_f, is_clip = _grid_dims(
                        x1 - x0, y1 - y0, x0_i=x0, y0_i=y0, y1_i=y1, det_conf=det_b.conf
                    )

            max_err = 0.24 if (cols_i == 1 and rows_i == 1) else 0.28
            # 即使处于滚动顶/底边界，只要高置信多格框纵向误差超阈，仍先送入 Pass 2 做同层邻格越界裁齐（避免向下吞噬下方真格）
            needs_bleed_check = err_w_f > max_err or err_h_f > max_err
            if needs_bleed_check:
                if det_b.conf >= 0.65 and (
                    (x1 - x0) >= int(cpx * 1.45) or (y1 - y0) >= int(cpx * 1.45)
                ):
                    bleed_candidates.append(
                        (_in_popup_layer(x0, y0, x1 - x0, y1 - y0), det_b.conf, x0, y0, x1, y1)
                    )
                    continue
                if err_w_f > max_err or (not is_clip):
                    continue

            packed = _validate_and_pack(det_b.conf, x0, y0, x1, y1)
            if packed is not None:
                cand_boxes.append(packed)

        # Pass 2：高置信多格框同层邻格越界修正（如 4×4 大箱边缘渗入相邻 2×2/1×1 格，或左侧装备槽含标题头）
        if bleed_candidates:
            pass1_clean = [(ip, b) for ip, _, b in cand_boxes]
            inward_max = max(12, int(round(cpx * 0.62)))
            for cand_ip, b_conf, x0, y0, x1, y1 in bleed_candidates:
                rx0, ry0, rx1, ry1 = x0, y0, x1, y1
                # A) 严格仅在同一图层（弹窗 vs 背景仓库）沿已确认清晰邻格共享网格边裁齐轻微渗入侧
                for nb_ip, nb in pass1_clean:
                    if nb_ip != cand_ip:
                        continue
                    nb_x1 = nb.x + nb.w
                    nb_y1 = nb.y + nb.h
                    ix0 = max(rx0, nb.x)
                    iy0 = max(ry0, nb.y)
                    ix1 = min(rx1, nb_x1)
                    iy1 = min(ry1, nb_y1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    v_ov = (iy1 - iy0) / float(max(1, min(ry1 - ry0, nb.h)))
                    h_ov = (ix1 - ix0) / float(max(1, min(rx1 - rx0, nb.w)))
                    if v_ov >= 0.45:
                        if nb.x < rx0 < nb_x1 < rx1 and (nb_x1 - rx0) <= 0.48 * (rx1 - rx0):
                            rx0 = max(rx0, nb_x1)
                        elif rx0 < nb.x < rx1 < nb_x1 and (rx1 - nb.x) <= 0.48 * (rx1 - rx0):
                            rx1 = min(rx1, nb.x)
                    if h_ov >= 0.45:
                        if nb.y < ry0 < nb_y1 < ry1 and (nb_y1 - ry0) <= 0.48 * (ry1 - ry0):
                            ry0 = max(ry0, nb_y1)
                        elif ry0 < nb.y < ry1 < nb_y1 and (ry1 - nb.y) <= 0.48 * (ry1 - ry0):
                            ry1 = min(ry1, nb.y)
                if rx1 - rx0 < 24 or ry1 - ry0 < 24:
                    continue
                _, _, _, _, post_clip = _grid_dims(
                    rx1 - rx0, ry1 - ry0, x0_i=rx0, y0_i=ry0, y1_i=ry1, det_conf=b_conf
                )
                rx0, ry0, rx1, ry1 = _snap_edge_1d(
                    rx0, ry0, rx1, ry1, radius=wider_r, enforce_h_span=(not post_clip)
                )
                cols_i, rows_i, err_w_f, err_h_f, is_clip = _grid_dims(
                    rx1 - rx0, ry1 - ry0, x0_i=rx0, y0_i=ry0, y1_i=ry1, det_conf=b_conf
                )
                max_err = 0.24 if (cols_i == 1 and rows_i == 1) else 0.28

                # B) 若裁齐邻格后某轴仍有整格偏差（含左侧穿戴槽 20px 标题栏），沿向内中性灰网格脊线精吸附
                if err_w_f > max_err and (rx1 - rx0) >= int(cpx * 1.45):
                    dy = max(4, (ry1 - ry0) // 6)
                    sy0, sy1 = min(ry1 - 1, ry0 + dy), max(ry0 + 1, ry1 - dy)
                    if sy1 - sy0 >= 8:
                        best_w_fix: tuple[float, int, int] | None = None
                        for side in ("left", "right"):
                            if side == "left":
                                lo, hi = max(1, rx0), min(rx1 - int(cpx * 0.8), rx0 + inward_max)
                            else:
                                lo, hi = max(rx0 + int(cpx * 0.8), rx1 - inward_max), min(fw - 2, rx1)
                            if hi < lo:
                                continue
                            band_bgr = bgr_frame[sy0:sy1, lo - 1 : hi + 2].mean(axis=0, dtype=np.float32)
                            valid_r = _score_neutral_axis(band_bgr, is_start=(side == "left"))
                            for oi in np.where(valid_r >= 8.0)[0]:
                                pos = lo + int(oi)
                                cx0, cx1 = (pos, rx1) if side == "left" else (rx0, pos)
                                _, _, c_ew, _, _ = _grid_dims(
                                    cx1 - cx0, ry1 - ry0, x0_i=cx0, y0_i=ry0, y1_i=ry1, det_conf=b_conf
                                )
                                if c_ew <= 0.16:
                                    sc = float(valid_r[int(oi)]) - 20.0 * c_ew
                                    if best_w_fix is None or sc > best_w_fix[0]:
                                        best_w_fix = (sc, cx0, cx1)
                        if best_w_fix is not None:
                            rx0, rx1 = best_w_fix[1], best_w_fix[2]
                            cols_i, rows_i, err_w_f, err_h_f, is_clip = _grid_dims(
                                rx1 - rx0, ry1 - ry0, x0_i=rx0, y0_i=ry0, y1_i=ry1, det_conf=b_conf
                            )

                if (not is_clip) and err_h_f > max_err and (ry1 - ry0) >= int(cpx * 1.25):
                    dx = max(4, (rx1 - rx0) // 6)
                    sx0, sx1 = min(rx1 - 1, rx0 + dx), max(rx0 + 1, rx1 - dx)
                    if sx1 - sx0 >= 8:
                        best_h_fix: tuple[float, int, int] | None = None
                        for side in ("top", "bottom"):
                            if side == "top":
                                lo, hi = max(1, ry0), min(ry1 - int(cpx * 0.8), ry0 + inward_max)
                            else:
                                lo, hi = max(ry0 + int(cpx * 0.8), ry1 - inward_max), min(fh - 2, ry1)
                            if hi < lo:
                                continue
                            band_bgr = bgr_frame[lo - 1 : hi + 2, sx0:sx1].mean(axis=1, dtype=np.float32)
                            valid_r = _score_neutral_axis(band_bgr, is_start=(side == "top"))
                            for oi in np.where(valid_r >= 6.0)[0]:
                                pos = lo + int(oi)
                                cy0, cy1 = (pos, ry1) if side == "top" else (ry0, pos)
                                _, _, _, c_eh, c_cl = _grid_dims(
                                    rx1 - rx0, cy1 - cy0, x0_i=rx0, y0_i=cy0, y1_i=cy1, det_conf=b_conf
                                )
                                if (not c_cl) and c_eh <= 0.16:
                                    sc = float(valid_r[int(oi)]) - 20.0 * c_eh
                                    if best_h_fix is None or sc > best_h_fix[0]:
                                        best_h_fix = (sc, cy0, cy1)
                        if best_h_fix is not None:
                            ry0, ry1 = best_h_fix[1], best_h_fix[2]

                packed = _validate_and_pack(b_conf, rx0, ry0, rx1, ry1)
                if packed is not None:
                    cand_boxes.append(packed)

        # 优先保留弹窗内顶层格与高置信框，再做防重框去重；
        # 若高置信多格框（如 4×4 大箱）仅单侧轻微渗入同层更高置信邻格，先沿共享边界裁齐重验而非直接丢弃！
        cand_boxes.sort(key=lambda t: (t[0], t[1], t[2].w * t[2].h), reverse=True)
        kept_entries: list[tuple[int, GridCellBox]] = []
        for in_pop, conf_b, box in cand_boxes:
            b_area = max(1, box.w * box.h)
            dup = False
            conflict_same_layer: list[GridCellBox] = []
            has_cross_layer_conflict = False
            for prev_ip, prev in kept_entries:
                inter = _inter_area(box.x, box.y, box.w, box.h, prev.x, prev.y, prev.w, prev.h)
                if inter <= 0:
                    continue
                min_a = max(1, min(b_area, prev.w * prev.h))
                if inter / float(min_a) > 0.28:
                    dup = True
                    if prev_ip == in_pop:
                        conflict_same_layer.append(prev)
                    else:
                        has_cross_layer_conflict = True
            if not dup:
                kept_entries.append((in_pop, box))
                continue
            if (
                (not has_cross_layer_conflict)
                and conf_b >= 0.65
                and (box.cols * box.rows) >= 2
                and conflict_same_layer
            ):
                tx0, ty0, tx1, ty1 = box.x, box.y, box.x + box.w, box.y + box.h
                for prev in conflict_same_layer:
                    px1, py1 = prev.x + prev.w, prev.y + prev.h
                    ix0, iy0 = max(tx0, prev.x), max(ty0, prev.y)
                    ix1, iy1 = min(tx1, px1), min(ty1, py1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    v_ov = (iy1 - iy0) / float(max(1, min(ty1 - ty0, prev.h)))
                    h_ov = (ix1 - ix0) / float(max(1, min(tx1 - tx0, prev.w)))
                    if v_ov >= 0.45:
                        if prev.x < tx0 < px1 < tx1 and (px1 - tx0) <= 0.45 * (tx1 - tx0):
                            tx0 = max(tx0, px1)
                        elif tx0 < prev.x < tx1 < px1 and (tx1 - prev.x) <= 0.45 * (tx1 - tx0):
                            tx1 = min(tx1, prev.x)
                    if h_ov >= 0.45:
                        if prev.y < ty0 < py1 < ty1 and (py1 - ty0) <= 0.45 * (ty1 - ty0):
                            ty0 = max(ty0, py1)
                        elif ty0 < prev.y < ty1 < py1 and (ty1 - prev.y) <= 0.45 * (ty1 - ty0):
                            ty1 = min(ty1, prev.y)
                if (tx0, ty0, tx1, ty1) != (box.x, box.y, box.x + box.w, box.y + box.h):
                    tx0, ty0, tx1, ty1 = _snap_edge_1d(tx0, ty0, tx1, ty1, radius=wider_r)
                    repacked = _validate_and_pack(conf_b, tx0, ty0, tx1, ty1)
                    if repacked is not None:
                        r_ip, _, rbox = repacked
                        r_area = max(1, rbox.w * rbox.h)
                        if not any(
                            _inter_area(rbox.x, rbox.y, rbox.w, rbox.h, prev.x, prev.y, prev.w, prev.h)
                            / float(max(1, min(r_area, prev.w * prev.h)))
                            > 0.28
                            for _, prev in kept_entries
                        ):
                            kept_entries.append((r_ip, rbox))

        kept: list[GridCellBox] = [b for _, b in kept_entries]

        # 构造轻量级面板外接区域（弹窗独立建区；中部按纵向间距拆开胸挂/口袋/背包/安全箱防 Gamma 误触发滚动截半；
        # 左侧装备按单格紧包避免把 3D 呼吸人物纳入静态帧差分掩码！）
        regions: list[DetectedGridRegion] = []
        for pb in valid_popups:
            p_cols = max(1, int(round(pb.w / cpx)))
            p_rows = max(1, int(round(pb.h / cpx)))
            regions.append(
                DetectedGridRegion(
                    x=pb.x, y=pb.y, w=pb.w, h=pb.h, cols=p_cols, rows=p_rows, xs=[], ys=[]
                )
            )
        if kept_entries:
            stash_grp: list[GridCellBox] = []
            mid_grp: list[GridCellBox] = []
            left_grp: list[GridCellBox] = []
            for in_pop, b in kept_entries:
                if in_pop:
                    continue
                xc = b.x + b.w * 0.5
                if xc >= ui_x0 + ui_w * 0.52:
                    stash_grp.append(b)
                elif xc >= ui_x0 + ui_w * 0.28:
                    mid_grp.append(b)
                else:
                    left_grp.append(b)

            def _emit_region(grp: list[GridCellBox]) -> None:
                if not grp:
                    return
                rx0 = min(b.x for b in grp)
                ry0 = min(b.y for b in grp)
                rx1 = max(b.x + b.w for b in grp)
                ry1 = max(b.y + b.h for b in grp)
                rw, rh = rx1 - rx0, ry1 - ry0
                regions.append(
                    DetectedGridRegion(
                        x=rx0,
                        y=ry0,
                        w=rw,
                        h=rh,
                        cols=max(1, int(round(rw / cpx))),
                        rows=max(1, int(round(rh / cpx))),
                        xs=[],
                        ys=[],
                    )
                )

            _emit_region(stash_grp)
            # 中部面板（胸挂 / 口袋 / 背包 / 安全箱）按 >1.2*cpx 垂直空隙拆分为独立紧凑容器区
            if mid_grp:
                mid_sorted = sorted(mid_grp, key=lambda b: b.y)
                cur_cluster: list[GridCellBox] = [mid_sorted[0]]
                cur_bot = mid_sorted[0].y + mid_sorted[0].h
                gap_thr = int(round(cpx * 1.2))
                for b in mid_sorted[1:]:
                    if b.y - cur_bot > gap_thr:
                        _emit_region(cur_cluster)
                        cur_cluster = [b]
                        cur_bot = b.y + b.h
                    else:
                        cur_cluster.append(b)
                        cur_bot = max(cur_bot, b.y + b.h)
                _emit_region(cur_cluster)
            # 左侧装备槽直接各自建区，绝不把中间 3D 人物预览框包进静态帧差分区域！
            for b in left_grp:
                _emit_region([b])

        return GridDetectionOutput(cell_px=cpx, regions=regions, items=kept)
