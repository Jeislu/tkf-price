"""自适应网格检测与多格物品连通分割 v4（分辨率自适应步长 + 区域相对边线阈值 + 矩形闭包 + 去网格纹理判空）。"""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from tkf_price.models import GridCellBox

# 1080p 基准下塔科夫单格步长约 63px（兼容 720p ~42px 到 4K ~126px，避开 ~38-41px 侧边图标间距）
BASE_CELL_RATIO = 63.0 / 1080.0
MIN_CELL_PX = 40
MAX_CELL_PX = 140

# 常见分辨率预设 -> 标准基准单格像素（塔科夫格子严格随垂直分辨率 H 线性缩放：H * 63 / 1080）
RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "720p": (1280, 720),
    "1280x720": (1280, 720),
    "1080p": (1920, 1080),
    "1920x1080": (1920, 1080),
    "2560x1080": (2560, 1080),
    "1440p": (2560, 1440),
    "2k": (2560, 1440),
    "2560x1440": (2560, 1440),
    "3440x1440": (3440, 1440),
    "2160p": (3840, 2160),
    "4k": (3840, 2160),
    "3840x2160": (3840, 2160),
}
_RES_RE = re.compile(r"^\s*(\d{3,4})\s*[xX×]\s*(\d{3,4})\s*$")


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
            init_len = max(24, int(round(ref_cell * 0.54)))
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
                    p_h[iy0:iy1, ix0:ix1] = h_mask[iy0:iy1, ix0:ix1]
                    p_v[iy0:iy1, ix0:ix1] = v_mask[iy0:iy1, ix0:ix1]
                    sub_regs = self._find_grid_regions(
                        gray, p_h, p_v, border_h, border_v, cell_px, w, h
                    )
                    if sub_regs:
                        popup_regions.extend(sub_regs)
                        active_popup_rects.append((px, py, pw, ph))
                        # 从背景层挖空弹窗覆盖区，彻底杜绝底层背包/仓库格线穿透弹窗！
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
        # 放宽色度上限至 <=42（兼容 720p H.264 4:2:0 压缩暖灰边框如钥匙收纳 median=27）与亮度上限至 200（兼容垃圾箱 172~182 亮框）
        rv_min = 14.0 if cell_px <= 52.0 else 18.0
        bright_frame = (gray >= 75) & (gray <= 200) & ((max_c - min_c) <= 42)
        fh_mask = (bright_frame & (rv_h >= rv_min)).astype(np.uint8) * 255
        fv_mask = (bright_frame & (rv_v >= rv_min)).astype(np.uint8) * 255

        min_span = max(60, int(round(cell_px * 1.9)))
        fh_lines = cv2.morphologyEx(
            fh_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_span, 1))
        )
        fv_lines = cv2.morphologyEx(
            fv_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_span))
        )
        frame_mask = cv2.bitwise_or(fh_lines, fv_lines)
        closed = cv2.dilate(frame_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        popups: list[tuple[int, int, int, int, int]] = []
        for cnt in contours:
            px, py, pw, ph = cv2.boundingRect(cnt)
            # 扣除 dilate(5x5) 带来的 2px 外扩，回归真实弹窗外框坐标
            px += 2
            py += 2
            pw = max(1, pw - 4)
            ph = max(1, ph - 4)
            if pw < int(cell_px * 2.1) or ph < int(cell_px * 2.3):
                continue
            if pw > int(frame_w * 0.80) or ph > int(frame_h * 0.88):
                continue

            # 验证顶/底/左/右四条亮灰外框连续覆盖率（顶+底+至少一侧 >= 0.80 且另一侧 >= 0.35，兼容滚动条/微遮挡）
            x0, x1 = max(0, px), min(frame_w, px + pw)
            y0, y1 = max(0, py), min(frame_h, py + ph)
            top_cov = float(np.mean(np.max(fh_mask[max(0, y0 - 2) : min(frame_h, y0 + 4), x0:x1], axis=0) > 0))
            bot_cov = float(np.mean(np.max(fh_mask[max(0, y1 - 4) : min(frame_h, y1 + 2), x0:x1], axis=0) > 0))
            left_cov = float(np.mean(np.max(fv_mask[y0:y1, max(0, x0 - 2) : min(frame_w, x0 + 4)], axis=1) > 0))
            right_cov = float(np.mean(np.max(fv_mask[y0:y1, max(0, x1 - 4) : min(frame_w, x1 + 2)], axis=1) > 0))
            if top_cov < 0.78 or bot_cov < 0.78:
                continue
            if max(left_cov, right_cov) < 0.78 or min(left_cov, right_cov) < 0.35:
                continue

            # 定位标题栏底部的纯黑分隔线（位于顶部下方 0.28~0.68 * cell_px 之间）
            h_lo = min(y1 - 1, y0 + max(10, int(round(cell_px * 0.28))))
            h_hi = min(y1 - 1, y0 + max(18, int(round(cell_px * 0.68))))
            if h_hi <= h_lo + 2:
                continue
            header_band = gray[y0 + 3 : h_lo, x0 + 6 : max(x0 + 7, x1 - 6)]
            if header_band.size < 16:
                continue
            hdr_med = float(np.median(header_band))
            if not (14.0 <= hdr_med <= 58.0):
                continue

            sep_band = gray[h_lo:h_hi, x0 + 6 : max(x0 + 7, x1 - 6)]
            row_p75 = np.percentile(sep_band, 75, axis=1)
            best_sep_rel = int(np.argmin(row_p75))
            if float(row_p75[best_sep_rel]) > 22.0:
                continue
            grid_y0 = h_lo + best_sep_rel
            if (y1 - grid_y0) < int(cell_px * 1.8):
                continue
            popups.append((x0, y0, x1 - x0, y1 - y0, grid_y0))

        # 若存在嵌套矩形，仅保留最外层弹窗
        popups.sort(key=lambda p: p[2] * p[3], reverse=True)
        kept: list[tuple[int, int, int, int, int]] = []
        for cand in popups:
            cx, cy, cw, ch, _ = cand
            if any(
                kx <= cx + 4 and ky <= cy + 4 and kx + kw >= cx + cw - 4 and ky + kh >= cy + ch - 4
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
        # 除常规中性灰网格框外，仅放行塔科夫已投保装备的高亮琥珀金细边框（如 B=120 G=157 R=179），
        # 严控亮度与色差防止误吸人物剪影/棕褐色护甲纹理导致左侧面板粘连
        insured_gold = (
            (gray >= 80)
            & (gray <= 185)
            & (r.astype(np.int16) >= g.astype(np.int16) + 12)
            & (g.astype(np.int16) >= b.astype(np.int16) + 16)
            & ((max_c - min_c) <= 85)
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
        """多谐波梳状自相关估计基频单格步长 cell_px（兼容宽屏/4:3/16:10/窗口化并抑制 2× 谐波锁频）。"""
        expected = preset_cell or float(np.clip(frame_h * BASE_CELL_RATIO, MIN_CELL_PX, MAX_CELL_PX))
        aspect = frame_w / max(1, frame_h)
        is_standard_game_frame = frame_w >= 960 and frame_h >= 600 and 1.20 <= aspect <= 2.45

        h_proj = np.sum(h_mask > 0, axis=1).astype(np.float64)
        v_proj = np.sum(v_mask > 0, axis=0).astype(np.float64)

        k3 = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        h_s = np.convolve(h_proj, k3, mode="same")
        v_s = np.convolve(v_proj, k3, mode="same")

        if preset_cell is not None:
            min_lag = max(MIN_CELL_PX, int(round(preset_cell - 7)))
            max_lag = min(MAX_CELL_PX, int(round(preset_cell + 7)))
        else:
            min_lag = MIN_CELL_PX
            # 窗口化/4:3 画面下禁止搜索窗超过理论值的 1.45×，彻底杜绝 2× 谐波锁频（如 47px 锁成 101px）
            upper_cap = int(round(expected * 1.45)) if is_standard_game_frame else MAX_CELL_PX
            max_lag = min(MAX_CELL_PX, upper_cap, max(MIN_CELL_PX + 1, min(frame_w, frame_h) // 3))

        def ac(lag: int) -> float:
            if lag <= 0:
                return 0.0
            sh = float(np.dot(h_s[:-lag], h_s[lag:])) if lag < len(h_s) else 0.0
            sv = float(np.dot(v_s[:-lag], v_s[lag:])) if lag < len(v_s) else 0.0
            return sh + sv

        raw_ac = {lag: ac(lag) for lag in range(20, min(max_lag * 3 + 2, max(frame_w, frame_h)))}

        best_lag = expected
        best_score = -1e18
        for lag in range(min_lag, max_lag + 1):
            a1 = raw_ac.get(lag, 0.0)
            a2 = raw_ac.get(lag * 2, 0.0)
            a3 = raw_ac.get(lag * 3, 0.0)
            ahalf = raw_ac.get(lag // 2, 0.0)
            score = a1 + 0.45 * a2 + 0.20 * a3 - 0.72 * ahalf
            if is_standard_game_frame or preset_cell is not None:
                dist = abs(lag - expected) / max(1.0, expected)
                score *= 1.0 + 0.18 * float(np.exp(-0.5 * (dist / 0.10) ** 2))
            if score > best_score:
                best_score = score
                best_lag = float(lag)

        if raw_ac.get(int(round(best_lag)), 0.0) < 250.0:
            return expected
        return best_lag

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

        raw_regions: list[DetectedGridRegion] = []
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
        for rx, ry, rw, rh in pre_rects:
            cand_rects.extend(
                self._xy_split_dark_gaps(gray, border_h, border_v, rx, ry, rw, rh, cell_px)
            )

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
            # 超大伪区域（如 14x13 跨越左侧人物剪影+顶部菜单栏）不能仅靠四条外框蒙混过关，内部必须有真实格线支撑
            if cols >= 9 and rows >= 9:
                if v_mean < 0.26 or h_mean < 0.26:
                    continue
            elif cols >= 5 and rows >= 5:
                if v_mean < 0.20 or h_mean < 0.20:
                    continue
            elif cols == 1 and rows == 1:
                if v_outer < 0.50 or h_outer < 0.50:
                    continue
            else:
                if max(v_outer, v_mean) < 0.28 or max(h_outer, h_mean) < 0.28:
                    continue

            raw_regions.append(
                DetectedGridRegion(
                    x=gx0,
                    y=gy0,
                    w=gw,
                    h=gh,
                    cols=cols,
                    rows=rows,
                    xs=xs,
                    ys=ys,
                )
            )

        # 剔除完全嵌套在已有更大网格区域内部的 <=2 格伪小区域（杜绝 PSU 等方形物品外壳生成重叠 "?" 幽灵框）
        raw_regions.sort(key=lambda r: r.w * r.h, reverse=True)
        kept: list[DetectedGridRegion] = []
        for reg in raw_regions:
            if reg.cols * reg.rows <= 2:
                is_nested = False
                reg_area = max(1, reg.w * reg.h)
                for big in kept:
                    ix0 = max(reg.x, big.x)
                    iy0 = max(reg.y, big.y)
                    ix1 = min(reg.x + reg.w, big.x + big.w)
                    iy1 = min(reg.y + reg.h, big.y + big.h)
                    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                    if inter / reg_area >= 0.60:
                        is_nested = True
                        break
                if is_nested:
                    continue
            kept.append(reg)
        return kept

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
            # 用 O(N) 阈值占比替代 3×np.percentile 排序，速度提升 ~40 倍且严格锁定纯黑槽（防劈碎暗色容器/长枪）
            dark = (np.mean(g_mat <= 19, axis=axis) >= 0.85) & (
                np.mean(g_mat <= 25, axis=axis) >= 0.93
            )
            if not np.any(dark):
                return []
            runs: list[tuple[int, int, float]] = []
            b_proj = np.mean(b_mat, axis=axis)
            i = 0
            while i < n:
                if not dark[i]:
                    i += 1
                    continue
                j = i
                while j < n and dark[j]:
                    j += 1
                gap_w = j - i
                # 窄缝（3~0.32*cell_px）：经典胸挂/多口袋 4~14px 纯暗槽；宽暗带仅允许极黑面板空底（>=96% <= 17）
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
        best_val = -1.0
        n_steps = max(20, int(round(cell_px * 2)))
        for s in range(n_steps):
            phase = (s / float(n_steps)) * cell_px
            positions = np.arange(phase, length, cell_px)
            idxs = np.clip(np.round(positions).astype(int), 0, length - 1)
            val = float(np.sum(smooth[idxs]))
            if val > best_val:
                best_val = val
                best_phase = phase

        tol = max(2, int(round(cell_px * 0.06)))
        raw_positions = np.arange(best_phase, length + 2.0, cell_px)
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
            if abs(length - cell_px) <= cell_px * 0.16:
                snapped = [0, length - 1]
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
        """在 sx ± 2px 窗口内测量最强竖直边线与两侧平底色阶跃，内部缝仅对“纯黑槽+紧邻亮边框”判定胸挂分隔。"""
        fh, fw = rv_v.shape[:2]
        ys = slice(max(0, y0), min(fh, y1))
        if ys.stop - ys.start < 6 or sx < 4 or sx >= fw - 4:
            return 999.0, 1.0, 0.0, False

        # 胸挂多口袋分隔槽特征（窗口随 cell_px 等比缩放兼容 720p~4K）：
        # 极平坦纯黑带（p80 <= 16 且 p90-p10 <= 9）且近邻清晰亮格边（ridge >= 16 且 灰度 >= 44），
        # 绝不误伤暗室内黑枪/黑刀内部
        gap_r = max(4, int(round(cell_px * 0.08)))
        brd_r = max(7, int(round(cell_px * 0.14)))
        if allow_black_gap and sx >= brd_r + 1 and sx < fw - brd_r - 1:
            g_win = gray_f[ys, sx - gap_r : sx + gap_r + 1]
            col_p80 = np.percentile(g_win, 80, axis=0)
            best_blk = int(np.argmin(col_p80))
            if float(col_p80[best_blk]) <= 16.0:
                blk_p10, blk_p90 = np.percentile(g_win[:, best_blk], [10, 90])
                if float(blk_p90 - blk_p10) <= 9.0:
                    near_rv = np.median(rv_v[ys, sx - brd_r : sx + brd_r + 1], axis=0)
                    near_g = np.median(gray_f[ys, sx - brd_r : sx + brd_r + 1], axis=0)
                    if float(np.max(near_rv)) >= 16.0 and float(np.max(near_g)) >= 44.0:
                        return 500.0, 1.0, 0.0, True

        best_med = -999.0
        best_cov = 0.0
        best_iqr = 999.0
        r_win = 2 if cell_px < 72.0 else 3
        for dx in range(-r_win, r_win + 1):
            x = sx + dx
            if x < 0 or x >= fw:
                continue
            col_rv = rv_v[ys, x]
            med = float(np.median(col_rv))
            if med > best_med:
                best_med = med
                best_cov = float(np.mean(col_rv >= 3.5))
                p20, p80 = np.percentile(gray_f[ys, x], [20, 80])
                best_iqr = float(p80 - p20)

        # 平底到平底的背景色阶跃检测（切分 720p 视频/低对比容器内相邻异底色物品，不切分同底色多格大件）
        has_tint_step = False
        if best_med >= 4.0 and best_cov >= 0.60:
            off0 = max(3, int(round(cell_px * 0.07)))
            off1 = max(6, int(round(cell_px * 0.16)))
            if sx - off1 >= 0 and sx + off1 <= fw:
                g_l = gray_f[ys, sx - off1 : sx - off0]
                g_r = gray_f[ys, sx + off0 : sx + off1]
                if g_l.size >= 12 and g_r.size >= 12:
                    lq20, lq80 = np.percentile(g_l, [20, 80])
                    rq20, rq80 = np.percentile(g_r, [20, 80])
                    if (lq80 - lq20) <= 14.0 and (rq80 - rq20) <= 14.0:
                        c_l = np.median(bgr[ys, sx - off1 : sx - off0].reshape(-1, 3), axis=0)
                        c_r = np.median(bgr[ys, sx + off0 : sx + off1].reshape(-1, 3), axis=0)
                        if float(np.linalg.norm(c_l - c_r)) >= 18.0:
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
        """在 sy ± 2px 窗口内测量最强水平边线与两侧平底色阶跃，内部缝仅对“纯黑槽+紧邻亮边框”判定胸挂分隔。"""
        fh, fw = rv_h.shape[:2]
        xs = slice(max(0, x0), min(fw, x1))
        if xs.stop - xs.start < 6 or sy < 4 or sy >= fh - 4:
            return 999.0, 1.0, 0.0, False

        gap_r = max(4, int(round(cell_px * 0.08)))
        brd_r = max(7, int(round(cell_px * 0.14)))
        if allow_black_gap and sy >= brd_r + 1 and sy < fh - brd_r - 1:
            g_win = gray_f[sy - gap_r : sy + gap_r + 1, xs]
            row_p80 = np.percentile(g_win, 80, axis=1)
            best_blk = int(np.argmin(row_p80))
            if float(row_p80[best_blk]) <= 16.0:
                blk_p10, blk_p90 = np.percentile(g_win[best_blk, :], [10, 90])
                if float(blk_p90 - blk_p10) <= 9.0:
                    near_rv = np.median(rv_h[sy - brd_r : sy + brd_r + 1, xs], axis=1)
                    near_g = np.median(gray_f[sy - brd_r : sy + brd_r + 1, xs], axis=1)
                    if float(np.max(near_rv)) >= 16.0 and float(np.max(near_g)) >= 44.0:
                        return 500.0, 1.0, 0.0, True

        best_med = -999.0
        best_cov = 0.0
        best_iqr = 999.0
        r_win = 2 if cell_px < 72.0 else 3
        for dy in range(-r_win, r_win + 1):
            y = sy + dy
            if y < 0 or y >= fh:
                continue
            row_rv = rv_h[y, xs]
            med = float(np.median(row_rv))
            if med > best_med:
                best_med = med
                best_cov = float(np.mean(row_rv >= 3.5))
                p20, p80 = np.percentile(gray_f[y, xs], [20, 80])
                best_iqr = float(p80 - p20)

        has_tint_step = False
        if best_med >= 4.0 and best_cov >= 0.60:
            off0 = max(3, int(round(cell_px * 0.07)))
            off1 = max(6, int(round(cell_px * 0.16)))
            if sy - off1 >= 0 and sy + off1 <= fh:
                g_u = gray_f[sy - off1 : sy - off0, xs]
                g_d = gray_f[sy + off0 : sy + off1, xs]
                if g_u.size >= 12 and g_d.size >= 12:
                    uq20, uq80 = np.percentile(g_u, [20, 80])
                    dq20, dq80 = np.percentile(g_d, [20, 80])
                    if (uq80 - uq20) <= 14.0 and (dq80 - dq20) <= 14.0:
                        c_u = np.median(bgr[sy - off1 : sy - off0, xs].reshape(-1, 3), axis=0)
                        c_d = np.median(bgr[sy + off0 : sy + off1, xs].reshape(-1, 3), axis=0)
                        if float(np.linalg.norm(c_u - c_d)) >= 18.0:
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
        pad = max(4, int(round(cell_px * 0.11)))
        tr_top_inset = max(4, int(round(cell_px * 0.07)))
        tr_bot_off = max(14, int(round(cell_px * 0.27)))
        tr_left_off = max(4, int(round(cell_px * 0.30)))
        tr_right_inset = max(3, int(round(cell_px * 0.05)))

        for r in range(rows):
            y0, y1 = reg.ys[r] + pad, reg.ys[r + 1] - pad
            if y1 <= y0 + 6:
                continue
            for c in range(cols):
                x0, x1 = reg.xs[c] + pad, reg.xs[c + 1] - pad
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

        strong_vals = [
            s[0] for row in v_scores for s in row if 8.0 <= s[0] < 500.0
        ] + [
            s[0] for row in h_scores for s in row if 8.0 <= s[0] < 500.0
        ]
        ref_rv = float(np.percentile(strong_vals, 75)) if strong_vals else 24.0
        # 分辨率自适应三级边线判定：
        # - 720p / 压缩视频（cell_px <= 52）：1px 真实边框脊高衰减至 6~11，下调上限防整包黏连
        # - 1080p+ 高清：严格按 ref_rv 比例并封顶（hi<=19, lo<=13.5），既切分低对比胸挂/背包，又不切碎 M4A1/垃圾箱内部淡格线
        if cell_px <= 52.0:
            crisp_th = max(14.0, ref_rv * 0.45)
            hi_th = float(np.clip(ref_rv * 0.25, 6.0, 11.5))
            lo_th = float(np.clip(ref_rv * 0.18, 4.5, 7.5))
        else:
            crisp_th = max(20.0, ref_rv * 0.55)
            hi_th = float(np.clip(ref_rv * 0.34, 9.5, 19.0))
            lo_th = float(np.clip(ref_rv * 0.26, 7.5, 13.5))

        def _is_border(med: float, cov: float, iqr: float, tint_step: bool) -> bool:
            if med >= 500.0:
                return True
            if tint_step:
                return True
            if med >= crisp_th and cov >= 0.52 and iqr <= 22.0:
                return True
            if med >= hi_th and cov >= 0.62:
                return True
            if med >= lo_th and cov >= 0.84 and iqr <= 10.0:
                return True
            return False

        v_border = np.array(
            [[_is_border(*v_scores[r][c]) for c in range(cols + 1)] for r in range(rows)],
            dtype=bool,
        )
        h_border = np.array(
            [[_is_border(*h_scores[r][c]) for c in range(cols)] for r in range(rows + 1)],
            dtype=bool,
        )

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
        for c in range(1, cols):
            for r in range(rows):
                if v_border[r, c]:
                    continue
                med, cov, _, _ = v_scores[r][c]
                if med < 8.0 or cov < 0.50:
                    continue
                up_strong = r > 0 and v_border[r - 1, c] and v_scores[r - 1][c][0] >= 22.0
                dn_strong = r + 1 < rows and v_border[r + 1, c] and v_scores[r + 1][c][0] >= 22.0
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
        v_border = v_heal

        uf = _UnionFind(rows * cols)

        def idx(rr: int, cc: int) -> int:
            return rr * cols + cc

        def _should_block_empty_seam(
            ne_a: bool, ne_b: bool, med: float, cov: float, iqr: float
        ) -> bool:
            # 两个空格之间的清晰网格线（如 BlackRock 空槽）绝不连通；
            # 空格与实格之间若有强边框（med >= 12 或高覆盖均质边），也不跨界吞并
            if not ne_a and not ne_b:
                return med >= 6.0 and cov >= 0.75 and iqr <= 10.0
            if ne_a != ne_b:
                return med >= 12.0 and cov >= 0.72 and iqr <= 10.0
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
            for c in range(cols):
                if h_border[r + 1, c]:
                    continue
                med, cov, iqr, _ = h_scores[r + 1][c]
                if _should_block_empty_seam(
                    bool(cell_non_empty[r, c]), bool(cell_non_empty[r + 1, c]), med, cov, iqr
                ):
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
        p5, p95 = np.percentile(blur, [5, 95])
        b_range = float(p95 - p5)
        b_edges = cv2.Canny(blur, 22, 65)
        b_edge_ratio = float(np.mean(b_edges > 0))

        # 1. 宏观平坦且无边缘，或纯平滑暗色渐变（零物体轮廓 edge_ratio < 0.003）直接判空
        is_flat_empty = (
            b_std < self.empty_blur_std_threshold and b_range < 22.0 and b_edge_ratio < 0.006
        )
        is_smooth_gradient_empty = b_edge_ratio < 0.003 and b_std < 12.0 and b_range < 34.0
        if is_flat_empty or is_smooth_gradient_empty:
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
