"""武器检视窗口完整改配估价与单品检视精查子模块（100% 纯截图，零内存/缓存访问）。

核心能力：
1. 混合定位屏幕上的塔科夫检视窗口（YOLO11n `cls=2` + 经典红 `[X]` 标题栏与深黑 3D 预览区双保险，无 YOLO 模型亦可完整工作）；
2. 精读标题栏（兼容中文/英文客户端名、`检视:` 前缀及旧版斜杠别名，自动排除 `修复:` 维修弹窗）；
3. 武器检视窗自动分割底部 `1×1` 配件槽阵列，过滤空槽占位标签与未检视 `?` 槽，批量 `PP-OCRv5` 拼图 + 跨尺寸 `DINOv2` 视觉匹配 + 口径上下文 + 弹匣容量读取，精准识别全部已装配件；
4. 无重复计算估价公式：`max(底枪保底价, 裸机匣收购价 + sum(全部已装配件价))`，输出不带 `>` 的精确整枪总价、高价值配件明细以及每个配件槽的独立价签；
5. 非武器单品检视窗（钥匙/夜视仪/医疗/杂物/护甲等）直接输出精确全名价签，与背包全屏扫描的 `ambiguous_twin` 保护形成闭环体验。
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import cv2
import numpy as np
from rapidfuzz import fuzz

from tkf_price.config import VisionConfig
from tkf_price.data.deep_embedder import DeepVisualIndex
from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.data.pricing import format_price_zh
from tkf_price.models import (
    GridCellBox,
    InspectModEntry,
    InspectWindowSummary,
    ItemRecord,
    RecognitionResult,
)
from tkf_price.vision.inspect_graph import (
    MAG_CAP_RE,
    compute_mod_graph_bonus,
    expand_mod_ocr_queries,
    extract_calibers,
    recall_mod_candidates,
    resolve_weapon_mod_scope,
)
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.yolo_detector import YoloBox

logger = logging.getLogger(__name__)

# 塔科夫检视窗空配件槽原生中文/英文占位标题（绝不可误匹配为真实配件）
_EMPTY_SLOT_LABELS: frozenset[str] = frozenset(
    {
        "基座",
        "准星",
        "照门",
        "前握把",
        "枪托",
        "枪口",
        "枪口装置",
        "瞄准镜",
        "战术配件",
        "枪膛",
        "拉机柄",
        "下挂榴弹",
        "下挂",
        "弹匣",
        "护木",
        "枪管",
        "机匣",
        "上机匣",
        "防尘盖",
        "导轨",
        "侧导轨",
        "底导轨",
        "手枪式握把",
        "握把",
        "消音器",
        "导气箍",
        "脚架",
        "辅助配件",
        "前插板",
        "后插板",
        "左插板",
        "右插板",
        "胸部",
        "背部",
        "颈部",
        "腹股沟",
        "左肩",
        "右肩",
        "mount",
        "sight",
        "rearsight",
        "frontsight",
        "foregrip",
        "stock",
        "muzzle",
        "scope",
        "optic",
        "tactical",
        "chamber",
        "charginghandle",
        "launcher",
        "magazine",
        "handguard",
        "barrel",
        "receiver",
        "pistolgrip",
        "gasblock",
        "bipod",
        "rail",
    }
)

# 需跳过的非检视功能弹窗标题前缀（维修/投保/拆解等）
_SKIP_DIALOG_PREFIXES: tuple[str, ...] = (
    "修复",
    "修理",
    "repair",
    "投保",
    "保险",
    "insure",
    "改装",
    "预设",
    "preset",
    "筛选",
    "交易",
)

# 检视窗标题常见前缀（旧版客户端“检视: XXX”或放大镜图标被 OCR 误读的单字母前缀）
_INSPECT_PREFIX_RE = re.compile(
    r"^(?:(?:检视|检查|查看|inspect)\s*[:：]\s*|(?:[QO0a○◎●]\s+))",
    re.IGNORECASE,
)

_WEIGHT_TAG_RE = re.compile(
    r"\d+\.\d{2,3}\s*(?:千克|千|k[gq9e])\b|\d+\.\d{2,3}\s*(?:千克|千)",
    re.IGNORECASE,
)
_INSPECT_CAT_PREFIX_KW: tuple[str, ...] = (
    "武器",
    "装备",
    "医疗",
    "交易",
    "配件",
    "零件",
    "弹药",
    "补给",
    "消耗",
    "钥匙",
    "特殊",
    "信息",
    "容器",
    "weapon",
    "gear",
    "medical",
    "barter",
    "ammo",
    "provisions",
    "key",
    "special",
)
_EXPLICIT_INSPECT_PREFIX_RE = re.compile(r"^(?:检视|inspect)\s*[:：]", re.IGNORECASE)

_WEAPON_SUBHEADER_KW: tuple[str, ...] = (
    "武器",
    "步枪",
    "冲锋枪",
    "卡宾枪",
    "狙击",
    "霰弹枪",
    "手枪",
    "机枪",
    "发射器",
    "左轮",
    "weapon",
    "rifle",
    "submachine",
    "carbine",
    "shotgun",
    "pistol",
    "sniper",
)

_FIREARM_NAME_KW: tuple[str, ...] = (
    "步枪",
    "卡宾枪",
    "冲锋枪",
    "手枪",
    "霰弹枪",
    "狙击",
    "机枪",
    "发射器",
    "左轮",
    "rifle",
    "carbine",
    "submachine",
    "smg",
    "pistol",
    "shotgun",
    "sniper",
    "launcher",
    "revolver",
)


@dataclass(slots=True)
class DetectedInspectWindow:
    """屏幕中定位到的单个检视窗口包围盒及标题栏几何信息。"""

    x: int
    y: int
    w: int
    h: int
    title_h: int
    source: str  # "yolo" | "classical" | "fused"
    conf: float = 0.85


def _extract_calibers(text: str) -> set[str]:
    return extract_calibers(text)


def _inter_area(ax: int, ay: int, aw: int, ah: int, bx: int, by: int, bw: int, bh: int) -> int:
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    return max(0, ix1 - ix0) * max(0, iy1 - iy0)


class WeaponInspector:
    """塔科夫检视窗口检测、武器全改配总价计算与单品检视精查引擎。"""

    def __init__(
        self,
        db: PriceDatabase,
        ocr: OcrEngine,
        deep_index: DeepVisualIndex | None = None,
        fused_confidence: float = 0.62,
        vision_cfg: VisionConfig | None = None,
    ) -> None:
        self.db = db
        self.ocr = ocr
        self.deep_index = deep_index
        self.vision_cfg: VisionConfig | None = vision_cfg
        self._fused_confidence_override = float(fused_confidence)

    @property
    def fused_confidence(self) -> float:
        if self.vision_cfg is not None:
            return float(self.vision_cfg.fused_confidence)
        return self._fused_confidence_override

    @fused_confidence.setter
    def fused_confidence(self, val: float) -> None:
        self._fused_confidence_override = float(val)
        if self.vision_cfg is not None:
            self.vision_cfg.fused_confidence = float(val)

    @property
    def low_confidence_floor(self) -> float:
        if self.vision_cfg is not None:
            return float(self.vision_cfg.low_confidence_floor)
        return 0.58

    @staticmethod
    def resolve_inspect_cpx(cell_px: float, frame_h: int) -> float:
        """按画面高度将检视窗格距约束在 [0.80, 1.32] × 预期步长内，防检视窗遮挡仓库时经典格距飘高导致漏槽。"""
        exp_cpx = float(np.clip(frame_h * (63.0 / 1080.0), 36.0, 140.0))
        if 0.80 * exp_cpx <= cell_px <= 1.32 * exp_cpx:
            return float(cell_px)
        return exp_cpx

    def detect_inspect_windows(
        self,
        bgr_frame: np.ndarray,
        cell_px: float,
        yolo_inspects: list[YoloBox] | None = None,
    ) -> list[DetectedInspectWindow]:
        """混合检测屏幕上打开的物品/武器检视窗口（YOLO11n + 经典红 [X] 标题栏与深黑 3D 预览区双通道融合）。"""
        if bgr_frame is None or bgr_frame.size == 0:
            return []
        fh, fw = bgr_frame.shape[:2]
        cpx = self.resolve_inspect_cpx(cell_px, fh)
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

        classical_wins = self._detect_classical_inspect_windows(bgr_frame, gray, cpx)
        merged: list[DetectedInspectWindow] = list(classical_wins)

        if yolo_inspects:
            for yb in yolo_inspects:
                if yb.conf < 0.50 or yb.w < int(round(cpx * 5.0)) or yb.h < int(round(cpx * 4.5)):
                    continue
                # 若已与经典红 [X] 检测出的同一检视窗高度重叠，校验经典框宽与置信度后再融合（防止过宽伪经典框覆盖紧凑 YOLO 框！）
                matched_idx = -1
                best_title_distance = float("inf")
                for idx, cw in enumerate(merged):
                    inter = _inter_area(yb.x, yb.y, yb.w, yb.h, cw.x, cw.y, cw.w, cw.h)
                    min_a = max(1, min(yb.w * yb.h, cw.w * cw.h))
                    if inter / min_a >= 0.45:
                        # 容器和前景检视窗可能完全嵌套，靠标题栏右上角的关闭按钮区分。
                        distance = abs(yb.y - cw.y) + abs((yb.x + yb.w) - (cw.x + cw.w))
                        if distance < best_title_distance:
                            matched_idx = idx
                            best_title_distance = distance
                if matched_idx >= 0:
                    cw = merged[matched_idx]
                    if cw.w > int(round(yb.w * 1.22)) or cw.conf < 0.50:
                        cand_y = DetectedInspectWindow(
                            x=max(0, yb.x),
                            y=max(0, yb.y),
                            w=min(fw - max(0, yb.x), yb.w),
                            h=min(fh - max(0, yb.y), yb.h),
                            title_h=max(14, int(round(cpx * 0.40))),
                            source="yolo",
                            conf=float(yb.conf),
                        )
                        if self._has_dark_3d_preview(gray, cand_y, cpx):
                            merged[matched_idx] = cand_y
                        continue
                    # 当 YOLO 与经典检测命中同一检视窗时，优先尊重 YOLO 训得的紧凑窗高（避免单品检视窗向下误吞仓库暗格），
                    # 仅当 YOLO 底边处并非真正水平窗框（如截在配件行中间）且下方确有配件槽时才向下外延！
                    yolo_y1 = min(fh, yb.y + yb.h)
                    classical_y1 = cw.y + cw.h
                    chosen_y1 = yolo_y1
                    if classical_y1 > yolo_y1 + int(round(cpx * 0.4)):
                        band_y0 = max(0, yolo_y1 - 14)
                        band_y1 = min(fh, yolo_y1 + 14)
                        bx0 = max(0, cw.x + 8)
                        bx1 = min(fw, cw.x + cw.w - 8)
                        has_yolo_bottom_frame = False
                        if band_y1 - band_y0 >= 6 and bx1 - bx0 >= 40:
                            sub_b = gray[band_y0:band_y1, bx0:bx1]
                            gy_b = np.abs(cv2.Sobel(sub_b, cv2.CV_32F, 0, 1, ksize=3))
                            if float(np.max(np.mean(gy_b >= 18.0, axis=1))) >= 0.55:
                                has_yolo_bottom_frame = True
                        probe_win = DetectedInspectWindow(
                            x=cw.x, y=cw.y, w=cw.w, h=classical_y1 - cw.y,
                            title_h=cw.title_h, source="fused", conf=cw.conf,
                        )
                        slots_ext = self._detect_mod_slots(bgr_frame, probe_win, cpx)
                        upper_slots = [
                            b for b in slots_ext if b[1] + b[3] <= yolo_y1 + 12
                        ]
                        lower_slots = [
                            b
                            for b in slots_ext
                            if b[1] >= yolo_y1 - 8 and b[1] + b[3] > yolo_y1 + int(round(cpx * 0.25))
                        ]
                        # 多行武器检视窗（如 SVDS/M4A1）行间水平分隔线会触发 has_yolo_bottom_frame；
                        # 仅当上下配件槽满足严格几何连续性（行距 0.95..1.50*cpx、>=2 列 X 轴对齐、槽体尺寸一致）
                        # 且 yolo_y1 并非强外框底边时才外延至经典窗底，彻底杜绝单行检视窗误吞下方仓库物品！
                        multi_row_continuous = False
                        if upper_slots and len(lower_slots) >= 2:
                            up_max_y = max(b[1] for b in upper_slots)
                            lo_min_y = min(b[1] for b in lower_slots)
                            row_dy = lo_min_y - up_max_y
                            x_tol = max(6, int(round(cpx * 0.15)))
                            aligned_lo = sum(
                                1
                                for lx, _ly, _lw, _lh in lower_slots
                                if any(abs(lx - ux) <= x_tol for ux, _uy, _uw, _uh in upper_slots)
                            )
                            up_med_sz = float(np.median([0.5 * (b[2] + b[3]) for b in upper_slots]))
                            lo_med_sz = float(np.median([0.5 * (b[2] + b[3]) for b in lower_slots]))
                            if (
                                int(round(cpx * 0.95)) <= row_dy <= int(round(cpx * 1.45))
                                and aligned_lo >= 2
                                and abs(lo_med_sz - up_med_sz) <= 3.0
                            ):
                                multi_row_continuous = True
                        if ((not has_yolo_bottom_frame) and len(lower_slots) >= 1) or multi_row_continuous:
                            chosen_y1 = classical_y1
                    merged[matched_idx] = DetectedInspectWindow(
                        x=cw.x,
                        y=cw.y,
                        w=cw.w,
                        h=max(int(round(cpx * 4.5)), chosen_y1 - cw.y),
                        title_h=cw.title_h,
                        source="fused",
                        conf=max(cw.conf, float(yb.conf)),
                    )
                    continue
                cand = DetectedInspectWindow(
                    x=max(0, yb.x),
                    y=max(0, yb.y),
                    w=min(fw - max(0, yb.x), yb.w),
                    h=min(fh - max(0, yb.y), yb.h),
                    title_h=max(16, int(round(cpx * 0.40))),
                    source="yolo",
                    conf=float(yb.conf),
                )
                if self._has_dark_3d_preview(gray, cand, cpx):
                    merged.append(cand)

        # 先保留检测器与标题栏共同确认的窗口，避免左上方的背景容器挤掉前景窗口。
        merged.sort(key=lambda w: (w.source != "fused", w.x, w.y))
        deduped: list[DetectedInspectWindow] = []
        for win in merged:
            if any(
                _inter_area(win.x, win.y, win.w, win.h, prev.x, prev.y, prev.w, prev.h)
                / max(1, min(win.w * win.h, prev.w * prev.h))
                >= 0.50
                for prev in deduped
            ):
                continue
            deduped.append(win)
        return sorted(deduped, key=lambda w: (w.x, w.y))

    def _detect_classical_inspect_windows(
        self,
        bgr_frame: np.ndarray,
        gray: np.ndarray,
        cpx: float,
    ) -> list[DetectedInspectWindow]:
        """通过塔科夫统一弹窗结构（暗红/亮红 [X] 关闭按钮 + 深灰标题栏 + 垂直左边框 + 纯黑 3D 预览视口）精准定位检视窗。"""
        fh, fw = bgr_frame.shape[:2]
        b = bgr_frame[:, :, 0].astype(np.int16)
        g = bgr_frame[:, :, 1].astype(np.int16)
        r = bgr_frame[:, :, 2].astype(np.int16)
        # 兼容默认暗红（R≈65, G≈15, B≈18）与悬停亮红（R≈163+, G≤30）关闭按钮
        red_mask = (
            (r >= 45)
            & ((r - np.maximum(g, b)) >= 26)
            & (g <= 78)
            & (b <= 78)
        ).astype(np.uint8)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(red_mask, connectivity=8)
        if n_cc <= 1:
            return []

        gx_abs = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        wins: list[DetectedInspectWindow] = []
        top_min_y = int(round(fh * 0.015))
        bottom_max_y = int(round(fh * 0.65))

        for i in range(1, n_cc):
            rx = int(stats[i, cv2.CC_STAT_LEFT])
            ry = int(stats[i, cv2.CC_STAT_TOP])
            rw = int(stats[i, cv2.CC_STAT_WIDTH])
            rh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if not (top_min_y <= ry <= bottom_max_y):
                continue
            if not (0.24 * cpx <= rw <= 0.68 * cpx and 0.16 * cpx <= rh <= 0.50 * cpx):
                continue
            ar = rw / float(max(1, rh))
            if not (0.95 <= ar <= 2.30) or (area / float(max(1, rw * rh))) < 0.35:
                continue

            x_right = min(fw, rx + rw + 2)
            # 1) 验证 [X] 按钮左侧紧邻一段均匀深灰标题栏（排除血条/装备红点/医疗包误触发）
            bar_x0 = max(0, rx - int(round(cpx * 5.0)))
            bar_x1 = max(bar_x0 + 10, rx - 4)
            bar_strip = gray[ry : min(fh, ry + rh), bar_x0:bar_x1]
            if bar_strip.size < 40:
                continue
            bar_med = float(np.median(bar_strip))
            if not (12.0 <= bar_med <= 72.0):
                continue
            # 标题栏暗像素占比必须高（文字仅占少量亮像素）
            if float(np.mean(bar_strip <= 92)) < 0.72:
                continue

            # 2) 在 [x_right - 13.5*cpx .. x_right - 6.8*cpx] 搜索最清晰的检视窗左边框，
            #    塔科夫标准检视窗宽度高度集中在 ~10.4..10.8*cpx（少量小件检视窗约 8.0..11.2*cpx）
            min_w = int(round(cpx * 7.2))
            max_w = int(round(cpx * 13.5))
            cand_x0_lo = max(0, x_right - max_w)
            cand_x0_hi = max(cand_x0_lo + 1, x_right - min_w)
            if cand_x0_hi <= cand_x0_lo:
                continue

            v_y0 = ry
            v_y1 = min(fh, ry + int(round(cpx * 5.5)))
            if v_y1 - v_y0 < int(round(cpx * 3.5)):
                continue

            # 综合评估左边框：垂直边框连续边缘 + 优先贴合塔科夫典型 10.6*cpx 窗宽
            edge_band = gx_abs[v_y0:v_y1, cand_x0_lo:cand_x0_hi]
            col_edge_cov = np.mean(edge_band >= 18.0, axis=0)
            best_x0 = -1
            best_score = -1.0
            for off in range(len(col_edge_cov)):
                cov = float(col_edge_cov[off])
                if cov < 0.42:
                    continue
                cx0 = cand_x0_lo + off
                cw_ratio = (x_right - cx0) / cpx
                # 标题栏左半端同样应保持深色（不能跨越到亮色背景外）
                left_bar = gray[ry : min(fh, ry + rh), cx0 : min(rx, cx0 + int(round(cpx * 2.0)))]
                if left_bar.size == 0 or float(np.mean(left_bar <= 96)) < 0.65:
                    continue
                # 塔科夫检视窗标准宽 ~10.55*cpx 温和先验，避免选到窗口内部竖线（如 7.5*cpx 处的按钮分隔线）
                width_prior = 1.0 - min(0.35, abs(cw_ratio - 10.55) * 0.08)
                sc = cov * width_prior
                if sc > best_score:
                    best_score = sc
                    best_x0 = cx0

            if best_x0 < 0:
                # 无清晰垂直左窗框的伪红斑直接丢弃（杜绝非检视帧生成 conf=0.25 幻象候选白烧 ~500ms OCR！）
                continue

            # 2.5) 校验 [X] 按钮内部存在清晰的白色 '×' 交叉高亮对比，且标题栏上/下缘具备连续水平窗框（砍掉红罐头/红件伪红斑导致的 ~900ms 误触发）
            x_patch = gray[ry : min(fh, ry + rh), rx : min(fw, rx + rw)]
            if x_patch.size == 0 or (float(np.percentile(x_patch, 98)) - float(np.percentile(x_patch, 20))) < 28.0:
                continue
            win_w = x_right - best_x0
            title_h_est = max(rh + 4, int(round(cpx * 0.36)))
            ty_top = max(0, ry - 2)
            hx0 = max(0, best_x0 + 8)
            hx1 = min(fw, x_right - 8)
            if hx1 - hx0 >= 40:
                gy_abs = np.abs(
                    cv2.Sobel(
                        gray[max(0, ty_top - 4) : min(fh, ty_top + title_h_est + 10), hx0:hx1],
                        cv2.CV_32F,
                        0,
                        1,
                        ksize=3,
                    )
                )
                if gy_abs.size == 0 or float(np.max(np.mean(gy_abs >= 16.0, axis=1))) < 0.50:
                    continue
            # 3) 校验标题栏正下方必须是深黑 3D 预览区（100% 剔除 SICC/THICC/物品箱等格子弹窗！）
            probe_win = DetectedInspectWindow(
                x=best_x0,
                y=ty_top,
                w=win_w,
                h=min(fh - ty_top, int(round(cpx * 15.5))),
                title_h=title_h_est,
                source="classical",
                conf=min(0.95, 0.60 + best_score * 0.35),
            )
            if not self._has_dark_3d_preview(gray, probe_win, cpx):
                continue

            # 4) 向下追踪检视窗实际底边（找最下方的清晰水平窗框或深色主体下界，范围 5.2*cpx..16.5*cpx）
            win_h = self._trace_window_height(gray, probe_win, cpx)
            wins.append(
                DetectedInspectWindow(
                    x=probe_win.x,
                    y=probe_win.y,
                    w=probe_win.w,
                    h=win_h,
                    title_h=probe_win.title_h,
                    source="classical",
                    conf=probe_win.conf,
                )
            )
        return wins

    @staticmethod
    def _has_dark_3d_preview(gray: np.ndarray, win: DetectedInspectWindow, cpx: float) -> bool:
        """校验窗口标题栏正下方是否具备塔科夫检视窗标志性的纯黑 3D 模型预览视口（剔除容器网格弹窗）。"""
        fh, fw = gray.shape[:2]
        py0 = min(fh - 2, win.y + max(win.title_h, int(round(cpx * 0.42))) + int(round(cpx * 0.35)))
        py1 = min(fh, py0 + int(round(cpx * 2.8)))
        px0 = max(0, win.x + int(round(cpx * 0.25)))
        px1 = min(fw, win.x + win.w - int(round(cpx * 0.25)))
        if py1 - py0 < int(round(cpx * 1.8)) or px1 - px0 < int(round(cpx * 5.0)):
            return False

        preview = gray[py0:py1, px0:px1]
        dark_frac = float(np.mean(preview <= 26))
        mean_val = float(np.mean(preview))
        # 容器弹窗（如 SICC/THICC/幸运Scav）内部布满格子灰底（gray≈30~55）与亮灰格线（gray≈75~115），dark_frac < 0.25！
        if dark_frac < 0.48 or mean_val > 58.0:
            return False

        # 额外防容器空格误判：纯黑 3D 预览视口内部绝不存在规则密集的垂直/水平网格线
        gy = np.abs(cv2.Sobel(preview, cv2.CV_32F, 0, 1, ksize=3))
        gx = np.abs(cv2.Sobel(preview, cv2.CV_32F, 1, 0, ksize=3))
        strong_h_lines = int(np.sum(np.mean(gy >= 28.0, axis=1) >= 0.65))
        strong_v_lines = int(np.sum(np.mean(gx >= 28.0, axis=0) >= 0.65))
        if strong_h_lines >= 4 and strong_v_lines >= 4:
            return False
        return True

    @staticmethod
    def _trace_window_height(gray: np.ndarray, win: DetectedInspectWindow, cpx: float) -> int:
        """向下追踪检视窗实际底部边界（兼容高武器检视窗 ~15*cpx 与紧凑单品检视窗 ~6~10*cpx）。"""
        fh, fw = gray.shape[:2]
        x0 = max(0, win.x + 6)
        x1 = min(fw, win.x + win.w - 6)
        y_min_end = min(fh, win.y + int(round(cpx * 5.0)))
        y_max_end = min(fh, win.y + int(round(cpx * 16.5)))
        if y_max_end <= y_min_end or x1 - x0 < 40:
            return min(fh - win.y, int(round(cpx * 10.0)))

        # 检视窗内部行始终以深色为主（每行暗像素 <=68 占比高），一旦脱离窗口底边或遇到强水平底框即可收敛
        sub = gray[win.y:y_max_end, x0:x1]
        gy = np.abs(cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3))
        h_cov = np.mean(gy >= 20.0, axis=1)
        row_dark = np.mean(sub <= 72, axis=1)

        # 找到最后一个连续处于暗色窗口体内的底部水平边框
        last_dark_row = y_min_end - win.y
        bad_streak = 0
        for rel_y in range(int(round(cpx * 4.2)), sub.shape[0]):
            if row_dark[rel_y] >= 0.55:
                last_dark_row = rel_y
                bad_streak = 0
            else:
                bad_streak += 1
                if bad_streak >= int(round(cpx * 0.45)):
                    break

        # 若在 last_dark_row 附近存在清晰的底边水平线，吸附到该底边
        search_lo = max(y_min_end - win.y, last_dark_row - int(round(cpx * 0.8)))
        search_hi = min(sub.shape[0], last_dark_row + 6)
        border_ys = [ry for ry in range(search_lo, search_hi) if h_cov[ry] >= 0.55]
        if border_ys:
            return max(y_min_end - win.y, border_ys[-1] + 2)
        return max(y_min_end - win.y, min(sub.shape[0], last_dark_row + 2))

    def inspect_windows(
        self,
        bgr_frame: np.ndarray,
        cell_px: float,
        windows: list[DetectedInspectWindow] | None = None,
        yolo_inspects: list[YoloBox] | None = None,
        deadline_ts: float | None = None,
        deep_index: DeepVisualIndex | None = None,
    ) -> tuple[list[InspectWindowSummary], list[RecognitionResult]]:
        """对所有打开的检视窗口执行高精度识别与估价，返回结构化汇总及对应的悬浮窗识别结果列表。"""
        if bgr_frame is None or bgr_frame.size == 0 or not self.ocr.enabled:
            return [], []

        fh, fw = bgr_frame.shape[:2]
        cpx = self.resolve_inspect_cpx(cell_px, fh)
        eff_deep = deep_index if deep_index is not None else self.deep_index
        det_wins = (
            windows
            if windows is not None
            else self.detect_inspect_windows(bgr_frame, cpx, yolo_inspects=yolo_inspects)
        )
        if not det_wins:
            return [], []

        summaries: list[InspectWindowSummary] = []
        results: list[RecognitionResult] = []

        for win in det_wins:
            if deadline_ts is not None and time.perf_counter() >= deadline_ts:
                break
            summary, win_results = self._inspect_single_window(
                bgr_frame=bgr_frame,
                win=win,
                cpx=cpx,
                deadline_ts=deadline_ts,
                deep_index=eff_deep,
            )
            if summary is not None:
                summaries.append(summary)
                results.extend(win_results)
        return summaries, results

    def _inspect_single_window(
        self,
        bgr_frame: np.ndarray,
        win: DetectedInspectWindow,
        cpx: float,
        deadline_ts: float | None = None,
        deep_index: DeepVisualIndex | None = None,
    ) -> tuple[InspectWindowSummary | None, list[RecognitionResult]]:
        fh, fw = bgr_frame.shape[:2]
        # 1) 精读标题栏 + 子分类行
        tx0 = max(0, win.x + int(round(cpx * 0.28)))
        tx1 = min(fw, win.x + win.w - int(round(cpx * 0.56)))
        ty0 = max(0, win.y)
        ty1 = min(fh, win.y + max(win.title_h, int(round(cpx * 0.44))))
        if tx1 - tx0 < 40 or ty1 - ty0 < 10:
            return None, []
        title_crop = bgr_frame[ty0:ty1, tx0:tx1]
        # 经典红 [X] 候选极速前置筛查（< 0.1ms）：塔科夫原生检视窗标题栏恒为纯黑灰单色底，若超过 35% 像素呈高饱和彩色（实为彩色物品格底），立即秒拒省去 600ms 三路 DBNet！
        if win.source == "classical":
            tc_hsv = cv2.cvtColor(title_crop, cv2.COLOR_BGR2HSV)
            if float(np.mean(tc_hsv[:, :, 1] > 55)) > 0.35:
                return None, []
        raw_title, title_conf = self.ocr.read_inspect_title(title_crop)
        if not raw_title or title_conf < 0.45:
            return None, []

        title_stripped = raw_title.strip()
        low_title = title_stripped.lower()
        # 剔除维修/投保/改装等非物品检视对话框
        if any(low_title.startswith(p) for p in _SKIP_DIALOG_PREFIXES):
            return None, []

        # 读取子分类行（左侧如 "武器 > 突击步枪" / "装备 > 战术胸挂"）与右上角重量标签（如 "4.617千克" / "0.400千克" / "3.850kg"）
        sub_y0 = min(fh - 2, ty1)
        sub_y1 = min(fh, sub_y0 + int(round(cpx * 0.46)))
        sub_x0 = max(0, win.x + int(round(cpx * 0.10)))
        sub_x1 = min(fw, win.x + int(round(win.w * 0.56)))
        sub_text = ""
        if sub_y1 - sub_y0 >= 8 and sub_x1 - sub_x0 >= 40:
            sub_text, _ = self.ocr.read_inspect_title(bgr_frame[sub_y0:sub_y1, sub_x0:sub_x1])

        wt_x0 = max(0, win.x + win.w - int(round(cpx * 2.55)))
        wt_x1 = min(fw, win.x + win.w)
        wt_text = ""
        if sub_y1 - sub_y0 >= 8 and wt_x1 - wt_x0 >= 32:
            wt_text, _ = self.ocr.read_inspect_title(bgr_frame[sub_y0:sub_y1, wt_x0:wt_x1])

        # 塔科夫检视窗铁律门控：真实检视窗必具以下三项原生 UI 特征之一：
        # 1) 右上角重量标示 (如 "4.617千克" / "0.880千克" / "3.850kg")；
        # 2) 左上角合法分类面包屑 (如 "武器>突击步枪" / "装备>战术胸挂")；
        # 3) 显式 "检视:" / "Inspect:" 标题前缀（老版客户端）。
        # 100% 剔除容器网格弹窗（医疗箱/SICC/THICC）及随机红斑/耐久数字误触发！
        sub_low = sub_text.lower()
        has_weight_sig = bool(_WEIGHT_TAG_RE.search(wt_text))
        has_cat_breadcrumb = (
            (">" in sub_text or "》" in sub_text)
            and any(kw in sub_low for kw in _INSPECT_CAT_PREFIX_KW)
        )
        has_explicit_prefix = bool(_EXPLICIT_INSPECT_PREFIX_RE.search(title_stripped))
        if not (has_weight_sig or has_cat_breadcrumb or has_explicit_prefix):
            return None, []

        is_weapon_sub = any(kw in sub_low for kw in _WEAPON_SUBHEADER_KW)
        base_item, title_score = self._match_inspect_title(
            raw_title=title_stripped,
            prefer_weapon=is_weapon_sub,
        )
        if base_item is None or title_score < 74.0:
            return None, []

        # 严格校验底物确为枪械本体（"gun" in tags 且非信号弹），绝不因噪字把夜视仪/防弹衣/杂物误判为武器！
        is_firearm_base = (
            "gun" in base_item.tags
            and "specialSlot" not in base_item.tags
            and any(
                kw in base_item.name.lower() or kw in base_item.en_name.lower()
                for kw in _FIREARM_NAME_KW
            )
        )
        is_weapon = bool(is_firearm_base)

        # 3D 预览区锚框（位于标题栏与操作按钮之间，左下角放置整枪精确总价卡，绝不遮挡标题和配件槽）
        prev_x = win.x + int(round(cpx * 0.18))
        prev_y = ty1 + int(round(cpx * 0.38))
        prev_w = max(int(round(cpx * 5.0)), win.w - int(round(cpx * 0.36)))
        prev_h = min(
            max(int(round(cpx * 2.2)), int(round(cpx * 3.15))),
            max(int(round(cpx * 1.8)), win.h - int(round(cpx * 1.4))),
        )
        preview_box = GridCellBox(x=prev_x, y=prev_y, w=prev_w, h=prev_h, cols=6, rows=3)

        title_conf_fused = min(0.99, (title_score / 100.0) * max(0.80, min(1.0, title_conf)))
        title_is_low = title_conf_fused < self.fused_confidence

        if not is_weapon:
            if base_item.best_price <= 0:
                if title_is_low:
                    return None, []
                summary = InspectWindowSummary(
                    x=win.x,
                    y=win.y,
                    w=win.w,
                    h=win.h,
                    is_weapon=False,
                    title_text=title_stripped,
                    base_item=base_item,
                    base_price=0,
                    mods=[],
                    total_price=0,
                    detail_text="不可出售",
                )
                rec = RecognitionResult(
                    cell=preview_box,
                    item=base_item,
                    confidence=title_conf_fused,
                    is_low_confidence=False,
                    matched_via="inspect_item",
                    ocr_text=title_stripped,
                    ocr_conf=title_conf,
                    override_price=0,
                    detail_text="不可出售",
                )
                return summary, [rec]
            summary = InspectWindowSummary(
                x=win.x,
                y=win.y,
                w=win.w,
                h=win.h,
                is_weapon=False,
                title_text=title_stripped,
                base_item=base_item,
                base_price=base_item.best_price,
                mods=[],
                total_price=base_item.best_price,
                detail_text="",
            )
            rec = RecognitionResult(
                cell=preview_box,
                item=base_item,
                confidence=title_conf_fused,
                is_low_confidence=title_is_low,
                matched_via="inspect_item",
                ocr_text=title_stripped,
                ocr_conf=title_conf,
                override_price=base_item.best_price,
                detail_text="",
            )
            return summary, [rec]

        # 2) 武器检视窗：分割底部全部 1×1 配件槽并批量识别，同时统计已占用非弹药槽数以严格门控 '>' 保底前缀
        slot_boxes = self._detect_mod_slots(bgr_frame, win, cpx)
        weapon_calibers = _extract_calibers(f"{title_stripped} {base_item.name} {base_item.en_name}")
        mods, populated_mod_slots = self._recognize_mod_slots_with_coverage(
            bgr_frame=bgr_frame,
            slot_boxes=slot_boxes,
            base_weapon=base_item,
            weapon_title=title_stripped,
            weapon_calibers=weapon_calibers,
            deadline_ts=deadline_ts,
            deep_index=deep_index,
        )

        # 3) 零重复计算精确改配总价：统一以 裸机匣收购价 + 已核实高置信配件价 与 底枪/默认预设价取 max；
        #    仅当全部已占用非弹药配件槽均已高置信核实（且 >=2 件）时才判定为完整改配精确总价 (matched_via="inspect_weapon"，去掉 '>')；
        #    任一占槽未核实（如超时/低置信/遮挡）则严守保底契约 (matched_via="inspect_weapon_base"，保留 '>' 前缀)！
        verified_mods = [m for m in mods if m.confidence >= self.fused_confidence]
        receiver_price = (
            base_item.trader_price_rub
            if base_item.trader_price_rub > 0
            else int(round(base_item.base_price * 0.45))
        )
        base_floor = self._weapon_base_floor(base_item)
        mods_sum = sum(m.price for m in verified_mods)
        total_price = max(base_floor, receiver_price + mods_sum)
        has_full_mods = (
            populated_mod_slots >= 2
            and len(verified_mods) >= populated_mod_slots
            and not title_is_low
        )
        raw_detail = self._format_mod_breakdown(verified_mods, receiver_price) if has_full_mods else ""
        if raw_detail:
            from tkf_price.data.weapon_meta import lookup_weapon_tier

            tier_prof = lookup_weapon_tier(base_item)
            detail_text = f"[{tier_prof.tier}推荐] {raw_detail}" if tier_prof is not None else raw_detail
        else:
            detail_text = ""
        matched_via_tag = "inspect_weapon" if has_full_mods else "inspect_weapon_base"

        summary = InspectWindowSummary(
            x=win.x,
            y=win.y,
            w=win.w,
            h=win.h,
            is_weapon=True,
            title_text=title_stripped,
            base_item=base_item,
            base_price=receiver_price,
            mods=verified_mods,
            total_price=total_price,
            detail_text=detail_text,
        )

        win_results: list[RecognitionResult] = [
            RecognitionResult(
                cell=preview_box,
                item=base_item,
                confidence=title_conf_fused,
                is_low_confidence=title_is_low,
                matched_via=matched_via_tag,
                ocr_text=title_stripped,
                ocr_conf=title_conf,
                override_price=total_price,
                detail_text=detail_text,
            )
        ]
        for m in mods:
            if m.price <= 0:
                continue
            win_results.append(
                RecognitionResult(
                    cell=GridCellBox(x=m.x, y=m.y, w=m.w, h=m.h, cols=1, rows=1),
                    item=m.item,
                    confidence=m.confidence,
                    is_low_confidence=m.confidence < self.fused_confidence,
                    matched_via="inspect_mod",
                    ocr_text=m.ocr_text,
                    ocr_conf=m.confidence,
                )
            )
        return summary, win_results

    def _weapon_base_floor(self, base_weapon: ItemRecord) -> int:
        """获取武器底价下限（对 noFlea 裸枪如 SPEAR 6.8，结合其标准“默认”预设保底）。"""
        floor_price = int(base_weapon.best_price)
        if "noFlea" in base_weapon.tags:
            preset = self.db.default_weapon_preset(base_weapon)
            if preset is not None:
                floor_price = max(floor_price, int(preset.best_price))
        return floor_price

    @staticmethod
    def _format_mod_breakdown(mods: list[InspectModEntry], receiver_price: int) -> str:
        """构造紧凑的高价值配件明细（单行 <= 44 字，清晰易读）。"""
        if not mods:
            return f"底枪 {format_price_zh(receiver_price)}" if receiver_price > 0 else ""
        ranked = sorted(mods, key=lambda m: m.price, reverse=True)
        top_show = [m for m in ranked if m.price >= 10_000][:3]
        if not top_show:
            top_show = ranked[:3]
        parts = [f"{m.item.short_name} {format_price_zh(m.price)}" for m in top_show if m.price > 0]
        if not parts:
            return f"含{len(mods)}配件"
        return f"含{len(mods)}配件: " + " · ".join(parts)

    def _match_inspect_title(
        self,
        raw_title: str,
        prefer_weapon: bool,
    ) -> tuple[ItemRecord | None, float]:
        """高精度匹配检视窗完整标题（支持中文/英文全名、旧版 '检视:' 前缀、斜杠双名及后缀噪音剥离）。"""
        cleaned = _INSPECT_PREFIX_RE.sub("", raw_title).strip()
        # 剥离末尾玩家自定义预设版本号（如 "vt1"、"v2"、"默认"、"Default"）或框符噪音
        cleaned_no_suffix = re.sub(
            r"\s*(?:vt\d+|v\d+|默认|default|[□■▪▫])\s*$", "", cleaned, flags=re.IGNORECASE
        ).strip()
        norm_clean = normalize_text(cleaned_no_suffix)
        has_cjk_title = any("\u4e00" <= ch <= "\u9fff" for ch in norm_clean)
        # 拦截超短 1~3 字符英文/乱码误触发（防止伪红斑短乱码误中短名武器）
        if (not has_cjk_title and len(norm_clean) < 4) or (has_cjk_title and len(norm_clean) < 2):
            return None, 0.0

        queries: list[str] = []
        for q in (cleaned, cleaned_no_suffix):
            if q and q not in queries:
                queries.append(q)
        # 兼容斜杠双名（如 "Vepr AKM / VPO-209 .366TKM 卡宾枪" -> 尝试右侧型号段）
        if "/" in cleaned_no_suffix:
            for seg in cleaned_no_suffix.split("/"):
                s = seg.strip()
                if len(s) >= 5 and s not in queries:
                    queries.append(s)

        title_cals = _extract_calibers(cleaned)
        best_item: ItemRecord | None = None
        best_score = -1.0

        for q in queries:
            # 1) 标准 DB 全名模糊召回（中英文全名均已建索引）
            hits = self.db.match_full_name(q, limit=12, min_score=58.0)
            q_norm = normalize_text(q)
            q_low = q.lower().replace("submachinegun", "submachine gun")

            # 2) 若为武器标题，额外扫描全量 gun 条目（仅 ~172 条，0.3ms），彻底消除英文客户端词序/空格差异！
            extra_guns: list[ItemRecord] = []
            if prefer_weapon or any(kw in q_low for kw in _FIREARM_NAME_KW):
                extra_guns = [
                    it
                    for it in self.db.all_items()
                    if "gun" in it.tags and "preset" not in it.tags
                ]

            cand_map: dict[str, tuple[ItemRecord, float]] = {}
            for it, sc in hits:
                cand_map[it.uid] = (it, float(sc))
            for g_it in extra_guns:
                s_zh = fuzz.token_set_ratio(q_low, g_it.name.lower()) if g_it.name else 0.0
                s_en = fuzz.token_set_ratio(q_low, g_it.en_name.lower()) if g_it.en_name else 0.0
                s_wr_zh = fuzz.WRatio(q_norm, normalize_text(g_it.name)) if g_it.name else 0.0
                s_wr_en = fuzz.WRatio(q_norm, normalize_text(g_it.en_name)) if g_it.en_name else 0.0
                sc_g = max(s_zh * 0.96, s_en * 0.96, s_wr_zh, s_wr_en)
                if sc_g >= 64.0:
                    prev = cand_map.get(g_it.uid)
                    if prev is None or sc_g > prev[1]:
                        cand_map[g_it.uid] = (g_it, float(sc_g))

            for it, raw_sc in cand_map.values():
                if not it.tags and it.best_price == 0:
                    continue
                adj = raw_sc
                is_gun_base = "gun" in it.tags and "preset" not in it.tags
                if prefer_weapon:
                    if is_gun_base:
                        adj += 8.0
                    elif "preset" in it.tags:
                        adj -= 10.0
                    else:
                        adj -= 16.0
                else:
                    # 单品检视窗（如防弹衣/头盔/钥匙）：优先可交易本体，严防 0₽ 活动克隆抢占同名可交易品，
                    # 但仅施加小幅平局惩罚 (-4.0)，确保纯不可售任务/活动单品（如蓝图与技术文档）仍可正确匹配并提示“不可售”
                    if "preset" in it.tags and "默认" not in it.name and "默认" not in it.short_name:
                        adj -= 8.0
                    if it.best_price == 0 and "noFlea" in it.tags:
                        adj -= 4.0
                    # 非武器标题但命中武器时仍偏好裸枪本体而非昂贵预设
                    if is_gun_base:
                        adj += 3.0

                # 口径强一致性校验（防止 Vector 9x19 与 Vector .45 混淆！）
                if title_cals:
                    it_cals = _extract_calibers(f"{it.name} {it.en_name}")
                    if it_cals:
                        if title_cals & it_cals:
                            adj += 6.0
                        else:
                            adj -= 24.0

                if adj > best_score:
                    best_score = adj
                    best_item = it

        if best_item is None:
            return None, 0.0
        # 还原到 0~100 语义置信区间
        return best_item, min(100.0, max(0.0, best_score))

    @staticmethod
    def _detect_mod_slots(
        bgr_frame: np.ndarray,
        win: DetectedInspectWindow,
        cpx: float,
    ) -> list[tuple[int, int, int, int]]:
        """在武器检视窗下半部定位全部 1×1 配件槽位（自适应多阈值连通域 + 行列网格对齐）。"""
        fh, fw = bgr_frame.shape[:2]
        y0_s = min(fh - 2, win.y + int(round(win.h * 0.56)))
        y1_s = min(fh, win.y + int(round(win.h * 0.97)))
        x0_s = max(0, win.x + 2)
        x1_s = min(fw, win.x + win.w - 2)
        if y1_s - y0_s < int(round(cpx * 0.9)) or x1_s - x0_s < int(round(cpx * 4.0)):
            return []

        roi = cv2.cvtColor(bgr_frame[y0_s:y1_s, x0_s:x1_s], cv2.COLOR_BGR2GRAY)
        min_side = int(round(cpx * 0.78))
        max_side = int(round(cpx * 1.25))

        best_slots: list[tuple[int, int, int, int]] = []
        best_rank = (-1, -1.0)

        for thr in (22, 26, 30, 34, 38, 44, 50, 56, 62, 68, 74):
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats((roi >= thr).astype(np.uint8), connectivity=4)
            cands: list[tuple[int, int, int, int]] = []
            for i in range(1, n_cc):
                sx = int(stats[i, cv2.CC_STAT_LEFT])
                sy = int(stats[i, cv2.CC_STAT_TOP])
                sw = int(stats[i, cv2.CC_STAT_WIDTH])
                sh = int(stats[i, cv2.CC_STAT_HEIGHT])
                area = int(stats[i, cv2.CC_STAT_AREA])
                if not (min_side <= sw <= max_side and min_side <= sh <= max_side):
                    continue
                ar = sw / float(max(1, sh))
                if not (0.82 <= ar <= 1.22):
                    continue
                if area < int(0.45 * sw * sh):
                    continue
                cands.append((x0_s + sx, y0_s + sy, sw, sh))

            if len(cands) < 2:
                continue

            # 行聚类校验：只保留位于整齐配件行（同 y 误差 <= 6px 且行内 >= 2 格，或与主行同列宽对齐）的方格
            cands.sort(key=lambda b: (b[1], b[0]))
            rows: list[list[tuple[int, int, int, int]]] = []
            for box in cands:
                placed = False
                for row in rows:
                    if abs(box[1] - row[0][1]) <= max(5, int(round(cpx * 0.12))):
                        row.append(box)
                        placed = True
                        break
                if not placed:
                    rows.append([box])

            valid_rows = [sorted(r, key=lambda b: b[0]) for r in rows if len(r) >= 2]
            if not valid_rows:
                continue
            # 单格孤立末行（如某把枪有 10 个槽 = 9+1）：若其 x 坐标对齐首行第一列且紧邻末行下方，一并收编！
            anchor_xs = [b[0] for b in valid_rows[0]]
            last_row_y = max(r[0][1] for r in valid_rows)
            for row in rows:
                if len(row) == 1:
                    bx, by, bw, bh = row[0]
                    dy = by - last_row_y
                    if (
                        int(round(cpx * 0.85)) <= dy <= int(round(cpx * 1.40))
                        and any(abs(bx - ax) <= max(6, int(round(cpx * 0.12))) for ax in anchor_xs)
                    ):
                        valid_rows.append(row)

            aligned = [b for r in valid_rows for b in r]
            # 规则网格插值补全：按行内已检出槽位的统一列步长 (pitch_x) 回填因深色配件内底偏暗而被连通域断开的同排缺口槽
            # （如 Bastion / Molot胶木 / SPEAR 上机匣与护木等暗色件，零硬编码，严格限定在同行已检出列范围 [0..max_col] 内）
            med_w = float(np.median([b[2] for b in aligned]))
            med_h = float(np.median([b[3] for b in aligned]))
            step_samples: list[float] = []
            for r in valid_rows:
                for k_i in range(len(r) - 1):
                    dx = r[k_i + 1][0] - r[k_i][0]
                    if 0.96 * med_w <= dx <= 1.25 * med_w:
                        step_samples.append(float(dx))
            if step_samples:
                pitch_x = float(np.median(step_samples))
                x_origin = min(b[0] for r in valid_rows for b in r)
                sw_i = int(round(med_w))
                sh_i = int(round(med_h))
                filled_rows: list[list[tuple[int, int, int, int]]] = []
                for r in valid_rows:
                    row_y = int(round(float(np.median([b[1] for b in r]))))
                    by_col: dict[int, tuple[int, int, int, int]] = {}
                    for b in r:
                        col_idx = max(0, int(round((b[0] - x_origin) / pitch_x)))
                        by_col[col_idx] = b
                    max_col = max(by_col.keys())
                    row_out: list[tuple[int, int, int, int]] = []
                    for col_idx in range(max_col + 1):
                        if col_idx in by_col:
                            row_out.append(by_col[col_idx])
                        else:
                            cx = int(round(x_origin + col_idx * pitch_x))
                            if cx >= x0_s and cx + sw_i <= x1_s and row_y >= y0_s and row_y + sh_i <= y1_s:
                                # 校验插值槽位确实存在清晰方框像素（避免在行末空白处凭空造格）
                                patch_g = roi[row_y - y0_s : row_y - y0_s + sh_i, cx - x0_s : cx - x0_s + sw_i]
                                if patch_g.size > 0 and float(np.percentile(patch_g, 92)) >= 48.0:
                                    row_out.append((cx, row_y, sw_i, sh_i))
                    filled_rows.append(row_out)
                # 同步检查紧邻末行正下方是否存在未检出但满格的末行（如 VPO-209 第 2 排第 2 列暗色枪托）
                aligned = [b for r in filled_rows for b in r]

            size_var = float(np.mean([abs(b[2] - med_w) + abs(b[3] - med_h) for b in aligned]))
            rank = (len(aligned), -size_var)
            if rank > best_rank:
                best_rank = rank
                best_slots = aligned

        best_slots.sort(key=lambda b: (round(b[1] / max(1.0, cpx * 0.5)), b[0]))
        return best_slots

    def _recognize_mod_slots(
        self,
        bgr_frame: np.ndarray,
        slot_boxes: list[tuple[int, int, int, int]],
        base_weapon: ItemRecord,
        weapon_title: str,
        weapon_calibers: set[str],
        deadline_ts: float | None = None,
        deep_index: DeepVisualIndex | None = None,
    ) -> list[InspectModEntry]:
        """兼容接口：返回识别出的武器检视窗已安装配件列表。"""
        mods, _ = self._recognize_mod_slots_with_coverage(
            bgr_frame=bgr_frame,
            slot_boxes=slot_boxes,
            base_weapon=base_weapon,
            weapon_title=weapon_title,
            weapon_calibers=weapon_calibers,
            deadline_ts=deadline_ts,
            deep_index=deep_index,
        )
        return mods

    def _recognize_mod_slots_with_coverage(
        self,
        bgr_frame: np.ndarray,
        slot_boxes: list[tuple[int, int, int, int]],
        base_weapon: ItemRecord,
        weapon_title: str,
        weapon_calibers: set[str],
        deadline_ts: float | None = None,
        deep_index: DeepVisualIndex | None = None,
    ) -> tuple[list[InspectModEntry], int]:
        """批量 OCR + 跨尺寸 DINOv2 + 口径上下文 + 弹匣容量精读，返回 (已识别配件列表, 已占用非弹药槽总数)。"""
        if not slot_boxes:
            return [], 0
        fh, fw = bgr_frame.shape[:2]
        crops: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
        for sx, sy, sw, sh in slot_boxes:
            x0, y0 = max(0, sx), max(0, sy)
            x1, y1 = min(fw, sx + sw), min(fh, sy + sh)
            if x1 - x0 < 28 or y1 - y0 < 28:
                continue
            crops.append(((x0, y0, x1 - x0, y1 - y0), bgr_frame[y0:y1, x0:x1]))
        if not crops:
            return [], 0

        # 1) 一次批量拼图 PP-OCRv5 精读全部槽位右上角文字（~50~80ms）
        ocr_queries = [(crop, 1, 1) for _, crop in crops]
        if hasattr(self.ocr, "read_short_names_batch_precise"):
            ocr_results = self.ocr.read_short_names_batch_precise(
                ocr_queries, enhanced=False, chunk_size=24
            )
        else:
            ocr_results = [self.ocr.read_short_name(crop, cols=1, rows=1) for _, crop in crops]

        # 对漏字槽位按剩余预算决定是否补跑批量 CLAHE+锐化增强拼图精读（剩余 <550ms 时跳过慢速二轮 DBNet，
        # 直接走下方 ~4ms/槽的极速对比度拉伸 rec-only，防止 25+ 槽长枪超预算被截断返回 0 配件！）
        empty_idxs = [i for i, (txt, _) in enumerate(ocr_results) if not txt.strip()]
        has_enh_budget = deadline_ts is None or (deadline_ts - time.perf_counter()) >= 0.55
        if empty_idxs and has_enh_budget and hasattr(self.ocr, "read_short_names_batch_precise"):
            enh_queries = [(crops[i][1], 1, 1) for i in empty_idxs]
            enh_res = self.ocr.read_short_names_batch_precise(
                enh_queries, enhanced=True, chunk_size=24
            )
            ocr_results = list(ocr_results)
            for pos, orig_i in enumerate(empty_idxs):
                if enh_res[pos][0].strip():
                    ocr_results[orig_i] = enh_res[pos]

        populated_indices: list[int] = []
        slot_texts: list[tuple[str, float]] = []
        for idx, ((_, crop), (txt, cf)) in enumerate(zip(crops, ocr_results, strict=True)):
            allow_slot_fb = deadline_ts is None or (deadline_ts - time.perf_counter()) >= 0.14
            if not txt and allow_slot_fb:
                t2, c2 = self.ocr.read_short_name(crop, cols=1, rows=1, allow_det_fallback=False)
                if t2 and c2 > cf:
                    txt, cf = t2, c2
            if not txt and allow_slot_fb and hasattr(self.ocr, "_run_rec_only"):
                ch, cw = crop.shape[:2]
                strip = crop[1 : max(10, int(round(ch * 0.29))), 2 : max(12, cw - 1)]
                if strip.size > 0:
                    g_st = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
                    if float(np.percentile(g_st, 98) - np.percentile(g_st, 20)) >= 22.0:
                        st_norm = cv2.normalize(strip, None, 0, 255, cv2.NORM_MINMAX)
                        sh_s, sw_s = st_norm.shape[:2]
                        nw = max(48, int(round(sw_s * (40.0 / max(1, sh_s)))))
                        up_s = cv2.resize(st_norm, (nw, 40), interpolation=cv2.INTER_CUBIC)
                        t3, c3 = self.ocr._run_rec_only(up_s)
                        if t3.strip() and c3 >= 0.58:
                            txt, cf = t3.strip(), float(c3)
            cleaned = txt.strip()
            slot_texts.append((cleaned, float(cf)))
            if self._is_candidate_populated_slot(cleaned, crop):
                populated_indices.append(idx)

        if not populated_indices:
            return [], 0

        # 2) 一次批量 DINOv2 跨尺寸视觉向量提取（~35~55ms，无视仓库占格 1×1/2×1/1×2/3×1 差异！）
        eff_deep = deep_index if deep_index is not None else self.deep_index
        q_vecs: dict[int, np.ndarray] = {}
        if (
            eff_deep is not None
            and eff_deep.enabled
            and (deadline_ts is None or (deadline_ts - time.perf_counter()) >= 0.08)
        ):
            pop_crops = [crops[i][1] for i in populated_indices]
            emb_mat = eff_deep.embed_bgr_crops(pop_crops, batch_size=32)
            for pos, orig_idx in enumerate(populated_indices):
                q_vecs[orig_idx] = emb_mat[pos]

        mod_uids_all = self.db.mod_candidate_uids()
        if not mod_uids_all:
            return [], len(populated_indices)

        # Step 4B-4：由 inspect_graph 统一解析该武器的合法配件闭包与原厂 defaultPreset 先验集合
        mod_uids, mod_items_all, default_mod_set = resolve_weapon_mod_scope(
            db=self.db,
            weapon_item=base_weapon,
            all_mod_uids=mod_uids_all,
        )
        weapon_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9\u4e00-\u9fff]+", f"{weapon_title} {base_weapon.name} {base_weapon.short_name}".lower())
            if len(tok) >= 2
        }

        recognized: list[InspectModEntry] = []
        chamber_ammo_count = 0
        # 单槽匹配仅需 ~1~2ms：已付出 OCR + DINOv2 成本后给予 150ms 宽限，绝不临门一脚把整枪配件清零
        match_deadline_ts = (deadline_ts + 0.15) if deadline_ts is not None else None
        for idx in populated_indices:
            if match_deadline_ts is not None and time.perf_counter() >= match_deadline_ts:
                break
            (sx, sy, sw, sh), crop = crops[idx]
            ocr_txt, ocr_cf = slot_texts[idx]
            q_vec = q_vecs.get(idx)
            entry, is_ammo_slot = self._match_single_mod_slot_ex(
                sx=sx,
                sy=sy,
                sw=sw,
                sh=sh,
                crop=crop,
                ocr_text=ocr_txt,
                ocr_conf=ocr_cf,
                q_vec=q_vec,
                mod_uids=mod_uids,
                mod_items_all=mod_items_all,
                default_mod_set=default_mod_set,
                weapon_calibers=weapon_calibers,
                weapon_tokens=weapon_tokens,
                deep_index=eff_deep,
            )
            if is_ammo_slot:
                chamber_ammo_count += 1
            elif entry is not None:
                recognized.append(entry)
        populated_mod_slots = max(0, len(populated_indices) - chamber_ammo_count)
        return recognized, populated_mod_slots

    @staticmethod
    def _is_candidate_populated_slot(ocr_text: str, crop: np.ndarray) -> bool:
        """过滤空槽占位文字（基座/准星/瞄准镜/战术配件/枪膛等）及未检视 '?' 槽。"""
        if not ocr_text:
            return False
        stripped = ocr_text.strip()
        if not stripped or set(stripped) <= {"?", "？", ".", "-", "_", "/"}:
            return False
        norm = normalize_text(stripped)
        if not norm or norm in _EMPTY_SLOT_LABELS:
            return False
        # 过滤部分被轻微截断的中文空槽占位词（如 "战术配"、"手枪式握"、"下挂榴"）
        if any(lbl.startswith(norm) and len(norm) >= 2 for lbl in _EMPTY_SLOT_LABELS if any("\u4e00" <= c <= "\u9fff" for c in lbl)):
            # 若该前缀同时是真实配件精确简称则保留（目前无真实配件叫 "战术配"/"前握"/"下挂榴"）
            if norm in {"战术配", "手枪式", "下挂榴", "枪口装", "辅助配"}:
                return False
        # 校验槽位内部并非纯黑空洞
        ch, cw = crop.shape[:2]
        inner = cv2.cvtColor(crop[int(ch * 0.22) : int(ch * 0.88), int(cw * 0.12) : int(cw * 0.88)], cv2.COLOR_BGR2GRAY)
        if inner.size == 0 or float(np.percentile(inner, 95)) < 48.0:
            return False
        return True

    @staticmethod
    def _expand_mod_ocr_queries(ocr_text: str) -> list[str]:
        """通用双语单位/后缀规范化扩展（委派给 inspect_graph.expand_mod_ocr_queries）。"""
        return expand_mod_ocr_queries(ocr_text)

    def _match_single_mod_slot(
        self,
        sx: int,
        sy: int,
        sw: int,
        sh: int,
        crop: np.ndarray,
        ocr_text: str,
        ocr_conf: float,
        q_vec: np.ndarray | None,
        mod_uids: tuple[str, ...],
        mod_items_all: list[ItemRecord],
        weapon_calibers: set[str],
        weapon_tokens: set[str],
        deep_index: DeepVisualIndex | None = None,
        default_mod_set: frozenset[str] = frozenset(),
    ) -> InspectModEntry | None:
        entry, _ = self._match_single_mod_slot_ex(
            sx=sx,
            sy=sy,
            sw=sw,
            sh=sh,
            crop=crop,
            ocr_text=ocr_text,
            ocr_conf=ocr_conf,
            q_vec=q_vec,
            mod_uids=mod_uids,
            mod_items_all=mod_items_all,
            weapon_calibers=weapon_calibers,
            weapon_tokens=weapon_tokens,
            deep_index=deep_index,
            default_mod_set=default_mod_set,
        )
        return entry

    def _match_single_mod_slot_ex(
        self,
        sx: int,
        sy: int,
        sw: int,
        sh: int,
        crop: np.ndarray,
        ocr_text: str,
        ocr_conf: float,
        q_vec: np.ndarray | None,
        mod_uids: tuple[str, ...],
        mod_items_all: list[ItemRecord],
        weapon_calibers: set[str],
        weapon_tokens: set[str],
        deep_index: DeepVisualIndex | None = None,
        default_mod_set: frozenset[str] = frozenset(),
    ) -> tuple[InspectModEntry | None, bool]:
        shortlist, _top_sc_so_far = recall_mod_candidates(
            db=self.db,
            ocr_text=ocr_text,
            mod_uids=mod_uids,
            mod_items_all=mod_items_all,
            weapon_tokens=weapon_tokens,
            has_q_vec=(q_vec is not None),
            default_mod_set=default_mod_set,
        )
        if not shortlist:
            return None, False

        # 取文本前列 + 平台/原厂候选计算跨尺寸 DINOv2 视觉相似度（0.01ms/条）
        eff_deep = deep_index if deep_index is not None else self.deep_index
        shortlist_uids = [it.uid for it, _ in shortlist]
        vis_map = (
            eff_deep.score_any_uids_from_vec(q_vec, shortlist_uids)
            if (eff_deep is not None and eff_deep.enabled and q_vec is not None)
            else {}
        )

        # 弹匣容量精读：仅当高分候选中存在多个不同容量的同名弹匣（如 L7AWM 20发 vs 25发）时读取右下角 "/20"
        mag_cands = [it for it, sc in shortlist[:8] if sc >= 82.0 and ("弹匣" in it.name or "弹鼓" in it.name or "mag" in it.en_name.lower())]
        mag_cap = 0
        if len(mag_cands) >= 2:
            caps_present = set()
            for mc in mag_cands:
                m_c = MAG_CAP_RE.search(f"{mc.name} {mc.en_name}")
                if m_c:
                    caps_present.add(int(m_c.group(1)))
            if len(caps_present) >= 2:
                mag_cap = self.ocr.read_mag_capacity(crop)

        exact_short_count = sum(
            1
            for _it, sc in shortlist
            if sc >= 98.0 and (_it.best_price > 0 or "ammo" in _it.tags)
        )
        scored: list[tuple[float, float, float, ItemRecord]] = []
        for it, text_sc in shortlist:
            if it.best_price <= 0 and "ammo" not in it.tags:
                continue
            v_sc = vis_map.get(it.uid, 0.0)
            t_norm = (text_sc / 100.0) * max(0.72, min(1.0, ocr_conf))

            # 文本 + DINOv2 跨尺寸融合：精确简称允许低一点的信箱视觉分；无 DINOv2 时优雅降级为纯文本+口径匹配；
            # 当多个合法配件共享完全相同的简称时（exact_short_count >= 2），放开原始视觉分由 DINOv2 决胜避免撞车！
            has_deep_vis = bool(vis_map)
            if not has_deep_vis:
                if text_sc < 82.0:
                    continue
                fused = 0.85 * t_norm
            elif text_sc >= 96.0:
                if exact_short_count >= 2:
                    fused = 0.48 * t_norm + 0.52 * v_sc
                else:
                    fused = 0.62 * t_norm + 0.38 * max(v_sc, 0.40)
            elif text_sc >= 82.0:
                fused = 0.50 * t_norm + 0.50 * v_sc
            else:
                # 弱文本/旧译名匹配（含原厂默认件兜底召回）必须由高 DINOv2 视觉分主导证实
                if v_sc < 0.54:
                    continue
                fused = 0.30 * t_norm + 0.70 * v_sc

            # 尺寸数字、口径约束、平台词、原厂 defaultPreset 先验与弹匣容量统一由 inspect_graph 计算
            fused += compute_mod_graph_bonus(
                item=it,
                ocr_text=ocr_text,
                weapon_calibers=weapon_calibers,
                weapon_tokens=weapon_tokens,
                default_mod_set=default_mod_set,
                exact_short_count=exact_short_count,
                mag_cap=mag_cap,
            )

            scored.append((fused, v_sc, text_sc, it))

        if not scored:
            return None, False

        scored.sort(key=lambda x: (round(x[0], 4), round(x[1], 4), round(x[2], 2)), reverse=True)
        best_fused, best_v, best_t, best_it = scored[0]

        # 膛内单发子弹（如 FMJ / M855A1 / BP）：识别并安静跳过，既不计入配件也不误匹配为消焰器/护木
        if "ammo" in best_it.tags:
            return None, True

        # 最低准入门槛：严格遵循配置 low_confidence_floor，绝不输出低置信瞎猜配件
        if best_fused < self.low_confidence_floor:
            return None, False
        if best_t < 82.0 and best_v < 0.56:
            return None, False

        return (
            InspectModEntry(
                x=sx,
                y=sy,
                w=sw,
                h=sh,
                item=best_it,
                price=int(best_it.best_price),
                confidence=min(0.99, float(best_fused)),
                ocr_text=ocr_text,
            ),
            False,
        )
