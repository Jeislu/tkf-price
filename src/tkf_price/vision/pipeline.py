"""方案 C 混合视觉识别管线：全盘自动贴标 + 同外观简称 OCR 消歧 + 悬停 Tooltip 精查兜底。"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz

from tkf_price.config import AppConfig
from tkf_price.data.deep_embedder import DeepVisualIndex
from tkf_price.data.icon_index import (
    VISIBLE_MIN_MARGIN,
    VISIBLE_MIN_SCORE,
    IconIndex,
    VisualCandidate,
    extract_fg_color_stats,
)
from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.data.pricing import build_overlay_tag, compute_region_summaries
from tkf_price.models import (
    GridCellBox,
    InspectWindowSummary,
    ItemRecord,
    OverlayTag,
    RecognitionResult,
    RegionValueSummary,
)
from tkf_price.vision.ctc_scorer import CtcScoreResult, HybridCtcScorer
from tkf_price.vision.frame_cache import CellFrameCache, LiveOcrCache
from tkf_price.vision.fusion_matcher import FusionMatcher
from tkf_price.vision.grid_detector import (
    GridDetectionOutput,
    GridDetector,
    compute_ui_horizontal_bounds,
)
from tkf_price.vision.lab_reranker import AlignedLabReranker, LabResidualScore
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.precision_guards import (
    GENERIC_CATEGORY_TAGS,
    MAJOR_GEAR_TAGS,
    NON_SPECIFIC_SINGLE_CJK,
    is_armband_slot_header,
    is_dogtag_1x1_player_id_guard,
    is_dogtag_2x1_slot_ocr,
    is_dogtag_item,
    is_pure_visual_high_value_blocked,
    is_top_edge_short_english_clipped,
    key_number_evidence,
    normalize_legacy_shortname,
    partial_key_prefix,
)
from tkf_price.vision.rtmdet_detector import (
    RTMDET_MODEL_FILENAME,
    RtmDetDetectionResult,
    RtmDetGridDetector,
    match_shortnames_to_cells,
)
from tkf_price.vision.scroll_edges import visible_edges
from tkf_price.vision.state_detector import InventoryStateDetector
from tkf_price.vision.weapon_inspector import WeaponInspector
from tkf_price.vision.yolo_detector import (
    YOLO_MODEL_FILENAME,
    YoloDetectionResult,
    YoloGridDetector,
)

logger = logging.getLogger(__name__)
_CONFUSABLE_TRANS = str.maketrans({"0": "o", "1": "l", "i": "l", "5": "s", "8": "b", "2": "z"})
_PROTECTED_REJECT_MODES: tuple[str, ...] = (
    "slot_blocked",
    "ambiguous_twin",
    "ctc_ambiguous",
    "price_ambiguous",
    "ambiguous_clipped",
)

# 塔科夫官方 9 种 backgroundColor 实机校准 CIE Lab 原型 (L, a, b)（仅作融合层轻微软特征与白平衡参照，绝不硬过滤）
_BG_COLOR_LAB_PROTOTYPES: dict[str, tuple[float, float, float]] = {
    "default": (42.0, 127.0, 127.0),
    "grey": (26.0, 126.5, 126.0),
    "black": (16.0, 127.5, 127.5),
    "blue": (32.0, 125.0, 121.5),
    "violet": (27.5, 137.0, 120.0),
    "green": (33.0, 119.5, 134.0),
    "yellow": (45.5, 124.0, 139.0),
    "orange": (27.0, 131.5, 134.5),
    "red": (32.0, 141.5, 132.5),
}


@dataclass
class FrameOutput:
    inventory_open: bool
    cell_px: float
    tags: list[OverlayTag]
    results: list[RecognitionResult]
    elapsed_ms: float
    inspect_summaries: list[InspectWindowSummary] = field(default_factory=list)
    region_summaries: list[RegionValueSummary] = field(default_factory=list)
    stage_ms: dict[str, float] = field(default_factory=dict)
    circuit_breakers: dict[str, int] = field(default_factory=dict)
    source_frame_id: int = 0
    grid_regions: list[tuple[int, int, int, int, int, int]] = field(default_factory=list)


def _large_price_gap(left: ItemRecord, right: ItemRecord) -> bool:
    low, high = sorted((left.best_price, right.best_price))
    return 0 < low and high >= 5 * low


class HybridVisionPipeline:
    """编排状态检测 -> 自适应网格分割 -> 差分缓存 -> 双路融合识别 -> 悬停精查。"""

    def __init__(
        self,
        cfg: AppConfig,
        db: PriceDatabase,
        icon_index: IconIndex,
        ocr: OcrEngine | None = None,
        skip_state_gate: bool = False,
        deep_index: DeepVisualIndex | None = None,
        yolo_detector: YoloGridDetector | None = None,
        rtmdet_detector: RtmDetGridDetector | None = None,
        enable_ctc: bool = True,
        enable_lab_reranker: bool = True,
    ) -> None:
        self._cfg = cfg
        self.db = db
        self.icon_index = icon_index
        self.deep_index = deep_index
        self.skip_state_gate = skip_state_gate
        self.enable_ctc = bool(enable_ctc)
        self.enable_lab_reranker = bool(enable_lab_reranker)

        self.state_detector = InventoryStateDetector()
        self.grid_detector = GridDetector(
            resolution_preset=cfg.game.resolution,
            cell_px_override=cfg.game.cell_px_override,
        )
        # CWD 无关的数据目录定位：若进程并非从仓库根目录启动，自动从已加载的 db.db_path.parent 回退寻找 models/icons
        resolved_data_dir = cfg.data.resolved_data_dir()
        db_file = getattr(db, "db_path", None)
        if isinstance(db_file, Path):
            if (not (resolved_data_dir / "icons").exists()) and (db_file.parent / "icons").exists():
                resolved_data_dir = db_file.parent
            elif (not resolved_data_dir.exists()) and db_file.parent.exists():
                resolved_data_dir = db_file.parent

        self.ocr = ocr if ocr is not None else OcrEngine(enabled=True, models_dir=resolved_data_dir / "models")

        # Step 4B-5：优先加载纯 Apache-2.0 四类 RTMDet-tiny 检测器（结构性退役热路径重型网格 + 直喂 shortname_text rec-only）
        if rtmdet_detector is not None:
            self.rtmdet_detector: RtmDetGridDetector | None = rtmdet_detector
        else:
            rtmdet_model_path = resolved_data_dir / "models" / RTMDET_MODEL_FILENAME
            cand_rtmdet = RtmDetGridDetector(rtmdet_model_path)
            self.rtmdet_detector = cand_rtmdet if cand_rtmdet.available else None
        if yolo_detector is not None:
            self.yolo_detector: YoloGridDetector | None = yolo_detector
        elif self.rtmdet_detector is None:
            yolo_model_path = resolved_data_dir / "models" / YOLO_MODEL_FILENAME
            cand_yolo = YoloGridDetector(yolo_model_path)
            self.yolo_detector = cand_yolo if cand_yolo.available else None
        else:
            self.yolo_detector = None
        self._last_yolo_out: YoloDetectionResult | None = None
        self._last_rtmdet_out: RtmDetDetectionResult | None = None
        self._last_sn_box_map: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {}
        self._active_sn_box_map: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {}
        self.weapon_inspector = WeaponInspector(
            db=self.db,
            ocr=self.ocr,
            deep_index=self.deep_index,
            fused_confidence=cfg.vision.fused_confidence,
            vision_cfg=cfg.vision,
        )
        self.cache = CellFrameCache(
            stable_frames_required=cfg.vision.stable_frames_required,
        )

        # 悬停驻留追踪状态 + 全帧极速静态短路缓存
        self._last_cursor: tuple[int, int] | None = None
        self._hover_since_ts: float = 0.0
        self._hover_scanned_key: tuple[int, int, int, int] | None = None
        self._last_frame_thumb: np.ndarray | None = None
        self._last_grid_out: GridDetectionOutput | None = None
        self._last_output: FrameOutput | None = None
        self._has_pending_work: bool = False
        self._icons_dir = resolved_data_dir / "icons"
        self.lab_reranker = AlignedLabReranker(icons_dir=self._icons_dir)
        self.fusion_matcher = FusionMatcher(
            db=self.db,
            vision_cfg=cfg.vision,
            tier_cfg=cfg.display.tiers,
        )
        self._ctc_lock = threading.Lock()
        self._ctc_scorer: HybridCtcScorer | None = None
        self._ctc_init_attempted: bool = False
        self._ctc_db_token: object | None = None
        self._ctc_ocr_owner: object | None = None
        self._ctc_ocr_engine: object | None = None
        self._ctc_vocab: tuple[str, ...] | None = None
        self._last_cell_rec_probs: np.ndarray | None = None
        self._last_cell_used_direct_sn: bool = False
        self._allow_sync_deep_embed: bool = True
        self._active_direct_sn_ocr_cache: dict[
            tuple[int, int, int, int], tuple[str, float, np.ndarray | None]
        ] = {}
        self._same_sn_dim_count_cache: dict[tuple[str, int, int], int] = {}
        self._same_sn_dim_db_token: object | None = None
        self._cache_pricing_token: object = getattr(db, "pricing_token", getattr(db, "_snap", db))
        self._active_ctc_ms: float = 0.0
        self._active_ctc_scores: dict[
            tuple[int, int, int, tuple[str, ...], str, str],
            tuple[np.ndarray, HybridCtcScorer, CtcScoreResult | None],
        ] | None = None
        self._active_lab_ms: float = 0.0
        self._active_budget_deadline_ts: float = 0.0
        self._icon_fg_cache: dict[tuple[str, bool], tuple[float, float, float, float, float, float] | None] = {}
        self._active_frame_h: int = 1080
        self._active_frame: np.ndarray | None = None
        self._active_cell_px: float = 0.0
        self._active_grid_regions: list[tuple[int, int, int, int, int, int]] = []
        self._active_frame_wb_lab: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._active_slot_hdr_cache: dict[tuple[int, int, int], str] = {}
        self._active_stack_cache: dict[tuple[int, int, int, int], int] = {}
        self._active_crop_fg_cache: dict[tuple[int, int, int, int], tuple[float, float, float, float, float, float] | None] = {}
        self._active_crop_bg_cache: dict[tuple[int, int, int, int], tuple[float, float, float] | None] = {}

    def _is_strong_sprite_twin_skip_deep(
        self,
        cell: GridCellBox,
        pixel_cands: list[VisualCandidate],
    ) -> bool:
        """Tier S-2：判断 1×1 格是否已由像素索引强锁定到同模钥匙/弹药孪生家族（跳过无效 DINOv2，预算全留给 OCR）。"""
        if cell.cols != 1 or cell.rows != 1 or not pixel_cands:
            return False
        t1 = pixel_cands[0]
        if not t1.has_visual_twin or t1.score < 0.78:
            return False
        if len(t1.twin_uids) < 2:
            return False
        it = self.db.get(t1.uid)
        if it is None:
            return False
        # 仅针对像素图标完全一致、只能靠右上角简称区分的钥匙/门卡/弹药家族，不跳过同模异色装备/配件/手雷！
        return any(t in {"keys", "key", "ammo"} for t in it.tags)

    @property
    def cfg(self) -> AppConfig:
        return self._cfg

    @cfg.setter
    def cfg(self, new_cfg: AppConfig) -> None:
        """热重载配置时原子同步所有子模块阈值与档位引用，杜绝配置脑裂。"""
        self._cfg = new_cfg
        if hasattr(self, "fusion_matcher"):
            self.fusion_matcher.vision_cfg = new_cfg.vision
            self.fusion_matcher.tier_cfg = new_cfg.display.tiers
        if hasattr(self, "weapon_inspector"):
            self.weapon_inspector.vision_cfg = new_cfg.vision
            self.weapon_inspector.fused_confidence = new_cfg.vision.fused_confidence

    def _count_same_shortname_in_dim(self, short_name: str, cols: int, rows: int) -> int:
        """O(1) 统计同尺寸桶内共享相同标准化简称的在库有价物品数（委派给 PriceDatabase 预构建索引）。"""
        if hasattr(self.db, "count_same_shortname_in_dim"):
            return self.db.count_same_shortname_in_dim(short_name, cols, rows)
        norm_sn = normalize_text(short_name)
        if not norm_sn:
            return 1
        token = getattr(self.db, "recognition_token", getattr(self.db, "_snap", self.db))
        if token is not self._same_sn_dim_db_token:
            self._same_sn_dim_count_cache.clear()
            self._same_sn_dim_db_token = token
        key = (norm_sn, int(cols), int(rows))
        cached = self._same_sn_dim_count_cache.get(key)
        if cached is not None:
            return cached
        cand_uids = self.db.dim_candidate_uids(cols, rows)
        cnt = 0
        for uid in cand_uids:
            it = self.db.get(uid)
            if it is None or it.best_price <= 0:
                continue
            if normalize_text(it.short_name) == norm_sn or normalize_text(it.en_short_name) == norm_sn:
                cnt += 1
        self._same_sn_dim_count_cache[key] = cnt
        return cnt

    def _current_pricing_token(self) -> object | None:
        db = getattr(self, "db", None)
        return getattr(db, "pricing_token", getattr(db, "_snap", db))

    def _visible_key_label(self, item: ItemRecord) -> tuple[str, str]:
        short = item.short_name
        if self.cfg.game.lang.lower() == "en":
            short = item.en_short_name or short
        return normalize_text(short), (item.background_color or "default").strip().lower()

    def _guard_key_price_ambiguity(
        self,
        rec: RecognitionResult,
        icon_index: IconIndex | None = None,
    ) -> RecognitionResult:
        """同图同简称的钥匙有多种报价时，需用明确的完整名称消歧。"""
        item = rec.item
        if item is None or not any(tag in ("keys", "key") for tag in item.tags):
            return rec
        item = self.db.get(item.uid) or item
        if item.best_price <= 0:
            return rec
        label = self._visible_key_label(item)
        if not label[0]:
            return rec
        index = icon_index if icon_index is not None else self.icon_index
        identical_uids = index.get_identical_icon_uids(item.uid, item.width, item.height)
        plausible = [item]
        for uid in identical_uids:
            if uid == item.uid:
                continue
            other = self.db.get(uid)
            if (
                other is not None
                and other.best_price > 0
                and any(tag in ("keys", "key") for tag in other.tags)
                and self._visible_key_label(other) == label
            ):
                plausible.append(other)
        if len(plausible) < 2 or self.fusion_matcher.is_price_consistent_set(plausible):
            return rec
        if rec.matched_via in ("hover_ocr", "inspect_item") and rec.ocr_text:
            # 模糊分数相同或缺失房号时，不能按数据库的候选顺序选价。
            text = normalize_text(rec.ocr_text)
            exact = [
                candidate for candidate in plausible
                if text and text in (normalize_text(candidate.name), normalize_text(candidate.en_name))
            ]
            if exact and exact[0].uid == item.uid and (
                len(exact) == 1 or self.fusion_matcher.is_price_consistent_set(exact)
            ):
                return rec
        return replace(
            rec,
            item=None,
            confidence=0.0,
            is_low_confidence=True,
            matched_via="ambiguous_twin",
            override_price=0,
            detail_text="",
        )

    def key_price_update_affects(self, rec: RecognitionResult, updated_uid: str) -> bool:
        """报价回调是否涉及当前简称格的同图钥匙；不修改识别结果或视觉线程状态。"""
        item = rec.item
        if item is None or not any(tag in ("keys", "key") for tag in item.tags):
            return False
        other = self.db.get(updated_uid)
        if other is None or not any(tag in ("keys", "key") for tag in other.tags):
            return False
        label = self._visible_key_label(item)
        if not label[0] or self._visible_key_label(other) != label:
            return False
        return updated_uid in self.icon_index.get_identical_icon_uids(item.uid, item.width, item.height)

    def _refresh_price_dependent_caches(self) -> object | None:
        """真实改价可能影响任意分支的价格拒识；同金额报价保持复用，历史对象保持冻结。"""
        token = self._current_pricing_token()
        if token is None:
            return None
        if self._cache_pricing_token is not token:
            # 改价使识别和拒识结论失效，但没有改变画面。保留指纹，下一帧仍需逐格核对。
            self.cache.clear(keep_stability=True)
            self._last_frame_thumb = None
            self._last_grid_out = None
            self._last_output = None
            self._last_sn_box_map = {}
            self._has_pending_work = False
            self._hover_scanned_key = None
        self._cache_pricing_token = token
        return token

    def _clear_active_frame_state(self) -> None:
        """清理全部单帧临时缓存，杜绝跨帧坐标串味与内存滞留。"""
        self._active_ctc_scores = None
        self._active_frame = None
        self._active_cell_px = 0.0
        self._active_grid_regions = []
        self._active_frame_wb_lab = (0.0, 0.0, 0.0)
        self._active_slot_hdr_cache = {}
        self._active_stack_cache = {}
        self._active_crop_fg_cache = {}
        self._active_crop_bg_cache = {}
        self._active_sn_box_map = {}
        self._active_direct_sn_ocr_cache = {}
        self._last_cell_rec_probs = None
        self._last_cell_used_direct_sn = False
        self._allow_sync_deep_embed = True
        self._active_budget_deadline_ts = 0.0

    def reset(self) -> None:
        self.state_detector.reset()
        self.cache.clear()
        self._last_cursor = None
        self._hover_since_ts = 0.0
        self._hover_scanned_key = None
        self._last_frame_thumb = None
        self._last_grid_out = None
        self._last_output = None
        self._last_yolo_out = None
        self._last_rtmdet_out = None
        self._last_sn_box_map = {}
        self._has_pending_work = False
        with self._ctc_lock:
            self._ctc_scorer = None
            self._ctc_init_attempted = False
            self._ctc_db_token = None
            self._ctc_ocr_owner = None
            self._ctc_ocr_engine = None
            self._ctc_vocab = None
        self._clear_active_frame_state()
        self.lab_reranker.clear_cache()
        self._icon_fg_cache.clear()

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        cursor_pos: tuple[int, int] | None = None,
        force_hover_scan: bool = False,
        now_ts: float | None = None,
    ) -> FrameOutput:
        """处理单帧游戏画面，返回所有应渲染的极简价签。"""
        try:
            with getattr(getattr(self, "db", None), "read_snapshot", nullcontext)():
                self._refresh_price_dependent_caches()
                return self._process_frame_impl(
                    bgr_frame=bgr_frame,
                    cursor_pos=cursor_pos,
                    force_hover_scan=force_hover_scan,
                    now_ts=now_ts,
                )
        finally:
            self._clear_active_frame_state()

    def _process_frame_impl(
        self,
        bgr_frame: np.ndarray,
        cursor_pos: tuple[int, int] | None = None,
        force_hover_scan: bool = False,
        now_ts: float | None = None,
    ) -> FrameOutput:
        t0 = time.perf_counter()
        now = now_ts if now_ts is not None else time.monotonic()

        # 极速静态帧判定（<1.5ms）：按网格面板区域计算 40×24 分块像素差，并屏蔽鼠标指针邻域与非网格区（如左侧 3D 人物呼吸动画），
        # 同时检测全局大幅变化（如打开新容器弹窗、按 Tab 切回 3D 战局）及可堆叠格右下角数字变动：
        # 1) 所有物品格静态且无待补齐任务 -> 直接 1.2ms 锁定复用，零闪烁、零重识别！
        # 2) 物品格静态但有渐进 OCR 待补齐 -> 复用 _last_grid_out 跳过网格重检，仅补跑预算内 OCR！
        thumb = cv2.resize(bgr_frame, (160, 96), interpolation=cv2.INTER_AREA).astype(np.int16)
        pixels_static = False
        global_changed_ratio = 1.0
        if (
            self._last_frame_thumb is not None
            and self._last_frame_thumb.shape == thumb.shape
            and self._last_output is not None
            and self._last_output.inventory_open
        ):
            abs_diff = np.abs(thumb - self._last_frame_thumb).astype(np.float32)
            block_diff = cv2.resize(abs_diff, (40, 24), interpolation=cv2.INTER_AREA)
            # 屏蔽当前与上一帧鼠标指针周围的小区域（避免玩家仅移动光标就触发整屏重检！）
            fh_s, fw_s = bgr_frame.shape[:2]
            for cpos in (cursor_pos, self._last_cursor):
                if cpos is not None and fw_s > 0 and fh_s > 0:
                    bx = int(round(cpos[0] * 40.0 / fw_s))
                    by = int(round(cpos[1] * 24.0 / fh_s))
                    block_diff[max(0, by - 1) : min(24, by + 2), max(0, bx - 1) : min(40, bx + 2)] = 0.0

            grid_changed = False
            global_changed_ratio = float(np.mean(block_diff > 4.0))
            if global_changed_ratio > 0.05:
                grid_changed = True
            elif self._last_grid_out is not None and self._last_grid_out.regions:
                # 仅在已检出的网格面板范围内检查精细块差，避免左侧 3D 角色待机动画/背景雨滴误触发重检
                reg_mask = np.zeros((24, 40), dtype=bool)
                for reg in self._last_grid_out.regions:
                    rx0 = max(0, int(reg.x * 40 / max(1, fw_s)))
                    ry0 = max(0, int(reg.y * 24 / max(1, fh_s)))
                    rx1 = min(40, int((reg.x + reg.w) * 40 / max(1, fw_s)) + 1)
                    ry1 = min(24, int((reg.y + reg.h) * 24 / max(1, fh_s)) + 1)
                    reg_mask[ry0:ry1, rx0:rx1] = True
                max_reg_diff = float(np.max(block_diff[reg_mask])) if np.any(reg_mask) else float(np.max(block_diff))
                if max_reg_diff >= 2.2:
                    grid_changed = True
            else:
                if float(np.max(block_diff)) >= 2.0:
                    grid_changed = True

            if not grid_changed and not self.cache.any_stack_corner_changed(bgr_frame):
                pixels_static = True

        # 当状态门控正在累计关闭计数（_negative_streak > 0，如切到静态跳蚤/战斗黑屏）时，
        # 绝不能因画面静止跳过 state_detector.update()，否则会永久停留在打开态！
        pending_close = (not self.skip_state_gate) and (self.state_detector._negative_streak > 0)
        is_static_frame = (
            pixels_static
            and not pending_close
            and not self._has_pending_work
            and not force_hover_scan
        )

        if is_static_frame and self._last_output is not None:
            reused_results = [
                self._guard_key_price_ambiguity(
                    replace(
                        r,
                        matched_via=(
                            r.matched_via
                            if r.is_low_confidence or r.matched_via == "hover_ocr" or r.matched_via.startswith("inspect_")
                            else "cache"
                        ),
                    ),
                )
                for r in self._last_output.results
            ]
            if cursor_pos is not None:
                self._maybe_refine_on_hover(
                    bgr_frame=bgr_frame,
                    results=reused_results,
                    cursor_pos=cursor_pos,
                    cell_px=self._last_output.cell_px,
                    force=False,
                    now=now,
                )
            tags = [
                t
                for rec in reused_results
                if (t := build_overlay_tag(rec, self.cfg.display)) is not None
            ]
            out = FrameOutput(
                inventory_open=True,
                cell_px=self._last_output.cell_px,
                tags=tags,
                results=reused_results,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                inspect_summaries=list(self._last_output.inspect_summaries),
                region_summaries=(
                    compute_region_summaries(tags, self._last_output.grid_regions, self.cfg.display)
                    if self._last_output.grid_regions
                    else list(self._last_output.region_summaries)
                ),
                source_frame_id=self._last_output.source_frame_id,
                grid_regions=list(self._last_output.grid_regions),
            )
            self._last_output = out
            return out

        if not self.skip_state_gate and (not pixels_static or pending_close):
            was_open = self.state_detector.is_active
            is_open = self.state_detector.update(bgr_frame)
            if (not is_open) and was_open and self.ocr.enabled and hasattr(self.ocr, "is_active_gear_screen"):
                if self.ocr.is_active_gear_screen(bgr_frame):
                    self.state_detector._active = True
                    self.state_detector._negative_streak = 0
                    is_open = True
            if is_open and (not was_open or global_changed_ratio > 0.25) and self.ocr.enabled:
                # 打开跳变或全屏大切换（如仓库 -> 商人交易界面）执行 ~8ms 顶栏单行检查，彻底拦截误触发
                neg_ui = self.ocr.detect_negative_ui_screen(bgr_frame)
                if neg_ui is not None:
                    self.state_detector.reset()
                    is_open = False
            if not is_open:
                self.cache.clear()
                self._last_frame_thumb = None
                self._last_grid_out = None
                self._last_output = None
                self._last_sn_box_map = {}
                self._last_rtmdet_out = None
                self._has_pending_work = False
                return FrameOutput(
                    inventory_open=False,
                    cell_px=0.0,
                    tags=[],
                    results=[],
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )

        fh, fw = bgr_frame.shape[:2]
        if pixels_static and self._last_grid_out is not None:
            grid_out = self._last_grid_out
            self._active_sn_box_map = dict(self._last_sn_box_map)
        else:
            self._active_sn_box_map = {}
            rtm_det = self.rtmdet_detector
            yolo_det = self.yolo_detector
            if (
                rtm_det is not None
                and rtm_det.available
                and fh >= 640
                and fw >= 1000
            ):
                rtm_out = rtm_det.detect(bgr_frame)
                self._last_rtmdet_out = rtm_out
                grid_out = self.grid_detector.snap_from_detector(bgr_frame, rtm_out)
                if not grid_out.items and not rtm_out.inspects:
                    grid_out = self.grid_detector.detect(bgr_frame)
                else:
                    sn_matched = match_shortnames_to_cells(grid_out.items, rtm_out.shortnames)
                    self._active_sn_box_map = {
                        k: (sb.x, sb.y, sb.w, sb.h) for k, sb in sn_matched.items()
                    }
            else:
                grid_out = self.grid_detector.detect(bgr_frame)
                if (
                    yolo_det is not None
                    and yolo_det.available
                    and fh >= 640
                    and fw >= 1000
                ):
                    yolo_out_live = yolo_det.detect(bgr_frame)
                    self._last_yolo_out = yolo_out_live
                    grid_out = self.grid_detector.fuse_with_yolo(bgr_frame, grid_out, yolo_out_live)
            self._last_grid_out = grid_out
            self._last_sn_box_map = dict(self._active_sn_box_map)
        self.cache.begin_frame()
        results: list[RecognitionResult | None] = []
        pending_visual: list[tuple[int, GridCellBox, np.ndarray]] = []
        pending_ocr_only: list[tuple[int, GridCellBox, np.ndarray, list[VisualCandidate]]] = []
        has_pending_work = False
        self._active_frame_h = fh
        self._active_frame = bgr_frame
        self._active_cell_px = float(grid_out.cell_px)
        self._active_grid_regions = [
            (r.x, r.y, r.w, r.h, r.cols, r.rows) for r in grid_out.regions
        ]
        self._active_frame_wb_lab = self._estimate_frame_bg_wb(bgr_frame, grid_out.items)
        self._active_slot_hdr_cache = {}
        self._active_stack_cache = {}
        self._active_crop_fg_cache = {}
        self._active_crop_bg_cache = {}

        for cell in grid_out.items:
            x0 = max(0, cell.x)
            y0 = max(0, cell.y)
            x1 = min(fw, cell.x + cell.w)
            y1 = min(fh, cell.y + cell.h)
            if x1 - x0 < 12 or y1 - y0 < 12:
                continue
            crop = bgr_frame[y0:y1, x0:x1]

            status, cached = self.cache.check_cell(cell, crop)
            if status == "hit" and cached is not None:
                results.append(cached)
                continue
            if status == "refresh_stack" and cached is not None:
                # 物品本身未移动，仅原地刷新堆叠数量，绝不清空价签导致闪烁！
                if cached.item is not None and cached.item.stack_max_size > 1 and self.ocr.enabled:
                    new_cnt = self.ocr.read_stack_count(crop, max_stack=cached.item.stack_max_size)
                    cached.stack_count = new_cnt
                    self.cache.update_stack_count(cell, new_cnt)
                results.append(cached)
                continue
            if status == "unstable":
                has_pending_work = True
                # 严禁原地修改 self._last_grid_out.items 中的 cell.is_searching，
                # 否则下一静态帧复用 _last_grid_out 时所有格子会永久卡死在 is_searching=True 导致零价签！
                searching_cell = replace(cell, is_searching=True)
                results.append(
                    RecognitionResult(
                        cell=searching_cell,
                        item=None,
                        confidence=0.0,
                        is_low_confidence=True,
                        matched_via="searching",
                    )
                )
                continue
            if status == "need_ocr":
                cached_cands = self.cache.get_pending_visual(cell)
                if cached_cands is not None:
                    slot_idx = len(results)
                    results.append(None)
                    pending_ocr_only.append((slot_idx, cell, crop, cached_cands))
                    continue

            slot_idx = len(results)
            results.append(None)
            pending_visual.append((slot_idx, cell, crop))

        # 1) 线程安全快照索引引用；对新增/变化格子执行像素匹配，并对疑难/穿戴/低分格按预算叠加 DINOv2 融合！
        icon_index = self.icon_index
        deep_index = self.deep_index
        ocr_budget = self.cfg.vision.max_ocr_per_frame
        live_mode = ocr_budget > 0

        to_finalize: list[
            tuple[
                int,
                GridCellBox,
                np.ndarray,
                list[VisualCandidate],
                tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None,
            ]
        ] = [(slot_idx, cell, crop, cands, None) for slot_idx, cell, crop, cands in pending_ocr_only]
        if pending_visual:
            batch_visual = icon_index.match_batch(
                [(crop, cell.cols, cell.rows) for _, cell, crop in pending_visual],
                top_k=10,
                check_rotation=True,
            )
            # 自适应路由：实机模式下限流 DINOv2 批量上限（最多 12 格/帧，约 65ms），避免整屏满仓开包单帧卡死 1~2 秒！
            deep_results_map: dict[int, dict[str, tuple[float, bool]]] = {}
            deep_embs_map: dict[int, tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = {}
            if deep_index is not None and deep_index.enabled:
                hard_indices: list[int] = []
                hard_queries: list[tuple[np.ndarray, int, int]] = []
                hard_equip_flags: list[bool] = []
                max_deep_batch = 12 if live_mode else 0
                ui_x0, ui_w = compute_ui_horizontal_bounds(fw, fh)
                equip_x_limit = ui_x0 + int(round(ui_w * 0.62))
                for idx_i, ((_, cell, crop), vc) in enumerate(
                    zip(pending_visual, batch_visual, strict=True)
                ):
                    t1 = vc[0] if vc else None
                    t2 = vc[1] if len(vc) > 1 else None
                    gap = (t1.score - t2.score) if (t1 is not None and t2 is not None) else 1.0
                    is_char_2x2 = cell.cols == 2 and cell.rows == 2 and cell.x < equip_x_limit
                    is_strong_sprite_twin = self._is_strong_sprite_twin_skip_deep(cell, vc)
                    needs_deep = (
                        not is_strong_sprite_twin
                        and (
                            t1 is None
                            or t1.score < 0.80
                            or gap < 0.08
                            or is_char_2x2
                            or t1.has_visual_twin
                        )
                    )
                    if needs_deep:
                        if max_deep_batch > 0 and len(hard_queries) >= max_deep_batch:
                            continue
                        hard_indices.append(idx_i)
                        hard_queries.append((crop, cell.cols, cell.rows))
                        hard_equip_flags.append(is_char_2x2)
                if hard_queries:
                    batch_deep, batch_embs = deep_index.match_batch_with_embeddings(
                        hard_queries,
                        top_k=10,
                        check_rotation=True,
                        allow_equip_flags=hard_equip_flags,
                    )
                    for idx_i, dmap, qemb in zip(
                        hard_indices, batch_deep, batch_embs, strict=True
                    ):
                        deep_results_map[idx_i] = dmap
                        deep_embs_map[idx_i] = qemb

            for idx_i, ((slot_idx, cell, crop), visual_cands) in enumerate(
                zip(pending_visual, batch_visual, strict=True)
            ):
                dmap = deep_results_map.get(idx_i)
                qemb = deep_embs_map.get(idx_i)
                if dmap:
                    visual_cands = self._merge_pixel_and_deep_candidates(
                        cell=cell,
                        bgr_crop=crop,
                        pixel_cands=visual_cands,
                        deep_map=dmap,
                        q_embs=qemb,
                        icon_index=icon_index,
                        deep_index=deep_index,
                    )
                to_finalize.append((slot_idx, cell, crop, visual_cands, qemb))

        # 2) 按帧内 OCR 预算 + DBNet 精读上限（最多 2 次/帧）+ 墙钟保护（180ms）渐进完成最终融合，彻底杜绝实机视频 2s 卡顿！
        if to_finalize:
            ocr_used = 0
            det_ocr_used = 0
            det_ocr_budget = 2 if live_mode else 0
            for slot_idx, cell, crop, visual_cands, qemb in to_finalize:
                elapsed_so_far_ms = (time.perf_counter() - t0) * 1000.0
                within_wall_budget = (not live_mode) or (elapsed_so_far_ms < 190.0)
                allow_ocr = within_wall_budget and ((not live_mode) or (ocr_used < ocr_budget))
                allow_det = within_wall_budget and (
                    (not live_mode) or (det_ocr_used < det_ocr_budget)
                )
                rec, did_ocr, did_det, defer_cache = self._finalize_cell_recognition(
                    cell=cell,
                    bgr_crop=crop,
                    visual_cands=visual_cands,
                    allow_ocr=allow_ocr,
                    allow_det_ocr=allow_det,
                    live_reads=self.cache.ocr_reads,
                    q_embs=qemb,
                    icon_index=icon_index,
                    deep_index=deep_index,
                )
                if did_ocr:
                    ocr_used += 1
                if did_det:
                    det_ocr_used += 1
                if defer_cache:
                    has_pending_work = True
                    self.cache.store_pending_visual(cell, visual_cands)
                    # 本帧 OCR 预算已满、下帧即可完成精读的低置信度结果，先静默等待 1 帧，杜绝屏幕上先闪 "?" 再跳回正确价格！
                    if rec.is_low_confidence:
                        rec = RecognitionResult(
                            cell=replace(cell, is_searching=True),
                            item=None,
                            confidence=0.0,
                            is_low_confidence=True,
                            matched_via="searching",
                        )
                else:
                    # 仅在格子最终确认后读取可堆叠数量，杜绝延迟格反复调用 read_stack_count
                    if rec.item is not None and rec.item.stack_max_size > 1 and self.ocr.enabled:
                        rec.stack_count = self.ocr.read_stack_count(
                            crop, max_stack=rec.item.stack_max_size
                        )
                    self.cache.store(rec)
                results[slot_idx] = rec

        final_results: list[RecognitionResult] = [r for r in results if r is not None]
        # 反闪烁保活：仅把本帧已产出有效物品的格子视为“占位”，避免单帧误合并出的 unstable 空框挤掉原地静止未动的已锁存价签！
        confirmed_present_cells = [r.cell for r in final_results if r.item is not None]
        recovered = self.cache.recover_stationary_missing_cells(bgr_frame, confirmed_present_cells)
        if recovered:
            final_results.extend(recovered)
        self.cache.prune_stale()
        final_results = [self._guard_key_price_ambiguity(rec, icon_index) for rec in final_results]

        # 方案 C：悬停精查兜底（低置信度自动触发，或手动快捷键强制触发）
        if cursor_pos is not None:
            self._maybe_refine_on_hover(
                bgr_frame=bgr_frame,
                results=final_results,
                cursor_pos=cursor_pos,
                cell_px=grid_out.cell_px,
                force=force_hover_scan,
                now=now,
            )

        tags: list[OverlayTag] = []
        for rec in final_results:
            tag = build_overlay_tag(rec, self.cfg.display)
            if tag is not None:
                tags.append(tag)

        region_summaries = compute_region_summaries(
            tags, self._active_grid_regions, self.cfg.display
        )

        out = FrameOutput(
            inventory_open=True,
            cell_px=grid_out.cell_px,
            tags=tags,
            results=final_results,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            region_summaries=region_summaries,
            grid_regions=list(self._active_grid_regions),
        )
        self._last_frame_thumb = thumb
        self._last_output = out
        self._has_pending_work = has_pending_work
        self._active_frame = None
        return out

    def scan_snapshot_high_precision(
        self,
        bgr_frame: np.ndarray,
        cursor_pos: tuple[int, int] | None = None,
        max_budget_sec: float | None = None,
    ) -> FrameOutput:
        """快捷键单次全屏高精度扫描（<3s 预算）：YOLO11n+经典网格融合 + 全量 DINOv2 + 三阶段增强 OCR + 悬停精查。"""
        try:
            with getattr(getattr(self, "db", None), "read_snapshot", nullcontext)():
                self._refresh_price_dependent_caches()
                return self._scan_snapshot_high_precision_impl(
                    bgr_frame=bgr_frame,
                    cursor_pos=cursor_pos,
                    max_budget_sec=max_budget_sec,
                )
        finally:
            self._clear_active_frame_state()

    def _scan_snapshot_high_precision_impl(
        self,
        bgr_frame: np.ndarray,
        cursor_pos: tuple[int, int] | None = None,
        max_budget_sec: float | None = None,
    ) -> FrameOutput:
        t0 = time.perf_counter()
        budget_ms = max(
            800.0,
            float(
                max_budget_sec
                if max_budget_sec is not None
                else self.cfg.vision.scan_timeout_sec
            )
            * 1000.0,
        )

        fh, fw = bgr_frame.shape[:2]
        self._active_frame_h = fh
        self._active_frame = bgr_frame
        self._active_cell_px = 0.0
        self._active_grid_regions = []
        self._active_frame_wb_lab = (0.0, 0.0, 0.0)
        self._active_slot_hdr_cache = {}
        self._active_stack_cache = {}
        self._active_crop_fg_cache = {}
        self._active_crop_bg_cache = {}
        self._active_ctc_ms = 0.0
        self._active_lab_ms = 0.0
        self._active_budget_deadline_ts = t0 + (budget_ms / 1000.0)
        self._last_yolo_out = None
        self._last_rtmdet_out = None
        self._active_sn_box_map = {}
        self._active_direct_sn_ocr_cache = {}
        self._last_cell_used_direct_sn = False

        stage_ms: dict[str, float] = {}
        circuit_breakers: dict[str, int] = {}

        # 非背包界面极速守卫：
        # 1) ~1.5ms 纯几何状态检测直接秒拒 3D 跑图/跳蚤列表/改枪界面；
        #    若 Canny 因暗夜/双检视弹窗/Scav 战局结束大武器检视窗覆盖导致 hd/vd 偏高而返回 False，
        #    先用 ~6ms 顶栏『装备』页核验；若仍为 False，则先跑 ~10ms 负界面守卫（拦截跳蚤/商人/改枪），
        #    再复用 30ms RTMDet-tiny 预检（检测到高置信检视窗 >=0.65 或 >=4 个高置信物品格即放行且复用检测结果，零重复开销！）；
        # 2) ~10ms 单行 rec-only 顶栏标签检查拦截商人交易/跳蚤市场/武器构建界面；
        #    仅对低分辨率合成单测帧（fh < 640）跳过实机全屏门控。
        rtm_det = self.rtmdet_detector
        yolo_det = self.yolo_detector
        preflight_rtm: RtmDetDetectionResult | None = None
        preflight_rtm_ms: float = 0.0
        t_stage = time.perf_counter()
        if (not self.skip_state_gate) and fh >= 640 and fw >= 1000:
            sd_ok = self.state_detector.detect_raw(bgr_frame, already_active=False)
            if not sd_ok:
                sd_ok = bool(self.ocr.enabled and self.ocr.is_active_gear_screen(bgr_frame))
            neg_ui: str | None = None
            neg_checked = False
            if not sd_ok:
                if self.ocr.enabled:
                    neg_ui = self.ocr.detect_negative_ui_screen(bgr_frame)
                    neg_checked = True
                if neg_ui is None and rtm_det is not None and rtm_det.available:
                    t_pre = time.perf_counter()
                    preflight_rtm = rtm_det.detect(bgr_frame)
                    preflight_rtm_ms = round((time.perf_counter() - t_pre) * 1000.0, 2)
                    has_hi_inspect = any(ib.conf >= 0.65 for ib in preflight_rtm.inspects)
                    hi_item_cnt = sum(1 for b in preflight_rtm.items if b.conf >= 0.60)
                    if has_hi_inspect or hi_item_cnt >= 4:
                        sd_ok = True
            if not sd_ok:
                stage_ms["state_gate"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
                if neg_ui is not None:
                    logger.info("F2 快照跳过非背包界面: %s", neg_ui)
                return FrameOutput(
                    inventory_open=False,
                    cell_px=0.0,
                    tags=[],
                    results=[],
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    stage_ms=stage_ms,
                    circuit_breakers=circuit_breakers,
                )
            if self.ocr.enabled and not neg_checked:
                neg_ui = self.ocr.detect_negative_ui_screen(bgr_frame)
                if neg_ui is not None:
                    stage_ms["state_gate"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
                    logger.info("F2 快照跳过非背包界面: %s", neg_ui)
                    return FrameOutput(
                        inventory_open=False,
                        cell_px=0.0,
                        tags=[],
                        results=[],
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        stage_ms=stage_ms,
                        circuit_breakers=circuit_breakers,
                    )
        stage_ms["state_gate"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        # Step 4B-5：优先使用纯 Apache-2.0 四类 RTMDet-tiny（~26–31ms）+ 轻量级 1D 吸附（~6ms）退役 163ms 重型经典网格热路径，
        # 单帧一次性原子快照检测器引用，彻底杜绝后台热替换线程并发置空导致的 AttributeError 竞态崩溃！
        yolo_out: YoloDetectionResult | None = None
        rtm_out: RtmDetDetectionResult | None = None
        if (
            rtm_det is not None
            and rtm_det.available
            and fh >= 640
            and fw >= 1000
        ):
            if preflight_rtm is not None:
                rtm_out = preflight_rtm
                stage_ms["rtmdet"] = preflight_rtm_ms
            else:
                t_stage = time.perf_counter()
                rtm_out = rtm_det.detect(bgr_frame)
                stage_ms["rtmdet"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
            self._last_rtmdet_out = rtm_out

            t_stage = time.perf_counter()
            grid_out = self.grid_detector.snap_from_detector(bgr_frame, rtm_out)
            stage_ms["grid_snap"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

            if not grid_out.items and not rtm_out.inspects:
                t_stage = time.perf_counter()
                grid_out = self.grid_detector.detect(bgr_frame)
                stage_ms["grid_classic"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
            else:
                sn_matched = match_shortnames_to_cells(grid_out.items, rtm_out.shortnames)
                self._active_sn_box_map = {
                    k: (sb.x, sb.y, sb.w, sb.h) for k, sb in sn_matched.items()
                }
        else:
            t_stage = time.perf_counter()
            grid_out = self.grid_detector.detect(bgr_frame)
            stage_ms["grid_classic"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
            # 历史兼容路径：若用户尚未同步 Apache-2.0 RTMDet 但本地留有旧 YOLO 模型则沿用旧融合
            if (
                yolo_det is not None
                and yolo_det.available
                and fh >= 640
                and fw >= 1000
            ):
                t_stage = time.perf_counter()
                yolo_out = yolo_det.detect(bgr_frame)
                stage_ms["yolo"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
                self._last_yolo_out = yolo_out
                t_stage = time.perf_counter()
                grid_out = self.grid_detector.fuse_with_yolo(bgr_frame, grid_out, yolo_out)
                stage_ms["grid_fuse"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
        self._active_cell_px = float(grid_out.cell_px)
        self._active_grid_regions = [
            (r.x, r.y, r.w, r.h, r.cols, r.rows) for r in grid_out.regions
        ]
        self._active_frame_wb_lab = self._estimate_frame_bg_wb(bgr_frame, grid_out.items)

        # Phase 3：先执行检视窗混合定位与标题核验（检测器 + 经典红 [X] 双通道，无检视窗时仅 ~1.5ms）；
        # 仅用通过真实标题核验的检视窗（+ 检测器高置信检视窗）屏蔽跨骑/内部普通网格格，绝不因随机红斑误删仓库物品！
        t_stage = time.perf_counter()
        inspect_summaries: list[InspectWindowSummary] = []
        inspect_results: list[RecognitionResult] = []
        confirmed_inspect_boxes: list[tuple[int, int, int, int]] = []
        det_inspect_boxes = (
            rtm_out.inspects
            if rtm_out is not None
            else (yolo_out.inspects if yolo_out is not None else None)
        )
        if fh >= 640 and fw >= 1000 and self.ocr.enabled:
            det_inspect_wins = self.weapon_inspector.detect_inspect_windows(
                bgr_frame,
                grid_out.cell_px,
                yolo_inspects=det_inspect_boxes,
            )
            if det_inspect_wins:
                outside_grid_cnt = sum(
                    1
                    for cell in grid_out.items
                    if not any(
                        max(0, min(cell.x + cell.w, iw.x + iw.w) - max(cell.x, iw.x))
                        * max(0, min(cell.y + cell.h, iw.y + iw.h) - max(cell.y, iw.y))
                        / max(1, cell.w * cell.h)
                        >= 0.15
                        for iw in det_inspect_wins
                    )
                )
                inspect_budget_s = (
                    (budget_ms - 250.0) / 1000.0
                    if outside_grid_cnt <= 5
                    else (
                        min(1.85, (budget_ms - 550.0) / 1000.0)
                        if outside_grid_cnt <= 12
                        else min(1.50, (budget_ms - 650.0) / 1000.0)
                    )
                )
                inspect_summaries, inspect_results = self.weapon_inspector.inspect_windows(
                    bgr_frame=bgr_frame,
                    cell_px=grid_out.cell_px,
                    windows=det_inspect_wins,
                    deadline_ts=t0 + max(0.35, inspect_budget_s),
                    deep_index=self.deep_index,
                )
                for s in inspect_summaries:
                    confirmed_inspect_boxes.append((s.x, s.y, s.w, s.h))
            if det_inspect_boxes:
                cpx_chk = self.weapon_inspector.resolve_inspect_cpx(grid_out.cell_px, fh)
                for ib in det_inspect_boxes:
                    if ib.conf >= 0.55 and ib.w >= int(round(cpx_chk * 5.0)) and ib.h >= int(round(cpx_chk * 4.5)):
                        confirmed_inspect_boxes.append((ib.x, ib.y, ib.w, ib.h))
        stage_ms["inspect"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        valid_cells: list[tuple[GridCellBox, np.ndarray]] = []
        for cell in grid_out.items:
            x0, y0 = max(0, cell.x), max(0, cell.y)
            x1, y1 = min(fw, cell.x + cell.w), min(fh, cell.y + cell.h)
            if x1 - x0 < 12 or y1 - y0 < 12:
                continue
            if confirmed_inspect_boxes:
                c_area = max(1, (x1 - x0) * (y1 - y0))
                if any(
                    max(0, min(x1, ix + iw) - max(x0, ix))
                    * max(0, min(y1, iy + ih) - max(y0, iy))
                    / c_area
                    >= 0.15
                    for ix, iy, iw, ih in confirmed_inspect_boxes
                ):
                    continue
            valid_cells.append((cell, bgr_frame[y0:y1, x0:x1]))

        if not valid_cells and not inspect_summaries:
            return FrameOutput(
                inventory_open=False,
                cell_px=grid_out.cell_px,
                tags=[],
                results=[],
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                stage_ms=stage_ms,
                circuit_breakers=circuit_breakers,
            )

        icon_index = self.icon_index
        deep_index = self.deep_index
        ui_x0, ui_w = compute_ui_horizontal_bounds(fw, fh)
        equip_x_limit = ui_x0 + int(round(ui_w * 0.62))

        # 1) 全量平移容错像素匹配（~60~100ms，无普通网格格但有检视窗时直接跳过）
        t_stage = time.perf_counter()
        batch_visual = (
            icon_index.match_batch(
                [(crop, cell.cols, cell.rows) for cell, crop in valid_cells],
                top_k=10,
                check_rotation=True,
            )
            if valid_cells
            else []
        )
        # 复核只用原始图标得分，不混用后续模型分数。拆框后不能按旧的列表下标复用。
        single_visual = {
            (cell.x, cell.y, cell.w, cell.h): candidates
            for (cell, _), candidates in zip(valid_cells, batch_visual, strict=True)
            if cell.cols == cell.rows == 1
        }
        stage_ms["icon_match"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        # 2) Wave 1（像素 + 极速 rec-only 先行）：若四类检测器已直接给出 `shortname_text` 紧框，
        #    先对需要 OCR 的格子做单次批量 rec-only（batch=8，~180ms 扫完满仓且零文本漂移），再把 DINOv2 与拼图 DBNet 集中到真正疑难格！
        t_stage = time.perf_counter()
        allow_inv_batch = True
        if (
            self._active_sn_box_map
            and self.ocr.enabled
            and hasattr(self.ocr, "read_short_names_from_boxes_batch_with_probs")
        ):
            batch_sn_keys: list[tuple[int, int, int, int]] = []
            batch_sn_boxes: list[tuple[int, int, int, int]] = []
            for (cell, _crop), vc in zip(valid_cells, batch_visual, strict=True):
                if self._can_skip_ocr_visual(cell, vc):
                    continue
                ck = (cell.x, cell.y, cell.w, cell.h)
                snb = self._active_sn_box_map.get(ck)
                if snb is not None:
                    batch_sn_keys.append(ck)
                    batch_sn_boxes.append(snb)
            if batch_sn_boxes:
                # 密集画面还要给普通读数、视觉复核和拼图精读留时间。
                # 按每条约 4 ms 估算首轮开销，与逐格反色读数使用相同的 45% 限额。
                allow_inv_batch = len(valid_cells) <= 75 or (
                    (time.perf_counter() - t0) * 1000.0 + 4.0 * len(batch_sn_boxes) < budget_ms * 0.45
                )
                sn_deadline_ts = t0 + (budget_ms * 0.65) / 1000.0
                try:
                    batch_sn_res = self.ocr.read_short_names_from_boxes_batch_with_probs(
                        bgr_frame,
                        batch_sn_boxes,
                        allow_inv_pass=allow_inv_batch,
                        batch_size=8,
                        cell_boxes=batch_sn_keys,
                        deadline_ts=sn_deadline_ts,
                    )
                except TypeError:
                    batch_sn_res = self.ocr.read_short_names_from_boxes_batch_with_probs(
                        bgr_frame,
                        batch_sn_boxes,
                        allow_inv_pass=allow_inv_batch,
                        batch_size=8,
                    )
                for ck, res_tuple in zip(batch_sn_keys, batch_sn_res, strict=True):
                    self._active_direct_sn_ocr_cache[ck] = res_tuple

        results: list[RecognitionResult] = []
        wave1_ocr_cache: list[tuple[str, float, np.ndarray | None]] = [("", 0.0, None)] * len(
            valid_cells
        )
        wave1_direct_sn: list[bool] = [False] * len(valid_cells)
        merged_cands: list[list[VisualCandidate]] = list(batch_visual)
        q_embs_list: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None] = [
            None
        ] * len(valid_cells)
        need_deep_indices: list[int] = []

        dense_frame = len(valid_cells) > 75
        self._active_ctc_scores = {}
        w1_ocr_cut = 0
        w1_inv_cut = 0
        # Wave 1 期间禁止同步单格 batch=1 DINOv2，统一交由后续 Step 3 单次批量 DINOv2 处理
        self._allow_sync_deep_embed = False
        try:
            for idx_i, ((cell, crop), vc) in enumerate(zip(valid_cells, batch_visual, strict=True)):
                elapsed_w1_ms = (time.perf_counter() - t0) * 1000.0
                is_char_2x2 = cell.cols == 2 and cell.rows == 2 and cell.x < equip_x_limit
                # 极端慢机/满负载 CPU 争用下 Wave 1 硬预算保护（78% 预算后余格直接走零延迟视觉决策，严守 < 3s 硬上限）
                allow_ocr_w1 = elapsed_w1_ms < budget_ms * 0.78
                allow_inv_w1 = allow_ocr_w1 and allow_inv_batch and (
                    not dense_frame or elapsed_w1_ms < budget_ms * 0.45
                )
                if not allow_ocr_w1:
                    w1_ocr_cut += 1
                elif dense_frame and not allow_inv_w1:
                    w1_inv_cut += 1
                self._last_cell_rec_probs = None
                self._last_cell_used_direct_sn = False
                rec, _, _, defer = self._finalize_cell_recognition(
                    cell=cell,
                    bgr_crop=crop,
                    visual_cands=vc,
                    allow_ocr=allow_ocr_w1,
                    allow_det_ocr=False,
                    allow_enhanced_ocr=False,
                    high_precision_mode=True,
                    q_embs=None,
                    icon_index=icon_index,
                    deep_index=deep_index,
                    allow_inv_ocr=allow_inv_w1,
                )
                w1_rec_probs = self._last_cell_rec_probs
                used_direct_sn = self._last_cell_used_direct_sn
                if defer and not rec.ocr_text and not is_char_2x2:
                    fb_fast = self._fallback_visual_decision(cell, vc, "", 0.0)
                    if (
                        not fb_fast.is_low_confidence
                        and fb_fast.item is not None
                        and fb_fast.confidence >= 0.78
                    ):
                        rec = fb_fast
                        defer = False
                results.append(rec)
                # 保留 Wave 1 真实 OCR 置信度与同一次前向产出的 CTC post-softmax 矩阵，供 Post-Deep 复融合延续 CTC 护栏！
                wave1_ocr_cache[idx_i] = (rec.ocr_text, float(rec.ocr_conf), w1_rec_probs)
                wave1_direct_sn[idx_i] = used_direct_sn

                # 左侧 2×2 穿戴槽、Wave 1 未确认/延迟格、易被右缘截断的超短 1~2 字符英文弹药简称（如 SPP->SP）
                # 以及 1×1 短英文低置信模糊读数一律进入 DINOv2 + 拼图 DBNet 精扫！
                norm_w1 = normalize_text(rec.ocr_text)
                has_cjk_w1 = any("\u4e00" <= ch <= "\u9fff" for ch in norm_w1)
                is_short_ammo_wave1 = (
                    bool(norm_w1)
                    and (not has_cjk_w1)
                    and (
                        (
                            rec.item is not None
                            and "ammo" in rec.item.tags
                            and rec.item.stack_max_size > 1
                            and len(norm_w1) <= 2
                        )
                        or (
                            cell.cols == 1
                            and cell.rows == 1
                            and len(norm_w1) <= 3
                            and rec.ocr_conf < 0.85
                            and rec.confidence < 0.78
                        )
                    )
                )
                w1_vis_confirmed = bool(
                    vc and rec.item is not None and any(c.uid == rec.item.uid and c.score >= 0.45 for c in vc[:3])
                )
                w1_exact_short = bool(
                    rec.item is not None
                    and norm_w1
                    and (
                        norm_w1 == normalize_text(rec.item.short_name)
                        or norm_w1 == normalize_text(rec.item.en_short_name)
                    )
                )
                # 严守 Step 4B-4 校准不变量（zero_margin_tie=0.8356 < 0.86）：
                # 同模视觉孪生（含 vc[1..2]）、同尺寸同简称多色变体（RIS III/DD VFG/ARE/GEN M3）、
                # 贴底滚动截半格及钥匙/弹药包绝不在 Wave 1 提前跳过 DINOv2！
                has_vis_twin_w1 = bool(
                    vc
                    and (
                        vc[0].has_visual_twin
                        or (
                            rec.item is not None
                            and any(c.uid == rec.item.uid and c.has_visual_twin for c in vc[:3])
                        )
                    )
                )
                same_sn_cnt_w1 = (
                    self._count_same_shortname_in_dim(rec.item.short_name, cell.cols, cell.rows)
                    if rec.item is not None
                    else 1
                )
                is_risky_w1 = (
                    has_vis_twin_w1
                    or same_sn_cnt_w1 > 1
                    or self._is_scroll_clipped_bottom(cell)
                    or bool(
                        rec.item is not None
                        and any(t in ("ammoBox", "keys", "key") for t in rec.item.tags)
                    )
                )
                direct_sn_lock = (
                    used_direct_sn
                    and (not is_risky_w1)
                    and w1_vis_confirmed
                    and w1_exact_short
                    and rec.ocr_conf >= 0.88
                    and rec.confidence >= 0.86
                    and (rec.item is not None and (rec.item.best_price < 100_000 or rec.confidence >= 0.94))
                )
                locked_in_wave1 = (
                    (not defer)
                    and (not is_char_2x2)
                    and (not is_short_ammo_wave1)
                    and rec.item is not None
                    and (not rec.is_low_confidence)
                    and (
                        direct_sn_lock
                        or (
                            (not is_risky_w1 or rec.confidence >= 0.90)
                            and (
                                rec.confidence >= 0.90
                                or (rec.confidence >= 0.86 and w1_vis_confirmed and w1_exact_short)
                            )
                            and (rec.item.best_price < 100_000 or rec.confidence >= 0.94)
                        )
                    )
                )
                if not locked_in_wave1:
                    need_deep_indices.append(idx_i)
        finally:
            self._allow_sync_deep_embed = True
        stage_ms["wave1"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
        if w1_ocr_cut:
            circuit_breakers["w1_ocr_cut"] = w1_ocr_cut
        if w1_inv_cut:
            circuit_breakers["w1_inv_cut"] = w1_inv_cut

        # 3) 对未决格与左侧 2×2 穿戴槽集中执行一次批量 DINOv2-Small 深度视觉推理（高负载慢机按预算自适应限流/熔断保 <3s！）
        # Tier S-2 优化：对像素强命中且属于同模钥匙/弹药孪生家族的 1×1 格跳过 DINOv2（DINOv2 无法区分像素全同的钥匙编号，
        # 跳过后立省 300-450ms 并把预算全部留给 Wave 2/3 OCR 精读！）
        t_stage = time.perf_counter()
        elapsed_pre_deep = (time.perf_counter() - t0) * 1000.0
        deep_run_indices = [
            idx_i
            for idx_i in need_deep_indices
            if not self._is_strong_sprite_twin_skip_deep(valid_cells[idx_i][0], batch_visual[idx_i])
        ]
        if deep_run_indices and deep_index is not None and deep_index.enabled:
            if elapsed_pre_deep >= budget_ms * 0.68:
                circuit_breakers["deep_budget_skip"] = len(deep_run_indices)
            else:
                deep_cap = 18 if elapsed_pre_deep > budget_ms * 0.45 else 28
                if len(deep_run_indices) > deep_cap:
                    circuit_breakers["deep_capped"] = len(deep_run_indices) - deep_cap
                    deep_run_indices = sorted(
                        deep_run_indices,
                        key=lambda i: (
                            0 if (valid_cells[i][0].cols == 2 and valid_cells[i][0].rows == 2 and valid_cells[i][0].x < equip_x_limit) else 1,
                            0 if (batch_visual[i] and batch_visual[i][0].has_visual_twin) else 1,
                            -(batch_visual[i][0].score if batch_visual[i] else 0.0),
                        ),
                    )[:deep_cap]
                deep_queries = [
                    (valid_cells[i][1], valid_cells[i][0].cols, valid_cells[i][0].rows)
                    for i in deep_run_indices
                ]
                deep_equip_flags = [
                    (
                        valid_cells[i][0].cols == 2
                        and valid_cells[i][0].rows == 2
                        and valid_cells[i][0].x < equip_x_limit
                    )
                    for i in deep_run_indices
                ]
                batch_deep, batch_embs = deep_index.match_batch_with_embeddings(
                    deep_queries,
                    top_k=10,
                    check_rotation=True,
                    allow_equip_flags=deep_equip_flags,
                )
                for idx_i, dmap, qemb in zip(deep_run_indices, batch_deep, batch_embs, strict=True):
                    q_embs_list[idx_i] = qemb
                    if dmap:
                        merged_cands[idx_i] = self._merge_pixel_and_deep_candidates(
                            cell=valid_cells[idx_i][0],
                            bgr_crop=valid_cells[idx_i][1],
                            pixel_cands=batch_visual[idx_i],
                            deep_map=dmap,
                            q_embs=qemb,
                            icon_index=icon_index,
                            deep_index=deep_index,
                        )
        stage_ms["deep"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        # 用刚融合好的 DINOv2+像素向量重新核验 Wave 1 文本（含预算护栏与独立阶段计时），已确凿的直接锁定不进 Wave 2！
        t_stage = time.perf_counter()
        cpx_active = self._active_cell_px if self._active_cell_px > 20.0 else 63.0
        top_sliver_y_lim = max(
            int(round(fh * 0.048)) + int(round(cpx_active * 0.45)),
            int(round(fh * 0.095)),
        )
        need_wave2: list[int] = []
        # 重用已算好的候选和文本只需轻量融合。即使来不及追加整批 OCR，也先完成这一轮核验。
        # 后续拼图、数量和收尾仍分别检查自己的截止时间。
        post_reserve_ms = min(520.0, max(200.0, 0.18 * budget_ms))
        for idx_pos_pd, idx_i in enumerate(need_deep_indices):
            if (time.perf_counter() - t0) * 1000.0 >= budget_ms - post_reserve_ms:
                circuit_breakers["post_deep_cut"] = len(need_deep_indices) - idx_pos_pd
                break
            cell, crop = valid_cells[idx_i]
            vc = merged_cands[idx_i]
            qemb = q_embs_list[idx_i]
            w1_txt, w1_cf, w1_probs = wave1_ocr_cache[idx_i]
            # 1×1 超短 <=2 字符英文可堆叠弹药及 <=3 字符低置信模糊读数必须送入 Wave 2 拼图 DBNet 核实！
            w1_norm = normalize_text(w1_txt)
            w1_has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in w1_norm)
            is_short_1x1_w1 = (
                bool(w1_norm)
                and (not w1_has_cjk)
                and cell.cols == 1
                and cell.rows == 1
                and (
                    (
                        len(w1_norm) <= 2
                        and results[idx_i].item is not None
                        and "ammo" in results[idx_i].item.tags
                        and results[idx_i].item.stack_max_size > 1
                    )
                    or (len(w1_norm) <= 3 and w1_cf < 0.85 and results[idx_i].confidence < 0.78)
                )
            )
            if w1_txt and not is_short_1x1_w1:
                # 严禁人为虚抬 Wave 1 OCR 置信度，原样透传真实 w1_cf 与同次前向 rec_probs 供校准融合与 CTC 护栏使用
                refused = self._fuse_visual_and_shortname(
                    cell=cell,
                    bgr_crop=crop,
                    visual_cands=vc,
                    ocr_text=w1_txt,
                    ocr_conf=w1_cf,
                    q_embs=qemb,
                    icon_index=icon_index,
                    deep_index=deep_index,
                    rec_probs=w1_probs,
                )
                has_v_twin = bool(
                    vc
                    and (
                        vc[0].has_visual_twin
                        or (
                            refused is not None
                            and refused.item is not None
                            and any(c.uid == refused.item.uid and c.has_visual_twin for c in vc[:3])
                        )
                    )
                )
                if refused is not None and refused.matched_via in _PROTECTED_REJECT_MODES:
                    results[idx_i] = refused
                    if refused.matched_via in ("slot_blocked", "ambiguous_twin"):
                        continue
                    # CTC/价格/截半歧义在视觉孪生或 Wave 1 置信 >=0.72 时直接锁定抑制，防止无 probs 的 Wave 2 覆写
                    if refused.matched_via in ("ctc_ambiguous", "price_ambiguous") and (
                        w1_cf >= 0.72 or has_v_twin
                    ):
                        continue
                    if refused.matched_via == "ambiguous_clipped" and w1_cf >= 0.78:
                        continue
                refused_vis_ok = bool(
                    vc
                    and refused is not None
                    and refused.item is not None
                    and any(c.uid == refused.item.uid and c.score >= 0.45 for c in vc[:3])
                )
                refused_exact_sn = bool(
                    refused is not None
                    and refused.item is not None
                    and w1_norm
                    and (
                        w1_norm == normalize_text(refused.item.short_name)
                        or w1_norm == normalize_text(refused.item.en_short_name)
                    )
                )
                same_sn_cnt_pd = (
                    self._count_same_shortname_in_dim(refused.item.short_name, cell.cols, cell.rows)
                    if (refused is not None and refused.item is not None)
                    else 1
                )
                # 严守校准置信度底线（使用 `and` 联立条件）：绝不允许低分错读或 >=10万 视觉孪生钥匙跳过 Wave 2 DBNet；
                # 仅当单尺寸唯一简称 + 精确匹配 + 非孪生 + DINOv2/像素 Top-3 证实 + OCR>=0.92 + <10万时放行 >=0.75 跳过冗余 DBNet！
                direct_sn_post_lock = (
                    wave1_direct_sn[idx_i]
                    and w1_cf >= 0.88
                    and refused is not None
                    and not refused.is_low_confidence
                    and refused.item is not None
                    and (
                        (
                            refused.item.best_price < 100_000
                            and (
                                (refused.confidence >= 0.84 and (refused_exact_sn or refused_vis_ok))
                                or (
                                    refused.confidence >= 0.75
                                    and w1_cf >= 0.92
                                    and refused_exact_sn
                                    and refused_vis_ok
                                    and (not has_v_twin)
                                    and same_sn_cnt_pd <= 1
                                )
                            )
                        )
                        or (
                            refused.item.best_price >= 100_000
                            and refused.confidence >= 0.90
                            and refused_exact_sn
                            and refused_vis_ok
                            and (not has_v_twin)
                            and same_sn_cnt_pd <= 1
                        )
                    )
                )
                if (
                    refused is not None
                    and not refused.is_low_confidence
                    and refused.item is not None
                    and (
                        direct_sn_post_lock
                        or refused.confidence >= 0.90
                        or (refused.confidence >= 0.85 and refused_vis_ok and refused_exact_sn)
                    )
                    and (refused.item.best_price > 0 or "安全箱" in refused.item.name)
                ):
                    results[idx_i] = refused
                    continue
            elif not w1_txt:
                fb_deep = self._fallback_visual_decision(cell, vc, "", 0.0)
                if (
                    not fb_deep.is_low_confidence
                    and fb_deep.item is not None
                    and fb_deep.confidence >= 0.80
                ):
                    results[idx_i] = fb_deep
                    continue
                # 顶部滚动截半无字薄条（简称行已物理滚出视口上沿且检测器未检出 shortname_text）直接止步纯视觉兜底，
                # 严防 5–8 个无字顶条涌入 Wave 2/3 CLAHE DBNet 拖垮 <2.75s 尾延迟！
                ck_pd = (cell.x, cell.y, cell.w, cell.h)
                if (
                    cell.rows == 1
                    and cell.y <= top_sliver_y_lim
                    and cell.h < int(round(cpx_active * 0.76))
                    and ck_pd not in self._active_sn_box_map
                ):
                    results[idx_i] = fb_deep
                    continue
            need_wave2.append(idx_i)
        self._active_ctc_scores = None
        stage_ms["post_deep"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        # 优先在 Wave 2 之前为 Wave 1/Post-Deep 已确认的可堆叠物品（现金/弹药）读取堆叠数（~35-55ms），
        # 彻底杜绝 Wave 2 耗时波动榨干预算导致 stack_budget_cut 掉回 stack=1！
        t_stage = time.perf_counter()
        stack_priority_indices = [
            idx_i
            for idx_i, rec in enumerate(results)
            if rec.item is not None
            and (not rec.is_low_confidence)
            and rec.item.stack_max_size > 1
            and rec.stack_count <= 1
        ]
        stack_priority_indices.sort(
            key=lambda i: (
                0 if results[i].item.stack_max_size >= 1000 else 1,
                -results[i].item.best_price,
            )
        )
        if stack_priority_indices and self.ocr.enabled:
            for pos_s, idx_i in enumerate(stack_priority_indices):
                if (time.perf_counter() - t0) * 1000.0 >= budget_ms - 60.0:
                    circuit_breakers["stack_budget_cut"] = len(stack_priority_indices) - pos_s
                    break
                rec = results[idx_i]
                c_box = valid_cells[idx_i][0]
                s_key = (c_box.x, c_box.y, c_box.w, c_box.h)
                cached_stk = self._active_stack_cache.get(s_key)
                if cached_stk is not None and 1 <= cached_stk <= rec.item.stack_max_size:
                    rec.stack_count = cached_stk
                else:
                    stk_crop = self._prepare_stack_crop(
                        bgr_frame, c_box, valid_cells[idx_i][1], rec.item.stack_max_size
                    )
                    stk_val = self.ocr.read_stack_count(
                        stk_crop, max_stack=rec.item.stack_max_size
                    )
                    self._active_stack_cache[s_key] = stk_val
                    rec.stack_count = stk_val
        stage_ms["stack"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        # DBNet 的拼图形状会影响文字框。固定每批的分组，时间不足就停止追加整批。
        t_stage = time.perf_counter()
        need_wave2.sort(
            key=lambda i: (
                0 if (results[i].item is None or results[i].is_low_confidence) else 1,
                0 if (merged_cands[i] and merged_cands[i][0].has_visual_twin) else 1,
                -(merged_cands[i][0].score if merged_cands[i] else 0.0),
            )
        )
        wave2_processed: set[int] = set()
        need_wave3: list[int] = []
        batch_reader = getattr(self.ocr, "read_short_names_batch_precise", None)
        # 保留 260 ms 给后处理，再为一次普通或增强拼图分别预留 260 / 140 ms。
        # 没有拼图接口的逐格识别仍使用更保守的时间限制。
        w2_chunk_sz = 12 if batch_reader is not None else 4
        w2_reserve_ms = 520.0 if batch_reader is not None else 780.0
        if need_wave2 and self.ocr.enabled:
            c_start = 0
            while c_start < len(need_wave2):
                rem_ms = budget_ms - (time.perf_counter() - t0) * 1000.0
                # 每多积压一批优先级更高的疑难格，给增强精读再留一批时间，上限两批。
                # 两轮拼图均保持原有分组，时间充裕时仍会处理整列。
                backlog = max(0, (len(need_wave3) - 1) // w2_chunk_sz)
                extra_ms = 140.0 * min(2, backlog) if batch_reader is not None else 0.0
                if rem_ms <= w2_reserve_ms + extra_ms:
                    circuit_breakers["w2_budget_cut"] = len(need_wave2) - c_start
                    break
                chunk_idxs = need_wave2[c_start : c_start + w2_chunk_sz]
                c_start += w2_chunk_sz
                if batch_reader is not None:
                    w2_queries = [(valid_cells[i][1], valid_cells[i][0].cols, valid_cells[i][0].rows) for i in chunk_idxs]
                    w2_texts = batch_reader(w2_queries, enhanced=False, chunk_size=w2_chunk_sz)
                else:
                    w2_texts = [
                        self.ocr.read_short_name_precise(
                            valid_cells[i][1], cols=valid_cells[i][0].cols, rows=valid_cells[i][0].rows
                        )
                        if hasattr(self.ocr, "read_short_name_precise")
                        else ("", 0.0)
                        for i in chunk_idxs
                    ]
                for idx_i, (det_text, det_conf) in zip(chunk_idxs, w2_texts, strict=True):
                    wave2_processed.add(idx_i)
                    cell, crop = valid_cells[idx_i]
                    vc = merged_cands[idx_i]
                    qemb = q_embs_list[idx_i]
                    cur = results[idx_i]
                    cur_is_valid = cur.item is not None and not cur.is_low_confidence
                    best_rec = cur
                    if det_text:
                        # 若 Wave 1 已触发硬拒识（slot_blocked/ambiguous_twin）或 CTC/价格歧义且文本一致/为视觉孪生，无 probs 的 Wave 2 严禁解禁！
                        has_v_twin_w2 = bool(vc and vc[0].has_visual_twin)
                        w1_cf_cur = wave1_ocr_cache[idx_i][1]
                        if cur.matched_via in ("slot_blocked", "ambiguous_twin"):
                            results[idx_i] = cur
                            continue
                        if cur.matched_via in ("ctc_ambiguous", "price_ambiguous") and (
                            normalize_text(det_text) == normalize_text(cur.ocr_text)
                            or has_v_twin_w2
                            or w1_cf_cur >= 0.72
                        ):
                            results[idx_i] = cur
                            continue
                        det_fused = self._fuse_visual_and_shortname(
                            cell=cell,
                            bgr_crop=crop,
                            visual_cands=vc,
                            ocr_text=det_text,
                            ocr_conf=det_conf,
                            q_embs=qemb,
                            icon_index=icon_index,
                            deep_index=deep_index,
                        )
                        # 若 DBNet 读出更完整的真简称（如 SP -> SPP），即使置信度相近也允许精准升级
                        is_longer_upgrade = (
                            det_fused is not None
                            and not det_fused.is_low_confidence
                            and det_fused.item is not None
                            and len(normalize_text(det_text)) > len(normalize_text(cur.ocr_text))
                            and det_conf >= 0.85
                        )
                        allow_ctc_override = (
                            cur.matched_via not in ("ctc_ambiguous", "price_ambiguous", "ambiguous_clipped")
                            or (
                                normalize_text(det_text) != normalize_text(cur.ocr_text)
                                and det_conf >= 0.92
                                and not has_v_twin_w2
                            )
                        )
                        if (
                            det_fused is not None
                            and allow_ctc_override
                            and (
                                det_fused.matched_via in _PROTECTED_REJECT_MODES
                                or not cur_is_valid
                                or (
                                    cur.item is not None
                                    and cur.item.best_price == 0
                                    and det_fused.item is not None
                                    and det_fused.item.best_price > 0
                                )
                                or is_longer_upgrade
                                or (not det_fused.is_low_confidence and det_fused.confidence > cur.confidence)
                            )
                        ):
                            best_rec = det_fused
                        elif not cur_is_valid and cur.matched_via not in _PROTECTED_REJECT_MODES:
                            # 仅在原本未确认时才回落纯视觉，绝不允许 Wave 2 覆盖已确认的有效 Wave 1 命中
                            best_rec = self._fallback_visual_decision(
                                cell=cell,
                                visual_cands=vc,
                                ocr_text=det_text or wave1_ocr_cache[idx_i][0],
                                ocr_conf=det_conf,
                            )
                    elif not cur_is_valid and cur.matched_via not in _PROTECTED_REJECT_MODES:
                        # Wave 2 DBNet 返回空文本时，绝不放任低置信 Wave 1 噪字误杀清晰视觉命中
                        w1_t, w1_c, _w1_p = wave1_ocr_cache[idx_i]
                        best_rec = self._fallback_visual_decision(
                            cell=cell,
                            visual_cands=vc,
                            ocr_text=w1_t if w1_c >= 0.72 else "",
                            ocr_conf=w1_c if w1_c >= 0.72 else 0.0,
                        )
                    results[idx_i] = best_rec
                    w1_t_chk, w1_c_chk, _ = wave1_ocr_cache[idx_i]
                    # 若检测器直喂紧框与 Wave 2 DBNet 已以 >=0.88 高置信度读出完全一致的简称，或顶部滚动截半条 Wave 2 仍无字，跳过冗余 Wave 3 CLAHE DBNet
                    same_high_conf_text = (
                        wave1_direct_sn[idx_i]
                        and bool(det_text)
                        and w1_c_chk >= 0.88
                        and det_conf >= 0.88
                        and normalize_text(det_text) == normalize_text(w1_t_chk)
                    )
                    empty_top_clipped = (
                        (not det_text)
                        and cell.y <= top_sliver_y_lim
                        and cell.h < int(round(cpx_active * 0.78))
                    )
                    if (
                        (best_rec.item is None or best_rec.is_low_confidence)
                        and best_rec.matched_via not in _PROTECTED_REJECT_MODES
                        and (not same_high_conf_text)
                        and (not empty_top_clipped)
                    ):
                        need_wave3.append(idx_i)
        stage_ms["wave2"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        # Wave 2 新发现的可堆叠格补读（复用同格缓存，已在 Wave 2 前读过的格 0ms 跳过）
        t_stage = time.perf_counter()
        stack_post_w2 = [
            idx_i
            for idx_i, rec in enumerate(results)
            if rec.item is not None
            and (not rec.is_low_confidence)
            and rec.item.stack_max_size > 1
            and rec.stack_count <= 1
        ]
        stack_post_w2.sort(
            key=lambda i: (
                0 if results[i].item.stack_max_size >= 1000 else 1,
                -results[i].item.best_price,
            )
        )
        if stack_post_w2 and self.ocr.enabled:
            for pos_s, idx_i in enumerate(stack_post_w2):
                if (time.perf_counter() - t0) * 1000.0 >= budget_ms - 60.0:
                    circuit_breakers["stack_budget_cut"] = circuit_breakers.get("stack_budget_cut", 0) + (
                        len(stack_post_w2) - pos_s
                    )
                    break
                rec = results[idx_i]
                c_box = valid_cells[idx_i][0]
                s_key = (c_box.x, c_box.y, c_box.w, c_box.h)
                cached_stk = self._active_stack_cache.get(s_key)
                if cached_stk is not None and 1 <= cached_stk <= rec.item.stack_max_size:
                    rec.stack_count = cached_stk
                else:
                    stk_crop = self._prepare_stack_crop(
                        bgr_frame, c_box, valid_cells[idx_i][1], rec.item.stack_max_size
                    )
                    stk_val = self.ocr.read_stack_count(
                        stk_crop, max_stack=rec.item.stack_max_size
                    )
                    self._active_stack_cache[s_key] = stk_val
                    rec.stack_count = stk_val
        stage_ms["stack"] = round(
            stage_ms.get("stack", 0.0) + (time.perf_counter() - t_stage) * 1000.0, 2
        )

        # Wave 3：只增强仍未识别的文字，继续在每批开始前检查剩余时间。
        t_stage = time.perf_counter()
        if need_wave3 and self.ocr.enabled:
            w3_chunk_sz = 4 if batch_reader is not None else 2
            w3_reserve_ms = 400.0 if batch_reader is not None else 920.0
            c_start = 0
            while c_start < len(need_wave3):
                rem_ms = budget_ms - (time.perf_counter() - t0) * 1000.0
                if rem_ms <= w3_reserve_ms:
                    circuit_breakers["w3_budget_cut"] = len(need_wave3) - c_start
                    break
                chunk_idxs = need_wave3[c_start : c_start + w3_chunk_sz]
                c_start += w3_chunk_sz
                if batch_reader is not None:
                    w3_queries = [(valid_cells[i][1], valid_cells[i][0].cols, valid_cells[i][0].rows) for i in chunk_idxs]
                    w3_texts = batch_reader(w3_queries, enhanced=True, chunk_size=w3_chunk_sz)
                else:
                    w3_texts = [
                        self.ocr.read_short_name_enhanced(
                            valid_cells[i][1], cols=valid_cells[i][0].cols, rows=valid_cells[i][0].rows
                        )
                        if hasattr(self.ocr, "read_short_name_enhanced")
                        else ("", 0.0)
                        for i in chunk_idxs
                    ]
                for idx_i, (enh_text, enh_conf) in zip(chunk_idxs, w3_texts, strict=True):
                    if not enh_text:
                        continue
                    cur = results[idx_i]
                    if (
                        cur.matched_via in ("ctc_ambiguous", "price_ambiguous")
                        and normalize_text(enh_text) == normalize_text(cur.ocr_text)
                    ):
                        continue
                    cell, crop = valid_cells[idx_i]
                    vc = merged_cands[idx_i]
                    qemb = q_embs_list[idx_i]
                    enh_fused = self._fuse_visual_and_shortname(
                        cell=cell,
                        bgr_crop=crop,
                        visual_cands=vc,
                        ocr_text=enh_text,
                        ocr_conf=enh_conf,
                        q_embs=qemb,
                        icon_index=icon_index,
                        deep_index=deep_index,
                    )
                    if enh_fused is not None and (
                        cur.item is None
                        or (not enh_fused.is_low_confidence and cur.is_low_confidence)
                        or enh_fused.confidence > cur.confidence
                    ):
                        results[idx_i] = enh_fused
        stage_ms["wave3"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        # 限次重读：丢失编号、整格与裁边冲突，以及尚未识别的彩色钥匙格。
        t_stage = time.perf_counter()
        key_title_attempts = 0
        # 保留原有未识别格的补读机会，剩余预算再用于已出结果的二次确认。
        for idx_i, current in sorted(enumerate(results), key=lambda pair: pair[1].matched_via != "unknown"):
            if key_title_attempts >= 4 or (
                self._active_budget_deadline_ts > 0
                and time.perf_counter() >= self._active_budget_deadline_ts - 0.20
            ):
                break
            unconfirmed = current.matched_via == "unknown" or (
                current.matched_via == "icon" and current.is_low_confidence
            )
            confirm = self._try_recover_key_title if unconfirmed else self._confirm_key_evidence
            recovered, attempted = confirm(
                current, valid_cells[idx_i][1], merged_cands[idx_i],
                icon_index=icon_index, deep_index=deep_index, q_embs=q_embs_list[idx_i],
            )
            key_title_attempts += int(attempted)
            results[idx_i] = recovered
        stage_ms["key_title"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        # 对 Wave 2 因超密满仓超时未及 DBNet 的残留格，仅在极高视觉置信且非孪生时放行（严防慢帧预算抖动漏出未经 OCR 核验的低分纯视觉误标！）
        t_stage = time.perf_counter()
        for idx_i in need_wave2:
            if idx_i not in wave2_processed:
                cur = results[idx_i]
                if (cur.item is None or cur.is_low_confidence) and cur.matched_via not in _PROTECTED_REJECT_MODES:
                    vc_rem = merged_cands[idx_i]
                    fb = self._fallback_visual_decision(
                        cell=valid_cells[idx_i][0],
                        visual_cands=vc_rem,
                        ocr_text=wave1_ocr_cache[idx_i][0],
                        ocr_conf=wave1_ocr_cache[idx_i][1],
                    )
                    rem_margin = (
                        (vc_rem[0].score - vc_rem[1].score)
                        if len(vc_rem) >= 2
                        else (1.0 if vc_rem else 0.0)
                    )
                    if (
                        not fb.is_low_confidence
                        and fb.item is not None
                        and (
                            (fb.confidence >= max(0.80, self.cfg.vision.fused_confidence) and rem_margin >= 0.12)
                            or is_dogtag_item(fb.item)
                        )
                    ):
                        results[idx_i] = fb

        # 2.45) 四门控零误拆内缝反拆（仅对低置信/未识别的多列合并框检查连续中性灰 1px 竖格线，救回相邻同类 1×2 如并排牛奶！）
        if (time.perf_counter() - t0) * 1000.0 < (budget_ms - 260.0):
            seam_recovered: list[tuple[RecognitionResult, np.ndarray]] = []
            seam_tried = 0
            for idx_i, rec in enumerate(results):
                if seam_tried >= 4:
                    break
                cell = rec.cell
                if cell.cols < 2 or cell.cols > 4 or cell.rows > 4:
                    continue
                if cell.cols == 2 and cell.rows == 2 and cell.x < equip_x_limit:
                    continue
                # Gate 1：仅对未识别/低置信多列框触发，已高置信识别的多格武器/容器绝不进入
                if rec.item is not None and not rec.is_low_confidence:
                    continue
                # Gate 2：若整框已有强视觉同尺寸候选 (>=0.72) 则禁止拆分
                vc_whole = merged_cands[idx_i] if idx_i < len(merged_cands) else []
                if vc_whole and vc_whole[0].score >= 0.72:
                    continue
                if (time.perf_counter() - t0) * 1000.0 >= (budget_ms - 240.0):
                    break
                # Gate 3：检验内部整数列边界是否存在连续 1px 中性灰网格线（>=72% 纵向覆盖且 chroma<=24, ridge>=4.0）
                best_k = -1
                best_split_x = -1
                best_cov = 0.0
                sy0_s = max(0, cell.y + 4)
                sy1_s = min(fh, cell.y + cell.h - 4)
                if sy1_s - sy0_s < 20:
                    continue
                for k_col in range(1, cell.cols):
                    exp_x = cell.x + int(round(k_col * (cell.w / float(cell.cols))))
                    for cand_x in range(max(2, exp_x - 2), min(fw - 2, exp_x + 3)):
                        strip = bgr_frame[sy0_s:sy1_s, cand_x - 2 : cand_x + 3].astype(np.float32)
                        gray_s = 0.114 * strip[:, :, 0] + 0.587 * strip[:, :, 1] + 0.299 * strip[:, :, 2]
                        mid_bgr = strip[:, 2, :]
                        chroma_s = np.max(mid_bgr, axis=1) - np.min(mid_bgr, axis=1)
                        mid_g = gray_s[:, 2]
                        ridge_s = mid_g - 0.5 * (gray_s[:, 0] + gray_s[:, 4])
                        hit_mask = (mid_g >= 50.0) & (mid_g <= 145.0) & (chroma_s <= 26.0) & (ridge_s >= 4.0)
                        cov = float(np.mean(hit_mask))
                        if cov >= 0.72 and cov > best_cov:
                            best_cov = cov
                            best_k = k_col
                            best_split_x = cand_x
                if best_k <= 0 or best_split_x <= cell.x + 20 or best_split_x >= cell.x + cell.w - 20:
                    continue
                seam_tried += 1
                # Gate 4：双侧子格独立极速识别（零 DBNet），仅当左右子格均高置信命中且库内尺寸与子格匹配时才提交拆分！
                left_cell = GridCellBox(
                    x=cell.x,
                    y=cell.y,
                    w=best_split_x - cell.x,
                    h=cell.h,
                    cols=best_k,
                    rows=cell.rows,
                )
                right_cell = GridCellBox(
                    x=best_split_x,
                    y=cell.y,
                    w=(cell.x + cell.w) - best_split_x,
                    h=cell.h,
                    cols=cell.cols - best_k,
                    rows=cell.rows,
                )
                child_recs: list[tuple[RecognitionResult, np.ndarray]] = []
                both_ok = True
                for sub_c in (left_cell, right_cell):
                    sub_crop = bgr_frame[
                        max(0, sub_c.y) : min(fh, sub_c.y + sub_c.h),
                        max(0, sub_c.x) : min(fw, sub_c.x + sub_c.w),
                    ]
                    if sub_crop.size == 0 or sub_crop.shape[0] < 20 or sub_crop.shape[1] < 20:
                        both_ok = False
                        break
                    sub_vc = icon_index.match(sub_crop, sub_c.cols, sub_c.rows, top_k=8, check_rotation=True)
                    sub_rec, _, _, _ = self._finalize_cell_recognition(
                        cell=sub_c,
                        bgr_crop=sub_crop,
                        visual_cands=sub_vc,
                        allow_ocr=True,
                        allow_det_ocr=False,
                        allow_enhanced_ocr=False,
                        high_precision_mode=True,
                        q_embs=None,
                        icon_index=icon_index,
                        deep_index=deep_index,
                    )
                    sit = sub_rec.item
                    dim_ok = bool(
                        sit is not None
                        and (
                            (sit.width == sub_c.cols and sit.height == sub_c.rows)
                            or (sit.width == sub_c.rows and sit.height == sub_c.cols)
                        )
                    )
                    if sit is None or sub_rec.is_low_confidence or (not dim_ok):
                        both_ok = False
                        break
                    child_recs.append((sub_rec, sub_crop))
                if both_ok and len(child_recs) == 2:
                    results[idx_i] = child_recs[0][0]
                    valid_cells[idx_i] = (child_recs[0][0].cell, child_recs[0][1])
                    seam_recovered.append(child_recs[1])
            for s_rec, s_crop in seam_recovered:
                results.append(s_rec)
                valid_cells.append((s_rec.cell, s_crop))

        # 2.5) 识别后几何校验与超尺寸合并框反拆（区分竖放旋转枪械尺寸，避免误切合法竖置长枪！）
        extra_recovered: list[tuple[RecognitionResult, np.ndarray]] = []
        for idx_i, rec in enumerate(results):
            it = rec.item
            if it is None or rec.is_low_confidence or it.width <= 0 or it.height <= 0:
                continue
            cell = rec.cell
            # 跳过左侧 2×2 穿戴槽、2×1 臂带装备槽（1×1 臂带居中于 2×1 槽框）与可改装变长枪械（枪械装消音/枪托后合法变长）
            if (cell.cols == 2 and cell.rows == 2 and cell.x < equip_x_limit) or (
                cell.cols == 2 and cell.rows == 1 and "臂带" in it.name
            ):
                continue
            if "gun" in it.tags or "preset" in it.tags:
                # 兼容 90° 竖放旋转长枪（如 1×6 / 2×5 步枪/霰弹枪，其库内 width=5..6, height=1..2）
                exp_gun_rows = (
                    it.width if (cell.rows > cell.cols and it.width > it.height) else it.height
                )
                if cell.rows <= max(exp_gun_rows, 2) + 1:
                    continue
                dw, dh = cell.cols, min(cell.rows - 1, max(2, exp_gun_rows))
            else:
                # 若网格框面积或任一维度明显超出物品实际占格（如 2×10 Gunslinger 或 1×8 裁边 Scav背包），
                # 将物品框锚定在 OCR 所在的右上角 (dw, dh)
                dim_overflow = (
                    (cell.cols > max(it.width, it.height) + 1)
                    or (cell.rows > max(it.width, it.height) + 1)
                )
                if cell.cols * cell.rows <= it.width * it.height and not dim_overflow:
                    continue
                # 防止多格胸挂/头盔的切角框被误缩成 1×1 臂带/盔罩
                if (it.width * it.height) == 1 and any(k in it.name for k in ("臂带", "盔罩")):
                    continue
                # 选择与原框更贴合的正向或 90° 旋转占格（允许极端细长粘连框按上限截齐）
                fits_norm = it.width <= cell.cols and it.height <= cell.rows
                fits_rot = it.height <= cell.cols and it.width <= cell.rows
                if fits_norm or fits_rot:
                    if fits_norm and (not fits_rot or (cell.cols >= cell.rows) == (it.width >= it.height)):
                        dw, dh = it.width, it.height
                    else:
                        dw, dh = it.height, it.width
                elif dim_overflow:
                    dw = min(cell.cols, max(1, it.width))
                    dh = min(cell.rows, max(1, it.height))
                else:
                    continue

            cw_px = cell.w / float(max(1, cell.cols))
            ch_px = cell.h / float(max(1, cell.rows))
            new_w = max(12, int(round(dw * cw_px)))
            new_h = max(12, int(round(dh * ch_px)))
            new_x = max(cell.x, cell.x + cell.w - new_w)
            new_y = cell.y
            clamped_cell = GridCellBox(x=new_x, y=new_y, w=new_w, h=new_h, cols=dw, rows=dh)
            rec.cell = clamped_cell
            valid_cells[idx_i] = (clamped_cell, bgr_frame[new_y : min(fh, new_y + new_h), new_x : min(fw, new_x + new_w)])

            # 若下方露出剩余整行（如 5×4 拆出 5×2 武器箱后下方余 5×2；1×2 拆出 1×1 电线后下方余 1×1 紫外线灯泡），
            # 用极速 rec-only (allow_det_ocr=False) 补扫救回，耗时 < 8ms 不拖慢整帧！
            rem_rows = cell.rows - dh
            if rem_rows >= 1 and (time.perf_counter() - t0) * 1000.0 < (budget_ms - 180.0):
                ry0 = new_y + new_h
                ry1 = min(fh, cell.y + cell.h)
                rx0, rx1 = cell.x, min(fw, cell.x + cell.w)
                if (ry1 - ry0) >= 24 and (rx1 - rx0) >= 24:
                    rem_cell = GridCellBox(x=rx0, y=ry0, w=rx1 - rx0, h=ry1 - ry0, cols=cell.cols, rows=rem_rows)
                    rem_crop = bgr_frame[ry0:ry1, rx0:rx1]
                    rem_vc = icon_index.match(rem_crop, rem_cell.cols, rem_cell.rows, top_k=8, check_rotation=True)
                    rem_rec, _, _, _ = self._finalize_cell_recognition(
                        cell=rem_cell,
                        bgr_crop=rem_crop,
                        visual_cands=rem_vc,
                        allow_ocr=True,
                        allow_det_ocr=False,
                        allow_enhanced_ocr=False,
                        high_precision_mode=True,
                        q_embs=None,
                        icon_index=icon_index,
                        deep_index=deep_index,
                    )
                    if rem_rec.item is not None and not rem_rec.is_low_confidence:
                        # 若拆分残余框仍大于匹配物品尺寸（如 1×3 残余顶部匹配 1×1 炼乳），紧缩到精确物品格避免包住下方物品
                        r_it = rem_rec.item
                        if (
                            r_it.width > 0
                            and r_it.height > 0
                            and rem_cell.cols * rem_cell.rows > r_it.width * r_it.height
                            and rem_cell.cols >= r_it.width
                            and rem_cell.rows >= r_it.height
                        ):
                            rcw = rem_cell.w / float(max(1, rem_cell.cols))
                            rch = rem_cell.h / float(max(1, rem_cell.rows))
                            rnw = max(12, int(round(r_it.width * rcw)))
                            rnh = max(12, int(round(r_it.height * rch)))
                            rnx = max(rem_cell.x, rem_cell.x + rem_cell.w - rnw)
                            rny = rem_cell.y
                            rem_rec.cell = GridCellBox(x=rnx, y=rny, w=rnw, h=rnh, cols=r_it.width, rows=r_it.height)
                            rem_crop = bgr_frame[rny : min(fh, rny + rnh), rnx : min(fw, rnx + rnw)]
                        extra_recovered.append((rem_rec, rem_crop))

        for r_rec, r_crop in extra_recovered:
            results.append(r_rec)
            valid_cells.append((r_rec.cell, r_crop))

        # 读取所有已确认可堆叠物品（子弹/现金）的精确堆叠数量（复用同格缓存省去 ~65ms 重复推理）：
        # 现金堆叠（stack_max_size >= 1000，单帧仅 0~3 格，影响可达数百万卢布）最高优先级放行，避免被预算尾差截断为 stack=1 酿成 P0！
        stack_order = sorted(
            range(len(results)),
            key=lambda i: (
                0
                if (results[i].item is not None and results[i].item.stack_max_size >= 1000)
                else 1
            ),
        )
        for idx_i in stack_order:
            rec = results[idx_i]
            if (
                rec.item is None
                or rec.is_low_confidence
                or rec.item.stack_max_size <= 1
                or rec.stack_count > 1
                or not self.ocr.enabled
            ):
                continue
            is_curr = rec.item.stack_max_size >= 1000
            stack_deadline_ms = (budget_ms - 80.0) if is_curr else (budget_ms - 140.0)
            if (time.perf_counter() - t0) * 1000.0 >= stack_deadline_ms:
                continue
            c_box = valid_cells[idx_i][0]
            s_key = (c_box.x, c_box.y, c_box.w, c_box.h)
            cached_stk = self._active_stack_cache.get(s_key)
            if cached_stk is not None and 1 <= cached_stk <= rec.item.stack_max_size:
                rec.stack_count = cached_stk
            else:
                stk_crop = self._prepare_stack_crop(
                    bgr_frame, c_box, valid_cells[idx_i][1], rec.item.stack_max_size
                )
                stk_val = self.ocr.read_stack_count(
                    stk_crop, max_stack=rec.item.stack_max_size
                )
                self._active_stack_cache[s_key] = stk_val
                rec.stack_count = stk_val

        # 先读完数量，再复核同图或简称截断的钥匙。纯视觉兜底不能覆盖这里的拒识。
        t_keys = time.perf_counter()
        self._review_key_titles(results, valid_cells, icon_index, deep_index, single_visual)
        stage_ms["key_title"] += round((time.perf_counter() - t_keys) * 1000.0, 2)

        # 在数量和已有价签确定后复核滚动残格，避免挤占正常格与数量识别的预算。
        t_edges = time.perf_counter()
        if not confirmed_inspect_boxes and t_edges < self._active_budget_deadline_ts - 0.12:
            self._recover_visible_edges(
                bgr_frame, results, icon_index, min(t_edges + 0.055, self._active_budget_deadline_ts - 0.10),
            )
        stage_ms["visible_edges"] = round((time.perf_counter() - t_edges) * 1000.0, 2)
        results.extend(inspect_results)
        final_results = [self._guard_key_price_ambiguity(rec, icon_index) for rec in results]

        # 3) 若玩家把鼠标停在某件特殊改枪/未知物品上按 F2，同步执行一次悬停 Tooltip 全名精查转正
        if cursor_pos is not None and (time.perf_counter() - t0) * 1000.0 < (budget_ms - 20.0):
            self._maybe_refine_on_hover(
                bgr_frame=bgr_frame,
                results=final_results,
                cursor_pos=cursor_pos,
                cell_px=grid_out.cell_px,
                force=True,
                now=time.monotonic(),
            )

        stage_ms["post_split"] = round((time.perf_counter() - t_stage) * 1000.0 - stage_ms["visible_edges"], 2)
        stage_ms["ctc"] = round(self._active_ctc_ms, 2)
        stage_ms["lab"] = round(self._active_lab_ms, 2)

        tags: list[OverlayTag] = []
        for rec in final_results:
            tag = build_overlay_tag(rec, self.cfg.display)
            if tag is not None:
                tags.append(tag)

        region_summaries = compute_region_summaries(
            tags, self._active_grid_regions, self.cfg.display
        )

        return FrameOutput(
            inventory_open=True,
            cell_px=grid_out.cell_px,
            tags=tags,
            results=final_results,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            inspect_summaries=inspect_summaries,
            region_summaries=region_summaries,
            grid_regions=list(self._active_grid_regions),
            stage_ms=stage_ms,
            circuit_breakers=circuit_breakers,
        )

    def refine_locked_output_on_hover(
        self,
        bgr_frame: np.ndarray,
        locked_out: FrameOutput,
        cursor_pos: tuple[int, int] | None,
    ) -> bool:
        """快捷键锁屏状态下，鼠标驻留于未识别/低置信格时触发一次按需 Tooltip 精查并刷新价签（绝不覆盖高置信已标格）。"""
        if cursor_pos is None or not locked_out.results:
            return False
        # 挂单异步变化后，界面可能已隐藏了原先高置信的价格。锁屏线程也要允许在该格精查。
        before_ids = [(r.item.uid if r.item else None, r.is_low_confidence, r.matched_via) for r in locked_out.results]
        results = [self._guard_key_price_ambiguity(r) for r in locked_out.results]
        self._maybe_refine_on_hover(
            bgr_frame=bgr_frame,
            results=results,
            cursor_pos=cursor_pos,
            cell_px=locked_out.cell_px,
            force=False,
            now=time.monotonic(),
        )
        after_ids = [(r.item.uid if r.item else None, r.is_low_confidence, r.matched_via) for r in results]
        if after_ids == before_ids:
            return False
        locked_out.results = results
        new_tags: list[OverlayTag] = []
        for rec in locked_out.results:
            tag = build_overlay_tag(rec, self.cfg.display)
            if tag is not None:
                new_tags.append(tag)
        locked_out.tags = new_tags
        locked_out.region_summaries = compute_region_summaries(
            new_tags, locked_out.grid_regions, self.cfg.display
        )
        return True

    def _key_background_conflict(
        self,
        target: RecognitionResult,
        crop: np.ndarray,
        family: tuple[str, ...],
        colors: set[str],
        results: list[RecognitionResult],
        cells: list[tuple[GridCellBox, np.ndarray]],
    ) -> bool:
        """从同帧其他已认准的钥匙估计底色。明显冲突时拒绝原价，不能凭底色换价。"""
        observed = self._extract_cell_bg_lab(target.cell, crop)
        if target.item is None or observed is None:
            return False
        groups: dict[str, list[tuple[float, float]]] = {color: [] for color in colors}
        sources: dict[str, set[str]] = {color: set() for color in colors}
        for rec, (_, sample) in zip(results, cells, strict=True):
            item = rec.item
            if (
                item is None or item.uid in family or rec.is_low_confidence or rec.matched_via != "icon+ocr"
                or not {"keys", "key"}.intersection(item.tags) or (rec.cell.cols, rec.cell.rows) != (1, 1)
                or rec.cell.is_searching or not 0.80 <= rec.confidence <= 1.0 or not 0.90 <= rec.ocr_conf <= 1.0
            ):
                continue
            name, color = self._visible_key_label(item)
            if color not in colors or not name or name != normalize_text(rec.ocr_text):
                continue
            lab = self._extract_cell_bg_lab(rec.cell, sample)
            if lab is not None:
                groups[color].append((lab[1], lab[2]))
                sources[color].add(item.uid)
        distances = {}
        for color, samples in groups.items():
            if len(samples) < 3 or len(sources[color]) < 2:
                continue
            center = np.median(samples, axis=0)
            if np.median(np.linalg.norm(samples - center, axis=1)) <= 3.0:
                distances[color] = float(np.linalg.norm(observed[1:] - center))
        own = distances.get(self._visible_key_label(target.item)[1], 0.0)
        return own >= 8.0 and min(distances.values()) <= min(6.0, own / 2)

    def _review_key_titles(
        self,
        results: list[RecognitionResult],
        cells: list[tuple[GridCellBox, np.ndarray]],
        index: IconIndex,
        deep_index: DeepVisualIndex | None,
        visual: dict[tuple[int, int, int, int], list[VisualCandidate]],
    ) -> None:
        """高置信短词也可能只是另一把钥匙的前缀。仅在图文冲突时要求完整标题。"""
        keys: dict[str, tuple[ItemRecord, str]] | None = None
        reads = 0
        original = results.copy()
        for i, rec in enumerate(original):
            item = rec.item
            if (
                item is None or rec.matched_via != "icon+ocr" or rec.is_low_confidence
                or not {"key", "keys"}.intersection(item.tags) or item.best_price <= 0
                or (rec.cell.cols, rec.cell.rows) != (1, 1) or rec.cell.is_searching
                or rec.stack_count != 1 or rec.override_price or item.stack_max_size != 1
            ):
                continue
            title = self._visible_key_label(item)[0]
            text = normalize_text(rec.ocr_text)
            if not title:
                continue
            if keys is None:
                keys = {
                    uid: (other, self._visible_key_label(other)[0])
                    for uid in self.db.dim_candidate_uids(1, 1)
                    if (other := self.db.get(uid)) is not None and other.best_price > 0
                    and {"keys", "key"}.intersection(other.tags) and other.stack_max_size == 1
                    and (other.width, other.height) == (1, 1)
                }
            crop = cells[i][1]
            family = index.get_identical_icon_uids(item.uid, 1, 1)
            box = rec.cell
            candidates = visual.get((box.x, box.y, box.w, box.h))
            choices = []
            if text == title and len(title) >= 2:
                twins = [keys[u][0] for u in family if u in keys and keys[u][1] == title]
                if len(twins) > 1 and not self.fusion_matcher.is_price_consistent_set(twins):
                    colors = {self._visible_key_label(t)[1] for t in twins}
                    if len(colors) > 1 and self._key_background_conflict(rec, crop, family, colors, original, cells):
                        results[i] = replace(
                            rec, item=None, is_low_confidence=True, confidence=0.0,
                            matched_via="price_ambiguous", detail_text="",
                        )
                        continue
                # 完整短词与较长名称同时存在时，要求后者的图标也有独立优势。
                longer = [uid for uid, (_, name) in keys.items() if name != title and name.startswith(title)]
                if longer:
                    scores = index.score_specific_uids_detailed(crop, 1, 1, [item.uid, *longer])
                    if item.uid in scores and np.isfinite(scores[item.uid][0]):
                        for uid in longer:
                            margin = 0.03 if _large_price_gap(item, keys[uid][0]) else 0.08
                            minimum = max(0.80, scores[item.uid][0] + margin)
                            if uid in scores and minimum <= scores[uid][0] <= 1.0:
                                choices.append(keys[uid])
            elif text != title and len(family) > 1:
                siblings = [keys[u] for u in family if u in keys]
                # 中文短词可能只读出开头。若它仅支持另一件同图物品，融合分再高也要复核。
                word = len(text) >= 2 and all("\u4e00" <= c <= "\u9fff" for c in text)
                conflict = word and text not in title and any(name.startswith(text) for _, name in siblings)
                strong_ocr = 0.90 <= rec.ocr_conf <= 1.0
                # 清楚的英文字母不能只凭近似英文别名指向一个中文标题。
                unrelated_latin = (
                    strong_ocr and len(text) >= 2 and text.isascii() and text.isalpha()
                    and all("\u4e00" <= c <= "\u9fff" for c in title)
                    and text != normalize_text(item.en_short_name)
                )
                unique_prefix = (
                    word and strong_ocr and title.startswith(text)
                    and all(other.uid == item.uid or text not in name for other, name in siblings)
                )
                unreadable = (
                    len(text) < 2
                    or (rec.ocr_conf < 0.60 and (set(text).isdisjoint(title) or (text.isascii() and not title.isascii())))
                    or (not unique_prefix and not any(c.isdigit() for c in title) and fuzz.ratio(text, title) < 60)
                )
                prefix = partial_key_prefix(title, text)
                missing_number = prefix and any(
                    name.startswith(prefix) and _large_price_gap(item, other) for other, name in siblings
                )
                # 末位竖笔容易与数字 1 混淆。它只能触发复核，不能据此选中另一个编号。
                digit_conflict = (
                    len(text) == len(title) >= 3 and text[:-1] == title[:-1]
                    and text[-1] in "ilt" and title[-1].isdigit() and title[-1] != "1"
                    and not any(c.isdigit() for c in title[:-1])
                    and any(name == title[:-1] + "1" for _, name in siblings)
                )
                if conflict or unrelated_latin or digit_conflict or (
                    rec.confidence < 0.85 and (unreadable or missing_number)
                ):
                    choices = siblings
            # 模糊标题与明显异价的图标冲突时，不让很高的文字分掩盖原始图标的优势。
            # 完整词也可能读错。文字或融合分偏低时，仍须有明显的图标冲突才复核。
            weak_match = rec.confidence < 0.75 or (text == title and rec.ocr_conf < 0.75)
            if not choices and (text != title or weak_match):
                if candidates is None:
                    candidates = index.match(crop, 1, 1)
                if candidates and candidates[0].uid not in family and 0.80 <= candidates[0].score <= 1.0:
                    top = candidates[0]
                    peers = index.get_identical_icon_uids(top.uid, 1, 1)
                    rivals = [keys[u] for u in peers if u in keys]
                    far_price = any(_large_price_gap(item, alt) for alt, _ in rivals)
                    risky = text != title and far_price
                    if rivals and (risky or weak_match):
                        own = index.score_specific_uids_detailed(crop, 1, 1, [item.uid]).get(item.uid)
                        margin = 0.03 if risky else VISIBLE_MIN_MARGIN
                        if own and np.isfinite(own[0]) and top.score - own[0] >= margin:
                            # 同色近似图标可能轮廓更像另一件。仅保留已有完整图文匹配，
                            # 任何一个备选价差过大时仍需复读，不根据颜色另选物品。
                            if not (text == title and not far_price and own[0] >= 0.72 and 0.88 <= own[1] <= 1.0):
                                choices = rivals
            others = [candidate for candidate, _ in choices if candidate.uid != item.uid]
            if not others or self.fusion_matcher.is_price_consistent_set([item, *others]):
                continue
            results[i] = replace(
                rec, item=None, is_low_confidence=True, confidence=0.0, matched_via="price_ambiguous",
                detail_text="", override_price=0,
            )
            if (
                reads >= 4 or not self.ocr.enabled or not hasattr(self.ocr, "read_short_name_from_box_with_probs")
                or (self._active_budget_deadline_ts > 0 and time.perf_counter() >= self._active_budget_deadline_ts - 0.12)
                or crop.ndim != 3 or min(crop.shape[:2]) < 20
            ):
                continue
            reads += 1
            strip = self._key_title_strip(crop, 0.04, 0.21)
            full, conf, probs = self.ocr.read_short_name_from_box_with_probs(
                strip, (0, 0, strip.shape[1], strip.shape[0]), allow_inv_pass=False,
            )
            name = normalize_text(full)
            if not 0.85 <= conf <= 1.0 or len(name) < 2 or probs is None:
                continue
            exact = [candidate for candidate, label in choices if label == name]
            if len(exact) != 1:
                continue
            check = self._fuse_visual_and_shortname(
                cell=rec.cell, bgr_crop=crop, visual_cands=candidates or index.match(crop, 1, 1),
                ocr_text=full, ocr_conf=conf, rec_probs=probs, icon_index=index, deep_index=deep_index,
            )
            if (
                check is not None and check.matched_via == "icon+ocr" and not check.is_low_confidence
                and check.item is not None and check.item.uid == exact[0].uid
            ):
                results[i] = self._guard_key_price_ambiguity(check, index)

    @staticmethod
    def _key_title_strip(crop: np.ndarray, left: float, bottom: float) -> np.ndarray:
        """压暗彩色底纹，保留右上角的浅灰字。"""
        h, w = crop.shape[:2]
        roi = crop[1:max(7, round(h * bottom)), round(w * left):w - 1]
        low = roi.min(axis=2)
        gray = cv2.subtract(low, roi.max(axis=2) - low)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _confirm_key_evidence(
        self,
        current: RecognitionResult,
        crop: np.ndarray,
        candidates: list[VisualCandidate],
        *,
        icon_index: IconIndex,
        deep_index: DeepVisualIndex | None,
        q_embs: tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None,
    ) -> tuple[RecognitionResult, bool]:
        """编号缺失或整格与裁边结果矛盾时，仅重读一次原物品格。"""
        it, cell = current.item, current.cell
        if (
            it is None or current.is_low_confidence or not self.ocr.enabled
            or not hasattr(self.ocr, "read_short_name_with_probs") or not candidates
            or current.override_price or current.stack_count > 1 or cell.is_searching
        ):
            return current, False

        unshifted = None
        if current.matched_via == "icon+ocr" and (cell.cols, cell.rows) == (1, 1):
            if key_number_evidence(it, current.ocr_text) != 0:
                return current, False
        elif current.matched_via == "icon" and cell.cols * cell.rows == 2:
            # 相似长条物资经局部位移裁剪后可能只剩相同的主体。两个候选必须都有
            # 充分的视觉证据，且原框与标题独立指向同一个备选。
            allowed = {"barter", "keys", "key"}
            if (
                not allowed.intersection(it.tags) or len(candidates) < 2 or candidates[0].uid != it.uid
                or candidates[0].has_visual_twin or candidates[1].has_visual_twin or candidates[1].score < 0.72
            ):
                return current, False
            other = self.db.get(candidates[1].uid)
            if other is None or not allowed.intersection(other.tags) or other.stack_max_size != 1:
                return current, False
            original = icon_index.match_batch([(crop, cell.cols, cell.rows)], top_k=2, multi_shift=False)[0]
            if len(original) < 2 or original[0].uid != other.uid or original[0].score < 0.72:
                return current, False
            unshifted = original[0].uid
            if original[0].score - original[1].score < 0.08 or original[0].has_visual_twin:
                return current, False
        else:
            return current, False

        text, conf, probs = self.ocr.read_short_name_with_probs(
            crop, cols=cell.cols, rows=cell.rows, allow_det_fallback=False, allow_inv_pass=False,
        )
        if not text or not 0.85 <= conf <= 1.0 or probs is None:
            return current, True
        check = self._fuse_visual_and_shortname(
            cell=cell, bgr_crop=crop, visual_cands=candidates,
            ocr_text=text, ocr_conf=conf, rec_probs=probs, q_embs=q_embs,
            icon_index=icon_index, deep_index=deep_index,
        )
        if check is None or check.item is None or check.is_low_confidence or check.matched_via != "icon+ocr":
            return current, True
        alt = check.item
        if alt.best_price <= 0 or alt.stack_max_size != 1:
            return current, True
        if unshifted is not None:
            if alt.uid != unshifted or normalize_text(text) not in (
                normalize_text(alt.short_name), normalize_text(alt.en_short_name),
            ):
                return current, True
        elif (
            key_number_evidence(alt, current.ocr_text) != 0
            or not key_number_evidence(alt, text)
            # 两个编号只在形近字符处不同，重读的数字仍支持原物品，不能据此换价。
            or (alt.uid != it.uid and key_number_evidence(it, text))
            or check.confidence < current.confidence
        ):
            return current, True
        return self._guard_key_price_ambiguity(check, icon_index), True

    def _try_recover_key_title(
        self,
        current: RecognitionResult,
        bgr_crop: np.ndarray,
        visual_cands: list[VisualCandidate],
        *,
        icon_index: IconIndex,
        deep_index: DeepVisualIndex | None,
        q_embs: tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None,
    ) -> tuple[RecognitionResult, bool]:
        """颜色/轮廓只触发重读；完整文本和原融合共同决定是否展示，不凭颜色选价。"""
        cell = current.cell
        if (
            not current.is_low_confidence or current.matched_via not in ("unknown", "icon")
            or (current.matched_via == "unknown" and current.item is not None)
            or current.override_price or current.stack_count > 1 or cell.is_searching
            or not self.ocr.enabled or not visual_cands
            or (cell.cols, cell.rows) != (1, 1)
            or bgr_crop is None or bgr_crop.ndim != 3 or min(bgr_crop.shape[:2]) < 20
            or not hasattr(self.ocr, "read_short_name_from_box_with_probs")
        ):
            return current, False
        ref = self._active_cell_px
        if ref <= 20 or min(cell.w, cell.h) < ref * 0.94 or max(cell.w, cell.h) > ref * 1.08:
            return current, False
        top = visual_cands[0]
        item = self.db.get(top.uid)
        if (
            item is None or not any(t in ("keys", "key") for t in item.tags)
            or (current.item is not None and current.item.uid != top.uid)
            or item.best_price <= 0 or (item.width, item.height) != (1, 1)
            or not np.isfinite(top.score)
            or top.score < max(0.80, self.cfg.vision.fused_confidence) or top.has_visual_twin
        ):
            return current, False
        names = {normalize_text(item.short_name), normalize_text(item.en_short_name)} - {""}
        old_text = normalize_text(current.ocr_text)
        if len(old_text) >= 2 and current.ocr_conf >= 0.90 and old_text not in names:
            return current, False
        observed = self._extract_fg_color_stats(bgr_crop)
        template = icon_index.get_fg_color_stats(item.uid, False)
        if (
            observed is None or template is None
            or not np.all(np.isfinite(observed)) or not np.all(np.isfinite(template))
            or observed[3] < 35 or template[3] < 35
            or abs(observed[1] - template[1]) > 12 or abs(observed[2] - template[2]) > 12
        ):
            return current, False
        details = icon_index.score_specific_uids_detailed(bgr_crop, 1, 1, [item.uid])
        combined, color, edge = details.get(item.uid, (0.0, 0.0, 0.0))
        if not np.all(np.isfinite((combined, color, edge))) or combined < 0.93 or color < 0.88 or edge < 0.88:
            return current, False
        attempted = False
        # 先读较宽的顶栏，再用稍高的窄框保留汉字底部笔画。
        for left, bottom in ((0.50, 0.18), (0.58, 0.20)):
            if self._active_budget_deadline_ts > 0 and time.perf_counter() >= self._active_budget_deadline_ts - 0.12:
                break
            strip = self._key_title_strip(bgr_crop, left, bottom)
            attempted = True
            text, conf, probs = self.ocr.read_short_name_from_box_with_probs(
                strip, (0, 0, strip.shape[1], strip.shape[0]), allow_inv_pass=False,
            )
            norm = normalize_text(text)
            if not np.isfinite(conf) or conf < 0.85 or len(norm) < 2:
                continue
            if norm not in names:
                return replace(
                    current, item=None, matched_via="price_ambiguous", ocr_text=text, ocr_conf=conf,
                ), attempted
            fused = self._fuse_visual_and_shortname(
                cell=cell, bgr_crop=bgr_crop, visual_cands=visual_cands,
                ocr_text=text, ocr_conf=conf, rec_probs=probs, q_embs=q_embs,
                icon_index=icon_index, deep_index=deep_index,
            )
            if fused is not None and fused.matched_via in _PROTECTED_REJECT_MODES:
                return fused, attempted
            if fused is not None and fused.item is not None and fused.item.uid == item.uid and not fused.is_low_confidence:
                return self._guard_key_price_ambiguity(fused, icon_index), attempted
            # 原融合拒识（包括近色/同图价格歧义）不能靠再次重读绕过。
            return current, attempted
        return current, attempted

    def _fallback_visual_decision(
        self,
        cell: GridCellBox,
        visual_cands: list[VisualCandidate],
        ocr_text: str,
        ocr_conf: float,
    ) -> RecognitionResult:
        """无有效 OCR 融合命中时的严格纯视觉兜底判定（杜绝空槽误标与 OCR 矛盾假大红）。"""
        vcfg = self.cfg.vision
        top1: VisualCandidate | None = visual_cands[0] if visual_cands else None
        top2: VisualCandidate | None = visual_cands[1] if len(visual_cands) > 1 else None
        margin = (top1.score - top2.score) if (top1 is not None and top2 is not None) else 1.0
        area_cells = cell.cols * cell.rows

        if top1 is None or top1.score < vcfg.low_confidence_floor:
            return RecognitionResult(
                cell=cell,
                item=None,
                confidence=top1.score if top1 else 0.0,
                is_low_confidence=True,
                matched_via="unknown",
                ocr_text=ocr_text,
            )

        item = self._prefer_weapon_preset(self.db.get(top1.uid), cell)
        is_cross_dim_2x2 = (
            cell.cols == 2
            and cell.rows == 2
            and item is not None
            and (item.width != 2 or item.height != 2)
        )
        if is_cross_dim_2x2 and top1.score < 0.62:
            return RecognitionResult(
                cell=cell,
                item=None,
                confidence=top1.score,
                is_low_confidence=True,
                matched_via="unknown",
                ocr_text=ocr_text,
            )

        is_clipped_1x1 = (
            cell.cols == 1
            and cell.rows == 1
            and min(cell.w, cell.h) / float(max(1, max(cell.w, cell.h))) < 0.90
        )
        top2_item = self.db.get(visual_cands[1].uid) if len(visual_cands) >= 2 else None
        is_dogtag_hit = is_dogtag_item(item) and (
            top1.score >= 0.78
            or (
                is_clipped_1x1
                and top1.score >= 0.58
                and (margin >= 0.08 or (top2_item is not None and is_dogtag_item(top2_item)))
            )
        )
        # Step 4B-4 空 OCR 纯视觉高价安全护栏：无文本证实下严禁对易混细长配件/枪管/钥匙/弹药盲猜 >=10 万高价
        if is_pure_visual_high_value_blocked(item, top1, margin, ocr_text):
            return RecognitionResult(
                cell=cell,
                item=None,
                confidence=min(0.995, float(top1.score)),
                is_low_confidence=True,
                matched_via="unknown",
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
            )
        ultra_strong_visual = (not top1.has_visual_twin) and top1.score >= 0.85 and margin >= 0.10
        meaningful_ocr = "".join(
            ch for ch in ocr_text if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff")
        )
        has_cjk_ocr = any("\u4e00" <= ch <= "\u9fff" for ch in meaningful_ocr)
        ocr_contradicts = (
            (len(meaningful_ocr) >= 2 or (has_cjk_ocr and len(meaningful_ocr) == 1))
            and (not is_dogtag_hit)
            and (not ultra_strong_visual)
        )
        strong_ocr_contradicts = (
            (len(meaningful_ocr) >= 3 and ocr_conf >= 0.72)
            and (not is_dogtag_hit)
            and (not ultra_strong_visual)
            and not (top1.score >= 0.62 and margin >= 0.14)
        )
        high_price_item = item is not None and item.best_price >= 100_000
        has_real_silhouette = top1.edge_score >= 0.28 or top1.score >= 0.82
        big_item_pass = (
            area_cells >= 4
            and margin >= 0.14
            and has_real_silhouette
            and (
                (not high_price_item and top1.score >= max(0.60, vcfg.fused_confidence))
                or (high_price_item and top1.score >= max(0.76, vcfg.fused_confidence))
            )
        )
        small_pure_pass = (
            has_real_silhouette
            and margin >= 0.06
            and (
                (not high_price_item and top1.score >= max(vcfg.fused_confidence, 0.70))
                or (high_price_item and top1.score >= max(vcfg.fused_confidence, 0.78))
            )
        )
        dominant_non_twin = (
            is_dogtag_hit
            or ultra_strong_visual
            or (
                (not top1.has_visual_twin)
                and (not ocr_contradicts)
                and (small_pure_pass or big_item_pass)
            )
        )
        clamped_score = min(0.995, float(top1.score))
        is_low = (not dominant_non_twin) or (clamped_score < vcfg.fused_confidence)
        suppress_item = strong_ocr_contradicts or (
            is_low
            and item is not None
            and item.best_price >= 100_000
            and (top1.has_visual_twin or top1.score < 0.62)
        )
        return RecognitionResult(
            cell=cell,
            item=None if suppress_item else item,
            confidence=clamped_score,
            is_low_confidence=is_low,
            matched_via="unknown" if suppress_item else "icon",
            ocr_text=ocr_text,
            ocr_conf=ocr_conf,
        )

    def _merge_pixel_and_deep_candidates(
        self,
        cell: GridCellBox,
        bgr_crop: np.ndarray,
        pixel_cands: list[VisualCandidate],
        deep_map: dict[str, tuple[float, bool]],
        q_embs: tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None = None,
        icon_index: IconIndex | None = None,
        deep_index: DeepVisualIndex | None = None,
    ) -> list[VisualCandidate]:
        """三路融合核心：将 DINOv2 深度语义向量与平移容错像素 ZNCC 候选统一重排（零重复 ONNX 推理）。"""
        i_idx = icon_index if icon_index is not None else self.icon_index
        d_idx = deep_index if deep_index is not None else self.deep_index
        pix_by_uid = {c.uid: c for c in pixel_cands}
        # 对 DINOv2 新捞出的同尺寸候选，用平移容错像素匹配补算其精确色度/轮廓分
        extra_deep_uids = [u for u in deep_map if u not in pix_by_uid]
        extra_pix_scores = (
            i_idx.score_specific_uids(
                bgr_crop, cols=cell.cols, rows=cell.rows, uids=extra_deep_uids
            )
            if extra_deep_uids
            else {}
        )
        # 复用已算好的 q_embs 做 0.01ms 内存点积，绝不重复跑 DINOv2 ONNX！
        missing_deep_uids = [c.uid for c in pixel_cands[:6] if c.uid not in deep_map]
        extra_deep_scores = (
            d_idx.score_specific_uids_from_emb(
                q_embs, cols=cell.cols, rows=cell.rows, uids=missing_deep_uids
            )
            if (missing_deep_uids and q_embs is not None and d_idx is not None and d_idx.enabled)
            else {}
        )

        all_uids = list(dict.fromkeys([*pix_by_uid.keys(), *deep_map.keys()]))
        merged: list[VisualCandidate] = []
        is_2x2 = cell.cols == 2 and cell.rows == 2
        deep_sorted = sorted(deep_map.items(), key=lambda kv: kv[1][0], reverse=True)
        deep_top1_uid = deep_sorted[0][0] if deep_sorted else ""
        deep_top1_sc = float(deep_sorted[0][1][0]) if deep_sorted else 0.0
        deep_top2_sc = float(deep_sorted[1][1][0]) if len(deep_sorted) >= 2 else 0.0
        pix_top1_uid = pixel_cands[0].uid if pixel_cands else ""

        for uid in all_uids:
            pc = pix_by_uid.get(uid)
            pix_sc = pc.score if pc is not None else extra_pix_scores.get(uid, 0.0)
            d_entry = deep_map.get(uid)
            deep_sc = d_entry[0] if d_entry is not None else extra_deep_scores.get(uid, 0.0)
            rotated = pc.rotated if pc is not None else (d_entry[1] if d_entry is not None else False)

            if pc is not None:
                has_twin, twin_uids = pc.has_visual_twin, pc.twin_uids
            else:
                has_twin, twin_uids = i_idx.get_twin_info(uid, cell.cols, cell.rows)

            item = self.db.get(uid)
            is_cross_dim_equip = (
                is_2x2
                and item is not None
                and (item.width != 2 or item.height != 2)
                and pix_sc <= 0.0
            )
            if is_cross_dim_equip:
                # 2×2 穿戴槽大件适度折算（0.86x），杜绝空格轮廓或 0₽ Gamma 误命中穿戴桶！
                fused = float(deep_sc * 0.86)
            elif pix_sc > 0.0 and deep_sc > 0.0:
                # 两者共振时加权融合；像素分极高时保留色度主导权，防止同形异色（如 MAS Grey vs Goons）被纯语义覆盖
                fused = 0.48 * deep_sc + 0.52 * pix_sc
                if pix_sc >= 0.84 and deep_sc >= 0.60:
                    fused = max(fused, 0.64 * pix_sc + 0.36 * deep_sc)
                # 双模型共识提权：当多格旋转/遮挡物同时被 DINOv2 (>=0.70, margin>=0.06) 与像素图标索引 (>=0.52)
                # 共同锁定为第一名且无视觉孪生时，直接达到纯视觉高置信放行线！
                if (
                    (not has_twin)
                    and cell.cols * cell.rows >= 2
                    and uid == deep_top1_uid
                    and uid == pix_top1_uid
                    and deep_top1_sc >= 0.70
                    and (deep_top1_sc - deep_top2_sc) >= 0.06
                    and pix_sc >= 0.52
                ):
                    fused = max(fused, 0.785)
            elif deep_sc > 0.0:
                fused = 0.78 * deep_sc
            else:
                fused = pix_sc

            merged.append(
                VisualCandidate(
                    uid=uid,
                    score=float(fused),
                    color_score=pc.color_score if pc is not None else float(deep_sc),
                    edge_score=pc.edge_score if pc is not None else float(deep_sc),
                    rotated=rotated,
                    has_visual_twin=has_twin,
                    twin_uids=twin_uids,
                )
            )
        merged.sort(key=lambda c: c.score, reverse=True)
        return merged[:10]

    @staticmethod
    def _is_dogtag_item(item: ItemRecord | None) -> bool:
        if item is None:
            return False
        return (
            "狗牌" in item.name
            or "dogtag" in item.name.lower()
            or "dogtag" in item.en_name.lower()
        )

    @staticmethod
    def _prepare_stack_crop(
        bgr_frame: np.ndarray,
        c_box: GridCellBox,
        cell_crop: np.ndarray,
        stack_max_size: int,
    ) -> np.ndarray:
        """窄口袋（如 2K/1080p 右缘偏窄 1×1 弹药格）读取堆叠数时向右补齐至 1.0*h，避免截断末位数字。"""
        fh, fw = bgr_frame.shape[:2]
        if (
            c_box.cols == 1
            and c_box.rows == 1
            and stack_max_size < 1000
            and c_box.w < int(round(c_box.h * 0.90))
            and c_box.x + c_box.h <= fw
        ):
            return bgr_frame[c_box.y : min(fh, c_box.y + c_box.h), c_box.x : min(fw, c_box.x + c_box.h)]
        return cell_crop

    def _can_skip_ocr_visual(
        self,
        cell: GridCellBox,
        visual_cands: list[VisualCandidate],
    ) -> bool:
        """判断当前格是否满足纯视觉极高置信度直通（与 `_finalize_cell_recognition` 情况 1 完全同源）。"""
        vcfg = self.cfg.vision
        top1: VisualCandidate | None = visual_cands[0] if visual_cands else None
        top2: VisualCandidate | None = visual_cands[1] if len(visual_cands) > 1 else None
        margin = (top1.score - top2.score) if (top1 is not None and top2 is not None) else 1.0
        area_cells = cell.cols * cell.rows
        min_skip_base = max(vcfg.icon_high_confidence, vcfg.fused_confidence)
        if top1 is None or top1.has_visual_twin or top1.score < min_skip_base:
            return False
        if area_cells == 1:
            can_skip = top1.score >= max(0.87, min_skip_base) and margin >= 0.08
        elif cell.cols == 2 and cell.rows == 2:
            can_skip = top1.score >= max(0.86, min_skip_base) and margin >= 0.08
        elif area_cells >= 4:
            can_skip = (
                (top1.score >= max(0.78, min_skip_base) and margin >= 0.06)
                or (top1.score >= max(0.72, min_skip_base) and margin >= 0.12)
            )
        else:
            can_skip = top1.score >= max(0.84, min_skip_base) and margin >= 0.07
        if not can_skip:
            return False
        item = self._prefer_weapon_preset(self.db.get(top1.uid), cell)
        return not is_pure_visual_high_value_blocked(item, top1, margin, "")

    def _finalize_cell_recognition(
        self,
        cell: GridCellBox,
        bgr_crop: np.ndarray,
        visual_cands: list[VisualCandidate],
        allow_ocr: bool = True,
        allow_det_ocr: bool = True,
        allow_enhanced_ocr: bool = False,
        high_precision_mode: bool = False,
        q_embs: tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None = None,
        icon_index: IconIndex | None = None,
        deep_index: DeepVisualIndex | None = None,
        allow_inv_ocr: bool = True,
        live_reads: LiveOcrCache | None = None,
    ) -> tuple[RecognitionResult, bool, bool, bool]:
        """三路融合决策（DINOv2 + 像素 ZNCC + 双语 DBNet OCR），返回 (result, did_ocr, did_det, defer_cache)。"""
        vcfg = self.cfg.vision
        top1: VisualCandidate | None = visual_cands[0] if visual_cands else None
        if top1 is not None and self._can_skip_ocr_visual(cell, visual_cands):
            item = self._prefer_weapon_preset(self.db.get(top1.uid), cell)
            clamped_v = min(0.995, float(top1.score))
            return (
                RecognitionResult(
                    cell=cell,
                    item=item,
                    confidence=clamped_v,
                    is_low_confidence=clamped_v < vcfg.fused_confidence,
                    matched_via="icon",
                ),
                False,
                False,
                False,
            )

        # 情况 2：同外观家族（钥匙/弹药/针剂）或视觉分数不足 -> 先跑 5ms rec-only 极速融合，
        # 仅当快速路径置信度不足、过短、命中 0₽ 非安全箱克隆或未命中高置信度词库项时，才升级 DBNet det+rec 精读！
        ocr_text = ""
        ocr_conf = 0.0
        rec_probs: np.ndarray | None = None
        did_ocr = False
        did_det = False
        cell_key = (cell.x, cell.y, cell.w, cell.h)
        cached_direct = self._active_direct_sn_ocr_cache.get(cell_key)
        sn_box = self._active_sn_box_map.get(cell_key)
        direct_key = None
        if live_reads is not None and sn_box is not None and self._active_frame is not None:
            tight = OcrEngine._crop_direct_shortname_tight(self._active_frame, sn_box, cell_box=cell_key)
            if tight is not None:
                direct_key = live_reads.key(tight, int(allow_inv_ocr))
                cached_direct = live_reads.get(direct_key)
        if (allow_ocr or cached_direct is not None) and self.ocr.enabled:
            if hasattr(self.ocr, "pop_last_rec_probs"):
                self.ocr.pop_last_rec_probs()
            used_direct_box = False
            if cached_direct is not None:
                ocr_text, ocr_conf, rec_probs = cached_direct
                used_direct_box = bool(ocr_text and ocr_conf >= 0.50)
            elif (
                allow_ocr
                and sn_box is not None
                and self._active_frame is not None
                and hasattr(self.ocr, "read_short_name_from_box_with_probs")
            ):
                try:
                    ocr_text, ocr_conf, rec_probs = self.ocr.read_short_name_from_box_with_probs(
                        self._active_frame,
                        sn_box,
                        allow_inv_pass=allow_inv_ocr,
                        cell_box=cell_key,
                    )
                except TypeError:
                    ocr_text, ocr_conf, rec_probs = self.ocr.read_short_name_from_box_with_probs(
                        self._active_frame,
                        sn_box,
                        allow_inv_pass=allow_inv_ocr,
                    )
                used_direct_box = bool(ocr_text and ocr_conf >= 0.50)
                if used_direct_box and live_reads is not None and direct_key is not None:
                    live_reads.store(direct_key, (ocr_text, ocr_conf, rec_probs))
            if (not used_direct_box) and allow_ocr:
                try:
                    fb_text, fb_conf = self.ocr.read_short_name(
                        bgr_crop,
                        cols=cell.cols,
                        rows=cell.rows,
                        allow_det_fallback=False,
                        allow_inv_pass=allow_inv_ocr,
                    )
                except TypeError:
                    fb_text, fb_conf = self.ocr.read_short_name(
                        bgr_crop, cols=cell.cols, rows=cell.rows
                    )
                fb_probs = (
                    self.ocr.pop_last_rec_probs()
                    if hasattr(self.ocr, "pop_last_rec_probs")
                    else None
                )
                if fb_text and (not ocr_text or fb_conf > ocr_conf + 0.03):
                    ocr_text, ocr_conf, rec_probs = fb_text, fb_conf, fb_probs
            self._last_cell_rec_probs = rec_probs
            self._last_cell_used_direct_sn = used_direct_box
            did_ocr = live_reads is None or cached_direct is None
            fused: RecognitionResult | None = None
            if ocr_text:
                fused = self._fuse_visual_and_shortname(
                    cell=cell,
                    bgr_crop=bgr_crop,
                    visual_cands=visual_cands,
                    ocr_text=ocr_text,
                    ocr_conf=ocr_conf,
                    q_embs=q_embs,
                    icon_index=icon_index,
                    deep_index=deep_index,
                    rec_probs=rec_probs,
                )
                norm_ocr = normalize_text(ocr_text)
                has_cjk_fast = any("\u4e00" <= ch <= "\u9fff" for ch in norm_ocr)
                min_fast_conf = 0.70 if high_precision_mode else 0.85
                is_valid_fast_hit = (
                    fused is not None
                    and not fused.is_low_confidence
                    and ocr_conf >= min_fast_conf
                    and (has_cjk_fast or len(norm_ocr) >= 2)
                    and fused.item is not None
                    and (fused.item.best_price > 0 or "安全箱" in fused.item.name)
                )
                if is_valid_fast_hit:
                    return fused, did_ocr, False, False

            # 快速 rec-only 未达稳健直通标准 -> 按帧内 DBNet 预算升级精读（超预算则延后到下一静态帧，防卡顿！）
            top1_item_pre = self.db.get(top1.uid) if top1 is not None else None
            skip_det_for_dogtag = (
                top1 is not None
                and top1.score >= 0.80
                and self._is_dogtag_item(top1_item_pre)
            )
            if (not skip_det_for_dogtag) and hasattr(self.ocr, "read_short_name_precise"):
                precise_key = live_reads.key(bgr_crop, cell.cols, cell.rows) if live_reads is not None else None
                precise = live_reads.get(precise_key) if live_reads is not None and precise_key is not None else None
                if not allow_det_ocr and precise is None:
                    # 已有低风险快速命中或明确拦截先保留，未锁死的延迟到下一帧再跑 DBNet 精读
                    provisional = (
                        fused
                        if (
                            fused is not None
                            and (
                                fused.matched_via in _PROTECTED_REJECT_MODES
                                or (fused.item is not None and fused.item.best_price < 100_000)
                            )
                        )
                        else RecognitionResult(
                            cell=cell,
                            item=None,
                            confidence=top1.score if top1 else 0.0,
                            is_low_confidence=True,
                            matched_via="icon",
                            ocr_text=ocr_text,
                            ocr_conf=ocr_conf,
                        )
                    )
                    provisional.ocr_conf = ocr_conf
                    return provisional, did_ocr, False, True

                if precise is None:
                    det_text, det_conf = self.ocr.read_short_name_precise(
                        bgr_crop, cols=cell.cols, rows=cell.rows
                    )
                    did_det = True
                    if live_reads is not None and precise_key is not None:
                        live_reads.store(precise_key, (det_text, det_conf, None))
                else:
                    det_text, det_conf, _ = precise
                if det_text and det_text != ocr_text:
                    has_v_twin_s2 = bool(visual_cands and visual_cands[0].has_visual_twin)
                    allow_reject_ovr = (
                        fused is None
                        or fused.matched_via not in _PROTECTED_REJECT_MODES
                        or (
                            fused.matched_via in ("ctc_ambiguous", "price_ambiguous", "ambiguous_clipped")
                            and normalize_text(det_text) != normalize_text(ocr_text)
                            and det_conf >= 0.92
                            and ocr_conf < 0.72
                            and not has_v_twin_s2
                        )
                    )
                    if allow_reject_ovr:
                        det_fused = self._fuse_visual_and_shortname(
                            cell=cell,
                            bgr_crop=bgr_crop,
                            visual_cands=visual_cands,
                            ocr_text=det_text,
                            ocr_conf=det_conf,
                            q_embs=q_embs,
                            icon_index=icon_index,
                            deep_index=deep_index,
                        )
                        if det_fused is not None and (
                            det_fused.matched_via in _PROTECTED_REJECT_MODES
                            or fused is None
                            or (fused.item is not None and fused.item.best_price == 0 and det_fused.item is not None and det_fused.item.best_price > 0)
                            or (not det_fused.is_low_confidence and fused.is_low_confidence)
                            or det_fused.confidence > fused.confidence
                        ):
                            fused = det_fused
                    if det_conf >= ocr_conf:
                        ocr_text, ocr_conf = det_text, det_conf

            # 第三阶段增强精读（仅快捷键高精度快照模式，针对顽固淡字/宽枪格）
            if (
                allow_enhanced_ocr
                and (not skip_det_for_dogtag)
                and (fused is None or fused.is_low_confidence)
                and (fused is None or fused.matched_via not in _PROTECTED_REJECT_MODES)
                and hasattr(self.ocr, "read_short_name_enhanced")
            ):
                enh_text, enh_conf = self.ocr.read_short_name_enhanced(
                    bgr_crop, cols=cell.cols, rows=cell.rows
                )
                if enh_text and enh_text != ocr_text:
                    enh_fused = self._fuse_visual_and_shortname(
                        cell=cell,
                        bgr_crop=bgr_crop,
                        visual_cands=visual_cands,
                        ocr_text=enh_text,
                        ocr_conf=enh_conf,
                        q_embs=q_embs,
                        icon_index=icon_index,
                        deep_index=deep_index,
                    )
                    if enh_fused is not None and (
                        fused is None
                        or (not enh_fused.is_low_confidence and fused.is_low_confidence)
                        or enh_fused.confidence > fused.confidence
                    ):
                        fused = enh_fused
                    if enh_conf >= ocr_conf:
                        ocr_text, ocr_conf = enh_text, enh_conf

            if fused is not None:
                return fused, did_ocr, did_det, False
        elif not allow_ocr and self.ocr.enabled:
            # 本帧 OCR 预算已满：仅对非视觉孪生且非高价误报风险物品先给初估，留待下一帧渐进补跑 OCR
            cand_item = (
                self._prefer_weapon_preset(self.db.get(top1.uid), cell)
                if (top1 is not None and top1.score >= vcfg.low_confidence_floor)
                else None
            )
            if cand_item is not None and (
                (top1 is not None and top1.has_visual_twin and cand_item.best_price >= 100_000)
                or (top1 is not None and top1.score < 0.55 and cand_item.best_price >= 100_000)
            ):
                cand_item = None
            return (
                RecognitionResult(
                    cell=cell,
                    item=cand_item,
                    confidence=top1.score if top1 else 0.0,
                    is_low_confidence=True,
                    matched_via="icon",
                ),
                False,
                False,
                True,
            )

        # 情况 3：无 OCR 结果或融合仍未达标，统一复用 _fallback_visual_decision 严格视觉兜底（消灭重复逻辑与空槽误标）
        return (
            self._fallback_visual_decision(
                cell=cell,
                visual_cands=visual_cands,
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
            ),
            did_ocr,
            did_det,
            False,
        )

    @staticmethod
    def _extract_fg_color_stats(
        bgr: np.ndarray,
        alpha: np.ndarray | None = None,
    ) -> tuple[float, float, float, float, float, float] | None:
        """提取中心前景的绝对 (L, a, b, S, V_p90, fg_w_ratio) 统计量（复用 icon_index 共享实现）。"""
        return extract_fg_color_stats(bgr, alpha)

    def _get_icon_fg_stats(
        self,
        uid: str,
        portrait: bool,
    ) -> tuple[float, float, float, float, float, float] | None:
        """优先 O(1) 读取 icon_index.npz 预计算前景色度统计，缺失时平滑降级为磁盘懒加载（兼容旧索引）。"""
        key = (uid, portrait)
        if key in self._icon_fg_cache:
            return self._icon_fg_cache[key]
        if hasattr(self.icon_index, "get_fg_color_stats"):
            precomputed = self.icon_index.get_fg_color_stats(uid, portrait)
            if precomputed is not None:
                self._icon_fg_cache[key] = precomputed
                return precomputed
        stats = None
        for ext in (".webp", ".png"):
            p = self._icons_dir / f"{uid}{ext}"
            if p.exists():
                try:
                    raw_bytes = np.fromfile(str(p), dtype=np.uint8)
                    im = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED) if raw_bytes.size > 0 else None
                except OSError:
                    im = None
                if im is not None and im.size > 0:
                    if im.ndim == 3 and im.shape[2] == 4:
                        ibgr, ialpha = im[:, :, :3], im[:, :, 3]
                    elif im.ndim == 3:
                        ibgr, ialpha = im[:, :, :3], None
                    else:
                        ibgr, ialpha = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), None
                    if portrait != (ibgr.shape[1] < ibgr.shape[0]):
                        ibgr = cv2.rotate(ibgr, cv2.ROTATE_90_CLOCKWISE)
                        if ialpha is not None:
                            ialpha = cv2.rotate(ialpha, cv2.ROTATE_90_CLOCKWISE)
                    stats = self._extract_fg_color_stats(ibgr, ialpha)
                break
        self._icon_fg_cache[key] = stats
        return stats

    def _score_abs_color_variants(
        self,
        bgr_crop: np.ndarray,
        uids: list[str],
        cell: GridCellBox | None = None,
    ) -> dict[str, float]:
        """对同名/近名变体（M32黑白、Maska Killa/橄榄绿、大小炖牛肉、普TT/金TT、红/白臂带、电镀红ARE）做前景绝对色度+明暗打分（同格单帧缓存，<3ms/帧）。"""
        if cell is not None:
            ck = (cell.x, cell.y, cell.w, cell.h)
            if ck in self._active_crop_fg_cache:
                c_stats = self._active_crop_fg_cache[ck]
            else:
                c_stats = self._extract_fg_color_stats(bgr_crop, None)
                self._active_crop_fg_cache[ck] = c_stats
        else:
            c_stats = self._extract_fg_color_stats(bgr_crop, None)
        if c_stats is None:
            return {}
        cL, ca, cb, cS, cV, _ = c_stats
        portrait = bgr_crop.shape[1] < bgr_crop.shape[0]
        out: dict[str, float] = {}
        for u in uids:
            ist = self._get_icon_fg_stats(u, portrait)
            if ist is None:
                continue
            iL, ia, ib, iS, iV, _ = ist
            # 实机截屏均值明度约 0.85x，高光主表面 V_p90 约 0.94x（强区分 黑/白 M32、普/金 TT、Killa/橄榄绿 Maska）
            dL = abs(cL - iL * 0.85) / 48.0
            da = abs(ca - ia) / 13.0
            db = abs(cb - ib) / 13.0
            dS = abs(cS - iS) / 46.0
            dV = abs(cV - iV * 0.94) / 42.0
            dist = 0.12 * dL + 0.25 * da + 0.25 * db + 0.14 * dS + 0.24 * dV
            out[u] = float(np.exp(-1.15 * dist))
        return out

    @staticmethod
    def _sample_crop_bg_lab_raw(bgr_crop: np.ndarray) -> tuple[float, float, float] | None:
        """从避开 3px 投保橙框、左上快捷键与左下耐久区的格内暗部采样未校正 CIE Lab (L, a, b)。"""
        if bgr_crop is None or bgr_crop.size == 0:
            return None
        ch, cw = bgr_crop.shape[:2]
        if ch < 16 or cw < 16:
            return None
        y_lo = min(ch - 2, max(4, int(round(ch * 0.26))))
        y_hi = max(y_lo + 1, min(ch - 4, int(round(ch * 0.74))))
        x_l0 = min(cw - 3, 4)
        x_l1 = min(cw - 2, max(x_l0 + 1, 8))
        left_strip = bgr_crop[y_lo:y_hi, x_l0:x_l1].reshape(-1, 3)
        x_m0 = min(cw - 3, max(4, int(round(cw * 0.44))))
        x_m1 = min(cw - 2, max(x_m0 + 1, int(round(cw * 0.62))))
        bot_strip = bgr_crop[max(4, ch - 8) : max(5, ch - 4), x_m0:x_m1].reshape(-1, 3)
        if left_strip.size == 0 and bot_strip.size == 0:
            return None
        pix = (
            np.vstack((left_strip, bot_strip))
            if (left_strip.size > 0 and bot_strip.size > 0)
            else (left_strip if left_strip.size > 0 else bot_strip)
        )
        if pix.shape[0] < 6:
            return None
        lum = pix.mean(axis=1)
        cutoff = float(np.percentile(lum, 55.0))
        dark = pix[lum <= cutoff]
        if dark.shape[0] < 3:
            dark = pix
        med_bgr = np.median(dark, axis=0).astype(np.uint8).reshape(1, 1, 3)
        med_lab = cv2.cvtColor(med_bgr, cv2.COLOR_BGR2LAB).reshape(3)
        return float(med_lab[0]), float(med_lab[1]), float(med_lab[2])

    def _estimate_frame_bg_wb(
        self,
        bgr_frame: np.ndarray,
        cells: list[GridCellBox],
    ) -> tuple[float, float, float]:
        """利用帧内真实中性底格与暗底画布交叉核验全局明度与色偏 (dL, da, db)，绝不被大面积蓝/黄底物品劫持！"""
        if bgr_frame is None or bgr_frame.size == 0 or not cells:
            return 0.0, 0.0, 0.0
        fh, fw = bgr_frame.shape[:2]
        samples: list[tuple[float, float, float]] = []
        step = max(1, len(cells) // 40)
        for c in cells[::step][:40]:
            x0, y0 = max(0, c.x), max(0, c.y)
            x1, y1 = min(fw, c.x + c.w), min(fh, c.y + c.h)
            if x1 - x0 < 20 or y1 - y0 < 20:
                continue
            lab = self._sample_crop_bg_lab_raw(bgr_frame[y0:y1, x0:x1])
            if lab is not None:
                samples.append(lab)
        if len(samples) < 4:
            return 0.0, 0.0, 0.0
        arr = np.asarray(samples, dtype=np.float32)

        # 1) 若帧内本身已有 >=4 个标准中性灰/默认格落在 (127, 127) ± 3.5 内，说明当前帧无明显全局色偏，
        #    直接仅用中性格估算，严防大面积蓝底配件或黄底弹药把中位数拉偏至 ±8..±14！
        near_neutral = arr[(np.abs(arr[:, 1] - 127.0) <= 3.5) & (np.abs(arr[:, 2] - 127.0) <= 3.5)]
        if near_neutral.shape[0] >= 4:
            da = float(np.clip(float(np.median(near_neutral[:, 1])) - 127.0, -4.0, 4.0))
            db = float(np.clip(float(np.median(near_neutral[:, 2])) - 127.0, -4.0, 4.0))
            med_l = float(np.median(near_neutral[:, 0]))
            dl = (
                float(np.clip(med_l - 48.0, 0.0, 24.0))
                if med_l > 56.0
                else (float(np.clip(med_l - 24.0, -20.0, 0.0)) if med_l < 16.0 else 0.0)
            )
            return dl, da, db

        # 2) 当中性点附近不足 4 格时，用整帧暗部 UI 画布像素交叉核验是否真为全局 ReShade/PostFX 色偏：
        #    若整帧暗部画布仍停留在中性 (127, 127) ± 3.5，说明只是满仓黄/蓝底物品而非全局色偏，返回 (0,0,0)！
        thumb = cv2.resize(bgr_frame, (96, 54), interpolation=cv2.INTER_AREA)
        thumb_lab = cv2.cvtColor(thumb, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
        dark_canvas = thumb_lab[(thumb_lab[:, 0] >= 6.0) & (thumb_lab[:, 0] <= 78.0)]
        if dark_canvas.shape[0] >= 32:
            c_med_a = float(np.median(dark_canvas[:, 1]))
            c_med_b = float(np.median(dark_canvas[:, 2]))
            if abs(c_med_a - 127.0) <= 3.5 and abs(c_med_b - 127.0) <= 3.5:
                return 0.0, 0.0, 0.0

        # 3) 确认全局 PostFX/ReShade 偏移：取距离中性点最近的一半格底聚簇估算全局 (dL, da, db)
        chroma_dist = np.hypot(arr[:, 1] - 127.0, arr[:, 2] - 127.0)
        low_c = arr[np.argsort(chroma_dist)[: max(4, len(arr) // 2)]]
        med_a = float(np.median(low_c[:, 1]))
        med_b = float(np.median(low_c[:, 2]))
        inliers = low_c[
            (np.abs(low_c[:, 1] - med_a) <= 5.5)
            & (np.abs(low_c[:, 2] - med_b) <= 5.5)
            & (np.abs(low_c[:, 1] - 127.0) <= 18.0)
            & (np.abs(low_c[:, 2] - 127.0) <= 18.0)
        ]
        if inliers.shape[0] < 4:
            return 0.0, 0.0, 0.0
        da = float(np.clip(float(np.median(inliers[:, 1])) - 127.0, -14.0, 14.0))
        db = float(np.clip(float(np.median(inliers[:, 2])) - 127.0, -14.0, 14.0))
        med_l = float(np.median(inliers[:, 0]))
        if med_l > 56.0:
            dl = float(np.clip(med_l - 48.0, 0.0, 24.0))
        elif med_l < 16.0:
            dl = float(np.clip(med_l - 24.0, -20.0, 0.0))
        else:
            dl = 0.0
        return dl, da, db

    def _extract_cell_bg_lab(
        self,
        cell: GridCellBox,
        bgr_crop: np.ndarray,
    ) -> tuple[float, float, float] | None:
        """提取单格经帧内中性白平衡阻尼校正后的格底 Lab 向量（帧内按格缓存）。"""
        key = (cell.x, cell.y, cell.w, cell.h)
        if key in self._active_crop_bg_cache:
            return self._active_crop_bg_cache[key]
        raw = self._sample_crop_bg_lab_raw(bgr_crop)
        if raw is None:
            self._active_crop_bg_cache[key] = None
            return None
        wb_dl, wb_da, wb_db = self._active_frame_wb_lab
        res = (raw[0] - 0.5 * wb_dl, raw[1] - 0.65 * wb_da, raw[2] - 0.65 * wb_db)
        self._active_crop_bg_cache[key] = res
        return res

    @staticmethod
    def _bg_color_soft_similarity(
        obs_lab: tuple[float, float, float] | None,
        bg_color: str,
    ) -> float:
        """计算实测格底 Lab 与物品官方 `background_color` 原型的软相似度 ∈ (0, 1]（绝不做硬过滤）。"""
        if obs_lab is None:
            return 0.5
        key = (bg_color or "default").strip().lower()
        proto = _BG_COLOR_LAB_PROTOTYPES.get(key)
        if proto is None:
            return 0.5
        dl = obs_lab[0] - proto[0]
        da = obs_lab[1] - proto[1]
        db = obs_lab[2] - proto[2]
        dist = float(np.sqrt(1.6 * (da * da + db * db) + 0.12 * dl * dl))
        return float(np.exp(-dist / 12.0))

    def _recover_visible_edges(
        self,
        frame: np.ndarray,
        results: list[RecognitionResult],
        index: IconIndex,
        deadline: float,
    ) -> None:
        """仅在滚动边缘以局部相关复核不可堆叠的普通物资；保护已有拒识和文本结论。"""
        pitch = round(self._active_cell_px)
        if not self._active_grid_regions or not hasattr(index, "match_visible"):
            return
        cells = [r.cell for r in results]
        min_score = max(self.cfg.vision.icon_high_confidence, self.cfg.vision.fused_confidence, VISIBLE_MIN_SCORE)
        for i, box, top in visible_edges(frame, cells, self._active_grid_regions, pitch):
            if time.perf_counter() >= deadline:
                return
            prev = results[i] if i is not None else None
            rows = 2 if box.h > pitch else 1
            if prev is not None:
                if prev.matched_via in _PROTECTED_REJECT_MODES or prev.override_price or prev.stack_count > 1:
                    continue
                if prev.cell.y != box.y and prev.matched_via != "unknown":
                    continue
                if prev.item is not None and not prev.is_low_confidence and (
                    prev.matched_via != "icon" or not top or prev.item.slots >= rows
                ):
                    continue
            x, y, h, w = box.x, box.y, box.h, box.cols * pitch
            if x < 0 or y < 0 or x + w >= frame.shape[1] or y + h > frame.shape[0]:
                continue
            # 对齐未截断那一侧的边框，保留物品原长宽比。
            crop = frame[y:y + h, x:x + w + 1]
            cands = index.match_visible(crop, box.cols, rows, pitch * rows + 1, clipped_top=top)
            if len(cands) < 2:
                continue
            first, second = cands[:2]
            margin = first.score - second.score
            if (
                first.has_visual_twin or not (min_score <= first.score <= 1.0 and margin >= VISIBLE_MIN_MARGIN)
                or first.edge_score < 0.64 or first.color_score < 0.78
            ):
                continue
            item = self.db.get(first.uid)
            if (
                item is None or item.best_price <= 0 or item.stack_max_size != 1
                or sorted((item.width, item.height)) != [box.cols, rows]
                or not {"barter", "provisions", "meds", "injectors"}.intersection(item.tags)
                or is_dogtag_item(item)
                or is_pure_visual_high_value_blocked(item, first, margin, "")
            ):
                continue
            if prev is not None and prev.ocr_conf >= 0.85:
                text = normalize_text(prev.ocr_text)
                if len(text) >= 2 and text not in (normalize_text(item.short_name), normalize_text(item.en_short_name)):
                    continue
            cell = replace(box, rows=rows)
            hit = RecognitionResult(cell, item, first.score, False, "icon_visible")
            if i is None:
                cells.append(cell)
                results.append(hit)
            else:
                cells[i] = cell
                results[i] = hit

    def _is_scroll_clipped_bottom(self, cell: GridCellBox) -> bool:
        """判断当前格是否贴近可滚动容器/视口下边界（或高度被物理截短），用于滚动截半格受控恢复。"""
        if cell.cols == 1 and cell.rows == 1 and cell.h < int(round(cell.w * 0.82)):
            return True
        if cell.cols > 2 or cell.rows > 2 or not self._active_grid_regions:
            return False
        cpx = self._active_cell_px if self._active_cell_px > 20.0 else float(max(cell.w, cell.h))
        tol = max(14, int(round(cpx * 0.60)))
        cx = cell.x + cell.w * 0.5
        cy = cell.y + cell.h * 0.5
        for rx, ry, rw, rh, _rcols, rrows in self._active_grid_regions:
            if rrows < 6 and rh < int(round(cpx * 5.5)):
                continue
            if rx - 8 <= cx <= rx + rw + 8 and ry - 8 <= cy <= ry + rh + 8:
                dist_bot = (ry + rh) - (cell.y + cell.h)
                if -10 <= dist_bot <= tol:
                    return True
        return False

    def _try_recover_scroll_clipped_cell(
        self,
        *,
        cell: GridCellBox,
        bgr_crop: np.ndarray,
        clean_ocr: str,
        norm_ocr_raw: str,
        ocr_text: str,
        ocr_conf: float,
        has_cjk: bool,
        matches: list[tuple[ItemRecord, float]],
        visual_score_map: dict[str, float],
        q_embs: tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None,
        d_idx: DeepVisualIndex | None,
    ) -> RecognitionResult | None:
        """滚动下边界截半格恢复：仅在贴近容器下界、高置信 OCR 精确命中纵向扩展尺寸时放宽尺寸门控。

        设计原则：
        1) 仅允许纵向高度 +1 / +2（及其 90° 旋转等价尺寸），绝不放宽宽度；
        2) 若当前观测尺寸下无精确简称匹配（例如截半 1×1 仅前缀撞上低价制退器），而纵向扩展尺寸有精确简称命中，
           用跨尺寸视觉相似度 + `background_color` 软特征择优恢复，若扩展池内部仍高价差难分则主动抑制防 P0；
        3) 若当前观测尺寸与纵向扩展尺寸均有精确简称命中，仅在观测格同尺寸视觉较弱且扩展候选在跨尺寸视觉+格底色上
           呈现决定性优势时才切换恢复，避免误伤底行完好的真 1×1 物品。
        """
        if not self._is_scroll_clipped_bottom(cell):
            return None
        if ocr_conf < 0.72 or not ((has_cjk and len(norm_ocr_raw) >= 2) or len(norm_ocr_raw) >= 3):
            return None

        # 检查当前观测尺寸是否存在“严格相等”的简称命中（排除仅靠前缀拿 100 分的伪命中）
        same_dim_exact: list[ItemRecord] = []
        for it, _sc in matches:
            if it.best_price <= 0:
                continue
            if (
                normalize_text(it.short_name) == norm_ocr_raw
                or normalize_text(it.en_short_name) == norm_ocr_raw
            ):
                same_dim_exact.append(it)

        # 仅检索与观测宽度一致、高度纵向延伸 +1 或 +2 格（含旋转态）的精确简称物品
        allowed_dims = {
            (cell.cols, cell.rows + 1),
            (cell.rows + 1, cell.cols),
            (cell.cols, cell.rows + 2),
            (cell.rows + 2, cell.cols),
        }
        all_exact_hits = self.db.match_short_name(
            clean_ocr, candidate_uids=None, limit=20, min_score=99.0
        )
        expanded_exact: list[ItemRecord] = []
        seen_uids: set[str] = set()
        for it, _sc in all_exact_hits:
            if it.uid in seen_uids or it.best_price <= 0:
                continue
            if "noFlea" in it.tags and it.best_price <= 1000 and "ammoBox" not in it.tags:
                continue
            if (it.width, it.height) not in allowed_dims:
                continue
            if (
                normalize_text(it.short_name) == norm_ocr_raw
                or normalize_text(it.en_short_name) == norm_ocr_raw
            ):
                seen_uids.add(it.uid)
                expanded_exact.append(it)

        if not expanded_exact:
            return None

        # 按需计算单格 DINOv2 跨尺寸特征与格底 Lab（仅对极少数贴底截半格触发；预算紧张时跳过单格同步推理）
        q_vec: np.ndarray | None = q_embs[0] if (q_embs is not None and q_embs[0] is not None) else None
        q_vec_rot: np.ndarray | None = (
            q_embs[1] if (q_embs is not None and len(q_embs) >= 2 and q_embs[1] is not None) else None
        )
        has_embed_budget = (
            self._active_budget_deadline_ts <= 0.0
            or (self._active_budget_deadline_ts - time.perf_counter()) >= 0.70
        )
        if (
            q_vec is None
            and self._allow_sync_deep_embed
            and has_embed_budget
            and (not same_dim_exact)
            and d_idx is not None
            and d_idx.enabled
            and bgr_crop is not None
            and bgr_crop.size > 0
        ):
            vecs = d_idx.embed_bgr_crops([bgr_crop])
            if vecs is not None and len(vecs) > 0:
                q_vec = vecs[0]

        obs_bg_lab = self._extract_cell_bg_lab(cell, bgr_crop)
        exp_uids = [it.uid for it in expanded_exact]
        same_uids = [it.uid for it in same_dim_exact]
        deep_scores: dict[str, float] = {}
        if q_vec is not None and d_idx is not None and d_idx.enabled:
            deep_scores = d_idx.score_any_uids_from_vec(q_vec, exp_uids + same_uids)
            if q_vec_rot is not None:
                rot_uids = [it.uid for it in expanded_exact if it.width > it.height]
                if rot_uids:
                    rot_scores = d_idx.score_any_uids_from_vec(q_vec_rot, rot_uids)
                    for ru, rsc in rot_scores.items():
                        if rsc > deep_scores.get(ru, -1.0):
                            deep_scores[ru] = rsc

        def _score_cand(it: ItemRecord) -> tuple[float, float, float]:
            d_sc = float(deep_scores.get(it.uid, 0.0))
            bg_sc = self._bg_color_soft_similarity(obs_bg_lab, it.background_color)
            comb = d_sc + 0.18 * bg_sc
            return comb, d_sc, bg_sc

        exp_scored = sorted(
            [(it, *_score_cand(it)) for it in expanded_exact],
            key=lambda t: (round(t[1], 4), round(t[2], 4), 0 if "noFlea" in t[0].tags else 1),
            reverse=True,
        )
        top_it, top_comb, top_deep, _top_bg = exp_scored[0]
        sec_comb = exp_scored[1][1] if len(exp_scored) >= 2 else -1.0
        margin = top_comb - sec_comb
        min_fused_conf = float(self.cfg.vision.fused_confidence)

        if not same_dim_exact:
            if ocr_conf < 0.82:
                return None
            # 若当前格物理未截短且同尺寸视觉已有极强命中，宁可回落常规融合也不误判为滚动截半格！
            strong_intact_same_vis = (
                cell.h >= int(round(cell.w * 0.88))
                and max(visual_score_map.values(), default=0.0) >= 0.72
            )
            if strong_intact_same_vis and (q_vec is None or top_deep < 0.45):
                return None
            # 分支 A：同尺寸无严格精确简称命中 -> 绝不允许落入同尺寸低分前缀误标！
            if len(exp_scored) == 1:
                if (top_it.best_price < 100_000 or ocr_conf >= 0.90) and (
                    q_vec is None or top_deep >= 0.34
                ):
                    conf_a = min(0.90, max(0.76, 0.62 + 0.30 * max(top_deep, 0.55)))
                    return RecognitionResult(
                        cell=cell,
                        item=top_it,
                        confidence=conf_a,
                        is_low_confidence=conf_a < min_fused_conf,
                        matched_via="icon+ocr",
                        ocr_text=ocr_text,
                        ocr_conf=ocr_conf,
                    )
            else:
                # 多候选均与截半精确简称匹配：复用 FusionMatcher ±10% 同档价格一致性判据或视觉+格底明显胜出
                plausible = [t[0] for t in exp_scored if t[1] >= top_comb - 0.06]
                price_tight = self.fusion_matcher.is_price_consistent_set(plausible)
                if (q_vec is not None and top_deep >= 0.48 and margin >= 0.06) or (
                    price_tight and (q_vec is None or top_deep >= 0.40)
                ):
                    conf_m = min(0.89, max(0.75, 0.58 + 0.34 * max(top_deep, 0.50)))
                    return RecognitionResult(
                        cell=cell,
                        item=top_it,
                        confidence=conf_m,
                        is_low_confidence=conf_m < min_fused_conf,
                        matched_via="icon+ocr",
                        ocr_text=ocr_text,
                        ocr_conf=ocr_conf,
                    )
            return RecognitionResult(
                cell=cell,
                item=None,
                confidence=0.0,
                is_low_confidence=True,
                matched_via="ambiguous_clipped",
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
            )

        # 分支 B：同尺寸与扩展尺寸均有精确简称命中（如 1×1 与 1×2/1×3 同简称双态物品）：
        # 1) 仅当同尺寸视觉弱且扩展候选在跨尺寸视觉 + 格底色上占据决定性优势时恢复扩展尺寸；
        # 2) 若跨尺寸价差显著且无法证明当前格是物理完整且视觉绝对胜出的同尺寸物品，则按精度优先保守拒识（ambiguous_clipped），
        #    彻底杜绝滚动底缘截断导致的高价 1×2 物品误标为低价 1×1 同简称物品（P0）。
        same_best_vis = max((visual_score_map.get(it.uid, 0.0) for it in same_dim_exact), default=0.0)
        same_best_comb = max((_score_cand(it)[0] for it in same_dim_exact), default=0.0)
        if (
            q_vec is not None
            and ocr_conf >= 0.82
            and same_best_vis < 0.54
            and top_deep >= 0.52
            and top_comb >= same_best_comb + 0.14
            and (len(exp_scored) == 1 or margin >= 0.06)
        ):
            conf_b = min(0.88, max(0.76, 0.56 + 0.35 * top_deep))
            return RecognitionResult(
                cell=cell,
                item=top_it,
                confidence=conf_b,
                is_low_confidence=conf_b < min_fused_conf,
                matched_via="icon+ocr",
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
            )

        price_consistent_cross = self.fusion_matcher.is_price_consistent_set(
            same_dim_exact + expanded_exact
        )
        if not price_consistent_cross:
            cpx_ref = (
                self._active_cell_px
                if self._active_cell_px > 20.0
                else float(cell.w) / max(1, cell.cols)
            )
            physically_intact = cell.h >= int(round(cpx_ref * cell.rows * 0.90))
            if q_vec is not None:
                same_decisive = (
                    physically_intact
                    and same_best_vis >= 0.70
                    and same_best_comb >= top_comb + 0.08
                )
            else:
                same_decisive = physically_intact and same_best_vis >= 0.74
            if not same_decisive:
                return RecognitionResult(
                    cell=cell,
                    item=None,
                    confidence=0.0,
                    is_low_confidence=True,
                    matched_via="ambiguous_clipped",
                    ocr_text=ocr_text,
                    ocr_conf=ocr_conf,
                )
        return None

    def _get_ctc_scorer(self) -> HybridCtcScorer | None:
        """同一 DB 与 OCR 模型生命周期只初始化一次；失败后换来源或 reset 才重试。"""
        with self._ctc_lock:
            ocr = self.ocr
            if not self.enable_ctc or not ocr.enabled:
                self._ctc_scorer = None
                self._ctc_init_attempted = False
                self._ctc_ocr_owner = None
                self._ctc_ocr_engine = None
                self._ctc_vocab = None
                return None
            token = getattr(self.db, "recognition_token", getattr(self.db, "_snap", self.db))
            engine = getattr(ocr, "_engine", ocr)
            if self._ctc_ocr_owner is not ocr or self._ctc_ocr_engine is not engine:
                self._ctc_ocr_owner = ocr
                self._ctc_ocr_engine = engine
                self._ctc_vocab = None
                self._ctc_init_attempted = False
            if self._ctc_db_token is not token:
                self._ctc_db_token = token
                self._ctc_init_attempted = False
            try:
                if self._ctc_vocab is None:
                    if self._ctc_init_attempted:
                        return None
                    self._ctc_init_attempted = True
                    previous = self._ctc_scorer
                    self._ctc_scorer = None
                    if not hasattr(ocr, "get_rec_vocab"):
                        return None
                    vocab = ocr.get_rec_vocab()
                    # get_rec_vocab 可触发首次懒加载，记录加载后的固定模型引用。
                    self._ctc_ocr_engine = getattr(ocr, "_engine", ocr)
                    if not vocab:
                        return None
                    if self.ocr is not ocr or not self.enable_ctc or not ocr.enabled:
                        return None
                    self._ctc_vocab = tuple(vocab)
                    self._ctc_scorer = previous
                    self._ctc_init_attempted = False
                scorer = self._ctc_scorer
                if (
                    scorer is not None
                    and scorer.recognition_token is token
                    and (scorer.ocr_vocab is self._ctc_vocab or scorer.ocr_vocab == self._ctc_vocab)
                ):
                    self._ctc_vocab = scorer.ocr_vocab
                    return scorer
                self._ctc_scorer = None
                if self._ctc_init_attempted:
                    return None
                self._ctc_init_attempted = True
                scorer = HybridCtcScorer(db=self.db, ocr_vocab=list(self._ctc_vocab))
                if (
                    getattr(self.db, "recognition_token", getattr(self.db, "_snap", self.db)) is not token
                    or self.ocr is not ocr
                    or getattr(ocr, "_engine", ocr) is not self._ctc_ocr_engine
                    or not self.enable_ctc
                    or not ocr.enabled
                ):
                    return None
                self._ctc_scorer = scorer
                self._ctc_vocab = scorer.ocr_vocab
                logger.info(
                    "混合闭集 CTC 打分器初始化完成 (sliced_vocab=%d/%d)",
                    scorer.vocab_slice_size,
                    len(self._ctc_vocab),
                )
            except Exception as exc:
                self._ctc_scorer = None
                logger.warning("混合闭集 CTC 打分器初始化失败，跳过闭集打分: %s", exc)
            return self._ctc_scorer

    def _score_title_ctc(
        self, scorer: HybridCtcScorer, probs: np.ndarray, cell: GridCellBox,
        candidates: list[VisualCandidate], cleaned: str, raw: str,
    ) -> CtcScoreResult | None:
        """复核时仅复用同一只读推理输出、相同候选和词库的 CTC 打分。融合和价格保护照常执行。"""
        uids = [c.uid for c in candidates[:10]]
        scores = self._active_ctc_scores if not probs.flags.writeable else None
        if scores is not None:
            key = (id(probs), cell.cols, cell.rows, tuple(uids), cleaned, raw)
            entry = scores.get(key)
            if entry is not None and entry[0] is probs and entry[1] is scorer:
                return entry[2]
        result = scorer.score_cell(
            probs, cell.cols, cell.rows, extra_candidate_uids=uids,
            extra_shortnames=[cleaned, raw], beam_width=10, trie_top_k=10,
        )
        if scores is not None:
            scores[key] = (probs, scorer, result)
        return result

    def _should_run_ctc_scoring(
        self,
        cell: GridCellBox,
        visual_cands: list[VisualCandidate],
        ocr_text: str,
        ocr_conf: float,
        matches: list[tuple[ItemRecord, float]] | None = None,
    ) -> bool:
        """精准触发闭集 CTC 打分：覆盖低置信、视觉孪生、钥匙/弹药、非精确模糊匹配及近分歧义格，跳过高置信明确配件节省算力。"""
        if ocr_conf < 0.92:
            return True
        if not visual_cands:
            return True
        top1 = visual_cands[0]
        if top1.has_visual_twin or top1.score < 0.72:
            return True
        if len(visual_cands) >= 2 and (top1.score - visual_cands[1].score) < 0.05:
            return True
        for vc_i in visual_cands[:3]:
            it_v = self.db.get(vc_i.uid)
            if it_v is not None and any(t in ("keys", "ammo", "ammoBox") for t in it_v.tags):
                return True
        if not matches:
            return True
        if matches:
            if matches[0][1] < 98.0:
                return True
            top_sc = matches[0][1]
            distinct_sns = {
                normalize_text(it.short_name)
                for it, sc in matches[:6]
                if sc >= top_sc - 18.0
            }
            if len(distinct_sns) >= 2:
                return True
            if any(
                any(t in ("keys", "ammo", "ammoBox") for t in it.tags)
                for it, _sc in matches[:4]
            ):
                return True
        return False

    def _fuse_visual_and_shortname(
        self,
        cell: GridCellBox,
        bgr_crop: np.ndarray,
        visual_cands: list[VisualCandidate],
        ocr_text: str,
        ocr_conf: float,
        q_embs: tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None = None,
        icon_index: IconIndex | None = None,
        deep_index: DeepVisualIndex | None = None,
        rec_probs: np.ndarray | None = None,
    ) -> RecognitionResult | None:
        vcfg = self.cfg.vision
        i_idx = icon_index if icon_index is not None else self.icon_index
        d_idx = deep_index if deep_index is not None else self.deep_index
        visual_score_map = {c.uid: c.score for c in visual_cands}

        raw_stripped = ocr_text.strip()
        raw_lower = raw_stripped.lower()
        # 1) 旧版简中客户端纯类别通配简称：转为严格类目视觉过滤
        if raw_stripped in GENERIC_CATEGORY_TAGS:
            req_tag, min_cat_sc, min_cat_margin = GENERIC_CATEGORY_TAGS[raw_stripped]
            cat_cands: list[tuple[float, ItemRecord]] = []
            for vc in visual_cands:
                it_c = self.db.get(vc.uid)
                if it_c is not None and req_tag in it_c.tags and it_c.best_price > 0:
                    cat_cands.append((vc.score, it_c))
            if cat_cands:
                cat_cands.sort(key=lambda p: p[0], reverse=True)
                c1_sc, c1_it = cat_cands[0]
                c2_sc = cat_cands[1][0] if len(cat_cands) >= 2 else 0.0
                if c1_sc >= min_cat_sc and (c1_sc - c2_sc) >= min_cat_margin:
                    conf_cat = min(0.92, max(0.76, c1_sc))
                    return RecognitionResult(
                        cell=cell,
                        item=c1_it,
                        confidence=conf_cat,
                        is_low_confidence=conf_cat < vcfg.fused_confidence,
                        matched_via="icon+ocr",
                        ocr_text=ocr_text,
                        ocr_conf=ocr_conf,
                    )
            return RecognitionResult(
                cell=cell,
                item=None,
                confidence=0.0,
                is_low_confidence=True,
                matched_via="unknown",
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
            )

        # 2) 确定性槽位/狗牌/顶边截断硬安全护栏（由 precision_guards 统一托管）
        if is_dogtag_2x1_slot_ocr(cell, raw_lower):
            return RecognitionResult(
                cell=cell,
                item=None,
                confidence=0.0,
                is_low_confidence=True,
                matched_via="unknown",
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
            )
        top_v_item = self.db.get(visual_cands[0].uid) if visual_cands else None
        top_v_score = visual_cands[0].score if visual_cands else 0.0
        if is_dogtag_1x1_player_id_guard(cell, raw_lower, top_v_item, top_v_score):
            return None
        if is_top_edge_short_english_clipped(cell, self._active_frame_h, raw_stripped):
            return None

        clean_ocr_raw = normalize_legacy_shortname(
            cell=cell,
            raw_stripped=raw_stripped,
            top_visual_item=top_v_item,
            top_visual_score=top_v_score,
            db=self.db,
            icon_index=i_idx,
            bgr_crop=bgr_crop,
        )

        # 组装候选池：视觉 Top-10 + 同外观孪生体（等权继承视觉分 c.score，绝不人为乘 0.95 破坏价格感知孪生判定！）
        pool_uids: list[str] = []
        seen: set[str] = set()
        for c in visual_cands:
            if c.uid not in seen:
                seen.add(c.uid)
                pool_uids.append(c.uid)
            if c.has_visual_twin:
                for tuid in c.twin_uids:
                    visual_score_map.setdefault(tuid, c.score)
                    if tuid not in seen:
                        seen.add(tuid)
                        pool_uids.append(tuid)

        dim_uids = self.db.dim_candidate_uids(cell.cols, cell.rows)
        norm_ocr_raw = normalize_text(clean_ocr_raw)
        has_cjk_raw = any("\u4e00" <= ch <= "\u9fff" for ch in norm_ocr_raw)

        # 塔科夫装备栏「臂带」槽位物理互斥约束（通用游戏规则，零坐标硬编码）：
        # 角色/尸体装备栏的『臂带』框视觉上呈 2×1（而库内全部臂带均为 1×1），且与同名面罩/眼镜/圆帽/头盔（如 Rivals / UNTAR）高度碰撞；
        # 仅当小格读出与库内臂带简称匹配的文本时，才花 ~5ms 核查格顶标题栏是否为『臂带』，一旦命中则严格限定仅匹配臂带类物品！
        if (
            self._active_frame is not None
            and self._active_cell_px >= 36.0
            and cell.cols <= 2
            and cell.rows <= 2
            and norm_ocr_raw
        ):
            arm_norms = self.db.armband_short_norms()
            conf_q_arm = norm_ocr_raw.translate(_CONFUSABLE_TRANS) if (not has_cjk_raw and len(norm_ocr_raw) >= 4) else ""
            may_be_armband = (norm_ocr_raw in arm_norms) or (
                len(norm_ocr_raw) >= 4
                and any(
                    (
                        norm_ocr_raw.startswith(asn)
                        or asn.startswith(norm_ocr_raw)
                        or (conf_q_arm and asn.translate(_CONFUSABLE_TRANS) == conf_q_arm)
                    )
                    for asn in arm_norms
                    if len(asn) >= 4
                )
            )
            if may_be_armband:
                hdr_key = (cell.x, cell.y, cell.w)
                if hdr_key in self._active_slot_hdr_cache:
                    slot_hdr = self._active_slot_hdr_cache[hdr_key]
                else:
                    slot_hdr = self.ocr.read_slot_header(
                        self._active_frame, cell.x, cell.y, cell.w, self._active_cell_px
                    )
                    self._active_slot_hdr_cache[hdr_key] = slot_hdr
                is_armband_slot = is_armband_slot_header(slot_hdr)
                if is_armband_slot:
                    arm_uids = self.db.armband_uids()
                    arm_hits = self.db.match_short_name(
                        clean_ocr_raw, candidate_uids=arm_uids, limit=12, min_score=72.0
                    )
                    if arm_hits:
                        ch_a, cw_a = bgr_crop.shape[:2]
                        if cw_a > int(ch_a * 1.35):
                            sq = ch_a
                            sx0 = max(0, (cw_a - sq) // 2)
                            arm_crop = bgr_crop[:, sx0 : sx0 + sq]
                        else:
                            arm_crop = bgr_crop
                        arm_vis = i_idx.score_specific_uids(
                            arm_crop, cols=1, rows=1, uids=[it.uid for it, _ in arm_hits]
                        )
                        top_arm_sc = arm_hits[0][1]
                        near_top_arms = [
                            (it, sc, arm_vis.get(it.uid, 0.0))
                            for it, sc in arm_hits
                            if sc >= top_arm_sc - 5.0
                        ]
                        near_top_arms.sort(key=lambda t: (t[1], t[2]), reverse=True)
                        best_arm, best_arm_sc, best_arm_v = near_top_arms[0]
                        arm_multi_ambig = False
                        if len(near_top_arms) >= 2:
                            sec_arm, _, sec_arm_v = near_top_arms[1]
                            if not self.fusion_matcher.is_price_consistent_set([best_arm, sec_arm]):
                                p_hi_a = max(best_arm.best_price, sec_arm.best_price)
                                p_lo_a = max(1, min(best_arm.best_price, sec_arm.best_price))
                                if p_hi_a >= 25_000 and (p_hi_a / float(p_lo_a)) >= 2.5 and (best_arm_v - sec_arm_v) < 0.04:
                                    arm_multi_ambig = True
                        is_unique_arm = (
                            len(near_top_arms) == 1
                            and best_arm_sc >= 84.0
                            and ocr_conf >= 0.62
                            and norm_ocr_raw not in ("臂带", "袖标")
                        )
                        if (not arm_multi_ambig) and (
                            is_unique_arm or (best_arm_sc >= 95.0 and best_arm_v >= 0.35 and ocr_conf >= 0.70)
                        ):
                            conf_arm = round(min(0.97, max(0.84, 0.55 * (best_arm_sc / 100.0) + 0.45 * ocr_conf)), 4)
                            return RecognitionResult(
                                cell=cell,
                                item=best_arm,
                                confidence=conf_arm,
                                is_low_confidence=conf_arm < vcfg.fused_confidence,
                                matched_via="icon+ocr",
                                ocr_text=clean_ocr_raw,
                                ocr_conf=ocr_conf,
                            )
                    # 明确处于『臂带』装备槽但无法唯一锁定具体臂带时，严禁回落成同名眼镜/面罩/圆帽/头盔！
                    return RecognitionResult(
                        cell=cell,
                        item=None,
                        confidence=0.0,
                        is_low_confidence=True,
                        matched_via="slot_blocked",
                        ocr_text=clean_ocr_raw,
                        ocr_conf=ocr_conf,
                    )
        if (
            len(norm_ocr_raw) >= 2
            or (has_cjk_raw and len(norm_ocr_raw) == 1)
            or ((not has_cjk_raw) and cell.cols == 1 and cell.rows == 1 and norm_ocr_raw == "p")
        ) and dim_uids:
            # 单字中文简称与规范单字母弹药（P/T）仅限精确 99.0 召回；中文 3 字形近错字放宽召回再由视觉核验；
            # limit=32 确保 FMJ/HP/BT 等同名碰撞中所有散弹与弹药盒均进入视觉评分
            if (has_cjk_raw and len(norm_ocr_raw) == 1) or ((not has_cjk_raw) and len(norm_ocr_raw) == 1):
                recall_min = 99.0
            else:
                recall_min = 66.0 if has_cjk_raw else 75.0
            dim_text_hits = self.db.match_short_name(
                clean_ocr_raw, candidate_uids=dim_uids, limit=32, min_score=recall_min
            )
            extra_uids = [it.uid for it, _ in dim_text_hits if it.uid not in visual_score_map]
            if extra_uids:
                extra_visual = i_idx.score_specific_uids(
                    bgr_crop, cols=cell.cols, rows=cell.rows, uids=extra_uids
                )
                # 仅在已有缓存向量 q_embs 时做 0.01ms 内存点积融合，绝不在此处触发未批量化的单格 ONNX 推理！
                if q_embs is not None and d_idx is not None and d_idx.enabled:
                    extra_deep = d_idx.score_specific_uids_from_emb(
                        q_embs, cols=cell.cols, rows=cell.rows, uids=extra_uids
                    )
                    for u in extra_uids:
                        ps = extra_visual.get(u, 0.0)
                        ds = extra_deep.get(u, 0.0)
                        if ps > 0.0 and ds > 0.0:
                            # 1×1 视觉易混球形物按 DINOv2 语义主导 (0.64/0.36)，防止像素模板盖过语义
                            extra_visual[u] = (
                                0.64 * ds + 0.36 * ps
                                if (cell.cols == 1 and cell.rows == 1 and ds >= 0.40)
                                else (0.48 * ds + 0.52 * ps)
                            )
                        elif ds > 0.0:
                            extra_visual[u] = 0.80 * ds
                visual_score_map.update(extra_visual)
            for it, _ in dim_text_hits:
                if it.uid not in seen:
                    seen.add(it.uid)
                    pool_uids.append(it.uid)

        matches = (
            self.db.match_short_name(
                clean_ocr_raw,
                candidate_uids=pool_uids,
                limit=32,
                min_score=60.0,
            )
            if pool_uids
            else []
        )

        clean_ocr = clean_ocr_raw
        has_cjk = has_cjk_raw

        # 多格视觉 Top-1 + 单字中文尾字相互印证（提高视觉门槛至 >=0.65 / margin>=0.08，并严禁极泛化单字命中 >=5万高价易混配件！）
        if (
            has_cjk
            and len(norm_ocr_raw) == 1
            and ocr_conf >= 0.70
            and cell.cols * cell.rows >= 2
            and visual_cands
            and not visual_cands[0].has_visual_twin
            and visual_cands[0].score >= 0.65
            and (len(visual_cands) == 1 or (visual_cands[0].score - visual_cands[1].score) >= 0.08)
        ):
            top_v_item = self.db.get(visual_cands[0].uid)
            if (
                top_v_item is not None
                and top_v_item.best_price > 0
                and norm_ocr_raw in normalize_text(top_v_item.short_name)
                and not ("安全箱" in top_v_item.name and top_v_item.best_price == 0)
                and not (
                    norm_ocr_raw in NON_SPECIFIC_SINGLE_CJK
                    and top_v_item.best_price >= 50_000
                    and any(t in ("mods", "keys", "ammo", "ammoBox") for t in top_v_item.tags)
                )
            ):
                conf_mc = max(0.78, min(0.90, visual_cands[0].score + 0.18))
                return RecognitionResult(
                    cell=cell,
                    item=top_v_item,
                    confidence=conf_mc,
                    is_low_confidence=conf_mc < vcfg.fused_confidence,
                    matched_via="icon+ocr",
                    ocr_text=ocr_text,
                    ocr_conf=ocr_conf,
                )

        # 特殊装备栏兜底：战局/仓库中的 1×1 特殊装备槽可放置实际占格 2×1 的 CMS / 信号枪 / 摄像头等
        area_cells = cell.cols * cell.rows
        top_dim_text = matches[0][1] if matches else 0.0
        if (
            area_cells == 1
            and top_dim_text < 90.0
            and ocr_conf >= 0.84
            and ((has_cjk and len(clean_ocr) >= 2) or len(clean_ocr) >= 3)
        ):
            sp_hits = self.db.match_short_name(
                clean_ocr, candidate_uids=None, limit=6, min_score=98.0
            )
            sp_valid = [
                (it, sc)
                for it, sc in sp_hits
                if ("specialSlot" in it.tags or "meds" in it.tags) and it.best_price > 0
            ]
            if len(sp_valid) == 1:
                sp_item, sp_sc = sp_valid[0]
                conf_sp = min(0.90, (sp_sc / 100.0) * min(1.0, ocr_conf))
                return RecognitionResult(
                    cell=cell,
                    item=sp_item,
                    confidence=conf_sp,
                    is_low_confidence=conf_sp < vcfg.fused_confidence,
                    matched_via="icon+ocr",
                    ocr_text=ocr_text,
                )

        # Step 4B-2：滚动下边界截半格受控恢复（先于同尺寸前缀模糊匹配执行，避免截半多格被同前缀 1×1 配件误标）
        clipped_res = self._try_recover_scroll_clipped_cell(
            cell=cell,
            bgr_crop=bgr_crop,
            clean_ocr=clean_ocr,
            norm_ocr_raw=norm_ocr_raw,
            ocr_text=ocr_text,
            ocr_conf=ocr_conf,
            has_cjk=has_cjk,
            matches=matches,
            visual_score_map=visual_score_map,
            q_embs=q_embs,
            d_idx=d_idx,
        )
        if clipped_res is not None:
            return clipped_res

        # 滚动底边/局部裁切/轻微单排错并兜底（仅限单排/单列 1×N / N×1 且 <=3 格，不触碰 >=2×2 穿戴槽）
        is_bot_clipped_1x1 = cell.cols == 1 and cell.rows == 1 and cell.h < int(round(cell.w * 0.82))
        if (
            (cell.cols == 1 or cell.rows == 1)
            and area_cells <= 3
            and top_dim_text < 90.0
            and (
                ocr_conf >= 0.85
                or (is_bot_clipped_1x1 and has_cjk and len(norm_ocr_raw) >= 3 and ocr_conf >= 0.80)
            )
            and (
                (has_cjk and len(norm_ocr_raw) >= 2)
                or (not has_cjk and len(norm_ocr_raw) >= 4)
                or (not has_cjk and is_bot_clipped_1x1 and len(norm_ocr_raw) == 3 and ocr_conf >= 0.90)
            )
            and not is_dogtag_2x1_slot_ocr(cell, raw_lower)
        ):
            edge_hits = self.db.match_short_name(
                clean_ocr, candidate_uids=None, limit=8, min_score=99.0
            )
            has_major_gear_same_name = any(
                any(t in MAJOR_GEAR_TAGS for t in it.tags) and (it.width * it.height) >= 4
                for it, _ in edge_hits
            )
            edge_valid = [
                (it, sc)
                for it, sc in edge_hits
                if it.best_price > 0
                and it.width > 0
                and it.height > 0
                and not (
                    area_cells >= 2
                    and (it.width * it.height) == 1
                    and any(k in it.name for k in ("臂带", "盔罩"))
                )
                and not (
                    has_major_gear_same_name
                    and (it.width * it.height) <= 2
                    and any(k in it.name for k in ("臂带", "盔罩", "防尘盖", "导轨"))
                )
                and (
                    it.width == cell.cols
                    or it.height == cell.rows
                    or it.width == cell.rows
                    or it.height == cell.cols
                )
                and abs((it.width * it.height) - area_cells) <= 2
            ]
            if len(edge_valid) == 1 and (
                edge_valid[0][0].best_price < 100_000 or ocr_conf >= 0.92
            ):
                e_item, e_sc = edge_valid[0]
                conf_e = min(0.88, (e_sc / 100.0) * min(1.0, ocr_conf))
                return RecognitionResult(
                    cell=cell,
                    item=e_item,
                    confidence=conf_e,
                    is_low_confidence=conf_e < vcfg.fused_confidence,
                    matched_via="icon+ocr",
                    ocr_text=ocr_text,
                    ocr_conf=ocr_conf,
                )

        # 装备栏兜底：穿在身上的护目镜/防弹衣/背包/胸挂/近战/手枪在 UI 中固定按 2×2 槽位显示（主武器为 ≥4 格），
        # 与物品库实际占格（如 4×5 背包 / 1×3 冰镐 / 2×1 护目镜 / 1×1 面罩）不同。
        _equip_tags = {
            "wearable",
            "rig",
            "backpack",
            "headphones",
            "glasses",
            "helmet",
            "armor",
            "gun",
            "preset",
            "container",
        }
        eq_query = clean_ocr
        # 左侧主武器槽（>=8格即 4×2/5×2）：清理末尾中文口径词与多余后缀
        is_large_weapon_slot = area_cells >= 8 and max(cell.cols, cell.rows) >= 4 and min(cell.cols, cell.rows) >= 2
        if is_large_weapon_slot and eq_query.endswith("毫米"):
            eq_query = eq_query[:-2].strip()
        top_dim_item = matches[0][0] if matches else None
        top_dim_is_zero_secure_box = (
            top_dim_item is not None
            and top_dim_item.best_price == 0
            and "安全箱" in top_dim_item.name
            and visual_score_map.get(top_dim_item.uid, 0.0) < 0.45
        )
        if (
            area_cells >= 4
            and (top_dim_text < 98.0 or top_dim_is_zero_secure_box)
            and ocr_conf >= 0.76
            and (
                (has_cjk and len(eq_query) >= 2)
                or len(eq_query) >= 3
            )
        ):
            # 若同尺寸桶已有模糊高分（90<=top_dim_text<98，如 2×2 Maska/6B47），仅当跨尺寸全局存在精确 99+ 命中
            # （如折叠 2×2 AKS-74U 精确压过同桶模糊 AKS-74）才走装备栏兜底，避免覆盖同尺寸变体视觉精排！
            eq_min_score = (
                99.0
                if (top_dim_text >= 90.0 and not top_dim_is_zero_secure_box)
                else (83.0 if is_large_weapon_slot else 94.0)
            )
            global_hits = self.db.match_short_name(
                eq_query, candidate_uids=None, limit=12, min_score=eq_min_score
            )
            equip_hits = [
                (it, sc)
                for it, sc in global_hits
                if (
                    any(t in _equip_tags for t in it.tags)
                    and "barter" not in it.tags
                    and not ("安全箱" in it.name and it.best_price == 0)
                    # 大武器槽低分扩展 (<94.0) 仅限 gun/preset 且排除零散小配件，确保 Saiga 12ga v.10 / Vector9x19 精准命中！
                    and (sc >= 94.0 or ("gun" in it.tags or "preset" in it.tags))
                    # 严禁被弹窗遮挡出的竖向 1 列细条（如 1×5 缝隙）误命中 >=2×2 大背包/胸挂（保留底边水平半行 5×1 武器箱！）
                    and not (cell.cols == 1 and cell.rows >= 4 and min(it.width, it.height) >= 2)
                )
            ]
            if equip_hits:
                best_eq_sc = equip_hits[0][1]
                tied_eq = [(it, sc) for it, sc in equip_hits if sc >= best_eq_sc - 3.0]
                # 同家族前缀变体补入（如 OCR='Maska-1SCh' 时把 'Maska-1SCh KE' 纳入前景颜色/轮廓消歧！）
                q_norm_eq = normalize_text(eq_query)
                if q_norm_eq and len(q_norm_eq) >= 5:
                    for it, sc in equip_hits:
                        if (it, sc) not in tied_eq and normalize_text(it.short_name).startswith(q_norm_eq):
                            tied_eq.append((it, sc))
                tied_norms = {it.short_name.lower() for it, _ in tied_eq}
                all_prefix_family = all(normalize_text(it.short_name).startswith(q_norm_eq) for it, _ in tied_eq) if q_norm_eq else False
                if len(tied_norms) == 1 or len(tied_eq) == 1 or all_prefix_family:
                    # 强制对所有同名/同族穿戴变体做跨分桶视觉+绝对色度明暗精排（修复 Maska Killa / M32黑白 / BlackRock / 半面巾！）
                    tied_uids = [it.uid for it, _ in tied_eq]
                    det_eq_vis = (
                        i_idx.score_specific_uids_detailed(
                            bgr_crop, cell.cols, cell.rows, tied_uids, any_bucket=True
                        )
                        if hasattr(i_idx, "score_specific_uids_detailed") and len(tied_eq) > 1
                        else {}
                    )
                    abs_eq_col = self._score_abs_color_variants(bgr_crop, tied_uids, cell=cell) if len(tied_eq) > 1 else {}
                    ocr_low_full = ocr_text.lower()

                    def _variant_keyword_bonus(it: ItemRecord) -> float:
                        nm = it.name.lower()
                        enm = it.en_name.lower()
                        bonus = 0.0
                        if ("数字" in ocr_low_full or "数码" in ocr_low_full) and ("数码" in nm or "数字" in nm or "flora" in enm):
                            bonus += 0.35
                        if "tan" in ocr_low_full and ("沙" in nm or "黄" in nm or "tan" in enm):
                            bonus += 0.25
                        if "killa" in ocr_low_full and "killa" in nm:
                            bonus += 0.35
                        if "vi" in ocr_low_full and "vi" in nm:
                            bonus += 0.25
                        if "goons" in ocr_low_full and "goons" in nm:
                            bonus += 0.35
                        return bonus

                    def _equip_rank(pair: tuple[ItemRecord, float]) -> tuple[float, int, int, int]:
                        it, sc = pair
                        is_armband = 1 if ("臂带" in it.name or "盔罩" in it.name) else 0
                        is_major_gear = 0 if any(
                            t in it.tags
                            for t in ("rig", "backpack", "armor", "helmet", "glasses", "headphones", "preset", "gun")
                        ) else 1
                        is_noflea = 1 if "noFlea" in it.tags else 0
                        comb, c_sim, g_sc = det_eq_vis.get(it.uid, (visual_score_map.get(it.uid, 0.0), 0.0, 0.0))
                        a_col = abs_eq_col.get(it.uid, 0.5)
                        vis_rank = 0.28 * comb + 0.26 * c_sim + 0.16 * max(0.0, g_sc) + 0.30 * a_col + _variant_keyword_bonus(it)
                        # 同族穿戴槽优先真实装备（头盔/胸挂/背包）而非 1×1 臂带/盔罩
                        return (is_armband, -(round(sc * 0.008, 3) + vis_rank), is_major_gear, is_noflea)

                    tied_eq.sort(key=_equip_rank)
                    equip_item, eq_score = tied_eq[0]
                    # 多变体穿戴/武器槽价格感知防盲猜：若前两名非同物默认对、视觉/色度极近 (<0.03) 且存在 >=2.2x (>=10万) 高价差，主动抑制！
                    if len(tied_eq) >= 2:
                        sec_eq_item = tied_eq[1][0]
                        b_sn = equip_item.short_name.replace(" 默认", "").replace(" Default", "").strip()
                        s_sn = sec_eq_item.short_name.replace(" 默认", "").replace(" Default", "").strip()
                        same_def_pair = (equip_item.name == sec_eq_item.name) or (
                            b_sn == s_sn and ("默认" in equip_item.short_name or "默认" in sec_eq_item.short_name)
                        )
                        if (
                            (not same_def_pair)
                            and equip_item.best_price > 0
                            and sec_eq_item.best_price > 0
                            and not self.fusion_matcher.is_price_consistent_set([equip_item, sec_eq_item])
                        ):
                            p_hi_e = max(equip_item.best_price, sec_eq_item.best_price)
                            p_lo_e = max(1, min(equip_item.best_price, sec_eq_item.best_price))
                            r1_v = -_equip_rank(tied_eq[0])[1]
                            r2_v = -_equip_rank(tied_eq[1])[1]
                            if p_hi_e >= 100_000 and (p_hi_e / float(p_lo_e)) >= 2.2 and (r1_v - r2_v) < 0.03:
                                return RecognitionResult(
                                    cell=cell,
                                    item=None,
                                    confidence=0.0,
                                    is_low_confidence=True,
                                    matched_via="price_ambiguous",
                                    ocr_text=ocr_text,
                                    ocr_conf=ocr_conf,
                                )
                    equip_item = self._prefer_weapon_preset(equip_item, cell)
                    conf_eq = min(0.92, (eq_score / 100.0) * min(1.0, ocr_conf))
                    return RecognitionResult(
                        cell=cell,
                        item=equip_item,
                        confidence=conf_eq,
                        is_low_confidence=conf_eq < vcfg.fused_confidence,
                        matched_via="icon+ocr",
                        ocr_text=ocr_text,
                        ocr_conf=ocr_conf,
                    )
            else:
                secure_hits = [
                    (it, sc)
                    for it, sc in global_hits
                    if "安全箱" in it.name and it.best_price == 0
                ]
                if secure_hits:
                    sec_item, sec_sc = secure_hits[0]
                    conf_sec = min(0.92, (sec_sc / 100.0) * min(1.0, ocr_conf))
                    return RecognitionResult(
                        cell=cell,
                        item=sec_item,
                        confidence=conf_sec,
                        is_low_confidence=conf_sec < vcfg.fused_confidence,
                        matched_via="icon+ocr",
                        ocr_text=ocr_text,
                        ocr_conf=ocr_conf,
                    )

        # 全名子串兜底：处理客户端简称写成英文型号而 DB shortName 为中文的枪械/装备
        if (
            area_cells >= 2
            and top_dim_text < 85.0
            and ocr_conf >= 0.60
            and len(clean_ocr) >= 5
            and not has_cjk
        ):
            fn_min_sc = 78.0 if len(clean_ocr) >= 7 else 90.0
            full_hits = self.db.match_full_name(clean_ocr, limit=6, min_score=fn_min_sc)
            gun_gear_hits = [
                (it, sc)
                for it, sc in full_hits
                if (
                    any(t in _equip_tags for t in it.tags)
                    and it.best_price > 0
                    and not (cell.cols == 1 and cell.rows >= 4 and min(it.width, it.height) >= 2)
                    and not (
                        area_cells >= 4
                        and max(1, it.width * it.height) <= area_cells * 0.55
                        and sc < 92.0
                    )
                    and (
                        area_cells >= 4
                        or (it.width, it.height) in {(cell.cols, cell.rows), (cell.rows, cell.cols)}
                    )
                )
            ]
            if gun_gear_hits:
                gun_gear_hits.sort(
                    key=lambda p: (
                        -int(round(p[1] * 10)),
                        0 if "preset" in p[0].tags else 1,
                        1 if "noFlea" in p[0].tags else 0,
                    )
                )
                matched_gear, mg_sc = gun_gear_hits[0]
                matched_gear = self._prefer_weapon_preset(matched_gear, cell)
                conf_mg = min(0.90, (mg_sc / 100.0) * min(1.0, ocr_conf))
                return RecognitionResult(
                    cell=cell,
                    item=matched_gear,
                    confidence=conf_mg,
                    is_low_confidence=conf_mg < vcfg.fused_confidence,
                    matched_via="icon+ocr",
                    ocr_text=ocr_text,
                    ocr_conf=ocr_conf,
                )

        # Step 4B-3A：混合闭集 CTC 全格似然打分（复用单次前向 `(T, 18710)` 矩阵，零额外推理，覆盖孪生/编号钥匙/弹药/模糊读数格）
        ctc_res: CtcScoreResult | None = None
        ctc_boosted_uids: set[str] = set()
        if (
            self.enable_ctc
            and rec_probs is not None
            and self._should_run_ctc_scoring(cell, visual_cands, ocr_text, ocr_conf, matches)
        ):
            ctc_scorer = self._get_ctc_scorer()
            if ctc_scorer is not None:
                t_ctc = time.perf_counter()
                ctc_res = self._score_title_ctc(
                    ctc_scorer, rec_probs, cell, visual_cands, clean_ocr, raw_stripped
                )
                self._active_ctc_ms += (time.perf_counter() - t_ctc) * 1000.0
                # 当 CTC 闭集前向似然以绝对优势（has_runner_up 且 margin >= 2.2）指向与贪心解码不同的词库简称，
                # 且获得视觉前排/孪生支持、同时长度不显著短于原读数（杜绝短前缀如 'G17 9x19' / 'RIS II 9.5' 劫持长后缀真品！）时，安全提权/注入 matches！
                ctc_best_norm = normalize_text(ctc_res.best_short_name) if ctc_res is not None else ""
                if (
                    ctc_res is not None
                    and ctc_res.has_runner_up
                    and ctc_best_norm
                    and ctc_res.margin >= 2.2
                    and (
                        ctc_res.best_logp > -6.5
                        or (not matches and ctc_res.best_logp > -14.0 and ctc_res.margin >= 8.0)
                    )
                    and ctc_best_norm != norm_ocr_raw
                    and len(ctc_best_norm) >= max(2, len(norm_ocr_raw) - 1)
                ):
                    top_vis_set = {c.uid for c in visual_cands[:6]}
                    if visual_cands and visual_cands[0].has_visual_twin:
                        top_vis_set.update(visual_cands[0].twin_uids)
                    top_v_best = visual_cands[0].score if visual_cands else 0.0
                    ctc_top_uids = [
                        u for u, lp in ctc_res.uid_logp.items() if lp >= ctc_res.best_logp - 0.5
                    ]
                    ctc_vis_backed = any(
                        (u in top_vis_set) or (visual_score_map.get(u, 0.0) >= top_v_best - 0.08)
                        for u in ctc_top_uids
                    )
                    if ctc_vis_backed:
                        uid_to_idx = {it.uid: idx_m for idx_m, (it, _) in enumerate(matches)}
                        newly_injected_uids: list[str] = []
                        changed_matches = False
                        for u in ctc_top_uids:
                            if u in uid_to_idx:
                                idx_m = uid_to_idx[u]
                                it_e, old_sc = matches[idx_m]
                                if it_e.best_price > 0 and old_sc < 99.2:
                                    matches[idx_m] = (it_e, 99.2)
                                    ctc_boosted_uids.add(u)
                                    changed_matches = True
                                continue
                            it_c = self.db.get(u)
                            if it_c is not None and it_c.best_price > 0:
                                matches.append((it_c, 99.2))
                                uid_to_idx[u] = len(matches) - 1
                                ctc_boosted_uids.add(u)
                                newly_injected_uids.append(u)
                                changed_matches = True
                        if newly_injected_uids and hasattr(i_idx, "score_specific_uids_detailed"):
                            inj_vis = i_idx.score_specific_uids_detailed(
                                bgr_crop,
                                cols=cell.cols,
                                rows=cell.rows,
                                uids=newly_injected_uids,
                                any_bucket=(cell.cols == 2 and cell.rows == 2),
                            )
                            for u_inj, (comb_inj, _, _) in inj_vis.items():
                                if comb_inj > visual_score_map.get(u_inj, -1.0):
                                    visual_score_map[u_inj] = comb_inj
                        if changed_matches:
                            matches.sort(key=lambda p: p[1], reverse=True)

        if not matches:
            return None

        # 局部切角防劫持门控：小尺寸桶仅命中模糊项 (<96.0) 且无视觉 Top-1 强证实时，检查是否精确匹配大装备
        global_exact_major: list[ItemRecord] = []
        if area_cells <= 2 and len(norm_ocr_raw) >= 3:
            g_ex = self.db.match_short_name(clean_ocr, candidate_uids=None, limit=8, min_score=99.0)
            gear_check_tags = ("rig", "backpack", "helmet", "armor", "gun", "preset") if area_cells == 1 else MAJOR_GEAR_TAGS
            global_exact_major = [
                it for it, _ in g_ex
                if (any(t in gear_check_tags for t in it.tags) and (it.width * it.height) >= 4)
                or ("gun" in it.tags and (it.width * it.height) >= 2)
            ]
            top_v_uids = {c.uid for c in visual_cands[:3] if c.score >= 0.55}
            top_match_visually_confirmed = any(it.uid in top_v_uids for it, _ in matches[:6])
            if global_exact_major and matches[0][1] < 96.0 and not top_match_visually_confirmed:
                return None

        exact_tie_count = sum(1 for _, sc in matches if sc >= 99.0)
        has_exact_in_matches = exact_tie_count > 0

        # 存在精确同名或多候选近分时（含形近混淆前缀截断家族），同步计算分桶详细视觉分 + 缓存前景绝对色度明暗分
        conf_ocr_raw = norm_ocr_raw.translate(_CONFUSABLE_TRANS) if (not has_cjk and len(norm_ocr_raw) >= 5) else ""

        def _is_prefix_sibling(sn_raw: str) -> bool:
            sn_n = normalize_text(sn_raw)
            if sn_n.startswith(norm_ocr_raw) and sn_n != norm_ocr_raw:
                return True
            if conf_ocr_raw:
                sn_c = sn_n.translate(_CONFUSABLE_TRANS)
                if sn_c.startswith(conf_ocr_raw) and sn_c != conf_ocr_raw:
                    return True
            return False

        has_prefix_sibling = (
            len(norm_ocr_raw) >= 5
            and any(sc < 99.0 and _is_prefix_sibling(it.short_name) for it, sc in matches[:12])
        )
        need_detailed_disambig = (
            exact_tie_count > 1
            or has_prefix_sibling
            or (len(matches) >= 2 and (matches[0][1] - matches[1][1]) <= 6.0)
        )
        det_vis_map: dict[str, tuple[float, float, float]] = {}
        abs_col_map: dict[str, float] = {}
        if need_detailed_disambig:
            top_disambig_uids = [
                it.uid
                for idx_m, (it, sc) in enumerate(matches)
                if sc >= matches[0][1] - 6.0
                or (idx_m < 16 and sc >= matches[0][1] - 16.0)
                or (idx_m < 16 and len(norm_ocr_raw) >= 5 and _is_prefix_sibling(it.short_name))
            ]
            if hasattr(i_idx, "score_specific_uids_detailed"):
                is_equip_2x2 = cell.cols == 2 and cell.rows == 2
                det_vis_map = i_idx.score_specific_uids_detailed(
                    bgr_crop,
                    cols=cell.cols,
                    rows=cell.rows,
                    uids=top_disambig_uids,
                    any_bucket=is_equip_2x2,
                )
            abs_col_map = self._score_abs_color_variants(bgr_crop, top_disambig_uids, cell=cell)
        elif norm_ocr_raw == "钥匙":
            abs_col_map = self._score_abs_color_variants(bgr_crop, [it.uid for it, _ in matches[:6]], cell=cell)

        # 前缀截断家族视觉提权：将视觉/绝对色度显著领先的前缀延伸兄弟项纳入精确并列参与公平视觉决胜
        promoted_prefix_uids: set[str] = set()
        if has_prefix_sibling and matches and matches[0][1] >= 94.0:
            base_it = matches[0][0]
            base_dc = det_vis_map.get(base_it.uid, (visual_score_map.get(base_it.uid, 0.0), 0.5, 0.0))
            base_ac = abs_col_map.get(base_it.uid, 0.5)
            for sib_it, sib_sc in matches[1:12]:
                if sib_sc >= 78.0 and _is_prefix_sibling(sib_it.short_name):
                    sib_dc = det_vis_map.get(sib_it.uid, (visual_score_map.get(sib_it.uid, 0.0), 0.5, 0.0))
                    sib_ac = abs_col_map.get(sib_it.uid, 0.5)
                    if (
                        (sib_dc[0] - base_dc[0]) >= 0.08
                        or (sib_dc[1] - base_dc[1]) >= 0.08
                        or (sib_ac - base_ac) >= 0.10
                    ):
                        promoted_prefix_uids.add(sib_it.uid)
                        exact_tie_count += 1

        # 弹药同简称碰撞堆叠上限物理剪枝（复用单帧缓存）
        observed_ammo_stack = 0
        ammo_cands = [it for it, sc in matches if sc >= 95.0 and "ammo" in it.tags]
        if (
            len(ammo_cands) >= 2
            and len({it.stack_max_size for it in ammo_cands}) >= 2
            and self.ocr.enabled
            and area_cells == 1
        ):
            max_s_all = max(it.stack_max_size for it in ammo_cands)
            s_key = (cell.x, cell.y, cell.w, cell.h)
            cached_stk = self._active_stack_cache.get(s_key)
            if cached_stk is not None:
                observed_ammo_stack = cached_stk
            else:
                observed_ammo_stack = self.ocr.read_stack_count(bgr_crop, max_stack=max_s_all)
                self._active_stack_cache[s_key] = observed_ammo_stack

        # Step 4B-2：仅当候选池存在不同官方 `background_color` 时计算帧白平衡校正后的格底软加权（绝不硬过滤）
        bg_bonus_map: dict[str, float] = {}
        top_bg_pool = matches[:10]
        distinct_bgs = {
            (it.background_color or "default").strip().lower()
            for it, _ in top_bg_pool
            if (it.background_color or "default").strip().lower() in _BG_COLOR_LAB_PROTOTYPES
        }
        if len(distinct_bgs) >= 2 and bgr_crop is not None and bgr_crop.size > 0:
            obs_bg_lab = self._extract_cell_bg_lab(cell, bgr_crop)
            if obs_bg_lab is not None:
                raw_bg_sims = {
                    it.uid: self._bg_color_soft_similarity(obs_bg_lab, it.background_color)
                    for it, _ in top_bg_pool
                }
                if raw_bg_sims:
                    mean_bg_sim = sum(raw_bg_sims.values()) / float(len(raw_bg_sims))
                    for uid_b, sim_b in raw_bg_sims.items():
                        bg_bonus_map[uid_b] = float(
                            np.clip((sim_b - mean_bg_sim) * 0.032, -0.025, 0.025)
                        )

        # Step 4B-3A：闭集精确 CTC 对数似然软特征
        ctc_bonus_map: dict[str, float] = {}
        if ctc_res is not None and ctc_res.uid_logp:
            scored_in_m = [
                (it.uid, normalize_text(it.short_name), ctc_res.uid_logp[it.uid])
                for it, _ in matches[:12]
                if it.uid in ctc_res.uid_logp
            ]
            if len({sn_k for _, sn_k, _ in scored_in_m}) >= 2:
                max_lp_m = max(lp for _, _, lp in scored_in_m)
                for u_c, _sn_k, lp_c in scored_in_m:
                    ctc_bonus_map[u_c] = float(np.clip((lp_c - max_lp_m) * 0.025, -0.10, 0.0))

        # Step 4B-3B：零训练对齐 CIE Lab 像素残差重排
        lab_res_map: dict[str, LabResidualScore] = {}
        lab_bonus_map: dict[str, float] = {}
        has_lab_budget = (
            self._active_budget_deadline_ts <= 0.0
            or (self._active_budget_deadline_ts - time.perf_counter()) >= 0.22
        )
        if (
            self.enable_lab_reranker
            and has_lab_budget
            and len(matches) >= 2
            and bgr_crop is not None
            and bgr_crop.size > 0
        ):
            top_m_sc = matches[0][1]
            lab_pool: list[tuple[float, int, str, int, int]] = []
            seen_lab_u: set[str] = set()
            for it, sc in matches:
                eff_sc = 99.5 if it.uid in promoted_prefix_uids else sc
                if eff_sc < top_m_sc - 4.0 or it.best_price <= 0 or it.uid in seen_lab_u:
                    continue
                if observed_ammo_stack > 1 and "ammoBox" in it.tags:
                    continue
                if observed_ammo_stack > 1 and "ammo" in it.tags and it.stack_max_size < observed_ammo_stack:
                    continue
                if (it.width == cell.cols and it.height == cell.rows) or (
                    it.width == cell.rows and it.height == cell.cols
                ):
                    seen_lab_u.add(it.uid)
                    prio = visual_score_map.get(it.uid, 0.0) + (0.05 if it.uid in promoted_prefix_uids else 0.0)
                    lab_pool.append((prio, it.best_price, it.uid, it.width, it.height))
            if len(lab_pool) >= 2:
                lab_pool.sort(key=lambda t: t[0], reverse=True)
                max_prio = lab_pool[0][0]
                pruned_lab = [t for t in lab_pool if t[0] >= max_prio - 0.38][:8]
                if len(pruned_lab) < 2:
                    pruned_lab = lab_pool[:2]
                prices_l = [t[1] for t in pruned_lab if t[1] > 0]
                has_price_spread = bool(prices_l) and (max(prices_l) / float(max(1, min(prices_l))) > 1.12)
                if len(pruned_lab) >= 2 and has_price_spread:
                    lab_cands = [(u, iw, ih) for _pr, _p, u, iw, ih in pruned_lab]
                    t_lab = time.perf_counter()
                    lab_res_map = self.lab_reranker.score_candidates(
                        bgr_crop,
                        cell.cols,
                        cell.rows,
                        lab_cands,
                        wb_lab_offset=self._active_frame_wb_lab,
                    )
                    self._active_lab_ms += (time.perf_counter() - t_lab) * 1000.0
                    if len(lab_res_map) >= 2 and max(r.similarity for r in lab_res_map.values()) >= 0.42:
                        mean_lab_s = sum(r.similarity for r in lab_res_map.values()) / float(len(lab_res_map))
                        for u_l, lr in lab_res_map.items():
                            lab_bonus_map[u_l] = float(
                                np.clip((lr.similarity - mean_lab_s) * 0.14, -0.06, 0.06)
                            )

        # Step 4B-4：委托校准融合引擎执行硬护栏过滤、无价格偏置排序、概率校准与对称价格感知拒识
        scored_cands = self.fusion_matcher.score_candidates(
            cell=cell,
            matches=matches,
            visual_cands=visual_cands,
            visual_score_map=visual_score_map,
            det_vis_map=det_vis_map,
            abs_col_map=abs_col_map,
            bg_bonus_map=bg_bonus_map,
            ctc_bonus_map=ctc_bonus_map,
            lab_res_map=lab_res_map,
            lab_bonus_map=lab_bonus_map,
            promoted_prefix_uids=promoted_prefix_uids,
            ctc_boosted_uids=ctc_boosted_uids,
            clean_ocr=clean_ocr,
            raw_stripped=raw_stripped,
            norm_ocr_raw=norm_ocr_raw,
            ocr_conf=ocr_conf,
            has_cjk=has_cjk,
            observed_ammo_stack=observed_ammo_stack,
            global_exact_major=global_exact_major,
            exact_tie_count=exact_tie_count,
            has_exact_in_matches=has_exact_in_matches,
        )
        decision = self.fusion_matcher.evaluate_price_aware_decision(
            cell=cell,
            scored_cands=scored_cands,
            matches=matches,
            visual_cands=visual_cands,
            visual_score_map=visual_score_map,
            det_vis_map=det_vis_map,
            abs_col_map=abs_col_map,
            lab_res_map=lab_res_map,
            promoted_prefix_uids=promoted_prefix_uids,
            ctc_res=ctc_res,
            dim_uids=dim_uids,
            raw_stripped=raw_stripped,
            ocr_conf=ocr_conf,
            exact_tie_count=exact_tie_count,
        )
        if decision is None:
            return None
        if decision.item is None:
            return RecognitionResult(
                cell=cell,
                item=None,
                confidence=decision.confidence,
                is_low_confidence=True,
                matched_via=decision.matched_via,
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
            )

        best_item = self._prefer_weapon_preset(decision.item, cell)
        return self._guard_key_price_ambiguity(
            RecognitionResult(
                cell=cell,
                item=best_item,
                confidence=decision.confidence,
                is_low_confidence=decision.is_low_confidence,
                matched_via=decision.matched_via,
                variant_uncertain=decision.variant_uncertain,
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
                stack_count=(
                    observed_ammo_stack
                    if (best_item is not None and observed_ammo_stack > 1 and "ammo" in best_item.tags)
                    else 1
                ),
            ),
            i_idx,
        )

    def _prefer_weapon_preset(
        self,
        item: ItemRecord | None,
        cell: GridCellBox,
    ) -> ItemRecord | None:
        """规范化最终条目：
        1) 同名禁售/过时 <=1000₽ 弹药包克隆体自动映射至标准可上跳蚤同名弹药包；
        2) 命中裸枪机匣（gun）但实机框体明显更大时，优先映射到“默认”整枪预设价。
        """
        if item is None:
            return None
        if "ammoBox" in item.tags and (
            "noFlea" in item.tags or (item.best_price <= 1000 and item.flea_price <= 0)
        ):
            same_name_hits = self.db.match_full_name(item.name, limit=6, min_score=99.0)
            for cand, _ in same_name_hits:
                if (
                    cand.uid != item.uid
                    and "noFlea" not in cand.tags
                    and cand.best_price > item.best_price
                ):
                    return cand
        if "gun" not in item.tags:
            return item
        if cell.cols * cell.rows <= max(1, item.width * item.height):
            return item
        preset = self.db.default_weapon_preset(item)
        return preset if preset is not None and preset.best_price > item.best_price else item

    def _maybe_refine_on_hover(
        self,
        bgr_frame: np.ndarray,
        results: list[RecognitionResult],
        cursor_pos: tuple[int, int],
        cell_px: float,
        force: bool,
        now: float,
    ) -> None:
        """检测鼠标在低置信度物品上驻留 >= hover_dwell_ms，自动读取 Tooltip 全名精查。"""
        cx, cy = cursor_pos
        if self._last_cursor is None:
            self._last_cursor = (cx, cy)
            self._hover_since_ts = now
            return

        dist = abs(cx - self._last_cursor[0]) + abs(cy - self._last_cursor[1])
        if dist > 8:
            self._last_cursor = (cx, cy)
            self._hover_since_ts = now
            self._hover_scanned_key = None
            if not force:
                return

        dwell_ms = (now - self._hover_since_ts) * 1000.0
        if not force and dwell_ms < self.cfg.vision.hover_dwell_ms:
            return

        # 定位光标落在哪个已检测到的物品框内
        target_idx: int | None = None
        for idx, rec in enumerate(results):
            c = rec.cell
            if c.x <= cx <= c.x + c.w and c.y <= cy <= c.y + c.h:
                target_idx = idx
                break
        if target_idx is None:
            return

        target = results[target_idx]
        if not force and not target.is_low_confidence:
            return

        cell_key = (target.cell.x // 4, target.cell.y // 4, target.cell.cols, target.cell.rows)
        if not force and self._hover_scanned_key == cell_key:
            return

        tooltip_text, tooltip_conf = self.ocr.read_hover_tooltip(
            bgr_frame, cursor_x=cx, cursor_y=cy, cell_px=cell_px
        )
        self._hover_scanned_key = cell_key
        if not tooltip_text:
            return
        # 拦截耐久/装弹/纯数字等非物品全名噪音（如 "40/40"、"30/30"、"100/100"），杜绝误匹配 "400毫升WD-40"！
        tt_clean = tooltip_text.strip()
        if all(ch in "0123456789 ./:%+-" for ch in tt_clean):
            return
        meaningful_chars = sum(
            1 for ch in tt_clean if ch.isalpha() or ("\u4e00" <= ch <= "\u9fff")
        )
        if meaningful_chars < 2:
            return

        matches = self.db.match_full_name(tt_clean, limit=5, min_score=84.0)
        if not matches:
            return

        # 物理尺寸一致性校验：1×1 格（如钥匙卡）绝不能被邻格滞后 Tooltip 误覆写成 1×2/2×2 等不同尺寸物品！
        c = target.cell
        is_equip_2x2 = c.cols == 2 and c.rows == 2
        chosen_hit: tuple[ItemRecord, float] | None = None
        for cand_it, cand_sc in matches:
            if cand_it.width <= 0 or cand_it.height <= 0 or is_equip_2x2 or ("gun" in cand_it.tags):
                chosen_hit = (cand_it, cand_sc)
                break
            if (cand_it.width == c.cols and cand_it.height == c.rows) or (
                cand_it.width == c.rows and cand_it.height == c.cols
            ):
                chosen_hit = (cand_it, cand_sc)
                break
        if chosen_hit is None:
            return

        matched_item, text_score = chosen_hit
        qty = 1
        if matched_item.stack_max_size > 1 and self.ocr.enabled:
            c = target.cell
            crop = bgr_frame[
                max(0, c.y) : min(bgr_frame.shape[0], c.y + c.h),
                max(0, c.x) : min(bgr_frame.shape[1], c.x + c.w),
            ]
            qty = self.ocr.read_stack_count(crop, max_stack=matched_item.stack_max_size)
        hover_conf = round(min(0.995, (text_score / 100.0) * max(0.75, tooltip_conf)), 4)
        if hover_conf < self.cfg.vision.low_confidence_floor:
            return
        upgraded = RecognitionResult(
            cell=target.cell,
            item=matched_item,
            confidence=hover_conf,
            is_low_confidence=hover_conf < self.cfg.vision.fused_confidence,
            matched_via="hover_ocr",
            ocr_text=tooltip_text,
            stack_count=qty,
        )
        if self._guard_key_price_ambiguity(upgraded).item is None:
            return
        results[target_idx] = upgraded
        self.cache.upgrade_with_hover(upgraded)
        logger.debug("悬停精查命中: %s -> %s (%.1f)", tooltip_text, matched_item.name, text_score)
