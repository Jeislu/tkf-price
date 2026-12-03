"""方案 C 混合视觉识别管线：全盘自动贴标 + 同外观简称 OCR 消歧 + 悬停 Tooltip 精查兜底。"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from tkf_price.config import AppConfig
from tkf_price.data.deep_embedder import DeepVisualIndex
from tkf_price.data.icon_index import IconIndex, VisualCandidate, extract_fg_color_stats
from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.data.pricing import build_overlay_tag
from tkf_price.models import (
    GridCellBox,
    InspectWindowSummary,
    ItemRecord,
    OverlayTag,
    RecognitionResult,
)
from tkf_price.vision.ctc_scorer import CtcScoreResult, HybridCtcScorer
from tkf_price.vision.frame_cache import CellFrameCache
from tkf_price.vision.grid_detector import GridDetectionOutput, GridDetector
from tkf_price.vision.lab_reranker import AlignedLabReranker, LabResidualScore
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.state_detector import InventoryStateDetector
from tkf_price.vision.weapon_inspector import WeaponInspector
from tkf_price.vision.yolo_detector import (
    YOLO_MODEL_FILENAME,
    YoloDetectionResult,
    YoloGridDetector,
)

logger = logging.getLogger(__name__)
_NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_CONFUSABLE_TRANS = str.maketrans({"0": "o", "1": "l", "i": "l", "5": "s", "8": "b", "2": "z"})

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
    stage_ms: dict[str, float] = field(default_factory=dict)
    circuit_breakers: dict[str, int] = field(default_factory=dict)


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
        enable_ctc: bool = True,
        enable_lab_reranker: bool = True,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.icon_index = icon_index
        self.deep_index = deep_index
        self.ocr = ocr if ocr is not None else OcrEngine(enabled=True)
        self.skip_state_gate = skip_state_gate
        self.enable_ctc = bool(enable_ctc)
        self.enable_lab_reranker = bool(enable_lab_reranker)

        self.state_detector = InventoryStateDetector()
        self.grid_detector = GridDetector(
            resolution_preset=cfg.game.resolution,
            cell_px_override=cfg.game.cell_px_override,
        )
        if yolo_detector is not None:
            self.yolo_detector: YoloGridDetector | None = yolo_detector
        else:
            yolo_model_path = cfg.data.resolved_data_dir() / "models" / YOLO_MODEL_FILENAME
            cand_yolo = YoloGridDetector(yolo_model_path)
            self.yolo_detector = cand_yolo if cand_yolo.available else None
        self._last_yolo_out: YoloDetectionResult | None = None
        self.weapon_inspector = WeaponInspector(
            db=self.db,
            ocr=self.ocr,
            deep_index=self.deep_index,
            fused_confidence=cfg.vision.fused_confidence,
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
        self._icons_dir = cfg.data.resolved_data_dir() / "icons"
        self.lab_reranker = AlignedLabReranker(icons_dir=self._icons_dir)
        self._ctc_scorer: HybridCtcScorer | None = None
        self._ctc_init_attempted: bool = False
        self._ctc_db_snap_id: int = -1
        self._last_cell_rec_probs: np.ndarray | None = None
        self._active_ctc_ms: float = 0.0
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
        self._active_frame = None
        self._has_pending_work = False
        self._ctc_scorer = None
        self._ctc_init_attempted = False
        self._ctc_db_snap_id = -1
        self._last_cell_rec_probs = None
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
            return self._process_frame_impl(
                bgr_frame=bgr_frame,
                cursor_pos=cursor_pos,
                force_hover_scan=force_hover_scan,
                now_ts=now_ts,
            )
        finally:
            self._active_frame = None
            self._active_grid_regions = []
            self._active_frame_wb_lab = (0.0, 0.0, 0.0)
            self._active_crop_bg_cache = {}
            self._active_budget_deadline_ts = 0.0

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
                RecognitionResult(
                    cell=r.cell,
                    item=r.item,
                    confidence=r.confidence,
                    is_low_confidence=r.is_low_confidence,
                    matched_via="hover_ocr" if r.matched_via == "hover_ocr" else "cache",
                    ocr_text=r.ocr_text,
                    stack_count=r.stack_count,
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
                # 打开跳变或全屏大切换（如仓库 -> 商人交易界面 neg_07）执行 ~8ms 顶栏单行检查，彻底拦截误触发
                neg_ui = self.ocr.detect_negative_ui_screen(bgr_frame)
                if neg_ui is not None:
                    self.state_detector.reset()
                    is_open = False
            if not is_open:
                self.cache.clear()
                self._last_frame_thumb = None
                self._last_grid_out = None
                self._last_output = None
                self._has_pending_work = False
                return FrameOutput(
                    inventory_open=False,
                    cell_px=0.0,
                    tags=[],
                    results=[],
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )

        if pixels_static and self._last_grid_out is not None:
            grid_out = self._last_grid_out
        else:
            grid_out = self.grid_detector.detect(bgr_frame)
            self._last_grid_out = grid_out
        self.cache.begin_frame()
        results: list[RecognitionResult | None] = []
        pending_visual: list[tuple[int, GridCellBox, np.ndarray]] = []
        pending_ocr_only: list[tuple[int, GridCellBox, np.ndarray, list[VisualCandidate]]] = []
        has_pending_work = False
        fh, fw = bgr_frame.shape[:2]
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
                equip_x_limit = int(round(fw * 0.62))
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

        out = FrameOutput(
            inventory_open=True,
            cell_px=grid_out.cell_px,
            tags=tags,
            results=final_results,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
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
            return self._scan_snapshot_high_precision_impl(
                bgr_frame=bgr_frame,
                cursor_pos=cursor_pos,
                max_budget_sec=max_budget_sec,
            )
        finally:
            self._active_frame = None
            self._active_grid_regions = []
            self._active_frame_wb_lab = (0.0, 0.0, 0.0)
            self._active_crop_bg_cache = {}
            self._active_budget_deadline_ts = 0.0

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

        stage_ms: dict[str, float] = {}
        circuit_breakers: dict[str, int] = {}

        # 非背包界面极速守卫：
        # 1) ~1.5ms 纯几何状态检测直接秒拒 3D 跑图/跳蚤列表/改枪界面；
        #    若 Canny 因暗夜/双检视弹窗覆盖率过高返回 False，仅再花 ~0.3~6ms 校验顶栏是否正处于激活态『装备』页；
        # 2) ~10ms 单行 rec-only 顶栏标签检查拦截商人交易/跳蚤市场/武器构建界面；
        #    仅对低分辨率合成单测帧（fh < 640）跳过实机全屏门控。
        t_stage = time.perf_counter()
        if (not self.skip_state_gate) and fh >= 640 and fw >= 1000:
            sd_ok = self.state_detector.detect_raw(bgr_frame, already_active=False)
            if not sd_ok:
                sd_ok = bool(self.ocr.enabled and self.ocr.is_active_gear_screen(bgr_frame))
            if not sd_ok:
                stage_ms["state_gate"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
                return FrameOutput(
                    inventory_open=False,
                    cell_px=0.0,
                    tags=[],
                    results=[],
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    stage_ms=stage_ms,
                    circuit_breakers=circuit_breakers,
                )
            if self.ocr.enabled:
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

        t_stage = time.perf_counter()
        grid_out = self.grid_detector.detect(bgr_frame)
        stage_ms["grid_classic"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
        # Phase 2：纯 ONNX 合成训练 YOLO11n（~38ms）与经典亚像素网格混合融合（拆并框 / 修切框 / 补漏框 / 屏蔽检视窗）
        yolo_out: YoloDetectionResult | None = None
        if (
            self.yolo_detector is not None
            and self.yolo_detector.available
            and fh >= 640
            and fw >= 1000
        ):
            t_stage = time.perf_counter()
            yolo_out = self.yolo_detector.detect(bgr_frame)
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

        # Phase 3：先执行检视窗混合定位与标题核验（YOLO + 经典红 [X] 双通道，无检视窗时仅 ~1.5ms）；
        # 仅用通过真实标题核验的检视窗（+ YOLO 高置信检视窗）屏蔽跨骑/内部普通网格格，绝不因随机红斑误删仓库物品！
        t_stage = time.perf_counter()
        inspect_summaries: list[InspectWindowSummary] = []
        inspect_results: list[RecognitionResult] = []
        confirmed_inspect_boxes: list[tuple[int, int, int, int]] = []
        if fh >= 640 and fw >= 1000 and self.ocr.enabled:
            det_inspect_wins = self.weapon_inspector.detect_inspect_windows(
                bgr_frame,
                grid_out.cell_px,
                yolo_inspects=yolo_out.inspects if yolo_out is not None else None,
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
                    else min(1.50, (budget_ms - 650.0) / 1000.0)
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
            if yolo_out is not None:
                cpx_chk = self.weapon_inspector.resolve_inspect_cpx(grid_out.cell_px, fh)
                for ib in yolo_out.inspects:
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
        equip_x_limit = int(round(fw * 0.62))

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
        stage_ms["icon_match"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        # 2) Wave 1（像素 + 极速 rec-only 先行）：在 ~0.5s 内直接锁定 80%~88% 清晰物品，
        #    把 DINOv2 与拼图 DBNet 算力 100% 集中到真正疑难/穿戴/高价未决格（107 格满仓耗时从 3.8s 暴降至 ~1.9s！）
        t_stage = time.perf_counter()
        results: list[RecognitionResult] = []
        wave1_ocr_cache: list[tuple[str, float, np.ndarray | None]] = [("", 0.0, None)] * len(
            valid_cells
        )
        merged_cands: list[list[VisualCandidate]] = list(batch_visual)
        q_embs_list: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None] = [
            None
        ] * len(valid_cells)
        need_deep_indices: list[int] = []

        dense_frame = len(valid_cells) > 75
        w1_ocr_cut = 0
        w1_inv_cut = 0
        for idx_i, ((cell, crop), vc) in enumerate(zip(valid_cells, batch_visual, strict=True)):
            elapsed_w1_ms = (time.perf_counter() - t0) * 1000.0
            is_char_2x2 = cell.cols == 2 and cell.rows == 2 and cell.x < equip_x_limit
            # 极端慢机/满负载 CPU 争用下 Wave 1 硬预算保护（78% 预算后余格直接走零延迟视觉决策，严守 < 3s 硬上限）
            allow_ocr_w1 = elapsed_w1_ms < budget_ms * 0.78
            allow_inv_w1 = allow_ocr_w1 and ((not dense_frame) or (elapsed_w1_ms < budget_ms * 0.45))
            if not allow_ocr_w1:
                w1_ocr_cut += 1
            elif dense_frame and not allow_inv_w1:
                w1_inv_cut += 1
            self._last_cell_rec_probs = None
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

            # 左侧 2×2 穿戴槽、Wave 1 未确认/延迟格、易被右缘截断的超短 1~2 字符英文弹药简称（如 SPP->SP）
            # 以及 1×1 短英文低置信模糊读数（如 beg_11 SPP 误读 SFP conf=0.72~0.74）一律进入 DINOv2 + 拼图 DBNet 精扫！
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
            locked_in_wave1 = (
                (not defer)
                and (not is_char_2x2)
                and (not is_short_ammo_wave1)
                and rec.item is not None
                and (not rec.is_low_confidence)
                and (rec.confidence >= 0.75 or (rec.confidence >= 0.70 and w1_vis_confirmed))
                and (rec.item.best_price < 100_000 or rec.confidence >= 0.85)
            )
            if not locked_in_wave1:
                need_deep_indices.append(idx_i)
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

        # 用刚融合好的 DINOv2+像素向量重新核验 Wave 1 文本（0.01ms/格），已确凿的直接锁定不进 Wave 2！
        need_wave2: list[int] = []
        for idx_i in need_deep_indices:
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
                # 严禁将低置信 (<0.68) 编号钥匙误读强抬至 0.82 绕过护栏，同时必须透传 Wave 1 的 rec_probs！
                eff_w1_cf = w1_cf if w1_cf < 0.68 else max(0.82, w1_cf)
                refused = self._fuse_visual_and_shortname(
                    cell=cell,
                    bgr_crop=crop,
                    visual_cands=vc,
                    ocr_text=w1_txt,
                    ocr_conf=eff_w1_cf,
                    q_embs=qemb,
                    icon_index=icon_index,
                    deep_index=deep_index,
                    rec_probs=w1_probs,
                )
                if refused is not None and refused.matched_via in (
                    "slot_blocked",
                    "ambiguous_twin",
                    "ctc_ambiguous",
                ):
                    results[idx_i] = refused
                    # 高置信读数经 CTC 闭集证实存在单字符高价差歧义且视觉难分时直接锁定抑制，避免 Wave 2 无 probs 误覆写
                    if refused.matched_via == "ctc_ambiguous" and w1_cf >= 0.85:
                        continue
                    if refused.matched_via in ("slot_blocked", "ambiguous_twin"):
                        continue
                refused_vis_ok = bool(
                    vc
                    and refused is not None
                    and refused.item is not None
                    and any(c.uid == refused.item.uid and c.score >= 0.45 for c in vc[:3])
                )
                if (
                    refused is not None
                    and not refused.is_low_confidence
                    and refused.item is not None
                    and (refused.confidence >= 0.75 or (refused.confidence >= 0.70 and refused_vis_ok))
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
            need_wave2.append(idx_i)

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

        # Wave 2：高吞吐自适应分块拼图 DBNet det+rec（充裕时 16 格单次批处理免重复 CNN 固定开销，低余量缩块并在 520ms 处硬截断守 <3s！）
        t_stage = time.perf_counter()
        need_wave2.sort(
            key=lambda i: (
                0 if (merged_cands[i] and merged_cands[i][0].has_visual_twin) else 1,
                -(merged_cands[i][0].score if merged_cands[i] else 0.0),
            )
        )
        wave2_processed: set[int] = set()
        need_wave3: list[int] = []
        w2_chunk_sz = 16
        if need_wave2 and self.ocr.enabled:
            c_start = 0
            while c_start < len(need_wave2):
                rem_ms = budget_ms - (time.perf_counter() - t0) * 1000.0
                if rem_ms <= 520.0:
                    circuit_breakers["w2_budget_cut"] = len(need_wave2) - c_start
                    break
                eff_sz = 6 if rem_ms < 680.0 else (10 if rem_ms < 920.0 else w2_chunk_sz)
                chunk_idxs = need_wave2[c_start : c_start + eff_sz]
                c_start += eff_sz
                if hasattr(self.ocr, "read_short_names_batch_precise"):
                    w2_queries = [(valid_cells[i][1], valid_cells[i][0].cols, valid_cells[i][0].rows) for i in chunk_idxs]
                    w2_texts = self.ocr.read_short_names_batch_precise(w2_queries, enhanced=False, chunk_size=eff_sz)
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
                        # 若 Wave 1 已由 CTC 证实当前文本存在单字符高价差歧义，Wave 2 读出相同文本且无 rec_probs 时绝不解禁！
                        if (
                            cur.matched_via == "ctc_ambiguous"
                            and normalize_text(det_text) == normalize_text(cur.ocr_text)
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
                            cur.matched_via != "ctc_ambiguous"
                            or (
                                normalize_text(det_text) != normalize_text(cur.ocr_text)
                                and det_conf >= 0.90
                            )
                        )
                        if (
                            det_fused is not None
                            and allow_ctc_override
                            and (
                                det_fused.matched_via in ("slot_blocked", "ambiguous_twin", "ctc_ambiguous")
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
                        elif not cur_is_valid and cur.matched_via not in (
                            "slot_blocked",
                            "ambiguous_twin",
                            "ctc_ambiguous",
                        ):
                            # 仅在原本未确认时才回落纯视觉，绝不允许 Wave 2 覆盖已确认的有效 Wave 1 命中
                            best_rec = self._fallback_visual_decision(
                                cell=cell,
                                visual_cands=vc,
                                ocr_text=det_text or wave1_ocr_cache[idx_i][0],
                                ocr_conf=det_conf,
                            )
                    elif not cur_is_valid and cur.matched_via not in (
                        "slot_blocked",
                        "ambiguous_twin",
                        "ctc_ambiguous",
                    ):
                        # Wave 2 DBNet 返回空文本时，绝不放任低置信 Wave 1 噪字误杀清晰视觉命中
                        w1_t, w1_c, _w1_p = wave1_ocr_cache[idx_i]
                        best_rec = self._fallback_visual_decision(
                            cell=cell,
                            visual_cands=vc,
                            ocr_text=w1_t if w1_c >= 0.72 else "",
                            ocr_conf=w1_c if w1_c >= 0.72 else 0.0,
                        )
                    results[idx_i] = best_rec
                    if (
                        (best_rec.item is None or best_rec.is_low_confidence)
                        and best_rec.matched_via not in ("slot_blocked", "ambiguous_twin", "ctc_ambiguous")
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

        # Wave 3：自适应分块拼图 CLAHE+锐化增强精读（余量 <= 620ms 硬截断，杜绝末块冲破 3.0s SLA！）
        t_stage = time.perf_counter()
        if need_wave3 and self.ocr.enabled:
            c_start = 0
            while c_start < len(need_wave3):
                rem_ms = budget_ms - (time.perf_counter() - t0) * 1000.0
                if rem_ms <= 620.0:
                    circuit_breakers["w3_budget_cut"] = len(need_wave3) - c_start
                    break
                eff_w3_sz = 8 if rem_ms < 950.0 else 12
                chunk_idxs = need_wave3[c_start : c_start + eff_w3_sz]
                c_start += eff_w3_sz
                if hasattr(self.ocr, "read_short_names_batch_precise"):
                    w3_queries = [(valid_cells[i][1], valid_cells[i][0].cols, valid_cells[i][0].rows) for i in chunk_idxs]
                    w3_texts = self.ocr.read_short_names_batch_precise(w3_queries, enhanced=True, chunk_size=eff_w3_sz)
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
                        cur.matched_via == "ctc_ambiguous"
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

        # 对 Wave 2 因超密满仓超时未及 DBNet 的残留格，做一次严格纯视觉兜底（绝不卡在 defer 空态）
        t_stage = time.perf_counter()
        for idx_i in need_wave2:
            if idx_i not in wave2_processed:
                cur = results[idx_i]
                if (cur.item is None or cur.is_low_confidence) and cur.matched_via not in (
                    "slot_blocked",
                    "ambiguous_twin",
                    "ctc_ambiguous",
                ):
                    fb = self._fallback_visual_decision(
                        cell=valid_cells[idx_i][0],
                        visual_cands=merged_cands[idx_i],
                        ocr_text=wave1_ocr_cache[idx_i][0],
                        ocr_conf=wave1_ocr_cache[idx_i][1],
                    )
                    if (not fb.is_low_confidence) or cur.item is None:
                        results[idx_i] = fb

        # 2.5) 识别后几何校验与超尺寸合并框反拆（彻底消灭 299万武器箱印在医疗箱 / 164万SICC印在M433 / 6.7万PP-19印在Gen4，并救回被吞邻居！）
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
                # 枪械仅在垂直高度明显超出自身高度（如 3×5 把 3×2 PP-19 与下方 3×3 Gen4 合并）时才做纵向裁切
                if cell.rows <= max(it.height, 2) + 1:
                    continue
                dw, dh = cell.cols, min(cell.rows - 1, max(2, it.height))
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
            stack_deadline_ms = budget_ms if is_curr else (budget_ms - 30.0)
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

        final_results: list[RecognitionResult] = results
        if inspect_results:
            final_results.extend(inspect_results)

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

        stage_ms["post_split"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
        stage_ms["ctc"] = round(self._active_ctc_ms, 2)
        stage_ms["lab"] = round(self._active_lab_ms, 2)

        tags: list[OverlayTag] = []
        for rec in final_results:
            tag = build_overlay_tag(rec, self.cfg.display)
            if tag is not None:
                tags.append(tag)

        return FrameOutput(
            inventory_open=True,
            cell_px=grid_out.cell_px,
            tags=tags,
            results=final_results,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            inspect_summaries=inspect_summaries,
            stage_ms=stage_ms,
            circuit_breakers=circuit_breakers,
        )

    def refine_locked_output_on_hover(
        self,
        bgr_frame: np.ndarray,
        locked_out: FrameOutput,
        cursor_pos: tuple[int, int] | None,
    ) -> bool:
        """快捷键锁屏状态下，鼠标悬停到未识别格时触发一次按需 Tooltip 精查并刷新价签（零全屏重扫）。"""
        if cursor_pos is None or not locked_out.results:
            return False
        before_ids = [(r.item.uid if r.item else None, r.is_low_confidence) for r in locked_out.results]
        self._maybe_refine_on_hover(
            bgr_frame=bgr_frame,
            results=locked_out.results,
            cursor_pos=cursor_pos,
            cell_px=locked_out.cell_px,
            force=True,
            now=time.monotonic(),
        )
        after_ids = [(r.item.uid if r.item else None, r.is_low_confidence) for r in locked_out.results]
        if after_ids == before_ids:
            return False
        new_tags: list[OverlayTag] = []
        for rec in locked_out.results:
            tag = build_overlay_tag(rec, self.cfg.display)
            if tag is not None:
                new_tags.append(tag)
        locked_out.tags = new_tags
        return True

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
        is_dogtag_hit = self._is_dogtag_item(item) and (
            top1.score >= 0.78
            or (
                is_clipped_1x1
                and top1.score >= 0.58
                and (margin >= 0.08 or (top2_item is not None and self._is_dogtag_item(top2_item)))
            )
        )
        ultra_strong_visual = (not top1.has_visual_twin) and top1.score >= 0.85 and margin >= 0.10
        meaningful_ocr = "".join(
            ch for ch in ocr_text if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff")
        )
        has_cjk_ocr = any("\u4e00" <= ch <= "\u9fff" for ch in meaningful_ocr)
        # 1 字中文未匹配 OCR（如 DVD 误读「哈」）同样构成矛盾，杜绝 2×1 DVD 低分纯视觉误标 18.7万 Cyclon！
        ocr_contradicts = (
            (len(meaningful_ocr) >= 2 or (has_cjk_ocr and len(meaningful_ocr) == 1))
            and (not is_dogtag_hit)
            and (not ultra_strong_visual)
        )
        # 若视觉分极强（>=0.62 且领先 >=0.14 如 cn_06 注射器 0.707/0.190），仅当高置信清晰长 OCR 明确冲突才抹杀
        strong_ocr_contradicts = (
            (len(meaningful_ocr) >= 3 and ocr_conf >= 0.72)
            and (not is_dogtag_hit)
            and (not ultra_strong_visual)
            and not (top1.score >= 0.62 and margin >= 0.14)
        )
        high_price_item = item is not None and item.best_price >= 100_000
        # 严控纯视觉无 OCR 放行底线：边缘轮廓须 >= 0.28 防空黑槽幽灵标（MPX 5万 / SA-58），高价项一律要求 >= 0.78！
        has_real_silhouette = top1.edge_score >= 0.28 or top1.score >= 0.82
        big_item_pass = (
            area_cells >= 4
            and margin >= 0.14
            and has_real_silhouette
            and (
                (not high_price_item and top1.score >= 0.60)
                or (high_price_item and top1.score >= 0.76)
            )
        )
        small_pure_pass = (
            has_real_silhouette
            and margin >= 0.06
            and (
                (not high_price_item and top1.score >= max(vcfg.fused_confidence, 0.70))
                or (high_price_item and top1.score >= 0.78)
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
        is_low = not dominant_non_twin
        suppress_item = strong_ocr_contradicts or (
            is_low
            and item is not None
            and item.best_price >= 100_000
            and (top1.has_visual_twin or top1.score < 0.62)
        )
        return RecognitionResult(
            cell=cell,
            item=None if suppress_item else item,
            confidence=top1.score,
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
                # 双模型共识提权：当多格旋转/遮挡物（如鼠标遮住 '显卡' 文字的 beg_12 旋转 1×2 显卡）同时被 DINOv2 (>=0.70, margin>=0.06)
                # 与像素图标索引 (>=0.52) 共同锁定为第一名且无视觉孪生时，直接达到纯视觉高置信放行线！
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
    ) -> tuple[RecognitionResult, bool, bool, bool]:
        """三路融合决策（DINOv2 + 像素 ZNCC + 双语 DBNet OCR），返回 (result, did_ocr, did_det, defer_cache)。"""
        vcfg = self.cfg.vision
        top1: VisualCandidate | None = visual_cands[0] if visual_cands else None
        top2: VisualCandidate | None = visual_cands[1] if len(visual_cands) > 1 else None

        # 情况 1：纯视觉极高置信度直通（非孪生且分数+领先幅度双高时跳过 OCR，将 DBNet 预算全部留给真正疑难格！）
        margin = (top1.score - top2.score) if (top1 is not None and top2 is not None) else 1.0
        area_cells = cell.cols * cell.rows
        can_skip_ocr = False
        if top1 is not None and not top1.has_visual_twin:
            if area_cells == 1:
                can_skip_ocr = top1.score >= 0.87 and margin >= 0.08
            elif cell.cols == 2 and cell.rows == 2:
                can_skip_ocr = top1.score >= 0.86 and margin >= 0.08
            elif area_cells >= 4:
                can_skip_ocr = (
                    (top1.score >= max(0.78, vcfg.icon_high_confidence) and margin >= 0.06)
                    or (top1.score >= 0.72 and margin >= 0.12)
                )
            else:
                can_skip_ocr = top1.score >= 0.84 and margin >= 0.07

        if top1 is not None and can_skip_ocr:
            item = self._prefer_weapon_preset(self.db.get(top1.uid), cell)
            return (
                RecognitionResult(
                    cell=cell,
                    item=item,
                    confidence=top1.score,
                    is_low_confidence=False,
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
        if allow_ocr and self.ocr.enabled:
            if hasattr(self.ocr, "pop_last_rec_probs"):
                self.ocr.pop_last_rec_probs()
            try:
                ocr_text, ocr_conf = self.ocr.read_short_name(
                    bgr_crop,
                    cols=cell.cols,
                    rows=cell.rows,
                    allow_det_fallback=False,
                    allow_inv_pass=allow_inv_ocr,
                )
            except TypeError:
                ocr_text, ocr_conf = self.ocr.read_short_name(
                    bgr_crop, cols=cell.cols, rows=cell.rows
                )
            if hasattr(self.ocr, "pop_last_rec_probs"):
                rec_probs = self.ocr.pop_last_rec_probs()
            self._last_cell_rec_probs = rec_probs
            did_ocr = True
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
                    return fused, True, False, False

            # 快速 rec-only 未达稳健直通标准 -> 按帧内 DBNet 预算升级精读（超预算则延后到下一静态帧，防卡顿！）
            top1_item_pre = self.db.get(top1.uid) if top1 is not None else None
            skip_det_for_dogtag = (
                top1 is not None
                and top1.score >= 0.80
                and self._is_dogtag_item(top1_item_pre)
            )
            if (not skip_det_for_dogtag) and hasattr(self.ocr, "read_short_name_precise"):
                if not allow_det_ocr:
                    # 已有低风险快速命中或明确拦截先保留，未锁死的延迟到下一帧再跑 DBNet 精读
                    provisional = (
                        fused
                        if (
                            fused is not None
                            and (
                                fused.matched_via in ("slot_blocked", "ambiguous_twin", "ctc_ambiguous")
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
                    return provisional, True, False, True

                det_text, det_conf = self.ocr.read_short_name_precise(
                    bgr_crop, cols=cell.cols, rows=cell.rows
                )
                did_det = True
                if det_text and det_text != ocr_text:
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
                    allow_ctc_ovr = (
                        fused is None
                        or fused.matched_via != "ctc_ambiguous"
                        or (normalize_text(det_text) != normalize_text(ocr_text) and det_conf >= 0.90)
                    )
                    if (
                        det_fused is not None
                        and allow_ctc_ovr
                        and (
                            det_fused.matched_via in ("slot_blocked", "ambiguous_twin", "ctc_ambiguous")
                            or fused is None
                            or (fused.item is not None and fused.item.best_price == 0 and det_fused.item is not None and det_fused.item.best_price > 0)
                            or (not det_fused.is_low_confidence and fused.is_low_confidence)
                            or det_fused.confidence > fused.confidence
                        )
                    ):
                        fused = det_fused
                    if det_conf >= ocr_conf:
                        ocr_text, ocr_conf = det_text, det_conf

            # 第三阶段增强精读（仅快捷键高精度快照模式，针对顽固淡字/宽枪格如 SVDS / 螺旋 / F-1）
            if (
                allow_enhanced_ocr
                and (not skip_det_for_dogtag)
                and (fused is None or fused.is_low_confidence)
                and (fused is None or fused.matched_via not in ("slot_blocked", "ambiguous_twin", "ctc_ambiguous"))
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
                return fused, True, did_det, False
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
        if ocr_conf < 0.82 or not ((has_cjk and len(norm_ocr_raw) >= 2) or len(norm_ocr_raw) >= 3):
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
                # 多候选均与截半精确简称匹配：若高分候选价格一致（±15%）或视觉+格底明显胜出，安全恢复；否则宁缺毋滥抑制！
                plausible = [t[0] for t in exp_scored if t[1] >= top_comb - 0.06]
                prices = [p.best_price for p in plausible if p.best_price > 0]
                price_tight = bool(prices) and (max(prices) / float(max(1, min(prices))) <= 1.15)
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

        # 分支 B：同尺寸与扩展尺寸均有精确简称命中（如 1×1 消焰器/护木蓝底 vs 1×2 弹匣黄底）：
        # 仅当同尺寸视觉弱且扩展候选在跨尺寸视觉 + 格底色上占据决定性优势时恢复
        if q_vec is None:
            return None
        same_best_vis = max((visual_score_map.get(it.uid, 0.0) for it in same_dim_exact), default=0.0)
        same_best_comb = max((_score_cand(it)[0] for it in same_dim_exact), default=0.0)
        if (
            same_best_vis < 0.54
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
        return None

    def _get_ctc_scorer(self) -> HybridCtcScorer | None:
        """懒加载混合闭集 CTC 似然打分器（绑定 DB 快照 ID，模式切换或物价热更新后自动重建）。"""
        if not self.enable_ctc:
            return None
        cur_snap_id = id(getattr(self.db, "_snap", self.db))
        if self._ctc_scorer is not None and (
            self._ctc_db_snap_id == cur_snap_id or self._ctc_db_snap_id == -1
        ):
            self._ctc_db_snap_id = cur_snap_id
            return self._ctc_scorer
        if not self.ocr.enabled:
            return None
        if self._ctc_init_attempted and self._ctc_db_snap_id == cur_snap_id:
            return None
        self._ctc_db_snap_id = cur_snap_id
        self._ctc_init_attempted = True
        if not hasattr(self.ocr, "get_rec_vocab"):
            return None
        vocab = self.ocr.get_rec_vocab()
        if not vocab:
            return None
        try:
            self._ctc_scorer = HybridCtcScorer(db=self.db, ocr_vocab=vocab)
            logger.info(
                "混合闭集 CTC 打分器初始化完成 (sliced_vocab=%d/%d)",
                self._ctc_scorer.vocab_slice_size,
                len(vocab),
            )
        except Exception as exc:
            logger.warning("混合闭集 CTC 打分器初始化失败，跳过闭集打分: %s", exc)
            self._ctc_scorer = None
        return self._ctc_scorer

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

        # 统一归一化旧版汉化/英文客户端简称别名（修复 军粮/个人配给口 -> Iskra，NRG饮料 -> MaxEnergy，高级缓冲管 -> ARE，防毒 -> 呼吸面罩！）
        _legacy_aliases = {
            "rr": "RedRebel",
            "军粮": "Iskra",
            "个人配给口": "Iskra",
            "个人配给": "Iskra",
            "威士": "威士忌",
            "nrg饮料": "MaxEnergy",
            "高级缓冲管": "ARE",
            "防毒": "呼吸面罩",
            "compass": "指南针",
            "gamma箱": "Gamma",
            "beta箱": "Beta",
            "6b3tm-01m": "6B3TM-01",
            "螺旋": "散热器",
            "t座": "T-Plug",
            "9bztgzh": "BZT",
            "9 bzt gzh": "BZT",
            "9pgzh": "P",
            "9 p gzh": "P",
            "9pezh": "P",
            "f-": "F-1",
            "f1": "F-1",
            "m88": "M80",
            "6p1sb1-2": "AKM导气",
            "6p1 sb.1-2": "AKM导气",
            "6p1sb.1-2": "AKM导气",
            "magex g30": "G30 MagEx",
        }
        raw_stripped = ocr_text.strip()
        raw_lower = raw_stripped.lower()
        # 旧版简中客户端纯类别通配简称（如 2K scale_02 中的 战术背包/防弹头盔/穿甲弹/战术耳机/运动护目镜）：
        # 绝不允许当作子串去误匹配含该词的无关全名（如 6Sh118 -> Paratus战术背包 / FAST MT -> Devtac浪人），
        # 而是转为严格类目视觉过滤：仅当该类目内视觉 Top-1 显著胜出时放行，否则干净抑制！
        _generic_category_tags = {
            "战术背包": ("backpack", 0.65, 0.045),
            "防弹头盔": ("helmet", 0.68, 0.05),
            "战术耳机": ("headphones", 0.68, 0.05),
            "运动护目镜": ("glasses", 0.68, 0.05),
            "穿甲弹": ("ammo", 0.82, 0.04),
            "达姆弹": ("ammo", 0.82, 0.04),
        }
        if raw_stripped in _generic_category_tags:
            req_tag, min_cat_sc, min_cat_margin = _generic_category_tags[raw_stripped]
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
                    return RecognitionResult(
                        cell=cell,
                        item=c1_it,
                        confidence=min(0.92, max(0.76, c1_sc)),
                        is_low_confidence=False,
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
        # 左侧装备栏的 2×1 狗牌槽（USEC/BEAR）绝不能误匹配成 1×2 旋转后的 USEC 干员玩偶（10.3万）
        if cell.cols == 2 and cell.rows == 1 and raw_lower in ("usec", "bear"):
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
        # 1×1 狗牌上印刷的是任意玩家 ID（如 Loobs-/Tac66N），绝不允许玩家名模糊匹配成实验室臂带（1.9万）或弹药盒！
        if (
            cell.cols == 1
            and cell.rows == 1
            and top_v_item is not None
            and "狗牌" in top_v_item.name
            and visual_cands[0].score >= 0.72
            and raw_lower not in ("usec", "bear", "狗牌")
        ):
            return None
        # 滚动顶边截断局部格（如 beg_01 顶边弹药箱被截出 2×1 且仅露出 "BA"）：禁用 <=2 字符超短英文模糊匹配防误标 SBA3！
        if (
            cell.y <= max(36, int(round(self._active_frame_h * 0.08)))
            and cell.rows == 1
            and cell.cols >= 2
            and len(normalize_text(raw_stripped)) <= 2
            and not any("\u4e00" <= ch <= "\u9fff" for ch in raw_stripped)
        ):
            return None
        # 仅当 1×1 视觉候选明确包含 F-1 手雷且 OCR 截断成 F-/F/E/IF 时，才触发 F-1 救回（绝不误伤其他单字母）
        if (
            cell.cols == 1
            and cell.rows == 1
            and raw_lower in ("f-", "f", "e", "if", "fl")
            and top_v_item is not None
            and top_v_item.short_name == "F-1"
            and visual_cands[0].score >= 0.52
        ):
            clean_ocr_raw = "F-1"
        elif raw_lower == "m88":
            # M80 步枪弹 OCR 常把带斜杠 0 读成 8（M88），但若 9x19 M882 视觉分更高则保留原字 M88
            m80_uids = [it.uid for it in self.db.candidates_by_dims(1, 1) if it.short_name in ("M80", "M882")]
            m_sc = i_idx.score_specific_uids(bgr_crop, 1, 1, m80_uids)
            best_m = max(m80_uids, key=lambda u: m_sc.get(u, -1.0)) if m80_uids else ""
            clean_ocr_raw = "M80" if (best_m and self.db.get(best_m) and self.db.get(best_m).short_name == "M80") else raw_stripped
        else:
            clean_ocr_raw = _legacy_aliases.get(raw_lower, raw_stripped)
        if cell.cols * cell.rows >= 4 and raw_lower == "m2":
            clean_ocr_raw = "ANA M2"
        elif cell.cols * cell.rows >= 2 and raw_lower == "f5":
            clean_ocr_raw = "F5 弹簧刀"
        # 枪管旧汉化毫米前缀剥离（游戏内部分枪管简称带 "260毫米AR-15..." / "毫米AR-15..."，而最新 DB 已统一为英寸如 "AR-15 10.3\""）
        if cell.cols * cell.rows >= 2 and "毫米" in clean_ocr_raw:
            mm_stripped = re.sub(r"^\d*毫米\s*", "", clean_ocr_raw)
            if mm_stripped != clean_ocr_raw and len(mm_stripped) >= 4 and mm_stripped[0].isascii():
                clean_ocr_raw = mm_stripped
        # 剥离俄系弹药盒/散弹后缀 " gs" / " gzh"（如 "BT gS" -> "BT"，修复 extra_10 13万 BT 120发弹药包误标成 450₽ BS！）
        if cell.cols * cell.rows <= 2 and not any("\u4e00" <= ch <= "\u9fff" for ch in clean_ocr_raw):
            norm_tmp = normalize_text(clean_ocr_raw)
            if len(norm_tmp) in (4, 5) and (norm_tmp.endswith("gs") or norm_tmp.endswith("gzh")):
                base_ammo = norm_tmp[:-3] if norm_tmp.endswith("gzh") else norm_tmp[:-2]
                if base_ammo in ("bt", "bp", "bs", "ps", "pp", "hp", "us", "prs", "sp", "p", "pst"):
                    clean_ocr_raw = base_ammo.upper()
        # 玩家自定义改枪预设名提取（如 "AK-12 AK-12 Foregrips" / "SVDS 3333333333" / "HK 416A5 DG416" / "SR-25 DG25"）：
        # 使用 min_score=94.0（与下方 equip_hits 对齐）：官方预设 "M4A1 S0PM0D II" 匹配分 95.0 得以保留，
        # 而自定义后缀 "AK-12 AK-12Foregrips" / "SR-25 DG25" / "M4A1 M4A101" 仅得 WRatio 90.0，可正常剥离后缀！
        if cell.cols * cell.rows >= 4 and " " in clean_ocr_raw:
            toks = [t for t in clean_ocr_raw.split() if t]
            if len(toks) >= 2 and not self.db.match_short_name(clean_ocr_raw, candidate_uids=None, limit=1, min_score=94.0):
                for cand_prefix in (" ".join(toks[:2]), toks[0]):
                    if len(normalize_text(cand_prefix)) < 3:
                        continue
                    g_hits = self.db.match_short_name(cand_prefix, candidate_uids=None, limit=4, min_score=98.0)
                    if any(("gun" in it.tags or "preset" in it.tags) and it.best_price > 0 for it, _ in g_hits):
                        clean_ocr_raw = cand_prefix
                        break

        # 组装候选池：视觉 Top-10 + 同外观孪生体（同步继承视觉分防东222/西222钥匙掉至 0 分！）+ 同尺寸高分文本命中
        pool_uids: list[str] = []
        seen: set[str] = set()
        for c in visual_cands:
            if c.uid not in seen:
                seen.add(c.uid)
                pool_uids.append(c.uid)
            if c.has_visual_twin:
                for tuid in c.twin_uids:
                    visual_score_map.setdefault(tuid, c.score * 0.95)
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
                hdr_clean = slot_hdr.strip(" >|:")
                is_armband_slot = (
                    "臂带" in hdr_clean
                    or "armband" in hdr_clean.lower()
                    or (
                        "带" in hdr_clean
                        and len(hdr_clean) <= 4
                        and not any(k in hdr_clean for k in ("背包", "装备", "护甲", "武器", "胸挂", "安全", "口袋"))
                    )
                )
                if is_armband_slot:
                    arm_uids = self.db.armband_uids()
                    arm_hits = self.db.match_short_name(
                        clean_ocr_raw, candidate_uids=arm_uids, limit=12, min_score=72.0
                    )
                    if arm_hits:
                        # 装备栏 2×1 臂带槽内的 1×1 臂带图标位于中央正方形，按居中 1×1 裁切参与视觉打分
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
                        is_unique_arm = (
                            len(near_top_arms) == 1
                            and best_arm_sc >= 84.0
                            and ocr_conf >= 0.62
                            and norm_ocr_raw not in ("臂带", "袖标")
                        )
                        if is_unique_arm or (best_arm_sc >= 95.0 and best_arm_v >= 0.35 and ocr_conf >= 0.70):
                            return RecognitionResult(
                                cell=cell,
                                item=best_arm,
                                confidence=round(min(0.97, max(0.84, 0.55 * (best_arm_sc / 100.0) + 0.45 * ocr_conf)), 4),
                                is_low_confidence=False,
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
        if (len(norm_ocr_raw) >= 2 or (has_cjk_raw and len(norm_ocr_raw) == 1)) and dim_uids:
            # 单字中文简称（如 斧/水/书/药/碱）仅限精确 99.0 召回（仍须视觉 >=0.25 核验）；
            # 中文 3 字简称形近错字（如「劳力士」vs「劳力土」）相似度约 66.7%，放宽召回再由视觉核验；
            # limit=32 确保 FMJ(25个)/HP(11个)/BT(7个) 等同名碰撞中所有散弹与弹药盒均进入视觉评分，绝不被高价盒挤出！
            if has_cjk_raw and len(norm_ocr_raw) == 1:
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
                            # 1×1 视觉易混物（如 2K scale_02 M67 vs V40 球形手雷）按 DINOv2 语义主导 (0.64/0.36)，防止像素模板盖过 DINOv2！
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
        # 必须按归一化有效字符（剔除标点如 'BL:' -> 'bl' 仅 2 字符！）判断，彻底杜绝 'BL:' 触发血液样本 286 万！
        distinctive_text = (has_cjk and len(norm_ocr_raw) >= 2) or (len(norm_ocr_raw) >= 3)

        # 多格视觉 Top-1 + 单字中文尾字相互印证（如 extra_04 1×2 显卡顶栏遮字读出 '卡' 且视觉双模型 Top-1 无孪生锁定 '显卡'）
        if (
            has_cjk
            and len(norm_ocr_raw) == 1
            and ocr_conf >= 0.70
            and cell.cols * cell.rows >= 2
            and visual_cands
            and not visual_cands[0].has_visual_twin
            and visual_cands[0].score >= 0.48
            and (len(visual_cands) == 1 or (visual_cands[0].score - visual_cands[1].score) >= 0.04)
        ):
            top_v_item = self.db.get(visual_cands[0].uid)
            if (
                top_v_item is not None
                and top_v_item.best_price > 0
                and norm_ocr_raw in normalize_text(top_v_item.short_name)
                and not ("安全箱" in top_v_item.name and top_v_item.best_price == 0)
            ):
                return RecognitionResult(
                    cell=cell,
                    item=top_v_item,
                    confidence=max(0.78, min(0.90, visual_cands[0].score + 0.18)),
                    is_low_confidence=False,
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
                return RecognitionResult(
                    cell=cell,
                    item=sp_item,
                    confidence=min(0.90, (sp_sc / 100.0) * min(1.0, ocr_conf)),
                    is_low_confidence=False,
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

        # 滚动底边/局部裁切/轻微单排错并兜底（仅限单排/单列 1×N / N×1 且 <=3 格！
        # 绝不触碰 >=2×2 穿戴槽，彻底杜绝 2×2 穿戴 SV-98/AKS-74U 误落入 2×1 脚架/枪托，同时保留 3×1 黄卡与 1×3 炼乳！）
        _major_gear_tags = ("rig", "backpack", "helmet", "armor", "gun", "preset", "container")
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
            and not (cell.cols == 2 and cell.rows == 1 and raw_lower in ("usec", "bear"))
        ):
            edge_hits = self.db.match_short_name(
                clean_ocr, candidate_uids=None, limit=8, min_score=99.0
            )
            has_major_gear_same_name = any(
                any(t in _major_gear_tags for t in it.tags) and (it.width * it.height) >= 4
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
            # 严防高价跨尺寸误标：唯一精确命中或标准非大红 (<10万) 才放行
            if len(edge_valid) == 1 and (
                edge_valid[0][0].best_price < 100_000 or ocr_conf >= 0.92
            ):
                e_item, e_sc = edge_valid[0]
                return RecognitionResult(
                    cell=cell,
                    item=e_item,
                    confidence=min(0.88, (e_sc / 100.0) * min(1.0, ocr_conf)),
                    is_low_confidence=False,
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
                    equip_item = self._prefer_weapon_preset(equip_item, cell)
                    return RecognitionResult(
                        cell=cell,
                        item=equip_item,
                        confidence=min(0.92, (eq_score / 100.0) * min(1.0, ocr_conf)),
                        is_low_confidence=False,
                        matched_via="icon+ocr",
                        ocr_text=ocr_text,
                        ocr_conf=ocr_conf,
                    )
            else:
                # 显式识别穿戴栏里的 0₽ 安全箱（Beta/Gamma/Epsilon/Kappa/Theta），
                # 正常返回 0₽ 物品让渲染层隐藏，避免落入视觉兜底被误标成 Sudak-Tudak 3.6万 或 PL-15！
                secure_hits = [
                    (it, sc)
                    for it, sc in global_hits
                    if "安全箱" in it.name and it.best_price == 0
                ]
                if secure_hits:
                    sec_item, sec_sc = secure_hits[0]
                    return RecognitionResult(
                        cell=cell,
                        item=sec_item,
                        confidence=min(0.92, (sec_sc / 100.0) * min(1.0, ocr_conf)),
                        is_low_confidence=False,
                        matched_via="icon+ocr",
                        ocr_text=ocr_text,
                        ocr_conf=ocr_conf,
                    )

        # 全名子串兜底：处理客户端简称写成英文型号（如「UZI PRO Pistol」）而 DB shortName 为中文（如「UZI PRO 冲锋手枪」）的枪械/装备；
        # 5~6 字符极短残片需 >=90 高分且严禁面积不足 55% 的小件（如 3×1 手枪）在低分下劫持 >=4 格大框（如 3×2 错并耳机槽）！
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
                return RecognitionResult(
                    cell=cell,
                    item=matched_gear,
                    confidence=min(0.90, (mg_sc / 100.0) * min(1.0, ocr_conf)),
                    is_low_confidence=False,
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
                ctc_res = ctc_scorer.score_cell(
                    rec_probs,
                    cell.cols,
                    cell.rows,
                    extra_candidate_uids=[c.uid for c in visual_cands[:10]],
                    extra_shortnames=[clean_ocr, raw_stripped],
                    beam_width=10,
                    trie_top_k=10,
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
                    and ctc_res.best_logp > -6.5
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

        # 局部切角防劫持门控（彻底消灭 scale_03 MBSS->M855 8.4万、beg_10 Pilgrim->Piligrim导轨、scale_01 VSS->防尘盖、extra_10 Alpha->臂带！）：
        # 若当前小尺寸桶仅命中模糊项 (<96.0) 且未被视觉 Top-1 强证实（保护 scale_02 4 颗 M67 手榴弹不被 3×3 手榴弹箱误杀！），检查是否精确匹配大装备
        global_exact_major: list[ItemRecord] = []
        if area_cells <= 2 and len(norm_ocr_raw) >= 3:
            g_ex = self.db.match_short_name(clean_ocr, candidate_uids=None, limit=8, min_score=99.0)
            gear_check_tags = ("rig", "backpack", "helmet", "armor", "gun", "preset") if area_cells == 1 else _major_gear_tags
            global_exact_major = [
                it for it, _ in g_ex
                if (any(t in gear_check_tags for t in it.tags) and (it.width * it.height) >= 4)
                or ("gun" in it.tags and (it.width * it.height) >= 2)
            ]
            top_v_uids = {c.uid for c in visual_cands[:3] if c.score >= 0.55}
            top_match_visually_confirmed = any(it.uid in top_v_uids for it, _ in matches[:6])
            if global_exact_major and matches[0][1] < 96.0 and not top_match_visually_confirmed:
                return None

        best_item: ItemRecord | None = None
        best_fused = -1.0
        best_v_score = -1.0
        best_tie_vis = -1.0
        exact_tie_count = sum(1 for _, sc in matches if sc >= 99.0)
        has_exact_in_matches = exact_tie_count > 0

        # 存在精确同名或多候选近分时（含形近混淆前缀截断家族如 Maska ISch -> Maska-1SCh KE / ComTacV -> ComTac VI），
        # 同步计算分桶详细视觉分 + 缓存前景绝对 LAB/V_p90 色度明暗分（同格单帧缓存 <3ms/帧）！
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
                it.uid for it, sc in matches[:16]
                if sc >= matches[0][1] - 16.0 or (len(norm_ocr_raw) >= 5 and _is_prefix_sibling(it.short_name))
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

        # 前缀截断家族视觉提权：当 720p/旧版截掉尾字母（如 ComTac VI -> ComTacV 或 Maska-1SCh KE -> Maska ISch），
        # 若前缀延伸兄弟项在视觉轮廓或前景绝对色度上显著领先截断基线项，将其纳入精确并列参与公平视觉决胜！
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

        # 弹药同简称碰撞（如 5.45 BT smax=60 vs 7.62x54R 7BT1 smax=40）：提前读一次堆叠数（复用缓存省 65ms），物理淘汰不可能的口径！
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

        # 提取 OCR 中的显式型号/口径/房间数字（如 .50 / 218 / 222 / M80），用于拦截 6.5 vs .50 或 218 vs 108 错数字！
        ocr_nums = set(_NUM_TOKEN_RE.findall(raw_stripped))
        ocr_low_full = raw_stripped.lower()
        scored_cands: list[tuple[float, float, float, float, float, ItemRecord]] = []

        # 识别同名可交易主体与规范带标签主体，用于淘汰 450₽/0₽ 禁售死克隆体及无标签活动重复克隆（如 cn_01 加密U盘 tags=[] 10万 vs 真实 barter 2.8万！）
        tradable_names = {
            it.name for it, _ in matches if it.best_price > 1000 and "noFlea" not in it.tags
        }
        tagged_canonical_names = {
            it.name for it, _ in matches if it.best_price > 0 and len(it.tags) > 0
        }
        tradable_en_shorts = {
            normalize_text(it.en_short_name)
            for it, _ in matches
            if it.best_price > 1000 and it.en_short_name
        }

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

        # Step 4B-3A：闭集精确 CTC 对数似然软特征（仅在候选池存在多个不同简称且均被 CTC 打分时激活）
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

        # Step 4B-3B：零训练对齐 CIE Lab 像素残差重排（专攻同简称/近分同模异色变体与弹药口径细分，< 0.5ms/格）
        # 遍历完整 matches 并包含 promoted_prefix_uids，按视觉相关性预筛 Top-8 且仅当候选间存在真实价差 (>12%) 且预算充裕时执行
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
                # 放宽暗色变体预筛窗口 (0.38) 避免低 ZNCC 黑/暗色变体在进入 Lab 前被误淘汰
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

        for item, text_score in matches:
            v_score = visual_score_map.get(item.uid, 0.0)
            det_comb, det_c, det_g = det_vis_map.get(item.uid, (v_score, 0.5, max(0.0, v_score)))
            abs_c = abs_col_map.get(item.uid, 0.5)

            # 淘汰存在同名带标签主体的无标签重复克隆（如 加密U盘 tags=[] 10万）
            if not item.tags and item.name in tagged_canonical_names:
                continue
            # 淘汰存在同名可交易本体的 0₽/禁售克隆体（含禁售弹药包拆包后仍应优先同名可上跳蚤弹药包！）
            if (
                "noFlea" in item.tags
                and "安全箱" not in item.name
                and (
                    ((item.best_price <= 1000 or "ammoBox" in item.tags) and item.name in tradable_names)
                    or (item.best_price == 0 and normalize_text(item.en_short_name) in tradable_en_shorts)
                )
            ):
                continue

            # 同名弹药口径堆叠上限物理剪枝（如可见 60 发直接淘汰 smax=40 的 7BT1！）
            if observed_ammo_stack > 1 and "ammo" in item.tags and item.stack_max_size < observed_ammo_stack:
                continue
            # 单字母英文 OCR（如截断的 'T'）或超低分模糊 (<80.0，如 'BTOS'->'BS' 450₽) 严禁命中弹药盒！
            if "ammoBox" in item.tags and text_score < 80.0:
                continue
            if (not has_cjk) and len(norm_ocr_raw) <= 1 and ("ammoBox" in item.tags or "ammo" in item.tags):
                continue
            # 1×1 格子绝不允许模糊 OCR 匹配到裸枪机匣（如 M67 误标成 1×1 FN SCAR-L！）
            if area_cells == 1 and "gun" in item.tags and text_score < 98.0:
                continue
            # 通用面积跨桶保护：多格盒（>=4格如 3×2）严禁被面积不足 55% 的相邻尺寸小件（如 3×1 手枪）在无视觉支持 (<0.25) 下以模糊分 (<92) 劫持，
            # 确保被错并的装备格可交由下游拆分恢复真实尺寸与物品（根治 cn_01 耳机变 Glock 17！）
            item_area = max(1, item.width * item.height)
            if area_cells >= 4 and item_area <= area_cells * 0.55 and v_score < 0.25 and text_score < 92.0:
                continue
            # 局部切角保护：当小格 OCR 精确匹配某件 >=4 格大装备（Alpha胸挂/Altyn头盔/VSS步枪/Pilgrim背包），
            # 对同简称的 1×1/1×2 小配件（臂带/盔罩/防尘盖/导轨）要求强视觉证实 (>=0.55)，杜绝切角变配件！
            if (
                global_exact_major
                and area_cells <= 2
                and any(k in item.name for k in ("臂带", "盔罩", "防尘盖", "导轨"))
                and max(v_score, det_comb) < 0.55
            ):
                continue
            # 2 字符超短英文 OCR（如被弹窗/顶边截断的 KIBA -> 'BA'）严禁模糊命中 >=4 字符配件（消灭 beg_11 SBA3 幽灵！）
            if (
                (not has_cjk)
                and len(norm_ocr_raw) <= 2
                and text_score < 95.0
                and len(normalize_text(item.short_name)) >= 4
            ):
                continue
            # 旧版通用简称 "钥匙" 防误标：严禁泛化 "钥匙" 命中高价具名钥匙（如 13.4万 隔间钥匙[加油站] / 1.9万 冷库钥匙），
            # 且在有本地图标色度统计时要求前景颜色匹配（防止黑色车钥匙误标成亮橙色机械钥匙，缺失本地图标时安全降级！）
            if norm_ocr_raw == "钥匙":
                if normalize_text(item.short_name) != "钥匙":
                    continue
                if item.uid in abs_col_map and abs_c < 0.62:
                    continue
            # 通用简称 "臂带" 在装备栏暗影槽视觉呈负相关 (det_comb < 0.05) 时，严禁猜高价绝版臂带（如 5万 封测锤炼）
            if norm_ocr_raw == "臂带" and det_comb < 0.05 and item.best_price >= 10_000:
                continue
            # 若候选池已有精确简称命中（如 extra_06 '钥匙收纳' -> 钥匙收纳器），严禁低分模糊子串（如 '机械钥匙'）截胡！
            if has_exact_in_matches and text_score < 90.0 and item.uid not in promoted_prefix_uids:
                continue

            is_promoted_prefix = item.uid in promoted_prefix_uids
            eff_text_score = 99.5 if is_promoted_prefix else text_score

            # 高视觉垄断防模糊劫持（彻底修复 cn_06 .300 CBJ 0.982 视觉被 'CB3'->Zenit B-3 劫持！）：
            # 若视觉第一名 >= 0.85 且领先当前模糊 OCR 候选 >= 0.20，绝不允许低视觉模糊文字反客为主！
            if (
                eff_text_score < 96.0
                and visual_cands
                and visual_cands[0].score >= 0.85
                and visual_cands[0].uid != item.uid
                and (visual_cands[0].score - max(v_score, det_comb)) >= 0.20
            ):
                continue

            is_numbered_key = (
                "keys" in item.tags
                and bool(ocr_nums)
                and any(ch.isdigit() for ch in item.short_name)
            )
            exact_short = distinctive_text and (
                (eff_text_score >= 99.0 and ocr_conf >= (0.68 if is_numbered_key else 0.60))
                or (eff_text_score >= 96.0 and ocr_conf >= 0.70)
                or (item.uid in ctc_boosted_uids and eff_text_score >= 99.0)
            )
            if exact_short and v_score < 0.38 and "barter" in item.tags and item.width * item.height >= 2:
                cross_dim_hits = self.db.match_short_name(
                    clean_ocr, candidate_uids=None, limit=6, min_score=99.0
                )
                has_cross_dim_collision = any(
                    (it.width, it.height) not in {(item.width, item.height), (item.height, item.width)}
                    for it, _ in cross_dim_hits
                )
                if has_cross_dim_collision:
                    exact_short = False

            exact_single_cjk = (
                has_cjk
                and len(norm_ocr_raw) == 1
                and eff_text_score >= 99.0
                and ocr_conf >= 0.75
                and v_score >= 0.25
            )
            strong_prefix = distinctive_text and eff_text_score >= 84.0 and ocr_conf >= 0.68
            cjk_typo_verified = (
                has_cjk
                and len(norm_ocr_raw) >= 2
                and eff_text_score >= 66.0
                and ocr_conf >= 0.65
                and v_score >= 0.36
            )

            # 严控视觉底线：同时对高区分度唯一精确简称（如 4字中文 '钥匙收纳' ocr_conf=0.997）适度放宽至 0.22，
            # 彻底修复 extra_06 钥匙收纳器 (41.3万, comb=0.326) 被 0.34 误杀掉成 1027₽ 机械钥匙！
            unique_high_distinctive = (
                exact_tie_count == 1
                and ocr_conf >= 0.88
                and ((has_cjk and len(norm_ocr_raw) >= 3) or ((not has_cjk) and len(norm_ocr_raw) >= 5))
            )
            if exact_short:
                if item.best_price >= 100_000:
                    min_v = 0.22 if unique_high_distinctive else 0.34
                elif exact_tie_count > 1:
                    min_v = 0.20
                else:
                    min_v = 0.18
            elif exact_single_cjk:
                min_v = 0.25
            elif strong_prefix:
                min_v = 0.36 if item.best_price >= 100_000 else 0.24
            elif cjk_typo_verified:
                min_v = 0.36
            else:
                min_v = 0.30
            if max(v_score, det_comb) < min_v:
                continue

            # 口径/房间号数字矛盾惩罚（如 OCR=' .50,12c' 绝不能匹配 '6.5 12c'；OCR='2108店' 匹配 东108 须强视觉）
            item_nums = set(_NUM_TOKEN_RE.findall(f"{item.short_name} {item.name}"))
            num_penalty = 0.0
            if (
                ocr_nums
                and item_nums
                and ("ammo" in item.tags or "keys" in item.tags or "barrel" in item.name)
                and not exact_short
            ):
                # 忽略固定口径后缀 '12'，检查核心型号数字（如 50 vs 6.5）是否完全不交
                core_ocr_n = {x for x in ocr_nums if x not in ("12", "70", "1", "2")}
                core_it_n = {x for x in item_nums if x not in ("12", "70", "1", "2")}
                if core_ocr_n and core_it_n and core_ocr_n.isdisjoint(core_it_n):
                    num_penalty = 0.16

            # 变体关键词精确加分（如 Kora-Kulon数字迷彩 -> 数码迷彩；ComTac VI vs V）
            var_bonus = 0.0
            nm_low = item.name.lower()
            if ("数字" in ocr_low_full or "数码" in ocr_low_full) and ("数码" in nm_low or "数字" in nm_low):
                var_bonus += 0.14
            if ("数字" in ocr_low_full or "数码" in ocr_low_full) and ("数码" not in nm_low and "数字" not in nm_low):
                var_bonus -= 0.08

            # Step 4B-2 & 4B-3：格底软特征 + 闭集 CTC 精确似然软特征 + 对齐 Lab 像素残差重排
            bg_soft_bonus = bg_bonus_map.get(item.uid, 0.0)
            ctc_soft_bonus = ctc_bonus_map.get(item.uid, 0.0)
            lab_soft_bonus = lab_bonus_map.get(item.uid, 0.0) if exact_tie_count >= 2 else 0.0
            lab_entry = lab_res_map.get(item.uid)

            # 同名碰撞内融合 DINOv2+像素结构 + 色度 + 边缘 + 前景绝对明暗/色相 + 对齐 Lab 像素残差：
            is_generic_category_tie = (
                exact_tie_count == 0
                and area_cells == 1
                and has_cjk
                and len(matches) >= 2
                and abs(matches[0][1] - matches[1][1]) < 1.0
                and any(visual_score_map.get(it.uid, 0.0) >= 0.55 for it, _ in matches[:6])
            )
            if is_generic_category_tie:
                vis_base = 0.60 * v_score + 0.40 * det_comb
            else:
                vis_base = max(v_score, det_comb)
            if lab_entry is not None and len(lab_bonus_map) >= 2:
                tie_vis = (
                    0.26 * vis_base
                    + 0.14 * det_c
                    + 0.10 * max(0.0, det_g)
                    + 0.12 * abs_c
                    + 0.38 * lab_entry.similarity
                )
            elif abs_col_map and item.uid in abs_col_map:
                tie_vis = (
                    0.34 * vis_base
                    + 0.24 * det_c
                    + 0.14 * max(0.0, det_g)
                    + 0.28 * abs_c
                )
            else:
                tie_vis = 0.42 * vis_base + 0.38 * det_c + 0.20 * max(0.0, det_g)
            t_norm = (eff_text_score / 100.0) * max(0.70, min(1.0, ocr_conf))
            if exact_short:
                if exact_tie_count > 1:
                    # 精确简称并列保底 >= 0.76（严格高于 strong_prefix 的 0.74 保底，杜绝真 Fast MT 输给 Tac-Kek 仿制品！）
                    raw_fused = 0.52 + 0.44 * max(0.0, tie_vis) + 0.04 * t_norm
                    fused = min(0.99, max(0.76, raw_fused))
                else:
                    raw_fused = 0.78 + 0.18 * max(0.0, v_score) + 0.04 * t_norm
                    fused = min(0.99, raw_fused)
            elif exact_single_cjk:
                raw_fused = 0.40 * v_score + 0.60 * t_norm
                fused = min(0.92, max(0.75, raw_fused))
            elif strong_prefix:
                raw_fused = 0.36 * max(0.0, tie_vis) + 0.64 * t_norm
                fused = min(0.95, max(0.72, raw_fused))
            elif cjk_typo_verified:
                raw_fused = 0.50 * v_score + 0.50 * t_norm
                fused = min(0.90, max(0.72, raw_fused))
            elif eff_text_score >= 92.0 and v_score >= 0.45 and not (is_numbered_key and ocr_conf < 0.68):
                raw_fused = 0.35 * v_score + 0.65 * t_norm
                fused = max(0.86, raw_fused)
            else:
                raw_fused = 0.48 * v_score + 0.52 * t_norm
                fused = raw_fused

            fused = fused + var_bonus + bg_soft_bonus + ctc_soft_bonus + lab_soft_bonus - num_penalty
            raw_fused = raw_fused + var_bonus + bg_soft_bonus + ctc_soft_bonus + lab_soft_bonus - num_penalty
            # 重罚 0₽ noFlea 任务/活动克隆体（如「文件」0₽ vs 「文件包」13.1万），不影响 0₽ 安全箱
            if item.best_price == 0 and "noFlea" in item.tags and "安全箱" not in item.name:
                fused -= 0.35
                raw_fused -= 0.35

            scored_cands.append((fused, raw_fused, tie_vis, v_score, eff_text_score, item))

        if not scored_cands:
            return None

        # 彻底删除旧版“同分偏向高价物品”的价格偏置决胜器！
        # 严格按 (融合分, 未截断原始融合分[防止保底0.72抹平前缀领先如检查->检查站], 视觉分, 非0₽克隆优先) 排序
        scored_cands.sort(
            key=lambda x: (
                round(x[0], 3),
                round(x[1], 4),
                round(x[2], 4),
                1 if x[5].best_price > 0 else 0,
                0 if "noFlea" in x[5].tags else 1,
            ),
            reverse=True,
        )
        best_fused, _best_raw, best_tie_vis, best_v_score, best_text_sc, best_item = scored_cands[0]

        # 同简称 + 视觉不可区分双胞胎高价差硬拦截（如海岸线 6 把同图标同简称 '保险箱' 钥匙 7,000~51,111 差 7.3 倍）：
        # 直接遍历完整 matches 并以 det_vis_map（对全量 top_disambig_uids 实算，彻底杜绝 visual_cands top_k=10 截断漏判！）
        # 与 abs_col_map 核验：只要同规范简称、非同物克隆、视觉与绝对色度完全不可分且价差 >= 3.0x (高价 >= 25,000)，无论高低价谁排第一均严禁盲猜！
        best_norm_sn = normalize_text(best_item.short_name)
        best_abs_c = abs_col_map.get(best_item.uid)
        best_det_v = det_vis_map.get(best_item.uid)
        for c_item, c_text_sc in matches:
            if c_item.uid == best_item.uid or c_item.best_price <= 0 or best_item.best_price <= 0:
                continue
            if not c_item.tags and c_item.name in tagged_canonical_names:
                continue
            if (
                "noFlea" in c_item.tags
                and "安全箱" not in c_item.name
                and (
                    ((c_item.best_price <= 1000 or "ammoBox" in c_item.tags) and c_item.name in tradable_names)
                    or (c_item.best_price == 0 and normalize_text(c_item.en_short_name) in tradable_en_shorts)
                )
            ):
                continue
            if normalize_text(c_item.short_name) != best_norm_sn:
                continue
            eff_c_text = 99.5 if c_item.uid in promoted_prefix_uids else c_text_sc
            if abs(best_text_sc - eff_c_text) >= 1.5:
                continue
            c_base_sn = c_item.short_name.replace(" 默认", "").replace(" Default", "").strip()
            b_base_sn = best_item.short_name.replace(" 默认", "").replace(" Default", "").strip()
            if (c_item.name == best_item.name) or (
                c_base_sn == b_base_sn and ("默认" in c_item.short_name or "默认" in best_item.short_name)
            ):
                continue
            p_hi = max(best_item.best_price, c_item.best_price)
            p_lo = min(best_item.best_price, c_item.best_price)
            if p_hi < 25_000 or (p_hi / max(1, p_lo)) < 3.0:
                continue
            c_det_v = det_vis_map.get(c_item.uid)
            if best_det_v is not None and c_det_v is not None:
                vis_indist = (
                    abs(best_det_v[0] - c_det_v[0]) <= 0.015
                    and abs(best_det_v[1] - c_det_v[1]) <= 0.015
                    and abs(best_det_v[2] - c_det_v[2]) <= 0.015
                )
            else:
                c_v_score = visual_score_map.get(c_item.uid, 0.0)
                vis_indist = abs(best_v_score - c_v_score) <= 0.015
            c_abs_c = abs_col_map.get(c_item.uid)
            abs_c_indist = (
                best_abs_c is None
                or c_abs_c is None
                or abs(best_abs_c - c_abs_c) <= 0.02
            )
            best_lab = lab_res_map.get(best_item.uid)
            c_lab = lab_res_map.get(c_item.uid)
            lab_indist = (
                best_lab is None
                or c_lab is None
                or abs(best_lab.similarity - c_lab.similarity) <= 0.05
            )
            if vis_indist and abs_c_indist and lab_indist:
                return RecognitionResult(
                    cell=cell,
                    item=None,
                    confidence=0.0,
                    is_low_confidence=True,
                    matched_via="ambiguous_twin",
                    ocr_text=ocr_text,
                    ocr_conf=ocr_conf,
                )

        # 高价差同名碰撞防呆：若前两名文本近分 (<4分) 且价格相差 >= 2.2 倍且视觉+色度及 DINOv2 区分均极微弱 (< 0.028)，
        # 绝不允许盲猜更贵的那一个（跳过同名 noFlea 克隆，尊重前缀明显领先如 检查->检查站 与 DINOv2 真实领先如 M-2 战术剑！）
        force_low_conf = (
            "keys" in best_item.tags
            and bool(ocr_nums)
            and any(ch.isdigit() for ch in best_item.short_name)
            and ocr_conf < 0.68
        )
        # Step 4B-3A：闭集 CTC 单字符低似然差与强分歧护栏（使用独立 matched_via="ctc_ambiguous"，防止下游无 probs 复融合覆写！）
        ctc_guard_triggered = False
        if not force_low_conf and ctc_res is not None and ctc_res.has_runner_up:
            rival_sns: list[str] = []
            ctc_best_norm = normalize_text(ctc_res.best_short_name)
            best_lp_for_best = ctc_res.uid_logp.get(best_item.uid)
            # 情形 1：CTC 自身前两名 margin < 0.95（单字符真歧义，如 东306 vs 东308）
            if ctc_res.margin < 0.95 and ctc_res.second_short_name:
                if normalize_text(ctc_res.second_short_name) != best_norm_sn:
                    rival_sns.append(ctc_res.second_short_name)
                if ctc_best_norm and ctc_best_norm != best_norm_sn:
                    rival_sns.append(ctc_res.best_short_name)
            # 情形 2：CTC 强偏向另一简称（高于当前 best_item >= 0.85 logp），绝不允许盲贴高价差旧贪心读数！
            elif (
                ctc_best_norm
                and ctc_best_norm != best_norm_sn
                and (best_lp_for_best is None or (ctc_res.best_logp - best_lp_for_best) >= 0.85)
            ):
                rival_sns.append(ctc_res.best_short_name)

            twin_uid_set = set(visual_cands[0].twin_uids) if (visual_cands and visual_cands[0].has_visual_twin) else set()
            for rival_sn in rival_sns:
                if ctc_guard_triggered:
                    break
                sec_hits = self.db.match_short_name(
                    rival_sn, candidate_uids=dim_uids, limit=4, min_score=98.0
                )
                for s_it, _ in sec_hits:
                    if s_it.uid == best_item.uid or s_it.best_price <= 0:
                        continue
                    p_hi_c = max(best_item.best_price, s_it.best_price)
                    p_lo_c = max(1, min(best_item.best_price, s_it.best_price))
                    is_key_pair = ("keys" in best_item.tags or "keys" in s_it.tags) and (
                        any(ch.isdigit() for ch in best_item.short_name)
                        or any(ch.isdigit() for ch in s_it.short_name)
                    )
                    min_ratio_c = 2.0 if is_key_pair else 2.5
                    if (is_key_pair or p_hi_c >= 50_000) and p_hi_c >= 25_000 and (p_hi_c / float(p_lo_c)) >= min_ratio_c:
                        s_vis = visual_score_map.get(s_it.uid, -1.0)
                        if s_vis < 0.0 and s_it.uid in twin_uid_set:
                            s_vis = best_v_score
                        b_lab_c = lab_res_map.get(best_item.uid)
                        s_lab_c = lab_res_map.get(s_it.uid)
                        lab_close = (
                            b_lab_c is None
                            or s_lab_c is None
                            or abs(b_lab_c.similarity - s_lab_c.similarity) < 0.06
                        )
                        if (s_vis < 0.0 or abs(best_v_score - s_vis) < 0.05) and lab_close:
                            ctc_guard_triggered = True
                            break
        if ctc_guard_triggered:
            return RecognitionResult(
                cell=cell,
                item=None,
                confidence=0.0,
                is_low_confidence=True,
                matched_via="ctc_ambiguous",
                ocr_text=ocr_text,
                ocr_conf=ocr_conf,
            )
        if len(scored_cands) >= 2:
            sec_fused, _sec_raw, sec_tie_vis, sec_v_score, sec_text_sc, sec_item = scored_cands[1]
            sec_base_sn = sec_item.short_name.replace(" 默认", "").replace(" Default", "").strip()
            best_base_sn = best_item.short_name.replace(" 默认", "").replace(" Default", "").strip()
            is_same_item_variant = (
                (sec_item.name == best_item.name and "noFlea" in sec_item.tags)
                or (sec_base_sn == best_base_sn and ("默认" in sec_item.short_name or "默认" in best_item.short_name))
            )
            if (
                not is_same_item_variant
                and abs(best_text_sc - sec_text_sc) < 4.0
                and best_item.best_price > 0
                and sec_item.best_price > 0
                and best_item.best_price >= sec_item.best_price * 2.2
                and (best_fused - sec_fused) < 0.025
                and max(best_tie_vis - sec_tie_vis, best_v_score - sec_v_score) < 0.028
            ):
                if best_item.best_price >= 100_000:
                    force_low_conf = True

        if best_item is None or best_fused < vcfg.low_confidence_floor:
            return None

        best_item = self._prefer_weapon_preset(best_item, cell)
        return RecognitionResult(
            cell=cell,
            item=best_item,
            confidence=best_fused,
            is_low_confidence=force_low_conf or (best_fused < vcfg.fused_confidence),
            matched_via="icon+ocr",
            ocr_text=ocr_text,
            ocr_conf=ocr_conf,
            stack_count=observed_ammo_stack if (observed_ammo_stack > 1 and "ammo" in best_item.tags) else 1,
        )

    def _prefer_weapon_preset(
        self,
        item: ItemRecord | None,
        cell: GridCellBox,
    ) -> ItemRecord | None:
        """规范化最终条目：
        1) 同名禁售 450₽ 弹药包克隆体（如 noFlea BT 120发装）自动映射至标准可上跳蚤同名弹药包（13.2万）；
        2) 命中裸枪机匣（gun）但实机框体明显更大（如 2×2 手枪套或 5×2 整枪），优先映射到“默认”整枪预设价。
        """
        if item is None:
            return None
        if "ammoBox" in item.tags and "noFlea" in item.tags:
            same_name_hits = self.db.match_full_name(item.name, limit=4, min_score=99.0)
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
        for query_str in (f"{item.short_name} 默认",):
            preset_hits = self.db.match_short_name(
                query_str, candidate_uids=None, limit=3, min_score=96.0
            )
            for cand, _ in preset_hits:
                if "preset" in cand.tags and cand.best_price > item.best_price:
                    return cand
        full_hits = self.db.match_full_name(f"{item.name} 默认", limit=3, min_score=92.0)
        for cand, _ in full_hits:
            if "preset" in cand.tags and cand.best_price > item.best_price:
                return cand
        return item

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

        matches = self.db.match_full_name(tooltip_text, limit=1, min_score=70.0)
        if not matches:
            return

        matched_item, text_score = matches[0]
        qty = 1
        if matched_item.stack_max_size > 1 and self.ocr.enabled:
            c = target.cell
            crop = bgr_frame[
                max(0, c.y) : min(bgr_frame.shape[0], c.y + c.h),
                max(0, c.x) : min(bgr_frame.shape[1], c.x + c.w),
            ]
            qty = self.ocr.read_stack_count(crop, max_stack=matched_item.stack_max_size)
        upgraded = RecognitionResult(
            cell=target.cell,
            item=matched_item,
            confidence=min(1.0, (text_score / 100.0) * max(0.75, tooltip_conf)),
            is_low_confidence=False,
            matched_via="hover_ocr",
            ocr_text=tooltip_text,
            stack_count=qty,
        )
        results[target_idx] = upgraded
        self.cache.upgrade_with_hover(upgraded)
        logger.debug("悬停精查命中: %s -> %s (%.1f)", tooltip_text, matched_item.name, text_score)
