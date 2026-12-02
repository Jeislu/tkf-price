"""方案 C 混合视觉识别管线：全盘自动贴标 + 同外观简称 OCR 消歧 + 悬停 Tooltip 精查兜底。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np

from tkf_price.config import AppConfig
from tkf_price.data.deep_embedder import DeepVisualIndex
from tkf_price.data.icon_index import IconIndex, VisualCandidate
from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.data.pricing import build_overlay_tag
from tkf_price.models import GridCellBox, ItemRecord, OverlayTag, RecognitionResult
from tkf_price.vision.frame_cache import CellFrameCache
from tkf_price.vision.grid_detector import GridDetectionOutput, GridDetector
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.state_detector import InventoryStateDetector

logger = logging.getLogger(__name__)


@dataclass
class FrameOutput:
    inventory_open: bool
    cell_px: float
    tags: list[OverlayTag]
    results: list[RecognitionResult]
    elapsed_ms: float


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
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.icon_index = icon_index
        self.deep_index = deep_index
        self.ocr = ocr if ocr is not None else OcrEngine(enabled=True)
        self.skip_state_gate = skip_state_gate

        self.state_detector = InventoryStateDetector()
        self.grid_detector = GridDetector(
            resolution_preset=cfg.game.resolution,
            cell_px_override=cfg.game.cell_px_override,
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

    def reset(self) -> None:
        self.state_detector.reset()
        self.cache.clear()
        self._last_cursor = None
        self._hover_since_ts = 0.0
        self._hover_scanned_key = None
        self._last_frame_thumb = None
        self._last_grid_out = None
        self._last_output = None
        self._has_pending_work = False

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        cursor_pos: tuple[int, int] | None = None,
        force_hover_scan: bool = False,
        now_ts: float | None = None,
    ) -> FrameOutput:
        """处理单帧游戏画面，返回所有应渲染的极简价签。"""
        t0 = time.perf_counter()
        now = now_ts if now_ts is not None else time.monotonic()

        # 极速静态帧判定（<1.5ms）：按网格面板区域计算 40×24 分块像素差，并屏蔽鼠标指针邻域与非网格区（如左侧 3D 人物呼吸动画），
        # 同时检测全局大幅变化（如打开新容器弹窗、按 Tab 切回 3D 战局）及可堆叠格右下角数字变动：
        # 1) 所有物品格静态且无待补齐任务 -> 直接 1.2ms 锁定复用，零闪烁、零重识别！
        # 2) 物品格静态但有渐进 OCR 待补齐 -> 复用 _last_grid_out 跳过网格重检，仅补跑预算内 OCR！
        thumb = cv2.resize(bgr_frame, (160, 96), interpolation=cv2.INTER_AREA).astype(np.int16)
        pixels_static = False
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

        is_static_frame = (
            pixels_static and not self._has_pending_work and not force_hover_scan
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

        if not self.skip_state_gate and not pixels_static:
            is_open = self.state_detector.update(bgr_frame)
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
                    needs_deep = (
                        t1 is None
                        or t1.score < 0.80
                        or gap < 0.08
                        or is_char_2x2
                        or t1.has_visual_twin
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
        return out

    def scan_snapshot_high_precision(
        self,
        bgr_frame: np.ndarray,
        cursor_pos: tuple[int, int] | None = None,
        max_budget_sec: float | None = None,
    ) -> FrameOutput:
        """快捷键单次全屏高精度扫描（<3s 预算）：100% 全量 DINOv2 + 三阶段增强 OCR + 强制悬停精查，零闪烁锁屏。"""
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

        grid_out = self.grid_detector.detect(bgr_frame)
        fh, fw = bgr_frame.shape[:2]
        valid_cells: list[tuple[GridCellBox, np.ndarray]] = []
        for cell in grid_out.items:
            x0, y0 = max(0, cell.x), max(0, cell.y)
            x1, y1 = min(fw, cell.x + cell.w), min(fh, cell.y + cell.h)
            if x1 - x0 < 12 or y1 - y0 < 12:
                continue
            valid_cells.append((cell, bgr_frame[y0:y1, x0:x1]))

        if not valid_cells:
            return FrameOutput(
                inventory_open=False,
                cell_px=grid_out.cell_px,
                tags=[],
                results=[],
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        icon_index = self.icon_index
        deep_index = self.deep_index
        equip_x_limit = int(round(fw * 0.62))

        # 1) 全量平移容错像素匹配（~60~100ms）
        batch_visual = icon_index.match_batch(
            [(crop, cell.cols, cell.rows) for cell, crop in valid_cells],
            top_k=10,
            check_rotation=True,
        )

        # 2) Wave 1（像素 + 极速 rec-only 先行）：在 ~0.5s 内直接锁定 80%~88% 清晰物品，
        #    把 DINOv2 与拼图 DBNet 算力 100% 集中到真正疑难/穿戴/高价未决格（107 格满仓耗时从 3.8s 暴降至 ~1.9s！）
        results: list[RecognitionResult] = []
        wave1_ocr_cache: list[tuple[str, float]] = [("", 0.0)] * len(valid_cells)
        merged_cands: list[list[VisualCandidate]] = list(batch_visual)
        q_embs_list: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None] = [
            None
        ] * len(valid_cells)
        need_deep_indices: list[int] = []

        for idx_i, ((cell, crop), vc) in enumerate(zip(valid_cells, batch_visual, strict=True)):
            is_char_2x2 = cell.cols == 2 and cell.rows == 2 and cell.x < equip_x_limit
            rec, _, _, defer = self._finalize_cell_recognition(
                cell=cell,
                bgr_crop=crop,
                visual_cands=vc,
                allow_ocr=True,
                allow_det_ocr=False,
                allow_enhanced_ocr=False,
                high_precision_mode=True,
                q_embs=None,
                icon_index=icon_index,
                deep_index=deep_index,
            )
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
            wave1_ocr_cache[idx_i] = (rec.ocr_text, 0.78 if rec.ocr_text else 0.0)

            # 左侧 2×2 穿戴槽、Wave 1 未确认/延迟格、或缺乏足够视觉把握的高价项一律进入 DINOv2 + 拼图 DBNet 精扫！
            locked_in_wave1 = (
                (not defer)
                and (not is_char_2x2)
                and rec.item is not None
                and (not rec.is_low_confidence)
                and (rec.item.best_price < 100_000 or rec.confidence >= 0.85)
            )
            if not locked_in_wave1:
                need_deep_indices.append(idx_i)

        # 3) 对未决格与左侧 2×2 穿戴槽集中执行一次批量 DINOv2-Small 深度视觉推理（通常仅 15~30 格，约 160~260ms）
        if need_deep_indices and deep_index is not None and deep_index.enabled:
            deep_queries = [
                (valid_cells[i][1], valid_cells[i][0].cols, valid_cells[i][0].rows)
                for i in need_deep_indices
            ]
            deep_equip_flags = [
                (
                    valid_cells[i][0].cols == 2
                    and valid_cells[i][0].rows == 2
                    and valid_cells[i][0].x < equip_x_limit
                )
                for i in need_deep_indices
            ]
            batch_deep, batch_embs = deep_index.match_batch_with_embeddings(
                deep_queries,
                top_k=10,
                check_rotation=True,
                allow_equip_flags=deep_equip_flags,
            )
            for idx_i, dmap, qemb in zip(need_deep_indices, batch_deep, batch_embs, strict=True):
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

        # 用刚融合好的 DINOv2+像素向量重新核验 Wave 1 文本（0.01ms/格），已确凿的直接锁定不进 Wave 2！
        need_wave2: list[int] = []
        for idx_i in need_deep_indices:
            cell, crop = valid_cells[idx_i]
            vc = merged_cands[idx_i]
            qemb = q_embs_list[idx_i]
            w1_txt, w1_cf = wave1_ocr_cache[idx_i]
            if w1_txt:
                refused = self._fuse_visual_and_shortname(
                    cell=cell,
                    bgr_crop=crop,
                    visual_cands=vc,
                    ocr_text=w1_txt,
                    ocr_conf=max(0.82, w1_cf),
                    q_embs=qemb,
                    icon_index=icon_index,
                    deep_index=deep_index,
                )
                if (
                    refused is not None
                    and not refused.is_low_confidence
                    and refused.item is not None
                    and (refused.item.best_price > 0 or "安全箱" in refused.item.name)
                ):
                    results[idx_i] = refused
                    continue
            else:
                fb_deep = self._fallback_visual_decision(cell, vc, "", 0.0)
                if (
                    not fb_deep.is_low_confidence
                    and fb_deep.item is not None
                    and fb_deep.confidence >= 0.80
                ):
                    results[idx_i] = fb_deep
                    continue
            need_wave2.append(idx_i)

        # Wave 2：拼图批量 DBNet det+rec（18 倍加速！一次 ONNX 覆盖 24 格仅 ~145ms，彻底消灭满仓超时漏扫描！）
        need_wave2.sort(
            key=lambda i: (
                0 if (merged_cands[i] and merged_cands[i][0].has_visual_twin) else 1,
                -(merged_cands[i][0].score if merged_cands[i] else 0.0),
            )
        )
        wave2_processed: set[int] = set()
        need_wave3: list[int] = []
        if need_wave2 and self.ocr.enabled and (time.perf_counter() - t0) * 1000.0 < budget_ms * 0.90:
            if hasattr(self.ocr, "read_short_names_batch_precise"):
                w2_queries = [(valid_cells[i][1], valid_cells[i][0].cols, valid_cells[i][0].rows) for i in need_wave2]
                w2_texts = self.ocr.read_short_names_batch_precise(w2_queries, enhanced=False)
            else:
                w2_texts = [
                    self.ocr.read_short_name_precise(
                        valid_cells[i][1], cols=valid_cells[i][0].cols, rows=valid_cells[i][0].rows
                    )
                    if hasattr(self.ocr, "read_short_name_precise")
                    else ("", 0.0)
                    for i in need_wave2
                ]
            for idx_i, (det_text, det_conf) in zip(need_wave2, w2_texts, strict=True):
                wave2_processed.add(idx_i)
                cell, crop = valid_cells[idx_i]
                vc = merged_cands[idx_i]
                qemb = q_embs_list[idx_i]
                cur = results[idx_i]
                best_rec = cur
                if det_text:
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
                    if det_fused is not None and (
                        cur.item is None
                        or (not det_fused.is_low_confidence and cur.is_low_confidence)
                        or (
                            cur.item.best_price == 0
                            and det_fused.item is not None
                            and det_fused.item.best_price > 0
                        )
                        or det_fused.confidence > cur.confidence
                    ):
                        best_rec = det_fused
                    else:
                        best_rec = self._fallback_visual_decision(
                            cell=cell,
                            visual_cands=vc,
                            ocr_text=det_text or wave1_ocr_cache[idx_i][0],
                            ocr_conf=det_conf,
                        )
                else:
                    best_rec = self._fallback_visual_decision(
                        cell=cell,
                        visual_cands=vc,
                        ocr_text=wave1_ocr_cache[idx_i][0],
                        ocr_conf=wave1_ocr_cache[idx_i][1],
                    )
                results[idx_i] = best_rec
                if best_rec.item is None or best_rec.is_low_confidence:
                    need_wave3.append(idx_i)

        # Wave 3：拼图批量第三阶段 CLAHE+锐化+宽格最右角增强精读（仅处理极少数残余顽固格，~140ms）
        if need_wave3 and self.ocr.enabled and (time.perf_counter() - t0) * 1000.0 < budget_ms * 0.95:
            if hasattr(self.ocr, "read_short_names_batch_precise"):
                w3_queries = [(valid_cells[i][1], valid_cells[i][0].cols, valid_cells[i][0].rows) for i in need_wave3]
                w3_texts = self.ocr.read_short_names_batch_precise(w3_queries, enhanced=True)
            else:
                w3_texts = [
                    self.ocr.read_short_name_enhanced(
                        valid_cells[i][1], cols=valid_cells[i][0].cols, rows=valid_cells[i][0].rows
                    )
                    if hasattr(self.ocr, "read_short_name_enhanced")
                    else ("", 0.0)
                    for i in need_wave3
                ]
            for idx_i, (enh_text, enh_conf) in zip(need_wave3, w3_texts, strict=True):
                if not enh_text:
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
                cur = results[idx_i]
                if enh_fused is not None and (
                    cur.item is None
                    or (not enh_fused.is_low_confidence and cur.is_low_confidence)
                    or enh_fused.confidence > cur.confidence
                ):
                    results[idx_i] = enh_fused

        # 对 Wave 2 因超密满仓超时未及 DBNet 的残留格，做一次严格纯视觉兜底（绝不卡在 defer 空态）
        for idx_i in need_wave2:
            if idx_i not in wave2_processed:
                cur = results[idx_i]
                if cur.item is None or cur.is_low_confidence:
                    fb = self._fallback_visual_decision(
                        cell=valid_cells[idx_i][0],
                        visual_cands=merged_cands[idx_i],
                        ocr_text=wave1_ocr_cache[idx_i][0],
                        ocr_conf=wave1_ocr_cache[idx_i][1],
                    )
                    if (not fb.is_low_confidence) or cur.item is None:
                        results[idx_i] = fb

        # 读取所有已确认可堆叠物品（子弹/现金）的精确堆叠数量
        for idx_i, rec in enumerate(results):
            if (
                rec.item is not None
                and (not rec.is_low_confidence)
                and rec.item.stack_max_size > 1
                and self.ocr.enabled
                and (time.perf_counter() - t0) * 1000.0 < (budget_ms + 250.0)
            ):
                rec.stack_count = self.ocr.read_stack_count(
                    valid_cells[idx_i][1], max_stack=rec.item.stack_max_size
                )

        final_results: list[RecognitionResult] = results

        # 3) 若玩家把鼠标停在某件特殊改枪/未知物品上按 F2，同步执行一次悬停 Tooltip 全名精查转正
        if cursor_pos is not None and (time.perf_counter() - t0) * 1000.0 < (budget_ms + 300.0):
            self._maybe_refine_on_hover(
                bgr_frame=bgr_frame,
                results=final_results,
                cursor_pos=cursor_pos,
                cell_px=grid_out.cell_px,
                force=True,
                now=time.monotonic(),
            )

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
        )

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

        is_dogtag_hit = self._is_dogtag_item(item) and top1.score >= 0.78
        ultra_strong_visual = (not top1.has_visual_twin) and top1.score >= 0.85 and margin >= 0.10
        meaningful_ocr = "".join(
            ch for ch in ocr_text if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff")
        )
        ocr_contradicts = (len(meaningful_ocr) >= 2) and (not is_dogtag_hit) and (not ultra_strong_visual)
        strong_ocr_contradicts = (
            (len(meaningful_ocr) >= 3 and ocr_conf >= 0.55)
            and (not is_dogtag_hit)
            and (not ultra_strong_visual)
        )
        high_price_item = item is not None and item.best_price >= 100_000
        big_item_pass = (
            area_cells >= 4
            and margin >= 0.14
            and (
                (not high_price_item and top1.score >= 0.56)
                or (high_price_item and top1.score >= 0.70)
            )
        )
        dominant_non_twin = (
            is_dogtag_hit
            or ultra_strong_visual
            or (
                (not top1.has_visual_twin)
                and (not ocr_contradicts)
                and (
                    (top1.score >= vcfg.fused_confidence and margin >= 0.05)
                    or big_item_pass
                )
            )
        )
        is_low = not dominant_non_twin
        suppress_item = strong_ocr_contradicts or (
            is_low
            and item is not None
            and item.best_price >= 100_000
            and (top1.has_visual_twin or top1.score < 0.58)
        )
        return RecognitionResult(
            cell=cell,
            item=None if suppress_item else item,
            confidence=top1.score,
            is_low_confidence=is_low,
            matched_via="unknown" if suppress_item else "icon",
            ocr_text=ocr_text,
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
        did_ocr = False
        did_det = False
        if allow_ocr and self.ocr.enabled:
            try:
                ocr_text, ocr_conf = self.ocr.read_short_name(
                    bgr_crop, cols=cell.cols, rows=cell.rows, allow_det_fallback=False
                )
            except TypeError:
                ocr_text, ocr_conf = self.ocr.read_short_name(
                    bgr_crop, cols=cell.cols, rows=cell.rows
                )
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
                    # 已有低风险快速命中先展示，未锁死的延迟到下一帧再跑 DBNet 精读
                    provisional = (
                        fused
                        if (fused is not None and fused.item is not None and fused.item.best_price < 100_000)
                        else RecognitionResult(
                            cell=cell,
                            item=None,
                            confidence=top1.score if top1 else 0.0,
                            is_low_confidence=True,
                            matched_via="icon",
                            ocr_text=ocr_text,
                        )
                    )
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
                    if det_fused is not None and (
                        fused is None
                        or (fused.item is not None and fused.item.best_price == 0 and det_fused.item is not None and det_fused.item.best_price > 0)
                        or (not det_fused.is_low_confidence and fused.is_low_confidence)
                        or det_fused.confidence > fused.confidence
                    ):
                        fused = det_fused
                    if det_conf >= ocr_conf:
                        ocr_text, ocr_conf = det_text, det_conf

            # 第三阶段增强精读（仅快捷键高精度快照模式，针对顽固淡字/宽枪格如 SVDS / 螺旋 / F-1）
            if (
                allow_enhanced_ocr
                and (not skip_det_for_dogtag)
                and (fused is None or fused.is_low_confidence)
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

        # 情况 3：无 OCR 结果或融合仍未达标，根据三路视觉得分与领先优势决定是否可靠
        if top1 is not None and top1.score >= vcfg.low_confidence_floor:
            item = self._prefer_weapon_preset(self.db.get(top1.uid), cell)
            # 2×2 穿戴槽跨尺寸纯视觉无 OCR 回落门槛提高至 >= 0.62，杜绝空护甲/空枪套/空面罩出误标！
            is_cross_dim_2x2 = (
                cell.cols == 2
                and cell.rows == 2
                and item is not None
                and (item.width != 2 or item.height != 2)
            )
            if is_cross_dim_2x2 and top1.score < 0.62:
                return (
                    RecognitionResult(
                        cell=cell,
                        item=None,
                        confidence=top1.score,
                        is_low_confidence=True,
                        matched_via="unknown",
                        ocr_text=ocr_text,
                    ),
                    did_ocr,
                    did_det,
                    False,
                )

            # 狗牌右上角印的是阵亡玩家随机 ID（如 x01xico / TheHighfa），视觉高命中狗牌绝不应被玩家 ID 判 OCR 矛盾！
            is_dogtag_hit = self._is_dogtag_item(item) and top1.score >= 0.78
            # 非视觉孪生且三路视觉极高置信度+大领先（如 KATT 0.87 / 3-24x42 0.86 / 9Pgzh 0.87），不被单次 OCR 失误一刀切抹杀
            ultra_strong_visual = (
                not top1.has_visual_twin
                and top1.score >= 0.85
                and margin >= 0.10
            )
            meaningful_ocr = "".join(
                ch for ch in ocr_text if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff")
            )
            ocr_contradicts = (len(meaningful_ocr) >= 2) and (not is_dogtag_hit) and (not ultra_strong_visual)
            strong_ocr_contradicts = (
                (len(meaningful_ocr) >= 3 and ocr_conf >= 0.55)
                and (not is_dogtag_hit)
                and (not ultra_strong_visual)
            )
            # 严控纯视觉无 OCR 时的“转正”门槛：>=10万 高价大件绝不在 0.48 低分转正（杜绝空黑背景冒出 158万 THICC 箱！）
            high_price_item = item is not None and item.best_price >= 100_000
            big_item_pass = (
                area_cells >= 4
                and margin >= 0.14
                and (
                    (not high_price_item and top1.score >= 0.56)
                    or (high_price_item and top1.score >= 0.70)
                )
            )
            dominant_non_twin = (
                is_dogtag_hit
                or ultra_strong_visual
                or (
                    (not top1.has_visual_twin)
                    and (not ocr_contradicts)
                    and (
                        (top1.score >= vcfg.fused_confidence and margin >= 0.05)
                        or big_item_pass
                    )
                )
            )
            is_low = not dominant_non_twin
            suppress_item = strong_ocr_contradicts or (
                is_low
                and item is not None
                and item.best_price >= 100_000
                and (top1.has_visual_twin or top1.score < 0.58)
            )
            return (
                RecognitionResult(
                    cell=cell,
                    item=None if suppress_item else item,
                    confidence=top1.score,
                    is_low_confidence=is_low,
                    matched_via="unknown" if suppress_item else "icon",
                    ocr_text=ocr_text,
                ),
                did_ocr,
                did_det,
                False,
            )

        return (
            RecognitionResult(
                cell=cell,
                item=None,
                confidence=top1.score if top1 else 0.0,
                is_low_confidence=True,
                matched_via="unknown",
                ocr_text=ocr_text,
            ),
            did_ocr,
            did_det,
            False,
        )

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
    ) -> RecognitionResult | None:
        vcfg = self.cfg.vision
        i_idx = icon_index if icon_index is not None else self.icon_index
        d_idx = deep_index if deep_index is not None else self.deep_index
        visual_score_map = {c.uid: c.score for c in visual_cands}

        # 统一归一化旧版汉化/英文客户端简称别名（如 军粮->MRE / Compass->指南针 / RR->RedRebel / Gamma箱->Gamma）
        _legacy_aliases = {
            "rr": "RedRebel",
            "军粮": "MRE",
            "个人配给口": "MRE",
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
        }
        raw_stripped = ocr_text.strip()
        raw_lower = raw_stripped.lower()
        # 左侧装备栏的 2×1 狗牌槽（USEC/BEAR）绝不能误匹配成 1×2 旋转后的 USEC 干员玩偶（10.3万）
        if cell.cols == 2 and cell.rows == 1 and raw_lower in ("usec", "bear"):
            return RecognitionResult(
                cell=cell,
                item=None,
                confidence=0.0,
                is_low_confidence=True,
                matched_via="unknown",
                ocr_text=ocr_text,
            )
        clean_ocr_raw = _legacy_aliases.get(raw_lower, raw_stripped)
        if cell.cols * cell.rows >= 4 and raw_lower == "m2":
            clean_ocr_raw = "ANA M2"
        elif cell.cols * cell.rows >= 2 and raw_lower == "f5":
            clean_ocr_raw = "F5 弹簧刀"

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

        dim_items = self.db.candidates_by_dims(cell.cols, cell.rows, include_rotated=True)
        dim_uids = [it.uid for it in dim_items]
        norm_ocr_raw = normalize_text(clean_ocr_raw)
        has_cjk_raw = any("\u4e00" <= ch <= "\u9fff" for ch in norm_ocr_raw)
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
                            extra_visual[u] = 0.48 * ds + 0.52 * ps
                        elif ds > 0.0:
                            extra_visual[u] = 0.80 * ds
                visual_score_map.update(extra_visual)
            for it, _ in dim_text_hits:
                if it.uid not in seen:
                    seen.add(it.uid)
                    pool_uids.append(it.uid)

        matches = self.db.match_short_name(
            clean_ocr_raw,
            candidate_uids=pool_uids if pool_uids else None,
            limit=32,
            min_score=60.0,
        )

        clean_ocr = clean_ocr_raw
        has_cjk = has_cjk_raw
        # 必须按归一化有效字符（剔除标点如 'BL:' -> 'bl' 仅 2 字符！）判断，彻底杜绝 'BL:' 触发血液样本 286 万！
        distinctive_text = (has_cjk and len(norm_ocr_raw) >= 2) or (len(norm_ocr_raw) >= 3)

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

        # 滚动底边/局部裁切/轻微错并兜底：玩家滚动仓库时底行 1×2/2×1 物品常露出半格（如 Aquamari / SLAAP / Alyonka / 电线），
        # 当同尺寸桶无匹配且 OCR 精准读出高区分度唯一简称时（英文 >=4 字符或中文 >=2 字，置信度 >=0.85），按几何兼容规则精准找回！
        if (
            top_dim_text < 90.0
            and ocr_conf >= 0.85
            and ((has_cjk and len(norm_ocr_raw) >= 2) or (not has_cjk and len(norm_ocr_raw) >= 4))
            and not (cell.cols == 2 and cell.rows == 1 and raw_lower in ("usec", "bear"))
        ):
            edge_hits = self.db.match_short_name(
                clean_ocr, candidate_uids=None, limit=8, min_score=99.0
            )
            edge_valid = [
                (it, sc)
                for it, sc in edge_hits
                if it.best_price > 0
                and it.width > 0
                and it.height > 0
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
        top_dim_item = matches[0][0] if matches else None
        top_dim_is_zero_secure_box = (
            top_dim_item is not None
            and top_dim_item.best_price == 0
            and "安全箱" in top_dim_item.name
            and visual_score_map.get(top_dim_item.uid, 0.0) < 0.45
        )
        if (
            area_cells >= 4
            and (top_dim_text < 90.0 or top_dim_is_zero_secure_box)
            and ocr_conf >= 0.76
            and (
                (has_cjk and len(eq_query) >= 2)
                or len(eq_query) >= 3
            )
        ):
            global_hits = self.db.match_short_name(
                eq_query, candidate_uids=None, limit=12, min_score=94.0
            )
            equip_hits = [
                (it, sc)
                for it, sc in global_hits
                if (
                    any(t in _equip_tags for t in it.tags)
                    and "barter" not in it.tags
                    and not ("安全箱" in it.name and it.best_price == 0)
                )
            ]
            if equip_hits:
                best_eq_sc = equip_hits[0][1]
                tied_eq = [(it, sc) for it, sc in equip_hits if sc >= best_eq_sc - 3.0]
                tied_norms = {it.short_name.lower() for it, _ in tied_eq}
                if len(tied_norms) == 1 or len(tied_eq) == 1:
                    def _equip_rank(pair: tuple[ItemRecord, float]) -> tuple[int, int, int, int]:
                        it, sc = pair
                        is_armband = 1 if "臂带" in it.name else 0
                        is_major_gear = 0 if any(
                            t in it.tags
                            for t in ("rig", "backpack", "armor", "helmet", "glasses", "headphones", "preset", "gun")
                        ) else 1
                        is_noflea = 1 if "noFlea" in it.tags else 0
                        return (-int(round(sc * 10)), is_armband, is_major_gear, is_noflea)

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
                    )

        # 全名子串兜底：处理客户端简称写成英文型号（如「UZI PRO Pistol」）而 DB shortName 为中文（如「UZI PRO 冲锋手枪」）的枪械/装备
        if (
            area_cells >= 2
            and top_dim_text < 85.0
            and ocr_conf >= 0.60
            and len(clean_ocr) >= 5
            and not has_cjk
        ):
            full_hits = self.db.match_full_name(clean_ocr, limit=6, min_score=78.0)
            gun_gear_hits = [
                (it, sc)
                for it, sc in full_hits
                if (
                    any(t in _equip_tags for t in it.tags)
                    and it.best_price > 0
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
                )

        # 对已被识别为“狗牌槽”（2×1 格但文字为 USEC/BEAR）且无高视觉匹配的情况，不放任回落到杂物武器配件
        if not matches:
            return None

        best_item: ItemRecord | None = None
        best_fused = -1.0
        best_v_score = -1.0
        exact_tie_count = sum(1 for _, sc in matches if sc >= 99.0)

        for item, text_score in matches:
            v_score = visual_score_map.get(item.uid, 0.0)
            # 1) 精确简称命中（如 PSU / 美元 / 螺栓 / 螺母 / 项链 / Tetriz / SG-C10）：
            #    同尺寸精确简称极高置信度采信，并用视觉分在同名候选间排序（区分散弹 vs 弹药盒）；
            #    但若该简称存在跨尺寸同名冲突（如 USEC 1×1 狗牌 vs 1×2 USEC 玩偶），需视觉佐证防止张冠李戴
            exact_short = distinctive_text and (
                (text_score >= 99.0 and ocr_conf >= 0.60)
                or (text_score >= 96.0 and ocr_conf >= 0.70)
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

            # 1b) 单字中文精确简称（如「药」「水」「书」「碱」「斧」），需叠加一定视觉佐证防止杂纹误触发
            exact_single_cjk = (
                has_cjk
                and len(norm_ocr_raw) == 1
                and text_score >= 99.0
                and ocr_conf >= 0.75
                and v_score >= 0.25
            )
            # 2) 高分简称或全名前缀命中（如 螺旋 -> 螺旋散热器，香烟 -> 云尔斯顿香烟）
            strong_prefix = distinctive_text and text_score >= 84.0 and ocr_conf >= 0.68
            # 3) 中文 1 字形近 OCR 错别字（如 劳力士->劳力土、金凤桶->金属桶、爆栓->螺栓、获萝汁->菠萝汁），有视觉佐证即转正
            cjk_typo_verified = (
                has_cjk
                and len(norm_ocr_raw) >= 2
                and text_score >= 66.0
                and ocr_conf >= 0.65
                and v_score >= 0.36
            )

            # 严控高价物品 (>=10万) 或同名碰撞项（如 Keycard / FMJ / BT）的视觉底线，
            # 杜绝白卡 Keycard 误标 80.8万 蓝记号卡、Blac 误标 579万 黑卡！
            if exact_short:
                if item.best_price >= 100_000:
                    min_v = 0.32
                elif exact_tie_count > 1:
                    min_v = 0.10
                else:
                    min_v = -0.25
            elif exact_single_cjk:
                min_v = 0.25
            elif strong_prefix:
                min_v = 0.32 if item.best_price >= 100_000 else 0.18
            elif cjk_typo_verified:
                min_v = 0.36
            else:
                min_v = 0.28
            if v_score < min_v:
                continue

            t_norm = (text_score / 100.0) * max(0.70, min(1.0, ocr_conf))
            if exact_short:
                # 同名碰撞（如 FMJ 散弹 vs 4万 FMJ 弹药盒、BT 5.45 vs 7BT1）提高视觉区分权重，绝不被高价盒反客为主！
                if exact_tie_count > 1:
                    fused = min(0.99, 0.56 + 0.40 * max(0.0, v_score) + 0.04 * t_norm)
                else:
                    fused = min(0.99, 0.78 + 0.18 * max(0.0, v_score) + 0.04 * t_norm)
            elif exact_single_cjk:
                fused = min(0.92, max(0.75, 0.40 * v_score + 0.60 * t_norm))
            elif strong_prefix:
                fused = min(0.95, max(0.74, 0.34 * max(0.0, v_score) + 0.66 * t_norm))
            elif cjk_typo_verified:
                fused = min(0.90, max(0.72, 0.50 * v_score + 0.50 * t_norm))
            elif text_score >= 92.0 and v_score >= 0.45:
                fused = max(0.86, 0.35 * v_score + 0.65 * t_norm)
            else:
                fused = 0.48 * v_score + 0.52 * t_norm

            # 压低 0₽ noFlea 任务/活动克隆体（如「文件」0₽ vs 「文件包」12.7万），不影响 0₽ 安全箱
            if item.best_price == 0 and "noFlea" in item.tags and "安全箱" not in item.name:
                fused -= 0.10

            # 仅当视觉分与融合分均几乎一致（真视觉孪生如 0₽ 已密封武器箱 vs 300万 武器箱）时，才按价格/可交易优先平局决胜！
            is_better = fused > best_fused + 0.015
            if (
                not is_better
                and best_item is not None
                and abs(fused - best_fused) <= 0.015
                and abs(v_score - best_v_score) <= 0.04
                and (1 if item.best_price > 0 else 0, 0 if "noFlea" in item.tags else 1, item.best_price)
                > (1 if best_item.best_price > 0 else 0, 0 if "noFlea" in best_item.tags else 1, best_item.best_price)
            ):
                is_better = True
            if is_better:
                best_fused = fused
                best_v_score = v_score
                best_item = item

        if best_item is None or best_fused < vcfg.low_confidence_floor:
            return None

        best_item = self._prefer_weapon_preset(best_item, cell)
        return RecognitionResult(
            cell=cell,
            item=best_item,
            confidence=best_fused,
            is_low_confidence=best_fused < vcfg.fused_confidence,
            matched_via="icon+ocr",
            ocr_text=ocr_text,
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
        if "ammoBox" in item.tags and "noFlea" in item.tags and item.best_price <= 1000:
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
