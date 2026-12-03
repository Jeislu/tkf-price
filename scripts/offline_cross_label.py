#!/usr/bin/env python3
"""Step 4B-0 离线三路独立交叉标注器（面向真实塔科夫截图，零人工标注 + 显式分歧率暴露）。

设计原则（严格遵循 docs/ROADMAP.md Step 4B-0）：
1. 与线上 `<3s` 管线完全独立：不使用线上 `IconIndex` / `DINOv2` / `_fuse_visual_and_shortname`；
2. 三路独立离线信号：
   - Signal 1（重型高分 OCR）：3× 插值放大 + 亮字增强 + 多候选词库独立短名匹配；
   - Signal 2（高分辨率 Alpha 掩码 CIE Lab 像素残差模板比对）：直接加载 `data/icons/*.webp`
     RGBA 透明图标，在前景掩码内对齐零均值 Lab 色差与结构相关（独立于灰度 ZNCC 与 DINOv2）；
   - Signal 3（可选本地重型 VLM，如 OpenAI 兼容端点 Ollama/vLLM/LM Studio）：仅限离线标注，
     绝不进入线上运行时；未配置 `--vlm-url` 时显式标记为 `2way_no_vlm` 模式并执行更严苛的双路一致门槛。
3. 显式统计并暴露分歧率与难例桶（`disagreements.json`）：
   - 仅将多路达成一致的格子写入 `gt/<case>.json`（与 `auto_gt_scorer.py` 格式 100% 兼容）；
   - 同时完整输出 `disagreement_rate` 与各难例桶分布，严防只测容易格掩盖真实盲区。
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from tkf_price.config import TierConfig, load_config
from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.data.pricing import classify_tier, format_price_zh
from tkf_price.models import GridCellBox, ItemRecord
from tkf_price.vision.grid_detector import GridDetector
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.weapon_inspector import WeaponInspector
from tkf_price.vision.yolo_detector import YOLO_MODEL_FILENAME, YoloGridDetector


class AlphaLabTemplateMatcher:
    """完全独立于线上 `IconIndex` 的离线全分辨 RGBA 前景 CIE Lab 残差比对器。"""

    def __init__(self, db: PriceDatabase, icons_dir: Path, unit_px: int = 36) -> None:
        self.db = db
        self.icons_dir = icons_dir
        self.unit_px = unit_px
        self._by_dim: dict[tuple[int, int], list[ItemRecord]] = defaultdict(list)
        self._tmpl_cache: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray]] = {}

        for it in db.all_items():
            if it.width <= 0 or it.height <= 0 or it.best_price <= 0:
                continue
            if not (icons_dir / f"{it.uid}.webp").exists():
                continue
            self._by_dim[(it.width, it.height)].append(it)

    def _get_template(self, uid: str, w_cells: int, h_cells: int, rotated: bool) -> tuple[np.ndarray, np.ndarray] | None:
        key = (uid, rotated)
        cached = self._tmpl_cache.get(key)
        if cached is not None:
            return cached
        path = self.icons_dir / f"{uid}.webp"
        if not path.exists():
            return None
        try:
            with Image.open(path) as im:
                rgba = im.convert("RGBA")
                if rotated:
                    rgba = rgba.rotate(-90, expand=True)
                tw = max(16, w_cells * self.unit_px)
                th = max(16, h_cells * self.unit_px)
                rgba = rgba.resize((tw, th), Image.Resampling.LANCZOS)
                arr = np.asarray(rgba, dtype=np.uint8)
        except Exception:
            return None

        bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        mask = arr[:, :, 3] >= 48
        # 避开右上角短名文本区（顶部 24%）与右下角堆叠/FIR 区，专注纯物品本体外观
        th_p, tw_p = mask.shape
        mask[: max(4, int(th_p * 0.24)), int(tw_p * 0.15) :] = False
        mask[int(th_p * 0.78) :, int(tw_p * 0.65) :] = False
        if int(np.count_nonzero(mask)) < 24:
            mask = arr[:, :, 3] >= 48
        res = (lab, mask)
        if len(self._tmpl_cache) > 6000:
            self._tmpl_cache.clear()
        self._tmpl_cache[key] = res
        return res

    def match_cell(
        self,
        cell_bgr: np.ndarray,
        cols: int,
        rows: int,
        *,
        candidate_items: list[ItemRecord] | None = None,
        top_k: int = 5,
    ) -> list[tuple[ItemRecord, float, float]]:
        """返回 [(ItemRecord, combined_score, lab_delta_e), ...] 降序列表。"""
        if cell_bgr.size == 0:
            return []
        tw = max(16, cols * self.unit_px)
        th = max(16, rows * self.unit_px)
        obs_bgr = cv2.resize(cell_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        obs_lab = cv2.cvtColor(obs_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        pool: list[tuple[ItemRecord, bool]] = []
        if candidate_items is not None:
            for it in candidate_items:
                if it.width == cols and it.height == rows:
                    pool.append((it, False))
                elif it.width == rows and it.height == cols and it.width != it.height:
                    pool.append((it, True))
        else:
            for it in self._by_dim.get((cols, rows), ()):
                pool.append((it, False))
            if cols != rows:
                for it in self._by_dim.get((rows, cols), ()):
                    pool.append((it, True))

        if not pool:
            return []

        scored: list[tuple[ItemRecord, float, float]] = []
        for it, rot in pool:
            tmpl = self._get_template(it.uid, cols, rows, rot)
            if tmpl is None:
                continue
            t_lab, mask = tmpl
            if t_lab.shape != obs_lab.shape or int(np.count_nonzero(mask)) < 16:
                continue
            o_l = obs_lab[:, :, 0][mask]
            t_l = t_lab[:, :, 0][mask]
            o_l0 = o_l - float(np.mean(o_l))
            t_l0 = t_l - float(np.mean(t_l))
            denom = float(np.linalg.norm(o_l0) * np.linalg.norm(t_l0))
            if denom < 1e-5:
                continue
            l_corr = float(np.dot(o_l0, t_l0) / denom)
            if l_corr < 0.25:
                continue

            # 零均值亮度差 + 原始 Lab a/b 色度差（高保真区分同模异色变体！）
            dl = o_l0 - t_l0
            da = obs_lab[:, :, 1][mask] - t_lab[:, :, 1][mask]
            db_c = obs_lab[:, :, 2][mask] - t_lab[:, :, 2][mask]
            mean_de = float(np.mean(np.sqrt(dl * dl + 1.35 * (da * da + db_c * db_c))))
            color_sim = float(np.exp(-mean_de / 26.0))
            combined = 0.58 * max(0.0, l_corr) + 0.42 * color_sim
            scored.append((it, combined, mean_de))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def _signal1_heavy_ocr(
    ocr: OcrEngine,
    db: PriceDatabase,
    cell_bgr: np.ndarray,
    cols: int,
    rows: int,
) -> tuple[str, float, list[tuple[ItemRecord, float]]]:
    """Signal 1：高分辨率短名精读（原尺寸 + 2× 放大 + CLAHE 对比增强）与独立同维度词库匹配。"""
    h, w = cell_bgr.shape[:2]
    if h < 16 or w < 16 or not ocr.enabled:
        return "", 0.0, []
    up = cv2.resize(cell_bgr, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    up_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    best_txt = ""
    best_conf = 0.0
    for variant in (cell_bgr, up, up_clahe):
        txt, conf = ocr.read_short_name(
            variant,
            cols=cols,
            rows=rows,
            allow_det_fallback=True,
            allow_inv_pass=True,
        )
        if txt and conf > best_conf:
            best_txt, best_conf = txt, float(conf)

    if not best_txt or best_conf < 0.45:
        return best_txt, best_conf, []

    cand_uids = [
        it.uid
        for it in db.all_items()
        if (it.width == cols and it.height == rows) or (it.width == rows and it.height == cols)
    ]
    hits = db.match_short_name(best_txt, candidate_uids=cand_uids, limit=6, min_score=78.0)
    return best_txt, best_conf, hits


def _signal3_vlm_vote(
    cell_bgr: np.ndarray,
    shortlist: list[ItemRecord],
    *,
    vlm_url: str,
    vlm_model: str,
    vlm_api_key: str = "",
    timeout_sec: float = 15.0,
) -> tuple[str | None, str]:
    """Signal 3：调用离线 OpenAI 兼容本地 VLM，对候选列表执行独立第三路投票（绝不用于线上）。"""
    if not vlm_url or not shortlist:
        return None, "disabled"
    up = cv2.resize(cell_bgr, (cell_bgr.shape[1] * 2, cell_bgr.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", up)
    if not ok:
        return None, "encode_error"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    options_txt = "\n".join(
        f"{idx}. [{it.uid}] {it.short_name} — {it.name} ({it.width}x{it.height}, {it.best_price} RUB)"
        for idx, it in enumerate(shortlist[:8], 1)
    )
    prompt = (
        "You are an offline Escape from Tarkov item labeler. Inspect the inventory cell image "
        "(including the top-right short name and exact item appearance/color) and choose the matching option.\n"
        f"Candidates:\n{options_txt}\n"
        'Reply strictly with JSON: {"uid": "<chosen_uid_or_UNKNOWN>", "reason": "<brief>"}'
    )
    payload = {
        "model": vlm_model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    if vlm_api_key:
        headers["Authorization"] = f"Bearer {vlm_api_key}"
    req = urllib.request.Request(
        vlm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = str(data["choices"][0]["message"]["content"]).strip()
        # 解析 JSON 片段
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(content[start : end + 1])
            uid = str(parsed.get("uid", "")).strip()
            valid = {it.uid for it in shortlist}
            if uid in valid:
                return uid, str(parsed.get("reason", ""))
            return None, f"unknown:{uid}"
        return None, "unparsed_vlm_reply"
    except Exception as exc:
        return None, f"vlm_error:{exc}"


def _build_gt_record_from_item(
    cell: GridCellBox,
    item: ItemRecord,
    db: PriceDatabase,
    tiers: TierConfig,
    stack: int = 1,
    agreement_mode: str = "2way_strict",
) -> dict[str, Any]:
    """将达成一致的真实格子封装为与 `auto_gt_scorer.py` 100% 兼容的 GT 条目。"""
    unit_p = max(0, int(item.best_price))
    total_p = unit_p * max(1, stack)
    sn_norm = normalize_text(item.short_name)
    dim_key = (min(cell.cols, cell.rows), max(cell.cols, cell.rows))
    acc_uids = [item.uid]
    min_p, max_p = unit_p, unit_p
    my_tier = classify_tier(unit_p, tiers)
    for sib in db.all_items():
        if sib.uid == item.uid or sib.best_price <= 0:
            continue
        if (min(sib.width, sib.height), max(sib.width, sib.height)) != dim_key:
            continue
        if normalize_text(sib.short_name) != sn_norm:
            continue
        hi, lo = max(unit_p, sib.best_price), max(1, min(unit_p, sib.best_price))
        if hi / lo <= 1.15 and classify_tier(sib.best_price, tiers) == my_tier:
            acc_uids.append(sib.uid)
            min_p = min(min_p, sib.best_price)
            max_p = max(max_p, sib.best_price)

    lo_u = max(1, int(round(min_p * 0.90)))
    hi_u = max(lo_u, int(round(max_p * 1.10)))
    return {
        "bbox": [int(cell.x), int(cell.y), int(cell.w), int(cell.h)],
        "shortname_bbox": None,
        "cols": int(cell.cols),
        "rows": int(cell.rows),
        "orig_cols": int(item.width),
        "orig_rows": int(item.height),
        "rotated": bool(cell.cols == item.height and cell.rows == item.width and item.width != item.height),
        "clipped_edge": "none",
        "occluded_frac": 0.0,
        "z_layer": 0,
        "uid": item.uid,
        "name": item.name,
        "short_name": item.short_name,
        "background_color": item.background_color,
        "tags": list(item.tags),
        "stack": max(1, stack),
        "unit_price": unit_p,
        "total_price": total_p,
        "tier": classify_tier(total_p, tiers).value if total_p > 0 else "none",
        "is_weapon_base": False,
        "expected_price_text": format_price_zh(unit_p if stack > 1 else total_p),
        "acceptable_price_uids": sorted(set(acc_uids)),
        "acceptable_unit_price_range": [lo_u, hi_u],
        "acceptable_total_price_range": [lo_u * max(1, stack), hi_u * max(1, stack)],
        "is_ambiguous_twin": False,
        "label_agreement_mode": agreement_mode,
    }


def cross_label_image(
    img_path: Path,
    db: PriceDatabase,
    matcher: AlphaLabTemplateMatcher,
    ocr: OcrEngine,
    *,
    vlm_url: str = "",
    vlm_model: str = "",
    vlm_api_key: str = "",
    tiers: TierConfig | None = None,
    yolo_detector: YoloGridDetector | None = None,
    weapon_inspector: WeaponInspector | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """对单张真实截图执行离线三路（或显式双路）独立交叉标注，返回 (gt_obj, diag_obj)。"""
    tiers = tiers or TierConfig()
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    h, w = bgr.shape[:2]
    grid_det = GridDetector()
    grid_out = grid_det.detect(bgr)
    # 合并 YOLO11n 检测到的滚动截半/边缘格，避免线上合法召回格被评测器误判为幽灵标签！
    yolo_out = None
    if yolo_detector is not None and yolo_detector.available and h >= 640 and w >= 1000:
        yolo_out = yolo_detector.detect(bgr)
        grid_out = grid_det.fuse_with_yolo(bgr, grid_out, yolo_out)
    cells = [c for c in grid_out.items if not c.is_searching and c.w >= 24 and c.h >= 24]

    # 定位武器检视弹窗：弹窗内 inspect_weapon/inspect_mod 由专用模块产出，离线网格标注不覆盖该区，显式写入 ignore_regions
    extra_ignore_regions: list[list[int]] = []
    if weapon_inspector is not None and h >= 640 and w >= 1000:
        ins_wins = weapon_inspector.detect_inspect_windows(
            bgr,
            grid_out.cell_px,
            yolo_inspects=yolo_out.inspects if yolo_out is not None else None,
        )
        for iw in ins_wins:
            extra_ignore_regions.append([int(iw.x), int(iw.y), int(iw.w), int(iw.h)])
        if yolo_out is not None:
            for ib in yolo_out.inspects:
                if ib.conf >= 0.55 and ib.w >= 200 and ib.h >= 200:
                    extra_ignore_regions.append([int(ib.x), int(ib.y), int(ib.w), int(ib.h)])
        if extra_ignore_regions:
            filtered_cells: list[GridCellBox] = []
            for c in cells:
                c_area = float(max(1, c.w * c.h))
                in_ins = any(
                    max(0, min(c.x + c.w, ix + iw) - max(c.x, ix))
                    * max(0, min(c.y + c.h, iy + ih) - max(c.y, iy))
                    / c_area
                    >= 0.25
                    for ix, iy, iw, ih in extra_ignore_regions
                )
                if not in_ins:
                    filtered_cells.append(c)
            cells = filtered_cells

    use_vlm = bool(vlm_url and vlm_model)
    mode_tag = "3way_with_vlm" if use_vlm else "2way_no_vlm"

    agreed_items: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()

    for c in cells:
        crop = bgr[max(0, c.y) : min(h, c.y + c.h), max(0, c.x) : min(w, c.x + c.w)]
        if crop.size == 0:
            continue
        # 快速过滤纯空白网格（标准差极低）
        gray_std = float(np.std(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))
        if gray_std < 9.0:
            bucket_counts["empty_cell"] += 1
            continue

        # Signal 1: 重型 3x OCR
        ocr_txt, ocr_conf, ocr_hits = _signal1_heavy_ocr(ocr, db, crop, c.cols, c.rows)

        # Signal 2: 高分 Alpha Lab 模板比对（先对同尺寸全库精扫）
        tmpl_hits = matcher.match_cell(crop, c.cols, c.rows, candidate_items=None, top_k=5)

        s1_top = ocr_hits[0] if ocr_hits else None
        s2_top = tmpl_hits[0] if tmpl_hits else None
        s2_margin = (tmpl_hits[0][1] - tmpl_hits[1][1]) if len(tmpl_hits) >= 2 else (tmpl_hits[0][1] if tmpl_hits else 0.0)

        # 若有 VLM，合并 Signal 1 + Signal 2 shortlist 送入 Signal 3
        vlm_uid: str | None = None
        vlm_note = "disabled"
        if use_vlm:
            shortlist_map: dict[str, ItemRecord] = {}
            for it, _sc in ocr_hits[:4]:
                shortlist_map[it.uid] = it
            for it, _sc, _de in tmpl_hits[:4]:
                shortlist_map.setdefault(it.uid, it)
            if shortlist_map:
                vlm_uid, vlm_note = _signal3_vlm_vote(
                    crop,
                    list(shortlist_map.values()),
                    vlm_url=vlm_url,
                    vlm_model=vlm_model,
                    vlm_api_key=vlm_api_key,
                )

        # 严格一致性判定
        agreed_item: ItemRecord | None = None
        disagree_bucket = ""

        if s1_top is None and not ocr_txt:
            disagree_bucket = "ocr_empty"
        elif s1_top is None:
            disagree_bucket = "ocr_no_db_match"
        elif s2_top is None:
            disagree_bucket = "template_no_match"
        else:
            s1_item, s1_sc = s1_top
            s2_item, s2_sc, s2_de = s2_top
            s1_uids_top = {it.uid for it, sc in ocr_hits if sc >= s1_sc - 2.0}
            s1_s2_agree = (s2_item.uid in s1_uids_top) and s1_sc >= 86.0 and ocr_conf >= 0.65 and s2_sc >= 0.56

            if use_vlm:
                if s1_s2_agree and vlm_uid == s2_item.uid:
                    agreed_item = s2_item
                elif s1_s2_agree and vlm_uid != s2_item.uid:
                    disagree_bucket = "vlm_disagreement"
                else:
                    disagree_bucket = "ocr_vs_template"
            else:
                # 2way_no_vlm 模式下要求 Signal 1 & Signal 2 一致且 Lab 残差足够小/margin 明确
                if s1_s2_agree and (s2_margin >= 0.035 or s2_de <= 18.0 or len(s1_uids_top) == 1):
                    agreed_item = s2_item
                elif s1_s2_agree:
                    disagree_bucket = "low_margin_twin"
                else:
                    disagree_bucket = "ocr_vs_template"

        if agreed_item is not None:
            stack = 1
            if agreed_item.stack_max_size > 1 and ocr.enabled:
                stack = max(1, int(ocr.read_stack_count(crop, max_stack=agreed_item.stack_max_size)))
            agreed_items.append(
                _build_gt_record_from_item(
                    cell=c,
                    item=agreed_item,
                    db=db,
                    tiers=tiers,
                    stack=stack,
                    agreement_mode=mode_tag,
                )
            )
            bucket_counts["agreed"] += 1
        else:
            bucket_counts[disagree_bucket or "other_disagreement"] += 1
            disagreements.append(
                {
                    "bbox": [int(c.x), int(c.y), int(c.w), int(c.h)],
                    "dims": f"{c.cols}x{c.rows}",
                    "bucket": disagree_bucket,
                    "signal1_ocr": {
                        "text": ocr_txt,
                        "conf": round(ocr_conf, 3),
                        "top": (
                            {"uid": s1_top[0].uid, "short": s1_top[0].short_name, "score": round(s1_top[1], 1)}
                            if s1_top
                            else None
                        ),
                    },
                    "signal2_alpha_lab": (
                        {
                            "uid": s2_top[0].uid,
                            "short": s2_top[0].short_name,
                            "score": round(s2_top[1], 4),
                            "delta_e": round(s2_top[2], 2),
                            "margin": round(s2_margin, 4),
                        }
                        if s2_top
                        else None
                    ),
                    "signal3_vlm": {"uid": vlm_uid, "note": vlm_note},
                }
            )

    non_empty_total = int(bucket_counts["agreed"]) + len(disagreements)
    disagree_rate = round(len(disagreements) / float(max(1, non_empty_total)), 4)

    gt_obj = {
        "case_name": img_path.name,
        "image_path": str(img_path),
        "split": "real_cross_labeled",
        "scenario": "real_capture",
        "agreement_mode": mode_tag,
        "resolution": [w, h],
        "cell_px": round(float(grid_out.cell_px), 2),
        "is_negative": False,
        "is_partial_gt": True,
        "ignore_regions": [d["bbox"] for d in disagreements] + extra_ignore_regions,
        "popups": [],
        "items": agreed_items,
        "cross_label_stats": {
            "proposed_cells": len(cells),
            "non_empty_cells": non_empty_total,
            "agreed_cells": len(agreed_items),
            "disagreed_cells": len(disagreements),
            "disagreement_rate": disagree_rate,
            "buckets": dict(bucket_counts),
        },
    }
    diag_obj = {
        "case_name": img_path.name,
        "agreement_mode": mode_tag,
        "stats": gt_obj["cross_label_stats"],
        "disagreements": disagreements,
    }
    return gt_obj, diag_obj


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 4B-0 真实截图离线三路独立交叉标注器")
    parser.add_argument("--images", type=Path, nargs="+", required=True, help="真实截图文件或目录列表")
    parser.add_argument("--out-dir", type=Path, required=True, help="输出目录（gt/、manifest.json、disagreements.json）")
    parser.add_argument("--mode", choices=["pve", "pvp"], default="pve", help="物价模式")
    parser.add_argument("--vlm-url", type=str, default="", help="可选：离线 OpenAI 兼容 VLM 接口 URL")
    parser.add_argument("--vlm-model", type=str, default="", help="可选：离线 VLM 模型名")
    parser.add_argument("--vlm-api-key", type=str, default="", help="可选：VLM API Key")
    parser.add_argument(
        "--rec-model-type",
        choices=["small", "medium", "server"],
        default="medium",
        help="离线标注专用 OCR 档位（默认 medium，与线上 small 异构独立）",
    )
    args = parser.parse_args()

    img_paths: list[Path] = []
    for p in args.images:
        if p.is_dir():
            for fp in sorted(p.iterdir()):
                if fp.suffix.lower() in {".png", ".jpg", ".jpeg"} and "_annotated" not in fp.stem:
                    img_paths.append(fp)
        elif p.exists():
            img_paths.append(p)
    if not img_paths:
        print("ERROR: no input images found", file=sys.stderr)
        return 1

    cfg = load_config()
    data_dir = cfg.data.resolved_data_dir()
    db = PriceDatabase(data_dir / "tarkov_prices.db", mode=args.mode)
    matcher = AlphaLabTemplateMatcher(db=db, icons_dir=data_dir / "icons")
    ocr = OcrEngine(enabled=True, rec_model_type=args.rec_model_type)
    ocr.warm_up()
    yolo_path = data_dir / "models" / YOLO_MODEL_FILENAME
    yolo_det = YoloGridDetector(yolo_path) if yolo_path.exists() else None
    if yolo_det is not None and yolo_det.available:
        yolo_det.warm_up()
    weapon_ins = WeaponInspector(db=db, ocr=ocr, deep_index=None)

    gt_dir = args.out_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    all_diags: list[dict[str, Any]] = []
    agg_buckets: Counter[str] = Counter()
    total_non_empty = 0
    total_agreed = 0

    for ip in img_paths:
        t0 = time.perf_counter()
        gt_obj, diag_obj = cross_label_image(
            ip,
            db=db,
            matcher=matcher,
            ocr=ocr,
            vlm_url=args.vlm_url,
            vlm_model=args.vlm_model,
            vlm_api_key=args.vlm_api_key,
            yolo_detector=yolo_det,
            weapon_inspector=weapon_ins,
        )
        gt_path = gt_dir / f"{ip.stem}.json"
        gt_path.write_text(json.dumps(gt_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        st = gt_obj["cross_label_stats"]
        total_non_empty += int(st["non_empty_cells"])
        total_agreed += int(st["agreed_cells"])
        for bk, bv in st["buckets"].items():
            agg_buckets[bk] += int(bv)
        all_diags.append(diag_obj)
        manifest.append(
            {
                "name": ip.name,
                "path": str(ip.resolve()),
                "gt_path": str(gt_path.resolve()),
                "tier": "real_cross_labeled",
                "split": "real",
                "is_negative": False,
                "tags": ["real", gt_obj["agreement_mode"]],
            }
        )
        el_s = time.perf_counter() - t0
        print(
            f"{ip.name:<32} mode={gt_obj['agreement_mode']} "
            f"agreed={st['agreed_cells']}/{st['non_empty_cells']} "
            f"disagree_rate={st['disagreement_rate'] * 100:.1f}% buckets={st['buckets']} ({el_s:.1f}s)",
            flush=True,
        )

    overall_disagree = round(
        (total_non_empty - total_agreed) / float(max(1, total_non_empty)), 4
    )
    summary = {
        "agreement_mode": "3way_with_vlm" if (args.vlm_url and args.vlm_model) else "2way_no_vlm",
        "images": len(img_paths),
        "total_non_empty_cells": total_non_empty,
        "total_agreed_cells": total_agreed,
        "overall_disagreement_rate": overall_disagree,
        "aggregate_buckets": dict(agg_buckets),
        "per_image": all_diags,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "disagreements.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"\nSUMMARY: agreed={total_agreed}/{total_non_empty} "
        f"(overall disagreement_rate={overall_disagree * 100:.1f}%, buckets={dict(agg_buckets)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
