#!/usr/bin/env python3
"""Step 4B-0 价格导向自动化评分器与防退化 CI 门禁。

以“玩家最终在屏幕上看到的显示价格正确率”为唯一核心指标，彻底替代旧的“贴签数/检测数”代理指标：
1. IoU >= 0.45 贪心一对一匹配（区分可见 GT、被弹窗遮挡 GT 与真双胞胎可抑制 GT）；
2. 主指标：显示价格错误率 + Wilson 95% 置信区间、P0 灾难错价数、价值加权错误率、红/紫/蓝/白分桶误差与覆盖率；
3. 辅助指标：覆盖率、检测召回率、幽灵标签、负样本误报（同时统计端到端 `skip_state_gate=False` 与 `True`）、
   风险-覆盖曲线（AURC 与 @50/70/80/90/100% 风险）、按场景/分辨率/格尺寸/截半状态分层统计、Top-N 混淆对与时延分位；
4. `compare_reports(baseline, candidate)`：用于 Step 4B-2..4B-6 每次迭代的自动化零退化门禁。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def bbox_iou(a: list[int] | tuple[int, int, int, int], b: list[int] | tuple[int, int, int, int]) -> float:
    """计算 [x, y, w, h] 轴对齐矩形的 IoU。"""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    union = float(aw * ah + bw * bh) - inter
    return inter / max(1e-9, union)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """二项比例的 Wilson 95% 置信区间。"""
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k <= 0 else max(0.0, center - half)
    hi = 1.0 if k >= n else min(1.0, center + half)
    return lo, hi


def size_bucket_label(cols: int, rows: int) -> str:
    """将物品格尺寸划分为结构化分层桶。"""
    c_min, c_max = min(max(1, cols), max(1, rows)), max(max(1, cols), max(1, rows))
    area = c_min * c_max
    if area == 1:
        return "1x1"
    if area == 2:
        return "1x2"
    if c_min == 2 and c_max == 2:
        return "2x2"
    if area <= 4:
        return "3-4cells"
    return "5+cells"


def bbox_containment(pred_box: list[int] | tuple[int, int, int, int], gt_box: list[int] | tuple[int, int, int, int]) -> float:
    """计算预测框落在 GT 框内部的比例（intersection / pred_area）。"""
    ax0, ay0, aw, ah = pred_box
    bx0, by0, bw, bh = gt_box
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return float((ix1 - ix0) * (iy1 - iy0)) / float(aw * ah)


def greedy_iou_match(
    preds: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    iou_thresh: float = 0.45,
    *,
    allow_containment_fallback: bool = False,
    min_containment: float = 0.85,
    min_fallback_iou: float = 0.25,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """按 IoU 降序执行 1-to-1 贪心匹配，返回 (matches[(pi, gi, iou)], unmatched_preds, unmatched_gts)。

    当 `allow_containment_fallback=True` 时，二阶段将完全落入某未匹配大件 GT 内部（如竖放 2×5 步枪被切成 2×2，
    `containment >= 0.85` 且 `IoU >= 0.25`）的价签归属给该 GT，避免把贴在真实步枪上的正确价签误判为“空白区幽灵标签”。
    """
    pairs: list[tuple[float, int, int]] = []
    for pi, pr in enumerate(preds):
        pb = [int(pr["x"]), int(pr["y"]), int(pr["w"]), int(pr["h"])]
        for gi, gt in enumerate(gts):
            gb = gt["bbox"]
            iou = bbox_iou(pb, gb)
            if iou >= iou_thresh:
                pairs.append((iou, pi, gi))
    pairs.sort(key=lambda t: t[0], reverse=True)

    used_p: set[int] = set()
    used_g: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matches.append((pi, gi, iou))

    if allow_containment_fallback:
        fb_pairs: list[tuple[float, float, int, int]] = []
        for pi, pr in enumerate(preds):
            if pi in used_p:
                continue
            pb = [int(pr["x"]), int(pr["y"]), int(pr["w"]), int(pr["h"])]
            for gi, gt in enumerate(gts):
                if gi in used_g:
                    continue
                gb = gt["bbox"]
                iou = bbox_iou(pb, gb)
                cont = bbox_containment(pb, gb)
                if cont >= min_containment and iou >= min_fallback_iou:
                    fb_pairs.append((iou, cont, pi, gi))
        fb_pairs.sort(key=lambda t: (t[0], t[1]), reverse=True)
        for iou, _cont, pi, gi in fb_pairs:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            matches.append((pi, gi, iou))

    unmatched_p = [i for i in range(len(preds)) if i not in used_p]
    unmatched_g = [i for i in range(len(gts)) if i not in used_g]
    return matches, unmatched_p, unmatched_g


def _evaluate_tag_price(
    pred: dict[str, Any],
    gt: dict[str, Any],
) -> dict[str, Any]:
    """判定单个已匹配显示价签的价格准确性、档位准确性与是否触发 P0 灾难错价。"""
    pred_uid = str(pred.get("uid", "") or "")
    pred_unit = max(0, int(pred.get("unit_price", pred.get("price", 0)) or 0))
    pred_stack = max(1, int(pred.get("stack", 1) or 1))
    pred_total = max(0, int(pred.get("total_price", pred_unit * pred_stack) or 0))
    pred_tier = str(pred.get("tier", "") or "")

    gt_unit = max(0, int(gt.get("unit_price", 0) or 0))
    gt_stack = max(1, int(gt.get("stack", 1) or 1))
    gt_total = max(0, int(gt.get("total_price", gt_unit * gt_stack) or 0))
    gt_tier = str(gt.get("tier", "") or "")

    acc_uids = set(gt.get("acceptable_price_uids") or [gt.get("uid", "")])
    u_lo, u_hi = gt.get("acceptable_unit_price_range") or [int(gt_unit * 0.9), int(gt_unit * 1.1)]
    t_lo, t_hi = gt.get("acceptable_total_price_range") or [int(gt_total * 0.9), int(gt_total * 1.1)]

    uid_ok = bool(pred_uid) and (pred_uid in acc_uids)
    unit_ok = u_lo <= pred_unit <= u_hi
    total_ok = t_lo <= pred_total <= t_hi
    tier_ok = (pred_tier == gt_tier) if (pred_tier and gt_tier) else True

    stack_error = False
    if gt_stack > 1:
        # 堆叠物品：单价与总价必须同时准确；单价对而总价错（如 stack_budget_cut 掉回 stack=1）严格计入 stack_error 且判错，绝不被 tier_ok 洗白！
        if (unit_ok or uid_ok) and not total_ok:
            stack_error = True
        is_correct = unit_ok and total_ok
    else:
        # 非堆叠物品：即使 uid 命中也必须检验 total_ok（防止 noFlea 拆包/跳蚤手续费/价格计算 bug 被 uid_ok 放行！）
        is_correct = total_ok

    # 检查基础武器估值 `>` 前缀格式一致性
    gt_is_wb = bool(gt.get("is_weapon_base", False))
    pred_is_wb = bool(pred.get("is_weapon_base", False))
    pred_ptext = str(pred.get("price_text", "") or "")
    weapon_prefix_err = False
    if gt_is_wb and pred_ptext and not (pred_is_wb or pred_ptext.startswith(">")):
        weapon_prefix_err = True
    elif (not gt_is_wb) and pred_ptext.startswith(">") and str(pred.get("via", "")) != "inspect_weapon":
        weapon_prefix_err = True

    # P0 灾难错价：>= 10万档位且倍率误差 >= 5×
    hi_v = max(pred_total, gt_total)
    lo_v = max(1, min(pred_total, gt_total))
    ratio_err = hi_v / float(lo_v)
    is_p0 = (not is_correct) and (hi_v >= 100_000) and (ratio_err >= 5.0)
    gt_uid = str(gt.get("uid", "") or "")
    uid_exact = bool(gt_uid) and pred_uid == gt_uid
    expected_text = gt.get("expected_price_text")
    text_evaluable = uid_exact and isinstance(expected_text, str) and bool(expected_text)

    return {
        "is_correct": bool(is_correct),
        "unit_ok": bool(unit_ok),
        "total_ok": bool(total_ok),
        "tier_ok": bool(tier_ok),
        "stack_error": bool(stack_error),
        "weapon_prefix_err": bool(weapon_prefix_err),
        "is_p0": bool(is_p0),
        "ratio_err": round(ratio_err, 3),
        "weight_rub": max(1, hi_v),
        "pred_total": pred_total,
        "gt_total": gt_total,
        "uid_evaluable": bool(gt_uid),
        "uid_exact": uid_exact,
        "quantity_exact": pred_stack == gt_stack,
        "gt_is_stacked": gt_stack > 1,
        "same_uid_text_evaluable": text_evaluable,
        "same_uid_text_exact": text_evaluable and pred_ptext == expected_text,
    }


def compute_risk_coverage(
    conf_err_pairs: list[tuple[float, bool]],
    checkpoints: tuple[float, ...] = (0.50, 0.70, 0.80, 0.90, 1.00),
) -> dict[str, Any]:
    """计算按置信度降序截断的风险-覆盖曲线（同分桶按期望错误率均匀插值，严格排列无关）。"""
    n = len(conf_err_pairs)
    if n == 0:
        return {
            "aurc": 0.0,
            "n_tags": 0,
            "risk_at_coverage": {f"{int(c * 100)}%": 0.0 for c in checkpoints},
        }
    buckets: dict[float, list[bool]] = defaultdict(list)
    for conf, is_err in conf_err_pairs:
        buckets[round(float(conf), 6)].append(bool(is_err))
    cum_err = 0.0
    cum_k = 0
    risks: list[float] = []
    for conf_key in sorted(buckets.keys(), reverse=True):
        grp = buckets[conf_key]
        m = len(grp)
        grp_err = sum(1 for e in grp if e)
        rate = grp_err / float(m)
        for j in range(1, m + 1):
            risks.append((cum_err + j * rate) / float(cum_k + j))
        cum_err += float(grp_err)
        cum_k += m
    aurc = sum(risks) / float(n)
    at_cov: dict[str, float] = {}
    for c in checkpoints:
        idx = max(0, min(n - 1, int(math.ceil(n * c)) - 1))
        at_cov[f"{int(c * 100)}%"] = round(risks[idx], 5)
    return {
        "aurc": round(aurc, 5),
        "n_tags": n,
        "risk_at_coverage": at_cov,
    }


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * p
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 2)


def _timing_summary(samples: list[float]) -> dict[str, int | float]:
    return {
        "samples": len(samples),
        "p50_ms": _percentile(samples, 0.50),
        "p90_ms": _percentile(samples, 0.90),
        "p95_ms": _percentile(samples, 0.95),
        "max_ms": max(samples, default=0.0),
    }


def _new_bucket() -> dict[str, Any]:
    return {
        "gt_evaluable": 0,
        "gt_detected": 0,
        "gt_tagged": 0,
        "displayed_tags": 0,
        "price_errors": 0,
        "p0_errors": 0,
        "tier_exact": 0,
        "tier_evaluable": 0,
        "ghost_tags": 0,
        "weight_total": 0.0,
        "weight_err": 0.0,
    }


def _finalize_bucket(b: dict[str, Any]) -> dict[str, Any]:
    disp = int(b["displayed_tags"])
    errs = int(b["price_errors"])
    gt_ev = int(b["gt_evaluable"])
    gt_tag = int(b["gt_tagged"])
    gt_det = int(b["gt_detected"])
    w_tot = float(b["weight_total"])
    w_err = float(b["weight_err"])
    ci_lo, ci_hi = wilson_ci(errs, disp)
    return {
        "gt_evaluable": gt_ev,
        "gt_detected": gt_det,
        "gt_tagged": gt_tag,
        "displayed_tags": disp,
        "price_errors": errs,
        "p0_errors": int(b["p0_errors"]),
        "ghost_tags": int(b["ghost_tags"]),
        "price_error_rate": round(errs / float(disp), 5) if disp > 0 else 0.0,
        "price_error_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "value_weighted_error_rate": round(w_err / w_tot, 5) if w_tot > 0 else 0.0,
        "coverage": round(gt_tag / float(gt_ev), 5) if gt_ev > 0 else 0.0,
        "detection_recall": round(gt_det / float(gt_ev), 5) if gt_ev > 0 else 0.0,
        "tier_evaluable": int(b["tier_evaluable"]),
        "tier_accuracy": round(int(b["tier_exact"]) / float(b["tier_evaluable"]), 5) if b["tier_evaluable"] > 0 else 0.0,
    }


def validate_e2e_report(eval_report: dict[str, Any], expected_cases: set[str]) -> list[str]:
    """正式门禁只接受真实 E2E 执行记录，不能从 skip 输出推导替代。"""
    errors: list[str] = []
    if eval_report.get("run_kind") != "regression":
        errors.append("input run_kind must already be regression")
    if eval_report.get("state_gate_mode") not in ("both", "e2e"):
        errors.append("input must record E2E state_gate_mode")
    if eval_report.get("image_identity_version") != "shape-dtype-pixels-v1":
        errors.append("image identity must include shape and dtype")
    cases = eval_report.get("cases")
    if not isinstance(cases, dict) or set(cases) != expected_cases:
        errors.append("input cases do not match complete ground truth")
        cases = cases if isinstance(cases, dict) else {}
    images = eval_report.get("dataset_image_sha256")
    if (not isinstance(images, dict) or set(images) != expected_cases
            or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in images.values())):
        errors.append("complete image SHA-256 identity is required")
    for name, case in cases.items():
        if not isinstance(case, dict):
            errors.append(f"{name}: invalid E2E case")
            continue
        timing = case.get("e2e_elapsed_ms")
        if (not isinstance(case.get("items_e2e"), list)
                or not isinstance(case.get("e2e_inventory_open"), bool)
                or not isinstance(timing, (int, float)) or isinstance(timing, bool)
                or not math.isfinite(timing) or timing <= 0):
            errors.append(f"{name}: explicit E2E outputs, timing and state are required")
        for count_key, items_key in (("tagged_count", "items"), ("e2e_tagged_count", "items_e2e")):
            if count_key not in case:
                continue
            count = case[count_key]
            items = case.get(items_key)
            if (not isinstance(count, int) or isinstance(count, bool) or count < 0
                    or not isinstance(items, list) or any(not isinstance(item, dict) for item in items)
                    or count != sum(bool(item.get("tagged")) for item in items)):
                errors.append(f"{name}: {count_key} must match displayed {items_key}")
    return errors


def score_report(
    eval_report: dict[str, Any],
    gt_by_case: dict[str, dict[str, Any]],
    *,
    iou_thresh: float = 0.45,
    max_occluded_frac: float = 0.45,
    use_e2e_predictions: bool = False,
) -> dict[str, Any]:
    """对 `eval_all_cases.py` 产出的报告执行全量价格导向评分。"""
    cases_map: dict[str, dict[str, Any]] = eval_report.get("cases") or {}
    overall = _new_bucket()
    by_tier: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_scenario: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_resolution: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_size: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_clipped: dict[str, dict[str, Any]] = defaultdict(_new_bucket)

    ambig_gt_total = 0
    ambig_gt_suppressed = 0
    ambig_gt_correct = 0
    ambig_gt_wrong = 0
    exact_twins = exact_twin_quotes = 0
    stack_errors_total = 0
    accuracy_counts: Counter[str] = Counter()
    weapon_prefix_errors_total = 0
    high_val_ghosts = 0
    partial_box_hits = 0
    ignored_unlabeled_tags = 0

    neg_frames_total = 0
    neg_fp_frames_e2e = 0
    neg_fp_tags_e2e = 0
    neg_fp_frames_skip = 0
    neg_fp_tags_skip = 0

    pos_frames_total = 0
    pos_state_gate_pass_new = 0
    pos_state_gate_pass_act = 0
    pos_e2e_open = 0

    conf_err_pairs: list[tuple[float, bool]] = []
    confusion_counter: Counter[tuple[str, int, str, int]] = Counter()
    error_examples: list[dict[str, Any]] = []
    ghost_examples: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    negative_ms: list[float] = []
    timing_by_resolution: dict[str, list[float]] = defaultdict(list)
    stage_sums: dict[str, float] = defaultdict(float)
    stage_counts: dict[str, int] = defaultdict(int)
    cb_totals: Counter[str] = Counter()

    for case_name, gt in gt_by_case.items():
        pred_case = cases_map.get(case_name)
        if pred_case is None:
            continue

        is_neg = bool(gt.get("is_negative", False))
        sd_new, sd_act = pred_case.get("state_det") or [True, True]

        # 同时追踪 skip_state_gate=True 与端到端 skip_state_gate=False 的输出
        skip_items: list[dict[str, Any]] = list(pred_case.get("items") or [])
        e2e_items: list[dict[str, Any]] = list(pred_case.get("items_e2e") or [])

        active_items = e2e_items if use_e2e_predictions else skip_items

        res = pred_case.get("shape") or gt.get("resolution") or [0, 0]
        res_key = f"{res[0]}x{res[1]}"
        elapsed = pred_case.get("e2e_elapsed_ms" if use_e2e_predictions else "elapsed_ms")
        if (isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool)
                and math.isfinite(elapsed) and elapsed > 0):
            (negative_ms if is_neg else latencies_ms).append(float(elapsed))
            group = "negative" if is_neg else "positive"
            timing_by_resolution[f"{res_key} {group}"].append(float(elapsed))

        if is_neg:
            neg_frames_total += 1
            e2e_tags = [p for p in e2e_items if p.get("tagged")]
            skip_tags = [p for p in skip_items if p.get("tagged")]
            if e2e_tags:
                neg_fp_frames_e2e += 1
                neg_fp_tags_e2e += len(e2e_tags)
            if skip_tags:
                neg_fp_frames_skip += 1
                neg_fp_tags_skip += len(skip_tags)
            continue

        pos_frames_total += 1
        pos_state_gate_pass_new += int(bool(sd_new))
        pos_state_gate_pass_act += int(bool(sd_act))
        pos_e2e_open += int(bool(pred_case.get("e2e_inventory_open", sd_new)))

        for st_k, st_v in (pred_case.get("e2e_stage_ms" if use_e2e_predictions else "stage_ms") or {}).items():
            stage_sums[st_k] += float(st_v)
            stage_counts[st_k] += 1
        for cb_k, cb_v in (pred_case.get("e2e_circuit_breakers" if use_e2e_predictions else "circuit_breakers") or {}).items():
            cb_totals[cb_k] += int(cb_v)

        scenario = str(gt.get("scenario") or pred_case.get("tier") or "unknown")

        all_gt_items: list[dict[str, Any]] = list(gt.get("items") or [])
        vis_gts = [
            g
            for g in all_gt_items
            if float(g.get("occluded_frac", 0.0)) < max_occluded_frac and int(g.get("total_price", 0)) > 0
        ]
        occluded_gts = [g for g in all_gt_items if float(g.get("occluded_frac", 0.0)) >= max_occluded_frac]

        displayed_preds = [p for p in active_items if p.get("tagged")]

        # 1) 检测召回统计（严格 IoU >= 0.45，忠实暴露检测器大件切片问题）
        det_matches, _det_un_p, _det_un_g = greedy_iou_match(active_items, vis_gts, iou_thresh=iou_thresh)
        detected_gt_idxs = {gi for _pi, gi, _iou in det_matches}

        # 2) 显示价签匹配（主匹配 IoU >= 0.45 + 落入未匹配大件内部的局部框归属，单独记录 partial_box_hits）
        tag_matches, unmatched_tag_idxs, unmatched_gt_idxs = greedy_iou_match(
            displayed_preds,
            vis_gts,
            iou_thresh=iou_thresh,
            allow_containment_fallback=True,
        )
        partial_box_hits += sum(1 for _pi, _gi, iou in tag_matches if iou < iou_thresh)
        matched_gt_map = {gi: (pi, iou) for pi, gi, iou in tag_matches}

        for gi, g in enumerate(vis_gts):
            tier_k = str(g.get("tier") or "white")
            sz_k = size_bucket_label(int(g.get("cols", 1)), int(g.get("rows", 1)))
            raw_clip = str(g.get("clipped_edge", "none") or "none").lower()
            clip_k = "clipped" if raw_clip != "none" else "unclipped"
            clip_sub_k = f"clipped_{raw_clip}" if raw_clip in ("top", "bottom") else ""
            is_ambig = bool(g.get("is_ambiguous_twin", False))
            if g.get("is_exact_price_twin", False):
                exact_twins += 1
                exact_twin_quotes += int(gi in matched_gt_map)
            was_det = gi in detected_gt_idxs
            buckets_list = [overall, by_tier[tier_k], by_scenario[scenario],
                            by_resolution[res_key], by_size[sz_k], by_clipped[clip_k]]
            if clip_sub_k:
                buckets_list.append(by_clipped[clip_sub_k])
            buckets = tuple(buckets_list)

            if gi in matched_gt_map:
                pi, iou = matched_gt_map[gi]
                p = displayed_preds[pi]
                ev = _evaluate_tag_price(p, g)
                accuracy_counts["matched_displayed_tags"] += 1
                for dimension, evaluable, correct in (
                    ("uid", ev["uid_evaluable"], ev["uid_exact"]),
                    ("quantity", True, ev["quantity_exact"]),
                    ("stacked_quantity", ev["gt_is_stacked"], ev["quantity_exact"]),
                    ("same_uid_text", ev["same_uid_text_evaluable"], ev["same_uid_text_exact"]),
                ):
                    if evaluable:
                        accuracy_counts[f"{dimension}_evaluable"] += 1
                        accuracy_counts[f"{dimension}_correct"] += int(correct)
                if ev["stack_error"]:
                    stack_errors_total += 1
                for bk in buckets:
                    bk["tier_evaluable"] += 1
                    bk["tier_exact"] += int(ev["tier_ok"])

            if is_ambig:
                ambig_gt_total += 1
                if gi not in matched_gt_map:
                    ambig_gt_suppressed += 1
                    continue
                # 若对真双胞胎贴了标，仍严格检验其所贴价格是否正确！
                if ev["is_correct"]:
                    ambig_gt_correct += 1
                else:
                    ambig_gt_wrong += 1
                for bk in buckets:
                    bk["displayed_tags"] += 1
                    bk["weight_total"] += ev["weight_rub"]
                conf_err_pairs.append((float(p.get("conf", 0.0)), not ev["is_correct"]))
                if not ev["is_correct"]:
                    for bk in buckets:
                        bk["price_errors"] += 1
                        bk["weight_err"] += ev["weight_rub"]
                        if ev["is_p0"]:
                            bk["p0_errors"] += 1
                    if len(error_examples) < 80:
                        error_examples.append(
                            {
                                "case": case_name,
                                "scenario": scenario,
                                "gt_name": g.get("name", ""),
                                "gt_short": str(g.get("short_name") or g.get("name") or ""),
                                "gt_total": ev["gt_total"],
                                "gt_stack": g.get("stack", 1),
                                "gt_dims": f"{g.get('cols', 1)}x{g.get('rows', 1)}",
                                "clipped": raw_clip,
                                "is_ambiguous_twin": True,
                                "pred_name": p.get("name", ""),
                                "pred_short": str(p.get("short_name") or p.get("name") or ""),
                                "pred_total": ev["pred_total"],
                                "pred_stack": p.get("stack", 1),
                                "pred_conf": p.get("conf", 0.0),
                                "pred_via": p.get("via", ""),
                                "pred_ocr": p.get("ocr", ""),
                                "is_p0": ev["is_p0"],
                                "ratio_err": ev["ratio_err"],
                                "iou": round(iou, 3),
                            }
                        )
                continue

            # 非歧义常规 GT：计入主覆盖率与所有分层桶（同时拆分 clipped_top / clipped_bottom）
            for bk in buckets:
                bk["gt_evaluable"] += 1
                if was_det:
                    bk["gt_detected"] += 1

            if gi not in matched_gt_map:
                continue

            if ev["weapon_prefix_err"]:
                weapon_prefix_errors_total += 1

            conf_err_pairs.append((float(p.get("conf", 0.0)), not ev["is_correct"]))
            for bk in buckets:
                bk["gt_tagged"] += 1
                bk["displayed_tags"] += 1
                bk["weight_total"] += ev["weight_rub"]
                if not ev["is_correct"]:
                    bk["price_errors"] += 1
                    bk["weight_err"] += ev["weight_rub"]
                    if ev["is_p0"]:
                        bk["p0_errors"] += 1

            if not ev["is_correct"]:
                gt_sn = str(g.get("short_name") or g.get("name") or "")
                pr_sn = str(p.get("short_name") or p.get("name") or "")
                confusion_counter[(gt_sn, ev["gt_total"], pr_sn, ev["pred_total"])] += 1
                if len(error_examples) < 80:
                    error_examples.append(
                        {
                            "case": case_name,
                            "scenario": scenario,
                            "gt_name": g.get("name", ""),
                            "gt_short": gt_sn,
                            "gt_total": ev["gt_total"],
                            "gt_stack": g.get("stack", 1),
                            "gt_dims": f"{g.get('cols', 1)}x{g.get('rows', 1)}",
                            "clipped": g.get("clipped_edge", "none"),
                            "pred_name": p.get("name", ""),
                            "pred_short": pr_sn,
                            "pred_total": ev["pred_total"],
                            "pred_stack": p.get("stack", 1),
                            "pred_conf": p.get("conf", 0.0),
                            "pred_via": p.get("via", ""),
                            "pred_ocr": p.get("ocr", ""),
                            "is_p0": ev["is_p0"],
                            "ratio_err": ev["ratio_err"],
                            "iou": round(iou, 3),
                        }
                    )

        # 3) 幽灵价签（既不匹配可见 GT 也不匹配遮挡 GT；对于部分交叉标注的真实图，落入 ignore_regions 分歧区的预测记为未标区忽略而非幽灵！）
        ignore_regions: list[list[int]] = list(gt.get("ignore_regions") or [])
        is_partial_gt = bool(gt.get("is_partial_gt", False))
        for pi in unmatched_tag_idxs:
            p = displayed_preds[pi]
            pb = [int(p["x"]), int(p["y"]), int(p["w"]), int(p["h"])]
            hits_occ = any(bbox_iou(pb, og["bbox"]) >= 0.30 for og in occluded_gts)
            if hits_occ:
                continue
            if is_partial_gt and any(
                bbox_iou(pb, ib) >= 0.30 or bbox_containment(pb, ib) >= 0.60 for ib in ignore_regions
            ):
                ignored_unlabeled_tags += 1
                continue
            p_unit = max(0, int(p.get("unit_price", p.get("price", 0)) or 0))
            p_stk = max(1, int(p.get("stack", 1) or 1))
            p_tot = max(0, int(p.get("total_price", p_unit * p_stk) or 0))
            w_rub = max(1, p_tot)
            is_hi_ghost = p_tot >= 50_000
            if is_hi_ghost:
                high_val_ghosts += 1
            if len(ghost_examples) < 80:
                ghost_examples.append(
                    {
                        "case": case_name,
                        "bbox": pb,
                        "dims": f"{p.get('cols', 1)}x{p.get('rows', 1)}",
                        "pred_name": p.get("name", ""),
                        "pred_short": p.get("short_name", ""),
                        "pred_total": p_tot,
                        "pred_conf": p.get("conf", 0.0),
                        "pred_via": p.get("via", ""),
                        "pred_ocr": p.get("ocr", ""),
                        "is_p0": is_hi_ghost,
                    }
                )

            conf_err_pairs.append((float(p.get("conf", 0.0)), True))
            for bk in (overall, by_scenario[scenario], by_resolution[res_key]):
                bk["displayed_tags"] += 1
                bk["ghost_tags"] += 1
                bk["price_errors"] += 1
                bk["weight_total"] += w_rub
                bk["weight_err"] += w_rub
                if is_hi_ghost:
                    bk["p0_errors"] += 1

    # 负样本误报同样计入总 P0 灾难错误（按当前评分模式严格对齐 e2e / skip）
    neg_fp_active = neg_fp_tags_e2e if use_e2e_predictions else neg_fp_tags_skip
    overall_final = _finalize_bucket(overall)
    all_visible = int(overall["gt_evaluable"]) + ambig_gt_total
    all_matched = int(overall["gt_tagged"]) + ambig_gt_correct + ambig_gt_wrong
    total_p0 = int(overall["p0_errors"]) + int(neg_fp_active)

    top_confusions = [
        {
            "gt_short": k[0],
            "gt_price": k[1],
            "pred_short": k[2],
            "pred_price": k[3],
            "count": cnt,
            "economic_impact_rub": cnt * abs(k[1] - k[3]),
        }
        for k, cnt in sorted(
            confusion_counter.items(),
            key=lambda kv: (kv[1] * abs(kv[0][1] - kv[0][3]), kv[1]),
            reverse=True,
        )[:25]
    ]

    mean_stage_ms = {
        k: round(stage_sums[k] / float(max(1, stage_counts[k])), 2)
        for k in sorted(stage_sums.keys())
    }
    recognition_accuracy = {"matched_displayed_tags": accuracy_counts["matched_displayed_tags"]}
    for dimension in ("uid", "quantity", "stacked_quantity", "same_uid_text"):
        evaluable = accuracy_counts[f"{dimension}_evaluable"]
        correct = accuracy_counts[f"{dimension}_correct"]
        recognition_accuracy.update({
            f"{dimension}_evaluable": evaluable,
            f"{dimension}_correct": correct,
            f"{dimension}_errors": evaluable - correct,
            f"{dimension}_accuracy": round(correct / evaluable, 5) if evaluable else 0.0,
        })

    return {
        "eval_mode": "e2e_state_gate" if use_e2e_predictions else "skip_state_gate",
        "run_kind": eval_report.get("run_kind", "unspecified"),
        "reference_commit": eval_report.get("provenance", {}).get("reference_commit"),
        "metric_scope": {
            "primary_price": "positive_frames",
            "recognition_accuracy": "matched_displayed_positive_tags_including_ambiguous",
            "same_uid_text": "exact_text_with_nonempty_expected_text_and_exact_uid",
            "tier_accuracy": "matched_displayed_positive_tags_including_ambiguous",
            "negative_false_positives": "reported_separately_and_included_in_p0_gate",
        },
        "recognition_accuracy": recognition_accuracy,
        "dataset": {
            "source_validation_errors": validate_e2e_report(eval_report, set(gt_by_case)) if use_e2e_predictions else ["skip-only scoring is not E2E evidence"],
            "case_ids": sorted(cases_map),
            "expected_case_ids": sorted(gt_by_case),
            "positive_case_ids": sorted(name for name in cases_map if name in gt_by_case and not gt_by_case[name].get("is_negative")),
            "negative_case_ids": sorted(name for name in cases_map if name in gt_by_case and gt_by_case[name].get("is_negative")),
            "missing_cases": sorted(set(gt_by_case) - set(cases_map)),
            "extra_cases": sorted(set(cases_map) - set(gt_by_case)),
            "image_sha256": eval_report.get("dataset_image_sha256", {}),
            "image_identity_version": eval_report.get("image_identity_version", ""),
            "gt_sha256": hashlib.sha256(json.dumps(gt_by_case, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
        },
        "positive_frames": pos_frames_total,
        "state_gate_positive_recall": {
            "e2e_open": round(pos_e2e_open / float(max(1, pos_frames_total)), 5),
            "cold_start_raw": round(pos_state_gate_pass_new / float(max(1, pos_frames_total)), 5),
            "active_raw": round(pos_state_gate_pass_act / float(max(1, pos_frames_total)), 5),
        },
        "primary": {
            "displayed_price_error_rate": overall_final["price_error_rate"],
            "displayed_price_error_ci95": overall_final["price_error_ci95"],
            "value_weighted_error_rate": overall_final["value_weighted_error_rate"],
            "p0_error_count": total_p0,
            "p0_breakdown": {
                "catastrophic_5x_100k": int(overall["p0_errors"]) - high_val_ghosts,
                "high_value_ghost_50k": high_val_ghosts,
                "negative_frame_fp_tags_e2e": neg_fp_tags_e2e,
                "negative_frame_fp_tags_active_mode": neg_fp_active,
            },
            "coverage": overall_final["coverage"],
            "detection_recall": overall_final["detection_recall"],
            "tier_accuracy": overall_final["tier_accuracy"],
            "ghost_tags": overall_final["ghost_tags"],
            "displayed_tags": overall_final["displayed_tags"],
            "gt_evaluable": overall_final["gt_evaluable"],
            "price_errors": overall_final["price_errors"],
            "stack_errors": stack_errors_total,
            "weapon_floor_prefix_errors": weapon_prefix_errors_total,
            "partial_box_hits": partial_box_hits,
            "ignored_unlabeled_tags": ignored_unlabeled_tags,
        },
        "ambiguous_twins": {
            "total": ambig_gt_total,
            "suppressed_cleanly": ambig_gt_suppressed,
            "tagged_correctly": ambig_gt_correct,
            "tagged_wrongly": ambig_gt_wrong,
        },
        "all_visible": {
            "total": all_visible,
            "tagged": all_matched,
            "coverage": round(all_matched / all_visible, 5) if all_visible else 0.0,
            "exact_price_twins": exact_twins,
            "exact_price_twins_tagged": exact_twin_quotes,
        },
        "negative_frames": {
            "total": neg_frames_total,
            "fp_frames_e2e": neg_fp_frames_e2e,
            "fp_tags_e2e": neg_fp_tags_e2e,
            "fp_frames_skip_gate": neg_fp_frames_skip,
            "fp_tags_skip_gate": neg_fp_tags_skip,
        },
        "risk_coverage": compute_risk_coverage(conf_err_pairs),
        "by_tier": {k: _finalize_bucket(by_tier[k]) for k in ("red", "purple", "blue", "white") if k in by_tier},
        "by_scenario": {k: _finalize_bucket(v) for k, v in sorted(by_scenario.items())},
        "by_resolution": {k: _finalize_bucket(v) for k, v in sorted(by_resolution.items())},
        "by_size": {k: _finalize_bucket(v) for k, v in sorted(by_size.items())},
        "by_clipped": {k: _finalize_bucket(v) for k, v in sorted(by_clipped.items())},
        "latency": {
            **_timing_summary(latencies_ms),
            "negative": _timing_summary(negative_ms),
            "by_resolution": {k: _timing_summary(v) for k, v in sorted(timing_by_resolution.items())},
            "mean_stage_ms": mean_stage_ms,
            "circuit_breakers_total": dict(cb_totals),
        },
        "top_confusions": top_confusions,
        "ghost_examples": sorted(
            ghost_examples,
            key=lambda g: (int(g["is_p0"]), int(g["pred_total"])),
            reverse=True,
        )[:40],
        "error_examples": sorted(
            error_examples,
            key=lambda e: (int(e["is_p0"]), abs(int(e["pred_total"]) - int(e["gt_total"]))),
            reverse=True,
        )[:40],
    }


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_err_delta: float = 0.005,
    max_vw_delta: float = 0.010,
    max_cov_drop: float = 0.010,
    max_stack_err_delta: int = 2,
    sla_max_ms: float = 3000.0,
    allow_dataset_mismatch: bool = False,
) -> dict[str, Any]:
    """自动化零退化 CI 门禁：对比候选版本与基线报告（强制校验数据集与评分模式一致性）。"""
    bp = baseline["primary"]
    cp = candidate["primary"]
    reasons: list[str] = []

    if candidate.get("reference_commit"):
        reasons.append("A reference recording cannot be used as a release candidate")
    if candidate.get("all_visible", {}).get("exact_price_twins_tagged", 0):
        reasons.append("Candidate quoted visually identical keys with conflicting prices")
    for label, report in (("Baseline", baseline), ("Candidate", candidate)):
        if report.get("run_kind") == "local_trial":
            reasons.append(f"{label} is a local trial, not regression evidence")
        dataset = report.get("dataset")
        if not isinstance(dataset, dict) or not dataset.get("gt_sha256") or "case_ids" not in dataset:
            reasons.append(f"{label} dataset identity missing; regenerate the score report")
        elif dataset.get("missing_cases") or dataset.get("extra_cases"):
            reasons.append(f"{label} dataset incomplete: missing={dataset.get('missing_cases', [])}, extra={dataset.get('extra_cases', [])}")
        elif "source_validation_errors" not in dataset or dataset["source_validation_errors"]:
            reasons.append(f"{label} has invalid E2E source evidence: {dataset.get('source_validation_errors', ['missing validation'])}")
        elif set(dataset.get("image_sha256") or {}) != set(dataset.get("expected_case_ids") or []):
            reasons.append(f"{label} image identity missing or incomplete; regenerate the evaluation report")
    if int(cp.get("gt_evaluable", 0)) <= 0:
        reasons.append("Candidate has no evaluable positive ground truth")
    if not (0.0 < cp["coverage"] <= 1.0):
        reasons.append("Candidate must cover at least one evaluable positive item")
    if int(candidate["negative_frames"].get("total", 0)) <= 0:
        reasons.append("Candidate has no negative frames")
    if candidate.get("eval_mode") != "e2e_state_gate":
        reasons.append("Regression requires E2E state-gated predictions")

    if not allow_dataset_mismatch:
        if baseline.get("eval_mode") != candidate.get("eval_mode"):
            reasons.append(
                f"Eval mode mismatch: baseline={baseline.get('eval_mode')} vs candidate={candidate.get('eval_mode')}"
            )
        if int(baseline.get("positive_frames", 0)) != int(candidate.get("positive_frames", 0)):
            reasons.append(
                f"Positive frame count mismatch: baseline={baseline.get('positive_frames')} vs candidate={candidate.get('positive_frames')}"
            )
        if baseline.get("negative_frames", {}).get("total") != candidate.get("negative_frames", {}).get("total"):
            reasons.append(f"Negative frame count mismatch: baseline={baseline.get('negative_frames', {}).get('total')} vs candidate={candidate.get('negative_frames', {}).get('total')}")
        bd = baseline.get("dataset") if isinstance(baseline.get("dataset"), dict) else {}
        cd = candidate.get("dataset") if isinstance(candidate.get("dataset"), dict) else {}
        for field in ("case_ids", "expected_case_ids", "positive_case_ids", "negative_case_ids", "gt_sha256", "image_sha256", "image_identity_version"):
            if bd.get(field) != cd.get(field):
                reasons.append(f"Dataset {field} mismatch")
        if int(bp.get("gt_evaluable", 0)) != int(cp.get("gt_evaluable", 0)):
            reasons.append(
                f"GT evaluable count mismatch: baseline={bp.get('gt_evaluable')} vs candidate={cp.get('gt_evaluable')}"
            )
        for field in ("total", "exact_price_twins"):
            if baseline.get("all_visible", {}).get(field) != candidate.get("all_visible", {}).get(field):
                reasons.append(f"All-visible {field} mismatch")

    if cp["p0_error_count"] > max(0, int(bp["p0_error_count"])):
        reasons.append(f"P0 errors regressed: {bp['p0_error_count']} -> {cp['p0_error_count']}")
    elif cp["p0_error_count"] != 0:
        reasons.append(f"Candidate P0 errors must be zero: {cp['p0_error_count']}")
    if cp.get("ghost_tags") != 0:
        reasons.append(f"Candidate ghost tags must be zero: {cp.get('ghost_tags')}")
    if candidate["negative_frames"]["fp_tags_e2e"] != 0:
        reasons.append(f"Negative frame E2E FP > 0: {candidate['negative_frames']['fp_tags_e2e']}")
    if cp["displayed_price_error_rate"] > bp["displayed_price_error_rate"] + max_err_delta:
        reasons.append(
            f"Displayed price error rate regressed: "
            f"{bp['displayed_price_error_rate']:.4f} -> {cp['displayed_price_error_rate']:.4f}"
        )
    if cp["value_weighted_error_rate"] > bp["value_weighted_error_rate"] + max_vw_delta:
        reasons.append(
            f"Value-weighted error rate regressed: "
            f"{bp['value_weighted_error_rate']:.4f} -> {cp['value_weighted_error_rate']:.4f}"
        )
    if cp["coverage"] < bp["coverage"] - max_cov_drop:
        reasons.append(f"Coverage dropped: {bp['coverage']:.4f} -> {cp['coverage']:.4f}")
    if int(cp.get("stack_errors", 0)) > int(bp.get("stack_errors", 0)) + max_stack_err_delta:
        reasons.append(
            f"Stack errors regressed: {bp.get('stack_errors', 0)} -> {cp.get('stack_errors', 0)}"
        )
    lat = candidate["latency"]
    for group, stats, frames in (
        ("positive", lat, candidate.get("positive_frames", 0)),
        ("negative", lat.get("negative", {}), candidate["negative_frames"].get("total", 0)),
    ):
        if stats.get("samples") != frames:
            reasons.append(f"Incomplete {group} timing evidence")
        maximum = float(stats.get("max_ms", 0))
        if not 0 < maximum < sla_max_ms:
            reasons.append(f"Expected {group} latency below {sla_max_ms:.0f}ms, got {maximum:.1f}ms")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "deltas": {
            "price_error_rate": round(cp["displayed_price_error_rate"] - bp["displayed_price_error_rate"], 5),
            "value_weighted_error_rate": round(cp["value_weighted_error_rate"] - bp["value_weighted_error_rate"], 5),
            "coverage": round(cp["coverage"] - bp["coverage"], 5),
            "p0_errors": int(cp["p0_error_count"]) - int(bp["p0_error_count"]),
            "stack_errors": int(cp.get("stack_errors", 0)) - int(bp.get("stack_errors", 0)),
            "p50_ms": round(float(candidate["latency"]["p50_ms"]) - float(baseline["latency"]["p50_ms"]), 2),
            "max_ms": round(float(candidate["latency"]["max_ms"]) - float(baseline["latency"]["max_ms"]), 2),
        },
    }


def load_gt_map(manifest_path: Path | None = None, gt_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """从 manifest.json（含 gt_path）或 gt_dir 目录加载全部 GT JSON。"""
    gt_by_case: dict[str, dict[str, Any]] = {}
    if manifest_path is not None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest:
            gp = entry.get("gt_path")
            gt_path = Path(gp) if gp else None
            if gt_path is not None and not gt_path.is_absolute():
                gt_path = manifest_path.parent / gt_path
            if gt_path is not None and gt_path.exists():
                obj = json.loads(gt_path.read_text(encoding="utf-8"))
                gt_by_case[entry["name"]] = obj
    if gt_dir is not None and gt_dir.exists():
        for fp in sorted(gt_dir.glob("*.json")):
            obj = json.loads(fp.read_text(encoding="utf-8"))
            cname = obj.get("case_name") or f"{fp.stem}.png"
            gt_by_case.setdefault(cname, obj)
    return gt_by_case


def format_scorecard(score: dict[str, Any]) -> str:
    """将评分结果格式化为紧凑易读的终端/日志摘要。"""
    p = score["primary"]
    neg = score["negative_frames"]
    rc = score["risk_coverage"]
    lat = score["latency"]
    ci = p["displayed_price_error_ci95"]
    lines = [
        f"=== AUTO-GT PRICE SCORECARD ({score['eval_mode']}) ===",
        (
            f"  Displayed Price Error (positive frames): {p['displayed_price_error_rate'] * 100:.2f}% "
            f"(95% CI [{ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%], {p['price_errors']}/{p['displayed_tags']})"
        ),
        (
            f"  Value-Weighted Error  : {p['value_weighted_error_rate'] * 100:.2f}% | "
            f"P0 Errors: {p['p0_error_count']} {p['p0_breakdown']}"
        ),
        (
            f"  Coverage / Det Recall : {p['coverage'] * 100:.2f}% / {p['detection_recall'] * 100:.2f}% "
            f"(GT={p['gt_evaluable']}, Ghosts={p['ghost_tags']}, PartialBox={p.get('partial_box_hits', 0)}, StackErr={p['stack_errors']})"
        ),
        (
            f"  Tier Accuracy / AURC  : {p['tier_accuracy'] * 100:.2f}% / AURC={rc['aurc']:.4f} "
            f"Risk@cov={rc['risk_at_coverage']}"
        ),
        (
            f"  State Gate / Neg FP   : PosRecall(e2e/raw_cold)="
            f"{score['state_gate_positive_recall']['e2e_open'] * 100:.1f}%/"
            f"{score['state_gate_positive_recall']['cold_start_raw'] * 100:.1f}% | "
            f"NegFP(e2e/skip)={neg['fp_tags_e2e']}/{neg['fp_tags_skip_gate']} across {neg['total']} neg frames"
        ),
        (
            f"  Positive latency (ms) : P50={lat['p50_ms']:.1f} P90={lat['p90_ms']:.1f} P95={lat['p95_ms']:.1f} Max={lat['max_ms']:.1f} | "
            f"Stages={lat['mean_stage_ms']}"
        ),
    ]
    if visible := score.get("all_visible"):
        lines.append(
            f"  All visible (incl. twins): {visible['tagged']}/{visible['total']} "
            f"({visible['coverage'] * 100:.2f}%) | Quotes on identical, price-conflicting keys: "
            f"{visible['exact_price_twins_tagged']}/{visible['exact_price_twins']}"
        )
    accuracy = score.get("recognition_accuracy")
    if accuracy is not None:
        lines.extend([
            f"  Matched exact UID / quantity: {accuracy['uid_correct']}/{accuracy['uid_evaluable']} / "
            f"{accuracy['quantity_correct']}/{accuracy['quantity_evaluable']}",
            f"  True-stack quantity / same-UID exact text: "
            f"{accuracy['stacked_quantity_correct']}/{accuracy['stacked_quantity_evaluable']} / "
            f"{accuracy['same_uid_text_correct']}/{accuracy['same_uid_text_evaluable']}",
        ])
    for group, timing in lat["by_resolution"].items():
        lines.append(
            f"  {group:<24} n={timing['samples']} P50={timing['p50_ms']:.1f} "
            f"P95={timing['p95_ms']:.1f} Max={timing['max_ms']:.1f} ms"
        )
    lines.append("  --- By Tier ---")
    for tk, tv in score["by_tier"].items():
        lines.append(
            f"    {tk:<7} gt={tv['gt_evaluable']:<4} cov={tv['coverage'] * 100:5.1f}% "
            f"err={tv['price_error_rate'] * 100:5.2f}% ({tv['price_errors']}/{tv['displayed_tags']}) "
            f"p0={tv['p0_errors']} tier_ok={tv['tier_accuracy'] * 100:5.1f}%"
        )
    lines.append("  --- By Scenario ---")
    for sk, sv in score["by_scenario"].items():
        lines.append(
            f"    {sk:<24} gt={sv['gt_evaluable']:<4} det={sv['detection_recall'] * 100:5.1f}% "
            f"cov={sv['coverage'] * 100:5.1f}% err={sv['price_error_rate'] * 100:5.2f}% "
            f"vw_err={sv['value_weighted_error_rate'] * 100:5.2f}% p0={sv['p0_errors']} ghost={sv['ghost_tags']}"
        )
    if score["top_confusions"]:
        lines.append("  --- Top Confusions (by economic impact) ---")
        for cf in score["top_confusions"][:8]:
            lines.append(
                f"    GT '{cf['gt_short']}' ({cf['gt_price']:,}) -> PRED '{cf['pred_short']}' "
                f"({cf['pred_price']:,}) x{cf['count']}"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 4B-0 价格导向自动化评分器与回归门禁")
    parser.add_argument("--report", type=Path, required=True, help="eval_all_cases.py 输出的 all_cases_report.json")
    parser.add_argument("--manifest", type=Path, default=None, help="含 gt_path 的 manifest.json")
    parser.add_argument("--gt-dir", type=Path, default=None, help="gt/*.json 目录")
    parser.add_argument("--out", type=Path, default=None, help="输出评分 JSON 路径")
    parser.add_argument("--e2e", action="store_true", help="使用端到端 skip_state_gate=False 预测结果评分")
    parser.add_argument("--baseline", type=Path, default=None, help="发布回归所需的基线评分 JSON")
    parser.add_argument("--local-run", action="store_true", help="仅本地试跑，不作为回归门禁通过证据")
    args = parser.parse_args()

    if args.baseline is not None and not args.baseline.is_file():
        print(f"ERROR: baseline not found: {args.baseline}", file=sys.stderr)
        return 2
    if args.baseline is None and not args.local_run:
        print("ERROR: --baseline is required for regression; use --local-run for a local trial", file=sys.stderr)
        return 2

    eval_report = json.loads(args.report.read_text(encoding="utf-8"))
    gt_by_case = load_gt_map(manifest_path=args.manifest, gt_dir=args.gt_dir)
    if not gt_by_case:
        print("ERROR: no GT files found via --manifest or --gt-dir", file=sys.stderr)
        return 1

    if not args.local_run:
        errors = validate_e2e_report(eval_report, set(gt_by_case))
        if not args.e2e:
            errors.append("formal regression requires --e2e")
        if errors:
            print("ERROR: invalid regression input: " + "; ".join(errors), file=sys.stderr)
            return 2

    score = score_report(eval_report, gt_by_case, use_e2e_predictions=args.e2e)
    if args.local_run:
        score["run_kind"] = "local_trial"
    print(format_scorecard(score))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(score, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.baseline is not None:
        base_score = json.loads(args.baseline.read_text(encoding="utf-8"))
        gate = compare_reports(base_score, score)
        print("\n=== CI REGRESSION GATE ===")
        print(json.dumps(gate, ensure_ascii=False, indent=2))
        if not gate["passed"]:
            return 2
    elif args.local_run:
        print("LOCAL TRIAL ONLY: no regression baseline compared")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
