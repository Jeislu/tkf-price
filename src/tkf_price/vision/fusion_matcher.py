"""Step 4B-4 校准融合打分层与价格感知拒识（纯 NumPy，零 PyTorch/sklearn 依赖）。

核心职责：
1. 候选特征提取与无价格偏置的多模态排序打分（融合 ZNCC、DINOv2、详细色度/梯度、前景绝对 Lab/V_p90、
   对齐 CIE Lab 像素残差、格底色软特征、闭集精确 CTC 对数似然、文本匹配度与口径数字一致性）；
2. 纯 NumPy L2 正则化逻辑回归概率校准器（严格输出 `(0.005, 0.995]` 校准准确率概率，杜绝置信度越界 > 1.0），
   并完全尊崇 `config.default.yaml` 中的 `fused_confidence` 与 `low_confidence_floor` 配置阈值；
3. 价格感知拒识（Price-Aware Rejection）：
   - 当高置信合理候选集合 `S` 的价格全部落在 `±10%` 以内且属于同一价值档位时，直接安全放行展示；
   - 反之当合理竞争候选存在显著价差或跨档位且视觉/Lab/CTC 无法拉开差距时，双向对称抑制（同时杜绝高估与低估 P0）。
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from tkf_price.config import TierConfig, VisionConfig
from tkf_price.data.icon_index import VisualCandidate
from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.data.pricing import classify_tier
from tkf_price.models import GridCellBox, ItemRecord
from tkf_price.vision.ctc_scorer import CtcScoreResult
from tkf_price.vision.lab_reranker import LabResidualScore
from tkf_price.vision.precision_guards import (
    build_clone_filter_sets,
    fails_hard_candidate_guard,
    is_dead_clone_candidate,
)

_NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")

# 校准逻辑回归输入特征顺序（与 scripts/fit_fusion_calibrator.py 严格一致）
CALIBRATION_FEATURE_NAMES: tuple[str, ...] = (
    "vis_base",
    "vis_margin",
    "tie_vis",
    "rank_margin",
    "text_norm",
    "ocr_conf",
    "is_exact_short",
    "is_unique_exact",
    "lab_margin",
    "ctc_margin_norm",
    "bg_rel",
    "log_price_risk",
)


@dataclass(frozen=True)
class CalibratedFusionWeights:
    """纯 NumPy 逻辑回归校准权重（在自动真值 Dev 集上通过组交叉验证拟合）。"""

    intercept: float
    weights: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    temperature: float = 1.0

    def predict_proba(self, feature_vec: tuple[float, ...]) -> float:
        """计算 Top-1 候选的价格准确率校准概率，严格落在 (0.005, 0.995]。"""
        z = self.intercept
        for val, w, mu, sd in zip(
            feature_vec, self.weights, self.means, self.stds, strict=True
        ):
            norm_v = max(-2.5, min(2.5, (val - mu) / (sd if sd > 1e-6 else 1.0)))
            z += w * norm_v
        temp = self.temperature if self.temperature > 1e-6 else 1.0
        z_scaled = max(-18.0, min(18.0, z / temp))
        prob = 1.0 / (1.0 + math.exp(-z_scaled))
        return round(float(min(0.995, max(0.005, prob))), 4)


# 在独立零泄露 dev_calib 集上经嵌套 5 折分组交叉验证（纯 NumPy 贝叶斯 MAP 盒约束逻辑回归 + 温度缩放，严格样本外）拟合的校准参数：
# Nested OOF: Log-Loss 0.0548->0.0509, Brier 0.00717->0.00636, ECE 0.0399->0.0382, @0.62 err 0.38%->0.19% (-50%!)
# Probes: clean_exact=0.9911, zero_margin_tie=0.8356 (<Wave1 0.86), weak_non_exact=0.3677 (<0.62)
DEFAULT_CALIBRATED_WEIGHTS = CalibratedFusionWeights(
    intercept=5.52302,
    weights=(
        1.09567,  # vis_base
        0.61249,  # vis_margin
        0.47817,  # tie_vis
        0.2508,   # rank_margin
        0.13924,  # text_norm
        0.05744,  # ocr_conf
        0.70289,  # is_exact_short
        0.21394,  # is_unique_exact
        0.14529,  # lab_margin
        0.19199,  # ctc_margin_norm
        0.1085,   # bg_rel
        -0.1,     # log_price_risk（单调负权约束 <= -0.10，杜绝高价偏置）
    ),
    means=(
        0.89879,  # vis_base
        0.09735,  # vis_margin
        0.77382,  # tie_vis
        0.10122,  # rank_margin
        0.93336,  # text_norm
        0.93915,  # ocr_conf
        0.87363,  # is_exact_short
        0.47529,  # is_unique_exact
        0.0311,   # lab_margin
        0.82565,  # ctc_margin_norm
        0.00178,  # bg_rel
        0.65078,  # log_price_risk
    ),
    stds=(
        0.15,     # vis_base
        0.14,     # vis_margin
        0.14,     # tie_vis
        0.1,      # rank_margin
        0.12,     # text_norm
        0.12,     # ocr_conf
        0.35,     # is_exact_short
        0.49939,  # is_unique_exact
        0.08,     # lab_margin
        0.38178,  # ctc_margin_norm
        0.015,    # bg_rel
        0.76421,  # log_price_risk
    ),
    temperature=1.6,
)


@dataclass(frozen=True)
class CandidateFeatures:
    """单个候选物品的结构化多模态特征向量（无价格排序偏置）。"""

    vis_base: float
    det_comb: float
    det_color: float
    det_grad: float
    abs_color: float
    lab_sim: float
    lab_rel: float
    bg_rel: float
    text_norm: float
    eff_text_score: float
    is_exact_short: bool
    is_exact_single_cjk: bool
    is_strong_prefix: bool
    is_cjk_typo: bool
    ctc_logp_rel: float
    dim_exact: float
    var_bonus: float
    num_penalty: float
    tie_vis: float


@dataclass(frozen=True)
class ScoredCandidate:
    """完成硬护栏筛选与无价格偏置打分后的候选条目。"""

    item: ItemRecord
    rank_score: float
    raw_rank_score: float
    features: CandidateFeatures
    v_score: float


@dataclass(frozen=True)
class FusionDecision:
    """融合层的最终结构化判决结果。"""

    item: ItemRecord | None
    confidence: float
    is_low_confidence: bool
    matched_via: str
    price_consistent_safe: bool = False
    decision_features: tuple[float, ...] = ()
    top1_rank_score: float = 0.0
    runner_up_rank_score: float = 0.0
    variant_uncertain: bool = False


def _is_same_item_variant(a: ItemRecord, b: ItemRecord) -> bool:
    """判断两个候选是否本质为同一物品的克隆体或默认预设对。"""
    if a.uid == b.uid:
        return True
    if a.name == b.name and ("noFlea" in a.tags or "noFlea" in b.tags):
        return True
    a_base = a.short_name.replace(" 默认", "").replace(" Default", "").strip()
    b_base = b.short_name.replace(" 默认", "").replace(" Default", "").strip()
    if a.name == b.name:
        return True
    if a_base and a_base == b_base and ("默认" in a.short_name or "默认" in b.short_name):
        return True
    return False


class FusionMatcher:
    """校准多模态融合打分器与价格感知拒识决策引擎。"""

    def __init__(
        self,
        *,
        db: PriceDatabase,
        vision_cfg: VisionConfig,
        tier_cfg: TierConfig,
        weights: CalibratedFusionWeights = DEFAULT_CALIBRATED_WEIGHTS,
        feature_observer: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.db = db
        self.vision_cfg = vision_cfg
        self.tier_cfg = tier_cfg
        self.weights = weights
        self.feature_observer = feature_observer

    def score_candidates(
        self,
        *,
        cell: GridCellBox,
        matches: list[tuple[ItemRecord, float]],
        visual_cands: list[VisualCandidate],
        visual_score_map: dict[str, float],
        det_vis_map: dict[str, tuple[float, float, float]],
        abs_col_map: dict[str, float],
        bg_bonus_map: dict[str, float],
        ctc_bonus_map: dict[str, float],
        lab_res_map: dict[str, LabResidualScore],
        lab_bonus_map: dict[str, float],
        promoted_prefix_uids: set[str],
        ctc_boosted_uids: set[str],
        clean_ocr: str,
        raw_stripped: str,
        norm_ocr_raw: str,
        ocr_conf: float,
        has_cjk: bool,
        observed_ammo_stack: int,
        global_exact_major: list[ItemRecord],
        exact_tie_count: int,
        has_exact_in_matches: bool,
    ) -> list[ScoredCandidate]:
        """执行硬安全护栏过滤并对存活候选计算无价格偏置的多模态排序分。"""
        area_cells = cell.cols * cell.rows
        distinctive_text = (has_cjk and len(norm_ocr_raw) >= 2) or (len(norm_ocr_raw) >= 3)
        ocr_nums = set(_NUM_TOKEN_RE.findall(raw_stripped))
        ocr_low_full = raw_stripped.lower()
        (
            tradable_names,
            tagged_canonical_names,
            tradable_en_shorts,
            valued_ammo_box_names,
        ) = build_clone_filter_sets(matches)

        is_generic_category_tie = (
            exact_tie_count == 0
            and area_cells == 1
            and has_cjk
            and len(matches) >= 2
            and abs(matches[0][1] - matches[1][1]) < 1.0
            and any(visual_score_map.get(it.uid, 0.0) >= 0.55 for it, _ in matches[:6])
        )

        scored: list[ScoredCandidate] = []
        for item, text_score in matches:
            if is_dead_clone_candidate(
                item,
                tradable_names=tradable_names,
                tagged_canonical_names=tagged_canonical_names,
                tradable_en_shorts=tradable_en_shorts,
                valued_ammo_box_names=valued_ammo_box_names,
            ):
                continue

            v_score = float(visual_score_map.get(item.uid, 0.0))
            det_comb, det_c, det_g = det_vis_map.get(item.uid, (v_score, 0.5, max(0.0, v_score)))
            abs_c = float(abs_col_map.get(item.uid, 0.5))
            is_promoted_prefix = item.uid in promoted_prefix_uids

            if fails_hard_candidate_guard(
                item=item,
                text_score=text_score,
                area_cells=area_cells,
                norm_ocr_raw=norm_ocr_raw,
                has_cjk=has_cjk,
                observed_ammo_stack=observed_ammo_stack,
                global_exact_major=global_exact_major,
                v_score=v_score,
                det_comb=det_comb,
                abs_c=abs_c,
                has_abs_c=(item.uid in abs_col_map),
                has_exact_in_matches=has_exact_in_matches,
                is_promoted_prefix=is_promoted_prefix,
                visual_cands=visual_cands,
            ):
                continue

            eff_text_score = 99.5 if is_promoted_prefix else float(text_score)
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
            if (
                exact_short
                and v_score < 0.38
                and "barter" in item.tags
                and item.width * item.height >= 2
            ):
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
                and normalize_text(item.short_name) == norm_ocr_raw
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

            unique_high_distinctive = (
                exact_tie_count == 1
                and ocr_conf >= 0.88
                and (
                    (has_cjk and len(norm_ocr_raw) >= 3)
                    or ((not has_cjk) and len(norm_ocr_raw) >= 5)
                )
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

            item_nums = set(_NUM_TOKEN_RE.findall(f"{item.short_name} {item.name}"))
            num_penalty = 0.0
            if (
                ocr_nums
                and item_nums
                and (
                    "ammo" in item.tags
                    or "keys" in item.tags
                    or "枪管" in item.name
                    or "barrel" in item.en_name.lower()
                )
                and not exact_short
            ):
                core_ocr_n = {x for x in ocr_nums if x not in ("12", "70", "1", "2")}
                core_it_n = {x for x in item_nums if x not in ("12", "70", "1", "2")}
                if core_ocr_n and core_it_n and core_ocr_n.isdisjoint(core_it_n):
                    num_penalty = 0.16

            var_bonus = 0.0
            nm_low = item.name.lower()
            if ("数字" in ocr_low_full or "数码" in ocr_low_full) and (
                "数码" in nm_low or "数字" in nm_low
            ):
                var_bonus += 0.14
            if ("数字" in ocr_low_full or "数码" in ocr_low_full) and (
                "数码" not in nm_low and "数字" not in nm_low
            ):
                var_bonus -= 0.08

            bg_soft_bonus = float(bg_bonus_map.get(item.uid, 0.0))
            ctc_soft_bonus = float(ctc_bonus_map.get(item.uid, 0.0))
            lab_soft_bonus = float(lab_bonus_map.get(item.uid, 0.0)) if exact_tie_count >= 2 else 0.0
            lab_entry = lab_res_map.get(item.uid)
            lab_sim = float(lab_entry.similarity) if lab_entry is not None else 0.5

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
                    + 0.38 * lab_sim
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
                    raw_rank = 0.52 + 0.44 * max(0.0, tie_vis) + 0.04 * t_norm
                    rank_sc = min(0.99, max(0.76, raw_rank))
                else:
                    raw_rank = 0.78 + 0.18 * max(0.0, v_score) + 0.04 * t_norm
                    rank_sc = min(0.99, raw_rank)
            elif exact_single_cjk:
                raw_rank = 0.40 * v_score + 0.60 * t_norm
                rank_sc = min(0.92, max(0.75, raw_rank))
            elif strong_prefix:
                raw_rank = 0.36 * max(0.0, tie_vis) + 0.64 * t_norm
                rank_sc = min(0.95, max(0.72, raw_rank))
            elif cjk_typo_verified:
                raw_rank = 0.50 * v_score + 0.50 * t_norm
                rank_sc = min(0.90, max(0.72, raw_rank))
            elif (
                eff_text_score >= 92.0
                and v_score >= 0.45
                and not (is_numbered_key and ocr_conf < 0.68)
            ):
                raw_rank = 0.35 * v_score + 0.65 * t_norm
                rank_sc = max(0.86, raw_rank)
            else:
                raw_rank = 0.48 * v_score + 0.52 * t_norm
                rank_sc = raw_rank

            rank_sc = rank_sc + var_bonus + bg_soft_bonus + ctc_soft_bonus + lab_soft_bonus - num_penalty
            raw_rank = raw_rank + var_bonus + bg_soft_bonus + ctc_soft_bonus + lab_soft_bonus - num_penalty
            if item.best_price == 0 and "noFlea" in item.tags and "安全箱" not in item.name:
                rank_sc -= 0.35
                raw_rank -= 0.35

            dim_exact = (
                1.0
                if (item.width, item.height) in {(cell.cols, cell.rows), (cell.rows, cell.cols)}
                else 0.0
            )
            feats = CandidateFeatures(
                vis_base=float(vis_base),
                det_comb=float(det_comb),
                det_color=float(det_c),
                det_grad=float(max(0.0, det_g)),
                abs_color=float(abs_c),
                lab_sim=float(lab_sim),
                lab_rel=float(lab_soft_bonus),
                bg_rel=float(bg_soft_bonus),
                text_norm=float(t_norm),
                eff_text_score=float(eff_text_score),
                is_exact_short=bool(exact_short),
                is_exact_single_cjk=bool(exact_single_cjk),
                is_strong_prefix=bool(strong_prefix),
                is_cjk_typo=bool(cjk_typo_verified),
                ctc_logp_rel=float(ctc_soft_bonus),
                dim_exact=float(dim_exact),
                var_bonus=float(var_bonus),
                num_penalty=float(num_penalty),
                tie_vis=float(tie_vis),
            )
            scored.append(
                ScoredCandidate(
                    item=item,
                    rank_score=float(min(0.995, rank_sc)),
                    raw_rank_score=float(raw_rank),
                    features=feats,
                    v_score=float(v_score),
                )
            )

        # 严格无价格偏置排序：按 (rank_score, raw_rank_score, tie_vis, 非0₽优先, 非noFlea优先) 排序
        scored.sort(
            key=lambda sc: (
                round(sc.rank_score, 3),
                round(sc.raw_rank_score, 4),
                round(sc.features.tie_vis, 4),
                1 if sc.item.best_price > 0 else 0,
                0 if "noFlea" in sc.item.tags else 1,
            ),
            reverse=True,
        )
        return scored

    def is_price_consistent_set(self, items: list[ItemRecord]) -> bool:
        """价格感知放行判据：合理候选集合全部落在 ±10% 以内且属于同一价值档位。"""
        prices = [it.best_price for it in items if it.best_price > 0]
        if len(prices) < 2:
            return False
        p_lo = min(prices)
        p_hi = max(prices)
        if p_hi / float(max(1, p_lo)) > 1.10:
            return False
        tiers = {classify_tier(p, self.tier_cfg) for p in prices}
        return len(tiers) == 1

    def _build_decision_features(
        self,
        *,
        top1: ScoredCandidate,
        runner_up: ScoredCandidate | None,
        visual_cands: list[VisualCandidate],
        ocr_conf: float,
        exact_tie_count: int,
        ctc_res: CtcScoreResult | None,
        lab_res_map: dict[str, LabResidualScore],
    ) -> tuple[float, ...]:
        """构建 Top-1 候选的 12 维校准逻辑回归特征向量（单候选存活时基于真实视觉竞争者计算保守 margin，严禁虚构高 margin）。"""
        f1 = top1.features
        if runner_up is not None:
            vis_margin = float(np.clip(f1.vis_base - runner_up.features.vis_base, -0.20, 0.30))
            rank_margin = float(np.clip(top1.rank_score - runner_up.rank_score, 0.0, 0.20))
            l1 = lab_res_map.get(top1.item.uid)
            l2 = lab_res_map.get(runner_up.item.uid)
            lab_margin = (
                float(np.clip(l1.similarity - l2.similarity, -0.15, 0.15))
                if (l1 is not None and l2 is not None)
                else 0.0
            )
        else:
            # 当文本池仅剩 1 个存活候选时，与 visual_cands 中最强的非己方视觉候选对比真实视觉领先幅度
            best_other_vis = max(
                (vc.score for vc in visual_cands if vc.uid != top1.item.uid),
                default=-1.0,
            )
            if best_other_vis >= 0.0:
                raw_vm = f1.vis_base - best_other_vis
                if f1.is_exact_short and exact_tie_count == 1 and ocr_conf >= 0.88 and best_other_vis < 0.75:
                    vis_margin = float(np.clip(max(0.0, raw_vm), 0.0, 0.30))
                else:
                    vis_margin = float(np.clip(raw_vm, -0.20, 0.30))
            else:
                vis_margin = 0.12
            rank_margin = 0.12 if (f1.is_exact_short and exact_tie_count == 1 and ocr_conf >= 0.88) else 0.08
            lab_margin = 0.0

        ctc_margin_norm = 0.0
        if ctc_res is not None and ctc_res.has_runner_up:
            top1_norm = normalize_text(top1.item.short_name)
            ctc_best_norm = normalize_text(ctc_res.best_short_name)
            if ctc_best_norm and top1_norm == ctc_best_norm:
                ctc_margin_norm = float(np.clip(ctc_res.margin / 3.0, 0.0, 1.0))
            elif ctc_best_norm:
                ctc_margin_norm = float(-np.clip(ctc_res.margin / 3.0, 0.0, 1.0))

        price = max(10_000, int(top1.item.best_price))
        log_price_risk = float(max(0.0, math.log10(price) - 4.0))

        return (
            float(f1.vis_base),
            vis_margin,
            float(f1.tie_vis),
            rank_margin,
            float(f1.text_norm),
            float(max(0.0, min(1.0, ocr_conf))),
            1.0 if f1.is_exact_short else 0.0,
            1.0 if (f1.is_exact_short and exact_tie_count == 1) else 0.0,
            lab_margin,
            ctc_margin_norm,
            float(f1.bg_rel),
            log_price_risk,
        )

    def calibrate_confidence(
        self,
        *,
        top1: ScoredCandidate,
        runner_up: ScoredCandidate | None,
        visual_cands: list[VisualCandidate],
        ocr_conf: float,
        exact_tie_count: int,
        ctc_res: CtcScoreResult | None,
        lab_res_map: dict[str, LabResidualScore],
    ) -> tuple[float, tuple[float, ...]]:
        """使用纯 NumPy 校准逻辑回归模型输出严格落在 (0.005, 0.995] 的价格准确率置信度。"""
        dec_feats = self._build_decision_features(
            top1=top1,
            runner_up=runner_up,
            visual_cands=visual_cands,
            ocr_conf=ocr_conf,
            exact_tie_count=exact_tie_count,
            ctc_res=ctc_res,
            lab_res_map=lab_res_map,
        )
        cal_prob = self.weights.predict_proba(dec_feats)
        if top1.rank_score < self.vision_cfg.low_confidence_floor:
            cal_prob = min(cal_prob, max(0.005, top1.rank_score))
        return round(float(min(0.995, max(0.005, cal_prob))), 4), dec_feats

    def evaluate_price_aware_decision(
        self,
        *,
        cell: GridCellBox,
        scored_cands: list[ScoredCandidate],
        matches: list[tuple[ItemRecord, float]],
        visual_cands: list[VisualCandidate],
        visual_score_map: dict[str, float],
        det_vis_map: dict[str, tuple[float, float, float]],
        abs_col_map: dict[str, float],
        lab_res_map: dict[str, LabResidualScore],
        promoted_prefix_uids: set[str],
        ctc_res: CtcScoreResult | None,
        dim_uids: list[str],
        raw_stripped: str,
        ocr_conf: float,
        exact_tie_count: int,
    ) -> FusionDecision | None:
        """执行校准打分 + 价格感知放行/拒识，产出最终结构化决策。"""
        if not scored_cands:
            return None

        top1 = scored_cands[0]
        best_item = top1.item
        best_norm_sn = normalize_text(best_item.short_name)
        ocr_nums = set(_NUM_TOKEN_RE.findall(raw_stripped))

        # 寻找最强非克隆竞争者用于校准特征与价格感知检查
        runner_up: ScoredCandidate | None = None
        for cand in scored_cands[1:]:
            if not _is_same_item_variant(best_item, cand.item):
                runner_up = cand
                break

        calibrated_conf, dec_feats = self.calibrate_confidence(
            top1=top1,
            runner_up=runner_up,
            visual_cands=visual_cands,
            ocr_conf=ocr_conf,
            exact_tie_count=exact_tie_count,
            ctc_res=ctc_res,
            lab_res_map=lab_res_map,
        )

        # 构建合理竞争集合 S（同时检查全量 matches 中的同简称视觉孪生，杜绝 visual_cands top_k=10 截断漏判）
        (
            tradable_names,
            tagged_canonical_names,
            tradable_en_shorts,
            valued_ammo_box_names,
        ) = build_clone_filter_sets(matches)
        best_abs_c = abs_col_map.get(best_item.uid)
        best_det_v = det_vis_map.get(best_item.uid)
        best_lab = lab_res_map.get(best_item.uid)

        indist_twins: list[ItemRecord] = []
        for c_item, c_text_sc in matches:
            if c_item.uid == best_item.uid or c_item.best_price <= 0 or best_item.best_price <= 0:
                continue
            if is_dead_clone_candidate(
                c_item,
                tradable_names=tradable_names,
                tagged_canonical_names=tagged_canonical_names,
                tradable_en_shorts=tradable_en_shorts,
                valued_ammo_box_names=valued_ammo_box_names,
            ):
                continue
            if normalize_text(c_item.short_name) != best_norm_sn:
                continue
            eff_c_text = 99.5 if c_item.uid in promoted_prefix_uids else c_text_sc
            if abs(top1.features.eff_text_score - eff_c_text) >= 1.5:
                continue
            if _is_same_item_variant(best_item, c_item):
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
                vis_indist = abs(top1.v_score - c_v_score) <= 0.015
            c_abs_c = abs_col_map.get(c_item.uid)
            abs_c_indist = (
                best_abs_c is None
                or c_abs_c is None
                or abs(best_abs_c - c_abs_c) <= 0.02
            )
            c_lab = lab_res_map.get(c_item.uid)
            lab_indist = (
                best_lab is None
                or c_lab is None
                or abs(best_lab.similarity - c_lab.similarity) <= 0.05
            )
            if vis_indist and abs_c_indist and lab_indist:
                indist_twins.append(c_item)

        # 收集多模态近分竞争者（优先用 det_vis_map 实算视觉差，杜绝截断孪生伪差距屏蔽拒识；对称覆盖高估与低估）
        def _pair_vis_gap(cand: ScoredCandidate) -> float:
            c_det = det_vis_map.get(cand.item.uid)
            if best_det_v is not None and c_det is not None:
                return max(
                    top1.features.tie_vis - cand.features.tie_vis,
                    abs(best_det_v[0] - c_det[0]),
                )
            return max(
                top1.features.tie_vis - cand.features.tie_vis,
                top1.v_score - cand.v_score,
            )

        close_rivals: list[ScoredCandidate] = []
        variant_uncertain = False
        for cand in scored_cands[1:]:
            if cand.item.best_price <= 0 or best_item.best_price <= 0:
                continue
            if _is_same_item_variant(best_item, cand.item):
                continue
            if abs(top1.features.eff_text_score - cand.features.eff_text_score) >= 4.0:
                continue
            if (top1.rank_score - cand.rank_score) >= 0.028:
                continue
            # 穿戴槽只有简称，外观变体排名接近时不把款式当成已确认的全名。
            if (
                "wearable" in best_item.tags and "wearable" in cand.item.tags
                and best_norm_sn and normalize_text(cand.item.short_name) == best_norm_sn
            ):
                variant_uncertain = True
            if _pair_vis_gap(cand) >= 0.030:
                continue
            c_lab = lab_res_map.get(cand.item.uid)
            if best_lab is not None and c_lab is not None and (best_lab.similarity - c_lab.similarity) >= 0.055:
                continue
            close_rivals.append(cand)

        plausible_items: list[ItemRecord] = [best_item]
        seen_plaus = {best_item.uid}
        for it_t in indist_twins:
            if it_t.uid not in seen_plaus:
                seen_plaus.add(it_t.uid)
                plausible_items.append(it_t)
        for cand_r in close_rivals:
            if cand_r.item.uid not in seen_plaus:
                seen_plaus.add(cand_r.item.uid)
                plausible_items.append(cand_r.item)

        # 价格感知规则 1：若合理候选集合 S 的全部价格落在 ±10% 内且同一价值档位，安全放行不误杀！
        price_consistent_safe = self.is_price_consistent_set(plausible_items)

        # 价格感知规则 2：同简称视觉不可分孪生且存在显著价差 -> 抑制 (ambiguous_twin)
        if indist_twins and not price_consistent_safe:
            for c_item in indist_twins:
                p_hi = max(best_item.best_price, c_item.best_price)
                p_lo = max(1, min(best_item.best_price, c_item.best_price))
                ratio = p_hi / float(p_lo)
                cross_tier = classify_tier(best_item.best_price, self.tier_cfg) != classify_tier(
                    c_item.best_price, self.tier_cfg
                )
                if (p_hi >= 25_000 and ratio >= 3.0) or (cross_tier and p_hi >= 50_000 and ratio >= 2.0):
                    dec = FusionDecision(
                        item=None,
                        confidence=0.0,
                        is_low_confidence=True,
                        matched_via="ambiguous_twin",
                        decision_features=dec_feats,
                        top1_rank_score=top1.rank_score,
                        runner_up_rank_score=runner_up.rank_score if runner_up else 0.0,
                    )
                    self._notify_observer(cell, best_item, dec, raw_stripped, ocr_conf)
                    return dec

        # 低置信编号钥匙防误标
        force_low_conf = (
            "keys" in best_item.tags
            and bool(ocr_nums)
            and any(ch.isdigit() for ch in best_item.short_name)
            and ocr_conf < 0.68
        )

        # 价格感知规则 3：闭集 CTC 单字符歧义或强分歧护栏 -> 抑制 (ctc_ambiguous)
        if not force_low_conf and ctc_res is not None and ctc_res.has_runner_up:
            rival_sns: list[str] = []
            ctc_best_norm = normalize_text(ctc_res.best_short_name)
            best_lp_for_best = ctc_res.uid_logp.get(best_item.uid)
            if ctc_res.margin < 0.95 and ctc_res.second_short_name:
                if normalize_text(ctc_res.second_short_name) != best_norm_sn:
                    rival_sns.append(ctc_res.second_short_name)
                if ctc_best_norm and ctc_best_norm != best_norm_sn:
                    rival_sns.append(ctc_res.best_short_name)
            elif (
                ctc_best_norm
                and ctc_best_norm != best_norm_sn
                and (best_lp_for_best is None or (ctc_res.best_logp - best_lp_for_best) >= 0.85)
            ):
                rival_sns.append(ctc_res.best_short_name)

            twin_uid_set = (
                set(visual_cands[0].twin_uids)
                if (visual_cands and visual_cands[0].has_visual_twin)
                else set()
            )
            for rival_sn in rival_sns:
                sec_hits = self.db.match_short_name(
                    rival_sn, candidate_uids=dim_uids, limit=4, min_score=98.0
                )
                for s_it, _ in sec_hits:
                    if s_it.uid == best_item.uid or s_it.best_price <= 0:
                        continue
                    if self.is_price_consistent_set([best_item, s_it]):
                        continue
                    p_hi_c = max(best_item.best_price, s_it.best_price)
                    p_lo_c = max(1, min(best_item.best_price, s_it.best_price))
                    is_key_pair = ("keys" in best_item.tags or "keys" in s_it.tags) and (
                        any(ch.isdigit() for ch in best_item.short_name)
                        or any(ch.isdigit() for ch in s_it.short_name)
                    )
                    min_ratio_c = 2.0 if is_key_pair else 2.5
                    if (
                        (is_key_pair or p_hi_c >= 50_000)
                        and p_hi_c >= 25_000
                        and (p_hi_c / float(p_lo_c)) >= min_ratio_c
                    ):
                        s_vis = visual_score_map.get(s_it.uid, -1.0)
                        if s_it.uid in twin_uid_set:
                            s_vis = top1.v_score
                        s_lab_c = lab_res_map.get(s_it.uid)
                        lab_close = (
                            best_lab is None
                            or s_lab_c is None
                            or abs(best_lab.similarity - s_lab_c.similarity) < 0.06
                        )
                        if (s_vis < 0.0 or abs(top1.v_score - s_vis) < 0.05) and lab_close:
                            dec = FusionDecision(
                                item=None,
                                confidence=0.0,
                                is_low_confidence=True,
                                matched_via="ctc_ambiguous",
                                decision_features=dec_feats,
                                top1_rank_score=top1.rank_score,
                                runner_up_rank_score=runner_up.rank_score if runner_up else 0.0,
                            )
                            self._notify_observer(cell, best_item, dec, raw_stripped, ocr_conf)
                            return dec

        # 价格感知规则 4：对称价格感知拒识（同时防高估与低估 P0！覆盖高价大额与跨档近分竞争者）
        if close_rivals and not price_consistent_safe:
            for cand_r in close_rivals:
                p_hi = max(best_item.best_price, cand_r.item.best_price)
                p_lo = max(1, min(best_item.best_price, cand_r.item.best_price))
                ratio = p_hi / float(p_lo)
                cross_tier = classify_tier(best_item.best_price, self.tier_cfg) != classify_tier(
                    cand_r.item.best_price, self.tier_cfg
                )
                rank_gap = top1.rank_score - cand_r.rank_score
                vis_gap = _pair_vis_gap(cand_r)
                high_risk_spread = p_hi >= 100_000 and ratio >= 2.2 and rank_gap < 0.025 and vis_gap < 0.028
                high_tier_spread = (
                    ((p_hi >= 300_000 and ratio >= 1.8) or (cross_tier and p_hi >= 200_000 and ratio >= 1.8))
                    and rank_gap < 0.025
                    and vis_gap < 0.028
                )
                cross_tier_spread = (
                    cross_tier
                    and p_hi >= 50_000
                    and ratio >= 2.5
                    and rank_gap < 0.018
                    and vis_gap < 0.020
                )
                if high_risk_spread or high_tier_spread or cross_tier_spread:
                    dec = FusionDecision(
                        item=None,
                        confidence=0.0,
                        is_low_confidence=True,
                        matched_via="price_ambiguous",
                        decision_features=dec_feats,
                        top1_rank_score=top1.rank_score,
                        runner_up_rank_score=cand_r.rank_score,
                    )
                    self._notify_observer(cell, best_item, dec, raw_stripped, ocr_conf)
                    return dec

        if calibrated_conf < self.vision_cfg.low_confidence_floor:
            return None

        dec = FusionDecision(
            item=best_item,
            confidence=calibrated_conf,
            is_low_confidence=force_low_conf or (calibrated_conf < self.vision_cfg.fused_confidence),
            matched_via="icon+ocr",
            price_consistent_safe=price_consistent_safe,
            variant_uncertain=variant_uncertain,
            decision_features=dec_feats,
            top1_rank_score=top1.rank_score,
            runner_up_rank_score=runner_up.rank_score if runner_up else 0.0,
        )
        self._notify_observer(cell, best_item, dec, raw_stripped, ocr_conf)
        return dec

    def _notify_observer(
        self,
        cell: GridCellBox,
        top1_item: ItemRecord,
        decision: FusionDecision,
        raw_ocr: str,
        ocr_conf: float,
    ) -> None:
        if self.feature_observer is None:
            return
        self.feature_observer(
            {
                "cell": (cell.x, cell.y, cell.w, cell.h, cell.cols, cell.rows),
                "top1_uid": top1_item.uid,
                "top1_price": int(top1_item.best_price),
                "matched_via": decision.matched_via,
                "confidence": float(decision.confidence),
                "is_low_confidence": bool(decision.is_low_confidence),
                "price_consistent_safe": bool(decision.price_consistent_safe),
                "top1_rank_score": float(decision.top1_rank_score),
                "runner_up_rank_score": float(decision.runner_up_rank_score),
                "features": list(decision.decision_features),
                "raw_ocr": raw_ocr,
                "ocr_conf": float(ocr_conf),
            }
        )
