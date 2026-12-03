"""Step 4B-4 纯 NumPy 融合置信度嵌套交叉验证校准脚本（严禁触碰 Holdout，严格单格终态对齐）。

核心防泄露与防过拟合设计：
1. 物理防火墙：拒绝任何路径包含 `holdout` 的 manifest，支持在独立 `dev_calib` 合成集上拟合，
   让 `dev` / `dev_hard_v2` / `real_live_cross_v2` 全部保持 100% 严格样本外（Out-of-Sample）评测；
2. 零多波重复与零目标漂移：每个物理物品格仅保留 1 条与 `FrameOutput.results` 终态（Wave 3 + `_prefer_weapon_preset`
   + 堆叠数读取后）对齐的观测，排除被硬拒识/高遮挡 (`occluded_frac>=0.45`)/不可分双胞胎格，
   并直接调用 `auto_gt_scorer._evaluate_tag_price` 计算 `is_correct`（精确计入 `total_price` 与堆叠误差）；
3. 嵌套 5 折分组交叉验证（Nested Group 5-Fold CV）：外层按原始图分组输出严格无偏 OOF 指标（Log-Loss/Brier/ECE/排列无关 AURC），
   内层 4 折网格择优 L2 正则化与温度缩放 `T`，兼顾单调物理盒约束（正向特征 `>=0`、`log_price_risk <=0`）与防零间隔过自信坍缩；
4. 完整可复现溯源：自动写入 `git_commit`、`manifest_sha256` 与分 manifest 样本/负例统计。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scripts.auto_gt_scorer import _evaluate_tag_price, compute_risk_coverage
from tkf_price.config import load_config
from tkf_price.data.deep_embedder import DINOV2_MODEL_FILENAME, DeepVisualIndex
from tkf_price.data.icon_index import IconIndex
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import build_overlay_tag
from tkf_price.vision.fusion_matcher import CALIBRATION_FEATURE_NAMES
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline

# 特征最小标准差物理下限（防止合成集上某特征方差极小，在真实实机截图发生分布偏移时产生过度放大）
_FEATURE_STD_FLOORS: tuple[float, ...] = (
    0.15,   # vis_base
    0.14,   # vis_margin
    0.14,   # tie_vis
    0.10,   # rank_margin
    0.12,   # text_norm
    0.12,   # ocr_conf
    0.35,   # is_exact_short
    0.45,   # is_unique_exact
    0.08,   # lab_margin
    0.35,   # ctc_margin_norm
    0.015,  # bg_rel
    0.65,   # log_price_risk
)


def _bbox_iou(a: list[int] | tuple[int, int, int, int], b: list[int] | tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(1, union))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -24.0, 24.0)))


# 贝叶斯 MAP 高斯先验中心（在高精度管线负例稀缺时保留各物理信号区分度，避免零收缩 L2 将 margin/text/price 压成 0）
_FEATURE_PRIOR_WEIGHTS: tuple[float, ...] = (
    0.85,   # vis_base
    0.70,   # vis_margin
    0.55,   # tie_vis
    0.35,   # rank_margin
    0.40,   # text_norm
    0.25,   # ocr_conf
    0.85,   # is_exact_short
    0.20,   # is_unique_exact
    0.25,   # lab_margin
    0.25,   # ctc_margin_norm
    0.10,   # bg_rel
    -0.25,  # log_price_risk（高价物品天然要求更强多模态证据）
)


def _fit_l2_logreg(
    X: np.ndarray,
    y: np.ndarray,
    l2: float,
    sign_bounds: tuple[tuple[float, float], ...] | None = None,
    w_prior: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    max_iter: int = 800,
) -> tuple[float, np.ndarray]:
    """纯 NumPy 加速近端梯度法（FISTA）求解带符号盒约束的严格凸 MAP 高斯先验逻辑回归全局最优解。"""
    n, d = X.shape
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else sample_weight.astype(np.float64)
    sw_norm = sw / max(1e-9, float(np.mean(sw)))
    Xa = np.hstack([np.ones((n, 1), dtype=np.float64), X.astype(np.float64)])

    lo_b = np.full(d + 1, -np.inf, dtype=np.float64)
    hi_b = np.full(d + 1, np.inf, dtype=np.float64)
    if sign_bounds is not None:
        for idx_b, (lo_v, hi_v) in enumerate(sign_bounds):
            lo_b[idx_b + 1] = lo_v
            hi_b[idx_b + 1] = hi_v

    pos_rate = float(np.clip(np.sum(sw_norm * y) / max(1e-9, np.sum(sw_norm)), 1e-4, 1.0 - 1e-4))
    theta = np.zeros(d + 1, dtype=np.float64)
    theta[0] = float(np.log(pos_rate / (1.0 - pos_rate)))
    prior_vec = np.zeros(d + 1, dtype=np.float64)
    if w_prior is not None:
        prior_vec[1:] = w_prior.astype(np.float64)
        theta[1:] = np.clip(prior_vec[1:], lo_b[1:], hi_b[1:])

    reg_vec = np.zeros(d + 1, dtype=np.float64)
    reg_vec[1:] = l2

    w_xa = Xa * np.sqrt(sw_norm)[:, None]
    smax = float(np.linalg.norm(w_xa, ord=2))
    step_size = 1.0 / max(1e-6, 0.25 * smax * smax + l2)

    yk = theta.copy()
    tk = 1.0
    for _ in range(max_iter):
        p = _sigmoid(Xa @ yk)
        grad = Xa.T @ (sw_norm * (p - y)) + reg_vec * (yk - prior_vec)
        theta_next = np.clip(yk - step_size * grad, lo_b, hi_b)
        diff = float(np.linalg.norm(theta_next - theta))
        tk_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        yk = theta_next + ((tk - 1.0) / tk_next) * (theta_next - theta)
        theta = theta_next
        tk = tk_next
        if diff < 1e-7:
            break
    return float(theta[0]), theta[1:].copy()


def _compute_metrics(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    yt = y.astype(np.float64)
    logloss = float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))
    brier = float(np.mean((p - yt) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    for b_i in range(n_bins):
        lo, hi = edges[b_i], edges[b_i + 1]
        mask = (p >= lo) & (p <= hi if b_i == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(np.mean(p[mask])) - float(np.mean(yt[mask])))

    rc = compute_risk_coverage([(float(pi), bool(yi < 0.5)) for pi, yi in zip(p, yt, strict=True)])
    return {
        "logloss": round(logloss, 5),
        "brier": round(brier, 5),
        "ece": round(float(ece), 5),
        "aurc": round(float(rc["aurc"]), 5),
    }


def _resolve_git_commit() -> str:
    repo_root = str(Path(__file__).resolve().parent.parent)
    for git_bin in ("git", r"C:\Program Files\Git\cmd\git.exe"):
        try:
            sha = subprocess.check_output(
                [git_bin, "rev-parse", "--short", "HEAD"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if sha:
                dirty = subprocess.check_output(
                    [git_bin, "status", "--porcelain"],
                    cwd=repo_root,
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                return f"{sha}-dirty" if dirty else sha
        except Exception:
            continue
    return ""


def _collect_samples_from_manifest(
    manifest_path: Path,
    pipeline: HybridVisionPipeline,
    tag_prefix: str,
) -> list[dict[str, Any]]:
    """严格采集每格唯一终态观测（对齐 FrameOutput.results 与 auto_gt_scorer._evaluate_tag_price）。"""
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = raw_manifest if isinstance(raw_manifest, list) else raw_manifest.get("cases", [])
    base_dir = manifest_path.parent
    samples: list[dict[str, Any]] = []

    for case in cases:
        if case.get("is_negative", False):
            continue
        img_rel = case.get("path") or case.get("image") or case.get("image_path")
        if not img_rel:
            continue
        img_path = Path(img_rel) if Path(img_rel).is_absolute() else (base_dir / img_rel)
        if not img_path.exists():
            continue
        raw_bytes = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if bgr is None:
            continue

        gt_items = case.get("items") or case.get("gt_items")
        if not gt_items and case.get("gt_path"):
            gt_p = Path(case["gt_path"])
            if not gt_p.is_absolute():
                gt_p = base_dir / gt_p
            if gt_p.exists():
                gt_doc = json.loads(gt_p.read_text(encoding="utf-8"))
                gt_items = gt_doc.get("items", [])
        if not gt_items:
            continue

        # 仅保留每格最后一个非拒识的 FusionMatcher 决策特征，随后与 FrameOutput.results 终态精确对齐
        last_obs_by_cell: dict[tuple[int, int, int, int], dict[str, Any]] = {}

        def _obs(
            rec: dict[str, Any],
            _store: dict[tuple[int, int, int, int], dict[str, Any]] = last_obs_by_cell,
        ) -> None:
            if rec.get("matched_via") != "icon+ocr":
                return
            cx, cy, cw, ch, _, _ = rec["cell"]
            _store[(cx, cy, cw, ch)] = rec

        pipeline.fusion_matcher.feature_observer = _obs
        try:
            frame_out = pipeline.scan_snapshot_high_precision(bgr)
        finally:
            pipeline.fusion_matcher.feature_observer = None

        case_name = str(case.get("name") or case.get("case_id") or img_path.stem)
        group_id = f"{tag_prefix}:{case_name}"
        for rec in frame_out.results:
            if rec.item is None or rec.matched_via != "icon+ocr":
                continue
            cell_box = (rec.cell.x, rec.cell.y, rec.cell.w, rec.cell.h)
            obs = last_obs_by_cell.get(cell_box)
            if obs is None:
                continue
            feats = obs.get("features") or []
            if len(feats) != len(CALIBRATION_FEATURE_NAMES):
                continue

            best_gt = None
            best_iou = 0.0
            for gt in gt_items:
                gt_b = gt.get("bbox")
                if not gt_b or len(gt_b) != 4:
                    continue
                iou = _bbox_iou(cell_box, gt_b)
                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt
            if best_gt is None or best_iou < 0.45:
                continue
            if float(best_gt.get("occluded_frac", 0.0) or 0.0) >= 0.45:
                continue
            if bool(best_gt.get("is_ambiguous_twin", False)):
                continue
            if int(best_gt.get("unit_price", 0) or 0) <= 0:
                continue

            tag = build_overlay_tag(rec, pipeline.cfg.display)
            qty = max(1, int(rec.stack_count))
            unit_p = int(rec.override_price) if rec.override_price > 0 else int(rec.item.best_price)
            total_p = unit_p if rec.override_price > 0 else (unit_p * qty)
            pred_dict = {
                "uid": rec.item.uid,
                "unit_price": unit_p,
                "price": unit_p,
                "stack": qty,
                "total_price": total_p,
                "tier": tag.tier.value if tag is not None else "",
                "price_text": tag.price_text if tag is not None else "",
                "is_weapon_base": bool(tag.is_weapon_base_estimate) if tag is not None else False,
                "via": rec.matched_via,
            }
            ev = _evaluate_tag_price(pred_dict, best_gt)
            samples.append(
                {
                    "group_id": group_id,
                    "scenario": str(case.get("scenario", "")),
                    "y": 1 if ev["is_correct"] else 0,
                    "top1_rank_score": float(obs["top1_rank_score"]),
                    "matched_via": str(rec.matched_via),
                    "features": [float(v) for v in feats],
                }
            )
    return samples


def _fit_inner_cv(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: list[str],
    l2_grid: list[float],
    temp_grid: list[float],
    neg_weight: float,
    sd_floors: np.ndarray,
    sign_bounds: tuple[tuple[float, float], ...],
) -> tuple[float, float]:
    """内层分组交叉验证择优 (l2, temperature)，严格不接触外层验证折。"""
    uniq_g = sorted(set(groups_tr))
    k_in = min(4, max(2, len(uniq_g)))
    g2f = {g: i % k_in for i, g in enumerate(uniq_g)}
    fids = np.asarray([g2f[g] for g in groups_tr], dtype=np.int32)
    sw_all = np.where(y_tr < 0.5, neg_weight, 1.0)

    w_prior = np.asarray(_FEATURE_PRIOR_WEIGHTS, dtype=np.float64)
    best_pair = (20.0, 1.6)
    best_obj = float("inf")
    for l2 in l2_grid:
        oof_z = np.zeros_like(y_tr)
        for fi in range(k_in):
            tr_m = fids != fi
            va_m = fids == fi
            if not np.any(tr_m) or not np.any(va_m):
                continue
            mu = X_tr_raw[tr_m].mean(axis=0)
            sd = np.maximum(X_tr_raw[tr_m].std(axis=0), sd_floors)
            b0, w = _fit_l2_logreg(
                (X_tr_raw[tr_m] - mu) / sd,
                y_tr[tr_m],
                l2=l2,
                sign_bounds=sign_bounds,
                w_prior=w_prior,
                sample_weight=sw_all[tr_m],
            )
            oof_z[va_m] = b0 + ((X_tr_raw[va_m] - mu) / sd) @ w
        for temp in temp_grid:
            p = np.clip(_sigmoid(oof_z / temp), 0.005, 0.995)
            m = _compute_metrics(p, y_tr)
            # 平衡概率校准 (Brier + Log-Loss) 与排序区分度 (AURC)
            obj = m["brier"] + 0.25 * m["logloss"] + 1.50 * m["aurc"]
            if obj < best_obj:
                best_obj = obj
                best_pair = (l2, temp)
    return best_pair


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fit pure-NumPy calibrated fusion weights via Nested Group 5-Fold CV (Holdout strictly forbidden)."
    )
    parser.add_argument(
        "--manifests",
        nargs="+",
        required=True,
        help="Dev/Calib manifest JSON paths (Holdout paths are strictly forbidden).",
    )
    parser.add_argument(
        "--include-tiny-ocr",
        action="store_true",
        help="Also collect samples using PP-OCRv6 tiny preset to enrich borderline/error calibration examples.",
    )
    parser.add_argument(
        "--neg-weight",
        type=float,
        default=3.5,
        help="Class weight multiplier on error (y=0) rows to prevent base-rate overconfidence collapse (default 3.5).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path for calibration report JSON.",
    )
    parser.add_argument(
        "--samples-cache",
        type=Path,
        default=None,
        help="Optional JSON cache path for collected Dev feature rows.",
    )
    args = parser.parse_args()

    manifest_paths: list[Path] = []
    manifest_hashes: dict[str, str] = {}
    for raw_p in args.manifests:
        p = Path(raw_p).resolve()
        if "holdout" in str(p).lower():
            print(f"[BLOCKED] 严禁将 Holdout 集传入校准拟合脚本: {p}", file=sys.stderr)
            return 2
        if not p.exists():
            print(f"[ERROR] Manifest 不存在: {p}", file=sys.stderr)
            return 1
        manifest_paths.append(p)
        manifest_hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    all_samples: list[dict[str, Any]] = []
    per_manifest_counts: dict[str, dict[str, int]] = {}
    if args.samples_cache is not None and args.samples_cache.exists():
        all_samples = json.loads(args.samples_cache.read_text(encoding="utf-8"))
        print(f"[CACHE] Loaded {len(all_samples)} cached samples from {args.samples_cache}")
    else:
        cfg = load_config()
        data_dir = cfg.data.resolved_data_dir()
        db = PriceDatabase(data_dir / "tarkov_prices.db", mode=cfg.game.mode)
        icon_index = IconIndex.load(data_dir / "icon_index.npz")
        deep_index = DeepVisualIndex.load(
            data_dir / "deep_index.npz",
            data_dir / "models" / DINOV2_MODEL_FILENAME,
        )

        presets = [("small", OcrEngine(enabled=True, rec_model_type="small"))]
        if args.include_tiny_ocr:
            presets.append(("tiny", OcrEngine(enabled=True, rec_model_type="tiny")))
        for _pname, _ocr in presets:
            _ocr.warm_up()

        for preset_name, ocr in presets:
            pipe = HybridVisionPipeline(
                cfg=cfg,
                db=db,
                icon_index=icon_index,
                ocr=ocr,
                skip_state_gate=True,
                deep_index=deep_index,
            )
            for mp in manifest_paths:
                tag = f"{preset_name}:{mp.parent.name}"
                print(f"[COLLECT] {tag} ({mp}) ...", flush=True)
                rows = _collect_samples_from_manifest(mp, pipe, tag_prefix=tag)
                pos_cnt = sum(r["y"] for r in rows)
                per_manifest_counts[tag] = {"n": len(rows), "pos": pos_cnt, "neg": len(rows) - pos_cnt}
                print(f"  collected={len(rows)}, pos={pos_cnt}, neg={len(rows) - pos_cnt}", flush=True)
                all_samples.extend(rows)
        if args.samples_cache is not None:
            args.samples_cache.parent.mkdir(parents=True, exist_ok=True)
            args.samples_cache.write_text(json.dumps(all_samples, ensure_ascii=False), encoding="utf-8")
            print(f"[CACHE] Saved {len(all_samples)} samples -> {args.samples_cache}")

    if len(all_samples) < 50:
        print(f"[ERROR] 样本数不足 ({len(all_samples)})", file=sys.stderr)
        return 1

    X_raw = np.asarray([r["features"] for r in all_samples], dtype=np.float64)
    # 与 FusionMatcher._build_decision_features 保持一致的极端 margin 裁剪
    X_raw[:, 1] = np.clip(X_raw[:, 1], -0.20, 0.30)
    X_raw[:, 3] = np.clip(X_raw[:, 3], 0.0, 0.20)
    X_raw[:, 8] = np.clip(X_raw[:, 8], -0.15, 0.15)
    y = np.asarray([r["y"] for r in all_samples], dtype=np.float64)
    heur = np.asarray([r["top1_rank_score"] for r in all_samples], dtype=np.float64)
    groups = [r["group_id"].split(":", 1)[1] for r in all_samples]
    uniq_groups = sorted(set(groups))
    n_folds = min(5, len(uniq_groups))
    group_to_fold = {g: i % n_folds for i, g in enumerate(uniq_groups)}
    fold_ids = np.asarray([group_to_fold[g] for g in groups], dtype=np.int32)

    heur_metrics = _compute_metrics(heur, y)
    print(f"\n[BASELINE Heuristic rank_score] n={len(y)}, pos={int(y.sum())}, neg={int(len(y) - y.sum())}")
    print(f"  {heur_metrics}")

    price_idx = CALIBRATION_FEATURE_NAMES.index("log_price_risk")
    sd_floors = np.asarray(_FEATURE_STD_FLOORS, dtype=np.float64)
    w_prior = np.asarray(_FEATURE_PRIOR_WEIGHTS, dtype=np.float64)
    sign_bounds = tuple(
        (-2.5, -0.10) if i == price_idx else (0.0, 3.0)
        for i in range(len(CALIBRATION_FEATURE_NAMES))
    )
    l2_grid = [80.0, 160.0, 320.0]
    temp_grid = [1.6, 1.8, 2.0]
    sw_all = np.where(y < 0.5, float(args.neg_weight), 1.0)

    # 嵌套 5 折分组交叉验证：外层每折均由内层 4 折独立选出 (l2, temp)，产出严格无偏 OOF 评估
    nested_oof_probs = np.zeros_like(y)
    chosen_l2s: list[float] = []
    chosen_temps: list[float] = []
    for fold in range(n_folds):
        tr = fold_ids != fold
        va = fold_ids == fold
        tr_groups = [g for g, m in zip(groups, tr, strict=True) if m]
        sel_l2, sel_temp = _fit_inner_cv(
            X_raw[tr],
            y[tr],
            tr_groups,
            l2_grid=l2_grid,
            temp_grid=temp_grid,
            neg_weight=float(args.neg_weight),
            sd_floors=sd_floors,
            sign_bounds=sign_bounds,
        )
        chosen_l2s.append(sel_l2)
        chosen_temps.append(sel_temp)
        mu = X_raw[tr].mean(axis=0)
        sd = np.maximum(X_raw[tr].std(axis=0), sd_floors)
        b0, w = _fit_l2_logreg(
            (X_raw[tr] - mu) / sd,
            y[tr],
            l2=sel_l2,
            sign_bounds=sign_bounds,
            w_prior=w_prior,
            sample_weight=sw_all[tr],
        )
        nested_oof_probs[va] = np.clip(_sigmoid((b0 + ((X_raw[va] - mu) / sd) @ w) / sel_temp), 0.005, 0.995)

    nested_oof_metrics = _compute_metrics(nested_oof_probs, y)
    final_l2 = float(np.median(chosen_l2s))
    final_temp = float(np.median(chosen_temps))
    print(f"\n[NESTED 5-FOLD OOF] chosen_l2s={chosen_l2s} -> {final_l2}, chosen_temps={chosen_temps} -> {final_temp}")
    print(f"  {nested_oof_metrics}")

    # 全量校准集按嵌套中位超参拟合最终部署权重
    mu_full = X_raw.mean(axis=0)
    sd_full = np.maximum(X_raw.std(axis=0), sd_floors)
    X_norm = (X_raw - mu_full) / sd_full
    b0_full, w_full = _fit_l2_logreg(
        X_norm,
        y,
        l2=final_l2,
        sign_bounds=sign_bounds,
        w_prior=w_prior,
        sample_weight=sw_all,
    )

    # 零间隔死平局与弱非精确边界探针验证（防止过自信坍缩锁死 Wave 1！）
    def _probe(vec: tuple[float, ...]) -> float:
        z = b0_full + float(np.dot((np.asarray(vec) - mu_full) / sd_full, w_full))
        return round(float(np.clip(1.0 / (1.0 + np.exp(-z / final_temp)), 0.005, 0.995)), 4)

    probe_zero_tie = _probe((0.70, 0.0, 0.70, 0.0, 0.90, 0.90, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    probe_weak_non_exact = _probe((0.55, 0.05, 0.55, 0.05, 0.78, 0.78, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    probe_clean_exact = _probe((0.90, 0.30, 0.84, 0.22, 0.98, 0.98, 1.0, 1.0, 0.05, 0.85, 0.0, 0.5))
    print(
        f"  [PROBES] clean_exact={probe_clean_exact}, zero_margin_tie={probe_zero_tie}, "
        f"weak_non_exact={probe_weak_non_exact}"
    )

    for thr in (0.58, 0.62, 0.70, 0.80, 0.90):
        mask = nested_oof_probs >= thr
        cov = float(np.mean(mask))
        err = float(1.0 - np.mean(y[mask])) if np.any(mask) else 0.0
        print(f"  [NESTED OOF @ thr={thr:.2f}] coverage={cov*100:.2f}%, err_rate={err*100:.2f}% ({int(np.sum((1-y)[mask]))}/{int(np.sum(mask))})")

    print("\n=== Fitted CalibratedFusionWeights (copy into fusion_matcher.py) ===")
    print("DEFAULT_CALIBRATED_WEIGHTS = CalibratedFusionWeights(")
    print(f"    intercept={round(b0_full, 5)},")
    print("    weights=(")
    for name, val in zip(CALIBRATION_FEATURE_NAMES, w_full, strict=True):
        print(f"        {round(float(val), 5)},  # {name}")
    print("    ),")
    print("    means=(")
    for name, val in zip(CALIBRATION_FEATURE_NAMES, mu_full, strict=True):
        print(f"        {round(float(val), 5)},  # {name}")
    print("    ),")
    print("    stds=(")
    for name, val in zip(CALIBRATION_FEATURE_NAMES, sd_full, strict=True):
        print(f"        {round(float(val), 5)},  # {name}")
    print("    ),")
    print(f"    temperature={round(final_temp, 4)},")
    print(")")

    report = {
        "provenance": {
            "git_commit": _resolve_git_commit(),
            "manifest_sha256": manifest_hashes,
        },
        "manifests": [str(p) for p in manifest_paths],
        "per_manifest_counts": per_manifest_counts,
        "include_tiny_ocr": bool(args.include_tiny_ocr),
        "neg_weight": float(args.neg_weight),
        "n_samples": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "n_groups": int(len(uniq_groups)),
        "n_folds": int(n_folds),
        "nested_chosen_l2s": chosen_l2s,
        "nested_chosen_temps": chosen_temps,
        "final_l2": float(final_l2),
        "final_temperature": float(final_temp),
        "baseline_heuristic_metrics": heur_metrics,
        "nested_oof_calibrated_metrics": nested_oof_metrics,
        "probes": {
            "clean_exact": probe_clean_exact,
            "zero_margin_tie": probe_zero_tie,
            "weak_non_exact": probe_weak_non_exact,
        },
        "intercept": round(b0_full, 5),
        "feature_names": list(CALIBRATION_FEATURE_NAMES),
        "weights": [round(float(v), 5) for v in w_full],
        "means": [round(float(v), 5) for v in mu_full],
        "stds": [round(float(v), 5) for v in sd_full],
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[SAVED] Calibration report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
