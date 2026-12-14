#!/usr/bin/env python3
"""全量测试集自动化评测与价格导向防退化门禁脚本（Step 4B-0 升级版）。

特性：
1. 强制包含 shape/dtype 的像素 SHA-256 去重校验，严禁重复图污染汇总指标；
2. 统一走生产默认路径 `scan_snapshot_high_precision`（< 3s 精度优先模式），绝不抽样、绝不换路径；
3. 支持 `--state-gate-mode {both,e2e,skip}`：同时端到端评测 `skip_state_gate=False`（真实状态门控）与 `True`；
4. 若 `manifest.json` 含 `gt_path` 或传入 `--gt-dir`，自动调用 `auto_gt_scorer.py` 输出显示价格错误率、
   Wilson 95% CI、P0 灾难错价、价值加权误差、红/紫/蓝/白分桶、风险-覆盖曲线与 CI 零退化门禁；
5. 自动执行密集满仓 3 次重复确定性校验，并可选全量导出带调试框渲染 PNG。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import cv2

# 确保从仓库根目录执行 `python scripts/eval_all_cases.py` 时可直接导入同目录评分模块
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from auto_gt_scorer import compare_reports, format_scorecard, load_gt_map, score_report  # noqa: E402

from tkf_price.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from tkf_price.data.deep_embedder import DINOV2_MODEL_FILENAME, DeepVisualIndex  # noqa: E402
from tkf_price.data.icon_index import IconIndex  # noqa: E402
from tkf_price.data.price_db import PriceDatabase  # noqa: E402
from tkf_price.overlay.annotator import render_tags_on_bgr  # noqa: E402
from tkf_price.vision.ocr_engine import OcrEngine  # noqa: E402
from tkf_price.vision.pipeline import FrameOutput, HybridVisionPipeline  # noqa: E402
from tkf_price.vision.state_detector import InventoryStateDetector  # noqa: E402

IMAGE_IDENTITY_VERSION = "shape-dtype-pixels-v1"


def image_identity(image) -> str:
    """像素身份包含尺寸及类型，避免相同字节流被不同形状解释。"""
    metadata = json.dumps({"shape": list(image.shape), "dtype": image.dtype.str},
                          sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(metadata + b"\0" + image.tobytes(order="C")).hexdigest()


def _dump_items(out: FrameOutput) -> list[dict[str, Any]]:
    """将单帧 `FrameOutput` 序列化为评分器可直接消费的完整结构体（含 uid / unit_price / total_price）。"""
    tags_by_xy = defaultdict(deque)
    for index, tag in enumerate(out.tags):
        tags_by_xy[(tag.x, tag.y, tag.w, tag.h)].append(index)
    used_tags: set[int] = set()
    pairs = []
    for rec in out.results:
        c = rec.cell
        queue = tags_by_xy[(c.x, c.y, c.w, c.h)]
        index = queue.popleft() if queue else None
        if index is not None:
            used_tags.add(index)
        pairs.append((rec, out.tags[index] if index is not None else None))
    pairs.extend((None, tag) for index, tag in enumerate(out.tags) if index not in used_tags)
    items_dump: list[dict[str, Any]] = []
    for rec, tag in pairs:
        c = rec.cell if rec is not None else tag
        it = rec.item if rec is not None else None
        qty = max(1, int(tag.stack_count if tag is not None else rec.stack_count))
        if tag is not None:
            unit_p = int(tag.unit_price)
            total_p = int(tag.price)
        elif it is not None:
            unit_p = int(rec.override_price) if rec.override_price > 0 else int(it.best_price)
            total_p = unit_p if rec.override_price > 0 else unit_p * qty
        else:
            unit_p = 0
            total_p = 0

        items_dump.append(
            {
                "x": c.x,
                "y": c.y,
                "w": c.w,
                "h": c.h,
                "cols": getattr(c, "cols", 0),
                "rows": getattr(c, "rows", 0),
                "uid": tag.uid if tag is not None else it.uid if it else "",
                "name": tag.item_name if tag is not None else it.name if it else "",
                "short_name": it.short_name if it and (tag is None or tag.uid == it.uid) else tag.item_name if tag else "",
                "price": unit_p,
                "unit_price": unit_p,
                "total_price": total_p,
                "stack": qty,
                "price_text": tag.price_text if tag else "",
                "is_weapon_base": bool(tag.is_weapon_base_estimate) if tag else False,
                "tier": tag.tier.value if tag else "",
                "is_low": bool(tag.is_low_confidence if tag is not None else rec.is_low_confidence),
                "conf": round(float(tag.confidence if tag is not None else rec.confidence), 4),
                "via": tag.matched_via if tag is not None else rec.matched_via,
                "ocr": rec.ocr_text if rec is not None else "",
                "ocr_conf": round(float(rec.ocr_conf), 3) if rec is not None else 0.0,
                "tagged": tag is not None,
            }
        )
    return items_dump


def _offline_evaluation(event: str, _args: tuple) -> None:
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
        raise OSError("Offline evaluation requires preloaded local assets")


def verify_reference_checkout(source: Path, revision: str) -> None:
    """基线必须来自单独检出的旧版源码，不能拿本次候选或本地试跑结果做基线。"""
    if (source == _SCRIPTS_DIR.parent or not (source / ".git").exists()
            or not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError("An independent checkout and full reference commit are required")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], cwd=source, text=True,
    )
    if head != revision or status.strip() or (source / "config.yaml").exists():
        raise ValueError("Reference checkout has changes or does not match the pinned commit")


def main() -> int:
    parser = argparse.ArgumentParser(description="全量运行测试集并执行自动化价格精度评分与回归门禁")
    parser.add_argument("--manifest", required=True, help="测试集 manifest.json 路径")
    parser.add_argument("--out-dir", required=True, help="输出报告 JSON、评分卡与渲染图目录")
    parser.add_argument("--budget-sec", type=float, default=2.75, help="单帧扫描预算上限（秒，默认 2.75s < 3s）")
    parser.add_argument("--mode", choices=["pve"], default="pve", help=argparse.SUPPRESS)
    parser.add_argument(
        "--state-gate-mode",
        choices=["both", "e2e", "skip"],
        default="both",
        help="状态门控模式：both=同时评测端到端 skip_state_gate=False 与 True（默认）；e2e=仅端到端；skip=仅跳过门控",
    )
    parser.add_argument("--gt-dir", type=Path, default=None, help="可选：外部 gt/*.json 目录（若 manifest 未含 gt_path）")
    parser.add_argument("--baseline", type=Path, default=None, help="发布回归所需的基线评分 JSON")
    parser.add_argument("--record-reference", help="单独运行指定旧版的完整提交号，记录对照成绩，不判定发布")
    parser.add_argument("--local-run", action="store_true", help="本地试跑；报告明确标记，不能视为回归门禁通过")
    parser.add_argument("--data-dir", type=Path, default=None, help="显式指定本地评测数据库、索引和模型目录")
    parser.add_argument(
        "--rec-model-type",
        choices=["tiny", "small", "medium"],
        default="small",
        help="PP-OCRv6 识别模型档位（用于 Step 4B-3 零训练帕累托 A/B，默认 small）",
    )
    parser.add_argument("--disable-ctc", action="store_true", help="消融开关：禁用 Step 4B-3A 混合闭集 CTC 打分")
    parser.add_argument("--disable-lab", action="store_true", help="消融开关：禁用 Step 4B-3B 对齐 Lab 重排")
    parser.add_argument(
        "--detector",
        choices=["auto", "rtmdet", "yolo", "classical"],
        default="auto",
        help="检测器选择（auto=优先 Apache-2.0 RTMDet-tiny 四类模型，否则兼容旧 YOLO/经典网格）",
    )
    parser.add_argument("--rtmdet-model", type=Path, default=None, help="可选：自定义 RTMDet-tiny ONNX 模型路径（用于 FP32 vs INT8 A/B）")
    parser.add_argument("--cold-start-check", action="store_true", help="另计管线预热前首次扫描，不含进程启动与模型加载")
    parser.add_argument("--no-renders", action="store_true", help="不写出调试框渲染图（加速纯回归评测）")
    args = parser.parse_args()

    if args.baseline is not None and not args.baseline.is_file():
        print(f"ERROR: baseline not found: {args.baseline}", file=sys.stderr)
        return 2
    if args.record_reference is not None:
        if args.baseline or args.local_run or args.state_gate_mode != "e2e" or args.data_dir is None:
            print("ERROR: reference recording requires isolated E2E inputs and no comparison", file=sys.stderr)
            return 2
        source = Path(sys.modules["tkf_price"].__file__).resolve().parents[2]
        try:
            verify_reference_checkout(source, args.record_reference)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    elif args.baseline is None and not args.local_run:
        print("ERROR: --baseline is required for regression; use --local-run for a local trial", file=sys.stderr)
        return 2
    if args.state_gate_mode == "skip" and not args.local_run:
        print("ERROR: regression requires E2E state gating; skip mode is a local trial only", file=sys.stderr)
        return 2

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    renders_dir = out_dir / "renders"
    if not args.no_renders:
        renders_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest:
        print("ERROR: manifest is empty", file=sys.stderr)
        return 1
    for entry in manifest:
        for field in ("path", "gt_path"):
            if entry.get(field) and not Path(entry[field]).is_absolute():
                entry[field] = str((manifest_path.parent / entry[field]).resolve())
    names = [entry["name"] for entry in manifest]
    if len(set(names)) != len(names):
        print("ERROR: duplicate case names in manifest", file=sys.stderr)
        return 1
    gt_by_case = load_gt_map(manifest_path=manifest_path, gt_dir=args.gt_dir)
    if not args.local_run and set(gt_by_case) != set(names):
        print("ERROR: regression requires ground truth for every manifest case, with no extra cases", file=sys.stderr)
        return 2

    # 1. 严格校验包含 shape / dtype 的像素身份。
    seen_image_ids: dict[str, str] = {}
    image_sha256: dict[str, str] = {}
    for entry in manifest:
        im = cv2.imread(entry["path"])
        if im is None:
            print(f"ERROR: cannot read image {entry['path']}", file=sys.stderr)
            return 1
        digest = image_identity(im)
        if digest in seen_image_ids:
            print(
                f"ERROR: duplicate image identity detected: {entry['name']} == {seen_image_ids[digest]}",
                file=sys.stderr,
            )
            return 1
        seen_image_ids[digest] = entry["name"]
        image_sha256[entry["name"]] = digest

    cfg = load_config() if args.local_run else load_config(DEFAULT_CONFIG_PATH)
    cfg.vision.scan_timeout_sec = args.budget_sec
    data_dir = args.data_dir.resolve() if args.data_dir is not None else cfg.data.resolved_data_dir(base_dir=Path(__file__).resolve().parent.parent)

    cfg.data.data_dir = str(data_dir)
    db = PriceDatabase(data_dir / "tarkov_prices.db")
    icon_idx = IconIndex.load(data_dir / "icon_index.npz")
    deep_idx = DeepVisualIndex.load(
        data_dir / "deep_index.npz",
        data_dir / "models" / DINOV2_MODEL_FILENAME,
    )
    ocr = OcrEngine(enabled=True, rec_model_type=args.rec_model_type,
                    models_dir=data_dir / "models" if args.data_dir is not None else None)
    ocr.warm_up()

    from tkf_price.vision.rtmdet_detector import RTMDET_MODEL_FILENAME, RtmDetGridDetector
    from tkf_price.vision.yolo_detector import YOLO_MODEL_FILENAME, YoloGridDetector

    rtmdet_det = None
    yolo_det = None
    if args.detector in ("auto", "rtmdet"):
        r_path = args.rtmdet_model or (data_dir / "models" / RTMDET_MODEL_FILENAME)
        cand_r = RtmDetGridDetector(r_path)
        if cand_r.available:
            cand_r.warm_up()
            rtmdet_det = cand_r
    if (args.detector == "yolo") or (args.detector == "auto" and rtmdet_det is None):
        y_path = data_dir / "models" / YOLO_MODEL_FILENAME
        cand_y = YoloGridDetector(y_path)
        if cand_y.available:
            cand_y.warm_up()
            yolo_det = cand_y

    active_detector = (
        f"rtmdet:{rtmdet_det.model_path.name}"
        if rtmdet_det is not None
        else (f"yolo:{yolo_det.model_path.name}" if yolo_det is not None else "classical")
    )

    if not args.local_run and (
        not icon_idx.total_indexed or not deep_idx.enabled or not deep_idx.total_indexed
        or (args.detector == "rtmdet" and rtmdet_det is None)
        or ocr.active_rec_model != f"PP-OCRv6_{args.rec_model_type}"
    ):
        print("ERROR: regression requires working indices and requested models", file=sys.stderr)
        return 2

    enable_ctc = not args.disable_ctc
    enable_lab = not args.disable_lab
    pipeline_e2e = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=icon_idx,
        deep_index=deep_idx,
        ocr=ocr,
        skip_state_gate=False,
        yolo_detector=yolo_det,
        rtmdet_detector=rtmdet_det,
        enable_ctc=enable_ctc,
        enable_lab_reranker=enable_lab,
    )
    pipeline_skip = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=icon_idx,
        deep_index=deep_idx,
        ocr=ocr,
        skip_state_gate=True,
        yolo_detector=yolo_det,
        rtmdet_detector=rtmdet_det,
        enable_ctc=enable_ctc,
        enable_lab_reranker=enable_lab,
    )
    if args.detector == "classical":
        pipeline_e2e.rtmdet_detector = None
        pipeline_e2e.yolo_detector = None
        pipeline_skip.rtmdet_detector = None
        pipeline_skip.yolo_detector = None
    elif args.detector == "yolo":
        pipeline_e2e.rtmdet_detector = None
        pipeline_skip.rtmdet_detector = None
    sd = InventoryStateDetector()

    # 可选冷启动首帧评测（在预热 CTC Trie 与 Lab 缓存前实测全新进程首帧耗时）
    cold_start_report: dict[str, Any] = {}
    warmup_entry = next((e for e in manifest if not e.get("is_negative")), manifest[0])
    first_im = cv2.imread(warmup_entry["path"])
    if args.cold_start_check and first_im is not None:
        t_cold = time.perf_counter()
        out_cold = pipeline_e2e.scan_snapshot_high_precision(first_im, max_budget_sec=args.budget_sec)
        cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 1)
        cold_start_report = {
            "case": warmup_entry["name"],
            "shape": [first_im.shape[1], first_im.shape[0]],
            "elapsed_ms": cold_ms,
            "stage_ms": dict(out_cold.stage_ms),
            "circuit_breakers": dict(out_cold.circuit_breakers),
        }
        print(f"COLD_START {warmup_entry['name']}: {cold_ms:.1f}ms stages={out_cold.stage_ms}", flush=True)

    # 预热 ONNX 运行时与 CTC Trie（双管线均预热，模拟 main.py 后台 _warm_models 完成后的稳态）
    if enable_ctc:
        pipeline_e2e._get_ctc_scorer()
        pipeline_skip._ctc_scorer = pipeline_e2e._ctc_scorer
        pipeline_skip._ctc_db_token = pipeline_e2e._ctc_db_token
        pipeline_skip._ctc_init_attempted = True
    if first_im is not None:
        pipeline_e2e.scan_snapshot_high_precision(first_im, max_budget_sec=args.budget_sec)
        pipeline_skip.scan_snapshot_high_precision(first_im, max_budget_sec=args.budget_sec)

    report: dict[str, dict[str, Any]] = {}
    tier_stats: dict[str, dict[str, float]] = {}

    for idx, entry in enumerate(manifest, 1):
        name = entry["name"]
        tier = entry["tier"]
        im = cv2.imread(entry["path"])
        h, w = im.shape[:2]

        sd_new = bool(sd.detect_raw(im, already_active=False))
        sd_act = bool(sd.detect_raw(im, already_active=True))

        out_e2e: FrameOutput | None = None
        out_skip: FrameOutput | None = None
        elapsed_ms = 0.0
        e2e_elapsed_ms = 0.0

        if args.state_gate_mode in ("both", "e2e"):
            pipeline_e2e.state_detector.reset()
            t0 = time.perf_counter()
            out_e2e = pipeline_e2e.scan_snapshot_high_precision(im, max_budget_sec=args.budget_sec)
            e2e_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if args.state_gate_mode in ("skip", "both"):
            # 门控会占用扫描预算并可能复用预检结果。即使放行也要独立测量裸管线。
            t0 = time.perf_counter()
            out_skip = pipeline_skip.scan_snapshot_high_precision(im, max_budget_sec=args.budget_sec)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        else:
            assert out_e2e is not None
            out_skip = out_e2e
            elapsed_ms = e2e_elapsed_ms

        assert out_skip is not None
        render_out = out_e2e if (args.state_gate_mode == "e2e" and out_e2e is not None) else out_skip
        render_path_str = ""
        if not args.no_renders:
            render_name = f"{idx:02d}_{name}"
            render_path = renders_dir / render_name
            ann = render_tags_on_bgr(im, render_out.tags, cfg.display, cell_px=render_out.cell_px, debug_boxes=True)
            cv2.imwrite(str(render_path), ann)
            render_path_str = str(render_path)

        items_skip_dump = _dump_items(out_skip)
        items_e2e_dump = _dump_items(out_e2e) if out_e2e is not None else items_skip_dump

        det_n = len(out_skip.results)
        tag_n = len(out_skip.tags)
        e2e_tag_n = len(out_e2e.tags) if out_e2e is not None else tag_n
        e2e_open = bool(out_e2e.inventory_open) if out_e2e is not None else True
        unt_n = max(0, det_n - tag_n)
        low_n = sum(1 for r in out_skip.results if r.is_low_confidence)

        report[name] = {
            "index": idx,
            "tier": tier,
            "tags_meta": entry.get("tags", []),
            "render_path": render_path_str,
            "raw_path": entry["path"],
            "shape": [w, h],
            "cell_px": round(float(out_skip.cell_px), 2),
            "state_det": [sd_new, sd_act],
            "e2e_inventory_open": e2e_open,
            "e2e_elapsed_ms": e2e_elapsed_ms,
            "e2e_stage_ms": dict(out_e2e.stage_ms) if out_e2e is not None else {},
            "e2e_circuit_breakers": dict(out_e2e.circuit_breakers) if out_e2e is not None else {},
            "e2e_tagged_count": e2e_tag_n,
            "elapsed_ms": elapsed_ms,
            "stage_ms": dict(out_skip.stage_ms),
            "circuit_breakers": dict(out_skip.circuit_breakers),
            "detected_cells": det_n,
            "tagged_count": tag_n,
            "untagged_detected_cells": unt_n,
            "low_conf_tags": low_n,
            "items": items_skip_dump,
            "items_e2e": items_e2e_dump,
        }

        st = tier_stats.setdefault(
            tier,
            {"cases": 0, "det": 0, "tag": 0, "e2e_tag": 0, "max_ms": 0.0, "sd_act_true": 0, "e2e_open": 0},
        )
        st["cases"] += 1
        st["det"] += det_n
        st["tag"] += tag_n
        st["e2e_tag"] += e2e_tag_n
        st["max_ms"] = max(st["max_ms"], elapsed_ms)
        st["sd_act_true"] += int(sd_act)
        st["e2e_open"] += int(e2e_open)

        print(
            f"{idx:>2} [{tier[:8]:<8}] {name:<44} {w}x{h:<4} cpx={out_skip.cell_px:<5.2f} "
            f"sd=({int(sd_new)},{int(sd_act)}) e2e={int(e2e_open)} det={det_n:<3} "
            f"tag={tag_n:<3} e2e_tag={e2e_tag_n:<3} ms={elapsed_ms:>6.1f}",
            flush=True,
        )

    # 2. 自动选取当前 manifest 中最密集的 3 张正样本执行 3 次重复确定性与稳态延迟校验
    repeat_report: dict[str, dict[str, Any]] = {}
    neg_names = {e["name"] for e in manifest if e.get("is_negative")}
    dense_candidates = sorted(
        (
            (name, info)
            for name, info in report.items()
            if name not in neg_names and info.get("detected_cells", 0) > 0
        ),
        key=lambda kv: (int(kv[1].get("detected_cells", 0)), float(kv[1].get("elapsed_ms", 0.0))),
        reverse=True,
    )
    for target_name, _info in dense_candidates[:3]:
        im = cv2.imread(report[target_name]["raw_path"])
        main_tag = int(report[target_name].get("e2e_tagged_count", report[target_name].get("tagged_count", 0)))
        main_uids = sorted(
            (int(it["x"]) // 8, int(it["y"]) // 8, str(it["uid"]))
            for it in report[target_name].get("items_e2e", [])
            if it.get("tagged")
        )
        runs = []
        uid_diffs = []
        for _ in range(3):
            pipeline_e2e.state_detector.reset()
            t0 = time.perf_counter()
            out = pipeline_e2e.scan_snapshot_high_precision(im, max_budget_sec=args.budget_sec)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            stk_gt1 = sum(
                1
                for r in out.results
                if r.item is not None and not r.is_low_confidence and r.stack_count > 1
            )
            # 价签总数相同也可能换了物品或金额，保留每次实际显示的明细供复核。
            displayed = [item for item in _dump_items(out) if item["tagged"]]
            run_uids = sorted(
                (int(item["x"]) // 8, int(item["y"]) // 8, str(item["uid"]))
                for item in displayed
            )
            uid_diffs.append(len(set(main_uids).symmetric_difference(set(run_uids))))
            runs.append({
                "det": len(out.results), "tag": len(out.tags), "stk_gt1": stk_gt1, "ms": ms,
                "displayed": displayed, "circuit_breakers": dict(out.circuit_breakers),
                "stage_ms": dict(out.stage_ms),
            })
        tags_seq = [r["tag"] for r in runs]
        tags_with_main = [main_tag, *tags_seq]
        stk_seq = [r["stk_gt1"] for r in runs]
        ms_seq = [r["ms"] for r in runs]
        ms_sorted = sorted(ms_seq)
        repeat_report[target_name] = {
            "main_tag": main_tag,
            "runs": runs,
            "tag_spread": max(tags_seq) - min(tags_seq),
            "tag_spread_including_main": max(tags_with_main) - min(tags_with_main),
            "max_uid_diff_vs_main": max(uid_diffs) if uid_diffs else 0,
            "stk_spread": max(stk_seq) - min(stk_seq),
            "median_ms": ms_sorted[len(ms_sorted) // 2],
            "max_ms": max(ms_seq),
        }
        print(
            f"REPEAT {target_name}: main={main_tag} tags={tags_seq} "
            f"(spread={max(tags_with_main)-min(tags_with_main)}, uid_diff={max(uid_diffs)}), "
            f"stk>1={stk_seq} (spread={max(stk_seq)-min(stk_seq)}), ms={ms_seq}",
            flush=True,
        )

    git_commit = ""
    repo_root = str(Path(__file__).resolve().parent.parent)
    for git_bin in ("git", r"C:\Program Files\Git\cmd\git.exe"):
        try:
            head_sha = subprocess.check_output(
                [git_bin, "rev-parse", "--short", "HEAD"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if head_sha:
                dirty = subprocess.check_output(
                    [git_bin, "status", "--porcelain"],
                    cwd=repo_root,
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                git_commit = f"{head_sha}-dirty" if dirty else head_sha
                break
        except Exception:
            continue
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:16]

    runtime = {"system": platform.system(), "release": platform.release(),
               "arch": platform.machine(), "logical_cpus": os.cpu_count(), "python": platform.python_version()}
    print("EVALUATION HOST", json.dumps(runtime))
    summary = {
        "run_kind": "local_trial" if args.local_run else "regression",
        "dataset_image_sha256": image_sha256,
        "image_identity_version": IMAGE_IDENTITY_VERSION,
        "provenance": {
            "runtime": runtime,
            "git_commit": args.record_reference or git_commit,
            "evaluator_commit": git_commit,
            "reference_commit": args.record_reference,
            "db_mode": "pve",
            "requested_rec_model_type": args.rec_model_type,
            "active_rec_model_type": getattr(ocr, "active_rec_model", ""),
            "active_detector": active_detector,
            "icon_indexed": icon_idx.total_indexed,
            "deep_indexed": deep_idx.total_indexed,
            "deep_enabled": deep_idx.enabled,
            "enable_ctc": enable_ctc,
            "enable_lab_reranker": enable_lab,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha256,
        },
        "budget_sec": args.budget_sec,
        "state_gate_mode": args.state_gate_mode,
        "total_cases": len(manifest),
        "cold_start": cold_start_report,
        "tier_stats": tier_stats,
        "repeatability": repeat_report,
        "cases": report,
    }
    (out_dir / "all_cases_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== TIER SUMMARY ===")
    for t, st in tier_stats.items():
        print(
            f"  {t:<24} cases={int(st['cases']):<2} det={int(st['det']):<4} "
            f"tag={int(st['tag']):<4} e2e_tag={int(st['e2e_tag']):<4} "
            f"max_ms={st['max_ms']:.1f} e2e_open={int(st['e2e_open'])}/{int(st['cases'])}"
        )

    # 3. 自动价格导向真值评分（当 manifest 含 gt_path 或提供 --gt-dir）
    exit_code = 0
    if gt_by_case:
        score_e2e = score_report(summary, gt_by_case, use_e2e_predictions=True)
        score_skip = score_report(summary, gt_by_case, use_e2e_predictions=False)
        for score in (score_e2e, score_skip):
            score["run_kind"] = summary["run_kind"]
        (out_dir / "price_score_e2e.json").write_text(
            json.dumps(score_e2e, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "price_score_skip.json").write_text(
            json.dumps(score_skip, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        primary_score = score_skip if args.state_gate_mode == "skip" else score_e2e
        print("\n" + format_scorecard(primary_score))

        if args.record_reference:
            if (primary_score["dataset"]["source_validation_errors"]
                    or not primary_score["primary"]["coverage"] or not primary_score["negative_frames"]["total"]):
                print("ERROR: incomplete reference measurement", file=sys.stderr)
                return 2
            print(f"REFERENCE ONLY: {args.record_reference}. No release decision.")

        if args.baseline is not None:
            base_score = json.loads(args.baseline.read_text(encoding="utf-8"))
            gate = compare_reports(base_score, primary_score)
            (out_dir / "regression_gate.json").write_text(
                json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print("\n=== CI REGRESSION GATE ===")
            print(json.dumps(gate, ensure_ascii=False, indent=2))
            if not gate["passed"]:
                exit_code = 2
    elif args.baseline is not None:
        print("ERROR: no ground truth available for regression", file=sys.stderr)
        exit_code = 2
    if args.local_run:
        print("LOCAL TRIAL ONLY: this run is not a passing regression gate")
    return exit_code


if __name__ == "__main__":
    sys.addaudithook(_offline_evaluation)
    raise SystemExit(main())
