#!/usr/bin/env python3
"""全量国内中文测试集自动化评测与防作弊门禁脚本。

特性：
1. 强制像素 MD5 去重校验，严禁重复图污染汇总指标；
2. 统一走生产默认路径 `scan_snapshot_high_precision`（< 3s 精度优先模式），绝不抽样、绝不换路径；
3. 按 Tier 1 (1080p核心) / Tier 2 (新手+角标/弹窗/舔包) / Tier 3 (2K/3.5K/窗口/720p) / Tier 4 (负样本) 分层输出；
4. 自动执行密集满仓 3 次重复稳定性测试（`cn_01` / `extra_17`），暴露任何墙钟预算悬崖；
5. 全量导出带调试框渲染 PNG 与结构化 JSON，供 3-AI 独立对抗性视觉评审直接核验。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2

from tkf_price.config import load_config
from tkf_price.data.deep_embedder import DINOV2_MODEL_FILENAME, DeepVisualIndex
from tkf_price.data.icon_index import IconIndex
from tkf_price.data.price_db import PriceDatabase
from tkf_price.overlay.annotator import render_tags_on_bgr
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline
from tkf_price.vision.state_detector import InventoryStateDetector


def main() -> int:
    parser = argparse.ArgumentParser(description="全量运行国内中文测试集并导出 3-AI 对抗评审数据包")
    parser.add_argument("--manifest", required=True, help="测试集 manifest.json 路径")
    parser.add_argument("--out-dir", required=True, help="输出报告 JSON 与全量渲染图目录")
    parser.add_argument("--budget-sec", type=float, default=2.75, help="单帧扫描预算上限（秒，默认 2.75s < 3s）")
    parser.add_argument("--mode", choices=["pve", "pvp"], default="pve", help="物价模式")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)
    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest:
        print("ERROR: manifest is empty", file=sys.stderr)
        return 1

    # 1. 严格像素 MD5 去重校验
    seen_md5: dict[str, str] = {}
    for entry in manifest:
        im = cv2.imread(entry["path"])
        if im is None:
            print(f"ERROR: cannot read image {entry['path']}", file=sys.stderr)
            return 1
        md5 = hashlib.md5(im.tobytes()).hexdigest()
        if md5 in seen_md5:
            print(
                f"ERROR: duplicate pixel MD5 detected: {entry['name']} == {seen_md5[md5]}",
                file=sys.stderr,
            )
            return 1
        seen_md5[md5] = entry["name"]

    cfg = load_config()
    cfg.game.mode = args.mode
    cfg.vision.scan_timeout_sec = args.budget_sec
    data_dir = cfg.data.resolved_data_dir()

    db = PriceDatabase(data_dir / "tarkov_prices.db", mode=cfg.game.mode)
    icon_idx = IconIndex.load(data_dir / "icon_index.npz")
    deep_idx = DeepVisualIndex.load(
        data_dir / "deep_index.npz",
        data_dir / "models" / DINOV2_MODEL_FILENAME,
    )
    ocr = OcrEngine(enabled=True)
    ocr.warm_up()
    pipeline = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=icon_idx,
        deep_index=deep_idx,
        ocr=ocr,
        skip_state_gate=True,
    )
    if pipeline.yolo_detector is not None:
        pipeline.yolo_detector.warm_up()
    sd = InventoryStateDetector()

    # 预热 ONNX 运行时，避免第一张图承担冷启动开销
    first_im = cv2.imread(manifest[0]["path"])
    if first_im is not None:
        pipeline.scan_snapshot_high_precision(first_im, max_budget_sec=args.budget_sec)

    report: dict[str, dict] = {}
    tier_stats: dict[str, dict[str, float]] = {}

    for idx, entry in enumerate(manifest, 1):
        name = entry["name"]
        tier = entry["tier"]
        im = cv2.imread(entry["path"])
        h, w = im.shape[:2]

        sd_new = bool(sd.detect_raw(im, already_active=False))
        sd_act = bool(sd.detect_raw(im, already_active=True))

        t0 = time.perf_counter()
        out = pipeline.scan_snapshot_high_precision(im, max_budget_sec=args.budget_sec)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        render_name = f"{idx:02d}_{name}"
        render_path = renders_dir / render_name
        ann = render_tags_on_bgr(im, out.tags, cfg.display, cell_px=out.cell_px, debug_boxes=True)
        cv2.imwrite(str(render_path), ann)

        tag_by_xy = {(t.x, t.y, t.w, t.h): t for t in out.tags}
        items_dump = []
        for rec in out.results:
            c = rec.cell
            tag = tag_by_xy.get((c.x, c.y, c.w, c.h))
            it = rec.item
            items_dump.append(
                {
                    "x": c.x,
                    "y": c.y,
                    "w": c.w,
                    "h": c.h,
                    "cols": c.cols,
                    "rows": c.rows,
                    "name": it.name if it else "",
                    "short_name": it.short_name if it else "",
                    "price": it.best_price if it else 0,
                    "stack": rec.stack_count,
                    "price_text": tag.price_text if tag else "",
                    "is_weapon_base": bool(tag.is_weapon_base_estimate) if tag else False,
                    "tier": tag.tier.value if tag else "",
                    "is_low": bool(rec.is_low_confidence),
                    "conf": round(float(rec.confidence), 3),
                    "via": rec.matched_via,
                    "ocr": rec.ocr_text,
                    "ocr_conf": round(float(rec.ocr_conf), 3),
                    "tagged": tag is not None,
                }
            )

        det_n = len(out.results)
        tag_n = len(out.tags)
        unt_n = max(0, det_n - tag_n)
        low_n = sum(1 for r in out.results if r.is_low_confidence)

        report[name] = {
            "index": idx,
            "tier": tier,
            "tags_meta": entry.get("tags", []),
            "render_path": str(render_path),
            "raw_path": entry["path"],
            "shape": [w, h],
            "cell_px": round(float(out.cell_px), 2),
            "state_det": [sd_new, sd_act],
            "elapsed_ms": elapsed_ms,
            "stage_ms": dict(out.stage_ms),
            "circuit_breakers": dict(out.circuit_breakers),
            "detected_cells": det_n,
            "tagged_count": tag_n,
            "untagged_detected_cells": unt_n,
            "low_conf_tags": low_n,
            "items": items_dump,
        }

        st = tier_stats.setdefault(tier, {"cases": 0, "det": 0, "tag": 0, "max_ms": 0.0, "sd_act_true": 0})
        st["cases"] += 1
        st["det"] += det_n
        st["tag"] += tag_n
        st["max_ms"] = max(st["max_ms"], elapsed_ms)
        st["sd_act_true"] += int(sd_act)

        print(
            f"{idx:>2} [{tier[:5]}] {name:<44} {w}x{h:<4} cpx={out.cell_px:<5.2f} "
            f"sd=({int(sd_new)},{int(sd_act)}) det={det_n:<3} tag={tag_n:<3} unt={unt_n:<3} ms={elapsed_ms:>6.1f}",
            flush=True,
        )

    # 2. 密集满仓与多弹窗弹药箱 3 次重复确定性压力测试（含堆叠数量确定性校验！）
    repeat_report: dict[str, dict] = {}
    for target_name in (
        "cn_01_1920x1080.png",
        "extra_17_1920x1080.png",
        "beg_11_multi_ammo_popup_1728x1080.png",
    ):
        if target_name not in report:
            continue
        im = cv2.imread(report[target_name]["raw_path"])
        runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            out = pipeline.scan_snapshot_high_precision(im, max_budget_sec=args.budget_sec)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            stk_gt1 = sum(
                1
                for r in out.results
                if r.item is not None and not r.is_low_confidence and r.stack_count > 1
            )
            runs.append({"det": len(out.results), "tag": len(out.tags), "stk_gt1": stk_gt1, "ms": ms})
        tags_seq = [r["tag"] for r in runs]
        stk_seq = [r["stk_gt1"] for r in runs]
        ms_seq = [r["ms"] for r in runs]
        repeat_report[target_name] = {
            "runs": runs,
            "tag_spread": max(tags_seq) - min(tags_seq),
            "stk_spread": max(stk_seq) - min(stk_seq),
            "max_ms": max(ms_seq),
        }
        print(
            f"REPEAT {target_name}: tags={tags_seq} (spread={max(tags_seq)-min(tags_seq)}), "
            f"stk>1={stk_seq} (spread={max(stk_seq)-min(stk_seq)}), ms={ms_seq}",
            flush=True,
        )

    summary = {
        "budget_sec": args.budget_sec,
        "total_cases": len(manifest),
        "tier_stats": tier_stats,
        "repeatability": repeat_report,
        "cases": report,
    }
    (out_dir / "all_cases_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== TIER SUMMARY ===")
    for t, st in tier_stats.items():
        print(f"  {t:<24} cases={int(st['cases']):<2} det={int(st['det']):<4} tag={int(st['tag']):<4} max_ms={st['max_ms']:.1f} sd_act={int(st['sd_act_true'])}/{int(st['cases'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
