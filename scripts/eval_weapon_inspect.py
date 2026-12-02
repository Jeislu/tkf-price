"""武器检视窗口完整改配估价与单品检视精查批量评估脚本。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from tkf_price.config import load_config
from tkf_price.data.deep_embedder import DINOV2_MODEL_FILENAME, DeepVisualIndex
from tkf_price.data.icon_index import IconIndex
from tkf_price.data.price_db import PriceDatabase
from tkf_price.overlay.annotator import render_tags_on_bgr
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 weapon & item inspect window pricing")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to weapon inspect manifest JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for renders and JSON report")
    parser.add_argument("--budget-sec", type=float, default=2.75, help="Per-frame scan budget in seconds")
    args = parser.parse_args()

    cfg = load_config()
    data_dir = cfg.data.resolved_data_dir()
    db = PriceDatabase(data_dir / "tarkov_prices.db", mode=cfg.game.mode)
    icon_index = IconIndex.load(data_dir / "icon_index.npz")
    deep_index = DeepVisualIndex.load(
        data_dir / "deep_index.npz", data_dir / "models" / DINOV2_MODEL_FILENAME
    )
    ocr = OcrEngine(enabled=True)
    pipe = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=icon_index,
        ocr=ocr,
        deep_index=deep_index,
    )
    ocr.warm_up()
    if deep_index.enabled:
        deep_index.warm_up()
    if pipe.yolo_detector is not None:
        pipe.yolo_detector.warm_up()

    out_dir: Path = args.out_dir
    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    report_cases: list[dict[str, object]] = []

    for idx, entry in enumerate(cases, start=1):
        img_path = Path(entry["path"])
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[SKIP] unreadable image: {img_path}")
            continue
        out = pipe.scan_snapshot_high_precision(img, max_budget_sec=args.budget_sec)
        ren_path = renders_dir / f"{idx:02d}_{entry['name']}"
        ren = render_tags_on_bgr(
            img,
            out.tags,
            cfg.display,
            cell_px=out.cell_px or 63.0,
            debug_boxes=True,
        )
        cv2.imwrite(str(ren_path), ren)

        weapon_tags = [t for t in out.tags if t.matched_via == "inspect_weapon"]
        mod_tags = [t for t in out.tags if t.matched_via == "inspect_mod"]
        item_tags = [t for t in out.tags if t.matched_via == "inspect_item"]
        print(
            f"{idx:2d} {entry['name']:46s} {img.shape[1]}x{img.shape[0]} "
            f"ms={out.elapsed_ms:6.1f} tags={len(out.tags):2d} "
            f"winsp={len(weapon_tags)} mods={len(mod_tags)} iitem={len(item_tags)}"
        )
        for s in out.inspect_summaries:
            kind = "WEAPON" if s.is_weapon else "ITEM"
            print(
                f"   [{kind}] box=({s.x},{s.y},{s.w}x{s.h}) title={s.title_text!r} "
                f"-> {s.base_item.name} base={s.base_price} total={s.total_price} detail={s.detail_text!r}"
            )
            for m in s.mods:
                print(
                    f"      MOD ({m.x},{m.y}) ocr={m.ocr_text!r:14s} "
                    f"-> {m.item.name} ({m.item.short_name}) price={m.price} conf={m.confidence:.3f}"
                )

        report_cases.append(
            {
                "index": idx,
                "name": entry["name"],
                "raw_path": str(img_path),
                "render_path": str(ren_path),
                "shape": [int(img.shape[1]), int(img.shape[0])],
                "elapsed_ms": round(float(out.elapsed_ms), 1),
                "total_tags": len(out.tags),
                "inspect_weapon_tags": [
                    {
                        "x": t.x,
                        "y": t.y,
                        "w": t.w,
                        "h": t.h,
                        "item_name": t.item_name,
                        "price": t.price,
                        "price_text": t.price_text,
                        "is_weapon_base_estimate": t.is_weapon_base_estimate,
                        "detail_text": t.detail_text,
                    }
                    for t in weapon_tags
                ],
                "inspect_summaries": [
                    {
                        "is_weapon": s.is_weapon,
                        "box": [s.x, s.y, s.w, s.h],
                        "title_text": s.title_text,
                        "base_item": s.base_item.name,
                        "base_price": s.base_price,
                        "total_price": s.total_price,
                        "detail_text": s.detail_text,
                        "mods": [
                            {
                                "x": m.x,
                                "y": m.y,
                                "w": m.w,
                                "h": m.h,
                                "ocr": m.ocr_text,
                                "name": m.item.name,
                                "short_name": m.item.short_name,
                                "price": m.price,
                                "conf": round(float(m.confidence), 3),
                            }
                            for m in s.mods
                        ],
                    }
                    for s in out.inspect_summaries
                ],
            }
        )

    report = {
        "budget_sec": args.budget_sec,
        "total_cases": len(report_cases),
        "cases": report_cases,
    }
    report_path = out_dir / "weapon_inspect_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {report_path}")


if __name__ == "__main__":
    main()
