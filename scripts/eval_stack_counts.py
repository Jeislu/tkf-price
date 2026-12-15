"""Offline synthetic quantity OCR and F2 amount diagnostic; no real-image accuracy claim."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/stack_counts/manifest.json"
MODEL_SHA256 = {
    "ch_PP-OCRv4_det_mobile.onnx": "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
    "PP-OCRv6_rec_small.onnx": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
}
SOURCE_FILES = (
    "src/tkf_price/vision/ocr_engine.py", "src/tkf_price/data/pricing.py",
    "src/tkf_price/models.py", "src/tkf_price/config.py",
)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_hash(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def deny_network() -> None:
    def denied(*args, **kwargs):
        raise RuntimeError("Quantity diagnostic forbids network/DNS access")

    socket.create_connection = denied
    socket.getaddrinfo = denied
    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    socket.socket.sendto = denied


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["schema"] != 1 or manifest["fonts"] != ["sans", "mono"]:
        raise ValueError("Unsupported quantity manifest")
    cases = manifest["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Empty or duplicate quantity cases")
    for case in cases:
        if not 1 <= case["quantity"] <= case["maximum"]:
            raise ValueError(f"Out-of-range truth: {case['id']}")
        if case["unit_price"] <= 0 or case["total_price"] != case["unit_price"] * case["quantity"]:
            raise ValueError(f"Inconsistent independent amount truth: {case['id']}")
    return manifest


def case_inventory(manifest: dict) -> list[str]:
    return [f"{scale}_{font}_{style}_{case['id']}"
            for scale in manifest["scales"] for font in manifest["fonts"]
            for style in manifest["styles"] for case in manifest["cases"]]


def render_case(case: dict, scale: float, font_path: Path, style: str, seed: int):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    # Generic flat patch and typography only; no screenshot or game asset.
    side = round(63 * scale)
    image = Image.new("RGB", (side, side), (28, 25, 22))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(font_path), max(9, round(10.5 * scale)))
    text = case["text"]
    if text:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        inset = max(3, round(3.5 * scale))
        x, y = side - (right - left) - inset, side - (bottom - top) - inset - top
        if x < 0:
            raise ValueError(f"Quantity text does not fit: {case['id']}")
        draw.text((x + 1, y + 1), text, font=font, fill=(6, 8, 10))
        draw.text((x, y), text, font=font, fill=(214, 218, 220))
        if style == "dim_blur" and case.get("dim_leading"):
            # Dim the first glyph, leaving its semantic truth and position unchanged.
            first_w = max(1, round(draw.textlength(text[:1], font=font)))
            patch = image.crop((x, y + top, x + first_w, y + bottom))
            background = Image.new("RGB", patch.size, (28, 25, 22))
            image.paste(Image.blend(background, patch, 0.65), (x, y + top))
    if case["condition"] == "non_text_mark":
        points = [(side - round(18 * scale), side - round(10 * scale)),
                  (side - round(13 * scale), side - round(5 * scale)),
                  (side - round(5 * scale), side - round(15 * scale))]
        draw.line(points, fill=(214, 218, 220), width=max(1, round(scale)))
    array = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    if style == "dim_blur":
        array = cv2.GaussianBlur(array, (3, 3), 0.45 * scale)
        noise = np.random.default_rng(seed).normal(0, 0.7, array.shape)
        array = np.clip(array.astype(np.float32) * 0.78 + noise, 0, 255).astype(np.uint8)
    elif style != "clean":
        raise ValueError(f"Unsupported appearance: {style}")
    return array


def f2_evidence(quantity: int, case: dict) -> dict:
    """Real pricing/summary functions, with an explicit synthetic unit-price fixture."""
    from tkf_price.config import DisplayConfig
    from tkf_price.data.pricing import (
        build_overlay_tag,
        build_scan_history_entry,
        compute_region_summaries,
        tag_reminder,
    )
    from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult

    cfg = DisplayConfig(min_display_price=1, show_pickup_advice=False)
    item = ItemRecord(uid="synthetic-supply", name="普通物资", short_name="物资",
                      stack_max_size=case["maximum"], best_price=case["unit_price"],
                      best_source=PriceSource.TRADER, tags=["noFlea"])
    cell = GridCellBox(0, 0, 63, 63, 1, 1)
    result = RecognitionResult(cell, item, 0.99, False, "icon", stack_count=quantity)
    tag = build_overlay_tag(result, cfg)
    if tag is None:
        raise RuntimeError("Synthetic positive-price F2 tag was suppressed")
    regions = compute_region_summaries([tag], [(0, 0, 126, 126, 2, 2)], cfg, min_items=1)
    history = build_scan_history_entry([tag], regions, elapsed_ms=0, timestamp="00:00:00")
    if len(regions) != 1 or history is None or len(history.items) != 1:
        raise RuntimeError("Synthetic F2 summary unexpectedly absent")
    return {"quantity": tag.stack_count, "unit_price": tag.unit_price,
            "total_price": tag.price, "price_text": tag.price_text,
            "reminder": tag_reminder(tag), "tier": tag.tier.value,
            "region_total": regions[0].total_price, "history_total": history.total_price,
            "history_quantity": history.items[0].stack_count}


def f2_correct(row: dict) -> bool:
    expected, actual = row["truth"], row["f2"]
    reminder = f"×{expected['quantity']}" if expected["quantity"] > 1 else ""
    return (actual["quantity"] == actual["history_quantity"] == expected["quantity"]
            and actual["unit_price"] == expected["unit_price"]
            and actual["total_price"] == actual["region_total"] == actual["history_total"]
            == expected["total_price"] and actual["price_text"] == expected["price_text"]
            and actual["reminder"] == reminder)


def quantity_metrics(rows: list[dict]) -> dict:
    multi = [row for row in rows if row["truth"]["quantity"] > 1]
    single = [row for row in rows if row["truth"]["quantity"] == 1]
    return {
        "cases": len(rows),
        "exact": sum(row["actual"] == row["truth"]["quantity"] for row in rows),
        "multi_cases": len(multi),
        "multi_exact": sum(row["actual"] == row["truth"]["quantity"] for row in multi),
        "missed_multi_as_one": sum(row["actual"] == 1 for row in multi),
        "wrong_multi": sum(row["actual"] > 1 and row["actual"] != row["truth"]["quantity"]
                           for row in multi),
        "single_or_negative_cases": len(single),
        "false_stack": sum(row["actual"] > 1 for row in single),
        "at_least_5x_quantity_error": sum(max(row["actual"], row["truth"]["quantity"])
            >= 5 * min(row["actual"], row["truth"]["quantity"]) for row in rows),
        "f2_errors": sum(not f2_correct(row) for row in rows),
    }


def summarize(rows: list[dict]) -> dict:
    groups = {field: {value: quantity_metrics([row for row in rows if row[field] == value])
                     for value in sorted({row[field] for row in rows})}
              for field in ("branch", "condition", "scale", "font", "style")}
    return {"all": quantity_metrics(rows), "groups": groups}


def run(args: argparse.Namespace) -> None:
    deny_network()
    repo, models, out = args.repo.resolve(), args.models.resolve(), args.out.resolve()
    if out.exists():
        raise RuntimeError("Output must be new; preserve prior failures and evidence")
    out.mkdir(parents=True)
    (out / "samples").mkdir()
    manifest = load_manifest(args.manifest)
    save_json(out / "manifest.json", manifest)
    fonts = {"sans": args.font_sans.resolve(), "mono": args.font_mono.resolve()}
    font_info = {name: {"sha256": sha_file(path)} for name, path in fonts.items()}
    if font_info["sans"] == font_info["mono"]:
        raise ValueError("Use two distinct font files")
    hashes = {name: sha_file(models / name) for name in MODEL_SHA256}
    if hashes != MODEL_SHA256:
        raise RuntimeError("Exact local OCR models missing or checksum mismatch")
    source_hashes = {rel: sha_file(repo / rel) for rel in SOURCE_FILES}
    sys.path.insert(0, str(repo / "src"))
    import cv2
    import numpy as np

    import tkf_price.vision.ocr_engine as ocr_module

    if Path(ocr_module.__file__).resolve() != repo / "src/tkf_price/vision/ocr_engine.py":
        raise RuntimeError("Wrong repository source imported")
    engine = ocr_module.OcrEngine(enabled=True, models_dir=models, rec_model_type="small")
    start = time.perf_counter()
    loaded = engine._ensure_loaded()
    if loaded is None or engine.active_rec_model != "PP-OCRv6_small":
        raise RuntimeError("Exact local recognizer failed; fallback is not accepted")
    for attr, name in (("text_rec", "PP-OCRv6_rec_small.onnx"),
                       ("text_det", "ch_PP-OCRv4_det_mobile.onnx")):
        session = getattr(loaded, attr).session.session
        if (Path(session._model_path).resolve() != models / name
                or session.get_providers() != ["CPUExecutionProvider"]):
            raise RuntimeError("Unexpected OCR model or execution provider")
    init_ms = (time.perf_counter() - start) * 1000
    trace = []
    rec_original, det_original = engine._run_rec_only, engine._run_ocr

    def rec_traced(image):
        text, confidence = rec_original(image)
        trace.append({"path": "rec", "text": text, "confidence": float(confidence),
                      "input_shape": list(image.shape),
                      "input_sha256": hashlib.sha256(image.tobytes()).hexdigest()})
        return text, confidence

    def det_traced(image):
        lines = det_original(image)
        trace.append({"path": "det_rec", "lines": [
            {"text": text, "confidence": float(confidence)} for _, text, confidence in lines],
            "input_shape": list(image.shape),
            "input_sha256": hashlib.sha256(image.tobytes()).hexdigest()})
        return lines

    engine._run_rec_only, engine._run_ocr = rec_traced, det_traced
    rows = []
    for scale_name, scale in manifest["scales"].items():
        for font, font_path in fonts.items():
            for style in manifest["styles"]:
                for case in manifest["cases"]:
                    case_id = f"{scale_name}_{font}_{style}_{case['id']}"
                    seed = int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)
                    image = render_case(case, scale, font_path, style, seed)
                    sample = out / "samples" / f"{case_id}.png"
                    if not cv2.imwrite(str(sample), image):
                        raise RuntimeError(f"Unable to write {sample}")
                    trace.clear()
                    start = time.perf_counter()
                    actual = engine.read_stack_count(image.copy(), max_stack=case["maximum"])
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    if type(actual) is not int or not 1 <= actual <= case["maximum"]:
                        raise RuntimeError(f"Invalid quantity: {case_id}={actual!r}")
                    row = {"id": case_id, "truth": case, "actual": actual,
                           "scale": scale_name, "font": font, "style": style,
                           "branch": "currency" if case["maximum"] >= 1000 else "ordinary",
                           "condition": case["condition"], "elapsed_ms": elapsed_ms,
                           "image_sha256": sha_file(sample), "trace": list(trace),
                           "f2": f2_evidence(actual, case)}
                    rows.append(row)
                    with (out / "cases.jsonl").open("a", encoding="utf-8") as file:
                        file.write(json.dumps(row, ensure_ascii=False) + "\n")
    if source_hashes != {rel: sha_file(repo / rel) for rel in SOURCE_FILES}:
        raise RuntimeError("Source changed during run; discard comparison, preserve evidence")
    latency = [row["elapsed_ms"] for row in rows]
    report = {"schema": 1, "scope": manifest["scope"], "status": "complete",
              "source_sha256": source_hashes, "script_sha256": sha_file(Path(__file__)),
              "manifest_sha256": stable_hash(manifest), "rows_sha256": stable_hash(rows),
              "models": hashes, "fonts": font_info, "python": sys.version,
              "platform": platform.platform(), "cpu_count": os.cpu_count(),
              "packages": {name: importlib.metadata.version(name) for name in
                  ("rapidocr", "onnxruntime", "Pillow", "numpy", "opencv-python-headless")},
              "initialization_ms": init_ms, "quantity_latency_ms": {
                  "p50": float(np.percentile(latency, 50)),
                  "p95": float(np.percentile(latency, 95)), "max": max(latency)},
              "summary": summarize(rows)}
    save_json(out / "report.json", report)
    print(json.dumps({"out": str(out), "summary": report["summary"]["all"]}))


def read_evidence(directory: Path) -> tuple[dict, list[dict]]:
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    manifest = load_manifest(directory / "manifest.json")
    rows = [json.loads(line) for line in
            (directory / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    if (report["status"] != "complete" or [row["id"] for row in rows] != case_inventory(manifest)
            or report["manifest_sha256"] != stable_hash(manifest)
            or report["rows_sha256"] != stable_hash(rows) or report["summary"] != summarize(rows)):
        raise ValueError("Incomplete or inconsistent diagnostic evidence")
    specs = {f"{scale}_{font}_{style}_{case['id']}": case
             for scale in manifest["scales"] for font in manifest["fonts"]
             for style in manifest["styles"] for case in manifest["cases"]}
    for row in rows:
        if (row["truth"] != specs[row["id"]]
                or type(row["actual"]) is not int or not 1 <= row["actual"] <= row["truth"]["maximum"]
                or sha_file(directory / "samples" / f"{row['id']}.png") != row["image_sha256"]):
            raise ValueError(f"Invalid raw quantity evidence: {row['id']}")
    return report, rows


def paired_changes(old: list[dict], new: list[dict]) -> dict:
    if [row["id"] for row in old] != [row["id"] for row in new]:
        raise ValueError("Mismatched sample inventory")
    regressions, improvements, worsened = [], [], []
    for before, after in zip(old, new, strict=True):
        if (before["truth"], before["image_sha256"]) != (after["truth"], after["image_sha256"]):
            raise ValueError("Paired images or independent truth changed")
        expected = before["truth"]["quantity"]
        was_ok, now_ok = before["actual"] == expected, after["actual"] == expected
        if was_ok != now_ok:
            (improvements if now_ok else regressions).append(after["id"])
        # Integer cross multiplication checks even changes from one wrong value to another.
        if max(after["actual"], expected) * min(before["actual"], expected) > (
                max(before["actual"], expected) * min(after["actual"], expected)):
            worsened.append(after["id"])
        if f2_correct(before) and not f2_correct(after) and after["id"] not in regressions:
            regressions.append(after["id"])
    return {"regressions": regressions, "improvements": improvements,
            "worsened_quantity_errors": worsened,
            "paired_nonregression_gate": "pass" if not regressions and not worsened else "fail"}


def compare(args: argparse.Namespace) -> None:
    base, old = read_evidence(args.baseline)
    candidate, new = read_evidence(args.candidate)
    for field in ("schema", "scope", "script_sha256", "manifest_sha256", "models", "fonts",
                  "packages", "platform", "python", "cpu_count"):
        if base[field] != candidate[field]:
            raise ValueError(f"Comparison invalid: different {field}")
    result = {"baseline": summarize(old), "candidate": summarize(new), **paired_changes(old, new)}
    if args.out.exists():
        raise RuntimeError("Refusing to overwrite comparison evidence")
    save_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["paired_nonregression_gate"] != "pass":
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--repo", type=Path, default=ROOT)
    execute.add_argument("--manifest", type=Path, default=MANIFEST)
    execute.add_argument("--models", type=Path, required=True)
    execute.add_argument("--font-sans", type=Path, required=True)
    execute.add_argument("--font-mono", type=Path, required=True)
    execute.add_argument("--out", type=Path, required=True)
    execute.set_defaults(handler=run)
    paired = commands.add_parser("compare")
    paired.add_argument("--baseline", type=Path, required=True)
    paired.add_argument("--candidate", type=Path, required=True)
    paired.add_argument("--out", type=Path, required=True)
    paired.set_defaults(handler=compare)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
