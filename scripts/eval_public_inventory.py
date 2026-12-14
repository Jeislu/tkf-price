"""Verify public fixtures offline; optionally replay local retrieval and F2 diagnostics.

Sparse, automatically agreed labels measure displayed UID matching only. These
public diagnostics are not a price benchmark, a blind test, or a release gate.
Only --fetch permits downloading missing frames from the pinned public source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cv2
import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "public_inventory"
SOURCE = "https://raw.githubusercontent.com/OatmeaILL/tarkov-mcp"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
IMAGE_IDENTITY_VERSION = "shape-dtype-pixels-v1"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def manifest_identity(raw: bytes) -> str:
    """Git may check text out with CRLF on Windows; keep its frozen identity."""
    return sha(raw.replace(b"\r\n", b"\n"))


def check(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def matches(pattern: str, value) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def integers(value, count: int) -> bool:
    return isinstance(value, list) and len(value) == count and all(type(n) is int for n in value)


def validate_header(image: dict, *, frame: bool) -> None:
    check(isinstance(image, dict), "Invalid image metadata")
    check(matches(r"[a-z0-9-]+\.png", image.get("name")), "Unsafe filename")
    check(matches(r"[a-f0-9]{64}", image.get("sha256")), "Invalid source digest")
    check(integers(image.get("size"), 2) and min(image["size"]) > 0, "Invalid image dimensions")
    check(isinstance(image.get("items"), list) and image["items"], "Empty labels")
    if frame:
        source = image.get("source")
        check(isinstance(source, str) and source.endswith(".png")
              and not any(c in source for c in "/\\\0\r\n") and source != ".png", "Bad source name")
        check(image.get("kind") in ("full", "crop"), "Invalid frame kind")


def validate_manifest(spec: dict) -> None:
    check(isinstance(spec, dict) and type(spec.get("version")) is int
          and spec["version"] == 1, "Unsupported dataset")
    check(matches(r"[0-9a-f]{40}", spec.get("revision")), "Unpinned source")
    check(isinstance(spec.get("sheet"), dict), "Missing sheet")
    check(isinstance(spec.get("frames"), list) and spec["frames"], "Empty frames")
    seen_pixels, files, sources, image_hashes = set(), set(), set(), set()
    for image in [spec["sheet"], *spec["frames"]]:
        frame = image is not spec["sheet"]
        validate_header(image, frame=frame)
        check(image["name"] not in files and image["sha256"] not in image_hashes,
              "Duplicate case or source image")
        files.add(image["name"])
        image_hashes.add(image["sha256"])
        if frame:
            check(image["source"] not in sources, "Duplicate source path")
            sources.add(image["source"])
        else:
            check(image["name"] == "cells.png", "Unexpected sheet")
        width, height = image["size"]
        boxes, source_boxes = set(), set()
        for row in image["items"]:
            check(isinstance(row, dict), "Invalid label")
            check(integers(row.get("bbox"), 4), "Invalid box")
            x, y, w, h = row["bbox"]
            check(0 <= x < x + w <= width and 0 <= y < y + h <= height, "Out-of-bounds box")
            check(matches(r"[a-f0-9]{24}", row.get("uid")), "Invalid UID")
            check(isinstance(row.get("name"), str) and row["name"].strip(), "Missing item name")
            check(matches(r"[a-f0-9]{64}", row.get("pixels")), "Invalid pixel digest")
            check(integers(row.get("grid"), 2) and min(row["grid"]) > 0, "Invalid grid")
            for field, lower in (("template", 0.56), ("margin", 0.03), ("ocr", 0.65)):
                value = row.get(field)
                check(type(value) in (int, float) and math.isfinite(value)
                      and lower <= value <= 1, f"Invalid {field} agreement")
            check(row["pixels"] not in seen_pixels and tuple(row["bbox"]) not in boxes,
                  "Duplicate label")
            seen_pixels.add(row["pixels"])
            boxes.add(tuple(row["bbox"]))
            if not frame:
                check(row.get("origin") in ("barter", "materials"), "Invalid crop origin")
                check(row["grid"] == [1, 1], "Bundled retrieval requires 1x1 cells")
                source = row.get("source")
                check(matches(r"(?:train|valid)/[A-Za-z0-9_-][A-Za-z0-9_.-]*\.jpg", source),
                      "Bad crop source path")
                check(matches(r"[a-f0-9]{64}", row.get("source_sha256")), "Invalid crop source digest")
                check(integers(row.get("source_bbox"), 4)
                      and min(row["source_bbox"][:2]) >= 0
                      and min(row["source_bbox"][2:]) > 0, "Invalid source box")
                key = source, tuple(row["source_bbox"])
                check(key not in source_boxes, "Duplicate source label")
                source_boxes.add(key)
                check(isinstance(row.get("category"), str) and row["category"].strip()
                      and type(row.get("annotation")) is int and row["annotation"] >= 0,
                      "Missing external annotation")


def decode(raw: bytes, spec: dict) -> np.ndarray:
    check(len(raw) <= MAX_IMAGE_BYTES and sha(raw) == spec["sha256"], "Source file hash mismatch")
    try:
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("Invalid image file") from exc
    check(image is not None and list(image.shape[1::-1]) == spec["size"], "Wrong image dimensions")
    return image


def cut(image: np.ndarray, item: dict) -> np.ndarray:
    x, y, w, h = item["bbox"]
    check(0 <= x < x + w <= image.shape[1] and 0 <= y < y + h <= image.shape[0], "Bad box")
    piece = image[y:y + h, x:x + w]
    digest = sha(np.asarray([w, h], dtype="<u4").tobytes() + piece.tobytes())
    check(item["pixels"] == digest, "Crop no longer matches source")
    return piece


def verify(spec: dict, raw: bytes) -> list[np.ndarray]:
    validate_manifest(spec)
    atlas = decode(raw, spec["sheet"])
    return [cut(atlas, row) for row in spec["sheet"]["items"]]


def read_frame(frame: dict, revision: str, directory: Path, *, fetch: bool) -> np.ndarray:
    validate_header(frame, frame=True)
    check(matches(r"[0-9a-f]{40}", revision), "Unpinned source")
    path = directory / frame["name"]
    check(not path.is_symlink(), "Symlinked source image")
    if path.exists():
        check(path.is_file() and path.stat().st_size <= MAX_IMAGE_BYTES, "Invalid cached source image")
        raw = path.read_bytes()
    else:
        if not fetch:
            raise FileNotFoundError(f"Missing {path.name}. Run with --fetch first.")
        url = f"{SOURCE}/{revision}/tests/samples/{quote(frame['source'], safe='')}"
        content = bytearray()
        with httpx.stream("GET", url, timeout=30.0, follow_redirects=False) as response:
            response.raise_for_status()
            check(response.status_code == 200, "Public source did not return an image")
            for block in response.iter_bytes(chunk_size=65536):
                check(len(content) + len(block) <= MAX_IMAGE_BYTES, "Image too large")
                content.extend(block)
        raw = bytes(content)
    image = decode(raw, frame)
    for item in frame["items"]:
        cut(image, item)
    if not path.exists():
        directory.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as fp:
            fp.write(raw)
    return image


def image_identity(image: np.ndarray) -> str:
    """The shape-dtype-pixels-v1 contract shared with eval_all_cases.py."""
    metadata = json.dumps({"shape": list(image.shape), "dtype": image.dtype.str},
                          sort_keys=True, separators=(",", ":")).encode("ascii")
    return sha(metadata + b"\0" + image.tobytes(order="C"))


def lookup(index, crops: list[np.ndarray], items: list[dict]) -> dict:
    """Known boxes only. Empty retrievals remain in the denominator."""
    check(len(crops) == len(items) and items, "Missing retrieval queries")
    results = index.match_batch([(im, *row["grid"]) for im, row in zip(crops, items, strict=True)], top_k=5)
    totals: dict[str, Counter] = {}
    for row, candidates in zip(items, results, strict=True):
        group = totals.setdefault(row["origin"], Counter(count=0, top1=0, top5=0))
        group["count"] += 1
        uids = [c.uid for c in candidates]
        group["top1"] += int(uids[:1] == [row["uid"]])
        group["top5"] += int(row["uid"] in uids[:5])
    return totals


def partial_score(frames: list[dict], report: dict, identities: dict) -> dict:
    """Match displayed tags one-to-one; unmatched tags are unscored on partial GT."""
    from auto_gt_scorer import greedy_iou_match

    names = {f["name"] for f in frames}
    check(names and len(names) == len(frames) and all(f["items"] for f in frames), "Empty or duplicate cases")
    cases = report.get("cases")
    check(isinstance(cases, dict) and set(cases) == names, "Missing or unexpected frame")
    check(set(identities) == names and len(set(identities.values())) == len(frames)
          and all(matches(r"[a-f0-9]{64}", v) for v in identities.values()), "Invalid expected image identities")
    check(report.get("dataset_image_sha256") == identities, "Report used different images")
    check(report.get("image_identity_version") == IMAGE_IDENTITY_VERSION, "Unsupported report image identity")
    check(type(report.get("total_cases")) is int and report["total_cases"] == len(frames), "Wrong report case count")
    check(report.get("run_kind") == "local_trial", "Public diagnostics must be a local trial")
    check(report.get("state_gate_mode") == "both", "Both F2 and ungated runs required")
    groups, details = {}, {}
    for frame in frames:
        name = frame["name"]
        case = cases[name]
        check(case.get("shape") == frame["size"] and case.get("tier") == frame["kind"], "Wrong report frame metadata")
        group = groups.setdefault(frame["kind"], {})
        detail = details.setdefault(name, {})
        for label, field, count in (("f2", "items_e2e", "e2e_tagged_count"), ("ungated", "items", "tagged_count")):
            predictions = case.get(field)
            check(isinstance(predictions, list) and all(isinstance(p, dict) and type(p.get("tagged")) is bool
                                                       for p in predictions), "Invalid display predictions")
            tagged = [p for p in predictions if p["tagged"]]
            check(type(case.get(count)) is int and len(tagged) == case[count], "Dropped or duplicated display tags")
            for p in tagged:
                box = [p.get(k) for k in ("x", "y", "w", "h")]
                check(integers(box, 4) and min(box[:2]) >= 0 and min(box[2:]) > 0
                      and isinstance(p.get("uid"), str), "Invalid display tag")
            known = frame["items"]
            matched, extra, misses = greedy_iou_match(tagged, known, iou_thresh=0.45)
            correct = sum(tagged[i]["uid"] == known[j]["uid"] for i, j, _ in matched)
            counts = dict(known=len(known), correct=correct, wrong=len(matched) - correct,
                          missed=len(misses), unscored=len(extra))
            group.setdefault(label, Counter()).update(counts)
            detail[label] = counts
    return {"by_kind": groups, "by_frame": details, "iou_threshold": 0.45}


@contextmanager
def isolated_data(data: Path, model_specs):
    """SQLite backup includes committed WAL data; all evaluator writes are temporary."""
    for asset in ("tarkov_prices.db", "icon_index.npz", "deep_index.npz"):
        check((data / asset).is_file() and (data / asset).stat().st_size > 0,
              f"Missing {asset}; prepare local assets first")
    icons = data / "icons"
    check(icons.is_dir() and not icons.is_symlink(), "Missing or symlinked icons directory")
    icon_files = []
    for path in sorted(icons.iterdir()):
        if matches(r"[a-f0-9]{24}\.webp", path.name):
            check(not path.is_symlink() and path.is_file() and path.stat().st_size > 0,
                  "Invalid or symlinked item icon")
            icon_files.append(path)
    check(icon_files, "No local item icons")
    with TemporaryDirectory(prefix="tkf-public-eval-") as temporary:
        target = Path(temporary)
        with closing(sqlite3.connect((data / "tarkov_prices.db").resolve().as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(target / "tarkov_prices.db")) as destination:
                source.backup(destination)
        for asset in ("icon_index.npz", "deep_index.npz"):
            shutil.copyfile(data / asset, target / asset)
        (target / "icons").mkdir()
        for path in icon_files:
            shutil.copyfile(path, target / "icons" / path.name)
        (target / "models").mkdir()
        for spec in model_specs:
            shutil.copyfile(data / "models" / spec.filename, target / "models" / spec.filename)
        yield target


def replay(frames, identities, cache, data, out):
    from tkf_price.data.model_registry import (
        DINOV2_SPEC,
        RAPIDOCR_DET_V4_SPEC,
        RAPIDOCR_REC_V6_SMALL_SPEC,
        RTMDET_4CLS_SPEC,
        verify_model_file,
    )

    specs = (DINOV2_SPEC, RAPIDOCR_DET_V4_SPEC, RAPIDOCR_REC_V6_SMALL_SPEC, RTMDET_4CLS_SPEC)
    for spec in specs:
        check(verify_model_file(data / "models" / spec.filename, spec), f"Missing or invalid {spec.filename}")
    out.mkdir(parents=True, exist_ok=False)
    manifest = out / "inputs.json"
    manifest.write_text(json.dumps([
        dict(name=f["name"], tier=f["kind"], path=str((cache / f["name"]).resolve()), is_negative=False)
        for f in frames
    ]), encoding="utf-8")
    # No gt_path: partial UID labels cannot activate the formal price release gate.
    with isolated_data(data, specs) as local:
        assets = [local / "tarkov_prices.db", local / "icon_index.npz", local / "deep_index.npz",
                  *(local / "icons").iterdir(),
                  *(local / "models" / spec.filename for spec in specs)]
        inputs = {path.relative_to(local).as_posix(): sha(path.read_bytes()) for path in assets}
        subprocess.run([
            sys.executable, str(ROOT / "scripts/eval_all_cases.py"), "--manifest", str(manifest),
            "--data-dir", str(local), "--out-dir", str(out), "--no-renders", "--local-run",
            "--detector", "rtmdet", "--state-gate-mode", "both", "--rec-model-type", "small",
        ], check=True)
    report = json.loads((out / "all_cases_report.json").read_text(encoding="utf-8"))
    meta = report.get("provenance", {})
    check(meta.get("active_detector") == f"rtmdet:{RTMDET_4CLS_SPEC.filename}"
          and meta.get("active_rec_model_type") == "PP-OCRv6_small", "Unexpected model fallback")
    check(all(type(meta.get(k)) is int and meta[k] > 0 for k in ("icon_indexed", "deep_indexed"))
          and meta.get("deep_enabled") is True, "Missing or disabled visual index")
    check(meta.get("db_mode") == "pve", "Unexpected database mode")
    return {**partial_score(frames, report, identities), "data_sha256": inputs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download and verify missing pinned public frames")
    parser.add_argument("--run", action="store_true", help="Run local icon retrieval and F2 diagnostics; never a release gate")
    parser.add_argument("--icons", action="store_true", help="Run only the bundled known-box retrieval benchmark")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "public_inventory")
    parser.add_argument("--out-dir", type=Path, help="New directory for --run evidence")
    args = parser.parse_args()
    raw = (BENCHMARK / "manifest.json").read_bytes()
    spec = json.loads(raw)
    crops = verify(spec, (BENCHMARK / "cells.png").read_bytes())
    sheet, frames = spec["sheet"], spec["frames"]
    summary = {
        "run_kind": "public_inventory_diagnostic", "release_gate": False,
        "manifest_sha256": manifest_identity(raw),
        "bundled_cells": len(crops),
        "frame_labels": sum(len(f["items"]) for f in frames),
        "labels_by_kind": {kind: sum(len(f["items"]) for f in frames if f["kind"] == kind)
                           for kind in ("full", "crop")},
        "frames_verified": 0, "missing_frames": [],
    }
    identities = {}
    for frame in frames:
        path = args.cache_dir / frame["name"]
        if args.fetch or args.run or path.exists() or path.is_symlink():
            image = read_frame(frame, spec["revision"], args.cache_dir, fetch=args.fetch)
            identities[frame["name"]] = image_identity(image)
        else:
            summary["missing_frames"].append(frame["name"])
    check(len(set(identities.values())) == len(identities), "Duplicate source image")
    summary["frames_verified"] = len(identities)
    if args.run or args.icons:
        from tkf_price.data.icon_index import IconIndex

        index = IconIndex.load(args.data_dir / "icon_index.npz")
        check(index.total_indexed > 0, "No local icons; prepare local assets first")
        summary["icons_indexed"] = index.total_indexed
        summary["retrieval"] = lookup(index, crops, sheet["items"])
    if args.run:
        out = args.out_dir or args.cache_dir / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        summary["partial_uid"] = replay(frames, identities, args.cache_dir, args.data_dir, out)
        (out / "public_score.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved evidence in {out}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, httpx.HTTPError, subprocess.CalledProcessError) as exc:
        print(f"Public benchmark failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
