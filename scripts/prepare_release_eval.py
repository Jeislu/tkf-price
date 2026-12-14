"""Prepare a fixed PvE item catalogue, validated assets and synthetic GT in a fresh directory.

No reference scores are generated here. The release workflow records those from an
independent checkout of a pinned previous revision using the same evaluator.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import shutil
from pathlib import Path

import auto_gt_synth
import httpx
from PIL import ImageFont

from tkf_price.data.deep_embedder import DeepIndexBuilder
from tkf_price.data.icon_index import IconIndexBuilder
from tkf_price.data.model_registry import (
    DINOV2_SPEC,
    RAPIDOCR_DET_V4_SPEC,
    RAPIDOCR_REC_V6_SMALL_SPEC,
    RTMDET_4CLS_SPEC,
    ensure_model,
    verify_model_file,
)
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import ItemRecord, PriceSource

CATALOG = Path(__file__).resolve().parents[1] / "benchmarks/release/catalog.jsonl"
FONT = "NotoSansCJKsc-Regular.otf"
FONT_URL = ("https://raw.githubusercontent.com/notofonts/noto-cjk/"
            f"f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans/OTF/SimplifiedChinese/{FONT}")
FONT_SHA256 = "2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b"
MODELS = (DINOV2_SPEC, RTMDET_4CLS_SPEC, RAPIDOCR_DET_V4_SPEC, RAPIDOCR_REC_V6_SMALL_SPEC)


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def catalog(path: Path) -> tuple[list[ItemRecord], dict[str, str]]:
    items, hashes = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        uid = row["uid"]
        digest = row.pop("sha256")
        if (not re.fullmatch("[0-9a-f]{24}", uid) or uid in hashes
                or not re.fullmatch("[0-9a-f]{64}", digest) or row["trader_price_rub"] <= 0):
            raise ValueError("Invalid or duplicate release item")
        hashes[uid] = digest
        items.append(ItemRecord(
            **row, best_price=row["trader_price_rub"], best_source=PriceSource.TRADER,
            base_image_url=f"https://assets.tarkov.dev/{uid}-base-image.webp",
        ))
    if not items:
        raise ValueError("Empty reference catalogue")
    return items, hashes


def collect_assets(cache: Path, items: list[ItemRecord], hashes: dict[str, str], *, fetch: bool) -> None:
    icons = cache / "icons"
    models = cache / "models"
    font = cache / FONT
    if fetch:
        icons.mkdir(parents=True, exist_ok=True)
        if not font.exists():
            response = httpx.get(FONT_URL, timeout=90)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != FONT_SHA256:
                raise ValueError("Unexpected font download")
            font.write_bytes(response.content)
        for spec in MODELS:
            ensure_model(spec, models)
        builder = IconIndexBuilder(icons, cache / "icon_index.npz", concurrency=5, timeout_sec=25)
        asyncio.run(builder.download_missing_icons(
            items, progress_cb=lambda n, total: print(f"Public icons {n}/{total}", flush=True),
        ))
    if not font.is_file() or checksum(font) != FONT_SHA256:
        raise ValueError(f"Missing or changed {FONT}")
    for spec in MODELS:
        if not verify_model_file(models / spec.filename, spec):
            raise ValueError(f"Missing or changed {spec.filename}")
    for uid, digest in hashes.items():
        path = icons / f"{uid}.webp"
        if not path.is_file() or checksum(path) != digest:
            raise ValueError(f"Missing or changed icon {uid}")


def prepare(cache: Path, output: Path, *, fetch: bool) -> None:
    if output.exists():
        raise FileExistsError(f"Use a new evaluation directory: {output}")
    items, hashes = catalog(CATALOG)
    collect_assets(cache, items, hashes, fetch=fetch)
    data = output / "data"
    icons = data / "icons"
    models = data / "models"
    icons.mkdir(parents=True)
    models.mkdir()
    for spec in MODELS:
        shutil.copyfile(cache / "models" / spec.filename, models / spec.filename)
    for uid in hashes:
        shutil.copyfile(cache / "icons" / f"{uid}.webp", icons / f"{uid}.webp")
    db = PriceDatabase(data / "tarkov_prices.db")
    db.save_sync_payload(SyncPayload(items, "frozen-pve", 1, 1, "2026-12-14T00:00:00+00:00"))
    if {i.uid: i.best_price for i in db.all_items()} != {i.uid: i.trader_price_rub for i in items}:
        raise RuntimeError("Catalogue amounts changed")
    index, dims = IconIndexBuilder(icons, data / "icon_index.npz").build_index(db.all_items())
    db.update_dimensions(dims)
    deep = DeepIndexBuilder(icons, data / "deep_index.npz", models / DINOV2_SPEC.filename)
    features = deep.build_index(db.all_items(), dims_map=dims)
    if not features.enabled or not (features.total_indexed == index.total_indexed == len(items)):
        raise RuntimeError("Incomplete recognition indices")

    # A single verified font keeps glyphs independent of the build host.
    face = str(cache / FONT)
    font = ImageFont.truetype(face, 15)
    if len({bytes(font.getmask(ch)) for ch in "钥匙仓库物资"}) != 6:
        raise ValueError("Missing CJK glyphs")
    auto_gt_synth._FONT_CANDIDATES = auto_gt_synth._ASCII_FONT_CANDIDATES = (face,)
    auto_gt_synth._FONT_CACHE.clear()
    manifest = auto_gt_synth.build_synthetic_suite(
        output, db, icons, index, split="release", cases_per_scenario=4, seed=841723,
    )
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    for entry in entries:
        for key in ("path", "gt_path"):
            entry[key] = Path(entry[key]).relative_to(output).as_posix()
    manifest.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(entries)} frames with {len(items)} items. Catalogue SHA-256 {checksum(CATALOG)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory for checked public assets")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the release suite")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing public assets before building")
    args = parser.parse_args()
    prepare(args.cache.resolve(), args.output.resolve(), fetch=args.fetch)


if __name__ == "__main__":
    main()
