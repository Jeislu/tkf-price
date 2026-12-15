# AGENTS.md — `tkf-price` Engineering Guide & Active Roadmap

This file provides repository-level context for AI coding agents and contributors continuing development (including on Windows workstations with dedicated GPUs and live *Escape from Tarkov* testing).

## 1. Project Identity & Hard Invariants

`tkf-price` is a **100% pure-screenshot** *Escape from Tarkov* (`zh` client, PvE only, standard `1080p` & `2K`) item price overlay for Windows.

**Non-negotiable invariants (NEVER violate):**
1. **100% Pure Screenshot Boundary**: Zero memory reading, zero DLL injection, zero packet sniffing, zero reading of the game's `%TEMP%` icon cache directory. Rendering uses a transparent click-through overlay with `WDA_EXCLUDEFROMCAPTURE`.
2. **Zero PyTorch / Ultralytics Runtime Dependency**: End-user runtime MUST remain pure `onnxruntime` + OpenCV + RapidOCR + PySide6. Heavy training libraries (`torch`, `ultralytics`, `mmdet`, etc.) are strictly offline training-only in separate virtualenvs, never added to `pyproject.toml`.
3. **Windows Gaming-PC Friendly (`< 3.0s` SLA, Zero Game FPS Impact)**:
   - Default runtime MUST stay on lightweight `onnxruntime` CPU EP (`intra_op_num_threads <= min(6, cores // 2)`).
   - Do **NOT** bind `onnxruntime-directml` (maintenance mode, DX12 contention) or `TensorRT-RTX` as default dependencies: small-crop dispatch overhead hurts latency and competes with the game's dGPU/DX12 queue.
   - Optional Intel `OpenVINO EP` (opt-in only, deferred until CPU hotspots & DBNet are optimized) is acceptable because it avoids the gaming dGPU.
4. **Precision-First Overlay (Price Accuracy > Raw Tag Count)**: `0 P0` (no >= 5x displayed price errors on high-value items), `0` ghost/stale tags, `0` false positives on non-inventory screens. Prefer suppressing an ambiguous visual twin over guessing a wrong price; conversely, when all plausible candidates share nearly identical prices (`±10%` & same tier), displaying the price is safe (**price-aware rejection**).
5. **Fully Automated Evaluation & Engineering Hygiene (Zero Manual Labeling)**:
   - **No human-in-the-loop labeling or manual screenshot grading**: ground-truth generation, regression evaluation, and release gating MUST be 100% automated (Synthetic GT + independent offline 3-way cross-labeled Real GT + a fresh frozen holdout set).
   - **NEVER reference specific test-case filenames/IDs in new `src/` code comments**, and **fit all thresholds / fusion weights strictly on dev / auto-GT sets** (never tune on the frozen holdout set).
6. **Open-Source License & Release Hygiene**:
   - Repository license is **MIT** (`LICENSE`). See `THIRD_PARTY_NOTICES.md` for all model licenses.
   - Current optional `yolo11n_tarkov_grid.onnx` on Release `models-v1` derives from Ultralytics AGPL-3.0 weights and is scheduled to be replaced by a genuinely **Apache-2.0** detector (**`RTMDet-tiny`** or **`D-FINE-N` COCO-only weights** or **`YOLOX-Tiny`**) in **Phase 4B-4**. **NEVER use `DEIMv2`** (non-commercial custom "DEIMv2 License"), `YOLO26`, `YOLOv10` (AGPL-3.0), `D-FINE` Objects365 weights (academic-only), or `DINOv3` (custom gated license).
   - **MANDATORY BEFORE UPLOADING ANY `.onnx` RELEASE ASSET**: Scrub `ModelProto.metadata_props` (`description`, `date`, `args`, etc.) and `doc_string` so NO local filesystem paths, usernames, hostnames, or training timestamps are embedded in the binary. Verify with a raw byte/strings scan (`0` matches for `C:\Users`, `/Users/`, `/home/`, personal names/emails) and update exact SHA-256 in `src/tkf_price/data/model_registry.py`.
   - Never commit local screenshots, `.onnx` binaries, `.db`/`.npz` caches, `.env*`, or personal/corporate metadata.

7. **PvE valuation**. With at least 20 offers, use the arithmetic mean over the 5%–10% slice of ascending individual PvE listings. Count each listing once regardless of stack size. Never infer the slice from a minimum, median or overall average. With 0–19 offers on a valid snapshot, use the latest reliable local slice (历) first, then a stable recent mean of sufficiently supplied public snapshots (估) if local evidence is insufficient. By default deduct the estimated listing fee once from the selected market or historical unit price, then use the trader price only if strictly higher or no usable quote exists. Preserve the manual switch and saved preferences. Keep one F2 amount and the scarcity warning. F5, tiers, totals and copies follow that choice. Store only observed gross prices in market history. See [the pricing rules](README.md#跳蚤市场手续费).
8. **Map location**: Keep the in-raid map hidden by default; the map hotkey opens a click-through HUD and starts location updates, with automatic raid-entry display available only by explicit opt-in. Preserve saved preferences. Keep the default 5-second interval limited to the foreground game during a confirmed raid. Never carry a manually opened HUD into another raid. Always offer an immediately switchable read-only mode with no simulated input and preserve the user's screenshots.

## 2. Historical Post-Phase-4A Baseline

Refer to `README.md` and the opening section of `docs/ROADMAP.md` for current behavior. Older performance measurements only apply to their recorded version.

Core pipeline modules:
- `src/tkf_price/vision/pipeline.py`: `HybridVisionPipeline` (hotkey `F2` high-precision snapshot scan `< 3s` + legacy auto streaming mode)
- `src/tkf_price/vision/grid_detector.py`: Classical sub-pixel grid detector + hybrid fusion with `yolo_detector.py`
- `src/tkf_price/vision/yolo_detector.py`: Pure ONNX Runtime detector (`yolo11n_tarkov_grid.onnx`, `1024×1024`)
- `src/tkf_price/vision/ocr_engine.py`: RapidOCR 3.10+ (`PP-OCRv4 Mobile Det` + `PP-OCRv6 Small Rec`, fast tight-trimmed `rec-only` inspect title reader)
- `src/tkf_price/vision/weapon_inspector.py`: Weapon inspect modded pricing & single-item inspect window valuation
- `src/tkf_price/data/tarkov_api.py` & `price_db.py` & `pricing.py`: `json.tarkov.dev` static CDN sync (ETag 304), recursive weapon legal-mod compatibility graph (565 weapons/presets), `defaultPreset` factory tie-break, `background_color`, and `last_offer_count` PvE low-liquidity guard
- `src/tkf_price/data/model_registry.py`: Streaming SHA-256 verified ONNX auto-downloader & mirror fallback
- `src/tkf_price/updater.py`: Official-GitHub-only hot-update downloader with Zip-Slip/symlink validation and scoped `Authorization` header isolation

Current proxy baseline (Mac ARM64 CPU; **Windows latency & true price-error rate MUST be re-measured on the new Automated GT suite in Step 4B-0**):
- Existing 110-case proxy suite (Dev 42 + legacy Holdout 68, **note: legacy Holdout has been inspected and is now folded into dev; no longer blind**): `0/33` neg FP, Dev `1,298` tagged (P50 `1,128ms`, Max `2,063ms`), legacy Holdout `1,173` tagged (P50 `917ms`, Max `2,276ms`).
- Weapon Inspect 5 (6 windows): `44/45` native 1080p/2K mods, `56/67` overall, `689ms–1,289ms` on Mac ARM64.
- Unit tests: `51/51` passing (`pytest`), `0` lint warnings (`ruff`).

## 3. Approved Next Evolution Direction (Direction 2: Revised Phase 4B-Full)

Read **`docs/ROADMAP.md`** in full before starting new work. Every step MUST pass non-regression on the automated GT dev suite (no manual labeling):

1. **Step 4B-0 (Automated Ground-Truth Benchmark & Price-Error Evaluator — FIRST PREREQUISITE)**: Build (a) Synthetic GT suite (`gt/*.json`, exact bbox/uid/acceptable-price set), (b) independent offline 3-way cross-labeled Real GT (heavy OCR + offline VLM + high-res icon template, explicitly tracking disagreement rate) + a **fresh frozen holdout set** from unseen sources, (c) displayed-price-error primary metric & `skip_state_gate=False` E2E CI gate.
2. **Step 4B-1 (Immediate Product P0/P1 Bugfixes + Zero-Risk CPU Hotspots)**:
   - Fix **P0**: F2 locked overlay must invalidate/clear on inventory scroll or item move (`main.py:270-308`, hash/frame-diff check every 0.45s + log exceptions instead of `except Exception: pass`).
   - Fix **P1**: `noFlea` ammoBox fallback should compute `containsItems` (`pack_qty × single_round_price`) instead of leaving `450₽`; weapon inspect should only drop `>` when all/nearly-all populated slots are verified and must not hardcode `is_low_confidence=False`; optional net flea-fee deduction (`pricing.py`); log Windows per-stage timings & budget circuit-breaker counts.
   - **CPU hotspots (`-200–350ms`)**: Bucket-level full-score caching in `price_db.match_short_name()` (100% behavior-equivalent; n-gram pre-filter only after A/B on Auto-GT) + precompute `fg_color_stats` in `icon_index.npz`.
3. **Step 4B-2 (Scroll-Clipped Edge Recovery + `background_color` Soft Feature + Weapon Factory Prior)**: Recover viewport-clipped cells with unique high-confidence OCR, wire `background_color` as a calibrated soft feature/white-balance anchor (never hard filter), refine SPEAR factory-part tie-breaking.
4. **Step 4B-3 (Hybrid Closed-Vocab CTC Scoring + Zero-Training Aligned Lab Pixel Residual Reranking)**:
   - Run **sliced Trie-CTC (`0.36ms`) -> exact CTC forward log-likelihood + top-1/top-2 margin** over the merged top-K text+visual shortlist on **every visual-twin / numbered-key / ammo / card cell and any non-locked cell** (catches confident 1-char errors like `San.306 vs San.308` without looping exact CTC over 2,500 items per cell!).
   - Add zero-training **aligned Lab pixel residual** top-K reranking for color/variant twins (Tarkov icons are exact 2D renders).
   - Optionally A/B test `PP-OCRv6 tiny` (Wave 1) / `PP-OCRv6 medium` (low-conf fallback) on Auto-GT.
5. **Step 4B-4 (Calibrated Fusion Layer + Price-Aware Rejection + Split `pipeline.py`)**:
   - Modularize 3,084-line `pipeline.py` (splitting 1,115-line `_fuse_visual_and_shortname`) into `precision_guards.py` (hard deterministic safety invariants), `fusion_matcher.py` (calibrated Logistic Regression / small GBDT fitted on Auto-GT dev, honoring `config.default.yaml` thresholds), and `inspect_graph.py`.
   - Implement **price-aware rejection**: display when all plausible candidates fall within `±10%` price & same value tier; suppress otherwise.
6. **Step 4B-5 (Pure Apache-2.0 Detector + `shortname_text` Class + Retire Hot-Path Classic Grid)**:
   - Benchmark & train **`RTMDet-tiny`** (OpenMMLab, Apache-2.0) or **`D-FINE-N`** (Apache-2.0 **COCO weights only**) on 15k–20k synthetic frames + strictly isolated auto-pseudo-labeled real frames.
   - Add **`shortname_text` class** so the single detector pass locates tight shortName crops directly for `rec-only`, structurally eliminating most Wave 2/3 DBNet latency (`287–816ms`, DBNet kept as fallback only).
   - Benchmark static INT8 quantization empirically on the new detector; retire hot-path classical `grid_detector.py` (keep only `~8ms` axis line-snap + no-model fallback).
7. **Step 4B-6 (Data-Driven Model Endgame — Gated by Residual Auto-GT Errors)**:
   - Run a **1-day linear probe** on frozen `DINOv2-Small` (LVD-142M, Apache-2.0) first to measure whether color separability even exists in its features; if aligned Lab residual isn't sufficient, train **`MobileNetV4-Conv-S`** via metric learning to **replace** DINOv2 (cutting `130–420ms` CPU cost; **do NOT use `ConvNeXt-Tiny` per-cell on CPU**).
   - Only fine-tune OCR (`PP-OCRv6 Small` / `OpenOCR RepSVTR`, Apache-2.0) if residual OCR errors after Step 4B-3 justify it.
   - Optional Release-tag SHA-256 hot-updater, `weapon_mod_slot` 4th detector class, opt-in Intel `OpenVINO EP`, and quest/hideout tags.

## 4. Verified Technical Traps & Caution Boundaries

- **Hard License Bans**: **NEVER** use **`DEIMv2`** (custom non-commercial "DEIMv2 License"), **`D-FINE` Objects365 weights** (academic-only), **`DINOv3`** (custom gated license), **`YOLO26`**, or **`YOLOv10`** (AGPL-3.0).
- **Hard Architecture Bans**: **NEVER** introduce local VLM / VLM-OCR (`Qwen2.5/3-VL`, `PaddleOCR-VL`, `LightOnOCR`, `DeepSeek-OCR`, `Florence-2`) into the live `< 3s` CPU runtime (offline auto-labeling only!); **NEVER** bind `DirectML` or `TensorRT-RTX` as default Windows dependencies; **NEVER** run `ConvNeXt-Tiny` per-cell on CPU; **NEVER** use `PP-OCRv5 Server Rec` (81MB, 4.3× slower, drops keycards) or raise RapidOCR CPU `rec_batch_num` to 16/32 (23% slower).
- **Deferred Pending Empirical Benchmark (NOT permanent bans)**:
  - **`PP-OCRv6 Small Det`**: Currently deferred because it dropped 43% of boxes (`13/24` vs `23/24`) on our 24-cell dark-UI stitch test; re-test on the full Auto-GT suite before ever replacing `PP-OCRv4 Mobile Det`.
  - **ORT INT8 quantization**: Dynamic INT8 is ineffective on Conv-heavy OCR/detectors (`51%–70%` Conv), and uncalibrated static INT8 risks tiny-CJK degradation; however, **calibrated static QDQ INT8 SHOULD be empirically benchmarked on the new Step 4B-5 Apache-2.0 detector** (comparing AP & Windows CPU latency).
- **Data sources**. Prefer the static `json.tarkov.dev/pve/items` catalog. Keep any fallback explicitly scoped to PvE. Use the optional public PvE offer distribution for market pricing. Never derive an offer percentile from aggregate catalog prices.

## 5. Development & Test Commands

```bash
# Sync dependencies (add --extra windows on Windows for dxcam)
uv sync --extra windows --extra dev

# Run unit tests and linter (must pass 100% before every commit)
uv run pytest -q
uv run ruff check src/ tests/ scripts/ tkf_source_bootstrap.py

# Sync PvE market prices, icons, visual indexes, and verified ONNX models
uv run tkf-sync

# Offline screenshot preview / debugging
uv run tkf-preview --image path/to/screenshot.png

# Launch live Windows overlay (set EFT to Borderless Fullscreen)
uv run tkf-price
```
