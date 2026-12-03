# AGENTS.md — `tkf-price` Engineering Guide & Active Roadmap

This file provides repository-level context for AI coding agents and contributors continuing development (including on Windows workstations with dedicated GPUs and live *Escape from Tarkov* testing).

## 1. Project Identity & Hard Invariants

`tkf-price` is a **100% pure-screenshot** *Escape from Tarkov* (`zh` client, PvE default, PvP supported, standard `1080p` & `2K`) item price overlay for Windows.

**Non-negotiable invariants (NEVER violate):**
1. **100% Pure Screenshot Boundary**: Zero memory reading, zero DLL injection, zero packet sniffing, zero reading of the game's `%TEMP%` icon cache directory. Rendering uses a transparent click-through overlay with `WDA_EXCLUDEFROMCAPTURE`.
2. **Zero PyTorch / Ultralytics Runtime Dependency**: End-user runtime MUST remain pure `onnxruntime` + OpenCV + RapidOCR + PySide6. Heavy training libraries (`torch`, `ultralytics`, `mmdet`, etc.) are strictly offline training-only in separate virtualenvs, never added to `pyproject.toml`.
3. **Windows Gaming-PC Friendly (`< 3.0s` SLA, Zero Game FPS Impact)**:
   - Default runtime MUST stay on lightweight `onnxruntime` CPU EP (`intra_op_num_threads <= min(6, cores // 2)`).
   - Do **NOT** bind `onnxruntime-directml` or `TensorRT-RTX` as default dependencies: small-crop dispatch overhead hurts CPU/iGPU latency and competes with the game's dGPU/DX12 queue.
   - Optional Intel `OpenVINO EP` (opt-in only) is acceptable because it accelerates CPU/iGPU without touching the gaming dGPU.
4. **Precision-First Overlay**: `0 P0` (no >= 5x price errors on high-value items), `0` ghost tags, `0` false positives on non-inventory screens. Prefer suppressing an ambiguous visual twin over guessing a wrong price.
5. **Open-Source License & Release Hygiene**:
   - Repository license is **MIT** (`LICENSE`). Current optional `yolo11n_tarkov_grid.onnx` on Release `models-v1` derives from Ultralytics AGPL-3.0 weights and is explicitly scheduled to be replaced by a pure **Apache-2.0** detector in **Phase 4B-4**.
   - **MANDATORY BEFORE UPLOADING ANY `.onnx` RELEASE ASSET**: Scrub `ModelProto.metadata_props` (`description`, `date`, `args`, etc.) and `doc_string` so NO local filesystem paths, usernames, hostnames, or training timestamps are embedded in the binary. Verify with a raw byte/strings scan (`0` matches for `C:\Users`, `/Users/`, `/home/`, personal names/emails) and update exact SHA-256 in `src/tkf_price/data/model_registry.py`.
   - Never commit local screenshots, `.onnx` binaries, `.db`/`.npz` caches, `.env*`, or personal/corporate metadata.

## 2. Current Verified State (Post-Phase-4A Baseline)

Core pipeline modules:
- `src/tkf_price/vision/pipeline.py`: `HybridVisionPipeline` (hotkey `F2` high-precision snapshot scan `< 3s` + legacy auto streaming mode)
- `src/tkf_price/vision/grid_detector.py`: Classical sub-pixel grid detector (`~80–215ms` CPU) + hybrid fusion with `yolo_detector.py`
- `src/tkf_price/vision/yolo_detector.py`: Pure ONNX Runtime detector (`yolo11n_tarkov_grid.onnx`, `1024×1024`, `~33–45ms` CPU)
- `src/tkf_price/vision/ocr_engine.py`: RapidOCR 3.10+ (`PP-OCRv4 Mobile Det` + `PP-OCRv6 Small Rec`, fast tight-trimmed `rec-only` inspect title reader)
- `src/tkf_price/vision/weapon_inspector.py`: Weapon inspect modded pricing & single-item inspect window valuation
- `src/tkf_price/data/tarkov_api.py` & `price_db.py` & `pricing.py`: `json.tarkov.dev` static CDN sync (ETag 304), recursive weapon legal-mod compatibility graph (565 weapons/presets), `defaultPreset` factory tie-break, `background_color`, and `last_offer_count` PvE low-liquidity guard
- `src/tkf_price/data/model_registry.py`: Streaming SHA-256 verified ONNX auto-downloader & mirror fallback (wired into `tkf-sync` and `main.py` background hot-load)
- `src/tkf_price/updater.py`: Official-GitHub-only hot-update downloader with Zip-Slip/symlink validation and scoped `Authorization` header isolation

Verified 115-case offline benchmark (Post-Phase-4A):
- **Dev 42** (34 pos + 8 neg): `84.89%` TRUE Visual Recall (`1,298` tagged), `0/8` neg FP, P50 `1,128ms`, P95 `1,552ms`, Max `2,063ms`
- **Blind Holdout 68** (43 pos + 25 neg): `77.53%` conversion (`1,173/1,513`), `0/25` neg FP, P50 `917ms`, P95 `1,547ms`, Max `2,276ms`
- **Weapon Inspect 5** (6 windows): `44/45 (97.8%)` native 1080p/2K mods, `56/67 (83.6%)` overall, all 5 frames `689ms–1,289ms`
- Unit tests: `51/51` passing (`pytest`), `0` lint warnings (`ruff`).

## 3. Approved Next Evolution Direction (Direction 2: Phase 4B-Full)

Read **`docs/ROADMAP.md`** in full before starting new work. The approved direction is **Phase 4B-Lite → Phase 4B-Full** in strict ROI order:

1. **Phase 4B-1 (Zero-training CPU hotspot fix, `-200–350ms`)**: Replace O(N) linear scan in `price_db.match_short_name()` with an in-memory inverted index + precompute `fg_color_stats` into `icon_index.npz`.
2. **Phase 4B-2 (Zero-model `0.36ms` Sliced Closed-Vocabulary Trie-CTC Beam Search)**: Reuse `PP-OCRv6 Small` raw `(T=30, V=18710)` post-softmax logits sliced to the `~1,000` Tarkov vocabulary characters for low-confidence/unmatched cells.
3. **Phase 4B-3 (Scroll-Clipped Edge Recovery + `background_color` Soft Tie-Break + `winsp_01` Factory Prior)**: Recover container top/bottom clipped cells whose OCR already matches a unique shortName, wire stored `background_color` as a gentle white-balanced tie-break (`±0.03–0.05`, never hard filter), and refine SPEAR factory-part tie-breaking.
4. **Phase 4B-4 (Pure Apache-2.0 Detector + 20k v2 Synthetic Data + Retire Hot-Path Classic Grid)**: Train **`DEIMv2-Pico/N`** (Apache-2.0, **HGNetv2 backbone only — never S/M/L**) or **`RTMDet-tiny`** (Apache-2.0 pure CNN) on a 15k–20k high-fidelity synthetic dataset (ReShade, H.264 noise, scroll-clipped edges, multi-layer popups, 4th class `weapon_mod_slot`), replace AGPL-3.0 `YOLO11n`, and switch hot path to detector-primary + `~8ms` axis line-snap.
5. **Phase 4B-5 (Domain Fine-Tuning Endgame)**: Synthesize ~500k Tarkov-font shortName lines to fine-tune `PP-OCRv6 Small` or `OpenOCR / RepSVTR` (Apache-2.0, ~1,100 vocab), plus train a `<0.8MB` hard-negative Metric-Learning color/variant projection head on frozen Apache-2.0 `DINOv2-Small` (or fine-tune `ConvNeXt-Tiny` / `MobileNetV4-Small`) to eliminate remaining same-mold color P1/P2 errors (`MOE`, `M32`, `Fast MT`, `M67/V40`, `THICC`).
6. **Phase 4B-6 (Architecture Refactor & Windows Polish)**: Modularize 3,084-line `vision/pipeline.py` (splitting 1,115-line `_fuse_visual_and_shortname`), optionally add opt-in Intel `OpenVINO EP` and quest/hideout item tags from `json.tarkov.dev`.

## 4. Verified Technical Traps (DO NOT REPEAT)

- **NEVER upgrade OCR Det to `PP-OCRv5 Det` or `PP-OCRv6 Small Det`**: On dark Tarkov UI crops, `PP-OCRv6 Det` drops 43% of boxes (`13/24` vs `23/24` on `PP-OCRv4 Mobile Det`). Always keep `PP-OCRv4 Mobile Det` unless training a custom Tarkov detector.
- **NEVER use `PP-OCRv5 Server Rec` (81MB)**: 4.3x slower than `PP-OCRv6 Small` and outputs empty strings on keycard strips.
- **NEVER raise RapidOCR CPU `rec_batch_num` to 16/32**: Empirically **23% slower** on CPU due to max-width padding and 18k-class cache thrashing.
- **NEVER introduce local VLM / VLM-OCR** (`Qwen2.5/3-VL`, `PaddleOCR-VL`, `LightOnOCR`, `DeepSeek-OCR`, `Florence-2`) into the live `< 3s` CPU path.
- **NEVER adopt `DINOv3` (custom non-MIT license + does not fix color twins)**, **`YOLOv10`/`YOLO26` (AGPL-3.0)**, or **blind ORT INT8 quantization on Conv-heavy OCR/YOLO models**.
- **NEVER rely on `api.tarkov.dev/graphql` as primary source** (frequently returns HTTP 422); use static CDN `json.tarkov.dev/{pve,regular}/items`.

## 5. Development & Test Commands

```bash
# Sync dependencies (add --extra windows on Windows for dxcam)
uv sync --extra dev

# Run unit tests and linter (must pass 100% before every commit)
uv run pytest -q
uv run ruff check src/ tests/ scripts/

# Sync PvE market prices, icons, visual indexes, and verified ONNX models
uv run tkf-sync --mode pve

# Offline screenshot preview / debugging
uv run tkf-preview --image path/to/screenshot.png

# Launch live Windows overlay (set EFT to Borderless Fullscreen)
uv run tkf-price
```
