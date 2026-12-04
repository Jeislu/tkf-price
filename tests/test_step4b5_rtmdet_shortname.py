"""Step 4B-5 单元测试：Apache-2.0 RTMDet-tiny 4 类检测器、shortname_text 直喂 rec-only 与轻量级吸附热路径。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tkf_price.config import AppConfig
from tkf_price.data.icon_index import IconIndex, VisualCandidate
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import GridCellBox, ItemRecord, PriceSource
from tkf_price.vision.grid_detector import GridDetector
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline
from tkf_price.vision.rtmdet_detector import (
    CLS_INSPECT_WINDOW,
    CLS_ITEM_BOX,
    CLS_POPUP_WINDOW,
    CLS_SHORTNAME_TEXT,
    DetBox,
    RtmDetDetectionResult,
    RtmDetGridDetector,
    match_shortnames_to_cells,
)


def test_rtmdet_letterbox_bgr_preserves_aspect_and_bgr_order() -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[:, :, 0] = 255  # Pure B in BGR
    tensor, scale, pad_x, pad_y = RtmDetGridDetector._letterbox_bgr(frame, 1024, 640)
    assert tensor.shape == (1, 3, 640, 1024)
    assert abs(scale - (1024.0 / 1920.0)) < 1e-4
    assert pad_x == 0
    assert pad_y == (640 - 576) // 2
    # Center pixel stays pure B (channel 0 == 1.0, channel 2 == 0.0)
    assert tensor[0, 0, 320, 512] > 0.99
    assert tensor[0, 2, 320, 512] < 0.01
    # Top letterbox pad is 114/255
    assert abs(float(tensor[0, 0, 5, 512]) - 114.0 / 255.0) < 0.01


def test_rtmdet_detect_decodes_all_4_classes_with_nms(tmp_path: Path) -> None:
    dummy_model = tmp_path / "rtmdet_tiny_tarkov_4cls.onnx"
    dummy_model.write_bytes(b"\x00" * 16)
    det = RtmDetGridDetector(dummy_model)

    # Construct synthetic (1, 8, 5) output in 1024x640 letterbox coords for 1920x1080 input
    # scale = 1024/1920 = 0.53333, pad_x = 0, pad_y = 32
    preds = np.zeros((1, 8, 5), dtype=np.float32)
    # 0: item_box at original (1260, 78, 63, 63) -> cx=1291.5*s=688.8, cy=109.5*s+32=90.4, w=33.6, h=33.6
    preds[0, :, 0] = [688.8, 90.4, 33.6, 33.6, 0.92, 0.01, 0.01, 0.01]
    # 1: duplicate item_box (should be suppressed by NMS)
    preds[0, :, 1] = [689.2, 90.8, 33.6, 33.6, 0.70, 0.01, 0.01, 0.01]
    # 2: popup_window
    preds[0, :, 2] = [400.0, 260.0, 200.0, 180.0, 0.02, 0.88, 0.01, 0.01]
    # 3: inspect_window
    preds[0, :, 3] = [500.0, 320.0, 420.0, 460.0, 0.01, 0.01, 0.91, 0.01]
    # 4: shortname_text in top-right of item_box
    preds[0, :, 4] = [694.0, 78.0, 20.0, 7.0, 0.01, 0.01, 0.01, 0.89]

    class _FakeSess:
        def run(self, _out, _feed):
            return [preds]

    det._session = _FakeSess()
    det._input_name = "images"
    det._file_valid = True

    frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    res = det.detect(frame)
    assert len(res.items) == 1
    assert abs(res.items[0].x - 1260) <= 2
    assert abs(res.items[0].y - 78) <= 2
    assert abs(res.items[0].w - 63) <= 2
    assert len(res.popups) == 1
    assert len(res.inspects) == 1
    assert len(res.shortnames) == 1
    assert res.shortnames[0].cls_id == CLS_SHORTNAME_TEXT


def test_match_shortnames_to_cells_enforces_top_region_and_blocks_bottom_stack() -> None:
    cell_1x1 = GridCellBox(x=1262, y=77, w=63, h=63, cols=1, rows=1)
    cell_2x5 = GridCellBox(x=1325, y=77, w=126, h=315, cols=2, rows=5)
    sn_top_ok = DetBox(x=1285, y=80, w=36, h=12, conf=0.88, cls_id=CLS_SHORTNAME_TEXT)
    sn_bottom_stack = DetBox(x=1295, y=124, w=26, h=12, conf=0.99, cls_id=CLS_SHORTNAME_TEXT)
    sn_gun_top = DetBox(x=1380, y=81, w=65, h=13, conf=0.91, cls_id=CLS_SHORTNAME_TEXT)
    sn_gun_mid = DetBox(x=1380, y=240, w=65, h=13, conf=0.98, cls_id=CLS_SHORTNAME_TEXT)
    sn_too_wide = DetBox(x=1250, y=80, w=95, h=12, conf=0.99, cls_id=CLS_SHORTNAME_TEXT)

    matched = match_shortnames_to_cells(
        [cell_1x1, cell_2x5],
        [sn_top_ok, sn_bottom_stack, sn_gun_top, sn_gun_mid, sn_too_wide],
    )
    assert matched[(1262, 77, 63, 63)] == sn_top_ok
    assert matched[(1325, 77, 126, 315)] == sn_gun_top


def test_snap_from_detector_handles_vertical_1x6_clipped_row_empty_slot_and_inspect() -> None:
    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    # 1) Normal 1x1 item with crisp 1px gray border at (1262, 140, 63, 63) + bright interior
    x, y, w, h = 1262, 140, 63, 63
    frame[y : y + h, x : x + w] = (28, 32, 36)
    frame[y + 16 : y + 48, x + 16 : x + 48] = (140, 150, 160)
    frame[y, x : x + w] = (92, 98, 104)
    frame[y + h - 1, x : x + w] = (92, 98, 104)
    frame[y : y + h, x] = (92, 98, 104)
    frame[y : y + h, x + w - 1] = (92, 98, 104)

    # 2) Vertical rotated 1x6 long gun (63 x 378)
    gx, gy, gw, gh = 1326, 140, 63, 378
    frame[gy : gy + gh, gx : gx + gw] = (26, 30, 34)
    frame[gy + 20 : gy + gh - 20, gx + 14 : gx + gw - 14] = (115, 120, 125)

    # 3) Scroll-clipped top row (63 x 36, ratio=0.57)
    cx, cy, cw, ch = 1262, 77, 63, 36
    frame[cy : cy + ch, cx : cx + cw] = (30, 34, 38)
    frame[cy + 6 : cy + 30, cx + 12 : cx + 52] = (135, 140, 145)

    # 4) Dark empty equipment slot (no shortname, low V < 62 -> must be filtered out!)
    ex, ey, ew, eh = 249, 164, 126, 126
    frame[ey : ey + eh, ex : ex + ew] = (24, 26, 28)

    # 5) Item inside inspect_window (must be excluded!)
    ix, iy, iw, ih = 600, 120, 500, 500
    frame[iy + 100 : iy + 163, ix + 100 : ix + 163] = (150, 155, 160)

    det_out = RtmDetDetectionResult(
        items=[
            DetBox(x=x + 2, y=y - 2, w=w - 2, h=h + 2, conf=0.93, cls_id=CLS_ITEM_BOX),
            DetBox(x=gx, y=gy, w=gw, h=gh, conf=0.91, cls_id=CLS_ITEM_BOX),
            DetBox(x=cx, y=cy, w=cw, h=ch, conf=0.85, cls_id=CLS_ITEM_BOX),
            DetBox(x=ex, y=ey, w=ew, h=eh, conf=0.72, cls_id=CLS_ITEM_BOX),
            DetBox(x=ix + 100, y=iy + 100, w=63, h=63, conf=0.95, cls_id=CLS_ITEM_BOX),
        ],
        popups=[DetBox(x=900, y=200, w=260, h=280, conf=0.88, cls_id=CLS_POPUP_WINDOW)],
        inspects=[DetBox(x=ix, y=iy, w=iw, h=ih, conf=0.92, cls_id=CLS_INSPECT_WINDOW)],
        shortnames=[DetBox(x=x + 18, y=y + 3, w=40, h=12, conf=0.90, cls_id=CLS_SHORTNAME_TEXT)],
    )
    gd = GridDetector()
    out = gd.snap_from_detector(frame, det_out)
    assert 60.0 <= out.cell_px <= 66.0
    dims = sorted((b.cols, b.rows) for b in out.items)
    assert dims == [(1, 1), (1, 1), (1, 6)]
    # Sub-pixel 1D snap should pull the shifted 1x1 box back onto exact gray grid line
    snapped_1x1 = [b for b in out.items if b.y > 100 and b.rows == 1][0]
    assert abs(snapped_1x1.x - x) <= 1
    assert abs(snapped_1x1.y - y) <= 1


def test_ocr_read_short_name_from_box_fast_blank_skip_and_rec_probs() -> None:
    ocr = OcrEngine(enabled=True)
    # 1) Blank dark crop -> immediate fast skip without invoking ONNX
    dark = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    txt, conf, probs = ocr.read_short_name_from_box_with_probs(dark, (100, 100, 40, 14))
    assert txt == "" and conf == 0.0 and probs is None

    # 2) Bright text crop -> calls _run_rec_only_with_probs directly and returns CTC probs
    bright = dark.copy()
    bright[102:112, 104:136] = (210, 214, 216)
    fake_probs = np.ones((12, 5), dtype=np.float32) * 0.2
    calls: list[tuple[int, int]] = []

    def _fake_rec(img: np.ndarray):
        calls.append(img.shape[:2])
        return "显卡", 0.96, fake_probs

    ocr._run_rec_only_with_probs = _fake_rec  # type: ignore[method-assign]
    txt2, conf2, probs2 = ocr.read_short_name_from_box_with_probs(bright, (100, 100, 40, 14))
    assert txt2 == "显卡"
    assert conf2 == 0.96
    assert probs2 is fake_probs
    assert len(calls) == 1
    assert calls[0][0] == 44  # 36px height + 4px top + 4px bottom pad


def test_pipeline_rtmdet_retires_grid_classic_and_uses_direct_shortname_box(tmp_path: Path) -> None:
    db_path = tmp_path / "prices.db"
    db = PriceDatabase(db_path, mode="pve")
    item = ItemRecord(
        uid="gpu_uid_1",
        name="显卡",
        short_name="显卡",
        en_name="Graphics card",
        en_short_name="GPU",
        width=2,
        height=1,
        best_price=720_000,
        flea_price=720_000,
        trader_price_rub=120_000,
        trader_name="Therapist",
        best_source=PriceSource.FLEA,
        tags=["barter"],
        background_color="violet",
    )
    db.save_sync_payload(
        SyncPayload(
            items=[item],
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03T00:00:00Z",
            etag="test",
            not_modified=False,
            source_endpoint="test",
        ),
        mode="pve",
    )

    cfg = AppConfig()
    icon_idx = IconIndex(buckets={})
    icon_idx.match_batch = lambda queries, **kw: [  # type: ignore[method-assign]
        [
            VisualCandidate(
                uid=item.uid,
                score=0.81,
                color_score=0.80,
                edge_score=0.65,
                rotated=False,
                has_visual_twin=False,
                twin_uids=(),
            )
        ]
        for _ in queries
    ]

    direct_box_calls: list[tuple[int, int, int, int]] = []
    fake_ocr = SimpleNamespace(
        enabled=True,
        pop_last_rec_probs=lambda: None,
        read_short_name_from_box_with_probs=lambda frame, box, allow_inv_pass=True: (
            direct_box_calls.append(box) or ("显卡", 0.97, None)
        ),
        read_short_name=lambda *a, **k: ("", 0.0),
        read_short_name_precise=lambda *a, **k: ("", 0.0),
        read_stack_count=lambda *a, **k: 1,
        is_active_gear_screen=lambda *a, **k: True,
        detect_negative_ui_screen=lambda *a, **k: None,
    )

    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    frame[140:203, 1262:1388] = (42, 26, 48)
    frame[150:193, 1272:1378] = (150, 155, 160)

    sn_det = DetBox(x=1340, y=142, w=42, h=13, conf=0.92, cls_id=CLS_SHORTNAME_TEXT)
    fake_rtmdet = SimpleNamespace(
        available=True,
        detect=lambda _bgr: RtmDetDetectionResult(
            items=[DetBox(x=1262, y=140, w=126, h=63, conf=0.95, cls_id=CLS_ITEM_BOX)],
            shortnames=[sn_det],
            elapsed_ms=26.0,
        ),
    )

    pipe = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=icon_idx,
        ocr=fake_ocr,  # type: ignore[arg-type]
        skip_state_gate=True,
        rtmdet_detector=fake_rtmdet,  # type: ignore[arg-type]
        enable_ctc=False,
        enable_lab_reranker=False,
    )
    classic_called = [False]
    orig_detect = pipe.grid_detector.detect

    def _spy_classic(f):
        classic_called[0] = True
        return orig_detect(f)

    pipe.grid_detector.detect = _spy_classic  # type: ignore[method-assign]

    out = pipe.scan_snapshot_high_precision(frame, max_budget_sec=2.75)
    assert not classic_called[0], "Heavy grid_classic hot-path must be retired when RTMDet succeeds!"
    assert "rtmdet" in out.stage_ms
    assert "grid_snap" in out.stage_ms
    assert "grid_classic" not in out.stage_ms
    assert len(direct_box_calls) == 1
    assert direct_box_calls[0] == (sn_det.x, sn_det.y, sn_det.w, sn_det.h)
    assert len(out.tags) == 1
    assert out.results[0].item is not None and out.results[0].item.uid == item.uid


def test_pipeline_rtmdet_empty_falls_back_to_classical_grid(tmp_path: Path) -> None:
    db = PriceDatabase(tmp_path / "prices.db", mode="pve")
    cfg = AppConfig()
    icon_idx = IconIndex(buckets={})
    fake_ocr = SimpleNamespace(enabled=False)
    fake_rtmdet = SimpleNamespace(
        available=True,
        detect=lambda _bgr: RtmDetDetectionResult(items=[], elapsed_ms=20.0),
    )
    pipe = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=icon_idx,
        ocr=fake_ocr,  # type: ignore[arg-type]
        skip_state_gate=True,
        rtmdet_detector=fake_rtmdet,  # type: ignore[arg-type]
        enable_ctc=False,
        enable_lab_reranker=False,
    )
    classic_called = [False]
    orig_detect = pipe.grid_detector.detect

    def _spy_classic(f):
        classic_called[0] = True
        return orig_detect(f)

    pipe.grid_detector.detect = _spy_classic  # type: ignore[method-assign]
    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    out = pipe.scan_snapshot_high_precision(frame, max_budget_sec=2.75)
    assert classic_called[0], "Empty RTMDet output must safely fall back to classical grid!"
    assert "grid_classic" in out.stage_ms


def test_snap_from_detector_cpx_border_correction_and_edge_bleed_recovery() -> None:
    """验证 64px 外框 +1px 修正为精确 cpx=63.0，以及 4×4 大箱左渗邻格 + 右侧亮白滚动条免疫找回。"""
    frame = np.full((1080, 1920, 3), 18, dtype=np.uint8)
    # 6 个标准 1×1 格（64×64 含双侧 1px 灰框）用于触发 cpx 中位数估计
    items: list[DetBox] = []
    for col in range(6):
        x0 = 1264 + col * 63
        y0 = 400
        frame[y0 : y0 + 64, x0 : x0 + 64] = (28, 32, 36)
        frame[y0 + 16 : y0 + 48, x0 + 16 : x0 + 48] = (140, 145, 150)
        frame[y0, x0 : x0 + 64] = (95, 95, 95)
        frame[y0 + 63, x0 : x0 + 64] = (95, 95, 95)
        frame[y0 : y0 + 64, x0] = (95, 95, 95)
        frame[y0 : y0 + 64, x0 + 63] = (95, 95, 95)
        items.append(DetBox(x=x0, y=y0, w=64, h=64, conf=0.98, cls_id=CLS_ITEM_BOX))

    # 左侧相邻 2×2 格 (1516, 77, 127×127)
    ax, ay, aw, ah = 1516, 77, 127, 127
    frame[ay : ay + ah, ax : ax + aw] = (30, 34, 38)
    frame[ay + 20 : ay + ah - 20, ax + 20 : ax + aw - 20] = (130, 135, 140)
    frame[ay, ax : ax + aw] = (95, 95, 95)
    frame[ay + ah - 1, ax : ax + aw] = (95, 95, 95)
    frame[ay : ay + ah, ax] = (95, 95, 95)
    frame[ay : ay + ah, ax + aw - 1] = (95, 95, 95)
    items.append(DetBox(x=ax, y=ay, w=aw, h=ah, conf=0.96, cls_id=CLS_ITEM_BOX))

    # 右侧真实 4×4 大箱 (1642, 77, 253×253) + 右侧 3px 外的亮白滚动条 (x=1898..1903, 亮度 175)
    jx, jy, jw, jh = 1642, 77, 253, 253
    frame[jy : jy + jh, jx : jx + jw] = (30, 34, 38)
    frame[jy + 50 : jy + jh - 50, jx + 50 : jx + jw - 50] = (90, 165, 200)
    frame[jy + 90 : jy + 160, jx + 90 : jx + 170] = (45, 55, 65)
    frame[jy, jx : jx + jw] = (95, 95, 95)
    frame[jy + jh - 1, jx : jx + jw] = (95, 95, 95)
    frame[jy : jy + jh, jx] = (95, 95, 95)
    frame[jy : jy + jh, jx + jw - 1] = (95, 95, 95)
    frame[jy : jy + jh, 1898:1904] = (175, 175, 175)

    # 模拟神经网络检测框左缘渗入相邻 2×2 格 35px、右缘越出 6px 到滚动条附近
    items.append(DetBox(x=1607, y=76, w=294, h=256, conf=0.91, cls_id=CLS_ITEM_BOX))

    gd = GridDetector()
    out = gd.snap_from_detector(frame, RtmDetDetectionResult(items=items))
    assert abs(out.cell_px - 63.0) < 0.05
    big_boxes = [b for b in out.items if b.cols == 4 and b.rows == 4]
    assert len(big_boxes) == 1, f"4x4 box must be recovered after edge-bleed clip, got {out.items}"
    assert abs(big_boxes[0].x - jx) <= 2
    assert abs((big_boxes[0].x + big_boxes[0].w) - (jx + jw)) <= 3


def test_rtmdet_model_registry_has_pinned_sha256() -> None:
    from tkf_price.data.model_registry import RTMDET_4CLS_SPEC

    assert len(RTMDET_4CLS_SPEC.sha256) == 64
    assert all(ch in "0123456789abcdef" for ch in RTMDET_4CLS_SPEC.sha256)


def test_ocr_batch_short_names_from_boxes_fallback_parity() -> None:
    ocr = OcrEngine(enabled=True)
    frame = np.full((200, 400, 3), 18, dtype=np.uint8)
    frame[20:32, 40:90] = (210, 212, 215)
    fake_probs = np.ones((8, 4), dtype=np.float32) * 0.25
    ocr._ensure_loaded = lambda: None  # type: ignore[method-assign]
    ocr.read_short_name_from_box_with_probs = lambda _f, box, allow_inv_pass=True: (  # type: ignore[method-assign]
        ("显卡", 0.97, fake_probs) if box[0] == 40 else ("", 0.0, None)
    )
    res = ocr.read_short_names_from_boxes_batch_with_probs(
        frame, [(40, 20, 50, 12), (200, 20, 40, 12)]
    )
    assert res[0][0] == "显卡" and res[0][1] == 0.97 and res[0][2] is fake_probs
    assert res[1] == ("", 0.0, None)


def test_match_shortnames_rejects_top_left_custom_container_tag_and_enforces_1to1() -> None:
    cell_4x4 = GridCellBox(x=1262, y=77, w=252, h=252, cols=4, rows=4)
    custom_left_tag = DetBox(x=1268, y=80, w=56, h=12, conf=0.95, cls_id=CLS_SHORTNAME_TEXT)
    real_right_sn = DetBox(x=1468, y=80, w=42, h=12, conf=0.80, cls_id=CLS_SHORTNAME_TEXT)
    matched = match_shortnames_to_cells([cell_4x4], [custom_left_tag, real_right_sn])
    assert matched[(1262, 77, 252, 252)] == real_right_sn
    # 仅存在左上自定义标签时必须返回空，绝不劫持 direct_sn OCR
    assert match_shortnames_to_cells([cell_4x4], [custom_left_tag]) == {}


def test_snap_from_detector_dual_anchor_16_10_and_stretched_4_3_and_insured_no_shrink() -> None:
    gd = GridDetector()

    # 1) 2560x1600 (16:10 宽缩放，实测 84px 格距，不能被 fh*63/1080=93.3 钳死导致丢弃 4×4 大箱)
    f1610 = np.full((1600, 2560, 3), 18, dtype=np.uint8)
    items_1610: list[DetBox] = []
    for col in range(6):
        x0, y0 = 1600 + col * 84, 500
        f1610[y0 : y0 + 85, x0 : x0 + 85] = (30, 34, 38)
        f1610[y0 + 18 : y0 + 66, x0 + 18 : x0 + 66] = (140, 145, 150)
        f1610[y0, x0 : x0 + 85] = (92, 94, 96)
        f1610[y0 + 84, x0 : x0 + 85] = (92, 94, 96)
        f1610[y0 : y0 + 85, x0] = (92, 94, 96)
        f1610[y0 : y0 + 85, x0 + 84] = (92, 94, 96)
        items_1610.append(DetBox(x=x0, y=y0, w=85, h=85, conf=0.98, cls_id=CLS_ITEM_BOX))
    jx, jy, jw, jh = 1600, 140, 336, 336
    f1610[jy : jy + jh, jx : jx + jw] = (30, 34, 38)
    f1610[jy + 50 : jy + jh - 50, jx + 50 : jx + jw - 50] = (110, 150, 180)
    f1610[jy + 90 : jy + 180, jx + 90 : jx + 180] = (45, 50, 55)
    items_1610.append(DetBox(x=jx, y=jy, w=jw, h=jh, conf=0.95, cls_id=CLS_ITEM_BOX))
    out_1610 = gd.snap_from_detector(f1610, RtmDetDetectionResult(items=items_1610))
    assert abs(out_1610.cell_px - 84.0) <= 1.0
    assert any(b.cols == 4 and b.rows == 4 for b in out_1610.items)

    # 2) 1440x1080 (拉伸 4:3 高缩放，实测 63px 格距)
    f43 = np.full((1080, 1440, 3), 18, dtype=np.uint8)
    items_43: list[DetBox] = []
    for col in range(6):
        x0, y0 = 760 + col * 63, 300
        f43[y0 : y0 + 64, x0 : x0 + 64] = (30, 34, 38)
        f43[y0 + 14 : y0 + 50, x0 + 14 : x0 + 50] = (140, 145, 150)
        items_43.append(DetBox(x=x0, y=y0, w=64, h=64, conf=0.98, cls_id=CLS_ITEM_BOX))
    out_43 = gd.snap_from_detector(f43, RtmDetDetectionResult(items=items_43))
    assert abs(out_43.cell_px - 63.0) <= 1.0

    # 3) 已投保橙金内缩 2px 边框：_snap_edge_1d 必须锁定外侧 1px 中性灰格线，严禁内缩到 59px！
    f_ins = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    ix, iy = 1262, 300
    f_ins[iy : iy + 64, ix : ix + 64] = (28, 30, 32)
    f_ins[iy + 16 : iy + 48, ix + 16 : ix + 48] = (145, 148, 150)
    # 1px 外侧中性灰边框
    f_ins[iy, ix : ix + 64] = (92, 94, 96)
    f_ins[iy + 63, ix : ix + 64] = (92, 94, 96)
    f_ins[iy : iy + 64, ix] = (92, 94, 96)
    f_ins[iy : iy + 64, ix + 63] = (92, 94, 96)
    # 2px 内缩橙金投保框 (BGR = 30, 130, 190 -> gray≈136 <= 142 但 chroma=160)
    f_ins[iy + 1 : iy + 3, ix + 1 : ix + 63] = (30, 130, 190)
    f_ins[iy + 61 : iy + 63, ix + 1 : ix + 63] = (30, 130, 190)
    f_ins[iy + 1 : iy + 63, ix + 1 : ix + 3] = (30, 130, 190)
    f_ins[iy + 1 : iy + 63, ix + 61 : ix + 63] = (30, 130, 190)
    out_ins = gd.snap_from_detector(
        f_ins,
        RtmDetDetectionResult(items=[DetBox(x=ix, y=iy, w=63, h=63, conf=0.96, cls_id=CLS_ITEM_BOX)]),
    )
    assert len(out_ins.items) == 1
    assert out_ins.items[0].w >= 62 and out_ins.items[0].h >= 62


def test_direct_sn_crop_clamps_to_parent_cell_and_masks_gold_edge() -> None:
    frame = np.full((200, 300, 3), 20, dtype=np.uint8)
    # 模拟 1×1 格 [100..163, 40..103]，右缘 162 有橙金边，163 有亮灰右框线
    frame[40:103, 163] = (180, 180, 180)
    frame[41:102, 161:163] = (20, 135, 200)
    frame[44:56, 125:159] = (210, 212, 215)
    tight = OcrEngine._crop_direct_shortname_tight(
        frame,
        sn_box=(126, 44, 34, 12),
        cell_box=(100, 40, 63, 63),
    )
    assert tight is not None
    # 右缘必须严控在 cx+cw-1 (=162) 以内且右端橙金列被抹平为暗底 (16, 18, 21)
    assert tight.shape[1] <= (162 - 122)
    assert int(tight[:, -1, 2].mean()) - int(tight[:, -1, 0].mean()) <= 15


def test_rtmdet_detect_rejects_bgra_frame_safely(tmp_path: Path) -> None:
    dummy = tmp_path / "m.onnx"
    dummy.write_bytes(b"\x00" * 16)
    det = RtmDetGridDetector(dummy)
    det._file_valid = True
    det._session = object()
    bgra = np.zeros((1080, 1920, 4), dtype=np.uint8)
    res = det.detect(bgra)
    assert res.items == [] and res.shortnames == []


def test_ensure_model_rejects_sha256_mismatch_when_offline(tmp_path: Path, monkeypatch) -> None:
    from tkf_price.data import model_registry as mr

    bad_file = tmp_path / "rtmdet_tiny_tarkov_4cls.onnx"
    bad_file.write_bytes(b"corrupt" * 400_000)  # > 2MB min_bytes, wrong SHA-256
    spec = mr.ModelSpec(
        key="test_rtm",
        filename=bad_file.name,
        sha256="0" * 64,
        min_bytes=1_000_000,
        urls=("https://127.0.0.1:9/unreachable.onnx",),
        description="test",
    )

    class _FailClient:
        def __init__(self, *a, **k):
            assert isinstance(k.get("timeout"), mr.httpx.Timeout)
            assert k["timeout"].connect <= 10.0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, *a, **k):
            raise RuntimeError("offline")

    monkeypatch.setattr(mr.httpx, "Client", _FailClient)
    out = mr.ensure_model(spec, tmp_path, timeout_sec=60.0)
    assert out is None
    assert not bad_file.exists(), "SHA-256-mismatched corrupt model must be quarantined/unlinked!"


def test_direct_sn_crop_preserves_top_row_when_cell_shifted_down() -> None:
    frame = np.full((200, 300, 3), 20, dtype=np.uint8)
    # 模拟格顶被下压 2px (cy=44 > sy=42)：严禁向下截断 sy 切掉 F-1/字符顶行
    frame[42:54, 125:159] = (210, 212, 215)
    tight = OcrEngine._crop_direct_shortname_tight(
        frame,
        sn_box=(125, 42, 34, 12),
        cell_box=(100, 44, 63, 63),
    )
    assert tight is not None
    # 顶行（sy=42 对应裁剪后第 1 行，含 1px 上 padding）必须保留明亮字形像素
    assert tight.shape[0] >= 14
    assert int(tight[:3, :, :].max()) >= 200


def test_pipeline_resolves_icons_dir_from_db_path_when_cwd_differs(tmp_path: Path, monkeypatch) -> None:
    from tkf_price.config import AppConfig, DataConfig
    from tkf_price.data.icon_index import IconIndex
    from tkf_price.data.price_db import PriceDatabase
    from tkf_price.vision.pipeline import HybridVisionPipeline

    data_root = tmp_path / "repo_data"
    icons_dir = data_root / "icons"
    icons_dir.mkdir(parents=True)
    db_path = data_root / "tarkov_prices.db"
    db = PriceDatabase(db_path)

    other_cwd = tmp_path / "outside_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    cfg = AppConfig(data=DataConfig(data_dir=Path("data")))
    pipe = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=IconIndex({}),
        ocr=OcrEngine(enabled=False),
    )
    assert pipe._icons_dir == icons_dir
    assert pipe.lab_reranker.icons_dir == icons_dir


def test_scroll_clipped_branch_b_suppresses_cross_height_price_ambiguity(tmp_path: Path) -> None:
    from tkf_price.config import AppConfig, DataConfig
    from tkf_price.data.icon_index import IconIndex
    from tkf_price.data.price_db import PriceDatabase
    from tkf_price.data.tarkov_api import SyncPayload
    from tkf_price.models import ItemRecord
    from tkf_price.vision.pipeline import HybridVisionPipeline

    db = PriceDatabase(tmp_path / "prices.db")
    it_1x1 = ItemRecord(
        uid="uid_alpha_1x1",
        name="Alpha Keycard",
        short_name="AlphaX",
        en_name="Alpha Keycard",
        en_short_name="AlphaX",
        width=1,
        height=1,
        flea_price=60_000,
        trader_price_rub=30_000,
        best_price=60_000,
        trader_name="Therapist",
        background_color="blue",
        tags=["keys"],
    )
    it_1x2 = ItemRecord(
        uid="uid_alpha_1x2",
        name="Alpha Research Notes",
        short_name="AlphaX",
        en_name="Alpha Research Notes",
        en_short_name="AlphaX",
        width=1,
        height=2,
        flea_price=750_000,
        trader_price_rub=120_000,
        best_price=750_000,
        trader_name="Therapist",
        background_color="violet",
        tags=["barter"],
    )
    db.save_sync_payload(
        SyncPayload(
            items=[it_1x1, it_1x2],
            source_endpoint="test",
            usd_to_rub=122.0,
            eur_to_rub=130.0,
            synced_at="2026-12-04T00:00:00Z",
        ),
        mode="pve",
    )

    pipe = HybridVisionPipeline(
        cfg=AppConfig(data=DataConfig(data_dir=tmp_path)),
        db=db,
        icon_index=IconIndex({}),
        ocr=OcrEngine(enabled=False),
    )
    pipe._active_cell_px = 63.0
    pipe._active_grid_regions = [(1263, 100, 630, 820, 10, 13)]

    # 1) 滚动底缘截短的 1x1 格（h=44 < 57）在同简称高价差 1x1 vs 1x2 冲突下必须触发 ambiguous_clipped 拒识
    clipped_cell = GridCellBox(x=1263, y=876, w=63, h=44, cols=1, rows=1)
    crop = np.full((44, 63, 3), 24, dtype=np.uint8)
    res_clipped = pipe._try_recover_scroll_clipped_cell(
        cell=clipped_cell,
        bgr_crop=crop,
        clean_ocr="AlphaX",
        norm_ocr_raw="alphax",
        ocr_text="AlphaX",
        ocr_conf=0.80,
        has_cjk=False,
        matches=[(it_1x1, 100.0)],
        visual_score_map={it_1x1.uid: 0.58},
        q_embs=None,
        d_idx=None,
    )
    assert res_clipped is not None
    assert res_clipped.item is None
    assert res_clipped.is_low_confidence is True
    assert res_clipped.matched_via == "ambiguous_clipped"

    # 2) 物理完整（h=63）且同尺寸视觉极强（0.82 >= 0.74）的底行真 1x1 格允许放行给常规融合
    intact_cell = GridCellBox(x=1263, y=857, w=63, h=63, cols=1, rows=1)
    crop_intact = np.full((63, 63, 3), 24, dtype=np.uint8)
    res_intact = pipe._try_recover_scroll_clipped_cell(
        cell=intact_cell,
        bgr_crop=crop_intact,
        clean_ocr="AlphaX",
        norm_ocr_raw="alphax",
        ocr_text="AlphaX",
        ocr_conf=0.90,
        has_cjk=False,
        matches=[(it_1x1, 100.0)],
        visual_score_map={it_1x1.uid: 0.82},
        q_embs=None,
        d_idx=None,
    )
    assert res_intact is None


def test_locked_snapshot_resists_tooltip_vanish_and_compatible_glow() -> None:
    """v0.4.1 回归：锁屏变动检测屏蔽初始 Tooltip 消失、左右 450px 宽 Tooltip 与绿/黄兼容高亮，但真取走物品必触发清空。"""
    from tkf_price.main import build_locked_snapshot, has_locked_frame_changed
    from tkf_price.models import OverlayTag, RecognitionResult, ValueTier
    from tkf_price.vision.pipeline import FrameOutput

    base = np.full((1080, 1920, 3), 22, dtype=np.uint8)
    cells = [
        GridCellBox(x=1260 + i * 64, y=200, w=63, h=63, cols=1, rows=1) for i in range(6)
    ]
    for c in cells:
        # 模拟真实塔科夫物品：暗色槽底 + 中央高对比结构化图标剪影
        base[c.y + 14 : c.y + 46, c.x + 14 : c.x + 36] = (155, 165, 175)
        base[c.y + 24 : c.y + 50, c.x + 32 : c.x + 52] = (110, 120, 130)

    it = ItemRecord(uid="k1", name="Test", short_name="T", slots=1, width=1, height=1, best_price=50_000)
    out = FrameOutput(
        inventory_open=True,
        cell_px=63.0,
        tags=[
            OverlayTag(
                x=c.x,
                y=c.y,
                w=c.w,
                h=c.h,
                price=50_000,
                price_text="5万",
                tier=ValueTier.BLUE,
                source=PriceSource.FLEA,
                badge_text="市",
                is_low_confidence=False,
                confidence=0.95,
                item_name="Test",
                matched_via="icon+ocr",
            )
            for c in cells
        ],
        results=[
            RecognitionResult(
                cell=c,
                item=it,
                confidence=0.95,
                is_low_confidence=False,
                matched_via="icon+ocr",
            )
            for c in cells
        ],
        elapsed_ms=100.0,
    )

    # 1) 初始截帧时 cell[0] 上有悬停 Tooltip，随后鼠标移走 Tooltip 消失 -> 不得误报 item_moved
    f_init = base.copy()
    f_init[195:235, 1260:1440] = (0, 0, 0)
    snap = build_locked_snapshot(f_init, out, cursor_pos=(1290, 230))
    changed_vanish, rsn_vanish = has_locked_frame_changed(snap, base, cursor_pos=(500, 500))
    assert not changed_vanish, f"Old tooltip vanishing must not clear overlay, got {rsn_vanish}"

    # 2) 悬停其他件触发右侧 cell[5] 绿色兼容高亮（同物体整体加亮/偏绿，结构相关 >=0.72）-> 不得误报
    snap2 = build_locked_snapshot(base, out, cursor_pos=(500, 500))
    f_glow = base.copy().astype(np.int32)
    c5 = cells[5]
    f_glow[c5.y : c5.y + c5.h, c5.x : c5.x + c5.w, 1] += 42  # 塔科夫绿色兼容光晕
    f_glow_u8 = np.clip(f_glow, 0, 255).astype(np.uint8)
    changed_glow, rsn_glow = has_locked_frame_changed(snap2, f_glow_u8, cursor_pos=(500, 500))
    assert not changed_glow, f"Compatible-slot green glow must not clear overlay, got {rsn_glow}"

    # 3) 真实移走 cell[5] 物品（变为纯空暗底）-> 必须触发 item_moved
    f_removed = base.copy()
    f_removed[c5.y : c5.y + c5.h, c5.x : c5.x + c5.w] = (20, 22, 24)
    changed_rm, rsn_rm = has_locked_frame_changed(snap2, f_removed, cursor_pos=(500, 500))
    assert changed_rm and rsn_rm.startswith("item_moved")


def test_hover_tooltip_bar_locator_and_anti_overwrite_guards(tmp_path: Path) -> None:
    """v0.4.1 回归：纯黑灰框 Tooltip 定位器拒识裸仓库邻格 '40/40'，且锁屏悬停精查绝不覆写高置信已标格。"""
    # 1) 裸仓库暗底无 Tooltip 细灰边框 -> _locate_tooltip_bar 返回 None
    plain_stash = np.full((120, 220, 3), 24, dtype=np.uint8)
    plain_stash[80:95, 150:195] = (220, 40, 40)  # 类似邻格 40/40 红字
    assert OcrEngine._locate_tooltip_bar(plain_stash, scale=1.0) is None

    # 2) 标准塔科夫纯黑细灰框 Tooltip -> 精准裁出该矩形条
    with_tip = plain_stash.copy()
    with_tip[10:44, 30:180] = (88, 88, 88)  # 1px 灰边框
    with_tip[11:43, 31:179] = (0, 0, 0)     # 纯黑底
    with_tip[20:34, 55:155:4] = (145, 145, 145)  # 模拟中文灰白字
    crop_tip = OcrEngine._locate_tooltip_bar(with_tip, scale=1.0, rel_cursor=(60.0, 70.0))
    assert crop_tip is not None
    assert 28 <= crop_tip.shape[0] <= 36 and 140 <= crop_tip.shape[1] <= 152

    # 3) refine_locked_output_on_hover 绝不覆盖高置信已标格，且拦截纯数字 '40/40' 与跨尺寸物品误覆写
    db = PriceDatabase(tmp_path / "prices.db", mode="pve")
    rfid = ItemRecord(uid="rfid", name="空白 RFID 钥匙卡", short_name="空白", slots=1, width=1, height=1, best_price=493_333)
    wd40 = ItemRecord(uid="wd40", name="400毫升WD-40", short_name="WD-40", slots=2, width=1, height=2, best_price=11_167)
    db.save_sync_payload(
        SyncPayload(items=[rfid, wd40], usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-04", source_endpoint="test"),
        mode="pve",
    )
    from tkf_price.config import DataConfig
    from tkf_price.models import RecognitionResult
    from tkf_price.vision.pipeline import FrameOutput

    fake_ocr = SimpleNamespace(enabled=True, read_hover_tooltip=lambda *a, **k: ("400毫升WD-40", 0.99), read_stack_count=lambda *a, **k: 1)
    pipe = HybridVisionPipeline(cfg=AppConfig(data=DataConfig(data_dir=tmp_path)), db=db, icon_index=IconIndex({}), ocr=fake_ocr)  # type: ignore[arg-type]

    cell_1x1 = GridCellBox(x=10, y=50, w=63, h=63, cols=1, rows=1)
    # 3a) 已高置信识别 -> 永不覆写
    out_hi = FrameOutput(
        inventory_open=True,
        cell_px=63.0,
        tags=[],
        results=[RecognitionResult(cell=cell_1x1, item=rfid, confidence=0.92, is_low_confidence=False, matched_via="icon+ocr")],
        elapsed_ms=10.0,
    )
    pipe._last_cursor = (40, 80)
    pipe._hover_since_ts = 0.0
    assert pipe.refine_locked_output_on_hover(with_tip, out_hi, (40, 80)) is False
    assert out_hi.results[0].item.uid == "rfid"

    # 3b) 低置信 1x1 格遇到 1x2 异尺寸 Tooltip ('400毫升WD-40') -> 尺寸不匹配，拒绝覆写
    out_lo = FrameOutput(
        inventory_open=True,
        cell_px=63.0,
        tags=[],
        results=[RecognitionResult(cell=cell_1x1, item=None, confidence=0.3, is_low_confidence=True, matched_via="unknown")],
        elapsed_ms=10.0,
    )
    pipe._hover_scanned_key = None
    assert pipe.refine_locked_output_on_hover(with_tip, out_lo, (40, 80)) is False
    assert out_lo.results[0].item is None


def test_state_gate_rtmdet_preflight_rescues_scav_inspect_but_blocks_negatives(tmp_path: Path) -> None:
    """v0.4.1 回归：Scav 战局结束大检视窗（Canny 返回 False 且无装备顶栏）由 RTMDet 预检安全放行且零重复推理；跳蚤/3D 跑图仍 100% 拦截。"""
    from tkf_price.config import DataConfig

    db = PriceDatabase(tmp_path / "prices.db", mode="pve")
    cfg = AppConfig(data=DataConfig(data_dir=tmp_path))
    icon_idx = IconIndex(buckets={})
    blank_frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)

    detect_calls = [0]

    def _fake_detect(_bgr: np.ndarray) -> RtmDetDetectionResult:
        detect_calls[0] += 1
        return RtmDetDetectionResult(
            items=[],
            inspects=[DetBox(x=560, y=80, w=780, h=940, conf=0.95, cls_id=2)],
            elapsed_ms=25.0,
        )

    # 1) 跳蚤市场负界面：detect_negative_ui_screen 先拦，连 RTMDet 预检都不触发
    fake_ocr_flea = SimpleNamespace(
        enabled=True,
        is_active_gear_screen=lambda _f: False,
        detect_negative_ui_screen=lambda _f: "flea_market",
    )
    pipe_flea = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=icon_idx,
        ocr=fake_ocr_flea,  # type: ignore[arg-type]
        skip_state_gate=False,
        rtmdet_detector=SimpleNamespace(available=True, detect=_fake_detect),  # type: ignore[arg-type]
    )
    out_flea = pipe_flea.scan_snapshot_high_precision(blank_frame)
    assert out_flea.inventory_open is False
    assert detect_calls[0] == 0

    # 2) Scav 战局结束检视窗：detect_negative_ui_screen=None，RTMDet 预检高置信检视窗放行且仅调用 1 次（复用到主路径！）
    fake_ocr_scav = SimpleNamespace(
        enabled=True,
        is_active_gear_screen=lambda _f: False,
        detect_negative_ui_screen=lambda _f: None,
        read_inspect_title=lambda _c: ("", 0.0),
    )
    pipe_scav = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=icon_idx,
        ocr=fake_ocr_scav,  # type: ignore[arg-type]
        skip_state_gate=False,
        rtmdet_detector=SimpleNamespace(available=True, detect=_fake_detect),  # type: ignore[arg-type]
    )
    out_scav = pipe_scav.scan_snapshot_high_precision(blank_frame)
    assert detect_calls[0] == 1, "Preflight RTMDet result must be reused without duplicate inference!"
    assert "rtmdet" in out_scav.stage_ms
