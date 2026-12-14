"""v0.6.0 (Phase 4B-6) 速度优化、无损检索等价性与 21:9 / 4K 分辨率适配回归测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
from priced_catalog import save_priced_catalog

from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import ItemRecord, PriceSource
from tkf_price.vision.grid_detector import (
    MAX_CELL_PX,
    compute_ui_horizontal_bounds,
    parse_resolution_expected_cell,
)
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.rtmdet_detector import RtmDetGridDetector
from tkf_price.vision.state_detector import InventoryStateDetector


def test_compute_ui_horizontal_bounds_and_resolution_presets() -> None:
    """标准 16:9/16:10/4:3 保持整屏宽度；21:9 超宽屏居中对齐 16:9 画幅；4K 格距可达 126px。"""
    assert MAX_CELL_PX >= 126
    assert compute_ui_horizontal_bounds(1920, 1080) == (0, 1920)
    assert compute_ui_horizontal_bounds(2560, 1440) == (0, 2560)
    assert compute_ui_horizontal_bounds(1440, 1080) == (0, 1440)
    assert compute_ui_horizontal_bounds(3840, 2160) == (0, 3840)

    # 21:9 1080p (2560x1080 -> 居中 1920, 左右各 320)
    assert compute_ui_horizontal_bounds(2560, 1080) == (320, 1920)
    # 21:9 2K (3440x1440 -> 居中 2560, 左右各 440)
    assert compute_ui_horizontal_bounds(3440, 1440) == (440, 2560)
    # 32:9 2K (5120x1440 -> 居中 2560, 左右各 1280)
    assert compute_ui_horizontal_bounds(5120, 1440) == (1280, 2560)

    assert parse_resolution_expected_cell("1920x1080") == 63.0
    assert parse_resolution_expected_cell("2560x1080") == 63.0
    assert parse_resolution_expected_cell("2560x1440") == 84.0
    assert parse_resolution_expected_cell("3440x1440") == 84.0
    assert parse_resolution_expected_cell("3840x2160") == 126.0
    assert parse_resolution_expected_cell("4k") == 126.0
    assert parse_resolution_expected_cell("2160p") == 126.0


def test_price_db_o1_same_shortname_count_and_lossless_matching(tmp_path: Path) -> None:
    """O(1) 同尺寸简称计数随数据库原子刷新，且字符倒排+cutoff 预筛与全量扫描 100% 逐分等价。"""
    db = PriceDatabase(tmp_path / "prices.db")
    items = [
        ItemRecord(uid="a1", name="MOE护木（黑色）", short_name="MOE", en_short_name="MOE", slots=2, width=2, height=1, best_price=15_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="a2", name="MOE护木（沙色）", short_name="MOE", en_short_name="MOE", slots=2, width=2, height=1, best_price=18_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="a3", name="MOE护木（无价活动）", short_name="MOE", en_short_name="MOE", slots=2, width=2, height=1, best_price=0, best_source=PriceSource.NONE),
        ItemRecord(uid="k1", name="空白 RFID 钥匙卡", short_name="空白", en_short_name="Blank", slots=1, width=1, height=1, best_price=490_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="k2", name="LEDX皮肤透照仪", short_name="LEDX", en_short_name="LEDX", slots=1, width=1, height=1, best_price=650_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="k3", name="5.45x39毫米 7N39", short_name="7N39", en_short_name="7N39", slots=1, width=1, height=1, best_price=1_200, best_source=PriceSource.TRADER),
        ItemRecord(uid="k4", name="M4A1 5.56x45 上机匣", short_name="M4A1", en_short_name="M4A1", slots=2, width=2, height=1, best_price=22_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="k5", name="宿舍314神秘房间钥匙", short_name="314神秘", en_short_name="314", slots=1, width=1, height=1, best_price=2_800_000, best_source=PriceSource.FLEA),
    ]
    payload = SyncPayload(
        items=items,
        source_endpoint="json_cdn:pve",
        usd_to_rub=150.0,
        eur_to_rub=165.0,
        synced_at="2026-12-11T00:00:00Z",
    )
    save_priced_catalog(db, payload)

    # 2x1 桶中只有 2 个有价 MOE（跳过 best_price=0 的 a3），旋转 1x2 也应一致
    assert db.count_same_shortname_in_dim("MOE", 2, 1) == 2
    assert db.count_same_shortname_in_dim("MOE", 1, 2) == 2
    assert db.count_same_shortname_in_dim("空白", 1, 1) == 1
    assert db.count_same_shortname_in_dim("不存在", 1, 1) == 0

    # 刷新时暂时移除这个尺寸的记录，旧计数应一并失效。
    payload.items = items[3:]
    save_priced_catalog(db, payload)
    assert db.count_same_shortname_in_dim("MOE", 2, 1) == 0
    payload.items = items
    save_priced_catalog(db, payload)
    assert db.count_same_shortname_in_dim("MOE", 2, 1) == 2

    # 验证字符倒排索引 + score_cutoff 预筛与无索引列表扫描逐条完全一致
    u11 = db.dim_candidate_uids(1, 1)
    u21 = db.dim_candidate_uids(2, 1)
    for query, bucket in [
        ("空白", u11),
        ("LEDX", u11),
        ("7N39", u11),
        ("314神", u11),
        ("MOE", u21),
        ("M4A1上机匣", u21),
        ("M4AI", u21),  # 形近混淆 1 -> I
    ]:
        fast_hits = db.match_short_name(query, candidate_uids=bucket, limit=10, min_score=55.0)
        # 传入 list 绕过不可变桶倒排索引，走逐条完整扫描作为真值对照
        brute_hits = db.match_short_name(query, candidate_uids=list(bucket), limit=10, min_score=55.0)
        assert [(it.uid, round(sc, 4)) for it, sc in fast_hits] == [
            (it.uid, round(sc, 4)) for it, sc in brute_hits
        ], f"Mismatch on query={query!r}"


def test_pixel_font_typo_fix_blank_rfid() -> None:
    """像素细字形近纠偏：空日 -> 空白（修复空白 RFID 钥匙卡漏笔画）。"""
    assert OcrEngine._fix_shortname_typos("空日") == "空白"
    assert normalize_text(OcrEngine._fix_shortname_typos("空日")) == "空白"


def test_rtmdet_ultrawide_21_9_crop_and_coord_restore(tmp_path: Path) -> None:
    """21:9 超宽屏自动裁取居中有效 UI 区送入 RTMDet 并将检测框 x 坐标精确还原至原图。"""
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"\x00" * 2_100_000)
    det = RtmDetGridDetector(dummy_model)

    # 模拟 3440x1440 超宽帧：ui_x0=440, ui_w=2560, pad_side=144 -> crop_x0=296, crop_x1=3144 (crop_w=2848)
    frame = np.zeros((1440, 3440, 3), dtype=np.uint8)
    # 构造伪造 ONNX 输出：在 1024x640 输入的中心 (cx=512, cy=320, bw=30, bh=30) 输出一个 cls=0 高置信框
    fake_pred = np.zeros((1, 8, 1), dtype=np.float32)
    fake_pred[0, 0, 0] = 512.0
    fake_pred[0, 1, 0] = 320.0
    fake_pred[0, 2, 0] = 30.0
    fake_pred[0, 3, 0] = 30.0
    fake_pred[0, 4, 0] = 0.92  # CLS_ITEM_BOX

    fake_sess = MagicMock()
    fake_sess.run.return_value = [fake_pred]
    det._session = fake_sess
    det._input_name = "images"
    det._input_w = 1024
    det._input_h = 640

    res = det.detect(frame)
    assert len(res.items) == 1
    box = res.items[0]
    # 中心点应精确还原到 3440px 画面的水平中轴附近 (1720 ± 4px)
    box_cx = box.x + box.w * 0.5
    assert abs(box_cx - 1720.0) <= 4.0


def test_state_detector_ultrawide_21_9_and_4k_synthetic_grid() -> None:
    """状态检测器在 21:9 (3440x1440) 与 4K (3840x2160) 暗底网格界面上可稳定唤醒。"""
    sd = InventoryStateDetector()

    def _make_grid_frame(fw: int, fh: int, cpx: int) -> np.ndarray:
        img = np.full((fh, fw, 3), (24, 26, 29), dtype=np.uint8)
        ui_x0, ui_w = compute_ui_horizontal_bounds(fw, fh)
        gx0 = ui_x0 + int(ui_w * 0.54)
        gy0 = int(fh * 0.12)
        cols, rows = 10, 12
        for r in range(rows + 1):
            y = min(fh - 2, gy0 + r * cpx)
            cv2.line(img, (gx0, y), (min(fw - 2, gx0 + cols * cpx), y), (110, 114, 120), 2)
        for c in range(cols + 1):
            x = min(fw - 2, gx0 + c * cpx)
            cv2.line(img, (x, gy0), (x, min(fh - 2, gy0 + rows * cpx)), (110, 114, 120), 2)
        return img

    # 21:9 2K (左右放高亮室外背景，验证居中裁剪不被左右亮边稀释)
    uw = _make_grid_frame(3440, 1440, 84)
    uw[:, :400] = (200, 210, 220)
    uw[:, 3040:] = (200, 210, 220)
    assert sd.detect_raw(uw) is True

    # 4K (3840x2160, cell=126px)
    uhd = _make_grid_frame(3840, 2160, 126)
    assert sd.detect_raw(uhd) is True
