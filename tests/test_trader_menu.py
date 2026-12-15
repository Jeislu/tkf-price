"""F2 must not treat the merchant's stock as inventory, even when it looks like a grid."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tkf_price.config import AppConfig, DataConfig
from tkf_price.data.icon_index import IconIndex
from tkf_price.data.price_db import PriceDatabase
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline


@pytest.mark.parametrize(("left", "confidence", "middle", "expected"), [
    ("交易 任务 服务", 0.98, "", "trader_screen"),
    ("交 易 | 任 务 / 服 务", 0.96, "", "trader_screen"),
    ("交易任务服务", 0.45, "", "trader_screen"),
    ("交易任务服务", 0.44, "", None),
    ("交易", 0.99, "任务 服务", None),
    ("任务 服务", 0.95, "", None),
    ("交易 任务", 0.95, "", None),
    ("服务 任务 交易", 0.95, "", None),
    ("交易记录 任务 服务", 0.95, "", None),
    ("装备 交易 任务 服务", 0.95, "", None),
    ("总览 装备 健康 任务", 0.95, "交易任务服务", None),
    ("总览 装备 健康 任务", 0.95, "购买 出售", None),
    ("仓库", 0.98, "", None),
    ("购买 出售", 0.98, "", "trader_screen"),
    ("TRADING TASKS SERVICES", 0.95, "", "trader_screen"),
    ("BUY SELL", 0.95, "", "trader_screen"),
    ("", 0.8, "FLEA MARKET", "flea_market"),
])
def test_top_menu_distinguishes_trading_from_inventory(monkeypatch, left, confidence, middle, expected):
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    engine = OcrEngine()
    read = Mock(side_effect=[(left, confidence), (middle, 0.95)])
    monkeypatch.setattr(engine, "_run_rec_only", read)
    assert engine.detect_negative_ui_screen(frame) == expected
    assert read.call_count <= 2


@pytest.mark.parametrize("grid_visible", [False, True])
def test_trader_navigation_stops_f2_before_scanning_grid(tmp_path, monkeypatch, grid_visible):
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    engine = OcrEngine()
    monkeypatch.setattr(engine, "_run_rec_only", Mock(side_effect=[("交易任务服务", 0.99), ("", 0.0)]))
    detect = Mock(side_effect=AssertionError("Merchant inventory passed the menu check"))
    pipeline = HybridVisionPipeline(
        cfg=AppConfig(data=DataConfig(data_dir=tmp_path)),
        db=PriceDatabase(tmp_path / "prices.db"),
        icon_index=IconIndex(buckets={}),
        ocr=engine,
        skip_state_gate=False,
        rtmdet_detector=SimpleNamespace(available=True, detect=detect),
    )
    monkeypatch.setattr(pipeline.state_detector, "detect_raw", lambda *a, **kw: grid_visible)
    result = pipeline.scan_snapshot_high_precision(frame)
    assert result.inventory_open is False
    assert result.tags == result.results == []
    detect.assert_not_called()
