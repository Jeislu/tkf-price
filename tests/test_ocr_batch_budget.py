"""F2 下观察同组待核物资进入拼图 OCR 的顺序与超时保护。"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tkf_price.config import AppConfig
from tkf_price.models import GridCellBox, RecognitionResult
from tkf_price.vision.grid_detector import GridDetectionOutput
from tkf_price.vision.pipeline import HybridVisionPipeline
from tkf_price.vision.rtmdet_detector import CLS_SHORTNAME_TEXT, DetBox, RtmDetDetectionResult


@pytest.mark.parametrize(
    ("initial_ms", "batch_ms", "count"),
    [(0, 0, 13), (1900, 0, 13), (1900, 500, 13), (1900, 180, 13), (1750, 180, 25), (0, 0, 25)],
)
def test_same_items_keep_ocr_neighbors_until_time_runs_out(tmp_path, monkeypatch, initial_ms, batch_ms, count):
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    cells = [GridCellBox(16 + i * 64, 100, 63, 63, 1, 1) for i in range(count)]
    frame = np.zeros((360, 64 * count + 68, 3), dtype=np.uint8)
    for i, cell in enumerate(cells):
        frame[cell.y:cell.y + cell.h, cell.x:cell.x + cell.w] = i + 1

    now = 10.0
    monkeypatch.setattr("tkf_price.vision.pipeline.time", SimpleNamespace(perf_counter=lambda: now))
    calls = []

    def batch(queries, *, enhanced, chunk_size):
        nonlocal now
        assert len(queries) <= chunk_size
        calls.append((enhanced, [int(crop[10, 10, 0]) for crop, _, _ in queries]))
        now += batch_ms / 1000
        return [("", 0.0)] * len(queries)

    def undecided(*, cell, **kwargs):
        nonlocal now
        now = 10 + initial_ms / 1000
        return RecognitionResult(cell, None, 0.0, True, "unknown", ocr_text="待核"), None, None, False

    pipe = HybridVisionPipeline(
        cfg=cfg, db=SimpleNamespace(get=lambda uid: None),
        icon_index=SimpleNamespace(match_batch=Mock(return_value=[[] for _ in cells])),
        ocr=SimpleNamespace(enabled=True, read_short_names_batch_precise=batch),
        skip_state_gate=True, enable_ctc=False, enable_lab_reranker=False,
    )
    pipe.grid_detector.detect = Mock(return_value=GridDetectionOutput(63.0, [], cells))
    pipe._finalize_cell_recognition = undecided
    pipe._fuse_visual_and_shortname = Mock(return_value=None)
    out = pipe.scan_snapshot_high_precision(frame, max_budget_sec=2.75)
    assert not out.tags
    if count == 25:
        # 前两批有 24 个未解格。还剩 640 ms 时应让前排格子优先精读，时间充裕则处理全部。
        assert calls[:2] == [(False, list(range(1, 13))), (False, list(range(13, 25)))]
        if batch_ms:
            assert calls[2:] == [(True, [1, 2, 3, 4]), (True, [5, 6, 7, 8])]
            assert out.circuit_breakers["w2_budget_cut"] == 1
            assert out.circuit_breakers["w3_budget_cut"] == 16
        else:
            assert calls[2] == (False, [25])
            assert calls[3:] == [(True, list(range(i, min(i + 4, 26)))) for i in range(1, 26, 4)]
            assert "w2_budget_cut" not in out.circuit_breakers
            assert "w3_budget_cut" not in out.circuit_breakers
    elif batch_ms == 500:
        assert calls == [(False, list(range(1, 13)))]
        assert out.circuit_breakers["w2_budget_cut"] == 1
        assert out.circuit_breakers["w3_budget_cut"] == 12
    elif batch_ms == 180:
        assert calls == [(False, list(range(1, 13))), (False, [13]), (True, [1, 2, 3, 4])]
        assert "w2_budget_cut" not in out.circuit_breakers
        assert out.circuit_breakers["w3_budget_cut"] == 9
    else:
        assert calls == [
            (False, list(range(1, 13))), (False, [13]),
            (True, [1, 2, 3, 4]), (True, [5, 6, 7, 8]), (True, [9, 10, 11, 12]), (True, [13]),
        ]


@pytest.mark.parametrize(
    ("boxes", "allow_inv"), [(80, True), (240, False)],
)
def test_crowded_snapshot_prioritizes_first_reads_over_inversion(tmp_path, monkeypatch, boxes, allow_inv):
    # 两张 240 格画面，同样用掉 330 ms。只有第二张有 240 个需要批量解码的文字框。
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    cells = [GridCellBox(70 + (i % 20) * 64, 90 + (i // 20) * 64, 63, 63, 1, 1) for i in range(240)]
    titles = [DetBox(c.x + 18, c.y + 3, 40, 12, .96, CLS_SHORTNAME_TEXT) for c in cells[:boxes]]
    now = 10.0
    monkeypatch.setattr("tkf_price.vision.pipeline.time", SimpleNamespace(perf_counter=lambda: now))

    def detect(frame):
        nonlocal now
        now += .33
        return RtmDetDetectionResult(shortnames=titles)

    batch = Mock(return_value=[("", 0.0, None)] * boxes)
    single = Mock(return_value=("", 0.0))
    ocr = SimpleNamespace(
        enabled=True, read_short_names_from_boxes_batch_with_probs=batch, read_short_name=single,
        read_short_names_batch_precise=lambda queries, **kw: [("", 0.0)] * len(queries),
    )
    pipe = HybridVisionPipeline(
        cfg=cfg, db=SimpleNamespace(get=lambda uid: None),
        icon_index=SimpleNamespace(match_batch=Mock(return_value=[[] for _ in cells])),
        ocr=ocr, skip_state_gate=True, enable_ctc=False, enable_lab_reranker=False,
    )
    pipe.rtmdet_detector = SimpleNamespace(available=True, detect=detect)
    pipe.grid_detector.snap_from_detector = Mock(return_value=GridDetectionOutput(63.0, [], cells))
    result = pipe.scan_snapshot_high_precision(np.zeros((1080, 1920, 3), dtype=np.uint8), max_budget_sec=2.75)
    assert not result.tags
    assert batch.call_count == 1 and len(batch.call_args.args[1]) == boxes
    assert batch.call_args.kwargs["allow_inv_pass"] is allow_inv
    assert single.call_count == len(cells)
    assert all(call.kwargs["allow_inv_pass"] is allow_inv for call in single.call_args_list)
    assert result.circuit_breakers.get("w1_inv_cut", 0) == (0 if allow_inv else 240)


@pytest.mark.parametrize(("elapsed", "cut"), [(0.80, "w2_budget_cut"), (1.09, "post_deep_cut")])
def test_short_budget_keeps_cheap_fusion_separate_from_extra_inference(tmp_path, monkeypatch, elapsed, cut):
    # 1.25 秒内，余 450 ms 仍能复用已有证据，余 160 ms 则应为收尾保留时间。
    # 两种情况都不应再启动昂贵的拼图识别。
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    cell = GridCellBox(100, 150, 63, 63, 1, 1)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    now = 5.0
    monkeypatch.setattr("tkf_price.vision.pipeline.time", SimpleNamespace(perf_counter=lambda: now))

    def empty_read(*args, **kwargs):
        nonlocal now
        now += elapsed
        return "", 0.0

    extra_read = Mock(side_effect=AssertionError("out of budget"))
    pipe = HybridVisionPipeline(
        cfg=cfg, db=SimpleNamespace(get=lambda uid: None),
        icon_index=SimpleNamespace(match_batch=Mock(return_value=[[]])),
        ocr=SimpleNamespace(enabled=True, read_short_name=empty_read, read_short_names_batch_precise=extra_read),
        skip_state_gate=True, enable_ctc=False, enable_lab_reranker=False,
    )
    pipe.grid_detector.detect = Mock(return_value=GridDetectionOutput(63.0, [], [cell]))
    out = pipe.scan_snapshot_high_precision(frame, max_budget_sec=1.25)
    assert out.inventory_open and not out.tags
    assert out.circuit_breakers.get(cut) == 1
    assert set(out.circuit_breakers) & {"w2_budget_cut", "post_deep_cut"} == {cut}
    extra_read.assert_not_called()
