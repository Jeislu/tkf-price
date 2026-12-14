"""F2 下观察同组待核物资进入拼图 OCR 的顺序与超时保护。"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tkf_price.config import AppConfig
from tkf_price.models import GridCellBox, RecognitionResult
from tkf_price.vision.grid_detector import GridDetectionOutput
from tkf_price.vision.pipeline import HybridVisionPipeline


@pytest.mark.parametrize(("initial_ms", "batch_ms"), [(0, 0), (1900, 0), (1900, 500), (1900, 180)])
def test_same_items_keep_ocr_neighbors_until_time_runs_out(tmp_path, monkeypatch, initial_ms, batch_ms):
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    cells = [GridCellBox(16 + i * 64, 100, 63, 63, 1, 1) for i in range(13)]
    frame = np.zeros((360, 900, 3), dtype=np.uint8)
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
    if batch_ms == 500:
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
