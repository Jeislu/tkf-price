"""彩色普通钥匙的有限顶栏重读：只验证证据门控与原融合交接，零模型/网络。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tkf_price.config import AppConfig
from tkf_price.data.icon_index import VisualCandidate
from tkf_price.models import GridCellBox, ItemRecord, RecognitionResult
from tkf_price.vision.grid_detector import GridDetectionOutput
from tkf_price.vision.pipeline import HybridVisionPipeline


def _fixture():
    item = ItemRecord(
        uid="candidate", name="测试门卡", short_name="蓝卡", en_short_name="Blue",
        tags=["keys"], width=1, height=1, best_price=300_000,
    )
    cell = GridCellBox(100, 100, 63, 63, 1, 1)
    current = RecognitionResult(cell, None, 0.85, True, "unknown", ocr_text="卡", ocr_conf=1.0)
    vc = VisualCandidate(item.uid, 0.86, 0.97, 0.93, False, False, [])
    pipe = HybridVisionPipeline.__new__(HybridVisionPipeline)
    pipe._cfg = AppConfig()
    pipe._active_cell_px = 63.0
    pipe._active_budget_deadline_ts = 0.0
    pipe.db = SimpleNamespace(get=lambda uid: item if uid == item.uid else None)
    probs = np.asarray([[0.1, 0.9]], dtype=np.float32)
    pipe.ocr = SimpleNamespace(
        enabled=True,
        read_short_name_from_box_with_probs=Mock(return_value=(item.short_name, 0.97, probs)),
    )
    pipe._extract_fg_color_stats = Mock(return_value=(140, 130, 114, 65, 240, 1))
    index = SimpleNamespace(
        get_fg_color_stats=Mock(return_value=(180, 129, 115, 55, 255, 1)),
        score_specific_uids_detailed=Mock(return_value={item.uid: (0.96, 0.95, 0.94)}),
    )
    fused = replace(current, item=item, confidence=0.98, is_low_confidence=False, matched_via="icon+ocr")
    pipe._fuse_visual_and_shortname = Mock(return_value=fused)
    pipe._guard_key_price_ambiguity = Mock(side_effect=lambda rec, _index: rec)
    crop = np.zeros((63, 63, 3), dtype=np.uint8)
    return pipe, index, current, vc, crop, probs


def _recover(pipe, index, current, vc, crop):
    return pipe._try_recover_key_title(
        current, crop, [vc], icon_index=index, deep_index=None, q_embs=None,
    )


def test_complete_real_shortname_uses_original_fusion_and_corresponding_probs():
    pipe, index, current, vc, crop, probs = _fixture()
    result, attempted = _recover(pipe, index, current, vc, crop)
    assert attempted and result.item.uid == vc.uid
    call = pipe._fuse_visual_and_shortname.call_args.kwargs
    assert call["ocr_text"] == "蓝卡" and call["ocr_conf"] == 0.97
    assert call["rec_probs"] is probs and call["visual_cands"] == [vc]
    assert pipe.ocr.read_short_name_from_box_with_probs.call_count == 1
    pipe._guard_key_price_ambiguity.assert_called_once()


@pytest.mark.parametrize("with_candidate", [False, True])
def test_low_confidence_icon_still_needs_complete_text_and_fusion(with_candidate):
    pipe, index, current, vc, crop, probs = _fixture()
    tentative = pipe.db.get(vc.uid) if with_candidate else None
    current = replace(current, item=tentative, matched_via="icon", ocr_text="黄卡", ocr_conf=.50)
    result, attempted = _recover(pipe, index, current, vc, crop)
    assert attempted and result is pipe._fuse_visual_and_shortname.return_value
    assert result.item.uid == vc.uid and not result.is_low_confidence
    assert pipe._fuse_visual_and_shortname.call_args.kwargs["rec_probs"] is probs
    pipe._guard_key_price_ambiguity.assert_called_once()


@pytest.mark.parametrize("state", ["accepted", "conflict", "override", "stack", "searching", "partial", "disagree"])
def test_low_confidence_reread_cannot_bypass_other_decisions(state):
    pipe, index, current, vc, crop, probs = _fixture()
    item = pipe.db.get(vc.uid)
    current = replace(current, item=item, matched_via="icon")
    if state == "accepted":
        current.is_low_confidence = False
    elif state == "conflict":
        current.item = replace(item, uid="other")
    elif state == "override":
        current.override_price = 8500
    elif state == "stack":
        current.stack_count = 2
    elif state == "searching":
        current.cell.is_searching = True
    elif state in ("partial", "disagree"):
        text = "黄卡" if state == "disagree" else "卡"
        pipe.ocr.read_short_name_from_box_with_probs.return_value = (text, .98, probs)
    result, attempted = _recover(pipe, index, current, vc, crop)
    assert attempted == (state in ("partial", "disagree"))
    if state == "disagree":
        assert result.matched_via == "price_ambiguous" and result.item is None
    else:
        assert result is current
    if not attempted:
        pipe.ocr.read_short_name_from_box_with_probs.assert_not_called()
    pipe._fuse_visual_and_shortname.assert_not_called()


@pytest.mark.parametrize("mode", ["slot_blocked", "ambiguous_twin", "ctc_ambiguous", "price_ambiguous", "ambiguous_clipped"])
def test_protected_rejections_never_trigger_reread(mode):
    pipe, index, current, vc, crop, _ = _fixture()
    current.matched_via = mode
    result, attempted = _recover(pipe, index, current, vc, crop)
    assert result is current and not attempted
    pipe.ocr.read_short_name_from_box_with_probs.assert_not_called()


@pytest.mark.parametrize("kind", ["clipped", "small", "twin", "weak", "gray", "wrong_color", "occluded_shape", "missing", "nan", "contradiction", "budget"])
def test_insufficient_or_conflicting_visual_evidence_does_not_read(kind):
    pipe, index, current, vc, crop, _ = _fixture()
    if kind == "clipped":
        current.cell.h = 40
    elif kind == "small":
        current.cell.w = current.cell.h = 45
    elif kind == "twin":
        vc.has_visual_twin = True
    elif kind == "weak":
        vc.score = 0.6
    elif kind == "gray":
        index.get_fg_color_stats.return_value = (180, 128, 128, 0, 255, 1)
    elif kind == "wrong_color":
        index.get_fg_color_stats.return_value = (180, 160, 150, 55, 255, 1)
    elif kind == "occluded_shape":
        index.score_specific_uids_detailed.return_value = {vc.uid: (0.82, 0.96, 0.7)}
    elif kind == "missing":
        index.get_fg_color_stats.return_value = None
    elif kind == "nan":
        index.score_specific_uids_detailed.return_value = {vc.uid: (float("nan"), 0.96, 0.94)}
    elif kind == "contradiction":
        current.ocr_text, current.ocr_conf = "黄卡", 0.99
    elif kind == "budget":
        pipe._active_budget_deadline_ts = 1.0
    result, attempted = _recover(pipe, index, current, vc, crop)
    assert result is current and not attempted
    pipe.ocr.read_short_name_from_box_with_probs.assert_not_called()


@pytest.mark.parametrize("text,conf", [("卡", 1.0), ("蓝卡", 0.84), ("", 0.0), ("蓝卡", float("nan"))])
def test_no_full_text_evidence_cannot_create_price(text, conf):
    pipe, index, current, vc, crop, probs = _fixture()
    pipe.ocr.read_short_name_from_box_with_probs.return_value = (text, conf, probs)
    result, attempted = _recover(pipe, index, current, vc, crop)
    assert result is current and attempted
    assert pipe.ocr.read_short_name_from_box_with_probs.call_count == 2
    pipe._fuse_visual_and_shortname.assert_not_called()


def test_first_strong_conflicting_read_cannot_be_retried_until_expected_name():
    pipe, index, current, vc, crop, probs = _fixture()
    pipe.ocr.read_short_name_from_box_with_probs.side_effect = [("黄卡", 0.99, probs), ("蓝卡", 0.99, probs)]
    result, _ = _recover(pipe, index, current, vc, crop)
    assert result.item is None and result.matched_via == "price_ambiguous"
    assert result.ocr_text == "黄卡" and result.ocr_conf == 0.99
    assert pipe.ocr.read_short_name_from_box_with_probs.call_count == 1
    pipe._fuse_visual_and_shortname.assert_not_called()


def test_narrow_reread_keeps_real_text_and_cannot_override_fusion_rejection():
    pipe, index, current, vc, crop, probs = _fixture()
    pipe.ocr.read_short_name_from_box_with_probs.side_effect = [("卡", 1.0, probs), ("蓝卡", 0.98, probs)]
    pipe._fuse_visual_and_shortname.return_value = replace(current, matched_via="price_ambiguous")
    result, attempted = _recover(pipe, index, current, vc, crop)
    assert result is pipe._fuse_visual_and_shortname.return_value and attempted
    assert result.matched_via == "price_ambiguous" and result.item is None
    assert pipe.ocr.read_short_name_from_box_with_probs.call_count == 2
    assert pipe._fuse_visual_and_shortname.call_args.kwargs["ocr_text"] == "蓝卡"


def test_color_suppression_preserves_gray_strokes_and_passes_real_confidence():
    pipe, index, current, vc, crop, probs = _fixture()
    crop[:] = [220, 20, 60]
    crop[4:7, 46:49] = 190
    pipe.ocr.read_short_name_from_box_with_probs.return_value = ("蓝卡", 0.86, probs)
    _recover(pipe, index, current, vc, crop)
    strip = pipe.ocr.read_short_name_from_box_with_probs.call_args.args[0]
    assert np.all(strip[0] == 0) and (strip == 190).sum() == 3 * 3 * 3
    assert pipe._fuse_visual_and_shortname.call_args.kwargs["ocr_conf"] == 0.86


@pytest.mark.parametrize("mode", ["ctc_ambiguous", "price_ambiguous"])
@pytest.mark.parametrize("initial", ["unknown", "icon"])
def test_f2_budget_cut_cannot_restore_visual_tag_after_reread_veto(tmp_path, monkeypatch, mode, initial):
    fixture, index, current, vc, _, _ = _fixture()
    item = replace(fixture.db.get(vc.uid), best_price=20_000)
    fixture.cfg.data.data_dir = str(tmp_path)
    index.match_batch = Mock(return_value=[[vc]])
    index.get_identical_icon_uids = Mock(return_value=[])
    pipe = HybridVisionPipeline(
        cfg=fixture.cfg, db=SimpleNamespace(get=lambda uid: item, dim_candidate_uids=lambda *_: [item.uid]),
        icon_index=index, ocr=fixture.ocr,
        skip_state_gate=True, enable_ctc=False, enable_lab_reranker=False,
    )
    pipe.grid_detector.detect = Mock(return_value=GridDetectionOutput(63.0, [], [current.cell]))
    pipe._extract_fg_color_stats = fixture._extract_fg_color_stats
    # The old visual-only path would quote this item. Its first read finishes
    # with 600 ms remaining, enough to reread but too little for Wave 2.
    fallback = pipe._fallback_visual_decision(current.cell, [vc], current.ocr_text, current.ocr_conf)
    assert fallback.item is item and not fallback.is_low_confidence
    now = 10.0
    monkeypatch.setattr("tkf_price.vision.pipeline.time", SimpleNamespace(perf_counter=lambda: now))

    def first_read(**kwargs):
        nonlocal now
        now += 0.4
        unconfirmed = replace(current, matched_via=initial, item=item if initial == "icon" else None)
        return unconfirmed, None, None, False

    pipe._finalize_cell_recognition = first_read
    pipe._fuse_visual_and_shortname = Mock(side_effect=[None, replace(current, matched_via=mode)])
    out = pipe.scan_snapshot_high_precision(np.zeros((360, 640, 3), dtype=np.uint8), max_budget_sec=1.0)
    assert out.circuit_breakers["w2_budget_cut"] == 1
    assert pipe._fuse_visual_and_shortname.call_args.kwargs["ocr_text"] == "蓝卡"
    assert out.tags == [] and len(out.results) == 1
    assert out.results[0].item is None and out.results[0].matched_via == mode


def test_identical_icon_price_guard_still_vetoes_successful_fusion():
    pipe, index, current, vc, crop, _ = _fixture()
    guarded = replace(current, matched_via="ambiguous_twin")
    pipe._guard_key_price_ambiguity.return_value = guarded
    pipe._guard_key_price_ambiguity.side_effect = None
    result, attempted = _recover(pipe, index, current, vc, crop)
    assert attempted and result is guarded and result.item is None
