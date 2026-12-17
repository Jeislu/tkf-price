"""离线验证视觉词表与流式缓存的价格刷新边界，不加载模型或请求真实服务。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from priced_catalog import save_priced_catalog

from tkf_price.config import AppConfig
from tkf_price.data import price_db
from tkf_price.data.icon_index import IconIndex, VisualCandidate
from tkf_price.data.market_depth import MarketQuote
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import build_overlay_tag, build_scan_history_entry
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.main import refresh_frame_prices
from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult
from tkf_price.vision import pipeline as pipeline_module
from tkf_price.vision.ctc_scorer import HybridCtcScorer
from tkf_price.vision.frame_cache import CellFrameCache, LiveOcrCache
from tkf_price.vision.grid_detector import GridDetectionOutput
from tkf_price.vision.pipeline import FrameOutput, HybridVisionPipeline
from tkf_price.vision.weapon_inspector import DetectedInspectWindow
from tkf_price.vision.yolo_detector import YoloBox

A, B, C = "a" * 24, "b" * 24, "c" * 24
VOCAB = ["blank", "甲", "乙", "丙", "丁"]


def _catalog(db: PriceDatabase) -> None:
    save_priced_catalog(db, SyncPayload(
        items=[
            ItemRecord(uid=uid, name=f"材料{sn}", short_name=sn, width=1, height=1,
                       best_price=price, best_source=PriceSource.FLEA, tags=["barter"])
            for uid, sn, price in ((A, "甲", 10_000), (B, "乙", 12_000), (C, "丙", 14_000))
        ],
        source_endpoint="test:pve", usd_to_rub=150, eur_to_rub=165,
        synced_at=datetime.now(UTC).isoformat(),
    ))


def _quote(db: PriceDatabase, uid: str, value: int) -> None:
    now = datetime.now(UTC).isoformat()
    db.save_market_quotes([MarketQuote(uid, 40 if value else 0, value,
                                       "band" if value else "empty", now, now)])


def _pipe(tmp_path: Path, db: PriceDatabase | None = None) -> HybridVisionPipeline:
    if db is None:
        db = PriceDatabase(tmp_path / "prices.db")
        _catalog(db)
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    cfg.vision.stable_frames_required = 1
    cfg.vision.max_ocr_per_frame = 0
    return HybridVisionPipeline(
        cfg, db, IconIndex({}),
        ocr=SimpleNamespace(enabled=True, get_rec_vocab=Mock(return_value=VOCAB)),
        rtmdet_detector=SimpleNamespace(available=False),
        yolo_detector=SimpleNamespace(available=False), skip_state_gate=True,
    )


def test_eligibility_deltas_match_full_rebuild_for_rotated_and_duplicate_names(tmp_path, monkeypatch):
    db = PriceDatabase(tmp_path / "rotation.db")
    stamp = datetime.now(UTC).isoformat()
    # 旋转后属于同一桶，甲的双语简称归一后重复，只能计算一次。
    other = "d" * 24
    items = [
        ItemRecord(A, "材料甲", "布", en_short_name=" 布 ", width=1, height=2, slots=2),
        ItemRecord(B, "材料乙", "布", en_short_name="Cloth", width=2, height=1, slots=2),
        ItemRecord(C, "材料丙", "布", en_short_name="Cloth", width=1, height=1, slots=1),
        ItemRecord(other, "材料丁", "织物", slots=3),
    ]
    db.save_sync_payload(SyncPayload(items, "offline", 1, 1, stamp))
    monkeypatch.setattr(db, "_reload_locked", lambda: pytest.fail("改价不应经磁盘重建目录"))
    for eligible in ({A, B, C}, {B}, {A, C}, {A}, set(), {other}, {A, B, C, other}):
        before = db._snap
        unchanged = before.dim_short_counts.copy()
        prior_token = db.recognition_token
        batch = [
            MarketQuote(it.uid, 20, 80_000, "band", stamp, stamp)
            if it.uid in eligible else MarketQuote(it.uid, 0, 0, "empty", stamp, stamp)
            for it in items
        ]
        assert db.save_market_quotes(batch) == 4
        assert before.dim_short_counts == unchanged and db.recognition_token is not prior_token
        assert db._snap.uid_norm_forms is before.uid_norm_forms
        for w, h in ((1, 2), (2, 1)):
            assert db.count_same_shortname_in_dim("布", w, h) == len({A, B} & eligible)
            assert db.count_same_shortname_in_dim("Cloth", w, h) == int(B in eligible)
        assert db.count_same_shortname_in_dim("布", 1, 1) == int(C in eligible)
        assert db.count_same_shortname_in_dim("织物", 1, 3) == int(other in eligible)
        rebuilt = PriceDatabase(db.db_path)
        assert db._snap.dim_short_counts == rebuilt._snap.dim_short_counts
        assert db._snap.by_uid == rebuilt._snap.by_uid
        assert db.candidates_by_dims(1, 2) == rebuilt.candidates_by_dims(1, 2)
        assert db.match_short_name("布") == rebuilt.match_short_name("布")


def test_catalog_rename_replaces_old_aliases_but_keeps_same_name_members_distinct(tmp_path):
    db = PriceDatabase(tmp_path / "names.db")
    stamp = datetime.now(UTC).isoformat()
    a = ItemRecord(A, "白色电线", "电线", en_name="White Wire", en_short_name="Wire", trader_price_rub=50)
    b = replace(a, uid=B, trader_price_rub=100)
    db.save_sync_payload(SyncPayload([a, b], "offline", 1, 1, stamp))
    assert [it.uid for it, score in db.match_short_name("Wire", min_score=100)] == [B, A]
    renamed = replace(b, name="蓝色数据线", short_name="数据线", en_name="Blue Cable", en_short_name="Cable")
    db.save_sync_payload(SyncPayload([a, renamed], "offline", 1, 1, stamp))
    assert db._snap.norm_name_to_uids == {"白色电线": [A], "whitewire": [A], "蓝色数据线": [B], "bluecable": [B]}
    assert [it.uid for it, score in db.match_short_name("Wire", min_score=100)] == [A]
    assert [it.uid for it, score in db.match_short_name("Cable", min_score=100)] == [B]


def test_ctc_reuses_vocabulary_for_amount_updates_and_rebuilds_for_catalog_changes(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path)
    build = Mock(wraps=HybridCtcScorer)
    monkeypatch.setattr(pipeline_module, "HybridCtcScorer", build)
    first = pipe._get_ctc_scorer()
    assert first is not None
    token = pipe.db.recognition_token
    old_snapshot = pipe.db._snap
    for amount in (11_000, 20_000, 30_000):
        _quote(pipe.db, A, amount)
        assert pipe.db._snap is not old_snapshot
        assert pipe.db.recognition_token is token
        assert pipe._get_ctc_scorer() is first
    assert build.call_count == 1
    pipe.db.reload()
    reloaded = pipe._get_ctc_scorer()
    assert reloaded is not None and reloaded is not first
    assert reloaded.recognition_token is pipe.db.recognition_token
    _quote(pipe.db, B, 0)
    without_b = pipe._get_ctc_scorer()
    assert without_b is not None and without_b is not reloaded
    assert B not in without_b._uid_to_shortnames
    _quote(pipe.db, B, 15_000)
    restored = pipe._get_ctc_scorer()
    assert restored is not None and restored is not without_b
    assert B in restored._uid_to_shortnames
    assert build.call_count == 4


def test_expiring_only_market_price_removes_eligibility_without_a_full_reload(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path)
    current = datetime.now(UTC)
    _quote(pipe.db, B, 15_000)
    scorer = pipe._get_ctc_scorer()
    assert B in scorer._uid_to_shortnames
    assert pipe.db.count_same_shortname_in_dim("乙", 1, 1) == 1

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return (current + timedelta(days=1, seconds=1)).astimezone(tz)

    monkeypatch.setattr(price_db, "datetime", Clock)
    monkeypatch.setattr(pipe.db, "_reload_locked", lambda: pytest.fail("跨零价不应重读全库"))
    assert pipe.db.refresh_market_age() > 0
    assert pipe.db.get(B).best_price == 0 and pipe.db.get(B).market_state == "expired"
    assert pipe.db.count_same_shortname_in_dim("乙", 1, 1) == 0
    updated = pipe._get_ctc_scorer()
    assert updated is not None and updated is not scorer and B not in updated._uid_to_shortnames
    assert B in scorer._uid_to_shortnames


def test_quote_arriving_between_identical_cells_cannot_split_the_displayed_total(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path)
    db = pipe.db
    rows = [RecognitionResult(GridCellBox(x, 0, 64, 64, 1, 1), db.get(A), .99, False, "icon") for x in (0, 64)]
    original = FrameOutput(True, 64.0, [build_overlay_tag(r, pipe.cfg.display) for r in rows],
                           rows, 10.0, grid_regions=[(0, 0, 128, 64, 1, 2)])
    _quote(db, A, 20_000)
    get = db.get
    with ThreadPoolExecutor(max_workers=1) as pool:
        published = []

        def during_presentation(uid):
            result = get(uid)
            if not published:
                pool.submit(_quote, db, A, 30_000).result(timeout=3)
                published.append(True)
            return result

        monkeypatch.setattr(db, "get", during_presentation)
        current = refresh_frame_prices(original, db, pipe.cfg)
        assert published and get(A).best_price == 30_000
        assert [t.price for t in current.tags] == [20_000, 20_000]
        assert current.region_summaries[0].total_price == 40_000
        latest = refresh_frame_prices(current, db, pipe.cfg)
        assert [t.price for t in latest.tags] == [30_000, 30_000]
        assert latest.region_summaries[0].total_price == 60_000
        assert [t.price for t in original.tags] == [10_000, 10_000]


@pytest.mark.parametrize("failure", ["empty", "missing", "vocab_error", "build_error"])
@pytest.mark.parametrize("recovery", ["reset", "replacement"])
def test_changed_catalog_failure_is_latched_until_reset_or_ocr_replacement(tmp_path, monkeypatch, failure, recovery):
    pipe = _pipe(tmp_path)
    first = pipe._get_ctc_scorer()
    assert first is not None
    pipe.db.reload()
    pipe.ocr = SimpleNamespace(enabled=True, get_rec_vocab=Mock(return_value=VOCAB))
    if failure == "empty":
        pipe.ocr.get_rec_vocab.return_value = []
    elif failure == "missing":
        del pipe.ocr.get_rec_vocab
    elif failure == "vocab_error":
        pipe.ocr.get_rec_vocab.side_effect = RuntimeError("unavailable vocabulary")
    elif failure == "build_error":
        monkeypatch.setattr(pipeline_module, "HybridCtcScorer", Mock(side_effect=RuntimeError("unavailable scorer")))
    assert pipe._get_ctc_scorer() is None
    calls = pipe.ocr.get_rec_vocab.call_count if hasattr(pipe.ocr, "get_rec_vocab") else 0
    assert pipe._get_ctc_scorer() is None
    assert (pipe.ocr.get_rec_vocab.call_count if hasattr(pipe.ocr, "get_rec_vocab") else 0) == calls
    assert pipe._ctc_scorer is None
    # 同代恢复输入不会每格重试；显式 reset 或替换 OCR 后才能恢复。
    token = pipe.db.recognition_token
    pipe.ocr.get_rec_vocab = Mock(return_value=VOCAB)
    monkeypatch.setattr(pipeline_module, "HybridCtcScorer", HybridCtcScorer)
    assert pipe._get_ctc_scorer() is None
    if recovery == "reset":
        pipe.reset()
    else:
        pipe.ocr = SimpleNamespace(enabled=True, get_rec_vocab=Mock(return_value=VOCAB))
    rebuilt = pipe._get_ctc_scorer()
    assert pipe.db.recognition_token is token
    assert rebuilt is not None and rebuilt is not first


def _single_character_probs(vocab, char):
    probs = np.full((3, len(vocab)), 1e-6, dtype=np.float32)
    probs[0, 0] = probs[2, 0] = 0.99
    probs[1, vocab.index(char)] = 0.99
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


@pytest.mark.parametrize("reordered", [False, True])
def test_ctc_prewarm_checks_the_ordered_character_table_of_another_ocr(tmp_path, reordered):
    pipe = _pipe(tmp_path)
    shared = pipe._get_ctc_scorer()
    other = _pipe(tmp_path, pipe.db)
    vocab = ["blank", "乙", "甲", "丙", "丁"] if reordered else list(VOCAB)
    other.ocr.get_rec_vocab.return_value = vocab
    other._ctc_scorer = shared
    other._ctc_db_token = pipe._ctc_db_token
    other._ctc_init_attempted = True
    scorer = other._get_ctc_scorer()
    assert scorer is not None
    assert (scorer is shared) is (not reordered)
    result = scorer.score_cell(_single_character_probs(vocab, "甲"), 1, 1)
    assert result is not None and result.best_short_name == "甲"
    assert A in result.uid_logp
    calls = other.ocr.get_rec_vocab.call_count
    assert other._get_ctc_scorer() is scorer
    assert other.ocr.get_rec_vocab.call_count == calls


@pytest.mark.parametrize("disabled", ["ocr", "ctc"])
def test_disabling_ocr_or_ctc_never_returns_a_previously_built_scorer(tmp_path, disabled):
    pipe = _pipe(tmp_path)
    assert pipe._get_ctc_scorer() is not None
    if disabled == "ocr":
        pipe.ocr.enabled = False
    else:
        pipe.enable_ctc = False
    assert pipe._get_ctc_scorer() is None
    assert pipe._ctc_scorer is None


@pytest.mark.parametrize("replace_source", ["ocr", "engine"])
def test_replacing_the_ocr_source_revalidates_character_order(tmp_path, replace_source):
    pipe = _pipe(tmp_path)
    pipe.ocr._engine = object()
    first = pipe._get_ctc_scorer()
    vocab = ["blank", "乙", "甲", "丙", "丁"]
    if replace_source == "ocr":
        pipe.ocr = SimpleNamespace(enabled=True, _engine=object(), get_rec_vocab=Mock(return_value=vocab))
    else:
        pipe.ocr._engine = object()
        pipe.ocr.get_rec_vocab.return_value = vocab
    second = pipe._get_ctc_scorer()
    assert second is not None and second is not first
    result = second.score_cell(_single_character_probs(vocab, "甲"), 1, 1)
    assert result is not None and result.best_short_name == "甲"


def test_catalog_change_during_ctc_build_discards_the_old_vocabulary(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path)
    built, release = Event(), Event()

    def build(db, ocr_vocab):
        scorer = HybridCtcScorer(db, ocr_vocab)
        built.set()
        assert release.wait(3), "test failed to release the vocabulary constructor"
        return scorer

    factory = Mock(side_effect=build)
    monkeypatch.setattr(pipeline_module, "HybridCtcScorer", factory)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(pipe._get_ctc_scorer)
        try:
            assert built.wait(3), "constructor was not reached"
            pipe.db.reload()
        finally:
            release.set()
        assert pending.result(timeout=3) is None
        assert pipe._ctc_scorer is None
        futures = [pool.submit(pipe._get_ctc_scorer) for _ in range(4)]
        scorers = [future.result(timeout=3) for future in futures]
    assert scorers[0] is not None
    assert all(scorer is scorers[0] for scorer in scorers)
    assert scorers[0].recognition_token is pipe.db.recognition_token
    assert factory.call_count == 2


def test_live_cache_preserves_equal_amount_quotes_and_recomputes_for_every_real_price_change(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path)
    cell = GridCellBox(32, 32, 64, 64, 1, 1)
    frame = np.full((160, 240, 3), 20, dtype=np.uint8)
    frame[40:80, 46:70] = 170
    candidates = [VisualCandidate(A, 0.99, 0.99, 0.99, False, False, []),
                  VisualCandidate(B, 0.55, 0.55, 0.55, False, False, [])]
    matching = Mock(return_value=[candidates])
    monkeypatch.setattr(pipe.icon_index, "match_batch", matching)
    monkeypatch.setattr(pipe.grid_detector, "detect", Mock(return_value=GridDetectionOutput(63.0, [], [cell])))
    first = pipe.process_frame(frame)
    assert first.tags[0].price == 10_000
    history = build_scan_history_entry(first.tags, [], elapsed_ms=first.elapsed_ms)
    assert history is not None
    assert pipe.process_frame(frame).tags[0].price == 10_000
    assert matching.call_count == 1
    for _ in range(3):
        _quote(pipe.db, A, 10_000)
        assert pipe.process_frame(frame).tags[0].price == 10_000
    assert matching.call_count == 1
    # 保守边界：任何实际改价都重新判断，覆盖未最终选中的跨分支候选。
    _quote(pipe.db, C, 22_000)
    assert pipe.process_frame(frame).tags[0].price == 10_000
    assert matching.call_count == 2
    _quote(pipe.db, B, 90_000)
    assert pipe.process_frame(frame).tags[0].price == 10_000
    assert matching.call_count == 3
    _quote(pipe.db, A, 40_000)
    current = pipe.process_frame(frame)
    assert current.tags[0].price == 40_000
    assert current.results[0].item is pipe.db.get(A)
    assert matching.call_count == 4
    assert first.tags[0].price == history.items[0].price == history.total_price == 10_000
    assert first.results[0].item.best_price == 10_000


def test_quote_updates_recheck_stable_cells_without_an_empty_frame(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path)
    pipe.cache = CellFrameCache(stable_frames_required=2)
    cell = GridCellBox(0, 0, 64, 64, 1, 1)
    frame = np.random.default_rng(5).integers(20, 230, size=(64, 64, 3), dtype=np.uint8)
    matching = Mock(return_value=[[VisualCandidate(A, 0.99, 0.99, 0.99, False, False, [])]])
    monkeypatch.setattr(pipe.icon_index, "match_batch", matching)
    monkeypatch.setattr(pipe.grid_detector, "detect", Mock(return_value=GridDetectionOutput(63.0, [], [cell])))
    assert not pipe.process_frame(frame).tags
    assert pipe.process_frame(frame).tags[0].price == 10_000
    for amount in (17_000, 18_000, 24_000):
        _quote(pipe.db, A, amount)
        assert pipe.process_frame(frame).tags[0].price == amount
    assert matching.call_count == 4
    _quote(pipe.db, A, 25_000)
    assert not pipe.process_frame(np.full_like(frame, 20)).tags


def test_live_ocr_reuses_only_identical_pixels_and_reruns_fusion(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path)
    frame = np.full((64, 64, 3), 20, dtype=np.uint8)
    frame[4:16, 38:54] = 220
    cell = GridCellBox(0, 0, 64, 64, 1, 1)
    pipe._active_frame = frame
    pipe._active_sn_box_map = {(0, 0, 64, 64): (35, 3, 20, 14)}
    pipe.ocr.read_short_name_from_box_with_probs = Mock(return_value=("甲", 0.7, np.eye(2)))
    pipe.ocr.read_short_name_precise = Mock(return_value=("乙", 0.99))

    def fuse(**kwargs):
        if kwargs["ocr_text"] == "甲":
            return None
        return RecognitionResult(cell, pipe.db.get(B), 0.99, False, "icon+ocr")

    monkeypatch.setattr(pipe, "_fuse_visual_and_shortname", fuse)

    def run(allow):
        return pipe._finalize_cell_recognition(
            cell, frame, [], allow_ocr=allow, allow_det_ocr=allow, live_reads=pipe.cache.ocr_reads,
        )

    first, *flags = run(True)
    assert flags == [True, True, False] and first.item.best_price == 12_000
    _quote(pipe.db, B, 45_000)
    pipe._refresh_price_dependent_caches()
    second, *flags = run(False)
    assert flags == [False, False, False] and second.item.best_price == 45_000
    assert pipe.ocr.read_short_name_from_box_with_probs.call_count == 1
    assert pipe.ocr.read_short_name_precise.call_count == 1
    frame[10, 40] = 0
    assert run(False)[-1]  # 字形变化时按本帧预算重新排队。
    frame[10, 40] = 220
    pipe.cache.clear()
    assert run(False)[-1]


def test_live_ocr_cache_bounds_matrix_storage_and_owns_the_read():
    cache = LiveOcrCache(max_bytes=1024)
    probs = np.eye(3)
    cache.store(b"a", ("甲", 0.9, probs))
    probs.fill(0)
    assert np.array_equal(cache.get(b"a")[2], np.eye(3))
    cache.store(b"b", ("乙", 0.9, probs))
    assert cache.get(b"a") is None
    cache.store(b"large", ("丙", 0.9, np.eye(50)))
    assert cache.get(b"large") is None and cache.get(b"b") is not None


def test_preset_requires_exact_model_and_caliber_in_both_views(tmp_path):
    pipe = _pipe(tmp_path)
    gun = ItemRecord(A, "示例厂 Z10A1 5.56x45 突击步枪", "Z10A1", tags=["gun", "noFlea"], trader_price_rub=8000)
    other = ItemRecord(B, "示例厂 Z10A2 5.56x45 突击步枪 默认", "Z10A2 默认", tags=["preset"], trader_price_rub=50_000)
    shared = ItemRecord(C, "示例厂 Z10A1 7.62x51 突击步枪 默认", "Z10A1 默认", tags=["preset"], trader_price_rub=40_000)
    correct = replace(shared, uid="d" * 24, name=gun.name + " 默认", trader_price_rub=30_000)
    cell = GridCellBox(0, 0, 315, 126, 5, 2)
    for items, expected, price in (
        ([gun, other, shared], A, 8_000),
        ([gun, other, shared, correct], correct.uid, 30_000),
        ([gun, correct, replace(correct, uid=B)], A, 8_000),
    ):
        pipe.db.save_sync_payload(SyncPayload(items, "offline", 1, 1, datetime.now(UTC).isoformat()))
        base = pipe.db.get(A)
        assert pipe._prefer_weapon_preset(base, cell).uid == expected
        assert pipe.weapon_inspector._weapon_base_floor(base) == price
        assert pipe._prefer_weapon_preset(base, GridCellBox(0, 0, 63, 63, 1, 1)) is base


@pytest.mark.parametrize("reverse", [False, True])
def test_nested_inspect_matches_foreground_title_not_outer_container(tmp_path, monkeypatch, reverse):
    inspector = _pipe(tmp_path).weapon_inspector
    outer = DetectedInspectWindow(105, 50, 830, 900, 24, "classical", 0.95)
    inner = DetectedInspectWindow(108, 95, 790, 820, 24, "classical", 0.85)
    windows = [inner, outer] if reverse else [outer, inner]
    monkeypatch.setattr(inspector, "_detect_classical_inspect_windows", Mock(return_value=windows))
    found = inspector.detect_inspect_windows(
        np.zeros((1080, 1920, 3), dtype=np.uint8), 63, [YoloBox(104, 92, 796, 820, 0.87, 2)]
    )
    assert len(found) == 1 and found[0].source == "fused"
    assert (found[0].x, found[0].y, found[0].w) == (inner.x, inner.y, inner.w)


@pytest.mark.parametrize("entrypoint", ["process_frame", "scan_snapshot_high_precision"])
def test_concurrent_quotes_keep_one_frame_consistent_and_refresh_before_display(tmp_path, monkeypatch, entrypoint):
    pipe = _pipe(tmp_path)
    cell = GridCellBox(0, 0, 64, 64, 1, 1)
    frame = np.full((64, 64, 3), 20, dtype=np.uint8)
    cache_clear = Mock(wraps=pipe.cache.clear)
    monkeypatch.setattr(pipe.cache, "clear", cache_clear)
    observations = []

    def quote_from_another_thread():
        _quote(pipe.db, A, 25_000)
        _quote(pipe.db, B, 0)
        return pipe.db.recognition_token, pipe.db.pricing_token

    with ThreadPoolExecutor(max_workers=1) as pool:
        def recognize(**kwargs):
            before = pipe.db._snap
            token = pipe.db.recognition_token
            pricing = pipe.db.pricing_token
            if not observations:
                assert pipe.db.get(A).best_price == 10_000
                assert B in pipe.db.dim_candidate_uids(1, 1)
                # 等待真实后台写入完成，证明扫描只读视图没有锁住发布线程。
                new_token, new_pricing = pool.submit(quote_from_another_thread).result(timeout=3)
                assert new_token is not token and new_pricing is not pricing
                assert pipe.db._snap is before
                assert pipe.db.recognition_token is token and pipe.db.pricing_token is pricing
                assert pipe.db.get(A).best_price == 10_000
                assert pipe.db.get(B).best_price == 12_000
                assert B in pipe.db.dim_candidate_uids(1, 1)
                assert pipe.db.count_same_shortname_in_dim("乙", 1, 1) == 1
                assert next(item for item in pipe.db.all_items() if item.uid == A).best_price == 10_000
                assert next(item for item in pipe.db.candidates_by_dims(1, 1) if item.uid == B).best_price == 12_000
                hits = pipe.db.match_short_name("乙", min_score=99)
                assert hits and hits[0][0].uid == B and hits[0][0].best_price == 12_000
            else:
                assert pipe.db.get(A).best_price == 25_000
                assert pipe.db.get(B).best_price == 0
                assert pipe.db.count_same_shortname_in_dim("乙", 1, 1) == 0
            observations.append(before)
            rec = RecognitionResult(cell, pipe.db.get(A), 0.99, False, "icon")
            tag = build_overlay_tag(rec, pipe.cfg.display)
            return FrameOutput(True, 63.0, [tag], [rec], 10.0)

        # 只替换内部识别阶段，外层真实执行读取作用域、版本失效与清理。
        impl = "_process_frame_impl" if entrypoint == "process_frame" else "_scan_snapshot_high_precision_impl"
        monkeypatch.setattr(pipe, impl, recognize)
        first = getattr(pipe, entrypoint)(frame)
        assert first.tags and first.tags[0].price == 10_000
        history = build_scan_history_entry(first.tags, [], elapsed_ms=first.elapsed_ms)
        assert history is not None
        # 作用域已经释放，正式显示前估价取得后台新金额，扫描与历史对象保持冻结。
        assert pipe.db.get(A).best_price == 25_000
        shown = refresh_frame_prices(first, pipe.db, pipe.cfg)
        assert shown.tags[0].price == 25_000
        assert first.tags[0].price == history.items[0].price == history.total_price == 10_000
        assert cache_clear.call_count == 0
        second = getattr(pipe, entrypoint)(frame)
        assert second.tags[0].price == 25_000
        assert cache_clear.call_count == 1
        assert observations[0] is not observations[1]


@pytest.mark.parametrize("entrypoint", ["process_frame", "scan_snapshot_high_precision"])
def test_recognition_exception_releases_the_thread_local_database_view(tmp_path, monkeypatch, entrypoint):
    pipe = _pipe(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as pool:
        def recognize(**kwargs):
            old = pipe.db.get(A)
            pool.submit(_quote, pipe.db, A, 25_000).result(timeout=3)
            assert pipe.db.get(A) is old and old.best_price == 10_000
            raise RuntimeError("recognition failed")

        impl = "_process_frame_impl" if entrypoint == "process_frame" else "_scan_snapshot_high_precision_impl"
        monkeypatch.setattr(pipe, impl, recognize)
        with pytest.raises(RuntimeError, match="recognition failed"):
            getattr(pipe, entrypoint)(np.full((64, 64, 3), 20, dtype=np.uint8))
    assert pipe.db.get(A).best_price == 25_000
    assert pipe._active_frame is None
    with pipe.db.read_snapshot():
        assert pipe.db.get(A).best_price == 25_000


@pytest.mark.parametrize("route", ["hit", "hold", "recover", "refresh_stack"])
def test_cell_cache_preserves_confidence_and_display_fields(route):
    cache = CellFrameCache(stable_frames_required=1)
    crop = np.random.default_rng(10).integers(20, 230, size=(64, 64, 3), dtype=np.uint8)
    cell = GridCellBox(0, 0, 64, 64, 1, 1)
    item = ItemRecord(A, "材料甲", "甲", best_price=10_000, stack_max_size=20 if route == "refresh_stack" else 1)
    rec = RecognitionResult(cell, item, 0.93, False, "icon+ocr", "甲", 3, 0.87, detail_text="材料")
    cache.begin_frame()
    assert cache.check_cell(cell, crop)[0] == "need_recognize"
    cache.store(rec)
    cache.begin_frame()
    if route == "recover":
        cached = cache.recover_stationary_missing_cells(crop, [])[0]
    else:
        observed = crop.copy()
        if route == "hold":
            observed = np.flipud(crop).copy()
        elif route == "refresh_stack":
            observed[56:, 48:] = 255
        status, cached = cache.check_cell(cell, observed)
        assert status == ("refresh_stack" if route == "refresh_stack" else "hit")
    assert cached is not None and cached is not rec
    assert cached.confidence == 0.93
    assert cached.ocr_conf == 0.87
    assert cached.ocr_text == "甲" and cached.stack_count == 3
    assert cached.detail_text == "材料"


def test_low_confidence_result_is_not_held_or_recovered_after_visual_change():
    cache = CellFrameCache(stable_frames_required=1)
    crop = np.random.default_rng(11).integers(20, 230, size=(64, 64, 3), dtype=np.uint8)
    cell = GridCellBox(0, 0, 64, 64, 1, 1)
    rec = RecognitionResult(cell, ItemRecord(A, "材料甲", "甲"), 0.4, True, "price_ambiguous", ocr_conf=0.3)
    cache.begin_frame()
    cache.check_cell(cell, crop)
    cache.store(rec)
    cache.begin_frame()
    status, cached = cache.check_cell(cell, crop)
    assert status == "hit" and cached.is_low_confidence
    assert cached.matched_via == "price_ambiguous" and cached.ocr_conf == 0.3
    cache.begin_frame()
    assert cache.recover_stationary_missing_cells(crop, []) == []
    status, cached = cache.check_cell(cell, np.flipud(crop).copy())
    assert status == "need_recognize" and cached is None


def test_empty_cell_invalidates_a_high_confidence_cached_item_immediately():
    cache = CellFrameCache(stable_frames_required=1)
    crop = np.random.default_rng(12).integers(20, 230, size=(64, 64, 3), dtype=np.uint8)
    cell = GridCellBox(0, 0, 64, 64, 1, 1)
    cache.begin_frame()
    cache.check_cell(cell, crop)
    cache.store(RecognitionResult(cell, ItemRecord(A, "材料甲", "甲"), 0.99, False, "icon"))
    cache.begin_frame()
    status, cached = cache.check_cell(cell, np.full_like(crop, 20))
    assert status == "need_recognize" and cached is None
