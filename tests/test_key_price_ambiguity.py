"""普通钥匙/门卡同图同简称的价格安全边界；仅用内存资料和模板，不加载模型或联网。"""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tkf_price.capture.base import WindowRect
from tkf_price.config import AppConfig
from tkf_price.data.icon_index import BucketData, IconIndex
from tkf_price.data.market_depth import MarketQuote
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import build_overlay_tag, compute_region_summaries
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.main import TarkovPriceApp, refresh_frame_prices, scan_complete_status
from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult
from tkf_price.vision.fusion_matcher import FusionMatcher
from tkf_price.vision.grid_detector import GridDetectionOutput
from tkf_price.vision.pipeline import FrameOutput, HybridVisionPipeline


def _key(uid: str, price: int, **kwargs: object) -> ItemRecord:
    values = dict(
        uid=uid,
        name=f"区域 {uid} 房间钥匙",
        short_name="房间钥匙",
        en_name=f"Room {uid} key",
        en_short_name=f"Room {uid}",
        tags=["keys"],
        width=1,
        height=1,
        best_price=price,
        best_source=PriceSource.TRADER,
        background_color="blue",
    )
    values.update(kwargs)
    return ItemRecord(**values)


def _index(items: list[ItemRecord], signals: list[float] | None = None) -> IconIndex:
    """六通道均相等代表相同归一化图标；近似孪生列表刻意截断。"""
    count = len(items)
    base = np.asarray(signals if signals is not None else [1.0] * count, dtype=np.float32)
    rows = np.repeat(base[:, None], 4, axis=1)
    uids = [item.uid for item in items]
    bucket = BucketData(
        cols=1,
        rows=1,
        tw=24,
        th=24,
        uids=uids,
        a_l=rows.copy(),
        p_l=rows.copy(),
        w_ab=np.repeat(rows, 2, axis=1),
        ab_norm2=base.copy(),
        a_g=rows.copy(),
        p_g=rows.copy(),
        has_twin=np.ones(count, dtype=bool),
        twin_map={uid: uids[:2] for uid in uids},
    )
    return IconIndex({(1, 1): bucket})


def _pipeline(items: list[ItemRecord], index: IconIndex | None = None) -> HybridVisionPipeline:
    pipe = HybridVisionPipeline.__new__(HybridVisionPipeline)
    pipe._cfg = AppConfig()
    pipe.catalog = {item.uid: item for item in items}
    pipe.db = SimpleNamespace(get=pipe.catalog.get)
    pipe.icon_index = index if index is not None else _index(items)
    pipe.fusion_matcher = FusionMatcher(
        db=pipe.db,
        vision_cfg=pipe.cfg.vision,
        tier_cfg=pipe.cfg.display.tiers,
    )
    return pipe


def _result(item: ItemRecord, via: str = "icon+ocr") -> RecognitionResult:
    return RecognitionResult(
        cell=GridCellBox(100, 100, 63, 63, 1, 1),
        item=item,
        confidence=0.995,
        is_low_confidence=False,
        matched_via=via,
        ocr_text=item.name if via in ("hover_ocr", "inspect_item") else item.short_name,
        ocr_conf=1.0,
    )


@pytest.mark.parametrize("prices", [(20_000, 22_001), (29_000, 31_000), (1_500, 12_000)])
@pytest.mark.parametrize("selected", [0, 1])
def test_same_visible_key_cannot_guess_unsafe_price(prices: tuple[int, int], selected: int) -> None:
    items = [_key("a", prices[0]), _key("b", prices[1])]
    pipe = _pipeline(items)
    original = _result(items[selected])
    guarded = pipe._guard_key_price_ambiguity(original)
    assert guarded.item is None
    assert guarded.is_low_confidence
    assert guarded.matched_via == "ambiguous_twin"
    assert build_overlay_tag(guarded, pipe.cfg.display) is None
    assert original.item is items[selected]


@pytest.mark.parametrize("prices", [(20_000, 20_000), (20_000, 22_000)])
def test_same_icon_safe_price_keeps_existing_result(prices: tuple[int, int]) -> None:
    items = [_key("a", prices[0]), _key("b", prices[1])]
    pipe = _pipeline(items)
    rec = _result(items[0])
    assert pipe._guard_key_price_ambiguity(rec) is rec
    assert build_overlay_tag(rec, pipe.cfg.display) is not None


@pytest.mark.parametrize(
    "changed",
    [{"short_name": "另一把钥匙"}, {"background_color": "violet"}, {"best_price": 0}],
)
def test_distinguishable_or_unpriced_key_keeps_existing_result(changed: dict[str, object]) -> None:
    items = [_key("a", 20_000), replace(_key("b", 200_000), **changed)]
    pipe = _pipeline(items)
    rec = _result(items[0])
    assert pipe._guard_key_price_ambiguity(rec) is rec


@pytest.mark.parametrize("channel", ["a_l", "p_l", "w_ab", "ab_norm2", "a_g", "p_g"])
def test_same_name_near_twin_with_different_icon_keeps_existing_result(channel: str) -> None:
    items = [_key("a", 20_000), _key("b", 200_000)]
    index = _index(items)
    data = getattr(index.buckets[(1, 1)], channel)
    data[1] += 0.001
    pipe = _pipeline(items, index)
    rec = _result(items[0])
    assert index.get_twin_info(items[0].uid, 1, 1)[0]
    assert index.get_identical_icon_uids(items[0].uid, 1, 1) == (items[0].uid,)
    assert pipe._guard_key_price_ambiguity(rec) is rec


def test_exact_icon_family_is_not_limited_by_approximate_twin_shortlist() -> None:
    items = [_key(str(i), 20_000) for i in range(45)]
    items[-1] = replace(items[-1], best_price=200_000)
    pipe = _pipeline(items)
    assert items[-1].uid not in pipe.icon_index.get_twin_info(items[0].uid, 1, 1)[1]
    exact = pipe.icon_index.get_identical_icon_uids(items[0].uid, 1, 1)
    assert len(exact) == len(items)
    assert pipe.icon_index.get_identical_icon_uids(items[0].uid, 1, 1) is exact
    assert pipe._guard_key_price_ambiguity(_result(items[0])).item is None


def test_available_absolute_foreground_color_can_still_distinguish_keys() -> None:
    items = [_key("a", 20_000), _key("b", 200_000)]
    index = _index(items)
    index.buckets[(1, 1)].fg_stats = np.zeros((2, 2, 6), dtype=np.float32)
    index.buckets[(1, 1)].fg_stats[1, :, 0] = 10.0
    pipe = _pipeline(items, index)
    rec = _result(items[0])
    assert pipe._guard_key_price_ambiguity(rec) is rec


def test_current_client_language_and_live_prices_are_rechecked() -> None:
    items = [_key("a", 20_000), _key("b", 200_000)]
    pipe = _pipeline(items)
    rec = _result(items[0])
    assert pipe._guard_key_price_ambiguity(rec).item is None
    pipe.cfg.game.lang = "en"
    assert pipe._guard_key_price_ambiguity(rec) is rec
    pipe.cfg.game.lang = "zh"
    pipe.catalog[items[1].uid] = replace(items[1], best_price=21_000)
    assert pipe._guard_key_price_ambiguity(rec) is rec
    pipe.catalog[items[1].uid] = items[1]
    assert pipe._guard_key_price_ambiguity(rec).item is None
    pipe.icon_index = _index(items, [1.0, 2.0])
    assert pipe._guard_key_price_ambiguity(rec) is rec


def test_english_client_checks_english_short_name_not_local_name() -> None:
    items = [
        _key("a", 20_000, short_name="甲钥匙", en_short_name="Room key"),
        _key("b", 200_000, short_name="乙钥匙", en_short_name="Room key"),
    ]
    pipe = _pipeline(items)
    rec = _result(items[0])
    assert pipe._guard_key_price_ambiguity(rec) is rec
    pipe.cfg.game.lang = "en"
    assert pipe._guard_key_price_ambiguity(rec).item is None


def test_tiers_and_singular_key_tag_use_existing_price_safety_rule() -> None:
    items = [_key("a", 29_000, tags=["key"]), _key("b", 31_000, tags=["key"])]
    pipe = _pipeline(items)
    rec = _result(items[0])
    assert pipe._guard_key_price_ambiguity(rec).item is None
    pipe.cfg.display.tiers.blue_min = 40_000
    assert pipe._guard_key_price_ambiguity(rec) is rec


def test_other_ordinary_supplies_do_not_query_icon_identity() -> None:
    item = _key("a", 20_000, name="补给品", short_name="补给", tags=["barter"])
    pipe = _pipeline([item])
    pipe.icon_index.get_identical_icon_uids = Mock(side_effect=AssertionError("outside key scope"))
    rec = _result(item)
    assert pipe._guard_key_price_ambiguity(rec) is rec
    pipe.icon_index.get_identical_icon_uids.assert_not_called()


@pytest.mark.parametrize("via", ["hover_ocr", "inspect_item"])
def test_full_name_item_results_keep_the_specific_key(via: str) -> None:
    items = [_key("a", 20_000), _key("b", 200_000)]
    pipe = _pipeline(items)
    rec = _result(items[1], via)
    assert pipe._guard_key_price_ambiguity(rec) is rec


def test_static_cached_price_is_guarded_before_building_tags() -> None:
    items = [_key("a", 20_000), _key("b", 200_000)]
    pipe = _pipeline(items)
    pipe.skip_state_gate = True
    pipe._last_frame_thumb = np.zeros((96, 160, 3), dtype=np.int16)
    pipe._last_grid_out = None
    pipe._last_cursor = None
    pipe._has_pending_work = False
    pipe.cache = SimpleNamespace(any_stack_corner_changed=lambda frame: False)
    rec = _result(items[0])
    pipe._last_output = FrameOutput(True, 63.0, [], [rec], 0.0)
    out = pipe._process_frame_impl(np.zeros((200, 200, 3), dtype=np.uint8))
    assert out.tags == []
    assert out.results[0].matched_via == "ambiguous_twin"
    assert out.results[0].item is None


def test_unique_hover_full_name_can_restore_a_suppressed_key() -> None:
    items = [_key("a", 20_000), _key("b", 200_000)]
    pipe = _pipeline(items)
    suppressed = pipe._guard_key_price_ambiguity(_result(items[0]))
    pipe.db.match_full_name = Mock(return_value=[(items[1], 100.0)])
    pipe.ocr = SimpleNamespace(read_hover_tooltip=Mock(return_value=(items[1].name, 0.995)))
    pipe.cache = SimpleNamespace(upgrade_with_hover=Mock())
    pipe._last_cursor = (120, 120)
    pipe._hover_since_ts = 0.0
    pipe._hover_scanned_key = None
    results = [suppressed]
    pipe._maybe_refine_on_hover(
        np.zeros((200, 200, 3), dtype=np.uint8), results, (120, 120), 63.0, True, 1.0
    )
    assert results[0].item is items[1]
    assert results[0].matched_via == "hover_ocr"
    assert not results[0].is_low_confidence
    assert pipe._guard_key_price_ambiguity(results[0]) is results[0]
    assert build_overlay_tag(results[0], pipe.cfg.display) is not None


def _priced_ui_scene(tmp_path):
    items = [
        _key("a", 20_000, trader_price_rub=20_000),
        _key("b", 21_000, trader_price_rub=21_000),
        _key("c", 20_000, trader_price_rub=20_000),
    ]
    db = PriceDatabase(tmp_path / "key-prices.db")
    db.save_sync_payload(SyncPayload(items, "test:pve", 1, 1, datetime.now(UTC).isoformat()))
    pipe = _pipeline(items, _index(items, [1.0, 1.0, 2.0]))
    pipe.db = db
    pipe.fusion_matcher.db = db
    pipe.cfg.display.show_region_totals = True
    selected = db.get("a")
    rows = [_result(selected), replace(_result(selected), cell=GridCellBox(164, 100, 63, 63, 1, 1))]
    tags = [build_overlay_tag(row, pipe.cfg.display) for row in rows]
    regions = [(90, 90, 150, 80, 2, 1)]
    out = FrameOutput(
        True, 63.0, tags, rows, 10.0,
        region_summaries=compute_region_summaries(tags, regions, pipe.cfg.display),
        source_frame_id=7, grid_regions=regions,
    )
    assert len(out.tags) == 2 and out.region_summaries[0].total_price == 40_000
    assert pipe._guard_key_price_ambiguity(rows[0]) is rows[0]
    pipe._last_output = out
    rect = WindowRect(0, 0, 400, 300, True)
    runtime = SimpleNamespace(
        cfg=pipe.cfg, db=db, pipeline=pipe,
        capture=SimpleNamespace(get_foreground_window_rect=Mock(return_value=rect)),
        worker=SimpleNamespace(presentation_generation=7),
        assistant_window=Mock(), overlay=Mock(), market=Mock(),
        _paused=False, _visible_scan=(rect, out, 7),
        _banner_clear_deadline=time.monotonic() + 60, _banner_clear_timer=Mock(),
    )
    runtime.overlay._tags = tags
    runtime.overlay.set_tags.side_effect = lambda tags, **kwargs: setattr(runtime.overlay, "_tags", tags)
    return pipe, runtime, out, rect


def _set_quote(db: PriceDatabase, uid: str, price: int) -> None:
    stamp = datetime.now(UTC).isoformat()
    db.save_market_quotes([MarketQuote(uid, 40, price, "band", stamp, stamp)])


def test_price_refresh_checks_unchanged_selected_item_after_only_sibling_changes(tmp_path) -> None:
    pipe, runtime, original, _ = _priced_ui_scene(tmp_path)
    selected = pipe.db.get("a")
    _set_quote(pipe.db, "b", 200_000)
    assert pipe.db.get("a") is selected
    guard = Mock(wraps=pipe._guard_key_price_ambiguity)
    fresh = refresh_frame_prices(original, pipe.db, pipe.cfg, guard)
    assert guard.call_count == len(original.results)
    assert fresh is not original
    assert fresh.tags == [] and fresh.region_summaries == []
    assert all(row.item is None and row.matched_via == "ambiguous_twin" for row in fresh.results)
    assert runtime._visible_scan[1] is pipe._last_output is original
    assert [tag.price for tag in original.tags] == [20_000, 20_000]
    assert original.region_summaries[0].total_price == 40_000


@pytest.mark.parametrize("updated_uid", ["a", "b"])
def test_quote_callback_suppresses_tags_totals_and_status_for_selected_or_sibling_change(tmp_path, updated_uid):
    pipe, runtime, original, rect = _priced_ui_scene(tmp_path)
    _set_quote(pipe.db, updated_uid, 200_000)
    TarkovPriceApp._on_quote_finished(runtime, updated_uid, "")
    fresh = runtime._visible_scan[1]
    assert fresh is not original
    assert fresh.tags == [] and fresh.region_summaries == []
    runtime.overlay.set_tags.assert_called_once_with([], cell_px=63.0, region_summaries=[])
    runtime.overlay.set_status_banner.assert_called_once_with("挂单已更新")
    assert pipe._last_output is original
    assert all(row.item is not None for row in original.results)

    # 锁定帧属于视觉线程，随后重发同一旧对象也须在 UI 出价前重新校验，而非改写共享对象。
    runtime.overlay.set_tags.reset_mock()
    TarkovPriceApp._on_frame_ready(runtime, rect, original, 7)
    runtime.overlay.set_tags.assert_called_once_with([], cell_px=63.0, region_summaries=[])
    assert runtime._visible_scan[1].tags == []
    assert pipe._last_output is original
    assert original.region_summaries[0].total_price == 40_000


def test_unrelated_same_name_key_quote_does_not_refresh_the_visible_frame(tmp_path, monkeypatch) -> None:
    pipe, runtime, original, _ = _priced_ui_scene(tmp_path)
    _set_quote(pipe.db, "c", 200_000)
    refresh = Mock(side_effect=AssertionError("unrelated quote must not refresh the frame"))
    monkeypatch.setattr("tkf_price.main.refresh_frame_prices", refresh)
    TarkovPriceApp._on_quote_finished(runtime, "c", "")
    refresh.assert_not_called()
    runtime.capture.get_foreground_window_rect.assert_not_called()
    runtime.overlay.set_tags.assert_not_called()
    assert runtime._visible_scan[1] is original


def test_late_scan_status_uses_the_guarded_visible_frame_instead_of_old_total(tmp_path) -> None:
    pipe, runtime, original, rect = _priced_ui_scene(tmp_path)
    old_status = scan_complete_status(original, "F2", "F3")
    assert "总值" in old_status
    _set_quote(pipe.db, "b", 200_000)
    TarkovPriceApp._on_frame_ready(runtime, rect, original, 7)
    TarkovPriceApp._on_status_banner(runtime, rect, old_status, 2600, 7)
    shown = runtime.overlay.set_status_banner.call_args.args[0]
    assert "0/2格" in shown
    assert "总值" not in shown
    assert "2格可悬停精查" in shown
    assert pipe._last_output is original


@pytest.mark.parametrize("via", ["hover_ocr", "inspect_item"])
def test_refreshed_unique_full_name_keeps_its_price_even_when_siblings_diverge(tmp_path, via) -> None:
    pipe, _, original, _ = _priced_ui_scene(tmp_path)
    rows = [replace(row, matched_via=via, ocr_text=row.item.name) for row in original.results]
    named = replace(original, results=rows)
    _set_quote(pipe.db, "a", 200_000)
    fresh = refresh_frame_prices(named, pipe.db, pipe.cfg, pipe._guard_key_price_ambiguity)
    assert [tag.price for tag in fresh.tags] == [200_000, 200_000]
    assert all(row.matched_via == via and row.item is not None for row in fresh.results)


def _hover(pipe, frame, text):
    pipe.ocr = SimpleNamespace(read_hover_tooltip=Mock(return_value=(text, 0.995)))
    pipe.cache = SimpleNamespace(upgrade_with_hover=Mock())
    pipe._last_cursor = (120, 120)
    pipe._hover_since_ts = 0.0
    pipe._hover_scanned_key = None
    changed = pipe.refine_locked_output_on_hover(
        np.zeros((200, 300, 3), dtype=np.uint8), frame, (120, 120)
    )
    pipe.ocr.read_hover_tooltip.assert_called_once()
    return changed


@pytest.mark.parametrize("target_uid, expected", [("a", 20_000), ("b", 200_000)])
def test_locked_hover_recovers_only_the_resolved_key_after_sibling_quote(tmp_path, target_uid, expected):
    pipe, runtime, original, rect = _priced_ui_scene(tmp_path)
    locked = replace(original)
    _set_quote(pipe.db, "b", 200_000)
    TarkovPriceApp._on_quote_finished(runtime, "b", "")
    assert runtime._visible_scan[1].tags == []
    assert _hover(pipe, locked, pipe.db.get(target_uid).name)
    pipe.cache.upgrade_with_hover.assert_called_once()
    TarkovPriceApp._on_frame_ready(runtime, rect, locked, 7)
    shown = runtime._visible_scan[1]
    assert [(tag.uid, tag.price) for tag in shown.tags] == [(target_uid, expected)]
    assert shown.results[0].matched_via == "hover_ocr"
    assert shown.results[1].item is None
    assert len(original.tags) == 2 and original.results[0].matched_via == "icon+ocr"


@pytest.mark.parametrize("duplicate_full_name", [False, True])
def test_tied_full_names_or_missing_number_cannot_restore_or_cache_wrong_quote(tmp_path, duplicate_full_name):
    items = [
        _key("a", 20_000, name="区域 101 房间钥匙", trader_price_rub=20_000),
        _key("b", 200_000, name="区域 101 房间钥匙" if duplicate_full_name else "区域 102 房间钥匙",
             trader_price_rub=200_000),
    ]
    pipe = _pipeline(items)
    pipe.db = PriceDatabase(tmp_path / "keys.db")
    pipe.db.save_sync_payload(SyncPayload(items, "test:pve", 1, 1, datetime.now(UTC).isoformat()))
    text = items[0].name if duplicate_full_name else "区域 10 房间钥匙"
    hits = pipe.db.match_full_name(text, limit=5, min_score=84.0)
    assert len(hits) == 2 and hits[0][1] == hits[1][1]
    suppressed = pipe._guard_key_price_ambiguity(_result(items[0]))
    assert suppressed.item is None
    locked = FrameOutput(True, 63.0, [], [suppressed], 1.0)
    assert not _hover(pipe, locked, text)
    pipe.cache.upgrade_with_hover.assert_not_called()
    assert locked.tags == [] and locked.results[0].item is None
    for via in ("hover_ocr", "inspect_item"):
        stale = replace(_result(items[0], via), ocr_text=text)
        assert pipe._guard_key_price_ambiguity(stale).item is None


@pytest.mark.parametrize("unique", [False, True])
def test_snapshot_checks_key_title_in_an_oversized_item_detail_window(tmp_path, unique):
    scene, _, _, _ = _priced_ui_scene(tmp_path)
    _set_quote(scene.db, "b", 200_000)
    scene.cfg.data.data_dir = str(tmp_path)
    pipe = HybridVisionPipeline(
        cfg=scene.cfg, db=scene.db, icon_index=scene.icon_index, ocr=SimpleNamespace(enabled=True),
        skip_state_gate=True, enable_ctc=False, enable_lab_reranker=False,
    )
    pipe.grid_detector.detect = Mock(return_value=GridDetectionOutput(63.0, [], []))
    item = scene.db.get("b")
    card = GridCellBox(100, 100, 378, 189, 6, 3)
    rec = replace(_result(item, "inspect_item"), cell=card,
                  ocr_text=item.name if unique else "区域 房间钥匙")
    pipe.weapon_inspector = SimpleNamespace(
        detect_inspect_windows=Mock(return_value=[card]),
        inspect_windows=Mock(return_value=([card], [rec])),
    )
    out = pipe.scan_snapshot_high_precision(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert out.inventory_open and len(out.results) == 1
    if unique:
        assert [(tag.uid, tag.price) for tag in out.tags] == [("b", 200_000)]
    else:
        assert out.tags == [] and out.results[0].matched_via == "ambiguous_twin"
