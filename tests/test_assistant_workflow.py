"""F2、F4、F5 和设置窗口的离屏交互。不访问游戏或外部服务。"""

import sys
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QMessageBox,
    QSpinBox,
    QSystemTrayIcon,
)

from tkf_price.capture.base import WindowRect
from tkf_price.config import AppConfig, CollectionGoal, load_config, save_config
from tkf_price.data.market_depth import MarketQuote, parse_depth
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import (
    build_overlay_tag,
    build_scan_history_entry,
    compute_region_summaries,
    format_scan_history_clipboard,
    tag_reminder,
)
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.main import TarkovPriceApp, refresh_frame_prices, scan_complete_status
from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult, ValueTier
from tkf_price.overlay import assistant_window
from tkf_price.overlay.annotator import render_tags_on_bgr
from tkf_price.overlay.assistant_window import BattleAssistantWindow
from tkf_price.overlay.renderer import paint_overlay_tags
from tkf_price.overlay.settings_dialog import SettingsDialog
from tkf_price.overlay.tray import TrayController
from tkf_price.vision.pipeline import FrameOutput

A = "a" * 24
B = "b" * 24


@pytest.fixture
def scene(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda typ, exc, tb: errors.append(exc))
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **k: pytest.fail("unexpected network"))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: errors.append(a[-1]))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[-1]))
    cfg = AppConfig()
    # 此套既有交互用例显式覆盖手动关闭扣费的毛价口径。
    cfg.data.flea_deduct_fee = False
    cfg.data.data_dir = str(tmp_path)
    cfg.display.wishlist_items = []
    cfg.display.tier_by_per_slot = False
    path = save_config(cfg, tmp_path / "config.yaml")
    db = PriceDatabase(tmp_path / "db", flea_deduct_fee=cfg.data.flea_deduct_fee)
    now = datetime.now(UTC)
    items = [
        ItemRecord(A, "冷却风扇", "风扇", en_name="Cooling Fan", slots=4, width=2, height=2,
                   trader_price_rub=32_000, base_price=600_000, last_offer_count=50),
        ItemRecord(B, "库房钥匙", "钥匙", en_name="Room Key", width=1, height=1,
                   trader_price_rub=500, last_offer_count=2, flea_avg24h=888_888, flea_last_low=9),
    ]
    db.save_sync_payload(SyncPayload(items, "fixture", 150, 160, now.isoformat()))
    callbacks = SimpleNamespace(target=Mock(), quote=Mock())
    win = BattleAssistantWindow(
        cfg, db, state_file=tmp_path / "ui.json",
        on_goals_changed=lambda: save_config(cfg, path),
        on_wishlist_changed=lambda _: save_config(cfg, path),
        on_map_targets=callbacks.target, on_quote=callbacks.quote,
    )
    win.show()
    win._run_search()
    app.processEvents()
    yield SimpleNamespace(app=app, cfg=cfg, db=db, win=win, now=now, path=path, items=items, cb=callbacks)
    win.hide()
    win.deleteLater()
    app.processEvents()
    assert not errors, errors


def add_quote(s, uid=A, amount=600_000, offset=0):
    stamp = (s.now + timedelta(seconds=offset)).isoformat()
    assert s.db.save_market_quotes([MarketQuote(uid, 40, amount, "band", stamp, stamp)]) == 1


def tag_for(s, uid=A, via="icon", x=0):
    item = s.db.get(uid)
    cell = GridCellBox(x, 0, item.width * 60, item.height * 60, item.width, item.height)
    return build_overlay_tag(RecognitionResult(cell, item, .99, False, via), s.cfg.display)


def test_supply_card_matches_f2_and_clears_with_selection(scene, monkeypatch):
    from tkf_price.data import price_db

    s, w = scene, scene.win

    class Clock(datetime):
        offset = timedelta()

        @classmethod
        def now(cls, tz=None):
            return (s.now + cls.offset).astimezone(tz)

    monkeypatch.setattr(price_db, "datetime", Clock)
    for ago, amount in [(7 * 24, 95_000), (2, 102_030), (0, 0)]:
        Clock.offset = -timedelta(hours=ago)
        when = Clock.now(UTC)
        count = 80 if amount else 2
        data = {
            "tarkovId": A, "sellable": True, "meta": {"game": "pve"},
            "price": {"listingCount": count, "updatedAt": when.isoformat(),
                      "isStale": False, "isLowConfidence": False},
            "supplyPressure": [{"price": amount, "offers": count}] if amount else [],
            "priceHistory": [
                {"listingCount": 20 if j < 6 else 2, "timestamp": (when - timedelta(hours=1 + 8 * j)).isoformat()}
                for j in range(8)
            ],
        }
        assert s.db.save_market_quotes([parse_depth(data, A, when)]) == 1
    w.quote_result(A, "")
    s.app.processEvents()
    assert w._current_item.uid == A
    assert w._supply_card.isVisible() and w._history_timer.isActive()
    assert "短时少单" in w._supply_title.text() and "先留核价" in w._pickup_hint.text()
    assert "本机历史" in w._detail_recommend.text() and "102,030" in w._detail_recommend.text()
    assert "32,000" not in w._detail_recommend.text() + w._detail_prices.text()
    assert "102,030" in w._historical_price.text() and "已计入估值" in w._detail_prices.text()
    assert "25,508" in w._detail_prices.text() and "历" in w._item_list.item(0).text()
    assert tag_for(s).price == 102_030 and tag_for(s).badge_text == "历"
    for text, bar in w._supply_bars:
        assert "6/8" in text.text() and "75.0%" in text.text()
        assert bar.value() == 6 and bar.maximum() == 8 and bar.isVisible()
    w.hide()
    assert not w._history_timer.isActive()
    w.show()
    assert w._history_timer.isActive()
    Clock.offset = timedelta(seconds=1)
    assert s.db.refresh_market_age() == 1
    w.refresh_data()
    w._history_timer.timeout.emit()
    assert "32,000" in w._detail_recommend.text() and tag_for(s).badge_text == "商"
    assert "102,030" not in w._historical_price.text() and "不足" in w._historical_price.text()
    w._item_list.setCurrentRow(1)
    assert w._current_item.uid == B and not w._supply_card.isVisible()
    assert not w._history_timer.isActive() and not w._historical_price.text()
    w._item_list.setCurrentRow(0)
    assert w._supply_card.isVisible()
    w._search_input.setText("完全不存在的物品")
    w._run_search()
    assert not w._pickup_hint.isVisible() and not w._supply_card.isVisible()
    assert not w._historical_price.text() and not w._history_timer.isActive()


@pytest.mark.parametrize("deduct,amount,short,badge,slot,summary,updated_unit", [
    (False, 67_772, "6.8万", "估", 16_943, "13.6万", 96_000),
    (True, 57_667, "5.8万", "估净", 14_417, "11.5万", 78_273),
])
def test_f2_refresh_f5_and_copy_use_the_same_single_public_estimate_on_cold_start(
    scene, deduct, amount, short, badge, slot, summary, updated_unit,
):
    s, w = scene, scene.win
    # 本例按 11,000 ₽ 基准复算，公共场景中的 600,000 ₽ 会使费用超过本例的候选报价。
    s.cfg.data.flea_deduct_fee = deduct
    s.db.configure_pricing(flea_deduct_fee=deduct)
    s.db.save_sync_payload(SyncPayload(
        [replace(s.items[0], base_price=11_000), s.items[1]], "fixture", 150, 160, s.now.isoformat(),
    ))
    w.apply_config(s.cfg)
    old_item = s.db.get(A)
    results = [
        RecognitionResult(GridCellBox(x, 0, 120, 120, 2, 2), old_item, .99, False, "icon")
        for x in (0, 120)
    ]
    original = FrameOutput(True, 60, [tag_for(s), tag_for(s, x=120)], results, 200,
                           grid_regions=[(0, 0, 300, 200, 5, 4)])
    prices = [71_391, 63_322, 60_100, 64_698, 65_652, 66_969, 72_680, 73_852, 71_281]
    raw = {
        "tarkovId": A, "sellable": True, "meta": {"game": "pve"},
        "price": {"listingCount": 4, "updatedAt": s.now.isoformat(), "isLowConfidence": True,
                  "avgPrice": 75_090, "minPrice": 68_888, "isStale": False},
        "priceHistory": [
            {"listingCount": 20 + h, "timestamp": (s.now - timedelta(hours=h)).isoformat(),
             "avgPrice": price}
            for h, price in zip([4, 33, 35, 37, 39, 41, 43, 45, 47], prices, strict=True)
        ],
    }
    assert s.db.save_market_quotes([parse_depth(raw, A, s.now)]) == 1
    shown = refresh_frame_prices(original, s.db, s.cfg)
    assert [t.price for t in original.tags] == [32_000, 32_000]
    assert all((t.price, t.price_text, t.badge_text, t.per_slot_price) == (amount, short, badge, slot)
               and t.attention for t in shown.tags)
    assert len(shown.tags) == 2 and shown.region_summaries[0].total_price == 2 * amount
    assert summary in scan_complete_status(shown, "F2", "F3")
    entry = build_scan_history_entry(shown.tags, shown.region_summaries, elapsed_ms=200)
    copied = format_scan_history_clipboard(entry)
    assert entry.total_price == 2 * amount and copied.count(f"{short} [{badge}]") == 2 and "[商]" not in copied
    w.quote_result(A, "")
    assert "公开历史估算" in w._detail_recommend.text() and f"{amount:,}" in w._detail_recommend.text()
    assert "9 次" in w._historical_price.text() and f"{slot:,}" in w._detail_prices.text()
    assert ("10,105 ₽（14.9%）" in w._historical_price.text()) == deduct
    assert "32,000" not in w._detail_recommend.text() + w._detail_prices.text()
    assert "估" in w._item_list.item(0).text() and short in w._item_list.item(0).text()
    add_quote(s, amount=96_000, offset=1)
    w.quote_result(A, "")
    updated = refresh_frame_prices(shown, s.db, s.cfg)
    assert [t.badge_text for t in updated.tags] == (["净", "净"] if deduct else ["市", "市"])
    assert updated.region_summaries[0].total_price == 2 * updated_unit
    assert f"{updated_unit:,}" in w._detail_recommend.text() and not w._historical_price.text()
    assert "17,727 ₽（18.5%）" in w._detail_prices.text()
    assert format_scan_history_clipboard(entry) == copied


def test_pickup_toggle_is_persistent_and_does_not_hide_scarcity_or_personal_goals(scene):
    s, w = scene, scene.win
    w._save_goal(B, CollectionGoal(2, 1, "任务", True))
    w._filter_btns["goals"].click()
    assert w._current_item.uid == B and "优先带出" in w._pickup_hint.text()
    changed = Mock()
    dialog = SettingsDialog(s.cfg, s.path, on_saved=changed, current_config=lambda: s.cfg)
    try:
        dialog.show()
        dialog._tabs.setCurrentIndex(2)
        assert dialog._pickup_cb.isVisible() and dialog._pickup_cb.isChecked()
        QTest.keyClick(dialog._pickup_cb, Qt.Key.Key_Space)
        dialog._on_save_clicked()
        changed.assert_called_once()
        loaded = load_config(s.path)
        assert loaded.display.show_pickup_advice is False and loaded.display.goals[B].remaining == 1
        w.apply_config(loaded)
        assert not w._pickup_hint.text() and not w._pickup_hint.isVisible()
        assert "还缺 1" in w._detail_recommend.text() and "可能稀缺" in w._decision_hint.text()
        tag = tag_for(SimpleNamespace(db=s.db, cfg=loaded), B)
        assert not tag.pickup and tag.attention == "少单" and tag_reminder(tag) == "带出1"
    finally:
        dialog.close()


def test_missing_trader_has_no_stale_amount_after_scrolling_to_another_item(scene):
    s, w = scene, scene.win
    a, b = s.items
    b = replace(b, trader_price_rub=0)
    s.db.save_sync_payload(SyncPayload([a, b], "offline", 1, 1, s.now.isoformat()))
    add_quote(s)
    w.resize(720, 480)
    w.refresh_data()
    s.app.processEvents()
    scroll = w._detail_scroll.verticalScrollBar()
    assert w._current_item.uid == A and "600,000" in w._detail_recommend.text()
    assert scroll.maximum() > 0
    scroll.setValue(scroll.maximum())
    scrolled = scroll.value()
    add_quote(s, amount=650_000, offset=1)
    w.quote_result(A, "")
    s.app.processEvents()
    assert w._current_item.uid == A and "650,000" in w._detail_recommend.text()
    assert scroll.value() == scrolled > 0
    w._item_list.setCurrentRow(1)
    s.app.processEvents()
    assert scroll.value() == 0 and w._current_item.uid == B
    assert "暂无可靠报价" in w._detail_recommend.text()
    assert "暂无收购价" in w._detail_prices.text()
    assert "先留核价" in w._pickup_hint.text()
    assert "₽" not in w._detail_recommend.text() + w._detail_prices.text() + w._historical_price.text()
    assert tag_for(s, B).price_text == "待核"
    assert w._detail_scroll.viewport().rect().contains(
        w._detail_name.mapTo(w._detail_scroll.viewport(), w._detail_name.rect().center())
    )


@pytest.mark.parametrize("size", [48, 63, 84])
def test_priority_and_scarcity_badges_render_in_separate_colors_inside_cells(scene, size):
    cfg = scene.cfg.display
    first = replace(scene.items[0], best_price=120_000, best_source=PriceSource.FLEA,
                    market_state="band", stack_max_size=20, width=1, height=1, slots=1)
    second = replace(scene.db.get(B), supply=replace(first.supply, pattern="长期少单"))
    local = replace(second, best_price=67_772, best_source=PriceSource.HISTORY)
    public = replace(local, best_source=PriceSource.ESTIMATE)
    for item, qty, reminder in [(first, 1, "优先"), (first, 4, "优×4"), (second, 1, "长期少单"),
                                (local, 1, "长期少单"), (public, 1, "长期少单"),
                                (replace(local, fee_deducted=True), 1, "长期少单"),
                                (replace(public, fee_deducted=True), 1, "长期少单"),
                                (replace(public, fee_deducted=True, best_price=765_432), 1, "长期少单")]:
        cell = GridCellBox(8, 8, size, size, 1, 1)
        tag = build_overlay_tag(RecognitionResult(cell, item, .99, False, "icon", stack_count=qty), cfg)
        assert tag_reminder(tag) == reminder
        side = size + 16
        canvas = QImage(side, side, QImage.Format.Format_RGBA8888)
        canvas.fill(Qt.GlobalColor.transparent)
        painter = QPainter(canvas)
        try:
            paint_overlay_tags(painter, [tag], cfg, cell_px=size)
        finally:
            painter.end()
        live = np.frombuffer(canvas.constBits(), dtype=np.uint8).reshape(side, side, 4)[:, :, :3]
        offline = render_tags_on_bgr(np.zeros((side, side, 3), np.uint8), [tag], cfg, cell_px=size)[:, :, ::-1]
        for rgb in (live, offline):
            y, x = np.where(rgb.any(axis=2))
            assert 8 <= x.min() and x.max() < 8 + size
            assert 8 <= y.min() and y.max() < 8 + size
            body = rgb[8:8 + size, 8:8 + size].astype(int)
            assert body[-size // 3:, :size // 2].any()  # 金额仍然在左下角
            assert not body[-size // 4:, size * 9 // 10:].any()
            if item.best_source in (PriceSource.HISTORY, PriceSource.ESTIMATE):
                source = body[-size // 3:, :size // 3]
                assert (source[:, :, 2] > source[:, :, 1] + 40).sum() > 4
                expected = "历" if item.best_source == PriceSource.HISTORY else "估"
                assert tag.badge_text == expected + ("净" if item.fee_deducted else "")
            badge = body[:size // 2]
            if item is first:
                assert (badge[:, :, 1] > badge[:, :, 0] + 35).sum() > 20
            else:
                assert (badge[:, :, 0] > badge[:, :, 1] + 25).sum() > 20


@pytest.mark.parametrize("count", [0, 79, 80, 81, 241])
def test_filter_paging_keyboard_and_empty_state(scene, count):
    w = scene.win
    if count:
        items = [replace(scene.items[0], uid=str(i), name=f"区域物资 {i:03d}", short_name=f"物资 {i:03d}")
                 for i in range(count)]
        scene.db.save_sync_payload(SyncPayload(items, "fixture", 150, 160, scene.now.isoformat()))
    w._search_input.setText("区域物资")
    QTest.keyClick(w._search_input, Qt.Key.Key_Return)
    assert w._item_list.count() == min(count, 80)
    assert w._result_count_lbl.text() == f"显示 {min(count, 80)} / {count}"
    assert w._more_btn.isHidden() == (count <= 80)
    if count:
        assert w._item_list.hasFocus()
        for start in range(80, count, 80):
            w._more_btn.click()
            assert w._item_list.currentRow() == start
            assert w._item_list.count() == min(count, start + 80)
        assert len({i.uid for i in w._search_results}) == count
        assert w._more_btn.isHidden()
    else:
        assert w._current_item is None and not w._goal_btn.isEnabled()
        assert w._detail_recommend.text() == "" and not w._clear_filter_btn.isHidden()
    w._clear_filter_btn.click()
    assert w._item_list.count() == min(count or 2, 80)
    QTest.keyClick(w, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
    assert w._search_input.hasFocus()
    QTest.keyClick(w, Qt.Key.Key_Escape)
    assert not w.isVisible()


def test_correct_filter_color_offline_stamp_and_channels(scene):
    w = scene.win
    add_quote(scene)
    w.refresh_data("离线缓存")
    w._filter_btns["red"].click()
    assert w._item_list.count() == 1 and w._current_item.uid == A
    assert "600,000" in w._detail_recommend.text() and "5%–10%" in w._detail_prices.text()
    assert "挂单源" in w._detail_prices.text() and "检查" in w._detail_prices.text()
    assert "离线缓存" in w._decision_hint.text()
    assert "60万" in w._item_list.item(0).text()
    assert tag_for(scene).tier == ValueTier.RED
    scene.cfg.display.tier_by_per_slot = True
    scene.cfg.display.price_display_mode = "per_slot"
    w.apply_config(scene.cfg)
    assert w._item_list.count() == 0 and "单格" in w._filter_btns["red"].text()
    w._filter_btns["all"].click()
    assert "15万/格" in w._item_list.item(0).text()
    assert w._item_list.item(0).foreground().color().name().lower() == scene.cfg.display.colors.purple.lower()
    assert tag_for(scene).tier == ValueTier.PURPLE and tag_for(scene).price_text == "15万/格"
    w._filter_btns["watch"].click()
    assert w._item_list.count() == 1 and w._current_item.uid == B
    assert "商人" in w._detail_recommend.text() and "500" in w._detail_recommend.text()
    assert "快照共 2 单" in w._detail_prices.text() and "888" not in w._detail_prices.text()
    assert "可能稀缺" in w._decision_hint.text()
    w.quote_result(B, "挂单查询限流")
    assert "限流" in w._decision_hint.text()
    scene.cfg.data.market_depth_enabled = False
    w.apply_config(scene.cfg)
    scene.cb.quote.reset_mock()
    w._request_selected()
    assert not scene.cb.quote.called and "联网挂单已关闭" in w._decision_hint.text()


def test_continuous_quotes_keep_list_rows_while_updating_visible_amounts(scene):
    w = scene.win
    first = w._item_list.item(0)
    other = w._item_list.item(1)
    assert w._current_item.uid == A and "32,000" in w._detail_recommend.text()
    w.quote_result(A, "离线缓存")
    assert "离线缓存" in w._decision_hint.text() and w._item_list.item(0) is first
    add_quote(scene)
    w.quote_result(A, "")
    assert w._item_list.item(0) is first and w._item_list.item(1) is other
    assert w._current_item is scene.db.get(A) and "60万" in first.text()
    assert "600,000" in w._detail_recommend.text() and "离线缓存" not in w._decision_hint.text()
    add_quote(scene, B, 800_000, 2)
    w.quote_result(B, "")
    assert w._item_list.item(0) is first and "80万" in first.text()
    assert "60万" in other.text() and w._current_item.uid == A and w._item_list.currentRow() == 1
    w._filter_btns["red"].click()
    assert w._item_list.count() == 2
    add_quote(scene, A, 40_000, 3)
    w.quote_result(A, "")
    assert w._item_list.count() == 1 and w._current_item.uid == B
    assert "800,000" in w._detail_recommend.text()


def test_timer_clears_live_price_and_keeps_rare_warning_without_full_reload(scene, monkeypatch):
    from tkf_price.data import price_db

    s = scene
    add_quote(s)
    stamp = s.now.isoformat()
    s.db.save_market_quotes([MarketQuote(B, 2, 0, "thin", stamp, stamp)])
    s.win.refresh_data()
    assert "600,000" in s.win._detail_recommend.text()

    class Clock(datetime):
        age = timedelta(hours=1)

        @classmethod
        def now(cls, tz=None):
            return (s.now + cls.age).astimezone(tz)

    monkeypatch.setattr(price_db, "datetime", Clock)
    monkeypatch.setattr(s.db, "_reload_locked", lambda: pytest.fail("unnecessary full reload"))
    runtime = SimpleNamespace(db=s.db, assistant_window=s.win, _source_note="", _on_quote_finished=Mock(),
                              _hot_reload_ticks=0, _try_hot_reload_config=Mock(), _try_reload_icon_index=Mock())
    runtime._expire_quotes = lambda: TarkovPriceApp._expire_quotes(runtime)
    for _ in range(5):
        TarkovPriceApp._on_hot_reload_tick(runtime)
    runtime._on_quote_finished.assert_not_called()
    TarkovPriceApp._on_hot_reload_tick(runtime)
    assert "600,000" in s.win._detail_recommend.text() and "旧快照" in s.win._decision_hint.text()
    assert "旧快照" in s.db.get(B).market_warning
    runtime._on_quote_finished.assert_called_once_with("", "")
    runtime._on_quote_finished.reset_mock()
    Clock.age = timedelta(days=1)
    for _ in range(6):
        TarkovPriceApp._on_hot_reload_tick(runtime)
    assert "32,000" in s.win._detail_recommend.text() and "600,000" not in s.win._detail_prices.text()
    assert "过期" in s.win._decision_hint.text()
    assert "少单过期" in s.win._item_list.item(1).text()
    assert tag_for(s).price == 32_000 and tag_for(s, B).tier == ValueTier.WATCH
    for _ in range(6):
        TarkovPriceApp._on_hot_reload_tick(runtime)
    runtime._on_quote_finished.assert_called_once_with("", "")


def test_goal_editor_manual_only_undo_map_and_restart(scene):
    w = scene.win
    assert w._current_item.uid == A
    opened = []

    def edit():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QDialog)
        opened.append(True)
        try:
            dialog.findChild(QComboBox).setCurrentText("任务")
            target, owned = dialog.findChildren(QSpinBox)
            target.setValue(3)
            owned.setValue(2)
            dialog.findChild(QCheckBox).setChecked(True)
        finally:
            dialog.accept()

    QTimer.singleShot(0, edit)
    w._goal_btn.click()
    assert opened
    goal = CollectionGoal(3, 2, "任务", True)
    assert load_config(scene.path).display.goals[A] == goal
    assert "还缺 1" in w._detail_recommend.text() and "确认带出" in w._confirm_btn.text()
    w._filter_btns["goals"].click()
    assert w._item_list.count() == 1 and w._current_item.uid == A
    scene.cfg.display.min_display_price = 1_000_000
    tag = tag_for(scene)
    assert tag_reminder(tag) == "带出1"
    for _ in range(3):
        w.record_scan([tag], [], elapsed_ms=200)
    assert scene.cfg.display.goals[A] == goal
    w._map_goal_btn.click()
    scene.cb.target.assert_called_once_with(A)
    w._confirm_btn.click()
    assert load_config(scene.path).display.goals[A].owned == 3
    assert w._confirm_btn.isHidden() and w._map_goal_btn.isHidden()
    w._confirm_goal()
    assert scene.cfg.display.goals[A].owned == 3
    w._undo_goal_btn.click()
    assert load_config(scene.path).display.goals[A] == goal
    w._save_goal(A, None)
    assert w._item_list.count() == 0 and not w._undo_goal_btn.isHidden()
    w._undo_goal_btn.click()
    assert w._current_item.uid == A and scene.cfg.display.goals[A] == goal
    draft = deepcopy(scene.cfg)
    draft.maps.enabled = False
    draft.display.goals[A] = replace(goal, target=8)
    w.apply_config(draft)
    assert w._map_goal_btn.isHidden() and w._undo_goal_btn.isHidden()
    assert "还缺 6" in w._detail_recommend.text()


@pytest.mark.parametrize("editing", ["other", "both", "cancel"])
def test_simultaneous_settings_and_assistant_changes_do_not_erase_ownership(scene, editing):
    cfg = scene.cfg
    cfg.display.wishlist_items = ["原始词"]
    save_config(cfg, scene.path)
    saved = Mock()
    dialog = SettingsDialog(cfg, scene.path, on_saved=saved, current_config=lambda: cfg)
    dialog.show()
    try:
        dialog._deduct_fee_cb.setChecked(True)
        if editing != "other":
            dialog._wl_text.setPlainText("新词")
        scene.win._wishlist_btn.click()
        scene.win._save_goal(A, CollectionGoal(4, 2, "藏身处"))
        assert load_config(scene.path).display.wishlist_items == ["原始词", A]
        dialog._on_save_clicked()
        if editing != "other":
            assert dialog._tabs.currentIndex() == 2 and not saved.called
            assert set(dialog._wl_text.toPlainText().splitlines()) == {A, "新词"}
            if editing == "cancel":
                dialog.reject()
            else:
                dialog._on_save_clicked()
        actual = load_config(scene.path)
        assert actual.display.goals[A].remaining == 2
        assert set(actual.display.wishlist_items) == {A, "新词" if editing == "both" else "原始词"}
        assert saved.call_count == int(editing != "cancel")
        assert actual.data.flea_deduct_fee == (editing != "cancel")
    finally:
        dialog.close()


def test_history_counts_physical_cells_once_and_groups_by_session(scene):
    w = scene.win
    add_quote(scene)
    first, second, detail = tag_for(scene), tag_for(scene, x=120), tag_for(scene, via="inspect_item")
    doubtful = replace(first, is_low_confidence=True)
    tags = [first, second, detail, doubtful]
    regions = compute_region_summaries(tags, [(0, 0, 300, 220, 5, 4)], scene.cfg.display)
    assert len(regions) == 1 and (regions[0].item_count, regions[0].total_price) == (2, 1_200_000)
    entry = build_scan_history_entry([detail], [], elapsed_ms=50)
    assert entry.detail_only and entry.item_count == 1 and entry.total_price == 600_000
    assert "单品估值" in format_scan_history_clipboard(entry)
    live = {"serial": 1, "in_raid": True, "live": True, "map_key": "customs"}
    for frame in (2, 3, 4):
        entry = w.record_scan(tags, regions, elapsed_ms=100, session=live, frame_id=frame)
        assert (entry.item_count, entry.total_price, entry.red_hits) == (2, 1_200_000, 2)
    assert len(w.history_entries) == 3 and "高价命中 6 次" in w._kpi_label.text()
    assert "战局 1" in format_scan_history_clipboard(entry)
    w._end_session_btn.click()
    assert w.record_scan([first], [], elapsed_ms=1, session=live).scope == "未分组"
    assert w.record_scan([first], [], elapsed_ms=1, session={**live, "serial": 2}).scope.startswith("战局 2")
    assert w.record_scan([first], [], elapsed_ms=1, session={**live, "in_raid": False}).scope == "局外仓库"
    assert w.record_scan([first], [], elapsed_ms=1).scope == "未分组"
    w._scope_combo.setCurrentText(entry.scope)
    assert len(w._visible_history) == 3 and "高价命中 6 次" in w._kpi_label.text()
    w.clear_history()
    assert not w._visible_history and not w.history_entries and w._scope_combo.count() == 1


@pytest.mark.parametrize("enabled,win32,response,note", [
    (False, True, True, "已关闭"), (True, True, True, "已向系统请求"),
    (True, True, False, "请求失败"), (True, False, False, "当前系统不支持"),
    (True, True, OSError(), "调用失败"),
])
def test_privacy_footer_reflects_platform_and_api(scene, monkeypatch, enabled, win32, response, note):
    w = scene.win
    fake = Mock(side_effect=response if isinstance(response, OSError) else None, return_value=response)
    monkeypatch.setattr(assistant_window, "sys", SimpleNamespace(platform="win32" if win32 else "darwin"))
    monkeypatch.setattr(w, "_set_affinity", fake)
    scene.cfg.assistant.exclude_from_capture = enabled
    w._apply_capture_exclusion()
    assert note in w._footer_hint.text()
    if win32:
        fake.assert_called_once_with(int(w.winId()), enabled)
    else:
        assert not fake.called


def test_disabled_map_and_assistant_are_consistent_in_tray_and_hotkeys(scene, monkeypatch):
    monkeypatch.setattr(QSystemTrayIcon, "show", lambda self: None)
    map_callback, assist_callback = Mock(), Mock()
    tray = TrayController(Mock(), Mock(), Mock(), Mock(), on_toggle_map=map_callback,
                          on_toggle_assistant=assist_callback)
    runtime = SimpleNamespace(
        cfg=scene.cfg, db=scene.db, assistant_window=scene.win, tray=tray, map_viewer=Mock(),
        capture=Mock(), worker=Mock(), overlay=Mock(), pipeline=Mock(), _update_tray_status=Mock(),
    )
    try:
        draft = deepcopy(scene.cfg)
        draft.maps.enabled = draft.assistant.enabled = False
        TarkovPriceApp._apply_config(runtime, draft, notify_body="")
        assert runtime.capture.set_hotkeys.call_args.args[-2:] == ("", "")
        assert not tray._map_action.isEnabled() and not tray._assistant_action.isEnabled()
        assert not scene.win.isVisible()
        TarkovPriceApp._on_map_toggle_requested(runtime, True)
        TarkovPriceApp._on_toggle_map_from_tray(runtime)
        TarkovPriceApp._on_assistant_toggle_requested(runtime, True)
        TarkovPriceApp._on_toggle_assistant_from_tray(runtime)
        TarkovPriceApp._on_map_target(runtime, A)
        assert not scene.win.isVisible()
        runtime.map_viewer.toggle_visible.assert_not_called()
        runtime.map_viewer.show_target_pois.assert_not_called()
        TarkovPriceApp._apply_config(runtime, scene.cfg, notify_body="")
        assert tray._map_action.isEnabled() and tray._assistant_action.isEnabled()
        tray._map_action.trigger()
        tray._assistant_action.trigger()
        map_callback.assert_called_once()
        assist_callback.assert_called_once()
    finally:
        tray.hide()


def test_f5_to_map_uses_active_goals_only_and_never_marks_progress(scene):
    cfg, w = scene.cfg, scene.win
    goal = CollectionGoal(3, 1, "任务", True)
    cfg.display.goals[A] = goal
    cfg.display.goals[B] = CollectionGoal(1, 1)
    runtime = SimpleNamespace(
        cfg=cfg, db=scene.db, map_viewer=Mock(), market=Mock(),
        assistant_window=w, _target_names=TarkovPriceApp._target_names,
    )
    w._on_map_targets = lambda uid: TarkovPriceApp._on_map_target(runtime, uid)
    w._run_search()
    TarkovPriceApp._update_targets(runtime)
    names = {"风扇", "冷却风扇", "Cooling Fan"}
    runtime.map_viewer.set_target_filter.assert_called_once_with(names)
    w._map_goal_btn.click()
    assert not w.isVisible()
    runtime.map_viewer.show_target_pois.assert_called_once_with(names)
    assert cfg.display.goals[A] == goal


@pytest.mark.parametrize("interruption", ["none", "hide", "pause", "resume", "foreground", "other_frame"])
def test_ordering_late_quote_cannot_reopen_frame_or_rewrite_history(scene, interruption):
    s = scene
    rect = WindowRect(0, 0, 320, 240, True)
    runtime = SimpleNamespace(
        cfg=s.cfg, db=s.db, capture=Mock(), worker=Mock(presentation_generation=10), map_viewer=Mock(),
        assistant_window=s.win, overlay=Mock(), market=Mock(), _paused=False, _visible_scan=None,
        _banner_clear_deadline=0.0, _banner_clear_timer=Mock(), _update_tray_status=Mock(),
    )
    runtime.map_viewer.raid_session = {"serial": 1, "in_raid": True, "live": True, "map_key": "customs"}
    runtime.capture.get_foreground_window_rect.return_value = rect
    results = [
        RecognitionResult(GridCellBox(x, 0, 120, 120, 2, 2), s.db.get(A), .99, False, "icon")
        for x in (0, 120)
    ]
    tags = [tag_for(s), tag_for(s, x=120)]
    output = FrameOutput(True, 60, tags, results, 200, source_frame_id=8,
                         grid_regions=[(0, 0, 300, 200, 5, 4)])
    runtime.overlay._tags = tags
    TarkovPriceApp._on_frame_ready(runtime, rect, output, 10)
    assert runtime.overlay.set_tags.call_count == 1
    TarkovPriceApp._on_scan_recorded(runtime, replace(output, source_frame_id=7), 10)
    assert not s.win.history_entries
    TarkovPriceApp._on_scan_recorded(runtime, output, 10)
    old = s.win.history_entries[0]
    assert (old.total_price, old.frame_id) == (64_000, 8)
    runtime.overlay.set_tags.reset_mock()
    add_quote(scene)
    if interruption == "hide":
        runtime.worker.presentation_generation += 1
        TarkovPriceApp._on_frame_ready(runtime, rect, None, 11)
    elif interruption in ("pause", "resume"):
        TarkovPriceApp._on_toggle_pause(runtime, True)
        if interruption == "resume":
            TarkovPriceApp._on_toggle_pause(runtime, False)
    elif interruption == "foreground":
        runtime.capture.get_foreground_window_rect.return_value = None
    elif interruption == "other_frame":
        runtime.worker.presentation_generation += 1
    TarkovPriceApp._on_quote_finished(runtime, A, "")
    if interruption == "none":
        assert runtime.overlay.set_tags.call_count == 1
        new = runtime.overlay.set_tags.call_args
        assert [tag.price for tag in new.args[0]] == [600_000, 600_000]
        assert all(tag.source == PriceSource.FLEA for tag in new.args[0])
        assert new.kwargs["region_summaries"][0].total_price == 1_200_000
        assert "600,000" in s.win._detail_recommend.text()
    else:
        runtime.overlay.set_tags.assert_not_called()
    assert s.win.history_entries == [old]
    assert old.total_price == 64_000 and old.items[0].source == PriceSource.TRADER
    assert old.red_hits == 0 and old.frame_id == 8

 
def test_real_icon_cache_format_and_damaged_file_fallback(scene, tmp_path):
    win = scene.win
    win._icons_dir = tmp_path
    for ext, rgb in (("webp", "#257b90"), ("png", "#c0a080")):
        Image.new("RGBA", (64, 64), rgb).save(tmp_path / f"{A}.{ext}", lossless=True)
    win._run_search()
    assert win._icon_label.pixmap().toImage().pixelColor(4, 4).name() == "#257b90"
    win._icon_cache.clear()
    (tmp_path / f"{A}.webp").write_bytes(b"broken")
    assert win._load_item_icon(A).toImage().pixelColor(4, 4).name() == "#c0a080"
    assert win._load_item_icon("../" + A) is None


@pytest.mark.parametrize("raw,shown", [(.2, 30), (.3, 30), (.73, 73), (1, 100), (1.4, 100), ("bad", 94)])
def test_assistant_opacity_agrees_with_configuration(scene, raw, shown):
    cfg = deepcopy(scene.cfg)
    cfg.assistant = replace(cfg.assistant, opacity=raw)
    scene.win.apply_config(cfg)
    assert scene.win._opacity_slider.value() == shown
    assert round(cfg.assistant.opacity * 100) == shown
    assert abs(scene.win.windowOpacity() - shown / 100) < 0.006


@pytest.mark.parametrize("position", ["middle", "bottom", "back_to_top"])
def test_quote_can_enter_first_page_without_stealing_selection_or_scroll(scene, position):
    from PySide6.QtCore import QPoint

    w = scene.win
    items = [replace(scene.items[0], uid=f"{i:024x}", name=f"材料 {i:03d}",
                     trader_price_rub=50_000 - i) for i in range(110)]
    scene.db.save_sync_payload(SyncPayload(items, "fixture", 150, 160, scene.now.isoformat()))
    w._run_search()
    scene.app.processEvents()

    def top_id():
        row = w._item_list.indexAt(QPoint(3, 3)).row()
        assert row >= 0
        return w._search_results[row].uid

    current = w._current_item.uid
    assert current == items[0].uid and len(w._search_results) == 80
    newcomer = items[-1].uid
    assert newcomer not in {it.uid for it in w._search_results}
    bar = w._item_list.verticalScrollBar()
    assert bar.maximum() > 32
    if position == "back_to_top":
        w._item_list.setCurrentRow(40)
        scene.app.processEvents()
        current = items[40].uid
        assert w._current_item.uid == current and bar.value() > 0
        bar.setValue(0)
        w.quote_result(current, "挂单查询限流")
        scene.app.processEvents()
        assert top_id() == items[0].uid and w._current_item.uid == current
        assert "挂单查询限流" in w._decision_hint.text()
    else:
        bar.setValue(bar.maximum() if position == "bottom" else 32)
    scene.app.processEvents()
    anchor = top_id()
    assert anchor != current
    add_quote(scene, newcomer)
    w.quote_result(newcomer, "")
    scene.app.processEvents()
    assert w._search_results[0].uid == newcomer and "60万" in w._item_list.item(0).text()
    assert top_id() == anchor and w._current_item.uid == current
    assert w._item_list.currentRow() == (41 if position == "back_to_top" else 1)
    assert w._item_list.count() == (110 if position == "bottom" else 80)
    w.quote_result(current, "离线缓存")
    scene.app.processEvents()
    assert "离线缓存" in w._decision_hint.text() and top_id() == anchor
    w._search_input.setText("材料 109")
    QTest.keyClick(w._search_input, Qt.Key.Key_Return)
    scene.app.processEvents()
    assert w._item_list.verticalScrollBar().value() == 0 and w._current_item.uid == newcomer
