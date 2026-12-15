"""默认净价与手动毛价的离线数据库、F2/F5 和配置一致性。"""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from tkf_price.config import AppConfig, DataConfig, DisplayConfig, load_config, save_config
from tkf_price.data import price_db
from tkf_price.data.market_depth import MarketQuote
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import (
    build_overlay_tag,
    build_scan_history_entry,
    classify_tier,
    compute_best_price,
    compute_price_breakdown,
    compute_region_summaries,
    estimate_flea_fee,
    format_scan_history_clipboard,
)
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult, SupplyHistory

UID = "a" * 24


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("净价回归不得访问网络")

    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)


def catalog(db, now, *, trader=9500, base=10_000):
    item = ItemRecord(UID, "工具", "工具", width=2, height=1, slots=2,
                      stack_max_size=10, base_price=base, trader_price_rub=trader,
                      trader_name="商人", last_offer_count=40)
    payload = SyncPayload([item], "offline", 150, 160, now.isoformat())
    db.save_sync_payload(payload)
    return payload


@pytest.mark.parametrize("deduct,base,trader,level,amount,source,badge", [
    (True, 10_000, 9500, 0, 9500, PriceSource.TRADER, "商"),
    (True, 10_000, 9000, 0, 9000, PriceSource.FLEA, "净"),
    (True, 10_000, 9001, 0, 9001, PriceSource.TRADER, "商"),
    (True, 10_000, 8999, 0, 9000, PriceSource.FLEA, "净"),
    (True, 10_000, 9200, 3, 9300, PriceSource.FLEA, "净"),
    (True, 0, 9500, 0, 10_000, PriceSource.FLEA, "市"),
    (True, 0, 11_000, 0, 11_000, PriceSource.TRADER, "商"),
    (False, 10_000, 11_000, 0, 10_000, PriceSource.FLEA, "市"),
])
def test_sqlite_scan_detail_and_copy_keep_one_selected_amount(
    tmp_path, deduct, base, trader, level, amount, source, badge,
):
    now = datetime.now(UTC)
    db = PriceDatabase(tmp_path / "prices.db", flea_deduct_fee=deduct, intel_center_level=level)
    payload = catalog(db, now, trader=trader, base=base)
    stamp = now.isoformat()
    db.save_market_quotes([MarketQuote(UID, 40, 10_000, "band", stamp, stamp)])
    # 刷新、304 和重开只从毛价重算；不会把净额当作下一次扣费的输入。
    db.reload()
    db.save_sync_payload(replace(payload, items=[], not_modified=True))
    reopened = PriceDatabase(db.db_path, flea_deduct_fee=deduct, intel_center_level=level)
    for reader in (db, reopened):
        item = reader.get(UID)
        assert (item.flea_price, item.best_price, item.best_source) == (10_000, amount, source)
        assert item.fee_deducted == (badge == "净")
        cfg = DisplayConfig()
        tag = build_overlay_tag(RecognitionResult(
            GridCellBox(0, 0, 128, 64, 2, 1), item, 1, False, "icon", stack_count=3,
        ), cfg)
        assert (tag.unit_price, tag.price, tag.per_slot_price) == (amount, amount * 3, round(amount * 3 / 2))
        assert tag.badge_text == badge and tag.tier == classify_tier(amount * 3, cfg.tiers)
        summaries = compute_region_summaries([tag], [(0, 0, 128, 64, 1, 2)], cfg, min_items=1)
        assert summaries[0].total_price == amount * 3
        entry = build_scan_history_entry([tag], summaries, elapsed_ms=1)
        assert entry.total_price == amount * 3 and entry.items[0].source_label == badge
        assert f"[{badge}]" in format_scan_history_clipboard(entry)
        detail = compute_price_breakdown(item, intel_center_level=level)
        assert (detail.best_net_price, detail.recommended_source) == (amount, source)
        assert detail.per_slot_best == round(amount / 2)
        assert detail.flea_gross == 10_000 and detail.trader_price == trader
        expected_fee = (700 if level == 3 else 1000) if base else 0
        assert detail.flea_fee == expected_fee
        assert detail.flea_net == 10_000 - detail.flea_fee


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("management,trader,amount,merchant", [
    (0, 9300, 9300, False), (0, 9301, 9301, True),
    (50, 9450, 9450, False), (50, 9451, 9451, True),
])
def test_default_net_sparse_reference_uses_strict_trader_comparison(
    tmp_path, monkeypatch, local, management, trader, amount, merchant,
):
    now = datetime.now(UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    Clock.current = now - timedelta(hours=2)
    monkeypatch.setattr(price_db, "datetime", Clock)
    db = PriceDatabase(tmp_path / "history.db", intel_center_level=3, hideout_management_level=management)
    catalog(db, now, trader=trader)
    if local:
        for age in (2, 1):
            Clock.current = now - timedelta(hours=age)
            stamp = Clock.current.isoformat()
            db.save_market_quotes([MarketQuote(UID, 40, 10_000, "band", stamp, stamp, history_ok=True)])
    Clock.current = now
    stamp = now.isoformat()
    supply = SupplyHistory(3, 3, 3, 3, estimate=10_000, estimate_samples=3,
                           estimate_as_of=(now - timedelta(hours=1)).isoformat())
    db.save_market_quotes([MarketQuote(UID, 1, 0, "thin", stamp, stamp, supply=supply)])
    reopened = PriceDatabase(db.db_path, intel_center_level=3, hideout_management_level=management)
    for reader in (db, reopened):
        item = reader.get(UID)
        source = PriceSource.TRADER if merchant else PriceSource.HISTORY if local else PriceSource.ESTIMATE
        assert (item.flea_price, item.best_price, item.best_source) == (0, amount, source)
        assert item.fee_deducted == (not merchant)
        detail = compute_price_breakdown(item, intel_center_level=3, hideout_management_level=management)
        assert (detail.best_net_price, detail.recommended_source) == (amount, source)
        assert detail.flea_gross == 0
    assert db.band_history(db.get(UID)).reference == (10_000 if local else 0)
    assert db.configure_pricing(flea_deduct_fee=False)
    assert db.get(UID).best_price == 10_000 and not db.get(UID).fee_deducted


def test_default_net_and_level_switches_preserve_observed_gross(tmp_path):
    now = datetime.now(UTC)
    db = PriceDatabase(tmp_path / "default.db")
    catalog(db, now, trader=9200)
    stamp = now.isoformat()
    db.save_market_quotes([MarketQuote(UID, 40, 10_000, "band", stamp, stamp)])
    assert db.flea_deduct_fee
    assert (db.get(UID).best_price, db.get(UID).best_source) == (9200, PriceSource.TRADER)
    assert db.configure_pricing(intel_center_level=3)
    assert (db.get(UID).best_price, db.get(UID).best_source) == (9300, PriceSource.FLEA)
    assert db.get(UID).fee_deducted
    assert db.configure_pricing(flea_deduct_fee=False)
    assert db.get(UID).best_price == db.get(UID).flea_price == 10_000
    assert not db.get(UID).fee_deducted
    assert db.configure_pricing(flea_deduct_fee=True)
    db.reload()
    assert db.get(UID).best_price == 9300 and db.get(UID).flea_price == 10_000
    assert not db.configure_pricing(flea_deduct_fee=True, intel_center_level=3)


@pytest.mark.parametrize("override,expected", [("", True), ("data: {}\n", True), ("data:\n  flea_deduct_fee: false\n", False)])
def test_new_missing_and_saved_fee_preferences(tmp_path, override, expected):
    assert AppConfig().data.flea_deduct_fee
    path = tmp_path / "config.yaml"
    path.write_text(override, encoding="utf-8")
    cfg = load_config(path)
    assert cfg.data.flea_deduct_fee is expected
    cfg.data.intel_center_level = 3
    cfg.data.hideout_management_level = 37
    save_config(cfg, path)
    reloaded = load_config(path)
    assert reloaded.data.flea_deduct_fee is expected and reloaded.data.intel_center_level == 3
    assert reloaded.data.hideout_management_level == 37


@pytest.mark.parametrize("value,expected", [(0, 0), (50, 50), (-1, 0), (51, 50), (None, 0), ("bad", 0)])
def test_management_config_range_and_invalid_values(value, expected):
    assert DataConfig(hideout_management_level=value).hideout_management_level == expected


@pytest.mark.parametrize("intel,management,fee", [(0, 50, 1000), (2, 50, 1000), (3, 0, 700),
                                               (3, 1, 697), (3, 25, 625), (3, 50, 550)])
def test_management_discount_requires_intel_three(intel, management, fee):
    assert estimate_flea_fee(10_000, 10_000, intel_center_level=intel,
                             hideout_management_level=management) == fee


@pytest.mark.parametrize("price,management,fee", [
    (10_050, 0, 704),  # 减免后 703.5，取偶数向上。
    (10_150, 0, 710),  # 减免后 710.5，取偶数向下。
    (10_050, 50, 553),  # 技能减免后 552.75，取最接近整数。
    (10_005, 37, 589),  # 技能减免后 589.2945。
])
def test_fee_rounds_after_discount_including_half_even_and_manual_skill(price, management, fee):
    assert estimate_flea_fee(price, price, intel_center_level=3, hideout_management_level=management) == fee
    assert compute_best_price(price, 1, base_price=price, last_offer_count=40, deduct_fee=True,
                              intel_center_level=3, hideout_management_level=management) == (
        price, price - fee, PriceSource.FLEA,
    )


def test_management_hot_reload_and_disabled_preference_retention(tmp_path):
    now = datetime.now(UTC)
    db = PriceDatabase(tmp_path / "management.db", intel_center_level=3)
    catalog(db, now, trader=9400)
    stamp = now.isoformat()
    db.save_market_quotes([MarketQuote(UID, 40, 10_000, "band", stamp, stamp)])
    assert (db.get(UID).best_price, db.get(UID).best_source) == (9400, PriceSource.TRADER)
    assert db.configure_pricing(hideout_management_level=50)
    assert (db.get(UID).best_price, db.get(UID).best_source) == (9450, PriceSource.FLEA)
    detail = compute_price_breakdown(db.get(UID), intel_center_level=3, hideout_management_level=50)
    assert (detail.flea_gross, detail.flea_fee, detail.flea_net, detail.best_net_price) == (10_000, 550, 9450, 9450)
    assert db.configure_pricing(flea_deduct_fee=False)
    assert db.hideout_management_level == 50 and db.get(UID).best_price == 10_000
    assert db.configure_pricing(flea_deduct_fee=True)
    assert db.get(UID).best_price == 9450
    assert db.configure_pricing(intel_center_level=2)
    assert (db.get(UID).best_price, db.get(UID).best_source) == (9400, PriceSource.TRADER)
    assert db.hideout_management_level == 50


def test_management_policy_reload_failure_rolls_back_preferences(tmp_path, monkeypatch):
    db = PriceDatabase(tmp_path / "rollback.db", intel_center_level=3, hideout_management_level=25)

    def fail():
        raise RuntimeError("offline reload failed")

    monkeypatch.setattr(db, "_reload_locked", fail)
    with pytest.raises(RuntimeError, match="offline reload failed"):
        db.configure_pricing(flea_deduct_fee=False, intel_center_level=2, hideout_management_level=50)
    assert (db.flea_deduct_fee, db.intel_center_level, db.hideout_management_level) == (True, 3, 25)


@pytest.mark.parametrize("deduct", [False, True])
def test_fee_increase_keeps_cost_anomaly_guard_even_when_deduction_is_disabled(tmp_path, deduct):
    gross, base = 150_000, 1000
    assert estimate_flea_fee(gross, base, tax_ti=.03, tax_tr=.03) < gross
    assert estimate_flea_fee(gross, base) >= gross
    assert compute_best_price(gross, 500, base_price=base, last_offer_count=40, deduct_fee=deduct) == (
        0, 500, PriceSource.TRADER,
    )
    db = PriceDatabase(tmp_path / "cost.db", flea_deduct_fee=deduct)
    now = datetime.now(UTC)
    catalog(db, now, trader=500, base=base)
    stamp = now.isoformat()
    db.save_market_quotes([MarketQuote(UID, 40, gross, "band", stamp, stamp)])
    item = db.get(UID)
    assert item.market_state == "cost" and not item.fee_deducted
    assert (item.flea_price, item.best_price, item.best_source) == (0, 500, PriceSource.TRADER)


@pytest.mark.parametrize("state,tags,count,source", [
    ("expired", [], 40, PriceSource.FLEA),
    ("unavailable", ["noFlea"], 40, PriceSource.FLEA),
    ("thin", [], 1, PriceSource.FLEA),
    ("expired", [], 1, PriceSource.HISTORY),
    ("empty", ["noFlea"], 0, PriceSource.ESTIMATE),
])
def test_breakdown_rejects_invalid_market_metadata(state, tags, count, source):
    item = ItemRecord(UID, "工具", "工具", tags=tags, market_state=state,
                      last_offer_count=count, base_price=10_000, flea_price=10_000,
                      best_price=9000, best_source=source, trader_price_rub=9500, fee_deducted=True)
    detail = compute_price_breakdown(item)
    assert detail.flea_gross == detail.flea_fee == detail.flea_net == 0
    assert (detail.best_net_price, detail.recommended_source) == (9500, PriceSource.TRADER)


@pytest.mark.parametrize("price,base", [(0, 10_000), (-1, 10_000), (10_000, 0), (10_000, -1)])
def test_nonpositive_fee_inputs_remain_unavailable(price, base):
    assert estimate_flea_fee(price, base) == 0


@pytest.mark.parametrize("price,base,fee,discounted", [
    (1, 10**12, 52_428_800_000_000_000, 36_700_160_000_000_000),
    (10**12, 1, 52_428_800_000_000_000, 36_700_160_000_000_000),
    (1000, 10_000, 2012, 1409),
    (100_000, 10_000, 20_125, 14_088),
    (10_005, 10_005, 1000, 700),
    (10_015, 10_015, 1002, 701),
])
def test_fee_ratio_extremes_discount_and_rounding(price, base, fee, discounted):
    assert estimate_flea_fee(price, base) == fee
    assert estimate_flea_fee(price, base, intel_center_level=2) == fee
    assert estimate_flea_fee(price, base, intel_center_level=3) == discounted
    assert estimate_flea_fee(price, base, tax_ti=0, tax_tr=0) == 0


def test_raising_a_listing_can_reduce_take_home_and_switch_to_the_trader(tmp_path):
    # 固定同一基准，特意让最高报价的到手金额低于前一档。两个 0.05 都不是固定抽成率。
    quotes = [
        (67_772, 10_105, 57_667),
        (200_000, 59_322, 140_678),
        (500_000, 273_629, 226_371),
        (1_000_000, 877_686, 122_314),
    ]
    db = PriceDatabase(tmp_path / "markup.db")
    now = datetime.now(UTC)
    catalog(db, now, base=11_000, trader=150_000)
    for i, (gross, fee, net) in enumerate(quotes):
        stamp = (now - timedelta(minutes=4 - i)).isoformat()
        assert db.save_market_quotes([MarketQuote(UID, 40, gross, "band", stamp, stamp)]) == 1
        item = db.get(UID)
        detail = compute_price_breakdown(item)
        assert (detail.flea_gross, detail.flea_fee, detail.flea_net) == (gross, fee, net)
        source = PriceSource.TRADER if net < 150_000 else PriceSource.FLEA
        assert (item.best_price, item.best_source) == (max(net, 150_000), source)
        assert (detail.best_net_price, detail.recommended_source) == (item.best_price, source)


def test_f5_trader_winner_keeps_market_details_and_setting_can_disable_net(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tkf_price.overlay.assistant_window import BattleAssistantWindow
    from tkf_price.overlay.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    db = PriceDatabase(tmp_path / "gui.db")
    now = datetime.now(UTC)
    catalog(db, now)
    stamp = now.isoformat()
    db.save_market_quotes([MarketQuote(UID, 40, 10_000, "band", stamp, stamp)])
    window = BattleAssistantWindow(cfg, db, state_file=tmp_path / "ui.json")
    path = tmp_path / "settings.yaml"
    dialog = SettingsDialog(cfg, path)
    try:
        window._render_item_detail(db.get(UID))
        assert "商人收购" in window._detail_recommend.text() and "9,500" in window._detail_recommend.text()
        assert "净" not in window._detail_recommend.text()
        text = window._detail_prices.text()
        assert "10,000" in text and "1,000 ₽（10.0%）" in text and "9,000" in text
        assert dialog._deduct_fee_cb.isChecked() and dialog._intel_spin.isEnabled()
        assert dialog._hideout_management_spin.isEnabled()
        dialog._hideout_management_spin.setValue(37)
        dialog._deduct_fee_cb.setChecked(False)
        assert not dialog._intel_spin.isEnabled()
        assert not dialog._hideout_management_spin.isEnabled()
        draft = dialog.build_config()
        save_config(draft, path)
        assert not load_config(path).data.flea_deduct_fee
        assert load_config(path).data.hideout_management_level == 37
        db.configure_pricing(flea_deduct_fee=draft.data.flea_deduct_fee)
        window.apply_config(draft)
        window._render_item_detail(db.get(UID))
        assert "10,000" in window._detail_recommend.text() and "市场 5%–10%" in window._detail_recommend.text()
    finally:
        dialog.close()
        window.close()
        app.processEvents()


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("trader", [9000, 9500])
@pytest.mark.parametrize("deduct,base", [(True, 10_000), (True, 0), (False, 10_000)])
def test_f5_history_source_and_amount_never_override_a_trader_winner(
    tmp_path, monkeypatch, local, trader, deduct, base,
):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tkf_price.overlay.assistant_window import BattleAssistantWindow

    app = QApplication.instance() or QApplication([])
    now = datetime.now(UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    Clock.current = now - timedelta(hours=2)
    monkeypatch.setattr(price_db, "datetime", Clock)
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    cfg.data.intel_center_level = 3
    cfg.data.hideout_management_level = 50
    cfg.data.flea_deduct_fee = deduct
    db = PriceDatabase(tmp_path / "history-gui.db", flea_deduct_fee=deduct,
                       intel_center_level=3, hideout_management_level=50)
    catalog(db, now, trader=trader, base=base)
    if local:
        for age in (2, 1):
            Clock.current = now - timedelta(hours=age)
            stamp = Clock.current.isoformat()
            db.save_market_quotes([MarketQuote(UID, 40, 10_000, "band", stamp, stamp, history_ok=True)])
    Clock.current = now
    stamp = now.isoformat()
    supply = SupplyHistory(3, 3, 3, 3, estimate=10_000, estimate_samples=3,
                           estimate_as_of=(now - timedelta(hours=1)).isoformat())
    db.save_market_quotes([MarketQuote(UID, 1, 0, "thin", stamp, stamp, supply=supply)])
    window = BattleAssistantWindow(cfg, db, state_file=tmp_path / "history-ui.json")
    try:
        item = db.get(UID)
        before = item.flea_price, item.best_price, item.best_source
        net = deduct and base > 0
        merchant = net and trader > 9450
        expected = trader if merchant else 9450 if net else 10_000
        window._render_item_detail(item)
        main = window._detail_recommend.text()
        assert ("商人收购" if merchant else "本机历史" if local else "公开历史估算") in main
        assert f"{expected:,}" in main
        assert ("净额" in main) == (net and not merchant)
        history = window._historical_price.text()
        assert ("历 · 本机" if local else "估 · 公开历史") in history and "税前 10,000" in history
        if net:
            assert "预估手续费 550 ₽（5.5%）" in history and "预计到手 9,450 ₽" in history
        elif deduct:
            assert "缺少计费基准，无法估算" in history
            assert "预估手续费 0" not in history and "预计到手" not in history
        else:
            assert "预估手续费" not in history and "预计到手" not in history and "无法估算" not in history
        assert ("商人回收更划算" in history) == merchant
        assert ("历史参考已计入估值" in window._detail_prices.text()) == (not merchant)
        assert item.flea_price == 0
        assert (item.flea_price, item.best_price, item.best_source) == before
    finally:
        window.close()
        app.processEvents()


def test_f5_historical_fee_consumes_reference_without_showing_negative_proceeds(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tkf_price.overlay.assistant_window import BattleAssistantWindow

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    now = datetime.now(UTC)
    db = PriceDatabase(tmp_path / "history-cost-gui.db")
    catalog(db, now, trader=500, base=1000)
    stamp = now.isoformat()
    supply = SupplyHistory(3, 3, 3, 3, estimate=150_000, estimate_samples=3,
                           estimate_as_of=(now - timedelta(hours=1)).isoformat())
    db.save_market_quotes([MarketQuote(UID, 1, 0, "thin", stamp, stamp, supply=supply)])
    window = BattleAssistantWindow(cfg, db, state_file=tmp_path / "history-cost-ui.json")
    try:
        item = db.get(UID)
        window._render_item_detail(item)
        assert "商人收购" in window._detail_recommend.text() and "500" in window._detail_recommend.text()
        assert "净" not in window._detail_recommend.text()
        history = window._historical_price.text()
        assert "估 · 公开历史税前 150,000" in history and "预估手续费" in history
        assert "预计到手 0 ₽" in history and "预计到手 -" not in history
        assert "商人回收更划算" in history
        assert (item.flea_price, item.best_price, item.best_source) == (0, 500, PriceSource.TRADER)
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("deduct", [True, False])
@pytest.mark.parametrize("trader", [9500, 11_000])
def test_f5_current_market_missing_base_never_claims_zero_fee_or_net(tmp_path, monkeypatch, deduct, trader):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tkf_price.overlay.assistant_window import BattleAssistantWindow

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    cfg.data.flea_deduct_fee = deduct
    db = PriceDatabase(tmp_path / "missing-base-gui.db", flea_deduct_fee=deduct)
    now = datetime.now(UTC)
    catalog(db, now, trader=trader, base=0)
    stamp = now.isoformat()
    db.save_market_quotes([MarketQuote(UID, 40, 10_000, "band", stamp, stamp)])
    window = BattleAssistantWindow(cfg, db, state_file=tmp_path / "missing-base-ui.json")
    try:
        item = db.get(UID)
        window._render_item_detail(item)
        merchant = deduct and trader > 10_000
        expected = trader if merchant else 10_000
        main = window._detail_recommend.text()
        assert ("商人收购" if merchant else "市场 5%–10%") in main and f"{expected:,}" in main
        assert "净" not in main and not item.fee_deducted
        details = window._detail_prices.text()
        assert "缺少计费基准，未扣手续费" in details
        assert "预计手续费" not in details and "净额" not in details and "已扣费" not in details
    finally:
        window.close()
        app.processEvents()
