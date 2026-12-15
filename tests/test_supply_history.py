"""PvE 历史估值、来源及时间边界。合成输入，不依赖在线市场或本机数据。"""

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from tkf_price.config import CollectionGoal, DisplayConfig
from tkf_price.data import price_db
from tkf_price.data.market_depth import SupplyHistory, parse_depth, summarize_supply
from tkf_price.data.price_db import BandHistory, PriceDatabase
from tkf_price.data.pricing import (
    build_overlay_tag,
    build_scan_history_entry,
    compute_price_breakdown,
    compute_region_summaries,
    format_scan_history_clipboard,
    market_attention,
    pickup_advice,
    tag_reminder,
)
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult, ValueTier

ID = "a" * 24
OTHER = "b" * 24
T = datetime(2026, 12, 14, 5, 0, tzinfo=UTC)


def point(hours, count, avg=75_000):
    return {
        "timestamp": (T - timedelta(hours=hours)).isoformat(),
        "listingCount": count, "avgPrice": avg, "minPrice": 1, "maxPrice": 99_999_999,
    }


def payload(at=T, *, count=20, price=75_000, uid=ID, history=(), low=False):
    return {
        "tarkovId": uid, "sellable": True, "meta": {"game": "pve"},
        "price": {
            "listingCount": count, "isLowConfidence": low, "isStale": False,
            "updatedAt": at.isoformat(), "avgPrice": 888_888, "minPrice": 1, "median": 222_222,
        },
        "supplyPressure": [
            {"price": price, "offers": max(count - 1, 0), "totalUnits": 1000},
            {"price": 1, "offers": 1, "totalUnits": 90},
        ],
        "priceHistory": list(history),
    }


def quote(at=T, **kwargs):
    data = payload(at, **kwargs)
    return parse_depth(data, data["tarkovId"], at)


def test_source_window_excludes_current_future_missing_and_conflicting_observations():
    china = timezone(timedelta(hours=8))
    a = point(1, 20)
    repeat = {**a, "timestamp": (T - timedelta(hours=1)).astimezone(china).isoformat()}
    data = [None, True, {}, point(0, 30), point(-1, 20), point(1, True), point(3, -1),
            point(4, "30"), point(5, 3.5), point(6, 10**10), point(7, None),
            {"timestamp": "broken", "listingCount": 30},
            {"timestamp": "2026-12-13T20:00", "listingCount": 0},
            a, repeat, point(24, 5), point(24, 20), point(24, 5),
            point(7 * 24, 0), point(7 * 24 + .01, 19), point(30 * 24, 90), point(30 * 24 + .01, 50)]
    expected = SupplyHistory(2, 1, 4, 2)
    assert summarize_supply(data, T) == summarize_supply(data[::-1], T) == expected
    assert summarize_supply("malformed", T) == SupplyHistory()
    assert summarize_supply([a] * 20, T) == SupplyHistory(1, 1, 1, 1)


@pytest.mark.parametrize(("counts", "spacing", "start", "expected"), [
    ([19] * 18, 1, 1, ""),                  # 同一天的密集采样
    ([0] * 13, 30, 1, ""),                  # 30 天样本数不足
    ([1] * 14, 24, 1, ""),                  # 月度跨度只有 13 天
    ([2] * 14, 27, 60, ""),                 # 最近两天根本没有观测
    ([20, 19] + [2] * 18, 24, 1, "长期少单"),
    ([20] * 2 + [0] * 18, 24, 1, "长期少单"),
    ([20] * 3 + [1] * 17, 24, 1, ""),
    ([20] * 6 + [2] * 4, 6, 1, "短时少单"),
    ([20] * 5 + [2] * 5, 6, 1, "供应不稳"),
    ([20] * 7, 12, 1, ""),
    ([20] * 8, 6, 1, ""),                   # 周度跨度不够两天
    ([20] * 8, 7, 1, "短时少单"),
])
def test_supply_pattern_requires_density_span_and_recent_observations(counts, spacing, start, expected):
    rows = [point(start + i * spacing, n) for i, n in enumerate(counts)]
    parsed = quote(count=2, history=rows)
    assert parsed.band == 0 and parsed.supply.pattern == expected
    assert parsed.supply.samples_30d == len(rows)


def test_recent_supply_recovery_outweighs_older_shortage():
    rows = [point(1 + 7 * j, 32) for j in range(8)]
    rows += [point(172 + 5 * j, 2) for j in range(90)]
    supply = quote(count=0, history=rows).supply
    assert supply.full_7d == supply.samples_7d == 8
    assert supply.full_30d == 8 and supply.samples_30d == 98
    assert supply.pattern == "短时少单"


@pytest.mark.parametrize(("averages", "count", "volatile"), [
    ([100, 100, 100, 100, 100, 300], 20, False),
    ([100, 100, 100, 100, 199, 900], 20, False),
    ([100, 100, 100, 100, 200, 200], 20, True),
    ([100, 100, 100, 100, 200, 200], 19, False),
    ([100, 100, True, None, "2", 200, 200], 50, False),
])
def test_aggregate_amounts_never_become_a_live_band(averages, count, volatile):
    rows = [point(1 + 5 * j, count, n) for j, n in enumerate(averages)]
    sparse, full = quote(count=2, history=rows), quote(history=rows)
    assert sparse.supply.volatile is volatile and full.supply.volatile is volatile
    assert sparse.band == 0 and full.band == 75_000


def test_public_history_averages_distinct_well_supplied_snapshots_not_offers_or_current_price():
    # 三次足量记录等权，跨度 47 小时。同一时间的不一致记录整组排除。
    rows = [
        point(1, 20, 60_000), point(2, 250, 75_000), point(48, 23, 90_000),
        point(1, 20, 60_000), point(3, 19, 680_000), point(0, 25, 100_000), point(-1, 55, 5),
        point(4, 20, 5), point(4, 20, 7), point(4, 20, 5), point(48.001, 80, 100),
        point(8, 42, True), point(9, 42, "70000"), point(10, 42, 0), point(11, 42, 10**12),
        {**point(6, 42, 99_000), "isLowConfidence": True}, {**point(7, 42, 1), "isStale": True},
    ]
    for seq in (rows, rows[::-1]):
        supply = quote(count=4, low=True, history=seq).supply
        assert (supply.estimate_samples, supply.estimate) == (3, 75_000)
        assert supply.estimate_as_of == (T - timedelta(hours=1)).isoformat()


@pytest.mark.parametrize(("ages", "prices", "expected"), [
    ([1, 2], [75_000] * 2, 0),
    ([1, 1.25, 1.99], [75_000] * 3, 0),
    ([1, 1.25, 2], [75_000] * 3, 75_000),
    ([24, 25, 48], [60_000, 75_000, 90_000], 75_000),
    ([24.001, 25, 48], [75_000] * 3, 0),
    ([1, 2, 48], [60_000, 75_000, 90_001], 0),
    ([1, 2, 3, 4], [75_000, 75_000, 75_001, 75_001], 75_001),
])
def test_public_estimate_requires_stability_span_count_and_recent_sample(ages, prices, expected):
    rows = [point(age, 20, price) for age, price in zip(ages, prices, strict=True)]
    assert summarize_supply(rows, T).estimate == expected


@pytest.fixture
def market(tmp_path, monkeypatch):
    class Clock(datetime):
        current = T

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    monkeypatch.setattr(price_db, "datetime", Clock)
    # 历史证据测试使用手动关闭扣费的毛价口径；净额择高另由参数用例覆盖。
    db = PriceDatabase(tmp_path / "prices.db", flea_deduct_fee=False)
    first = ItemRecord(ID, "门卡", "卡", width=1, height=1, last_offer_count=60,
                       trader_price_rub=1_234, base_price=75_000)
    second = replace(first, uid=OTHER, name="工具", short_name="工具", trader_price_rub=0)
    db.save_sync_payload(SyncPayload([first, second], "offline", 1, 1, T.isoformat()))
    return db, Clock


def record(db, clock, at, **kwargs):
    clock.current = at
    value = quote(at, **kwargs)
    assert db.save_market_quotes([value]) == 1
    return value


def tag_for(item, x=0, cfg=None, *, qty=1, cols=1, low=False, override=0):
    result = RecognitionResult(GridCellBox(x, 0, 64 * cols, 64, cols, 1), item, .82, low, "icon",
                               stack_count=qty, override_price=override)
    return build_overlay_tag(result, cfg or DisplayConfig())


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize(("trader", "net", "expected", "use_trader"), [
    (0, False, 75_000, False),
    (74_999, False, 75_000, False),
    (75_000, False, 75_000, False),
    (75_001, False, 75_001, True),
    (67_500, True, 67_500, False),  # 基价相同，手续费为 2 × 5%
    (67_501, True, 67_501, True),
])
def test_one_f2_amount_trader_must_strictly_beat_the_selected_history(market, local, trader, net, expected, use_trader):
    db, clock = market
    db.configure_pricing(flea_deduct_fee=net)
    item = replace(db.get(ID), trader_price_rub=trader, stack_max_size=10, width=2, slots=2)
    db.save_sync_payload(SyncPayload([item], "test", 1, 1, T.isoformat()))
    if local:
        record(db, clock, T - timedelta(hours=5), price=72_000)
        record(db, clock, T - timedelta(hours=1), price=75_000)
    rows = [point(h, 40, 110_000 if local else 75_000) for h in (1, 2, 3)]
    record(db, clock, T, count=0 if local else 19, low=True, history=rows)
    source = PriceSource.TRADER if use_trader else PriceSource.HISTORY if local else PriceSource.ESTIMATE
    badge = "商" if use_trader else ("历" if local else "估") + ("净" if net else "")
    for reader in (db, PriceDatabase(db.db_path, flea_deduct_fee=net)):
        priced = reader.get(ID)
        assert (priced.flea_price, priced.best_price, priced.best_source) == (0, expected, source)
        tag = tag_for(priced, qty=4, cols=2)
        assert (tag.source, tag.badge_text, tag.unit_price) == (source, badge, expected)
        assert (tag.price, tag.per_slot_price) == (expected * 4, expected * 2)
        assert tag.tier == ValueTier.PURPLE and tag.attention
        detail = compute_price_breakdown(priced)
        assert (detail.recommended_source, detail.best_net_price, detail.per_slot_best) == (
            source, expected, round(expected / 2),
        )
        assert detail.flea_gross == detail.flea_net == 0
        entry = build_scan_history_entry([tag], [], elapsed_ms=1)
        assert entry.total_price == expected * 4 and entry.items[0].source_label == badge
        copied = format_scan_history_clipboard(entry)
        assert f"[{badge}]" in copied
        assert "历 = 本机历史区间价" in copied and "估 = 公开历史估价" in copied


def test_public_estimate_does_not_seed_local_history_and_expires_with_the_current_snapshot(market):
    db, clock = market
    for at in (T - timedelta(hours=4), T):
        rows = [point((T - at).total_seconds() / 3600 + h, 20) for h in (1, 2, 3)]
        record(db, clock, at, count=0, history=rows)
    assert tag_for(db.get(ID)).badge_text == "估" and db.band_history(db.get(ID)) == BandHistory()
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT count(*) FROM pve_band_history").fetchone()[0] == 0
    clock.current = T + timedelta(hours=24)
    assert db.refresh_market_age() == 1
    for reader in (db, PriceDatabase(db.db_path, flea_deduct_fee=False)):
        tag = tag_for(reader.get(ID))
        assert (tag.price, tag.badge_text, tag.attention) == (1234, "商", "少单过期")


def test_real_band_replaces_estimate_and_non_sparse_failures_do_not_use_history(market):
    db, clock = market
    rows = [point(h, 40) for h in (2, 3, 4)]
    record(db, clock, T, count=4, history=rows)
    assert db.get(ID).best_source == PriceSource.ESTIMATE
    record(db, clock, T, count=20, price=52_000, history=rows)
    assert (db.get(ID).best_price, tag_for(db.get(ID)).badge_text) == (52_000, "市")
    for reason in ("missing", "stale", "blocked"):
        raw = payload(count=20 if reason == "missing" else 4, history=rows)
        raw["supplyPressure"] = []
        raw["price"]["isStale"] = reason == "stale"
        raw["sellable"] = reason != "blocked"
        db.save_market_quotes([parse_depth(raw, ID, T)])
        assert db.get(ID).best_source == PriceSource.TRADER
        assert tag_for(db.get(ID)).price == 1234


def test_ageing_local_evidence_falls_back_to_public_without_rewriting_the_old_snapshot(market):
    db, clock = market
    record(db, clock, T - timedelta(days=7), price=80_000)
    record(db, clock, T - timedelta(hours=4), price=82_000)
    record(db, clock, T, count=3, history=[point(h, 50, 60_000) for h in (1, 2, 4)])
    old = db.get(ID)
    clock.current += timedelta(seconds=1)
    assert db.refresh_market_age() == 1
    assert (tag_for(old).price, tag_for(old).badge_text) == (82_000, "历")
    assert (tag_for(db.get(ID)).price, tag_for(db.get(ID)).badge_text) == (60_000, "估")
    assert db.refresh_market_age() == 0


def test_unstable_local_evidence_suppresses_public_fallback(market):
    db, clock = market
    record(db, clock, T - timedelta(hours=4), price=75_000)
    record(db, clock, T - timedelta(hours=1), price=180_000)
    record(db, clock, T, count=3, history=[point(h, 70, 80_000) for h in (1, 2, 4)])
    assert db.band_history(db.get(ID)).volatile
    assert (db.get(ID).best_price, tag_for(db.get(ID)).badge_text) == (1234, "商")


def test_single_local_observation_uses_public_then_clears_on_same_time_correction(market):
    db, clock = market
    record(db, clock, T - timedelta(hours=2), price=65_000)
    rows = [point(h, 20, 72_000) for h in (1, 3, 5)]
    record(db, clock, T, count=2, history=rows)
    assert (db.get(ID).best_price, tag_for(db.get(ID)).badge_text) == (72_000, "估")
    record(db, clock, T, count=2, history=rows[:2])
    assert (db.get(ID).best_price, tag_for(db.get(ID)).badge_text) == (1234, "商")
    db.reload()
    assert not db.get(ID).supply.estimate and tag_for(db.get(ID)).price == 1234


def test_catalog_sparse_can_use_prior_verified_bands_but_never_catalog_aggregates(market):
    db, clock = market
    record(db, clock, T - timedelta(hours=5), price=71_000)
    last = record(db, clock, T - timedelta(hours=2), price=72_000)
    clock.current = T
    item = replace(db.get(ID), last_offer_count=2, updated_at=T.isoformat(), flea_avg24h=1_000_000)
    db.save_sync_payload(SyncPayload([item], "offline", 1, 1, T.isoformat()))
    assert not db.get(ID).market_as_of and db.get(ID).market_state == "thin"
    assert (tag_for(db.get(ID)).price, tag_for(db.get(ID)).badge_text) == (72_000, "历")
    # 上游撤销了先前那条完整分布，即使目录时间更晚也要撤下其历史记录。
    correction = replace(last, checked_at=T.isoformat(), history_ok=False, warning="来源标记低置信")
    assert db.save_market_quotes([correction]) == 1
    for reader in (db, PriceDatabase(db.db_path, flea_deduct_fee=False)):
        assert reader.band_history(reader.get(ID)).samples_7d == 1
        assert tag_for(reader.get(ID)).price == 1234


def test_history_valuation_and_expiry_never_open_sqlite_per_cell(market, monkeypatch):
    db, clock = market
    record(db, clock, T - timedelta(hours=6), price=80_000)
    record(db, clock, T - timedelta(hours=1), price=70_000)
    record(db, clock, T, count=1)
    monkeypatch.setattr(db, "_connect", lambda: pytest.fail("unexpected read on display path"))
    with db.read_snapshot():
        assert all(tag_for(db.get(ID)).price == 70_000 for _ in range(100))
    assert db.refresh_market_age() == 0
    clock.current += timedelta(days=1)
    assert db.refresh_market_age() == 1
    assert tag_for(db.get(ID)).price == 1234


def test_verified_local_price_beats_public_estimate_and_is_counted_once_even_after_restart(market):
    db, clock = market
    first = record(db, clock, T - timedelta(days=8), price=300_000)
    record(db, clock, T - timedelta(days=2), price=80_000)
    last = record(db, clock, T - timedelta(hours=2), price=98_765)
    assert db.get(ID).best_price == db.get(ID).flea_price == 98_765
    assert db.band_history(db.get(ID)).reference == 0
    old_item = db.get(ID)
    record(db, clock, T, count=2, history=[point(1 + i * 7, 70, 120_000) for i in range(8)])
    record(db, clock, T, count=0, uid=OTHER)
    assert db.save_market_quotes([first]) == 0
    assert old_item.flea_price == last.band
    for reader in (db, PriceDatabase(db.db_path, flea_deduct_fee=False)):
        item = reader.get(ID)
        assert item.supply == SupplyHistory(8, 8, 8, 8, "短时少单", estimate=120_000,
                                           estimate_samples=7, estimate_as_of=(T - timedelta(hours=1)).isoformat())
        assert market_attention(item) == "短时少单"
        assert reader.band_history(item) == BandHistory(2, 3, 98_765, last.as_of)
        assert reader.band_history(reader.get(OTHER)) == BandHistory()
        assert item.best_source == PriceSource.HISTORY
        assert item.flea_price == compute_price_breakdown(item).flea_gross == 0
        assert not item.fee_deducted and item.best_price == 98_765
        assert compute_price_breakdown(item).per_slot_best == 98_765
        cfg = DisplayConfig(min_display_price=999_999)
        a, b = tag_for(item, cfg=cfg), tag_for(reader.get(OTHER), x=64, cfg=cfg)
        assert a.tier == b.tier == ValueTier.WATCH and tag_reminder(a) == "短时少单"
        assert b.price == 0 and b.price_text == "待核"
        assert a.price == a.per_slot_price == 98_765
        assert a.badge_text == "历" and a.price_text == "9.9万"
        region = compute_region_summaries([a, b], [(0, 0, 128, 64, 1, 2)], cfg, min_items=1)
        assert len(region) == 1 and region[0].total_price == 98_765
        entry = build_scan_history_entry([a, b], region, elapsed_ms=1)
        assert (entry.item_count, entry.total_slots, entry.total_price) == (1, 1, 98_765)
        text = format_scan_history_clipboard(entry)
        assert "门卡 — 9.9万 [历]" in text and "短时少单" in text and "工具 — 暂无报价 [-]" in text
        assert all(value not in text for value in ("1234", "[商]", "12万", "88.9万", "22.2万"))
    # 一次新的完整分布结束少单状态，旧标记不得残留。
    record(db, clock, T + timedelta(minutes=1), price=85_000)
    assert db.get(ID).best_source == PriceSource.FLEA and not market_attention(db.get(ID))
    assert db.get(ID).supply == SupplyHistory() and not db.band_history(db.get(ID)).reference
    assert entry.total_price == 98_765 and entry.items[0].source_label == "历"


@pytest.mark.parametrize(("gap", "amount", "expected", "volatile"), [
    (3599, 89_000, 0, False),
    (3600, 90_000, 90_000, False),
    (3600, 90_001, 0, True),
    (7200, 45_000, 45_000, False),
])
def test_reference_uses_latest_exact_band_only_when_supported(market, gap, amount, expected, volatile):
    db, clock = market
    t = T - timedelta(seconds=1)
    record(db, clock, t - timedelta(seconds=gap), price=60_000)
    record(db, clock, t, price=amount)
    record(db, clock, T, count=0)
    past = db.band_history(db.get(ID))
    assert past.samples_7d == 2 and past.reference == expected and past.volatile is volatile
    assert db.get(ID).best_price == (expected or 1234)
    assert tag_for(db.get(ID)).badge_text == ("历" if expected else "商")


def test_strict_source_order_including_submillisecond_and_duplicate_timezones(market):
    db, clock = market
    first = T - timedelta(hours=6)
    record(db, clock, first, price=68_000)
    same = first.astimezone(timezone(timedelta(hours=8)))
    record(db, clock, same, price=72_000)
    assert not db.save_market_quotes([quote(first - timedelta(microseconds=1), count=2)])
    assert db.get(ID).flea_price == 72_000
    record(db, clock, T, count=2)
    assert db.band_history(db.get(ID)) == BandHistory(1, 1)


def test_valid_revision_replaces_earlier_price_at_the_same_instant(market):
    db, clock = market
    record(db, clock, T - timedelta(hours=3), price=70_000)
    revised = T - timedelta(hours=1)
    record(db, clock, revised, price=140_000)
    record(db, clock, revised.astimezone(timezone(timedelta(hours=8))), price=72_000)
    record(db, clock, T, count=1)
    item = db.get(ID)
    assert db.band_history(item).samples_7d == 2
    assert (item.best_source, item.best_price) == (PriceSource.HISTORY, 72_000)


@pytest.mark.parametrize("problem", ["low", "unknown_confidence", "missing_level", "retracted", "expired",
                                     "volatile", "cost", "not_for_sale"])
def test_corrections_retract_bad_history_instead_of_silently_reusing_it(market, problem):
    db, clock = market
    when = T - timedelta(hours=2)
    record(db, clock, when, price=61_000)
    data = payload(when, price=70_000)
    if problem == "low":
        data["price"]["isLowConfidence"] = True
    elif problem == "unknown_confidence":
        del data["price"]["isLowConfidence"]
    elif problem == "missing_level":
        data["supplyPressure"].pop()
    elif problem == "retracted":
        data["price"]["listingCount"] = 1
    elif problem == "expired":
        data["price"]["isStale"] = True
    elif problem == "volatile":
        data["priceHistory"] = [point(3 + i * 5, 30, a) for i, a in enumerate([100] * 4 + [300] * 2)]
    elif problem == "cost":
        data["supplyPressure"][0]["price"] = 10**11
    else:
        data["sellable"] = False
    assert db.save_market_quotes([parse_depth(data, ID, when)]) == 1
    record(db, clock, T - timedelta(minutes=20), price=68_000)
    record(db, clock, T, count=2)
    assert db.band_history(db.get(ID)) == BandHistory(1, 1)


def test_supply_anomaly_suppresses_otherwise_good_historical_amounts(market):
    db, clock = market
    record(db, clock, T - timedelta(hours=4))
    record(db, clock, T - timedelta(hours=1))
    rows = [point(1 + i * 5, 33, a) for i, a in enumerate([100] * 4 + [300] * 2)]
    record(db, clock, T, count=1, history=rows)
    assert db.band_history(db.get(ID)) == BandHistory(2, 2, volatile=True)
    assert db.get(ID).best_price == 1234
    full = record(db, clock, T + timedelta(seconds=10), history=rows)
    assert full.band == 75_000 and market_attention(db.get(ID)) == "价格波动"
    assert pickup_advice(db.get(ID), DisplayConfig()).action == "先核价"


def test_aging_out_of_7d_30d_and_live_quote_lifetime(market):
    db, clock = market
    record(db, clock, T - timedelta(days=30))
    record(db, clock, T - timedelta(days=7))
    record(db, clock, T - timedelta(hours=2))
    record(db, clock, T, count=2, history=[point(1 + i * 26, 1) for i in range(16)])
    assert db.band_history(db.get(ID)).reference == 75_000
    assert db.band_history(db.get(ID)).samples_30d == 3
    assert market_attention(db.get(ID)) == "长期少单"
    assert tag_for(db.get(ID)).price == 75_000
    clock.current = T + timedelta(seconds=1)
    assert db.refresh_market_age() == 1
    assert db.band_history(db.get(ID)) == BandHistory(1, 2)
    assert tag_for(db.get(ID)).price == 1234
    db = PriceDatabase(db.db_path, flea_deduct_fee=False)
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT count(*) FROM pve_band_history").fetchone()[0] == 2
    clock.current = T + timedelta(days=1)
    assert db.refresh_market_age() >= 1
    assert db.get(ID).market_state == "expired" and db.get(ID).supply == SupplyHistory()
    assert market_attention(db.get(ID)) == "少单过期"
    assert db.band_history(db.get(ID)) == BandHistory()


def test_legacy_schema_works_without_inventing_history_and_bad_summary_degrades(market):
    db, clock = market
    record(db, clock, T - timedelta(hours=6))
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("DROP TABLE pve_market_supply")
        conn.execute("DROP TABLE pve_band_history")
        assert len(conn.execute("PRAGMA table_info(pve_market_depth)").fetchall()) == 7
    db = PriceDatabase(db.db_path, flea_deduct_fee=False)
    assert db.get(ID).best_price == 75_000
    record(db, clock, T, count=2, history=[point(1, 8)])
    assert db.band_history(db.get(ID)) == BandHistory()
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("UPDATE pve_market_supply SET summary = ?", ('{"samples_7d": true}',))
    db.reload()
    assert db.get(ID).supply == SupplyHistory() and db.get(ID).best_price == 1234


def test_history_write_failure_rolls_back_both_quote_and_snapshot(market):
    db, clock = market
    record(db, clock, T - timedelta(hours=3))
    before = db.get(ID)
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("""CREATE TRIGGER reject_history BEFORE INSERT ON pve_band_history
                        BEGIN SELECT RAISE(ABORT, 'history unavailable'); END""")
    clock.current = T
    with pytest.raises(sqlite3.IntegrityError, match="history unavailable"):
        db.save_market_quotes([quote(T, price=85_000)])
    assert db.get(ID) is before
    db.reload()
    assert db.get(ID).market_as_of == before.market_as_of and db.get(ID).flea_price == 75_000
    assert "旧快照" in db.get(ID).market_warning


def test_pickup_priority_respects_personal_progress_and_never_assumes_public_requirements(market):
    db, clock = market
    record(db, clock, T, count=2, history=[point(1 + i * 26, 1) for i in range(16)])
    item = replace(db.get(ID), quest_total_count=6, quest_fir_count=1)
    cfg = DisplayConfig(wishlist_items=["门卡"], goals={ID: CollectionGoal(3, 2, "任务", True)})
    assert pickup_advice(item, cfg).action == "优先带出"
    assert tag_reminder(tag_for(item, cfg=cfg)) == "带出1"
    assert cfg.goals[ID].owned == 2
    cfg.goals[ID] = replace(cfg.goals[ID], owned=3)
    assert pickup_advice(item, cfg).action == "优先留"
    cfg.wishlist_enabled = False
    assert pickup_advice(item, cfg).action == "先留核价"
    assert tag_reminder(tag_for(item, cfg=cfg)) == "长期少单"
    cfg.show_pickup_advice = False
    assert pickup_advice(item, cfg).action == "" and tag_for(item, cfg=cfg).attention == "长期少单"
    cfg.show_pickup_advice = True
    cfg.goals.clear()
    fresh = replace(item, market_state="band", last_offer_count=80, best_price=120_000, supply=SupplyHistory())
    assert pickup_advice(fresh, cfg).action == "核对带出要求"
    assert not tag_for(fresh, cfg=cfg).goal_remaining
    assert pickup_advice(replace(fresh, quest_fir_count=0, best_price=1200), cfg).action == "按需留"


def test_single_slot_suggestion_uses_actual_stack_and_footprint_and_suppresses_uncertain_tags(market):
    db, clock = market
    record(db, clock, T, price=50_000)
    item = replace(db.get(ID), stack_max_size=20, slots=2)
    cfg = DisplayConfig()
    cfg.tiers.purple_min = 95_000
    assert pickup_advice(item, cfg).action == "看空间"
    assert tag_for(item, qty=3, cols=2, cfg=cfg).pickup == ""
    high = tag_for(item, qty=4, cols=2, cfg=cfg)
    assert high.pickup == "优先" and high.per_slot_price == 100_000
    assert tag_reminder(high) == "优×4" and high.price == 200_000
    assert tag_reminder(tag_for(item, qty=3, cols=2, cfg=cfg)) == "×3"
    assert not tag_for(item, qty=5, cols=2, override=500_000, cfg=cfg).pickup
    cfg.tiers.purple_min = 50_000
    assert tag_reminder(tag_for(item, cfg=cfg)) == "优先"
    cfg.show_low_confidence_tags = True
    cfg.wishlist_items.append(ID)
    cfg.goals[ID] = CollectionGoal(3)
    low = tag_for(replace(item, quest_fir_count=2, hideout_total_count=5), cfg=cfg, low=True)
    assert not low.pickup and not low.need_quest and not low.need_hideout
    assert not low.is_wishlist and not low.goal_remaining and not tag_reminder(low)
    assert build_scan_history_entry([low], [], elapsed_ms=0) is None

