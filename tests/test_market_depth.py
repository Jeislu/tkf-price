"""公开挂单按笔统计，离线快照隔离和请求退避。"""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from tkf_price.config import DisplayConfig
from tkf_price.data import market_feed
from tkf_price.data.market_depth import MarketQuote, band_mean, fetch_depth, parse_depth
from tkf_price.data.market_feed import MarketFeed
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import (
    build_overlay_tag,
    build_scan_history_entry,
    compute_price_breakdown,
    format_scan_history_clipboard,
    item_tier,
    market_attention,
)
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult, ValueTier

UID = "5c0530ee86f774697952d952"
NOW = datetime(2026, 12, 14, 9, 44, tzinfo=UTC)


def _snapshot(count=80, now=NOW, uid=UID):
    return {
        "meta": {"game": "pve"},
        "tarkovId": uid, "sellable": True,
        "price": {
            "listingCount": count, "isStale": False, "updatedAt": now.isoformat(),
            "avgPrice": 1_000_000, "minPrice": 1, "median": 85_000,
        },
        "supplyPressure": [
            {"offers": count - 1, "price": 50_000, "totalUnits": count},
            {"offers": 1, "price": 1, "totalUnits": 3000},
        ],
    }


@pytest.mark.parametrize("n", [0, 1, 2, 4, 19, 20, 21, 25, 31, 39, 40, 41, 79, 80, 100, 101, 500])
def test_slice_by_order_rank_not_units_or_price_levels(n):
    levels = []
    orders = []
    for i in range(n):
        price = 5 + (i * 7919) % 10007
        if i > 0 and i % 4 == 0:
            levels[-1]["offers"] += 1
            price = levels[-1]["price"]
        else:
            levels.append({"price": price, "offers": 1, "totalUnits": 40 * (n - i)})
        orders.append(price)
    # 独立金标，逐笔展开，用每笔 20 个等长的小格直接切片。
    units = [p for p in sorted(orders) for _ in range(20)]
    expected = int(sum(units[n:2*n]) / n + 0.5) if n >= 20 else 0
    assert band_mean(levels, n) == expected
    assert band_mean(list(reversed(levels)), n) == expected


def test_eighty_order_example_and_half_rounding():
    prices = [705420, 718999, 719000, 720000, 740000, 743000, 749999, 750000, 750000]
    data = _snapshot()
    data["supplyPressure"] = [{"price": p, "offers": 1} for p in prices]
    data["supplyPressure"].append({"price": 970000, "offers": 71})
    assert parse_depth(data, UID, NOW).band == 745750
    assert band_mean([{"price": 2, "offers": 3}, {"price": 3, "offers": 37}], 40) == 3
    assert band_mean([{"price": 500, "offers": 10**9}], 10**9) == 500


@pytest.mark.parametrize("key,value", [
    ("offers", True), ("offers", -1), ("offers", 0), ("offers", 2.5), ("offers", 1),
    ("price", 0), ("price", True), ("price", "123"), ("price", -1), ("price", 10**12),
])
def test_broken_level_never_uses_aggregate_price(key, value):
    data = _snapshot()
    data["supplyPressure"][0][key] = value
    quote = parse_depth(data, UID, NOW)
    assert (quote.state, quote.band) == ("incomplete", 0)


@pytest.mark.parametrize("field,value", [
    ("meta", {"game": "legacy"}), ("tarkovId", "f" * 24), ("price", []),
    ("listingCount", True), ("listingCount", -1), ("listingCount", "20"),
    ("updatedAt", None), ("updatedAt", "2026-12-14T09:44:00"),
    ("updatedAt", (NOW + timedelta(seconds=301)).isoformat()),
])
def test_malformed_snapshot_rejected(field, value):
    data = _snapshot()
    (data if field in data else data["price"])[field] = value
    with pytest.raises(ValueError):
        parse_depth(data, UID, NOW)


@pytest.mark.parametrize("count,state", [(0, "empty"), (1, "thin"), (19, "thin"), (20, "band")])
def test_freshness_thin_and_unavailable(count, state):
    data = _snapshot(count)
    fresh = parse_depth(data, UID, NOW)
    assert (fresh.state, fresh.band) == (state, 50_000 if count >= 20 else 0)
    assert fresh.status(NOW + timedelta(hours=24)) == "expired"
    assert "旧快照" in parse_depth(data, UID, NOW + timedelta(hours=1)).warning
    assert parse_depth(data, UID, NOW + timedelta(hours=24)).band == 0
    data["price"]["isStale"] = True
    assert parse_depth(data, UID, NOW).state == "expired"
    data["sellable"] = False
    assert parse_depth(data, UID, NOW).state == "unavailable"


def test_sparse_history_without_any_well_supplied_means_only_warns():
    data = _snapshot(2)
    data["price"]["isLowConfidence"] = True
    data["priceHistory"] = [
        {"timestamp": (NOW - timedelta(hours=i * 4)).isoformat(), "listingCount": 3, "minPrice": 500000}
        for i in range(9)
    ]
    quote = parse_depth(data, UID, NOW)
    assert quote.band == 0 and "持续少单" in quote.warning and "低置信" in quote.warning
    data["priceHistory"][3]["listingCount"] = 20
    assert "持续少单" not in parse_depth(data, UID, NOW).warning
    data["priceHistory"] = [data["priceHistory"][0]] * 20
    assert "持续少单" not in parse_depth(data, UID, NOW).warning


def test_requests_public_pve_item_only():
    calls = []

    def http(request):
        calls.append(request)
        return httpx.Response(200, json=_snapshot(now=datetime.now(UTC)))

    with httpx.Client(transport=httpx.MockTransport(http)) as client:
        for uid in ("a", UID + "/x", UID + "\n", "../" + UID):
            with pytest.raises(ValueError):
                fetch_depth(client, uid)
        assert fetch_depth(client, UID).band == 50_000
    assert len(calls) == 1
    assert str(calls[0].url) == f"https://api.tarkov-stammtisch.de/api/fleaprice/item/{UID}?game=pve"
    assert calls[0].method == "GET" and not calls[0].content
    assert "authorization" not in calls[0].headers


def test_no_reuse_of_old_best_quote_sparse_user_alert_or_no_trader(tmp_path):
    db = PriceDatabase(tmp_path / "market.db")
    now = datetime.now(UTC)
    stamp = now.isoformat()
    item = ItemRecord(UID, "样品", "样品", flea_avg24h=900_000, flea_last_low=500_000,
                      best_price=700_000, flea_price=12_345, trader_price_rub=321, last_offer_count=80,
                      width=1, height=1)
    second = replace(item, uid="b" * 24, trader_price_rub=0)
    blocked = replace(item, uid="c" * 24, tags=["noFlea"])
    db.save_sync_payload(SyncPayload([item, second, blocked], "test", 150, 160, stamp))
    assert db.get(UID).best_price == 321
    band = parse_depth(_snapshot(now=now - timedelta(minutes=1)), UID, now)
    assert db.save_market_quotes([band, replace(band, uid=blocked.uid)]) == 1
    assert db.get(UID).best_price == 50_000 and db.get(blocked.uid).best_price == 321
    assert db.candidates_by_dims(1, 1)[0] is db.get(db.candidates_by_dims(1, 1)[0].uid)
    quotes = [MarketQuote(uid, 2, 0, "thin", stamp, stamp) for uid in (UID, second.uid)]
    assert db.save_market_quotes(quotes) == 2
    assert db.save_market_quotes([band]) == 0
    db.reload()
    cfg = DisplayConfig(min_display_price=500_000)
    for uid, amt, source in [(UID, 321, PriceSource.TRADER), (second.uid, 0, PriceSource.NONE)]:
        fresh = db.get(uid)
        assert (fresh.flea_price, fresh.best_price, fresh.best_source) == (0, amt, source)
        assert item_tier(fresh, cfg) == ValueTier.WATCH and market_attention(fresh) == "少单"
        assert compute_price_breakdown(fresh).flea_gross == 0
        tag = build_overlay_tag(RecognitionResult(GridCellBox(0, 0, 60, 60, 1, 1), fresh, 1, False, "icon"), cfg)
        assert tag and tag.attention == "少单" and tag.price == amt and tag.tier == ValueTier.WATCH
        assert tag.price_text == ("待核" if not amt else "321")


@pytest.mark.parametrize("outcome", ["success", "older", "429", "broken", "offline", "disable"])
def test_feed_deduplication_cooldown_and_retry(monkeypatch, tmp_path, outcome):
    db = PriceDatabase(tmp_path / "queue.db")
    now = datetime.now(UTC)
    stamp = now.isoformat()
    item = ItemRecord(UID, "样品", "样品", trader_price_rub=400)
    other = replace(item, uid="a" * 24)
    blocked = replace(item, uid="b" * 24, tags=["noFlea"])
    db.save_sync_payload(SyncPayload([item, other, blocked], "test", 150, 160, stamp))
    old = (now - timedelta(hours=1)).isoformat()
    db.save_market_quotes([MarketQuote(UID, 80, 45_000, "band", old, old)])
    calls, results = [], []
    clock = [1000.0]
    # 将后台循环放在调用线程并推进虚拟时钟。排队、重试和入库均走生产路径。
    thread = Mock()
    monkeypatch.setattr(market_feed, "threading", SimpleNamespace(
        Lock=market_feed.threading.Lock, Event=market_feed.threading.Event, Thread=thread,
    ))
    monkeypatch.setattr(market_feed, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    feed = MarketFeed(db, lambda uid, note: results.append((uid, note)), enabled=False)

    def wait(delay):
        clock[0] += delay
        return False

    monkeypatch.setattr(feed._stop, "wait", wait)

    def send(_client, request, **kwargs):
        uid = request.url.path.split("/")[-1]
        calls.append((uid, clock[0]))
        if uid == UID:
            if outcome == "429":
                return httpx.Response(429, headers={"Retry-After": "300"}, request=request)
            if outcome == "offline":
                raise httpx.ConnectError("offline", request=request)
            if outcome == "broken":
                return httpx.Response(200, json={}, request=request)
            if outcome == "disable":
                feed.configure(False)
        ts = now - timedelta(hours=2) if uid == UID and outcome == "older" else now
        return httpx.Response(200, json=_snapshot(now=ts, uid=uid), request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    feed.request([UID])
    assert not thread.called
    feed.configure(True)
    feed.request([other.uid, other.uid, blocked.uid, "invalid", "c" * 24])
    feed.request([UID, UID], priority=True)
    assert thread.call_count == 1
    thread.call_args.kwargs["target"]()
    if outcome == "disable":
        assert calls == [(UID, 1000.0)] and not results and db.get(UID).best_price == 45_000
        return
    assert [uid for uid, _ in calls] == [UID, other.uid]
    expected = {"offline": 30, "429": 300}.get(outcome, 0.75)
    assert calls[1][1] - calls[0][1] >= expected
    assert results[0][0] == UID and bool(results[0][1]) == (outcome != "success")
    assert db.get(UID).best_price == (50_000 if outcome == "success" else 45_000)
    assert db.get(other.uid).best_price == 50_000
    if outcome == "older":
        assert db.get(UID).market_checked_at == old
    if outcome != "429":  # 429 等待 300 秒后已到重试时间
        feed.request([UID, other.uid])
        assert thread.call_count == 1
    if outcome == "older":
        clock[0] += 1801
        feed.request([UID])
        assert thread.call_count == 2
    starts = thread.call_count
    feed.stop()
    feed.request([UID])
    assert thread.call_count == starts

 
@pytest.mark.parametrize("amount", [0, 500])
@pytest.mark.parametrize("purpose", ["quest", "hideout"])
def test_required_grid_item_stays_visible_below_minimum(purpose, amount):
    cfg = DisplayConfig(min_display_price=1000)
    item = ItemRecord(UID, "样品", "样品", tags=["noFlea"], best_price=amount,
                      best_source=PriceSource.TRADER if amount else PriceSource.NONE)
    result = RecognitionResult(GridCellBox(0, 0, 60, 60, 1, 1), item, 1, False, "icon")
    assert build_overlay_tag(result, cfg) is None
    setattr(item, purpose + "_total_count", 1)
    setattr(item, purpose + "_fir_count", 1)
    tag = build_overlay_tag(result, cfg)
    assert tag and getattr(tag, "need_" + purpose)
    entry = build_scan_history_entry([tag], [], elapsed_ms=10)
    assert entry and entry.total_price == amount and entry.item_count == bool(amount)
    assert getattr(entry.items[0], "need_" + purpose)
    setattr(cfg, "show_" + purpose + "_badge", False)
    assert build_overlay_tag(result, cfg) is None


@pytest.mark.parametrize("deduct,base,price,badge", [
    (False, 10_000, 10_000, "市"), (True, 10_000, 9_000, "净"), (True, 0, 10_000, "市"),
])
def test_consistent_channel_on_scan_history_and_copy(tmp_path, deduct, base, price, badge):
    db = PriceDatabase(tmp_path / "db", flea_deduct_fee=deduct)
    now = datetime.now(UTC).isoformat()
    item = ItemRecord(UID, "样品", "样品", base_price=base, trader_price_rub=3500)
    db.save_sync_payload(SyncPayload([item], "test", 150, 160, now))
    db.save_market_quotes([MarketQuote(UID, 24, 10_000, "band", now, now)])
    record = db.get(UID)
    tag = build_overlay_tag(
        RecognitionResult(GridCellBox(0, 0, 60, 60, 1, 1), record, 1, False, "icon"),
        DisplayConfig(),
    )
    assert tag and (tag.badge_text, tag.price) == (badge, price)
    entry = build_scan_history_entry([tag], [], elapsed_ms=20)
    assert entry.total_price == compute_price_breakdown(record).best_net_price == price
    assert f"[{badge}]" in format_scan_history_clipboard(entry)


@pytest.mark.parametrize("count", [0, 2, 19])
def test_newer_sparse_count_blocks_old_depth_and_recovers_only_from_new_distribution(tmp_path, count):
    now = datetime.now(UTC)
    db = PriceDatabase(tmp_path / "count.db")
    original = ItemRecord(UID, "样品", "样品", trader_price_rub=180, last_offer_count=80,
                          updated_at=(now - timedelta(hours=3)).isoformat())
    db.save_sync_payload(SyncPayload([original], "old", 150, 160, now.isoformat()))
    old_band = parse_depth(_snapshot(now=now - timedelta(hours=2)), UID, now)
    assert db.save_market_quotes([old_band]) == 1
    first = db.get(UID)
    assert first.best_price == 50_000 and first.best_source == PriceSource.FLEA
    current = replace(original, last_offer_count=count, updated_at=(now - timedelta(minutes=5)).isoformat())
    db.save_sync_payload(SyncPayload([current], "new", 150, 160, now.isoformat()))

    def check_protected():
        item = db.get(UID)
        assert (item.last_offer_count, item.flea_price, item.best_price, item.best_source) == (
            count, 0, 180, PriceSource.TRADER,
        )
        assert item.market_state == ("thin" if count else "empty")
        assert "不一致" in item.market_warning
        assert item_tier(item, DisplayConfig()) == ValueTier.WATCH
        assert not item.market_as_of
        assert first.best_price == 50_000  # 上一帧记录不可变

    check_protected()
    # 晚到的请求时间较新，源快照仍比少单记录早，重载或增量发布均不得恢复市价。
    delayed = parse_depth(_snapshot(now=now - timedelta(hours=1)), UID, now)
    assert db.save_market_quotes([delayed]) == 1
    check_protected()
    db.reload()
    check_protected()
    fresh = parse_depth(_snapshot(now=now), UID, now)
    assert db.save_market_quotes([fresh]) == 1
    for _ in range(2):
        item = db.get(UID)
        assert (item.best_price, item.last_offer_count, item.market_state) == (50_000, 80, "band")
        assert "不一致" not in item.market_warning
        db.reload()


@pytest.mark.parametrize("count,expected", [(0, "empty"), (1, "thin"), (19, "thin"), (20, "pending"), (-1, "pending")])
def test_catalog_count_without_distribution_never_supplies_a_price(tmp_path, count, expected):
    now = datetime.now(UTC)
    db = PriceDatabase(tmp_path / "catalog.db")
    item = ItemRecord(UID, "样品", "样品", trader_price_rub=42, last_offer_count=count,
                      updated_at=(now - timedelta(hours=2)).isoformat(), flea_price=500_000)
    db.save_sync_payload(SyncPayload([item], "test", 150, 160, now.isoformat()))
    saved = db.get(UID)
    assert (saved.market_state, saved.best_price, saved.flea_price) == (expected, 42, 0)
    assert not saved.market_as_of and not saved.market_checked_at
    if expected != "pending":
        assert "旧快照" in saved.market_warning and item_tier(saved, DisplayConfig()) == ValueTier.WATCH


@pytest.mark.parametrize("source", ["band", "no_trader", "thin", "catalog", "empty", "conflict", "zero_conflict"])
def test_live_market_age_matches_reload_at_both_boundaries(tmp_path, monkeypatch, source):
    from tkf_price.data import price_db

    class Clock(datetime):
        current = NOW

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    monkeypatch.setattr(price_db, "datetime", Clock)
    db = PriceDatabase(tmp_path / "age.db", flea_deduct_fee=True)
    trader = 0 if source == "no_trader" else 430
    count = 0 if source in ("empty", "zero_conflict") else 2 if source in ("thin", "catalog", "conflict") else 80
    item = ItemRecord(UID, "资料", "资料", updated_at=NOW.isoformat(), width=1, height=1,
                      last_offer_count=count, trader_price_rub=trader, base_price=50_000)
    other = replace(item, uid="e" * 24, tags=["noFlea"])
    db.save_sync_payload(SyncPayload([item, other], "test", 150, 160, NOW.isoformat()))
    if source in ("conflict", "zero_conflict"):
        db.save_market_quotes([parse_depth(_snapshot(80, NOW - timedelta(hours=2)), UID, NOW)])
    elif source != "catalog":
        db.save_market_quotes([parse_depth(_snapshot(count), UID, NOW)])
    original = db.get(UID)
    assert "旧快照" not in original.market_warning
    if count >= 20:
        assert original.flea_price == 50_000 and original.fee_deducted
    for seconds, changed in ((3599, 0), (3600, 1), (86399, 0), (86400, 1), (86500, 0)):
        Clock.current = NOW + timedelta(seconds=seconds)
        assert db.refresh_market_age() == changed
        aged = db.get(UID)
        assert aged.last_offer_count == count
        if source in ("conflict", "zero_conflict"):
            assert not aged.market_as_of and "不一致" in aged.market_warning
        assert ("旧快照" in aged.market_warning) == (seconds >= 3600)
        assert (aged.market_state == "expired") == (seconds >= 86400)
        assert db.get(other.uid).market_state == "unavailable"
        assert any(it is aged for it in db.candidates_by_dims(1, 1))
        if seconds >= 86400:
            assert (aged.best_price, aged.flea_price, aged.fee_deducted) == (trader, 0, False)
            assert aged.best_source == (PriceSource.TRADER if trader else PriceSource.NONE)
            assert "过期" in market_attention(aged) and item_tier(aged, DisplayConfig()) == ValueTier.WATCH
        else:
            assert aged.best_price == original.best_price
        assert "旧快照" not in original.market_warning
    db.reload()
    assert db.get(UID) == aged
    if source in ("conflict", "zero_conflict"):
        assert market_attention(db.get(UID)) == "少单过期"
    fresh = parse_depth(_snapshot(80, Clock.current), UID, Clock.current)
    db.save_market_quotes([fresh])
    assert db.get(UID).flea_price == 50_000 and not db.get(UID).market_warning
