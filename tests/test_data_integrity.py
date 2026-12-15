"""测试后端完整性和离线可用性。所有数据都来自临时目录与内存。"""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime

import httpx
import pytest
from PIL import Image

from tkf_price.cli import sync
from tkf_price.config import AppConfig, save_config
from tkf_price.data.icon_index import IconIndexBuilder
from tkf_price.data.market_depth import MarketQuote
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.readiness import cache_status, missing_models
from tkf_price.data.tarkov_api import SyncPayload, TarkovApiClient
from tkf_price.models import ItemRecord, PriceSource


def snapshot():
    item = ItemRecord("a", "样本", "样本", base_price=10_000, trader_price_rub=500, width=1, height=1)
    return SyncPayload(
        [item], "test", 150, 160, "2026-11-01T00:00:00Z", etag="good",
        item_requirements={"a": (2, 2, 0, 3)}, requirements_synced=True,
    )


@pytest.mark.parametrize("failure", ["task", "station", "both", "empty", "bad_task", "bad_req", "bad_count"])
@pytest.mark.parametrize("has_prior", [False, True])
def test_partial_requirements_never_replace_prior_complete_pair(tmp_path, failure, has_prior):
    db = PriceDatabase(tmp_path / "test.db")
    if has_prior:
        db.save_sync_payload(snapshot())
        assert db.has_item_requirements()
    task = {"type": "giveItem", "items": ["a"], "count": 11}
    req = {"item": "a", "count": 12}
    tasks = {"tasks": {"t": {"objectives": [task]}}}
    stations = {"s": {"levels": [{"itemRequirements": [req]}]}}
    if failure == "bad_task":
        tasks["tasks"]["t2"] = None
    if failure == "bad_req":
        stations["s"]["levels"][0]["itemRequirements"].append(None)
    if failure == "bad_count":
        tasks["tasks"]["t"]["objectives"].append({**task, "count": False})

    def serve(request):
        is_task = request.url.path == "/pve/tasks"
        if failure == "both" or failure == ("task" if is_task else "station"):
            return httpx.Response(404)
        return httpx.Response(200, json={"data": {} if failure == "empty" else tasks if is_task else stations})

    api = TarkovApiClient(AppConfig().data)
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        partial, complete = api._fetch_item_requirements(client)
        assert (partial, complete) == ({}, False)
        db.save_sync_payload(replace(snapshot(), item_requirements=partial, requirements_synced=complete))
        assert not db.has_item_requirements()
        expected = (2, 3) if has_prior else (0, 0)
        assert (db.get("a").quest_total_count, db.get("a").hideout_total_count) == expected
        db.save_sync_payload(replace(snapshot(), not_modified=True, items=[]))
        assert not db.has_item_requirements()
        assert (db.get("a").quest_total_count, db.get("a").hideout_total_count) == expected
        db.save_item_requirements({}, mark_complete=True)
        assert not db.has_item_requirements() and db.get("a").quest_fir_count == expected[0]
        db.save_sync_payload(replace(snapshot(), item_requirements={}, requirements_synced=True))
        assert not db.has_item_requirements() and db.get("a").hideout_total_count == expected[1]
        failure = ""
        tasks["tasks"] = {"t": {"objectives": [task]}}
        stations["s"]["levels"][0]["itemRequirements"] = [req]
        good, complete = api._fetch_item_requirements(client)
    assert complete and good == {"a": (0, 11, 0, 12)}
    db.save_item_requirements(good, mark_complete=complete)
    assert db.has_item_requirements()
    assert db.get("a").quest_total_count == 11 and db.get("a").hideout_total_count == 12


def test_bad_or_interrupted_catalog_cannot_advance_etag_or_drop_old_rows(tmp_path):
    path = tmp_path / "catalog.db"
    db = PriceDatabase(path)
    base = snapshot()
    next_time = "2026-11-02T00:00:00Z"
    check = replace(base, not_modified=True, synced_at=next_time, items=[], etag="ignored")
    with pytest.raises(ValueError, match="304"):
        db.save_sync_payload(check)
    item = base.items[0]
    base.items += [replace(item, uid=str(i)) for i in range(100)]
    db.save_sync_payload(base)
    for broken in ([], [item], [item, item], [replace(item, name="  ")], [replace(item, uid="")]):
        with pytest.raises(ValueError):
            db.save_sync_payload(replace(base, items=broken, etag="bad", synced_at=next_time))
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TRIGGER interrupt BEFORE INSERT ON items WHEN NEW.uid='42'
                      BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
        db.save_sync_payload(replace(
            base, items=[replace(i, trader_price_rub=1) for i in base.items], etag="broken", synced_at=next_time,
        ))
    db.reload()
    assert db.item_count == 101 and db.get("a").best_price == 500
    assert db.last_etag() == "good" and db.last_synced_at() == base.synced_at
    assert db.save_sync_payload(check) == 101
    assert db.get_meta("last_changed_at:pve") == base.synced_at
    assert db.last_etag() == "good" and db.last_synced_at() == next_time


@pytest.mark.parametrize("fee_first", [False, True])
def test_pricing_switch_during_publication_cannot_revive_an_older_policy(tmp_path, monkeypatch, fee_first):
    # 从明确关闭扣费切换至开启，验证并发发布无法覆盖新口径。
    db = PriceDatabase(tmp_path / "db", flea_deduct_fee=False)
    db.save_sync_payload(snapshot())
    stamp = datetime.now(UTC).isoformat()
    db.save_market_quotes([MarketQuote("a", 20, 10_000, "band", stamp, stamp)])
    assert db.get("a").best_price == 10_000
    original_publish = db._publish
    paused, attempted, release = threading.Event(), threading.Event(), threading.Event()

    def gate(snap):
        if not paused.is_set():
            paused.set()
            assert release.wait(5)
        original_publish(snap)

    monkeypatch.setattr(db, "_publish", gate)

    def change():
        db.configure_pricing(flea_deduct_fee=True)

    first, second = (change, db.reload) if fee_first else (db.reload, change)

    def overlap():
        attempted.set()
        second()

    with ThreadPoolExecutor(max_workers=2) as workers:
        old = workers.submit(first)
        try:
            assert paused.wait(5)
            new = workers.submit(overlap)
            assert attempted.wait(5)
            assert not new.done()
        finally:
            release.set()
        old.result(timeout=5)
        new.result(timeout=5)
    assert db.flea_deduct_fee and db.get("a").fee_deducted
    assert (db.get("a").best_price, db.get("a").best_source) == (9_000, PriceSource.FLEA)
    assert db.match_short_name("样本")[0][0].best_price == 9_000
    assert db.configure_pricing(flea_deduct_fee=False)
    assert db.get("a").best_price == 10_000


def test_read_only_health_check_chinese_path_pve_index_and_text_fallback(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("本地状态检查不得请求外部服务")

    monkeypatch.setattr(httpx.Client, "send", offline)
    monkeypatch.setattr(httpx.AsyncClient, "send", offline)
    cfg = AppConfig()
    data = tmp_path / "资料 #1"
    cfg.data.data_dir = str(data)
    cfg.display.wishlist_items = ["胶带"]
    path = tmp_path / "config.yaml"
    save_config(cfg, path)
    before = path.read_bytes()
    args = ["--config", str(path), "--check-cache"]
    assert sync.main(args) == 3
    assert not data.exists() and len(missing_models(data)) >= 3
    db = PriceDatabase(data / "tarkov_prices.db")
    db.save_sync_payload(snapshot())
    with sqlite3.connect(data / "tarkov_prices.db") as conn:
        conn.execute("UPDATE items SET mode='legacy'")
    assert sync.main(args) == 3
    db.save_sync_payload(snapshot())
    index = data / "icon_index.npz"
    index.write_bytes(b"broken")
    assert cache_status(data) == (1, 0) and sync.main(args) == 2
    assert db.match_short_name("样本")[0][0].best_price == 500
    icons = data / "icons"
    builder = IconIndexBuilder(icons, index)
    for uid in ("unrelated", "a"):
        Image.new("RGBA", (64, 64), "#318861").save(icons / f"{uid}.webp", lossless=True)
        builder.build_index([replace(snapshot().items[0], uid=uid)])
        assert sync.main(args) == (0 if uid == "a" else 2)
    assert cache_status(data) == (1, 1)
    assert path.read_bytes() == before

 
def test_icon_repair_reports_missing_and_retains_last_nonempty_index(tmp_path, monkeypatch):
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    path = save_config(cfg, tmp_path / "config.yaml")
    db = PriceDatabase(tmp_path / "tarkov_prices.db")
    data = snapshot()
    data.items.append(replace(data.items[0], uid="b", name="样品2", icon_url="https://example.test/two"))
    db.save_sync_payload(data)
    icons = tmp_path / "icons"
    icons.mkdir()
    Image.new("RGBA", (64, 64), "#318861").save(icons / "a.webp")
    (icons / "b.webp").write_bytes(b"corrupt" * 50)
    requests = []

    async def offline(client, request, **kwargs):
        requests.append(str(request.url))
        return httpx.Response(404, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", offline)
    args = ["--config", str(path), "--icons-only"]
    assert sync.main(args) == 4
    assert requests == ["https://example.test/two"]
    index = tmp_path / "icon_index.npz"
    prior = index.read_bytes()
    (icons / "a.webp").unlink()
    assert sync.main(args) == 2
    assert index.read_bytes() == prior and cache_status(tmp_path) == (2, 1)
    for uid in ["a", "b"]:
        Image.new("RGBA", (64, 64), "#318861").save(icons / f"{uid}.webp")
    assert sync.main(args) == 0 and cache_status(tmp_path) == (2, 2)


@pytest.mark.parametrize("missing_icon,missing_core", [(False, False), (False, True), (True, False), (True, True)])
def test_full_sync_distinguishes_partial_index_or_model_from_success(
    tmp_path, monkeypatch, caplog, missing_icon, missing_core,
):
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    path = save_config(cfg, tmp_path / "config.yaml")
    data = snapshot()
    data.items.append(replace(data.items[0], uid="b", name="样品2"))
    icons = tmp_path / "icons"
    icons.mkdir()
    for uid in (["a"] if missing_icon else ["a", "b"]):
        Image.new("RGBA", (64, 64), "#318861").save(icons / f"{uid}.webp")

    def offline(*args, **kwargs):
        pytest.fail("资源检查不得触发真实下载")

    monkeypatch.setattr(httpx.Client, "send", offline)
    monkeypatch.setattr(httpx.AsyncClient, "send", offline)
    monkeypatch.setattr(TarkovApiClient, "fetch_items", lambda *a, **k: data)
    for name in ("ensure_rtmdet_grid_model", "ensure_rapidocr_models"):
        monkeypatch.setattr(sync, name, lambda *a, **k: None)
    if not missing_core:
        monkeypatch.setattr(sync, "missing_models", lambda _path: [])
    caplog.set_level("INFO")
    actual = sync.main(["--config", str(path), "--force", "--no-deep"])
    assert actual == (4 if missing_core or missing_icon else 0)
    assert ("基础同步完成" in caplog.text) == (not missing_core and not missing_icon)
    assert ("图标部分完成" in caplog.text) == missing_icon
    assert ("核心识别模型缺失" in caplog.text) == missing_core
    assert cache_status(tmp_path) == (2, 1 if missing_icon else 2)


def test_status_distinguishes_local_check_from_update_and_filters_irrelevant_icons(tmp_path):
    from types import SimpleNamespace

    from tkf_price.main import TarkovPriceApp

    db = PriceDatabase(tmp_path / "tarkov_prices.db")
    stored = snapshot()
    stored.items.append(replace(stored.items[0], uid="b", name="样品2"))
    db.save_sync_payload(stored)
    checked = "2026-11-02T04:30:00+00:00"
    db.save_sync_payload(replace(stored, items=[], not_modified=True, synced_at=checked))
    runtime = SimpleNamespace(
        db=db, icon_index=SimpleNamespace(buckets={1: SimpleNamespace(uids=["a", "a", "other"])}),
        _data_dir=tmp_path, _source_note="已检查 · 无变化", _repair_note="", cfg=AppConfig(),
    )
    summary = TarkovPriceApp._health_status(runtime)
    assert "物品 2" in summary and "图标 1" in summary and "尚缺 1" in summary
    assert "无变化" in summary and "本机时间" in summary
    original = datetime.fromisoformat(stored.synced_at).astimezone().strftime("%m-%d %H:%M")
    later = datetime.fromisoformat(checked).astimezone().strftime("%m-%d %H:%M")
    assert f"上次更新 {original}" in summary and f"检查 {later}" in summary
    assert "T04:30" not in summary and "3 项缺失" in summary
