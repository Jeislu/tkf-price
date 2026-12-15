"""PvE 入口、兼容旧配置、离线数据源及界面更新。"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import yaml

from tkf_price.cli import preview, sync
from tkf_price.config import AppConfig, load_config, save_config
from tkf_price.data.market_depth import MarketQuote
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import SyncPayload, TarkovApiClient
from tkf_price.models import ItemRecord


def test_obsolete_mode_ignored_on_load_and_save(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "game:\n  mode: legacy\n  resolution: 1920x1080\n"
        "display:\n  wishlist_items: [胶带]\nmaps:\n  screenshot_hotkey: F10\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert not hasattr(cfg.game, "mode")
    save_config(cfg, path)
    assert "mode" not in yaml.safe_load(path.read_text(encoding="utf-8"))["game"]
    restored = load_config(path)
    assert restored.game.resolution == "1920x1080"
    assert restored.maps.screenshot_hotkey == "F10" and restored.maps.auto_screenshot_interval == 5
    assert restored.display.wishlist_items == ["胶带"]


def test_market_and_requirement_requests_use_pve(monkeypatch: pytest.MonkeyPatch) -> None:
    paths = []
    responses = {
        "/pve/items": {"items": {"a": {"id": "a", "name": "sample", "shortName": "short"}}},
        "/pve/items_zh": {"sample": "演示物品", "short": "演示"},
        "/pve/items_en": {"sample": "Fixture", "short": "fixture"},
        "/pve/tasks": {"tasks": {"t": {"objectives": [{"type": "giveItem", "items": ["a"], "count": 2}]}}},
        "/pve/hideout": {"h": {"levels": [{"itemRequirements": [{"item": "a", "count": 3}]}]}},
    }

    def send(_client, request, **kwargs):
        assert request.method == "GET" and request.url.host == "json.tarkov.dev"
        paths.append(request.url.path)
        return httpx.Response(200, json={"data": responses[request.url.path]}, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    api = TarkovApiClient(AppConfig().data)
    result = api.fetch_items()
    assert sorted(paths) == sorted(responses)
    assert result.items[0].name == "演示物品" and result.items[0].en_name == "Fixture"
    assert result.requirements_synced and result.item_requirements == {"a": (0, 2, 0, 3)}
    paths.clear()
    assert api.fetch_item_requirements() == (result.item_requirements, True)
    assert sorted(paths) == ["/pve/hideout", "/pve/tasks"]


def test_graphql_fallback_still_requests_pve(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []

    def send(_client, request, **kwargs):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(404, request=request)
        body = {"data": {"items": [{"id": "a", "name": "样品", "shortName": "样品"}]}}
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    result = TarkovApiClient(AppConfig().data).fetch_items()
    assert [r.method for r in requests] == ["GET", "POST"]
    assert requests[0].url.path == "/pve/items"
    body = json.loads(requests[1].content)
    assert body["variables"]["gameMode"] == "pve" and "gameMode: $gameMode" in body["query"]
    assert result.source_endpoint == "graphql" and [r.uid for r in result.items] == ["a"]


@pytest.mark.parametrize("parser,args", [(sync.build_parser, []), (preview.build_parser, ["--image", "sample.png"])])
def test_legacy_cli_allows_only_pve(parser, args) -> None:
    p = parser()
    assert not re.search(r"--mode\b", p.format_help())
    p.parse_args(args)
    p.parse_args([*args, "--mode", "pve"])
    for bad in ("legacy", "both"):
        with pytest.raises(SystemExit) as exc:
            p.parse_args([*args, "--mode", bad])
        assert exc.value.code == 2


def test_sync_price_only_and_full_share_one_pve_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    cfg_path = save_config(cfg, tmp_path / "config.yaml")
    args = ["--config", str(cfg_path)]
    fetch = Mock(return_value=SyncPayload(
        items=[ItemRecord("a", "样品", "样品", en_short_name="sample")],
        source_endpoint="json_cdn:pve", usd_to_rub=150, eur_to_rub=160,
        synced_at="2025-01-01T00:00:00+00:00", etag="current",
        weapon_legal_mods={"a": (["b"], [])}, ammo_box_unpacked=True,
        item_requirements={"a": (1, 2, 0, 0)}, requirements_synced=True,
    ))
    monkeypatch.setattr(TarkovApiClient, "fetch_items", fetch)
    builder = Mock()
    builder.return_value.download_missing_icons = AsyncMock(return_value=(1, 0))
    builder.return_value.build_index.return_value = (SimpleNamespace(total_indexed=1, buckets={}), {"a": (2, 1)})
    monkeypatch.setattr(sync, "IconIndexBuilder", builder)
    for name in ("ensure_rtmdet_grid_model", "ensure_rapidocr_models", "ensure_dinov2_model"):
        monkeypatch.setattr(sync, name, Mock(return_value=None))
    # 本例只验证全量与增量共用数据库，模型下载和文件校验都隔离。
    monkeypatch.setattr(sync, "missing_models", lambda _path: [])

    assert sync.main([*args, "--force", "--prices-only", "--mode", "pve"]) == 0
    fetch.assert_called_once_with(lang="zh", if_none_match=None)
    builder.assert_not_called()
    fetch.reset_mock()
    fetch.return_value = SyncPayload(
        [], "json_cdn:pve", 150, 160, datetime.now(UTC).isoformat(), not_modified=True
    )
    assert sync.main(args) == 0
    fetch.assert_called_once_with(lang="zh", if_none_match="current")
    assert [item.uid for item in builder.return_value.build_index.call_args.args[0]] == ["a"]
    db = PriceDatabase(tmp_path / "tarkov_prices.db")
    assert db.get("a").width == 2 and db.get("a").quest_total_count == 2
    fetch.reset_mock()
    assert sync.main([*args, "--prices-only"]) == 0
    fetch.assert_not_called()


def test_pve_widgets_and_pricing_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    from tkf_price.main import TarkovPriceApp
    from tkf_price.overlay.assistant_window import BattleAssistantWindow
    from tkf_price.overlay.settings_dialog import SettingsDialog
    from tkf_price.overlay.tray import TrayController

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.data.flea_deduct_fee = False  # 验证用户从旧毛价口径切到默认净价口径。
    db = PriceDatabase(tmp_path / "prices.db", flea_deduct_fee=False)
    db.save_sync_payload(SyncPayload(
        [ItemRecord("a", "样品", "样品", flea_avg24h=90_000, flea_last_low=60_000, base_price=90_000, trader_price_rub=1500)],
        "fixture", 150, 160, "2026-01-01T00:00:00Z",
    ))
    assert db.get("a").best_price == 1500
    now = datetime.now(UTC).isoformat()
    db.save_market_quotes([MarketQuote("a", 40, 90_000, "band", now, now)])
    monkeypatch.setattr(QSystemTrayIcon, "show", lambda self: None)
    tray = TrayController(Mock(), Mock(), Mock(), Mock(), on_switch_trigger_mode=Mock())
    assert "游戏模式" not in [a.text() for a in tray._menu.actions()]
    assert "识别模式" in [a.text() for a in tray._menu.actions()]
    dialog = SettingsDialog(cfg, tmp_path / "config.yaml")
    assert not hasattr(dialog, "_mode_combo")
    assistant = BattleAssistantWindow(cfg, db, icons_dir=tmp_path, state_file=tmp_path / "ui.json")
    try:
        assistant.show()
        assistant.refresh_data()
        assert assistant._current_item.best_price == 90_000
        runtime = SimpleNamespace(
            cfg=cfg, db=db, assistant_window=assistant, tray=tray,
            overlay=Mock(), pipeline=Mock(), capture=Mock(), worker=Mock(), map_viewer=Mock(),
            _update_tray_status=Mock(),
        )
        draft = dialog.build_config()
        draft.data.flea_deduct_fee = True
        draft.data.intel_center_level = 3
        draft.data.hideout_management_level = 50
        TarkovPriceApp._apply_config(runtime, draft, notify_body="")
        app.processEvents()
        assert db.hideout_management_level == 50
        assert assistant._current_item.best_price == db.get("a").best_price == 85_050
        assert assistant._search_results[0].best_price == 85_050
        assert "8.5万" in assistant._item_list.item(0).text()
    finally:
        assistant.hide()
        dialog.hide()
        tray.hide()

