"""战术点位数据解析和离线缓存。所有 HTTP 请求使用静态样本。"""

import json
import time

import httpx
import pytest

from tkf_price.overlay import tactical_maps as maps


@pytest.fixture
def source(monkeypatch):
    center = {"x": 20, "y": 3, "z": 30}
    bad = dict(center, x="nan")
    zone = {"name": "Zone", "chance": 1, "positions": [bad, dict(center, x=10), center, dict(center, x=28)]}
    boss = {"mob": "bossBully", "spawnChance": 0.4, "spawnLocations": [zone]}
    door = {"lockType": "door", "key": "k", "position": center, "needsPower": True}
    loot = {"position": center, "items": ["other", "57347ca924597744596b4e71", "59faff1d86f7746c51718c9c"]}
    md = {
        "normalizedName": "customs",
        "extracts": [{"name": "exit", "position": center}],
        "bosses": [
            boss, dict(boss, mob="bossKnight"), dict(boss, mob="assault"),
            dict(boss, mob="bossZero", spawnChance=0),
            dict(boss, mob="bossAbsent", spawnLocations=[
                dict(zone, name="off", chance=0), dict(zone, name="unknown", positions=[]),
            ]),
        ],
        "locks": [door, dict(door, key=None), dict(door, lockType="trunk"), dict(door, position=bad)],
        "lootLoose": [loot, dict(loot, items=["other"]), dict(loot, position={"x": 3})],
    }
    responses = {
        maps.TARKOV_DEV_PVE_MAPS_URL: {"maps": {"map1": md}},
        maps.TARKOV_DEV_PVE_MAPS_ZH_URL: {"Zone": "要塞", "bossBully": "Reshala", "bossKnight": "Knight"},
        maps.TARKOV_DEV_PVE_ITEMS_ZH_URL: {"k Name": "宿舍 203 钥匙", "k ShortName": "203"},
    }
    requests = []

    def get(self, url):
        requests.append(url)
        data = responses.get(url)
        return httpx.Response(200 if data is not None else 503, json={"data": data}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", get)
    return responses, requests


def test_upgrade_stale_cache_and_read_new_layers_offline(tmp_path, source):
    responses, requests = source
    path = tmp_path / "tactical_pois_zh.json"
    old = {"maps": {"customs": [{"kind": "pmc_extract", "name": "old", "x": 10, "z": 8}]}, "saved_at": time.time()}
    path.write_text(json.dumps(old))
    cached, fresh = maps.load_cached_tactical_pois(tmp_path)
    assert not fresh and cached["customs"][0].name == "old"
    result = maps.load_or_fetch_tactical_pois(tmp_path)
    pois = result["customs"]
    assert sorted(p.kind for p in pois) == ["boss", "key_door", "pmc_extract", "valuable"]
    by_kind = {p.kind: p for p in pois}
    boss = by_kind["boss"]
    assert boss.name == "Reshala / Knight" and "要塞" in boss.detail
    assert (boss.x, boss.y, boss.z) == (20, 3, 30)
    key = by_kind["key_door"]
    assert key.name == "203" and "宿舍 203 钥匙" in key.detail and "通电" in key.detail and key.needs_switch
    loot = by_kind["valuable"]
    assert "比特币" in loot.detail and "显卡" in loot.detail and "other" not in loot.detail
    assert by_kind["pmc_extract"].name == "exit"
    assert maps.load_cached_tactical_pois(tmp_path) == (result, True)
    requests.clear()
    assert maps.load_or_fetch_tactical_pois(tmp_path) == result and not requests
    intact = path.read_bytes()
    responses.clear()
    assert maps.load_or_fetch_tactical_pois(tmp_path, force_refresh=True) == result
    assert requests and path.read_bytes() == intact


def test_missing_key_labels_retry_and_do_not_erase_good_cache(tmp_path, source):
    responses, _ = source
    items = responses.pop(maps.TARKOV_DEV_PVE_ITEMS_ZH_URL)
    first = maps.load_or_fetch_tactical_pois(tmp_path)
    assert {p.kind for p in first["customs"]} == {"boss", "valuable", "pmc_extract", "key_door"}
    assert not maps.load_cached_tactical_pois(tmp_path)[1]
    responses[maps.TARKOV_DEV_PVE_ITEMS_ZH_URL] = items
    updated = maps.load_or_fetch_tactical_pois(tmp_path)
    assert any(p.name == "203" for p in updated["customs"])
    path = tmp_path / "tactical_pois_zh.json"
    raw = json.loads(path.read_text())
    raw["saved_at"] = time.time() - 8 * 86400
    path.write_text(json.dumps(raw))
    assert not maps.load_cached_tactical_pois(tmp_path)[1]
    responses[maps.TARKOV_DEV_PVE_MAPS_URL] = {"maps": {}}
    assert maps.load_or_fetch_tactical_pois(tmp_path) == updated
    assert maps.load_cached_tactical_pois(tmp_path) == (updated, False)
