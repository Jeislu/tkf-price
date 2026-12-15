"""SQLite 物价库持久化、旧分区兼容与中文模糊匹配测试。"""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from tkf_price.data.market_depth import MarketQuote
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import ItemRecord, PriceSource


def _sample_items(price_mult: int = 1) -> list[ItemRecord]:
    return [
        ItemRecord(
            uid="gpu",
            name="显卡",
            short_name="显卡",
            slots=2,
            width=2,
            height=1,
            flea_price=420_000 * price_mult,
            trader_price_rub=420_000 * price_mult,
            best_price=420_000 * price_mult,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="key314",
            name="宿舍314神秘房间钥匙",
            short_name="314神秘",
            slots=1,
            width=1,
            height=1,
            flea_price=2_800_000 * price_mult,
            trader_price_rub=19_000,
            best_price=2_800_000 * price_mult,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="key118",
            name="宿舍118房间钥匙",
            short_name="118钥匙",
            slots=1,
            width=1,
            height=1,
            flea_price=55_000 * price_mult,
            trader_price_rub=2_733,
            best_price=55_000 * price_mult,
            best_source=PriceSource.FLEA,
        ),
    ]


def test_db_pve_refresh_preserves_other_partitions(tmp_path: Path) -> None:
    db_path = tmp_path / "prices.db"
    db = PriceDatabase(db_path)
    db.save_sync_payload(
        SyncPayload(
            items=_sample_items(1),
            source_endpoint="fixture",
            usd_to_rub=122.0,
            eur_to_rub=132.0,
            synced_at="2026-12-01T00:00:00Z",
            etag="old",
            item_requirements={"gpu": (1, 4, 0, 0)},
            requirements_synced=True,
        )
    )
    # 模拟仅有旧分区的数据库。同一 UID 的旧价格与需求不能填补空的 PvE 库。
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE items SET mode = 'legacy'")
        conn.execute("UPDATE item_requirements SET mode = 'legacy'")
        conn.execute("UPDATE meta SET key = replace(key, ':pve', ':legacy')")
    db = PriceDatabase(db_path)
    assert db.item_count == 0 and db.get("gpu") is None
    assert db.last_etag() is None and not db.has_item_requirements()

    db.save_sync_payload(
        SyncPayload(
            items=_sample_items(2),
            source_endpoint="json_cdn:pve",
            usd_to_rub=122.0,
            eur_to_rub=132.0,
            synced_at="2026-12-01T00:10:00Z",
            etag="current",
        )
    )
    db.save_item_requirements({"gpu": (1, 2, 0, 0)})
    db.update_dimensions({"gpu": (3, 1)})
    current = PriceDatabase(db_path)
    assert current.item_count == 3
    assert current.get("gpu").best_price == 840_000
    assert current.get("gpu").width == 3 and current.get("gpu").quest_total_count == 2
    assert current.last_etag() == "current" and current.has_item_requirements()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute(
            "SELECT best_price, width FROM items WHERE uid = 'gpu' AND mode = 'legacy'"
        ).fetchone() == (420_000, 2)
        assert conn.execute(
            "SELECT quest_total_count FROM item_requirements WHERE uid = 'gpu' AND mode = 'legacy'"
        ).fetchone() == (4,)
        assert conn.execute("SELECT value FROM meta WHERE key = 'etag:legacy'").fetchone() == ("old",)


def test_db_chinese_fuzzy_matching(tmp_path: Path) -> None:
    db = PriceDatabase(tmp_path / "prices.db")
    db.save_sync_payload(
        SyncPayload(
            items=_sample_items(1),
            source_endpoint="rest_v1",
            usd_to_rub=122.0,
            eur_to_rub=132.0,
            synced_at="2026-12-01T00:00:00Z",
        ),
    )

    # Tooltip OCR 轻微识别误差也能精确命中完整中文名
    full = db.match_full_name("宿舍314神秘房问钥匙")
    assert full and full[0][0].uid == "key314"
    assert full[0][1] >= 80.0

    # 视觉孪生钥匙通过右上角简称精准消歧
    short = db.match_short_name("314神", candidate_uids=["key314", "key118"])
    assert short and short[0][0].uid == "key314"


def test_db_etag_and_cache_freshness(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    db = PriceDatabase(tmp_path / "prices.db")
    assert db.is_cache_fresh(30) is False

    now_iso = datetime.now(UTC).isoformat()
    db.save_sync_payload(
        SyncPayload(
            items=_sample_items(1),
            source_endpoint="json_cdn:pve",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at=now_iso,
            etag='W/"abc123"',
        ),
    )
    assert db.last_etag() == 'W/"abc123"'
    assert db.is_cache_fresh(30) is True

    # 304 Not Modified 不应清空已有物品与 ETag
    count = db.save_sync_payload(
        SyncPayload(
            items=[],
            source_endpoint="json_cdn:pve",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at=now_iso,
            etag='W/"abc123"',
            not_modified=True,
        ),
    )
    assert count == 3
    assert db.item_count == 3
    assert db.last_etag() == 'W/"abc123"'


def test_db_single_char_short_name_no_poison(tmp_path: Path) -> None:
    db = PriceDatabase(tmp_path / "prices.db")
    items = [
        ItemRecord(uid="pm_p", name="9x18毫米 PM P", short_name="P", width=1, height=1, best_price=5, best_source=PriceSource.TRADER),
        ItemRecord(uid="ammo_t", name="5.45x39毫米 T", short_name="T", width=1, height=1, best_price=40, best_source=PriceSource.TRADER),
        ItemRecord(uid="ammo_ap", name=".300 Blackout AP", short_name="AP", width=1, height=1, best_price=391, best_source=PriceSource.TRADER),
    ]
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-01"),
    )
    # 任意含 'p'/'t' 字母的无关长词绝不能因 WRatio 子串加分命中单字简称 "P"/"T"
    for bad_query in ("Humpback", "Compass", "CPUI", "6IFAP", "9 BZT gzh", "Tetriz"):
        hits = db.match_short_name(bad_query, min_score=60.0)
        assert not any(it.uid in {"pm_p", "ammo_t"} for it, _ in hits), f"{bad_query} poisoned: {hits}"

    # 精确查询单字 "P" / "T" 仍能命中
    exact_p = db.match_short_name("P", min_score=90.0)
    assert exact_p and exact_p[0][0].uid == "pm_p"


def test_db_short_query_no_wratio_substring_poison_and_canonical_tiebreak(tmp_path: Path) -> None:
    db = PriceDatabase(tmp_path / "prices.db")
    items = [
        ItemRecord(uid="stm", name="联盟-TM AR-15 缓冲管", short_name="STM缓冲管", width=1, height=1, best_price=777_776, best_source=PriceSource.FLEA),
        ItemRecord(uid="bt_ammo", name="5.45x39毫米 BT", short_name="BT", width=1, height=1, best_price=243, best_source=PriceSource.TRADER),
        ItemRecord(uid="sealed1", name="已密封的武器箱", short_name="武器箱", width=5, height=2, tags=["noFlea"], best_price=0, best_source=PriceSource.NONE),
        ItemRecord(uid="sealed2", name="已密封的武器箱", short_name="武器箱", width=5, height=2, tags=["noFlea"], best_price=0, best_source=PriceSource.NONE),
        ItemRecord(uid="real_wcase", name="武器箱", short_name="武器箱", width=5, height=2, tags=["container"], best_price=3_001_536, best_source=PriceSource.FLEA),
    ]
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-01"),
    )
    # 3~4 字符简称不得因 WRatio 子串匹配命中高价伪项（CST -> STM缓冲管 77.8万）
    cst_hits = db.match_short_name("CST", candidate_uids=["stm"], min_score=60.0)
    assert cst_hits == []
    lbt_hits = db.match_short_name("LBT-1961A", min_score=60.0)
    assert not any(it.uid == "bt_ammo" for it, _ in lbt_hits)

    # 同简称冲突（武器箱 vs 0₽ 已密封武器箱）：标准可交易 300万 武器箱必须排第一
    wc_hits = db.match_short_name("武器箱", candidate_uids=["sealed1", "sealed2", "real_wcase"], limit=1)
    assert wc_hits and wc_hits[0][0].uid == "real_wcase"


def test_db_304_reloads_external_sync_updates(tmp_path: Path) -> None:
    """回归测试 P1-3：外部 tkf-sync.exe 写入新物价后，运行中的实例收到 HTTP 304 仍须从磁盘热重载新价格。"""
    db_path = tmp_path / "prices.db"
    live_db = PriceDatabase(db_path)
    live_db.save_sync_payload(
        SyncPayload(
            items=_sample_items(1),
            source_endpoint="json_cdn:pve",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-01T00:00:00Z",
            etag='W/"v1"',
        ),
    )
    assert live_db.get("gpu").best_price == 420_000

    # 模拟独立进程 tkf-sync.exe 写入更新后的价格与新 ETag
    ext_db = PriceDatabase(db_path)
    ext_db.save_sync_payload(
        SyncPayload(
            items=_sample_items(2),
            source_endpoint="json_cdn:pve",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-01T01:00:00Z",
            etag='W/"v2"',
        ),
    )

    # 运行中实例读到新 ETag 后远端返回 304 -> 必须 reload 让内存立刻拿到 840,000
    live_db.save_sync_payload(
        SyncPayload(
            items=[],
            source_endpoint="json_cdn:pve",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-01T01:05:00Z",
            etag='W/"v2"',
            not_modified=True,
        ),
    )
    assert live_db.get("gpu").best_price == 840_000


def test_db_bilingual_en_and_right_truncation_prefix(tmp_path: Path) -> None:
    """回归测试 方案 B：中英双语简称索引与塔科夫格子右边缘截断前缀匹配。"""
    db = PriceDatabase(tmp_path / "bilingual.db")
    items = [
        ItemRecord(
            uid="compass",
            name="指南针",
            short_name="指南针",
            en_name="EYE MK.2 professional hand-held compass",
            en_short_name="Compass",
            width=1,
            height=1,
            best_price=36_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="m_hose",
            name="军用波纹软管",
            short_name="军用波纹软管",
            en_name="Military corrugated tube",
            en_short_name="MTube",
            width=1,
            height=1,
            best_price=40_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="max_energy",
            name="MaxEnergy 能量饮料",
            short_name="MaxEnergy",
            en_name="Can of Max Energy energy drink",
            en_short_name="MaxEnergy",
            width=1,
            height=1,
            best_price=38_000,
            best_source=PriceSource.FLEA,
        ),
    ]
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-01"),
    )

    assert db.has_bilingual_names() is True

    en_hit = db.match_short_name("Compass", limit=1)
    assert en_hit and en_hit[0][0].uid == "compass" and en_hit[0][1] == 100.0

    # 右边缘截断前缀命中但严格低于 96.0，避免绕过视觉校验触发 exact_short 误报
    trunc_zh = db.match_short_name("军用波纹软", candidate_uids=["m_hose", "compass"], limit=1)
    assert trunc_zh and trunc_zh[0][0].uid == "m_hose" and 89.5 <= trunc_zh[0][1] < 96.0

    trunc_en = db.match_short_name("MaxEnerg", candidate_uids=["max_energy", "compass"], limit=1)
    assert trunc_en and trunc_en[0][0].uid == "max_energy" and 89.5 <= trunc_en[0][1] < 96.0


def test_db_pass4_no_prefix_or_fn_poisoning(tmp_path: Path) -> None:
    """回归测试 Pass-4 P0-3：短残字前缀（Blac/glock17/BL）绝不能跨界污染高价钥匙卡、改枪或血液样本。"""
    db = PriceDatabase(tmp_path / "no_poison.db")
    items = [
        ItemRecord(
            uid="black_card",
            name="实验室黑卡",
            short_name="Black",
            en_name="TerraGroup Labs keycard (Black)",
            en_short_name="Black",
            width=1,
            height=1,
            best_price=5_790_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="blood_sample",
            name="血液样本",
            short_name="血液样本",
            en_name="Blood sample",
            en_short_name="Blood",
            width=1,
            height=1,
            best_price=2_860_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="glock_stock",
            name="GLOCK 17 9x19 手枪",
            short_name="GLOCK17",
            en_name="GLOCK 17 9x19 pistol",
            en_short_name="GLOCK17",
            width=2,
            height=1,
            best_price=40_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="glock_viper",
            name="GLOCK 17 9x19 手枪 Viper",
            short_name="GLOCK17 Viper",
            en_name="GLOCK 17 9x19 pistol Viper",
            en_short_name="GLOCK17 Viper",
            width=2,
            height=1,
            best_price=194_000,
            best_source=PriceSource.FLEA,
        ),
    ]
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-01"),
    )

    # 1) "Blac" (4 chars) 绝不能因前缀匹配以高分命中 579万 Black 钥匙卡
    blac_hits = db.match_short_name("Blac", min_score=89.0)
    assert not any(it.uid == "black_card" for it, _ in blac_hits), f"Blac poisoned: {blac_hits}"

    # 2) "BL" (2 chars) 绝不能命中 "Blood sample" (286万)
    bl_hits = db.match_short_name("BL", min_score=60.0)
    assert not any(it.uid == "blood_sample" for it, _ in bl_hits), f"BL poisoned: {bl_hits}"

    # 3) "GLOCK17" 精确命中白板 GLOCK17，不得把改枪 GLOCK17 Viper 抬到 >= 90
    g_hits = db.match_short_name("GLOCK17", min_score=89.0)
    assert g_hits and g_hits[0][0].uid == "glock_stock"
    assert not any(it.uid == "glock_viper" for it, _ in g_hits), f"GLOCK17 poisoned Viper: {g_hits}"

    # 4) 验证无英文名的旧库能被 has_bilingual_names() 检出以触发一次性 304 绕过自愈
    legacy_db = PriceDatabase(tmp_path / "legacy.db")
    legacy_db.save_sync_payload(
        SyncPayload(items=_sample_items(1), source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-01"),
    )
    assert legacy_db.has_bilingual_names() is False


def test_db_ocr_confusable_exact_match_rescues_small_font_typos(tmp_path: Path) -> None:
    """回归测试：6845->6B45 / LSAWM->L5AWM / NaCi->NaCl / 28-1013->ZB-1013 等形近字符以 95.0 (<96) 精准召回。"""
    db = PriceDatabase(tmp_path / "confusable.db")
    items = [
        ItemRecord(uid="armor_6b45", name="6B45 防弹衣", short_name="6B45", en_short_name="6B45", width=3, height=4, best_price=108_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="key_zb1013", name="ZB-1013 钥匙", short_name="ZB-1013", en_short_name="ZB-1013", width=1, height=1, best_price=32_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="mag_l5", name="Lancer L5 AWM 弹匣", short_name="L5 AWM", en_short_name="L5 AWM", width=1, height=2, best_price=13_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="nacl", name="盐水溶液", short_name="NaCl", en_short_name="NaCl", width=1, height=1, best_price=98_000, best_source=PriceSource.FLEA),
    ]
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-01"),
    )
    uids = [it.uid for it in items]
    for typo, expected_uid in [
        ("6845", "armor_6b45"),
        ("28-1013", "key_zb1013"),
        ("LSAWM", "mag_l5"),
        ("NaCi", "nacl"),
    ]:
        hits = db.match_short_name(typo, candidate_uids=uids, limit=1, min_score=90.0)
        assert hits and hits[0][0].uid == expected_uid and hits[0][1] == 95.0, f"{typo} -> {hits}"


def test_weapon_mod_graph_extraction_and_db_persistence(tmp_path: Path) -> None:
    """Tier S-3 回归：递归槽位配件闭包、preset 继承与 backgroundColor/lastOfferCount 完整落盘与重载。"""
    from tkf_price.data.tarkov_api import TarkovApiClient

    raw_items = {
        "gun_ak": {
            "id": "gun_ak",
            "types": ["gun"],
            "containsItems": [{"item": "mod_brake_stock", "count": 1}],
            "properties": {
                "defaultPreset": "preset_ak",
                "slots": [
                    {"filters": {"allowedItems": ["mod_hg", "mod_brake_stock"], "excludedItems": []}},
                ],
            },
        },
        "preset_ak": {
            "id": "preset_ak",
            "types": ["gun", "preset"],
            "containsItems": [{"item": "gun_ak"}, {"item": "mod_brake_stock"}, {"item": "mod_hg"}],
            "properties": {"baseItem": "gun_ak"},
        },
        "mod_hg": {
            "id": "mod_hg",
            "types": ["mods"],
            "properties": {
                "slots": [
                    {"filters": {"allowedItems": ["mod_grip_nested"], "excludedItems": ["mod_illegal"]}},
                ]
            },
        },
        "mod_brake_stock": {"id": "mod_brake_stock", "types": ["mods"]},
        "mod_grip_nested": {"id": "mod_grip_nested", "types": ["mods"]},
        "mod_illegal": {"id": "mod_illegal", "types": ["mods"]},
    }
    graph = TarkovApiClient._extract_weapon_mod_graph(raw_items)
    assert "gun_ak" in graph and "preset_ak" in graph
    legal_ak, default_ak = graph["gun_ak"]
    assert set(legal_ak) == {"mod_hg", "mod_brake_stock", "mod_grip_nested"}
    assert "mod_illegal" not in legal_ak
    assert set(default_ak) == {"mod_brake_stock", "mod_hg"}

    db = PriceDatabase(tmp_path / "graph.db")
    assert db.has_weapon_mod_graph() is False
    items = [
        ItemRecord(
            uid="gun_ak",
            name="AKS-74N",
            short_name="AKS-74N",
            tags=["gun"],
            background_color="black",
            last_offer_count=8,
            best_price=40_000,
            best_source=PriceSource.FLEA,
        ),
    ]
    db.save_sync_payload(
        SyncPayload(
            items=items,
            source_endpoint="json_cdn:pve",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03T00:00:00Z",
            weapon_legal_mods=graph,
        ),
    )
    assert db.has_weapon_mod_graph() is True
    assert db.legal_mods_for_weapon("gun_ak") == frozenset({"mod_hg", "mod_brake_stock", "mod_grip_nested"})
    assert db.default_preset_mods_for_weapon("preset_ak") == frozenset({"mod_brake_stock", "mod_hg"})
    reloaded_ak = db.get("gun_ak")
    assert reloaded_ak is not None
    assert reloaded_ak.background_color == "black"
    assert reloaded_ak.last_offer_count == 8


def test_db_left_truncated_cjk_short_name_beats_generic_fullname_substring(tmp_path: Path) -> None:
    """P0 回归测试：左截断 2 字中文简称 '匙卡' 必须锁定简称 '钥匙卡'(白卡 9.5万)，绝不因全名更短误劫持 '实验室钥匙卡·绿'(绿卡 90万)。"""
    db = PriceDatabase(tmp_path / "keycards.db")
    items = [
        ItemRecord(
            uid="labs_white",
            name="TerraGroup实验室访问钥匙卡",
            short_name="钥匙卡",
            width=1,
            height=1,
            best_price=95_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="labs_green",
            name="实验室钥匙卡·绿",
            short_name="绿卡",
            width=1,
            height=1,
            best_price=900_000,
            best_source=PriceSource.FLEA,
        ),
    ]
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-03"),
    )
    hits = db.match_short_name("匙卡", candidate_uids=["labs_white", "labs_green"], limit=2, min_score=60.0)
    assert hits and hits[0][0].uid == "labs_white"
    assert hits[0][1] > hits[1][1] + 5.0


def test_noflea_ammobox_unpacked_valuation_and_net_fee_reload(tmp_path: Path) -> None:
    """Step 4B-1 回归：禁售弹药包利用 containsItems 按发数×单发价估值，且开启净价扣费可实时重载生效。"""
    from tkf_price.config import DataConfig
    from tkf_price.data.tarkov_api import TarkovApiClient

    api = TarkovApiClient(DataConfig())
    raw_items = {
        "round_bs": {
            "id": "round_bs",
            "name": "round_bs_name",
            "shortName": "round_bs_sn",
            "types": ["ammo", "noFlea"],
            "width": 1,
            "height": 1,
            "stackMaxSize": 60,
            "basePrice": 1000,
            "sellToTrader": [{"trader": "5a7c2eca46aef81a7ca2145d", "priceRUB": 586}],
        },
        "box_bs_120": {
            "id": "box_bs_120",
            "name": "box_bs_name",
            "shortName": "box_bs_sn",
            "types": ["ammoBox", "noFlea"],
            "width": 2,
            "height": 1,
            "basePrice": 1000,
            "containsItems": [{"item": "round_bs", "count": 120}],
            "sellToTrader": [{"trader": "5a7c2eca46aef81a7ca2145d", "priceRUB": 450}],
        },
        "borderline_item": {
            "id": "borderline_item",
            "name": "borderline_name",
            "shortName": "borderline_sn",
            "types": ["barter"],
            "width": 1,
            "height": 1,
            "basePrice": 10_000,
            "avg24hPrice": 10_000,
            "lastLowPrice": 10_000,
            "sellToTrader": [{"trader": "54cb57776803fa99248b456e", "priceRUB": 9_500}],
        },
    }
    zh_map = {
        "round_bs_name": "5.45x39毫米 BS",
        "round_bs_sn": "BS",
        "box_bs_name": "5.45x39mm BS弹药包（120发装）",
        "box_bs_sn": "BS",
        "borderline_name": "测试物品",
        "borderline_sn": "测试",
    }
    recs = api._parse_json_cdn_items(raw_items, zh_map, en_map={}, lang="zh")
    by_id = {r.uid: r for r in recs}
    assert by_id["box_bs_120"].best_price == 120 * 586
    assert by_id["box_bs_120"].trader_price_rub == 120 * 586
    assert by_id["box_bs_120"].best_source == PriceSource.TRADER
    assert by_id["borderline_item"].best_price == 9_500
    assert by_id["borderline_item"].best_source == PriceSource.TRADER

    db = PriceDatabase(tmp_path / "ammobox.db", flea_deduct_fee=False)
    assert db.has_unpacked_ammo_boxes() is False
    db.save_sync_payload(
        SyncPayload(
            items=recs,
            source_endpoint="json_cdn:pve",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03T00:00:00Z",
            ammo_box_unpacked=True,
        ),
    )
    assert db.has_unpacked_ammo_boxes() is True
    assert db.get("box_bs_120").best_price == 70_320

    now = datetime.now(UTC).isoformat()
    db.save_market_quotes([MarketQuote("borderline_item", 40, 10_000, "band", now, now)])
    assert db.get("borderline_item").best_price == 10_000
    assert db.configure_pricing(flea_deduct_fee=True, intel_center_level=0) is True
    assert db.get("borderline_item").best_price == 9_500
    assert db.get("borderline_item").best_source == PriceSource.TRADER
    assert db.configure_pricing(intel_center_level=3) is True
    assert db.get("borderline_item").best_price == 9_500
    assert db.get("borderline_item").best_source == PriceSource.TRADER


def test_match_short_name_bucket_and_dynamic_pool_cache_equivalence(tmp_path: Path) -> None:
    """Step 4B-1 回归：整桶全分数缓存与单 query UID 分数缓存对任意动态子集/阈值/limit 100% 行为等价。"""
    db = PriceDatabase(tmp_path / "cache_eq.db")
    items = [
        ItemRecord(uid="k306", name="疗养院东楼306钥匙", short_name="东306", en_short_name="E306", width=1, height=1, best_price=42_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="k308", name="疗养院东楼308钥匙", short_name="东308", en_short_name="E308", width=1, height=1, best_price=95_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="k222", name="疗养院东楼222钥匙", short_name="东222", en_short_name="E222", width=1, height=1, best_price=180_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="bt_loose", name="5.45x39毫米 BT", short_name="BT", en_short_name="BT", width=1, height=1, best_price=243, best_source=PriceSource.TRADER),
        ItemRecord(uid="gpu", name="显卡", short_name="显卡", en_short_name="GPU", width=2, height=1, best_price=420_000, best_source=PriceSource.FLEA),
    ]
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-03"),
    )
    dim11 = db.dim_candidate_uids(1, 1)

    # 先以大范围 min_score=60 触发整桶缓存，再以更高阈值 / 更小 limit / 动态 list 子集查询
    r_full = db.match_short_name("东306", candidate_uids=dim11, limit=10, min_score=60.0)
    assert r_full and r_full[0][0].uid == "k306" and r_full[0][1] == 100.0
    assert len(db._snap.dim_full_score_cache) == 1
    assert ("东306", False) in db._snap.short_uid_score_cache

    r_strict = db.match_short_name("东306", candidate_uids=dim11, limit=1, min_score=95.0)
    assert r_strict == [r_full[0]]

    # 动态 list pool_uids（含跨尺寸项 gpu）直接复用已缓存的 k306/k308 并仅补算 gpu
    pool_list = ["k308", "k306", "gpu"]
    r_pool = db.match_short_name("东306", candidate_uids=pool_list, limit=3, min_score=60.0)
    assert [it.uid for it, _ in r_pool][:2] == ["k306", "k308"]

    # 校验与清空缓存后的全新结果完全一致（含 min_score < 55.0 路径）
    db._snap.dim_full_score_cache.clear()
    db._snap.short_uid_score_cache.clear()
    r_pool_fresh = db.match_short_name("东306", candidate_uids=pool_list, limit=3, min_score=60.0)
    assert [(it.uid, sc) for it, sc in r_pool] == [(it.uid, sc) for it, sc in r_pool_fresh]

    r_low_a = db.match_short_name("东306", candidate_uids=dim11, limit=10, min_score=10.0)
    r_low_b = db.match_short_name("东306", candidate_uids=dim11, limit=10, min_score=10.0)
    assert [(it.uid, sc) for it, sc in r_low_a] == [(it.uid, sc) for it, sc in r_low_b]




