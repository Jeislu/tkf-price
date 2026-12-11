"""v0.8.0 回归测试：自定义愿望单金框高亮、跳蚤税费净赚计算、F5 离线双语查价窗与本局扫描记录。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from tkf_price.config import AppConfig, DisplayConfig, load_config, save_config
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import (
    build_overlay_tag,
    build_scan_history_entry,
    compute_price_breakdown,
    format_scan_history_clipboard,
    matches_wishlist,
)
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import (
    GridCellBox,
    ItemRecord,
    PriceSource,
    RecognitionResult,
    RegionValueSummary,
)
from tkf_price.overlay.annotator import render_tags_on_bgr
from tkf_price.overlay.assistant_window import search_items_offline


def _sample_items() -> list[ItemRecord]:
    return [
        ItemRecord(
            uid="gpu_uid",
            name="显卡",
            short_name="显卡",
            en_name="Graphics card",
            en_short_name="GPU",
            slots=2,
            width=2,
            height=1,
            flea_avg24h=720_000,
            flea_last_low=700_000,
            flea_price=720_000,
            trader_price_rub=124_000,
            trader_name="Therapist",
            base_price=180_000,
            best_price=720_000,
            best_source=PriceSource.FLEA,
            last_offer_count=45,
            quest_fir_count=3,
            quest_total_count=3,
            hideout_total_count=50,
        ),
        ItemRecord(
            uid="ledx_uid",
            name="LEDX皮肤透照仪",
            short_name="LEDX",
            en_name="LEDX Skin Transilluminator",
            en_short_name="LEDX",
            slots=1,
            width=1,
            height=1,
            flea_avg24h=1_250_000,
            flea_last_low=1_200_000,
            flea_price=1_250_000,
            trader_price_rub=611_000,
            trader_name="Therapist",
            base_price=960_000,
            best_price=1_250_000,
            best_source=PriceSource.FLEA,
            last_offer_count=22,
            quest_fir_count=2,
            quest_total_count=2,
            hideout_total_count=1,
        ),
        ItemRecord(
            uid="hose_uid",
            name="波纹软管",
            short_name="软管",
            en_name="Corrugated hose",
            en_short_name="Hose",
            slots=2,
            width=2,
            height=1,
            flea_avg24h=24_000,
            flea_last_low=22_000,
            flea_price=24_000,
            trader_price_rub=12_000,
            trader_name="Therapist",
            base_price=19_000,
            best_price=24_000,
            best_source=PriceSource.FLEA,
            last_offer_count=80,
            hideout_total_count=14,
        ),
        ItemRecord(
            uid="inflated_cover",
            name="头盔迷彩罩",
            short_name="盔罩",
            en_name="Helmet cover",
            en_short_name="Cover",
            slots=1,
            width=1,
            height=1,
            flea_avg24h=530_000,
            flea_last_low=530_000,
            flea_price=530_000,
            trader_price_rub=1_500,
            trader_name="Ragman",
            base_price=2_500,
            best_price=1_500,
            best_source=PriceSource.TRADER,
            last_offer_count=1,
        ),
        ItemRecord(
            uid="quest_zero",
            name="任务机密文档",
            short_name="机密文档",
            en_name="Classified doc",
            en_short_name="Doc",
            slots=1,
            width=1,
            height=1,
            best_price=0,
            best_source=PriceSource.NONE,
            quest_fir_count=1,
            quest_total_count=1,
        ),
    ]


def test_wishlist_matching_and_overlay_tag_gold_rendering() -> None:
    items = _sample_items()
    gpu, ledx, hose, _cover, qzero = items

    assert matches_wishlist(gpu, ["GPU"]) is True
    assert matches_wishlist(gpu, ["显卡"]) is True
    assert matches_wishlist(gpu, ["gpu_uid"]) is True
    assert matches_wishlist(ledx, ["transilluminator"]) is True
    assert matches_wishlist(hose, ["ledx", "显卡"]) is False
    assert matches_wishlist(hose, ["", "  "]) is False

    disp = DisplayConfig(wishlist_enabled=True, wishlist_items=["软管", "机密文档"])
    cell = GridCellBox(x=20, y=20, w=126, h=63, cols=2, rows=1)
    tag_hose = build_overlay_tag(
        RecognitionResult(cell=cell, item=hose, confidence=0.95, is_low_confidence=False, matched_via="icon+ocr"),
        disp,
    )
    assert tag_hose is not None
    assert tag_hose.is_wishlist is True
    assert tag_hose.uid == "hose_uid"

    # 即使 0 元不可售物品，命中愿望单仍输出愿望单高亮标
    tag_zero = build_overlay_tag(
        RecognitionResult(cell=GridCellBox(x=160, y=20, w=63, h=63, cols=1, rows=1), item=qzero, confidence=0.92, is_low_confidence=False, matched_via="icon+ocr"),
        disp,
    )
    assert tag_zero is not None
    assert tag_zero.is_wishlist is True
    assert tag_zero.price_text == "愿望单"

    # 离线渲染必须把金色外框 (#FACC15) 绘制进图像
    canvas = np.full((140, 280, 3), 24, dtype=np.uint8)
    rendered = render_tags_on_bgr(canvas, [tag_hose, tag_zero], disp, cell_px=63.0)
    # 检查 tag_hose 上边缘 (y=21, x=40..120) 存在明显高亮黄色像素 (BGR 中 R>200, G>160, B<80)
    top_strip = rendered[21, 35:135]
    gold_px = int(np.sum((top_strip[:, 2] > 180) & (top_strip[:, 1] > 140) & (top_strip[:, 0] < 90)))
    assert gold_px >= 20


def test_price_breakdown_flea_vs_trader_and_intel_center_discount() -> None:
    gpu, _ledx, _hose, cover, _qzero = _sample_items()

    bd0 = compute_price_breakdown(gpu, strategy="avg24h", intel_center_level=0)
    bd3 = compute_price_breakdown(gpu, strategy="avg24h", intel_center_level=3)
    assert bd0.flea_gross == 720_000
    assert bd0.flea_fee > 0
    assert bd3.flea_fee < bd0.flea_fee
    assert bd3.flea_net > bd0.flea_net
    assert bd0.recommended_source == PriceSource.FLEA
    assert bd0.net_delta_flea_minus_trader == bd0.flea_net - bd0.trader_price
    assert bd0.slots == 2 and bd0.per_slot_best == round(bd0.best_net_price / 2.0)

    # 低流动性亏税天价单自动推荐卖商人
    bd_cov = compute_price_breakdown(cover, strategy="avg24h", intel_center_level=0)
    assert bd_cov.low_liquidity is True
    assert bd_cov.recommended_source == PriceSource.TRADER
    assert bd_cov.best_net_price == 1_500


def test_offline_bilingual_search_ranking_and_filters() -> None:
    items = _sample_items()

    # 英文简称/别名检索命中中文显卡
    res_gpu = search_items_offline(items, "gpu", wishlist_items=["软管"])
    assert res_gpu and res_gpu[0].uid == "gpu_uid"

    # 愿望单筛选仅返回命中项
    res_wl = search_items_offline(items, "", filter_mode="wishlist", wishlist_items=["软管"])
    assert [it.uid for it in res_wl] == ["hose_uid"]

    # 任务 / 藏身处 / 大红筛选准确
    res_q = search_items_offline(items, "", filter_mode="quest")
    assert {it.uid for it in res_q} == {"gpu_uid", "ledx_uid", "quest_zero"}
    res_h = search_items_offline(items, "", filter_mode="hideout")
    assert {it.uid for it in res_h} == {"gpu_uid", "ledx_uid", "hose_uid"}
    res_r = search_items_offline(items, "", filter_mode="red")
    assert [it.uid for it in res_r] == ["ledx_uid", "gpu_uid"]


def test_scan_history_dedup_and_clipboard_format() -> None:
    disp = DisplayConfig(wishlist_enabled=True, wishlist_items=["软管"])
    gpu, _ledx, hose, _cover, _qzero = _sample_items()

    tag_gpu = build_overlay_tag(
        RecognitionResult(cell=GridCellBox(0, 0, 126, 63, 2, 1), item=gpu, confidence=0.98, is_low_confidence=False, matched_via="icon+ocr"),
        disp,
    )
    tag_hose = build_overlay_tag(
        RecognitionResult(cell=GridCellBox(126, 0, 126, 63, 2, 1), item=hose, confidence=0.95, is_low_confidence=False, matched_via="icon+ocr"),
        disp,
    )
    # 武器检视子配件必须去重不重复计入总价
    tag_mod = build_overlay_tag(
        RecognitionResult(cell=GridCellBox(0, 80, 63, 63, 1, 1), item=hose, confidence=0.95, is_low_confidence=False, matched_via="inspect_mod"),
        disp,
    )
    assert tag_gpu and tag_hose and tag_mod

    entry = build_scan_history_entry(
        [tag_gpu, tag_hose, tag_mod],
        [RegionValueSummary(x=0, y=0, w=300, h=100, total_price=744_000, item_count=2, label="总计 74.4万 · 2件")],
        mode="pve",
        elapsed_ms=820.0,
        timestamp="14:05:12",
    )
    assert entry is not None
    assert entry.item_count == 2
    assert entry.total_price == 744_000
    assert entry.wishlist_hits == 1
    assert entry.red_hits == 1
    # 愿望单排首位，紧随大红高价
    assert entry.items[0].uid == "hose_uid"
    assert entry.items[1].uid == "gpu_uid"

    clip = format_scan_history_clipboard(entry)
    assert "[tkf-price PVE] 14:05:12" in clip
    assert "74.4万" in clip
    assert "[★藏] 波纹软管" in clip
    assert "显卡" in clip


def test_qt_assistant_window_and_settings_wishlist_roundtrip(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tkf_price.overlay.assistant_window import BattleAssistantWindow
    from tkf_price.overlay.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])

    cfg = AppConfig()
    cfg.display.wishlist_items = ["软管"]
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.display.wishlist_items == ["软管"]
    assert loaded.assistant.hotkey == "F5"

    db = PriceDatabase(tmp_path / "prices.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=_sample_items(),
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-11T00:00:00Z",
        ),
        mode="pve",
    )
    db.reload("pve")

    wl_updates: list[list[str]] = []
    win = BattleAssistantWindow(
        loaded,
        db,
        state_file=tmp_path / "ui_state.json",
        on_wishlist_changed=lambda new_wl: wl_updates.append(list(new_wl)),
    )
    win._search_input.setText("gpu")
    win._run_search()
    assert len(win._search_results) >= 1 and win._search_results[0].uid == "gpu_uid"
    # 一键将显卡加入愿望单
    win._toggle_current_wishlist()
    assert wl_updates and "显卡" in wl_updates[-1]

    # 记录一次 F2 扫描并验证历史写入
    disp = loaded.display
    tag_gpu = build_overlay_tag(
        RecognitionResult(
            cell=GridCellBox(0, 0, 126, 63, 2, 1),
            item=_sample_items()[0],
            confidence=0.97,
            is_low_confidence=False,
            matched_via="icon+ocr",
        ),
        disp,
    )
    assert tag_gpu is not None
    rec = win.record_scan([tag_gpu], [], mode="pve", elapsed_ms=760.0)
    assert rec is not None and len(win.history_entries) == 1
    win.close()

    # SettingsDialog：愿望单中文逗号/换行解析 + F5 快捷键冲突拦截
    dlg = SettingsDialog(loaded, config_file=cfg_path)
    dlg._wl_text.setPlainText("显卡，LEDX\n软管; 东316")
    built = dlg.build_config()
    assert built.display.wishlist_items == ["显卡", "LEDX", "软管", "东316"]
    assert dlg.validate_config(built) is None

    built.assistant.hotkey = built.vision.scan_hotkey
    err = dlg.validate_config(built)
    assert err is not None and "查价助手键" in err
    dlg.close()
    assert app is not None


def test_weapon_tier_meta_lookup_and_live_build_pricing(tmp_path: Path) -> None:
    from tkf_price.data.weapon_meta import (
        WEAPON_TIER_PROFILES,
        filter_weapon_profiles,
        format_weapon_build_clipboard,
        lookup_weapon_tier,
        resolve_weapon_build_pricing,
    )

    assert len(WEAPON_TIER_PROFILES) >= 35
    tiers_present = {p.tier for p in WEAPON_TIER_PROFILES}
    assert tiers_present == {"T0", "T1", "T2", "T3"}

    # 精确区分 MDR 7.62 (T0) vs MDR 5.56 (T2) 与非枪械配件拒绝误判
    mdr762 = ItemRecord(uid="g1", name="沙漠科技 MDR 7.62x51 突击步枪", short_name="MDR", tags=["gun"], best_price=120_000)
    mdr556 = ItemRecord(uid="g2", name="沙漠科技 MDR 5.56x45 突击步枪", short_name="MDR", tags=["gun"], best_price=68_000)
    m4_mod = ItemRecord(uid="m1", name="M4A1 护木", short_name="M4A1护木", tags=["mods"], best_price=22_000)
    spear = ItemRecord(uid="g3", name="SIG MCX SPEAR 6.8x51突击步枪", short_name="SPEAR 6.8", tags=["gun"], best_price=260_000)

    assert lookup_weapon_tier(mdr762) is not None and lookup_weapon_tier(mdr762).tier == "T0"
    assert lookup_weapon_tier(mdr556) is not None and lookup_weapon_tier(mdr556).tier == "T2"
    assert lookup_weapon_tier(m4_mod) is None
    assert lookup_weapon_tier(spear) is not None and lookup_weapon_tier(spear).key == "spear_68"

    # 按梯队与枪种筛选
    t0_smgs = filter_weapon_profiles(tier="T0", category="冲锋枪")
    assert any(p.key == "mp7" for p in t0_smgs)

    # 与本地数据库实时联动计算改枪成本 + 格式化复制清单
    db = PriceDatabase(tmp_path / "wmeta.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                spear,
                ItemRecord(uid="slx", name="MCX SPEAR SLX68-MG-QD 6.8x51消音器", short_name="SLX68", tags=["mods"], best_price=25_000),
                ItemRecord(uid="se5", name="SE-5 Express握把", short_name="SE-5", tags=["mods"], best_price=30_000),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-11T00:00:00Z",
        ),
        mode="pve",
    )
    db.reload("pve")
    prof = lookup_weapon_tier(spear)
    assert prof is not None
    resolved = resolve_weapon_build_pricing(prof, prof.builds[0], db)
    assert resolved.base_price == 260_000
    assert resolved.mods_total_price >= 55_000
    assert resolved.total_estimated_price == resolved.base_price + resolved.mods_total_price
    clip = format_weapon_build_clipboard(prof, prof.builds[0], resolved, mode="pve")
    assert "[T0 · 突击步枪]" in clip and "SLX68" in clip


def test_in_raid_map_screenshot_coord_parsing_and_calibration() -> None:
    import math

    from tkf_price.overlay.in_raid_map import (
        MAP_EXTRACTS_ZH,
        MapCalibration,
        get_extract_guide,
        parse_tarkov_screenshot_coords,
    )

    # 10 大主图均内置中文撤离点速查指南
    for map_name in ("中心区", "工厂", "海关", "森林", "海岸线", "立交桥", "储备站", "灯塔", "实验室", "塔科夫街区"):
        g = get_extract_guide(map_name)
        assert g is not None and (g.pmc_always or g.pmc_conditional)
    assert len(MAP_EXTRACTS_ZH) == 10

    # BSG 官方 PrtScr 文件名坐标与四元数偏航角解析
    fname_n = "2026-12-11[15-10]_123.45, 12.34, -456.78_0.00, 0.00, 0.00, 1.00_15.00 (0).png"
    c_n = parse_tarkov_screenshot_coords(fname_n)
    assert c_n is not None
    assert abs(c_n.x - 123.45) < 1e-3 and abs(c_n.y - 12.34) < 1e-3 and abs(c_n.z - (-456.78)) < 1e-3
    assert abs(c_n.yaw_deg - 0.0) < 1.0  # 正北

    # 绕 Y 轴旋转 +90° (qx=0, qy=sin(45°), qz=0, qw=cos(45°)) -> 面朝正东 90°
    s45 = math.sin(math.pi / 4.0)
    fname_e = f"2026-12-11[15-11]_200.0, 5.0, -456.78_0.0, {s45:.5f}, 0.0, {s45:.5f}_15.00 (0).png"
    c_e = parse_tarkov_screenshot_coords(fname_e)
    assert c_e is not None and abs(c_e.yaw_deg - 90.0) < 1.0
    assert parse_tarkov_screenshot_coords("random_screenshot.png") is None

    # 两点相似变换校准验证（含地图旋转 90° 场景）
    cal = MapCalibration(x1=0.0, z1=0.0, u1=0.5, v1=0.5, x2=100.0, z2=0.0, u2=0.7, v2=0.5)
    assert cal.is_valid()
    uv_mid = cal.world_to_uv(50.0, 100.0)
    assert uv_mid is not None
    assert abs(uv_mid[0] - 0.6) < 1e-5 and abs(uv_mid[1] - 0.3) < 1e-5
    # 序列化往返无损
    cal_rt = MapCalibration.from_dict(cal.to_dict())
    assert cal_rt == cal


def test_qt_in_raid_map_hud_lock_markers_and_ui_state_merge(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import json

    from PIL import Image
    from PySide6.QtWidgets import QApplication

    from tkf_price.config import MapConfig
    from tkf_price.overlay.in_raid_map import parse_tarkov_screenshot_coords
    from tkf_price.overlay.map_viewer import MapViewerWindow

    app = QApplication.instance() or QApplication([])

    maps_root = tmp_path / "maps"
    (maps_root / "海关").mkdir(parents=True)
    img_path = maps_root / "海关" / "海关-测试2D.png"
    Image.new("RGB", (600, 400), (20, 30, 40)).save(img_path)

    # 预先写入 assistant_viewer 状态，验证 MapViewerWindow 保存时不会覆盖其他窗口状态
    state_file = tmp_path / "ui_state.json"
    state_file.write_text(json.dumps({"assistant_viewer": {"geometry": [10, 20, 800, 500]}}), encoding="utf-8")

    mcfg = MapConfig(maps_dir=str(maps_root), hotkey="F4")
    win = MapViewerWindow(mcfg, state_file=state_file)
    assert win._current_category == "海关"

    # 右键放置战术标点 + 二次右键附近自动删除
    win._on_canvas_right_click(0.30, 0.40)
    assert len(win._markers_by_map[img_path.name]) == 1
    win._on_canvas_right_click(0.305, 0.405)
    assert len(win._markers_by_map[img_path.name]) == 0

    # 撤离点侧栏加载海关撤离指南
    win._extract_btn.setChecked(True)
    assert "ZB-1011" in win._extract_content.text()

    # 两步 PrtScr 校准完整流程 -> 校准后自动落点并绘制轨迹
    win._cal_btn.setChecked(True)
    c1 = parse_tarkov_screenshot_coords("2026-12-11[15-10]_0.0, 1.0, 0.0_0.0, 0.0, 0.0, 1.0_15.00 (0).png")
    c2 = parse_tarkov_screenshot_coords("2026-12-11[15-11]_100.0, 1.0, 0.0_0.0, 0.0, 0.0, 1.0_15.00 (0).png")
    assert c1 and c2
    win.apply_screenshot_coord(c1)
    win._on_calibration_canvas_click(0.25, 0.50)
    win.apply_screenshot_coord(c2)
    win._on_calibration_canvas_click(0.75, 0.50)
    assert img_path.name in win._calibrations
    assert len(win._player_trail_uv) >= 1

    # 局内小地图 HUD 穿透锁窗与 F4 一键解锁交互
    win.show()
    win.set_hud_locked(True)
    assert win.is_hud_locked is True
    assert win._title_bar.isVisible() is False
    # F4 toggle_visible 在锁窗态先解锁而非直接隐藏
    assert win.toggle_visible() is True
    assert win.is_hud_locked is False
    assert win._title_bar.isVisible() is True

    win.hide()
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert "assistant_viewer" in saved
    assert img_path.name in saved.get("map_calibrations", {})
    win.close()
    assert app is not None


def test_qt_assistant_weapon_meta_tab_adds_mods_to_wishlist(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tkf_price.overlay.assistant_window import BattleAssistantWindow

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    db = PriceDatabase(tmp_path / "w_ui.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(uid="sp", name="SIG MCX SPEAR 6.8x51突击步枪", short_name="SPEAR 6.8", tags=["gun"], best_price=240_000),
                ItemRecord(uid="slx", name="MCX SPEAR SLX68-MG-QD 6.8x51消音器", short_name="SLX68", tags=["mods"], best_price=25_000),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-11T00:00:00Z",
        ),
        mode="pve",
    )
    db.reload("pve")

    captured_wl: list[list[str]] = []
    win = BattleAssistantWindow(
        cfg,
        db,
        on_wishlist_changed=lambda wl: captured_wl.append(list(wl)),
    )
    win._set_weapon_tier_filter("T0")
    assert len(win._weapon_profiles) >= 8
    win._add_current_build_to_wishlist()
    assert captured_wl and len(captured_wl[-1]) >= 2
    win.close()
    assert app is not None

