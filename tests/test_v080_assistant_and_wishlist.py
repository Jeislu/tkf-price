"""v0.8.0 回归测试：自定义愿望单金框高亮、跳蚤税费净赚计算、F5 离线双语查价窗与本局扫描记录。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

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

    bd0 = compute_price_breakdown(gpu, intel_center_level=0)
    bd3 = compute_price_breakdown(gpu, intel_center_level=3)
    assert bd0.flea_gross == 720_000
    assert bd0.flea_fee > 0
    assert bd3.flea_fee < bd0.flea_fee
    assert bd3.flea_net > bd0.flea_net
    assert bd0.recommended_source == PriceSource.FLEA
    assert bd0.net_delta_flea_minus_trader == bd0.flea_net - bd0.trader_price
    assert bd0.slots == 2 and bd0.per_slot_best == round(bd0.best_net_price / 2.0)

    # 低流动性亏税天价单自动推荐卖商人
    bd_cov = compute_price_breakdown(cover, intel_center_level=0)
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
    assert "[tkf-price PvE] 14:05:12" in clip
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

    db = PriceDatabase(tmp_path / "prices.db")
    db.save_sync_payload(
        SyncPayload(
            items=_sample_items(),
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-11T00:00:00Z",
        ),
    )
    db.reload()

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
    assert wl_updates and "gpu_uid" in wl_updates[-1]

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
    rec = win.record_scan([tag_gpu], [], elapsed_ms=760.0)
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
    mdr762 = ItemRecord(uid="g1", name="沙漠科技 MDR 7.62x51 突击步枪", short_name="MDR", tags=["gun"], trader_price_rub=120_000, best_price=120_000)
    mdr556 = ItemRecord(uid="g2", name="沙漠科技 MDR 5.56x45 突击步枪", short_name="MDR", tags=["gun"], trader_price_rub=68_000, best_price=68_000)
    m4_mod = ItemRecord(uid="m1", name="M4A1 护木", short_name="M4A1护木", tags=["mods"], trader_price_rub=22_000, best_price=22_000)
    spear = ItemRecord(uid="g3", name="SIG MCX SPEAR 6.8x51突击步枪", short_name="SPEAR 6.8", tags=["gun"], trader_price_rub=260_000, best_price=260_000)

    assert lookup_weapon_tier(mdr762) is not None and lookup_weapon_tier(mdr762).tier == "T0"
    assert lookup_weapon_tier(mdr556) is not None and lookup_weapon_tier(mdr556).tier == "T2"
    assert lookup_weapon_tier(m4_mod) is None
    assert lookup_weapon_tier(spear) is not None and lookup_weapon_tier(spear).key == "spear_68"

    # 按梯队与枪种筛选
    t0_smgs = filter_weapon_profiles(tier="T0", category="冲锋枪")
    assert any(p.key == "mp7" for p in t0_smgs)

    # 与本地数据库实时联动计算改枪成本 + 格式化复制清单
    db = PriceDatabase(tmp_path / "wmeta.db")
    db.save_sync_payload(
        SyncPayload(
            items=[
                spear,
                ItemRecord(uid="slx", name="MCX SPEAR SLX68-MG-QD 6.8x51消音器", short_name="SLX68", tags=["mods"], trader_price_rub=25_000, best_price=25_000),
                ItemRecord(uid="se5", name="SE-5 Express握把", short_name="SE-5", tags=["mods"], trader_price_rub=30_000, best_price=30_000),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-11T00:00:00Z",
        ),
    )
    db.reload()
    prof = lookup_weapon_tier(spear)
    assert prof is not None
    resolved = resolve_weapon_build_pricing(prof, prof.builds[0], db)
    assert resolved.base_price == 260_000
    assert resolved.mods_total_price >= 55_000
    assert resolved.total_estimated_price == resolved.base_price + resolved.mods_total_price
    clip = format_weapon_build_clipboard(prof, prof.builds[0], resolved)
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

    mcfg = MapConfig(prefer_tactical_2d=False, auto_switch_from_logs=False, maps_dir=str(maps_root), hotkey="F4")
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
    assert img_path.name not in win._calibrations
    win._confirm_calibration()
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
    db = PriceDatabase(tmp_path / "w_ui.db")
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
    )
    db.reload()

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


def test_v081_non_square_map_calibration_and_no_screenshot_ping_pong(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PIL import Image
    from PySide6.QtWidgets import QApplication

    from tkf_price.config import MapConfig
    from tkf_price.overlay.in_raid_map import MapCalibration, parse_tarkov_screenshot_coords
    from tkf_price.overlay.map_viewer import MapViewerWindow

    # 1. 非正方形宽幅地图 (2:1, aspect=2.0)：沿垂直校准方向移动零畸变 + 旋转地图朝向角精确
    # 假设图片 2000×1000，缩放 1px = 1m：原点 (0,0) 在像素 (1000,500) -> (u=0.5, v=0.5)
    # 世界 (+100, 0) 在像素 (1100, 500) -> (u=0.55, v=0.5)
    # 世界 (0, +100)（正北）必须在像素 (1000, 400) -> (u=0.5, v=0.4)
    cal_rect = MapCalibration(
        x1=0.0, z1=0.0, u1=0.5, v1=0.5,
        x2=100.0, z2=0.0, u2=0.55, v2=0.5,
        aspect=2.0,
    )
    uv_north = cal_rect.world_to_uv(0.0, 100.0)
    assert uv_north is not None
    assert abs(uv_north[0] - 0.5) < 1e-6 and abs(uv_north[1] - 0.4) < 1e-6
    assert abs(cal_rect.map_heading_deg(0.0) - 0.0) < 1e-4

    # 逆时针/顺时针旋转 90° 的 2:1 宽幅地图：世界 (+100, 0) 朝下 (0, +100px -> v+0.1)，世界 (0, +100) 朝右 (+100px -> u+0.05)
    cal_rot = MapCalibration(
        x1=0.0, z1=0.0, u1=0.5, v1=0.5,
        x2=100.0, z2=0.0, u2=0.5, v2=0.6,
        aspect=2.0,
    )
    uv_rot_n = cal_rot.world_to_uv(0.0, 100.0)
    assert uv_rot_n is not None
    assert abs(uv_rot_n[0] - 0.55) < 1e-6 and abs(uv_rot_n[1] - 0.5) < 1e-6
    assert abs(cal_rot.map_heading_deg(0.0) - 90.0) < 1e-4
    assert MapCalibration.from_dict(cal_rot.to_dict()) == cal_rot

    # 2. 两张同 mtime 截图轮询不死循环乒乓；高倍缩放下右键标点按像素距离不误删远处标点
    app = QApplication.instance() or QApplication([])
    maps_root = tmp_path / "maps"
    (maps_root / "海关").mkdir(parents=True)
    img_path = maps_root / "海关" / "海关-宽图.png"
    Image.new("RGB", (2000, 1000), (20, 30, 40)).save(img_path)

    ss_dir = tmp_path / "Screenshots"
    ss_dir.mkdir()
    f_a = ss_dir / "2026-12-11[15-10]_10.0, 1.0, 20.0_0.0, 0.0, 0.0, 1.0_15.00 (0).png"
    f_b = ss_dir / "2026-12-11[15-10]_50.0, 1.0, 60.0_0.0, 0.0, 0.0, 1.0_15.00 (1).png"
    f_a.write_bytes(b"a")
    f_b.write_bytes(b"b")
    same_ts = 1796000000.0
    os.utime(f_a, (same_ts, same_ts))
    os.utime(f_b, (same_ts, same_ts))

    mcfg = MapConfig(prefer_tactical_2d=False, auto_switch_from_logs=False, maps_dir=str(maps_root), screenshots_dir=str(ss_dir), hotkey="F4")
    win = MapViewerWindow(mcfg, state_file=tmp_path / "ui_state.json")
    win.resize(1000, 600)
    win._on_toggle_tracking(True)
    # 连续轮询 5 次：相同 mtime 的历史旧图不得反复触发乒乓定位
    for _ in range(5):
        win._poll_tarkov_screenshots()
    assert win._last_coord is None

    # 校准第 1 步中途取消会清理临时点；完成第 2 步后保留成功横幅并记录非正方形 aspect=2.0
    win._cal_btn.setChecked(True)
    c1 = parse_tarkov_screenshot_coords(f_a.name)
    c2 = parse_tarkov_screenshot_coords(f_b.name)
    assert c1 and c2
    win.apply_screenshot_coord(c1)
    win._on_calibration_canvas_click(0.30, 0.50)
    win._cal_btn.setChecked(False)
    assert win._canvas._player_pos_uv is None

    win._cal_btn.setChecked(True)
    win.apply_screenshot_coord(c1)
    win._on_calibration_canvas_click(0.30, 0.50)
    win.apply_screenshot_coord(c2)
    win._on_calibration_canvas_click(0.60, 0.50)
    assert img_path.name not in win._calibrations
    win._confirm_calibration()
    assert "校准完成" in win._canvas._banner_text
    assert abs(win._calibrations[img_path.name].aspect - 2.0) < 1e-3

    # 高倍放大 (scale=2.0 -> 4000px 宽)：间距 0.02 UV = 80px > 18px，右键应新增第 2 个标点而非误删旧标点
    win._canvas._scale = 2.0
    win._on_canvas_right_click(0.40, 0.40)
    win._on_canvas_right_click(0.42, 0.40)
    assert len(win._markers_by_map[img_path.name]) == 2
    win.close()
    assert app is not None


def test_v081_weapon_tier_no_hijacks_and_real_assets_integrity() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tkf_price.data.weapon_meta import (
        WEAPON_TIER_PROFILES,
        lookup_weapon_tier,
        resolve_weapon_build_pricing,
    )
    from tkf_price.overlay.map_viewer import _MapCanvas

    # 1. 关键词防劫持单测：HK 416A5 / SA-58 / G36 / 半自动喷子均不得错归 MDR 或 Saiga-12K FA
    hk = ItemRecord(uid="hk", name="HK 416A5 5.56x45 突击步枪", short_name="HK 416A5", tags=["gun"])
    sa = ItemRecord(uid="sa", name="DS Arms SA-58 7.62x51 突击步枪", short_name="SA-58", tags=["gun"])
    g36 = ItemRecord(uid="g36", name="HK G36 5.56x45 突击步枪", short_name="G36", tags=["gun"])
    semi_saiga = ItemRecord(uid="ss", name="Saiga-12K ver.10 12铅径半自动霰弹枪", short_name="Saiga-12K", tags=["gun"])
    mp153 = ItemRecord(uid="m153", name="MP-153 12铅径半自动霰弹枪", short_name="MP-153", tags=["gun"])
    fa_saiga = ItemRecord(uid="fa", name="Saiga-12K 12 铅径自动霰弹枪", short_name="Saiga-12K FA", tags=["gun"])

    assert lookup_weapon_tier(hk) is not None and lookup_weapon_tier(hk).key == "hk416a5"
    assert lookup_weapon_tier(sa) is not None and lookup_weapon_tier(sa).key == "sa58"
    assert lookup_weapon_tier(g36) is not None and lookup_weapon_tier(g36).key == "g36"
    assert lookup_weapon_tier(semi_saiga) is None
    assert lookup_weapon_tier(mp153) is None
    assert lookup_weapon_tier(fa_saiga) is not None and lookup_weapon_tier(fa_saiga).key == "saiga12_fa"

    # 2. 若本地存在真实物价库，校验全 43 把枪 0 漏命、0 非法配件、PU 镜/BMD 不错配、SPEAR 底价真实
    repo_root = Path(__file__).resolve().parents[1]
    real_db_path = repo_root / "data" / "tarkov_prices.db"
    if real_db_path.exists():
        db = PriceDatabase(real_db_path)
        items = db.all_items()
        if items:
            hit_keys = {
                lookup_weapon_tier(it).key
                for it in items
                if ("gun" in (it.tags or []))
                and ("preset" not in (it.tags or []))
                and lookup_weapon_tier(it) is not None
            }
            assert {p.key for p in WEAPON_TIER_PROFILES}.issubset(hit_keys)
            for prof in WEAPON_TIER_PROFILES:
                for b in prof.builds:
                    res = resolve_weapon_build_pricing(prof, b, db)
                    assert res.base_item is not None, f"底枪未匹配: {prof.key}"
                    legal = db.legal_mods_for_weapon(res.base_item.uid)
                    for m in res.mods:
                        assert m.item is not None, f"配件未匹配: {prof.key} / {m.display_name}"
                        if legal:
                            assert m.item.uid in legal, f"配件物理不兼容: {prof.key} -> {m.item.name}"
                    if prof.key == "spear_68":
                        assert res.base_price >= 50_000
                    if prof.key == "mosin":
                        assert all("基座" not in m.display_name for m in res.mods)
                    if prof.key == "mk47_mutant":
                        assert all("转接器" not in m.display_name for m in res.mods)

    # 3. 若本地存在真实 maps/ 目录，验证 44/44 张高清地图 100% 加载成功且内存受控
    real_maps_dir = repo_root / "maps"
    if real_maps_dir.is_dir():
        app = QApplication.instance() or QApplication([])
        canvas = _MapCanvas()
        canvas.resize(960, 640)
        imgs = [p for p in sorted(real_maps_dir.rglob("*")) if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
        assert len(imgs) >= 40
        for p in imgs:
            assert canvas.load_image(p), f"地图加载失败: {p}"
            assert canvas._pixmap is not None and not canvas._pixmap.isNull()
            decoded_mb = canvas._pixmap.width() * canvas._pixmap.height() * 4 / (1024 * 1024)
            assert decoded_mb <= 115.0, f"解码显存超标 ({decoded_mb:.1f}MB): {p}"
        assert app is not None


def test_v081_assistant_btc_alias_broad_wishlist_and_empty_detail(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tkf_price.overlay.assistant_window import BattleAssistantWindow

    app = QApplication.instance() or QApplication([])
    items = [
        ItemRecord(uid="btc_real", name="实体比特币", short_name="0.2BTC", en_name="Physical Bitcoin", en_short_name="0.2BTC", best_price=318_663),
        ItemRecord(uid="btc_half", name="实体比特币的右半边", short_name="BTC", en_name="Right half of Physical Bitcoin", en_short_name="BTC", best_price=6_302),
        ItemRecord(uid="key316", name="疗养院东楼 316 房间钥匙", short_name="东316", en_name="East wing room 316 key", en_short_name="E316", best_price=24_000),
        ItemRecord(uid="m4", name="柯尔特 M4A1 5.56x45 卡宾枪", short_name="M4A1", en_name="Colt M4A1", en_short_name="M4A1", tags=["gun"], best_price=42_000),
    ]
    # 搜 "btc" 必须把正主 31.8万「实体比特币」排在 6 千块「右半边」之前
    res_btc = search_items_offline(items, "btc")
    assert res_btc and res_btc[0].uid == "btc_real"

    cfg = AppConfig()
    cfg.display.wishlist_items = ["钥匙"]
    db = PriceDatabase(tmp_path / "asst_v081.db")
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-11T00:00:00Z"),
    )
    db.reload()

    win = BattleAssistantWindow(cfg, db, state_file=tmp_path / "ui_state.json")
    # 宽泛规则 "钥匙" 命中东316时，不得一键静默删除 "钥匙"
    win._search_input.setText("东316")
    win._run_search()
    assert win._wishlist_btn.isEnabled() is False
    assert "钥匙" in win._wishlist_btn.text()
    win._toggle_current_wishlist()
    assert win._cfg.display.wishlist_items == ["钥匙"]

    # 查看武器显示改枪按钮，随后搜索空结果必须隐藏该按钮
    win._search_input.setText("M4A1")
    win._run_search()
    assert win._jump_build_btn.isHidden() is False
    win._search_input.setText("zzzz_no_such_item_999")
    win._run_search()
    assert win._jump_build_btn.isHidden() is True
    win.close()
    assert app is not None


def test_v081_win_capture_preserves_foreground_for_own_helper_window() -> None:
    import sys
    from unittest.mock import MagicMock

    if sys.platform != "win32":
        pytest.skip("仅限 Windows 截屏后端")
    from ctypes import wintypes

    from tkf_price.capture.win_capture import WindowsCaptureBackend

    backend = WindowsCaptureBackend.__new__(WindowsCaptureBackend)
    backend.window_title = "EscapeFromTarkov"
    backend._own_pid = 4242
    backend._game_was_fg = False

    game_hwnd = 1001
    own_hwnd = 2002
    chrome_hwnd = 3003
    state = {"fg": game_hwnd, "pid_map": {game_hwnd: 9999, own_hwnd: 4242, chrome_hwnd: 8888}}

    u = MagicMock()
    u.FindWindowW.return_value = game_hwnd
    u.IsWindowVisible.return_value = 1
    u.IsIconic.return_value = 0
    u.GetForegroundWindow.side_effect = lambda: state["fg"]

    def _get_pid(h, p_ptr):
        p_ptr._obj.value = state["pid_map"].get(h, 0)
        return 1

    u.GetWindowThreadProcessId.side_effect = _get_pid

    def _get_client_rect(_h, r_ptr):
        r_ptr._obj.left, r_ptr._obj.top, r_ptr._obj.right, r_ptr._obj.bottom = 0, 0, 1920, 1080
        return 1

    u.GetClientRect.side_effect = _get_client_rect
    u.ClientToScreen.return_value = 1
    backend._user32 = u

    # 1. 游戏前台 -> is_foreground = True
    res1 = backend._find_game_window()
    assert res1 is not None and res1[1].is_foreground is True

    # 2. 游戏前台时呼出本程序 F4/F5 窗 -> 保持 is_foreground = True（不清空 F2 价签！）
    state["fg"] = own_hwnd
    res2 = backend._find_game_window()
    assert res2 is not None and res2[1].is_foreground is True

    # 3. 切到 Chrome -> 立刻失焦并清除 _game_was_fg
    state["fg"] = chrome_hwnd
    res3 = backend._find_game_window()
    assert res3 is not None and res3[1].is_foreground is False

    # 4. 在 Chrome 状态下从托盘点开本程序 F5 窗 -> 保持 is_foreground = False（绝不往浏览器上画悬浮层！）
    state["fg"] = own_hwnd
    res4 = backend._find_game_window()
    assert res4 is not None and res4[1].is_foreground is False
    assert wintypes.DWORD is not None

