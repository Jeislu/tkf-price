"""v0.5.0 战局实用功能回归测试：单格价值/区域总价、任务/藏身处角标、悬浮地图查阅器、图形化设置窗口。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tkf_price.config import AppConfig, DisplayConfig, MapConfig, load_config, save_config
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import build_overlay_tag, compute_region_summaries
from tkf_price.data.tarkov_api import CURRENCY_UIDS, SyncPayload, TarkovApiClient
from tkf_price.models import (
    GridCellBox,
    ItemRecord,
    OverlayTag,
    PriceSource,
    RecognitionResult,
    ValueTier,
)
from tkf_price.overlay.annotator import render_tags_on_bgr
from tkf_price.overlay.map_viewer import discover_map_catalog


def _ensure_qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_per_slot_price_display_and_tiering() -> None:
    """单格价值模式：多格显示 X/格，1x1 保持紧凑，支持按单格价值划分四档稀有度。"""
    big_junk = ItemRecord(
        uid="big_armor",
        name="大件护甲",
        short_name="大甲",
        slots=6,
        width=3,
        height=2,
        best_price=120_000,  # 总价 12万(紫)，单格 2万(白)
        best_source=PriceSource.TRADER,
    )
    small_gem = ItemRecord(
        uid="ledx",
        name="LEDX",
        short_name="LEDX",
        slots=1,
        width=1,
        height=1,
        best_price=550_000,
        best_source=PriceSource.FLEA,
    )

    cfg_per_slot = DisplayConfig(price_display_mode="per_slot", tier_by_per_slot=True)
    tag_big = build_overlay_tag(
        RecognitionResult(
            cell=GridCellBox(x=100, y=100, w=189, h=126, cols=3, rows=2),
            item=big_junk,
            confidence=0.92,
            is_low_confidence=False,
            matched_via="icon+ocr",
        ),
        cfg_per_slot,
    )
    assert tag_big is not None
    assert tag_big.slots == 6
    assert tag_big.per_slot_price == 20_000
    assert tag_big.price == 120_000
    assert tag_big.price_text == "2万/格"
    assert tag_big.tier == ValueTier.WHITE

    # 1x1 格不重复追加 "/格"
    tag_1x1 = build_overlay_tag(
        RecognitionResult(
            cell=GridCellBox(x=300, y=100, w=63, h=63, cols=1, rows=1),
            item=small_gem,
            confidence=0.95,
            is_low_confidence=False,
            matched_via="icon+ocr",
        ),
        cfg_per_slot,
    )
    assert tag_1x1 is not None
    assert tag_1x1.price_text == "55万"
    assert tag_1x1.tier == ValueTier.RED


def test_compute_region_summaries_nested_and_filtering() -> None:
    """区域总价汇总：顶层小弹窗优先归属防重复计入底层仓库，过滤单格装备槽与检视窗卡片。"""
    regions = [
        (1000, 100, 630, 800, 10, 12),  # 底层大仓库
        (1100, 200, 260, 260, 4, 4),  # 顶层打开的背包弹窗（嵌套于仓库区域内）
        (100, 100, 126, 126, 2, 2),  # 左侧单个装备槽（仅 1 件物品，不应输出汇总条）
    ]
    tags = [
        # 弹窗内 2 件物品：总计 30万
        OverlayTag(
            x=1110, y=210, w=63, h=63, price=100_000, price_text="10万",
            tier=ValueTier.PURPLE, source=PriceSource.FLEA, badge_text="市",
            is_low_confidence=False, matched_via="icon+ocr", slots=1, per_slot_price=100_000,
        ),
        OverlayTag(
            x=1180, y=210, w=126, h=63, price=200_000, price_text="20万",
            tier=ValueTier.PURPLE, source=PriceSource.FLEA, badge_text="市",
            is_low_confidence=False, matched_via="icon+ocr", slots=2, per_slot_price=100_000,
        ),
        # 仓库弹窗外 2 件物品：总计 60万
        OverlayTag(
            x=1010, y=600, w=63, h=63, price=500_000, price_text="50万",
            tier=ValueTier.RED, source=PriceSource.FLEA, badge_text="市",
            is_low_confidence=False, matched_via="icon+ocr", slots=1, per_slot_price=500_000,
        ),
        OverlayTag(
            x=1080, y=600, w=63, h=63, price=100_000, price_text="10万",
            tier=ValueTier.PURPLE, source=PriceSource.TRADER, badge_text="商",
            is_low_confidence=False, matched_via="icon+ocr", slots=1, per_slot_price=100_000,
        ),
        # 左侧单件装备（仅 1 件，应跳过）
        OverlayTag(
            x=100, y=100, w=126, h=126, price=80_000, price_text="8万",
            tier=ValueTier.BLUE, source=PriceSource.TRADER, badge_text="商",
            is_low_confidence=False, matched_via="icon", slots=4, per_slot_price=20_000,
        ),
        # 武器检视窗卡片（必须排除，避免重复计入）
        OverlayTag(
            x=1050, y=500, w=400, h=200, price=999_999, price_text="100万",
            tier=ValueTier.RED, source=PriceSource.FLEA, badge_text="市",
            is_low_confidence=False, matched_via="inspect_weapon", slots=10, per_slot_price=100_000,
        ),
    ]

    cfg = DisplayConfig(show_region_totals=True, price_display_mode="total")
    summaries = compute_region_summaries(tags, regions, cfg)
    assert len(summaries) == 2
    by_x = {s.x: s for s in summaries}
    assert by_x[1100].total_price == 300_000
    assert by_x[1100].item_count == 2
    assert by_x[1100].total_slots == 3
    assert by_x[1100].label == "总计 30万 · 2件"
    assert by_x[1000].total_price == 600_000
    assert by_x[1000].item_count == 2
    assert by_x[1000].tier == ValueTier.RED

    # per_slot 模式下汇总条包含均价
    cfg_ps = DisplayConfig(show_region_totals=True, price_display_mode="per_slot")
    summaries_ps = compute_region_summaries(tags, regions, cfg_ps)
    by_x_ps = {s.x: s for s in summaries_ps}
    assert "均10万/格" in by_x_ps[1100].label

    # 关闭汇总开关返回空
    assert compute_region_summaries(tags, regions, DisplayConfig(show_region_totals=False)) == []


def test_parse_item_requirements_tasks_and_hideout() -> None:
    """静态任务与藏身处 JSON 解析：同任务 find+give 不重复计数、跳过货币与超长通配列表。"""
    rub_uid = next(iter(CURRENCY_UIDS))
    tasks_raw = {
        "t1": {
            "id": "t1",
            "objectives": [
                {"type": "findItem", "items": ["ledx"], "count": 2, "foundInRaid": True},
                {"type": "giveItem", "items": ["ledx"], "count": 2, "foundInRaid": True},
                {"type": "giveItem", "items": ["gpu"], "count": 3, "foundInRaid": False},
                # >8 种宽泛通配目标应跳过
                {"type": "giveItem", "items": [f"junk_{i}" for i in range(12)], "count": 5, "foundInRaid": True},
                {"type": "giveItem", "items": [rub_uid], "count": 50000, "foundInRaid": False},
            ],
        },
        "t2": {
            "id": "t2",
            "objectives": [
                {"type": "giveItem", "items": ["ledx"], "count": 1, "foundInRaid": True},
            ],
        },
    }
    hideout_raw = {
        "st1": {
            "id": "st1",
            "levels": [
                {
                    "level": 1,
                    "itemRequirements": [
                        {"item": "bolts", "count": 5, "attributes": {"foundInRaid": False}},
                        {"item": "ledx", "count": 1, "attributes": {"foundInRaid": True}},
                        {"item": rub_uid, "count": 400000, "attributes": {"foundInRaid": False}},
                    ],
                },
                {
                    "level": 2,
                    "itemRequirements": [
                        {
                            "item": "bolts",
                            "count": 10,
                            "attributes": [{"name": "foundInRaid", "value": "true"}],
                        }
                    ],
                },
            ],
        }
    }

    parsed = TarkovApiClient._parse_item_requirements(tasks_raw, hideout_raw)
    assert rub_uid not in parsed
    assert "junk_0" not in parsed
    # ledx: t1(2 FIR, 不重复) + t2(1 FIR) = 3; hideout 1 FIR
    assert parsed["ledx"] == (3, 3, 1, 1)
    # gpu: 0 FIR, 3 total
    assert parsed["gpu"] == (0, 3, 0, 0)
    # bolts: 0 quest, 10 hideout FIR, 15 hideout total
    assert parsed["bolts"] == (0, 0, 10, 15)


def test_price_db_item_requirements_persistence_and_badges(tmp_path: Path) -> None:
    """SQLite 任务/藏身处需求表按模式持久化、旧库独立补全与角标开关控制。"""
    db = PriceDatabase(tmp_path / "prices.db", mode="pve")
    items = [
        ItemRecord(uid="ledx", name="LEDX", short_name="LEDX", best_price=600_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="gpu", name="显卡", short_name="显卡", best_price=400_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="bolts", name="螺丝", short_name="螺丝", best_price=25_000, best_source=PriceSource.FLEA),
    ]
    db.save_sync_payload(
        SyncPayload(
            items=items,
            source_endpoint="json_cdn:pve",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-11T00:00:00Z",
        ),
        mode="pve",
    )
    assert db.has_item_requirements("pve") is False

    # 模拟旧库零重拉物价独立补全需求表
    saved_n = db.save_item_requirements(
        {
            "ledx": (3, 3, 1, 1),
            "gpu": (0, 30, 0, 0),
            "bolts": (0, 0, 0, 63),
        },
        mode="pve",
    )
    assert saved_n == 3
    assert db.has_item_requirements("pve") is True
    assert db.has_item_requirements("pvp") is False

    ledx = db.get("ledx")
    gpu = db.get("gpu")
    bolts = db.get("bolts")
    assert ledx is not None and ledx.quest_fir_count == 3 and ledx.hideout_total_count == 1
    assert gpu is not None and gpu.quest_fir_count == 0 and gpu.quest_total_count == 30
    assert bolts is not None and bolts.hideout_total_count == 63

    cell = GridCellBox(x=20, y=30, w=63, h=63, cols=1, rows=1)
    # 默认配置: quest_fir_only=True, hideout_fir_only=False
    cfg_default = DisplayConfig()
    t_ledx = build_overlay_tag(
        RecognitionResult(cell=cell, item=ledx, confidence=0.95, is_low_confidence=False, matched_via="icon+ocr"),
        cfg_default,
    )
    t_gpu = build_overlay_tag(
        RecognitionResult(cell=cell, item=gpu, confidence=0.95, is_low_confidence=False, matched_via="icon+ocr"),
        cfg_default,
    )
    t_bolts = build_overlay_tag(
        RecognitionResult(cell=cell, item=bolts, confidence=0.95, is_low_confidence=False, matched_via="icon+ocr"),
        cfg_default,
    )
    assert t_ledx is not None and t_ledx.need_quest is True and t_ledx.need_hideout is True
    assert t_gpu is not None and t_gpu.need_quest is False and t_gpu.need_hideout is False
    assert t_bolts is not None and t_bolts.need_quest is False and t_bolts.need_hideout is True

    # 关闭 quest_fir_only -> gpu 显示「任」；开启 hideout_fir_only -> bolts 不显示「藏」
    cfg_alt = DisplayConfig(quest_fir_only=False, hideout_fir_only=True)
    t_gpu2 = build_overlay_tag(
        RecognitionResult(cell=cell, item=gpu, confidence=0.95, is_low_confidence=False, matched_via="icon+ocr"),
        cfg_alt,
    )
    t_bolts2 = build_overlay_tag(
        RecognitionResult(cell=cell, item=bolts, confidence=0.95, is_low_confidence=False, matched_via="icon+ocr"),
        cfg_alt,
    )
    assert t_gpu2 is not None and t_gpu2.need_quest is True
    assert t_bolts2 is not None and t_bolts2.need_hideout is False


def test_annotator_renders_badges_and_region_summaries() -> None:
    """无头离线渲染器能够正确绘制左上角「任/藏」角标与区域总价汇总条。"""
    frame = np.zeros((320, 480, 3), dtype=np.uint8)
    cfg = DisplayConfig()
    tags = [
        OverlayTag(
            x=60, y=80, w=63, h=63, price=580_000, price_text="58万",
            tier=ValueTier.RED, source=PriceSource.FLEA, badge_text="市",
            is_low_confidence=False, matched_via="icon+ocr",
            slots=1, per_slot_price=580_000, need_quest=True, need_hideout=True,
        ),
        OverlayTag(
            x=130, y=80, w=63, h=63, price=50_000, price_text="5万",
            tier=ValueTier.BLUE, source=PriceSource.TRADER, badge_text="商",
            is_low_confidence=False, matched_via="icon+ocr",
            slots=1, per_slot_price=50_000, need_quest=False, need_hideout=True,
        ),
    ]
    summaries = compute_region_summaries(tags, [(56, 76, 200, 140, 3, 2)], cfg)
    assert len(summaries) == 1
    rendered = render_tags_on_bgr(frame, tags, cfg, cell_px=63.0, region_summaries=summaries)
    assert rendered.shape == frame.shape
    # 左上角微角标区域应有非零绘制像素
    assert int(rendered[82:96, 62:96].sum()) > 0
    # 区域上方汇总条应有非零绘制像素
    assert int(rendered[50:74, 56:180].sum()) > 0


def test_discover_map_catalog_ordering_and_bundled_maps(tmp_path: Path) -> None:
    """地图目录扫描按塔科夫标准顺序排序、精简变体标题，并可识别随附 44 张中文地图。"""
    for folder, fname in [
        ("自定义图", "自定义-路线.png"),
        ("海关", "海关-3D中文地图.png"),
        ("海关", "海关-宿舍楼钥匙图.jpg"),
        ("中心区", "中心区-2D地图.png"),
        ("任务指南", "全商人任务流程图.jpg"),
    ]:
        p = tmp_path / folder / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), color=(30, 40, 50)).save(p)

    cats = discover_map_catalog(tmp_path)
    assert [c.name for c in cats] == ["中心区", "海关", "任务指南", "自定义图"]
    customs = next(c for c in cats if c.name == "海关")
    assert [e.title for e in customs.entries] == ["3D中文地图", "宿舍楼钥匙图"]

    # 若仓库内存在随附 maps/ 目录，验证全部 11 分类 44 张地图均可发现
    repo_maps = Path(__file__).resolve().parents[1] / "maps"
    if repo_maps.exists():
        bundled = discover_map_catalog(repo_maps)
        assert len(bundled) == 11
        assert sum(len(c.entries) for c in bundled) == 44


def test_map_viewer_window_offscreen_smoke_and_state(tmp_path: Path) -> None:
    """悬浮地图窗口可正常加载、切换分类与持久化上次所选地图及透明度。"""
    _ensure_qapp()
    from tkf_price.overlay.map_viewer import MapViewerWindow

    maps_dir = tmp_path / "maps"
    for cat, fname, col in [
        ("海关", "海关-3D图.png", (40, 80, 120)),
        ("实验室", "实验室-多层图.png", (120, 40, 60)),
    ]:
        p = maps_dir / cat / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (320, 200), color=col).save(p)

    state_file = tmp_path / "ui_state.json"
    cfg = MapConfig(enabled=True, hotkey="F4", maps_dir=str(maps_dir), opacity=0.88)
    win = MapViewerWindow(cfg, state_file=state_file)
    try:
        assert len(win._categories) == 2
        assert win._current_category == "海关"
        win.select_category("实验室")
        assert win._current_category == "实验室"
        assert state_file.exists()
        win._canvas.zoom_by(1.5)
        assert win._canvas._scale > win._canvas._fit_scale
        win._canvas.fit_to_view()
    finally:
        win.close()

    # 重建实例后应自动恢复上次查阅的“实验室”地图
    win2 = MapViewerWindow(cfg, state_file=state_file)
    try:
        assert win2._current_category == "实验室"
    finally:
        win2.close()


def test_config_save_load_and_settings_dialog_roundtrip(tmp_path: Path) -> None:
    """save_config / load_config 完整往返，且 SettingsDialog 校验冲突并即时保存热生效。"""
    _ensure_qapp()
    from tkf_price.overlay.settings_dialog import SettingsDialog

    cfg_path = tmp_path / "config.yaml"
    init_cfg = AppConfig()
    init_cfg.game.mode = "pvp"
    init_cfg.display.price_display_mode = "per_slot"
    init_cfg.display.tier_by_per_slot = True
    init_cfg.display.show_region_totals = False
    init_cfg.display.quest_fir_only = False
    init_cfg.display.hideout_fir_only = True
    init_cfg.maps.hotkey = "F5"
    init_cfg.maps.opacity = 0.80
    save_config(init_cfg, cfg_path)

    reloaded = load_config(cfg_path)
    assert reloaded.game.mode == "pvp"
    assert reloaded.display.price_display_mode == "per_slot"
    assert reloaded.display.tier_by_per_slot is True
    assert reloaded.display.show_region_totals is False
    assert reloaded.display.quest_fir_only is False
    assert reloaded.display.hideout_fir_only is True
    assert reloaded.maps.hotkey == "F5"
    assert abs(reloaded.maps.opacity - 0.80) < 1e-6

    saved_capture: list[AppConfig] = []
    dlg = SettingsDialog(
        cfg=reloaded,
        config_file=cfg_path,
        on_saved=lambda c: saved_capture.append(c),
    )
    try:
        # 验证快捷键冲突校验
        bad_cfg = dlg.build_config()
        bad_cfg.maps.hotkey = bad_cfg.vision.scan_hotkey
        assert dlg.validate_config(bad_cfg) is not None

        # 验证阈值非递增校验
        bad_tier = dlg.build_config()
        bad_tier.display.tiers.blue_min = 200_000
        bad_tier.display.tiers.purple_min = 100_000
        assert dlg.validate_config(bad_tier) is not None

        # 修改表单并触发保存
        dlg._region_totals_cb.setChecked(True)
        dlg._deduct_fee_cb.setChecked(True)
        dlg._intel_spin.setValue(3)
        dlg._blue_spin.setValue(25_000)
        dlg._purple_spin.setValue(90_000)
        dlg._red_spin.setValue(450_000)
        dlg._on_save_clicked()

        assert len(saved_capture) == 1
        assert saved_capture[0].display.show_region_totals is True
        assert saved_capture[0].data.flea_deduct_fee is True
        assert saved_capture[0].data.intel_center_level == 3

        disk_cfg = load_config(cfg_path)
        assert disk_cfg.display.tiers.blue_min == 25_000
        assert disk_cfg.display.tiers.purple_min == 90_000
        assert disk_cfg.display.tiers.red_min == 450_000
        assert disk_cfg.data.intel_center_level == 3
    finally:
        dlg.close()


def test_windows_capture_map_hotkey_registration() -> None:
    """Windows 截屏后端正确注册与热切换地图快捷键（F4 -> F5 -> 禁用）。"""
    if sys.platform != "win32":
        return
    from tkf_price.capture.win_capture import VK_MAP, WindowsCaptureBackend

    cap = WindowsCaptureBackend(manual_hotkey="F2", clear_hotkey="F3", map_hotkey="F4")
    try:
        assert cap.vk_code == VK_MAP["F2"]
        assert cap.clear_vk_code == VK_MAP["F3"]
        assert cap.map_vk_code == VK_MAP["F4"]

        cap.set_hotkeys("F2", "F3", "F5")
        assert cap.map_vk_code == VK_MAP["F5"]

        cap.set_hotkeys("F2", "F3", "")
        assert cap.map_vk_code == 0
    finally:
        cap.close()
