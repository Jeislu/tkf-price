"""v0.9.0 回归测试：高颜值 2D 零校准战术地图引擎、官方中文 POI 投影、3D 四点透视单应性、EFT 日志自动切图与新版 F4 界面。"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from PIL import Image

from tkf_price.config import MapConfig
from tkf_price.overlay.eft_log_watcher import (
    EftLogMapWatcher,
    parse_map_from_log_line,
)
from tkf_price.overlay.in_raid_map import (
    MapHomographyCalibration,
    parse_tarkov_screenshot_coords,
)
from tkf_price.overlay.tactical_maps import (
    POI_CACHE_VERSION,
    TACTICAL_MAPS,
    TacticalPoi,
    find_nearest_extract,
    get_tactical_map_by_category,
    get_tactical_map_by_key,
    get_tactical_map_by_log_name,
)


def test_tactical_map_specs_projection_and_heading_rotation() -> None:
    assert len(TACTICAL_MAPS) == 10
    for name_zh in ("中心区", "工厂", "海关", "森林", "海岸线", "立交桥", "储备站", "灯塔", "实验室", "塔科夫街区"):
        spec = get_tactical_map_by_category(name_zh)
        assert spec is not None
        assert get_tactical_map_by_key(spec.key) is spec
        # 边界中点必须严格落在归一化画面中央 (0.5, 0.5)
        mx = (spec.bounds[0][0] + spec.bounds[1][0]) * 0.5
        mz = (spec.bounds[0][1] + spec.bounds[1][1]) * 0.5
        u, v = spec.world_to_uv(mx, mz)
        assert abs(u - 0.5) < 1e-6 and abs(v - 0.5) < 1e-6

    # 验证旋转角与 tarkov.dev 官方完全一致：
    # 海关 (rot=180): 世界正北 (0°) 指向画面正下 (180°)
    customs = get_tactical_map_by_key("customs")
    assert customs is not None
    assert abs(customs.map_heading_deg(0.0) - 180.0) < 1e-4
    assert abs(customs.map_heading_deg(90.0) - 270.0) < 1e-4

    # 工厂 (rot=90): 世界正北 (0°) 指向画面正左 (270°)
    factory = get_tactical_map_by_key("factory")
    assert factory is not None
    assert abs(factory.map_heading_deg(0.0) - 270.0) < 1e-4
    assert factory.detect_floor_key(-3.0) == "tunnels"
    assert factory.detect_floor_key(4.5) == "2nd"
    assert factory.detect_floor_key(7.5) == "3rd"

    # 实验室 (rot=270): 世界正北 (0°) 指向画面正右 (90°)
    labs = get_tactical_map_by_key("the-lab")
    assert labs is not None
    assert abs(labs.map_heading_deg(0.0) - 90.0) < 1e-4
    assert labs.detect_floor_key(-3.5) == "technical"
    assert labs.detect_floor_key(5.0) == "2nd"

    # 最近撤离点距离计算
    pois = [
        TacticalPoi("pmc_extract", "ZB-1011", x=600.0, y=0.0, z=-100.0, faction="pmc"),
        TacticalPoi("pmc_extract", "十字路口", x=-330.0, y=0.0, z=-80.0, faction="pmc"),
        TacticalPoi("scav_extract", "老加油站", x=310.0, y=0.0, z=-170.0, faction="scav"),
    ]
    near = find_nearest_extract(pois, world_x=500.0, world_z=-100.0, prefer_pmc=True)
    assert near is not None
    assert near[0].name == "ZB-1011"
    assert abs(near[1] - 100.0) < 1e-3


def test_homography_4pt_calibration_for_3d_maps() -> None:
    # 模拟 3D 斜视角梯形透视映射（上窄下宽、水平斜切）
    wpts = ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0))
    upts = ((0.20, 0.80), (0.80, 0.78), (0.70, 0.25), (0.30, 0.27))
    cal = MapHomographyCalibration(world_pts=wpts, uv_pts=upts, aspect=1.778)
    assert cal.is_valid()
    for (wx, wz), (eu, ev) in zip(wpts, upts, strict=True):
        uv = cal.world_to_uv(wx, wz)
        assert uv is not None
        assert math.hypot(uv[0] - eu, uv[1] - ev) < 1e-4
    # 中心点应稳稳落在梯形内部
    center = cal.world_to_uv(50.0, 50.0)
    assert center is not None
    assert 0.42 < center[0] < 0.58 and 0.45 < center[1] < 0.62

    # 往返序列化无损
    rt = MapHomographyCalibration.from_dict(cal.to_dict())
    assert rt is not None and rt.is_valid()

    # 退化共线点必须拒绝
    bad = MapHomographyCalibration(
        world_pts=((0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0)),
        uv_pts=((0.1, 0.1), (0.2, 0.1), (0.3, 0.1), (0.4, 0.1)),
    )
    assert bad.is_valid() is False


def test_eft_log_watcher_parses_all_maps_and_tails_incrementally(tmp_path: Path) -> None:
    # 覆盖全部 10 大地图官方日志行格式
    samples = [
        ("2026-12-13 11:00:01|application|Location: bigmap, raidId: 1", "海关"),
        ("2026-12-13 11:00:02|application|Location: Sandbox_high", "中心区"),
        ("2026-12-13 11:00:03|application|scene preset path: maps/TarkovStreets_preset.bundle", "塔科夫街区"),
        ("2026-12-13 11:00:04|application|TRACE-NetworkGameCreate RezervBase", "储备站"),
        ("2026-12-13 11:00:05|application|Location: laboratory", "实验室"),
        ("2026-12-13 11:00:06|application|Location: factory4_night", "工厂"),
        ("2026-12-13 11:00:07|application|Location: Woods", "森林"),
        ("2026-12-13 11:00:08|application|Location: Shoreline", "海岸线"),
        ("2026-12-13 11:00:09|application|Location: Interchange", "立交桥"),
        ("2026-12-13 11:00:10|application|Location: Lighthouse", "灯塔"),
    ]
    for line, expected_zh in samples:
        parsed = parse_map_from_log_line(line)
        assert parsed is not None, f"未能解析日志行: {line}"
        assert parsed[0].category_zh == expected_zh

    assert get_tactical_map_by_log_name("unknown_xyz") is None

    # 增量 tail 测试（同一文件追加 + 切换到更新的会话目录）
    logs_root = tmp_path / "Logs"
    sess1 = logs_root / "log_2026.12.13_11-00-00"
    sess1.mkdir(parents=True)
    log1 = sess1 / "2026.12.13_11-00-00 application_000.log"
    log1.write_text("info|init\ninfo|Location: bigmap\n", encoding="utf-8")

    watcher = EftLogMapWatcher(str(logs_root))
    ev0 = watcher.poll()
    assert ev0 is not None and ev0.spec.category_zh == "海关"
    # 无新行不重复触发
    assert watcher.poll() is None

    # 追加进新地图（储备站）
    with log1.open("a", encoding="utf-8") as f:
        f.write("info|Location: RezervBase\n")
    ev1 = watcher.poll()
    assert ev1 is not None and ev1.spec.category_zh == "储备站"
    assert watcher.poll() is None


def test_qt_v090_tactical_2d_zero_calibration_svg_and_log_autoswitch(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tkf_price.overlay.map_viewer import MapViewerWindow

    app = QApplication.instance() or QApplication([])

    # 预置离线缓存（零网络依赖）：海关 2D 卫星底图 + 街区矢量 SVG + 官方中文 POI
    cache_dir = tmp_path / "maps_cache" / "tactical"
    cache_dir.mkdir(parents=True)
    customs_spec = get_tactical_map_by_key("customs")
    assert customs_spec is not None
    Image.new("RGB", (1024, 640), (22, 34, 28)).save(cache_dir / "customs_main_z3.png")
    (cache_dir / "customs_main_z3.meta.json").write_text(
        json.dumps({"crop_crs": list(customs_spec.crs_bounds()), "width": 1024, "height": 640, "complete": True}),
        encoding="utf-8",
    )
    (cache_dir / "streets-of-tarkov.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 800">'
        '<rect width="600" height="800" fill="#111827"/>'
        '<rect x="120" y="100" width="360" height="600" fill="#334155"/>'
        "</svg>",
        encoding="utf-8",
    )
    (cache_dir / "tactical_pois_zh.json").write_text(
        json.dumps(
            {
                "version": POI_CACHE_VERSION,
                "saved_at": time.time(),
                "maps": {
                    "customs": [
                        {"kind": "pmc_extract", "name": "ZB-1011", "x": 620.0, "y": 2.0, "z": -130.0, "faction": "pmc"},
                        {"kind": "switch", "name": "ZB-013 电源拉闸", "x": 352.0, "y": 2.6, "z": -40.8},
                    ],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 本地 3D 图目录 + 模拟 EFT 日志目录
    maps_root = tmp_path / "maps"
    (maps_root / "海关").mkdir(parents=True)
    img_3d = maps_root / "海关" / "海关-3D测试图.png"
    Image.new("RGB", (1280, 720), (30, 35, 45)).save(img_3d)

    logs_dir = tmp_path / "Logs" / "log_test"
    logs_dir.mkdir(parents=True)
    log_file = logs_dir / "2026.12.13 application_000.log"
    log_file.write_text("info|Location: bigmap\n", encoding="utf-8")

    mcfg = MapConfig(
        maps_dir=str(maps_root),
        logs_dir=str(tmp_path / "Logs"),
        prefer_tactical_2d=True,
        auto_switch_from_logs=True,
        hotkey="F4",
    )
    win = MapViewerWindow(mcfg, state_file=tmp_path / "ui_state.json", cache_dir=cache_dir)
    win.resize(1120, 720)

    # 1. 切入 2D 战术图模式 -> 零校准直接加载海关底图 + 官方中文 POI
    win.set_view_mode("tactical")
    assert win.view_mode == "tactical"
    assert win._current_bundle is not None and win._current_bundle.spec.key == "customs"
    assert len(win._canvas._pois) == 2

    # 2. 无需任何手动校准，收到 PrtScr 坐标立刻落点、画视野扇形、并自动算出到 ZB-1011 距离
    coord = parse_tarkov_screenshot_coords("2026-12-13[12-00]_420.0, 2.0, -130.0_0.0, 0.0, 0.0, 1.0_15.0 (0).png")
    assert coord is not None
    with log_file.open("a", encoding="utf-8") as f:
        f.write("application|Location: bigmap\napplication|GameStarted\n")
    win._poll_eft_logs()
    win._raid_role_combo.setCurrentIndex(win._raid_role_combo.findData("pmc"))
    win._raid_exit_combo.setCurrentIndex(win._raid_exit_combo.findText("ZB-1011"))
    win.apply_screenshot_coord(coord)
    assert win._canvas._player_pos_uv is not None
    assert win._canvas._nearest_extract is not None
    assert win._canvas._nearest_extract[0].poi.name == "ZB-1011"
    assert abs(win._canvas._nearest_extract[1] - 200.0) < 1.0
    assert "ZB-1011" in win._nearest_lbl.text()

    # 3. 切到塔科夫街区 -> SVG 矢量渲染成功
    win.select_category("塔科夫街区")
    assert win._current_bundle is not None and win._current_bundle.spec.key == "streets-of-tarkov"
    assert win._canvas._pixmap is not None and not win._canvas._pixmap.isNull()

    # 4. EFT 官方日志追加新战局 -> 自动切图回海关！
    win._poll_eft_logs()  # prime
    with log_file.open("a", encoding="utf-8") as f:
        f.write("application|GameStopped\ninfo|Location: bigmap\napplication|GameStarted\n")
    win._poll_eft_logs()
    assert win._current_category == "海关" and win._log_watcher.raid_serial == 2
    assert "自动跟图" in win._auto_log_badge.text()

    # 5. 切回本地 3D 图模式测试 4 点透视校准持久化
    win.set_view_mode("local")
    assert win.view_mode == "local"
    win._cal4_btn.setChecked(True)
    pts_w = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    pts_uv = [(0.2, 0.8), (0.8, 0.78), (0.7, 0.25), (0.3, 0.27)]
    for (wx, wz), (u, v) in zip(pts_w, pts_uv, strict=True):
        c = parse_tarkov_screenshot_coords(f"2026-12-13[12-01]_{wx}, 1.0, {wz}_0.0, 0.0, 0.0, 1.0_15.0 (0).png")
        assert c is not None
        win.apply_screenshot_coord(c)
        win._on_calibration_canvas_click(u, v)
    assert win._cal_preview is not None and img_3d.name not in win._calibrations
    win._confirm_calibration()
    assert isinstance(win._calibrations.get(img_3d.name), MapHomographyCalibration)
    assert "校准完成" in win._canvas._banner_text

    # 6. 离屏完整绘制冒烟（确认新 UI 与雷达层零绘制异常）
    win.set_view_mode("tactical")
    win.apply_screenshot_coord(coord)
    shot = win.grab()
    assert not shot.isNull() and shot.width() > 600
    win.close()
    assert app is not None
