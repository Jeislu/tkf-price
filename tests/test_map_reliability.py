"""离线地图验收：角色、楼层、校准、缺块恢复和被动定位。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from tkf_price.config import MapConfig
from tkf_price.overlay import map_viewer, tactical_maps
from tkf_price.overlay.eft_log_watcher import EftLogMapWatcher
from tkf_price.overlay.in_raid_map import MapCalibration, MapHomographyCalibration, ScreenshotCoord
from tkf_price.overlay.tactical_maps import POI_CACHE_VERSION, TacticalPoi, get_tactical_map_by_key


@pytest.fixture
def map_scene(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    for key in ("customs", "factory"):
        spec = get_tactical_map_by_key(key)
        for floor in spec.floors:
            image = tmp_path / f"{key}_{floor.key}_z3.png"
            Image.new("RGB", (900, 600), (25, 42, 55)).save(image)
            image.with_suffix(".meta.json").write_text(json.dumps({
                "crop_crs": spec.crs_bounds(), "width": 900, "height": 600, "complete": True,
            }))
    (tmp_path / "tactical_pois_zh.json").write_text(json.dumps({
        "version": POI_CACHE_VERSION, "saved_at": time.time(), "maps": {"customs": []},
    }))
    shots = tmp_path / "shots"
    shots.mkdir()
    log = tmp_path / "application_000.log"
    log.touch()
    state = SimpleNamespace(clock=100.0, app=app, sent=[], log=log, shots=shots)
    monkeypatch.setattr(map_viewer, "time", SimpleNamespace(monotonic=lambda: state.clock))
    # Any unexpected network request is a failure; all image/POI fixtures are complete.
    monkeypatch.setattr(httpx.Client, "get", lambda *a, **k: pytest.fail("unexpected network request"))
    state.win = map_viewer.MapViewerWindow(
        MapConfig(maps_dir=str(tmp_path / "maps"), screenshots_dir=str(shots), logs_dir=str(tmp_path),
                  auto_show_hud=True),
        cache_dir=tmp_path, state_file=tmp_path / "ui.json",
        game_foreground=lambda: True, request_screenshot=lambda key: state.sent.append(key) or True,
    )
    state.win._pois_by_map["customs"] = [
        TacticalPoi("pmc_extract", "PMC 条件出口", 30, 2, 0, "pmc", True, "需通电"),
        TacticalPoi("scav_extract", "Scav 出口", 10, 2, 0, "scav"),
        TacticalPoi("valuable", "可能出现显卡", 0, 2, 20, detail="显卡 / Graphics card"),
        TacticalPoi("key_door", "203", 0, 5, 20, detail="宿舍 203 钥匙"),
    ]
    state.win._refresh_canvas_pois_for_bundle()
    yield state
    state.win.close()
    app.processEvents()


def test_extract_selection_is_independent_of_layers_and_revalidates_role(map_scene):
    w = map_scene.win
    w.apply_config(replace(w._cfg, read_only=True))
    map_scene.log.write_text("application|Location: bigmap\napplication|GameStarted\n")
    w._poll_eft_logs()
    w.apply_screenshot_coord(ScreenshotCoord(0, 0, 0, 0, 0, 0, 1, 0))
    assert w._canvas._nearest_extract is None  # unconfirmed role/exit gives no guide
    w._raid_role_combo.setCurrentIndex(w._raid_role_combo.findData("pmc"))
    w._raid_exit_combo.setCurrentIndex(w._raid_exit_combo.findText("PMC 条件出口"))
    assert w._canvas._nearest_extract[0].poi.name == "PMC 条件出口"
    assert "PMC" in w._nearest_lbl.toolTip() and "通电" in w._nearest_lbl.toolTip()
    assert "直线" in w._nearest_lbl.toolTip()
    w._on_poi_layer_toggled("pmc_extract", False)
    assert w._raid_role_combo.currentData() == "pmc"
    assert w._canvas._nearest_extract[0].poi.name == "PMC 条件出口"
    w._raid_role_combo.setCurrentIndex(w._raid_role_combo.findData("scav"))
    assert w._canvas._nearest_extract is None
    assert w._raid_exit_combo.findText("PMC 条件出口") == -1


def test_floor_filter_and_target_filter_are_explicit_and_reversible(map_scene):
    w = map_scene.win
    assert {p.poi.kind for p in w._canvas._pois} == {"pmc_extract", "scav_extract", "valuable"}
    w._other_floors_btn.setChecked(True)
    assert any(p.poi.kind == "key_door" and p.floor_hint for p in w._canvas._pois)
    w.set_target_filter({"Graphics card"})
    assert not w._targets_only_btn.isChecked()  # supplied targets do not silently filter
    w._targets_only_btn.setChecked(True)
    assert {p.poi.kind for p in w._canvas._pois} == {"pmc_extract", "scav_extract", "valuable"}
    w.set_target_filter({"不存在的物品"})
    assert {p.poi.kind for p in w._canvas._pois} == {"pmc_extract", "scav_extract"}
    assert "无匹配" in w._target_filter_hint.text()
    w._targets_only_btn.setChecked(False)
    assert any(p.poi.kind == "key_door" for p in w._canvas._pois)


def test_per_map_layers_floor_and_zoom_survive_reopen(map_scene):
    w = map_scene.win
    w._on_poi_layer_toggled("boss", False)
    w._select_floor("2nd")
    w._follow_btn.setChecked(False)
    w._canvas.zoom_by(1.5)
    expected_zoom = w._canvas._scale / w._canvas._fit_scale
    w._remember_map_preferences()
    w.select_category("工厂")
    assert "boss" in w._visible_poi_kinds
    w._on_poi_layer_toggled("valuable", False)
    w.select_category("海关")
    assert "boss" not in w._visible_poi_kinds and "valuable" in w._visible_poi_kinds
    assert w._current_bundle.floor_key == "2nd" and not w._floor_auto_btn.isChecked()
    assert w._canvas._scale / w._canvas._fit_scale == pytest.approx(expected_zoom)
    w.close()
    reopened = map_viewer.MapViewerWindow(w._cfg, state_file=w._state_file, cache_dir=w._tactical_cache_dir)
    try:
        assert "boss" not in reopened._visible_poi_kinds and "valuable" in reopened._visible_poi_kinds
        assert reopened._active_floor_key == "2nd" and not reopened._floor_auto_btn.isChecked()
    finally:
        reopened.close()


@pytest.mark.parametrize("opacity,expected", [(0.3, 30), (1.0, 100), (0.73, 73), (-1, 30), (2, 100)])
def test_map_opacity_uses_the_same_range_as_settings(map_scene, opacity, expected):
    w = map_scene.win
    w.apply_config(replace(w._cfg, opacity=opacity))
    assert w._opacity_slider.minimum() == 30
    assert w._opacity_slider.value() == expected
    assert w.windowOpacity() == pytest.approx(expected / 100, abs=0.005)


@pytest.mark.parametrize("cal", [
    MapCalibration(0, 0, .2, .2, 100, 0, .2, .2),
    MapCalibration(0, 0, .2, .2, 100, 0, .20001, .20001),
    MapCalibration(0, 0, .2, .2, .01, 0, .8, .2),
    MapCalibration(float("nan"), 0, .2, .2, 100, 0, .8, .2),
    MapHomographyCalibration(((0, 0), (100, 0), (200, 0), (300, 0)), ((.1, .1), (.8, .1), (.8, .8), (.1, .8))),
    MapHomographyCalibration(((0, 0), (100, 0), (100, 100), (0, 100)), ((.2, .2), (.2, .2), (.8, .8), (.2, .8))),
])
def test_degenerate_calibration_is_rejected(cal):
    assert not cal.is_valid()


def test_calibration_requires_preview_confirmation_and_cancel_keeps_old(map_scene):
    w = map_scene.win
    w.set_view_mode("local")
    old = MapCalibration(0, 0, .1, .1, 100, 0, .9, .1)
    # Use an explicit local key without depending on bundled map files.
    w._current_map_key = lambda: "local:test"
    w._calibrations["local:test"] = old
    w._start_calibration(2)
    w._cal_pending_world = (0, 0)
    w._on_calibration_canvas_click(.2, .2)
    w._cal_pending_world = (100, 0)
    w._on_calibration_canvas_click(.8, .2)
    assert w._cal_preview is not None and w._calibrations["local:test"] is old
    w._confirm_calibration()
    assert w._calibrations["local:test"] is not old
    saved = w._calibrations["local:test"]
    w._start_calibration(2)
    w._cal_pending_world = (0, 0)
    w._on_calibration_canvas_click(.3, .3)
    w.select_category("工厂")
    assert w._cal_preview is None and w._cal_stage == 0 and w._calibrations["local:test"] is saved


def test_read_only_mode_and_passive_test_never_send_or_delete(map_scene):
    w = map_scene.win
    w.apply_config(replace(w._cfg, read_only=True, auto_clean_screenshots=True))
    with map_scene.log.open("a") as stream:
        stream.write("application|Location: bigmap\napplication|GameStarted\n")
    w._poll_eft_logs()
    assert not map_scene.sent and w.raid_session["live"]
    states = []
    w.position_test_status.connect(lambda text, running: states.append((text, running)))
    w.start_position_test(replace(w._cfg, screenshot_hotkey=""))
    assert w._position_test is not None and states[-1][1]
    path = map_scene.shots / "2026-12-14[14-11]_42, 2, -98_0, 0, 0, 1_15 (0).png"
    path.write_bytes(b"user screenshot")
    w._poll_eft_logs()
    assert "定位成功" in states[-1][0] and not states[-1][1]
    w._poll_tarkov_screenshots()
    assert w._last_coord.x == 42 and path.read_bytes() == b"user screenshot" and not map_scene.sent
    # Switch from active capture with an unanswered request into read-only.
    w.apply_config(replace(w._cfg, read_only=False))
    map_scene.clock += 5
    w._poll_eft_logs()
    assert map_scene.sent == ["PrtScr"] and w._missed_shots == 1
    w.apply_config(replace(w._cfg, read_only=True))
    assert w._missed_shots == 0 and not w._capture_timed_out()
    assert not w._send_screenshot_key("PrtScr")
    map_scene.sent.clear()
    map_scene.clock += 600
    w._poll_eft_logs()
    assert not map_scene.sent and "过期" in w._hud_time.text()
    assert w._canvas._position_stale and w._canvas._nearest_extract is None
    with map_scene.log.open("a") as stream:
        stream.write("application|GameStopped\n")
    w._poll_eft_logs()
    assert w._last_coord is None and not w.raid_session["in_raid"]


def test_failed_tiles_retry_only_missing_and_never_publish_incomplete(tmp_path, monkeypatch):
    spec = replace(get_tactical_map_by_key("customs"), stitch_zoom=1, tile_size=64,
                   transform=(.1, 32, .1, 32), bounds=((-150, -150), (150, 150)))
    buf = BytesIO()
    Image.new("RGBA", (64, 64), (40, 50, 60, 255)).save(buf, format="PNG")
    requests = []
    fail = {"value": True}

    def get(client, url):
        requests.append(url)
        code = 503 if fail["value"] and len(requests) > 1 else 200
        return httpx.Response(code, content=buf.getvalue(), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", get)
    with pytest.raises(RuntimeError, match="缺"):
        tactical_maps.ensure_tactical_map_bundle(spec, tmp_path)
    assert not (tmp_path / "customs_main_z1.meta.json").exists()
    attempted = len(requests)
    assert attempted > 1
    fail["value"] = False
    requests.clear()
    bundle = tactical_maps.ensure_tactical_map_bundle(spec, tmp_path)
    assert len(requests) == attempted - 1 and bundle.complete
    assert json.loads(bundle.image_path.with_suffix(".meta.json").read_text())["complete"] is True
    requests.clear()
    assert tactical_maps.ensure_tactical_map_bundle(spec, tmp_path).complete and not requests


def test_same_session_rotation_without_start_keeps_the_session(tmp_path):
    folder = tmp_path / "log_2026.12.14_11-00-00"
    folder.mkdir()
    app = folder / "application_000.log"
    app.touch()
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    app.write_text("application|Location: bigmap\napplication|GameStarted\n")
    watcher.poll()
    serial = watcher.raid_serial
    (folder / "application_001.log").write_text("info|heartbeat\n")
    assert watcher.poll() is None
    assert watcher.in_raid and watcher.live_raid and watcher.raid_serial == serial


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("next_token,next_key", [("Woods", "woods"), ("bigmap", "customs")])
def test_cross_source_timestamps_keep_newer_raid_alive(tmp_path, batched, next_token, next_key):
    folder = tmp_path / "log_2026.12.14_11-00-00"
    folder.mkdir()
    app = folder / "application_000.log"
    aux = folder / "output.log"
    app.touch()
    aux.touch()
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    app.write_text("2026-12-14 11:00:01|application|Location: bigmap\n2026-12-14 11:00:02|application|GameStarted\n")
    watcher.poll()
    aux.write_text("2026-12-14 11:01:00|EFT.NetworkGame`1:GameStopping()\n")
    if not batched:
        watcher.poll()
    with app.open("a") as stream:
        stream.write(f"2026-12-14 11:02:00.200|application|Location: {next_token}\n2026-12-14 11:02:01|application|GameStarted\n")
    event = watcher.poll()
    assert event.spec.key == next_key and watcher.live_raid
    assert watcher.raid_serial == 2


def test_read_only_button_saves_and_resumes_configured_five_second_timer(map_scene, tmp_path):
    from tkf_price.config import AppConfig, load_config, save_config

    w = map_scene.win
    changes = []
    config_file = tmp_path / "config.yaml"

    def save(enabled):
        changes.append(enabled)
        save_config(AppConfig(maps=replace(w._cfg, read_only=enabled)), config_file)

    w._on_read_only_changed = save
    w._missed_shots = 2
    w._read_only_btn.click()
    assert w._cfg.read_only and changes == [True] and w._missed_shots == 0
    assert load_config(config_file).maps.read_only
    assert not w._send_screenshot_key("PrtScr") and not map_scene.sent
    map_scene.log.write_text("application|Location: bigmap\napplication|GameStarted\n")
    w._poll_eft_logs()
    assert not map_scene.sent
    w._read_only_btn.click()
    assert not w._cfg.read_only and changes == [True, False]
    assert not load_config(config_file).maps.read_only
    assert w._cfg.auto_screenshot_interval == 5
    map_scene.clock += 4.999
    w._poll_eft_logs()
    assert not map_scene.sent
    map_scene.clock += .001
    w._poll_eft_logs()
    assert map_scene.sent == ["PrtScr"]


def test_active_timer_preserves_all_user_screenshot_bytes_with_legacy_cleanup(map_scene):
    w = map_scene.win
    # Legacy in-memory values must be harmless even before configuration reload.
    w._cfg.auto_clean_screenshots = True
    old = map_scene.shots / "2026-12-14[14-10]_20, 2, -90_0, 0, 0, 1_15 (0).png"
    old.write_bytes(b"old user screenshot")
    os.utime(old, (1, 1))
    ordinary = map_scene.shots / "memory.png"
    ordinary.write_bytes(b"manual screenshot without coordinates")
    map_scene.log.write_text("application|Location: bigmap\napplication|GameStarted\n")
    w._poll_eft_logs()
    assert map_scene.sent == ["PrtScr"]
    manual = map_scene.shots / "2026-12-14[14-11]_42, 2, -98_0, 0, 0, 1_15 (0).png"
    manual.write_bytes(b"new manual coordinate screenshot")
    expected = {path: path.read_bytes() for path in (old, ordinary, manual)}
    w._poll_tarkov_screenshots()
    assert w._last_coord.x == 42
    map_scene.clock += 5
    w._poll_eft_logs()
    assert map_scene.sent == ["PrtScr", "PrtScr"]
    assert all(path.read_bytes() == content for path, content in expected.items())


def test_unknown_session_never_draws_confirmed_exit_guidance(map_scene):
    w = map_scene.win
    w._raid_role_combo.setCurrentIndex(w._raid_role_combo.findData("pmc"))
    w._raid_exit_combo.setCurrentIndex(w._raid_exit_combo.findText("PMC 条件出口"))
    w.apply_screenshot_coord(ScreenshotCoord(0, 0, 0, 0, 0, 0, 1, 0))
    assert w._canvas._nearest_extract is None and "战局未确认" in w._nearest_lbl.toolTip()
    assert not map_scene.sent


def test_shared_legend_shapes_clusters_and_edge_hazards(map_scene):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap

    w = map_scene.win
    images = []
    for kind in ("pmc_extract", "scav_extract", "hazard", "key_door", "valuable"):
        pixmap = QPixmap(24, 24)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        map_viewer._MapCanvas._paint_poi_badge(painter, QPointF(12, 12), 8, kind, QColor("white"), QFont())
        painter.end()
        images.append(pixmap.toImage().convertToFormat(QImage.Format.Format_Grayscale8))
    assert all(a != b for i, a in enumerate(images) for b in images[i + 1:])
    spec = w._current_bundle.spec
    w._pois_by_map[spec.key] = [
        TacticalPoi("valuable", "候选 A", 0, 2, 0),
        TacticalPoi("valuable", "候选 B", 0, 2, 0),
        TacticalPoi("hazard", "边界危险", 100000, 2, 100000),
    ]
    w._refresh_canvas_pois_for_bundle()
    w.show()
    map_scene.app.processEvents()
    assert not w._canvas.grab().isNull()
    groups = w._canvas._poi_pins
    assert any(len(points) == 2 for _, points in groups)
    hazard = next((point for point, group in groups if group[0].poi.kind == "hazard"), None)
    assert hazard is not None and w._canvas.rect().contains(hazard.toPoint())


def test_local_variant_switch_cancels_preview_without_overwriting_either_map(map_scene):
    w = map_scene.win
    folder = w._cfg.resolved_maps_dir() / "海关"
    folder.mkdir(parents=True)
    for name in ("A", "B"):
        Image.new("RGB", (800, 600), (30, 40, 50)).save(folder / f"海关-{name}.png")
    w.reload_catalog()
    w.set_view_mode("local")
    assert w._variant_combo.count() == 2
    first_key = w._current_map_key()
    old = MapCalibration(0, 0, .1, .1, 100, 0, .9, .1)
    w._calibrations[first_key] = old
    w._start_calibration(2)
    w._cal_pending_world = (0, 0)
    w._on_calibration_canvas_click(.2, .2)
    w._cal_pending_world = (100, 0)
    w._on_calibration_canvas_click(.8, .2)
    assert w._cal_preview is not None
    w._variant_combo.setCurrentIndex(1)
    second_key = w._current_map_key()
    assert second_key != first_key
    assert w._cal_preview is None and w._cal_stage == 0 and not w._cal_confirm_btn.isVisible()
    w._confirm_calibration()
    assert w._calibrations[first_key] is old and second_key not in w._calibrations


def test_different_log_start_in_same_directory_invalidates_the_previous_raid(tmp_path):
    first = tmp_path / "2026.12.14_11-00-00 application_000.log"
    first.touch()
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    first.write_text("application|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.live_raid
    newer = tmp_path / "2026.12.14_12-00-00 application_000.log"
    newer.write_text("info|heartbeat\n")
    assert watcher.poll() is None and not watcher.in_raid and not watcher.live_raid
    with newer.open("a") as stream:
        stream.write("application|GameStarted\n")
    assert watcher.poll() is None and not watcher.live_raid
    with newer.open("a") as stream:
        stream.write("application|Location: Woods\napplication|GameStarted\n")
    event = watcher.poll()
    assert event is not None and event.spec.key == "woods"
    assert watcher.live_raid and watcher.raid_serial == 2


def test_copied_rotation_backlog_cannot_activate_historical_game_start(tmp_path):
    folder = tmp_path / "log_2026.12.14_11-00-00"
    folder.mkdir()
    first = folder / "2026.12.14_11-00-00 application_000.log"
    first.write_text("application|Location: bigmap\n")
    watcher = EftLogMapWatcher(str(tmp_path))
    assert watcher.poll() is not None and not watcher.live_raid
    rotated = folder / "2026.12.14_11-00-00 application_001.log"
    rotated.write_text("info|heartbeat\n" * 40000 + "application|GameStarted\n")
    assert watcher.poll() is None and not watcher.live_raid
    assert watcher.poll() is None and not watcher.live_raid
    with rotated.open("a") as stream:
        stream.write("application|GameStarted\n")
    assert watcher.poll() is None and watcher.live_raid and watcher.raid_serial == 1


@pytest.mark.parametrize("role", ["pmc", "scav"])
def test_shared_extract_can_be_selected_and_projected_for_both_roles(map_scene, role):
    w = map_scene.win
    w.apply_config(replace(w._cfg, read_only=True))
    map_scene.log.write_text("application|Location: bigmap\napplication|GameStarted\n")
    w._poll_eft_logs()
    shared = TacticalPoi("pmc_extract", "共享出口", 50, 2, 0, "shared", detail="PMC/Scav 共享撤离")
    w._pois_by_map["customs"].append(shared)
    w._raid_role_combo.setCurrentIndex(w._raid_role_combo.findData(role))
    index = w._raid_exit_combo.findText("共享出口")
    assert index > 0
    w._raid_exit_combo.setCurrentIndex(index)
    w.apply_screenshot_coord(ScreenshotCoord(0, 2, 0, 0, 0, 0, 1, 0))
    selected, distance = w._canvas._nearest_extract
    assert selected.poi is shared and distance == pytest.approx(50)
    assert "共享" in w._nearest_lbl.toolTip()
    from tkf_price.overlay.tactical_maps import find_nearest_extract

    nearest = find_nearest_extract([shared], 0, 0, prefer_pmc=role == "pmc")
    assert nearest is not None and nearest[0] is shared and nearest[1] == pytest.approx(50)


def test_unidentified_root_rotation_does_not_preserve_live_or_replay_prefix(tmp_path):
    first = tmp_path / "application_000.log"
    first.touch()
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    first.write_text("application|Location: bigmap\napplication|GameStarted\n")
    assert watcher.poll() is not None and watcher.live_raid
    newer = tmp_path / "application_001.log"
    newer.write_text("application|Location: bigmap\napplication|GameStarted\n")
    watcher.poll()
    assert not watcher.live_raid
    with newer.open("a") as stream:
        stream.write("application|Location: Woods\napplication|GameStarted\n")
    event = watcher.poll()
    assert event is not None and event.spec.key == "woods" and watcher.live_raid


@pytest.mark.parametrize("nested", [False, True])
def test_rotation_when_directory_timestamps_are_unchanged(tmp_path, monkeypatch, nested):
    from tkf_price.overlay import eft_log_watcher

    monkeypatch.setattr(eft_log_watcher, "monotonic", lambda: 100.0)
    folder = tmp_path / "log_2026.12.14_11-00-00" if nested else tmp_path
    folder.mkdir(exist_ok=True)
    first = folder / "application_000.log"
    first.touch()
    watcher = EftLogMapWatcher(str(tmp_path))
    watcher.poll()
    start = "application|Location: bigmap\napplication|GameStarted\n"
    first.write_text(start)
    watcher.poll()
    assert watcher.live_raid and watcher.raid_serial == 1
    before = folder.stat()
    rotated = folder / "application_001.log"
    rotated.write_text(start)
    # 文件系统可能在同一个时钟刻度内创建多个文件，目录修改时间相同。
    os.utime(rotated, ns=(first.stat().st_atime_ns, first.stat().st_mtime_ns))
    os.utime(folder, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert folder.stat().st_mtime_ns == before.st_mtime_ns
    event = watcher.poll()
    # 有明确会话的正常分卷可以继续本局，根目录来源不明时必须停止。
    assert watcher.live_raid is nested
    if nested:
        assert event is None and watcher.raid_serial == 1
    with rotated.open("a") as stream:
        stream.write("application|GameStopped\n")
    watcher.poll()
    assert not watcher.in_raid and not watcher.live_raid
    with rotated.open("a") as stream:
        stream.write("application|Location: Woods\napplication|GameStarted\n")
    event = watcher.poll()
    assert event and event.spec.key == "woods" and watcher.live_raid


@pytest.mark.parametrize("query,matched", [("Graphics card", True), ("不存在的目标", False)])
@pytest.mark.parametrize("mode", ["tactical", "local"])
def test_show_target_pois_opens_full_map_and_preserves_default_targets(map_scene, query, matched, mode):
    w = map_scene.win
    w.set_target_filter({"宿舍 203 钥匙"})
    w._other_floors_btn.setChecked(True)
    w.set_view_mode(mode)
    w.show()
    w.set_hud_locked(True)
    w.show_target_pois({query})
    map_scene.app.processEvents()
    assert w.isVisible() and not w.is_hud_locked and w.view_mode == "tactical"
    assert w._targets_only_btn.isChecked() and w._drawer.isVisible()
    assert any(point.poi.kind == "valuable" for point in w._canvas._pois) == matched
    assert not any(point.poi.kind == "key_door" for point in w._canvas._pois)
    assert ("无匹配" in w._target_filter_hint.text()) == (not matched)
    if matched:
        assert "可能出现" in w._target_filter_hint.text()
    w._targets_only_btn.setChecked(False)
    w._targets_only_btn.setChecked(True)
    assert any(point.poi.kind == "key_door" for point in w._canvas._pois)
    assert not any(point.poi.kind == "valuable" for point in w._canvas._pois)
    assert not map_scene.sent


def test_finishing_focused_goal_reveals_the_other_targets(map_scene):
    w = map_scene.win
    w._other_floors_btn.setChecked(True)
    w.set_target_filter({"Graphics card", "宿舍 203 钥匙"})
    w.show_target_pois({"Graphics card"})
    assert "graphics card" in w._target_filter_hint.text().casefold()
    assert any(p.poi.kind == "valuable" for p in w._canvas._pois)
    assert not any(p.poi.kind == "key_door" for p in w._canvas._pois)
    w.set_target_filter({"宿舍 203 钥匙"})
    assert w._targets_only_btn.isChecked()
    assert not any(p.poi.kind == "valuable" for p in w._canvas._pois)
    assert any(p.poi.kind == "key_door" for p in w._canvas._pois)


def test_new_watcher_must_not_reuse_a_history_group(map_scene):
    w = map_scene.win
    w.apply_config(replace(w._cfg, read_only=True))
    groups = []
    for _ in range(2):
        with map_scene.log.open("a") as stream:
            stream.write("application|Location: bigmap\napplication|GameStarted\n")
        w._poll_eft_logs()
        assert w.raid_session["live"]
        groups.append(w.raid_session["serial"])
        w.apply_config(replace(w._cfg, enabled=False))
        w.apply_config(replace(w._cfg, enabled=True))
    assert 0 < groups[0] < groups[1]
    assert not map_scene.sent


@pytest.mark.parametrize("height", [-8.6, 10.48])
def test_terrain_elevation_never_hides_boundary_or_exits_with_floor_filter(map_scene, height):
    w = map_scene.win
    pois = [
        TacticalPoi(kind, kind, 0, height, i * 10)
        for i, kind in enumerate(("hazard", "pmc_extract", "scav_extract", "transit", "key_door", "valuable"))
    ]
    w._pois_by_map["customs"] = pois
    w._refresh_canvas_pois_for_bundle()
    assert {p.poi.kind for p in w._canvas._pois} == {"hazard", "pmc_extract", "scav_extract", "transit"}
    assert not any(p.floor_hint for p in w._canvas._pois)
    w._other_floors_btn.setChecked(True)
    assert {p.poi.kind for p in w._canvas._pois if p.floor_hint} == {"key_door", "valuable"}


@pytest.mark.parametrize("size", [280, 360, 520])
def test_hud_gives_one_action_and_keeps_distance_before_long_names(map_scene, size):
    w = map_scene.win

    def check_footer():
        w._refresh_status()
        map_scene.app.processEvents()
        for label in (w._hud_exit, w._hud_time):
            assert label.isVisible()
            assert label.fontMetrics().horizontalAdvance(label.text()) <= label.contentsRect().width()
            assert label.fontMetrics().height() <= label.contentsRect().height()
        assert not w._hud_exit.geometry().intersects(w._hud_time.geometry())

    w.apply_config(replace(w._cfg, hud_size=size, read_only=True, screenshot_hotkey="F8"))
    w.set_hud_locked(True)
    w.show()
    map_scene.app.processEvents()
    check_footer()
    assert w.width() == size and "战局未确认" in w._hud_exit.text()
    assert "只读" in w._hud_time.text() and "…" not in w._hud_exit.text()
    map_scene.log.write_text("application|Location: bigmap\napplication|GameStarted\n")
    w._poll_eft_logs()
    assert w._log_watcher.live_raid
    w.apply_screenshot_coord(ScreenshotCoord(0, 0, 0, 0, 0, 0, 1, 0))
    check_footer()
    assert "角色" in w._hud_exit.text() and "…" not in w._hud_exit.text()
    name = "很长的本局自选测试出口名称不应挤掉距离信息"
    w._pois_by_map["customs"].append(TacticalPoi("pmc_extract", name, 50, 0, 0, "pmc", True, "确认通电"))
    w._refresh_canvas_pois_for_bundle()
    w._raid_role_combo.setCurrentIndex(w._raid_role_combo.findData("pmc"))
    check_footer()
    assert "出口" in w._hud_exit.text() and "…" not in w._hud_exit.text()
    w._raid_exit_combo.setCurrentIndex(w._raid_exit_combo.findText(name))
    check_footer()
    assert "50 m" in w._hud_exit.text()
    assert name in w._hud_exit.toolTip() and "确认通电" in w._hud_exit.toolTip()
    assert "50 m" in w._raid_exit_hint.text()
    map_scene.clock += 31
    check_footer()
    assert "过期" in w._hud_time.text() and "F8" in w._hud_exit.text()
    assert "50 m" not in w._raid_exit_hint.text() + w._hud_exit.toolTip() + w._nearest_lbl.toolTip()
    assert not map_scene.sent and w._canvas._nearest_extract is None


def test_hud_keeps_action_and_status_when_wide_font_needs_two_rows(map_scene):
    from PySide6.QtGui import QFont

    w = map_scene.win
    w.apply_config(replace(w._cfg, hud_size=280, read_only=True, hotkey="F10", screenshot_hotkey="F8"))
    w.set_hud_locked(True)
    w.show()
    map_scene.app.processEvents()
    map_scene.log.write_text("application|Location: bigmap\napplication|GameStarted\n")
    w._poll_eft_logs()
    w.apply_screenshot_coord(ScreenshotCoord(0, 0, 0, 0, 0, 0, 1, 0))
    w._refresh_status()
    map_scene.app.processEvents()
    font = w._hud_exit.font()
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 16)
    w._hud_exit.setFont(font)
    for size in (280, 520, 280):
        # 第一次换行只有文本宽度变化，不能依赖窗口缩放或下一次计时器刷新来修正高度。
        if w.width() != size:
            w.apply_config(replace(w._cfg, hud_size=size))
        w._refresh_status()
        map_scene.app.processEvents()
        action, status = w._hud_exit, w._hud_time
        assert w.width() == size
        assert "角色" in action.text() and "…" not in action.text()
        assert "只读" in status.text() and "F10" in status.text()
        assert not action.geometry().intersects(status.geometry())
        for label in (action, status):
            assert label.isVisible()
            assert label.fontMetrics().horizontalAdvance(label.text()) <= label.contentsRect().width()
            assert label.fontMetrics().height() <= label.contentsRect().height()
        if size == 280:
            assert action.geometry().bottom() < status.geometry().top()
        else:
            assert action.geometry().right() < status.geometry().left()
    assert not map_scene.sent


def test_hud_expired_prompt_fits_on_first_refresh_without_resizing(map_scene):
    from PySide6.QtGui import QFont

    w = map_scene.win
    w.apply_config(replace(w._cfg, hud_size=280, read_only=True, screenshot_hotkey="PrtScr"))
    w.set_hud_locked(True)
    w.show()
    map_scene.log.write_text("application|Location: bigmap\napplication|GameStarted\n")
    w._poll_eft_logs()
    font = w._hud_exit.font()
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 9)
    w._hud_exit.setFont(font)
    w.apply_screenshot_coord(ScreenshotCoord(0, 0, 0, 0, 0, 0, 1, 0))
    w._refresh_status()
    map_scene.app.processEvents()
    assert "角色" in w._hud_exit.text()

    map_scene.clock += 31
    w._refresh_status()
    map_scene.app.processEvents()
    assert "PrtScr" in w._hud_exit.text() and "过期" in w._hud_time.text()
    assert w.width() == 280 and not map_scene.sent
    assert not w._hud_exit.geometry().intersects(w._hud_time.geometry())
    for label in (w._hud_exit, w._hud_time):
        assert label.isVisible()
        assert label.fontMetrics().height() <= label.contentsRect().height()
        assert label.fontMetrics().horizontalAdvance(label.text()) <= label.contentsRect().width()
