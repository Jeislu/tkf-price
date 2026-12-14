"""离线验证地图在游戏前台、进出局、手动查看和异步切层之间的行为。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from tkf_price.capture.win_capture import WindowsCaptureBackend
from tkf_price.config import AppConfig, MapConfig, load_config
from tkf_price.overlay import map_viewer
from tkf_price.overlay.in_raid_map import ScreenshotCoord
from tkf_price.overlay.tactical_maps import POI_CACHE_VERSION, get_tactical_map_by_key


@pytest.fixture
def scene(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    for key in ("customs", "factory"):
        spec = get_tactical_map_by_key(key)
        for floor in spec.floors:
            path = tmp_path / f"{key}_{floor.key}_z3.png"
            Image.new("RGB", (900, 600), (25, 42, 55)).save(path)
            path.with_suffix(".meta.json").write_text(
                json.dumps({"crop_crs": spec.crs_bounds(), "width": 900, "height": 600, "complete": True})
            )
    (tmp_path / "tactical_pois_zh.json").write_text(
        json.dumps(
            {
                "version": POI_CACHE_VERSION,
                "saved_at": time.time(),
                "maps": {
                    "customs": [{"kind": "pmc_extract", "name": "岸边", "x": 10, "y": 2, "z": 10}],
                }
            }
        )
    )
    shots = tmp_path / "shots"
    shots.mkdir()
    log = tmp_path / "application_000.log"
    log.write_text("application|Location: bigmap\napplication|GameStarted\n")
    world = SimpleNamespace(active=False, clock=100.0, sent=[], keys=[], shots=shots, app=app)
    monkeypatch.setattr(map_viewer, "time", SimpleNamespace(monotonic=lambda: world.clock))

    def write(lines):
        with log.open("a", encoding="utf8") as out:
            out.write(lines + "\n")
        world.win._poll_eft_logs()
        app.processEvents()

    def request(key):
        world.keys.append(key)
        world.sent.append(world.clock)
        return True

    world.write = write
    world.win = map_viewer.MapViewerWindow(
        MapConfig(
            maps_dir=str(tmp_path / "maps"), screenshots_dir=str(shots), logs_dir=str(tmp_path),
            auto_show_hud=True,
        ),
        cache_dir=tmp_path,
        state_file=tmp_path / "ui.json",
        game_foreground=lambda: world.active,
        request_screenshot=request,
    )
    yield world
    world.win.close()
    app.processEvents()


def test_raid_focus_timer_and_same_map_next_raid(scene):
    from PySide6.QtCore import Qt

    w = scene.win
    scene.active = True
    scene.write("application|Location: bigmap, raidId: A\napplication|GameStarting")
    assert not scene.sent and not w.isVisible()  # 包括历史进局和倒计时
    scene.active = False
    scene.write("application|GameStarted")
    assert not scene.sent and not w.isVisible()
    scene.active = True
    scene.write("application|tick")
    assert w.isVisible() and w.is_hud_locked and scene.sent == [100]
    assert w.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert w.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    scene.clock += 4
    scene.write("application|Location: bigmap, raidId: A")
    assert scene.sent == [100]
    scene.active = False
    scene.clock += 2
    scene.write("application|tick")
    assert not w.isVisible() and scene.sent == [100]
    scene.active = True
    scene.write("application|tick")
    assert w.isVisible() and w.is_hud_locked and scene.sent == [100, 106]
    w._raid_role_combo.setCurrentIndex(w._raid_role_combo.findData("pmc"))
    w._raid_exit_combo.setCurrentIndex(w._raid_exit_combo.findText("岸边"))
    path = scene.shots / "2026-12-14[14-10]_10, 2, -90_0, 0, 0, 1_15 (0).png"
    path.touch()
    (scene.shots / "unrelated.png").touch()
    w._poll_tarkov_screenshots()
    assert path.exists() and w._canvas._nearest_extract[1] == pytest.approx(100)
    assert "岸边" in w._hud_exit.text() and "100 m" in w._hud_exit.text()
    assert w._last_coord is not None
    scene.clock += 16
    scene.write("application|GameStopped")
    assert not w.isVisible() and len(scene.sent) == 2
    assert w._last_coord is None and w._canvas._nearest_extract is None and not w._player_trail_uv
    late = scene.shots / "2026-12-14[14-11]_40, 2, -80_0, 0, 0, 1_15 (0).png"
    late.touch()
    os.utime(late, (path.stat().st_mtime + 10,) * 2)
    w._poll_tarkov_screenshots()
    assert w._last_coord is None and late.exists() and w._canvas._nearest_extract is None
    scene.write("application|Location: bigmap, raidId: B\napplication|GameStarted")
    assert w.isVisible() and w.is_hud_locked and len(scene.sent) == 3
    w._poll_tarkov_screenshots()
    assert w._canvas._player_pos_uv is None
    w.toggle_visible()
    scene.clock += 17
    scene.write("application|tick")
    assert not w.is_hud_locked and len(scene.sent) == 3
    w.toggle_visible()
    scene.write("application|Location: bigmap, raidId: B")
    assert not w.isVisible() and len(scene.sent) == 3


@pytest.fixture
def manual_scene(scene):
    """本轮默认；原 scene 显式选用进局自动显示，继续覆盖保存的旧偏好。"""
    scene.win.apply_config(replace(scene.win._cfg, auto_show_hud=False))
    return scene


def test_default_hotkey_opens_nonactivating_hud_and_updates_coordinates(manual_scene, monkeypatch):
    from PySide6.QtCore import Qt

    from tkf_price.main import TarkovPriceApp

    scene = manual_scene
    w = scene.win
    runtime = SimpleNamespace(cfg=AppConfig(maps=w._cfg), map_viewer=w)
    activate = Mock()
    monkeypatch.setattr(w, "activateWindow", activate)
    monkeypatch.setattr(w, "raise_", activate)
    scene.active = True
    scene.write("application|Location: bigmap, raidId: A\napplication|GameStarting")
    scene.write("application|GameStarted")
    assert not w.isVisible() and not scene.sent
    TarkovPriceApp._on_map_toggle_requested(runtime, True)
    assert w.isVisible() and w.is_hud_locked and scene.sent == [100]
    assert w.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert w.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    activate.assert_not_called()
    first = scene.shots / "2026-12-14[14-10]_10, 2, -90_0, 0, 0, 1_15 (0).png"
    first.touch()
    w._poll_tarkov_screenshots()
    assert w._last_coord.x == 10 and w._canvas._player_pos_uv is not None
    scene.clock = 104.999
    scene.write("tick")
    assert scene.sent == [100]
    scene.clock = 105
    scene.write("tick")
    assert scene.sent == [100, 105]
    second = scene.shots / "2026-12-14[14-11]_20, 2, -80_0, 0, 0, 1_15 (0).png"
    second.touch()
    os.utime(second, (first.stat().st_mtime + 10,) * 2)
    w._poll_tarkov_screenshots()
    assert w._last_coord.x == 20 and first.exists() and second.exists()
    TarkovPriceApp._on_map_toggle_requested(runtime, True)
    assert w.isVisible() and not w.is_hud_locked
    TarkovPriceApp._on_map_toggle_requested(runtime, False)
    scene.clock = 110
    scene.write("tick")
    assert not w.isVisible() and scene.sent == [100, 105]


@pytest.mark.parametrize("interruption", ["background", "pause"])
def test_manually_opened_hud_resumes_only_in_same_raid(manual_scene, interruption):
    scene = manual_scene
    w = scene.win
    scene.active = True
    scene.write("application|Location: bigmap, raidId: A\napplication|GameStarted")
    w.toggle_visible(prefer_hud=True)
    assert scene.sent == [100]
    if interruption == "background":
        scene.active = False
    else:
        w.set_paused(True)
    scene.clock = 105
    scene.write("tick")
    assert not w.isVisible() and scene.sent == [100]
    scene.active = True
    w.set_paused(False)
    scene.write("tick")
    assert w.isVisible() and w.is_hud_locked and scene.sent == [100, 105]
    # 展开后 M 回小图；Esc 关闭后同局轮询不能再次弹出。
    w.toggle_visible(prefer_hud=True)
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.keyClick(w, Qt.Key.Key_M)
    assert w.is_hud_locked
    w.toggle_visible(prefer_hud=True)
    QTest.keyClick(w, Qt.Key.Key_Escape)
    scene.clock += 5
    scene.write("tick")
    assert not w.isVisible() and scene.sent == [100, 105]


@pytest.mark.parametrize("end_first", [False, True])
@pytest.mark.parametrize("next_map", ["bigmap", "factory4_day"])
def test_manual_hud_does_not_carry_into_another_raid(manual_scene, end_first, next_map):
    scene = manual_scene
    w = scene.win
    scene.active = True
    scene.write("application|Location: bigmap, raidId: A\napplication|GameStarted")
    w.toggle_visible(prefer_hud=True)
    previous = w.raid_session["serial"]
    w.apply_screenshot_coord(ScreenshotCoord(10, 2, 5, 0, 0, 0, 1, 0))
    if end_first:
        scene.write("application|GameStopped")
        assert not w.isVisible() and w._last_coord is None
    scene.clock += 5
    scene.write(f"application|Location: {next_map}, raidId: B\napplication|GameStarted")
    assert w.raid_session["serial"] > previous
    assert not w.isVisible() and w._last_coord is None and scene.sent == [100]
    scene.write("tick")
    assert not w.isVisible() and scene.sent == [100]
    w.toggle_visible(prefer_hud=True)
    assert w.isVisible() and w.is_hud_locked and scene.sent == [100, 105]


@pytest.mark.parametrize("end_first", [False, True])
def test_late_unanswered_capture_cannot_locate_the_next_raid(manual_scene, end_first):
    scene = manual_scene
    w = scene.win
    scene.active = True
    scene.write("application|Location: bigmap, raidId: A\napplication|GameStarted")
    assert w.toggle_visible(prefer_hud=True)
    if end_first:
        scene.write("application|GameStopped")
    scene.clock = 101
    scene.write("application|Location: factory4_day, raidId: B\napplication|GameStarted")
    assert not w.isVisible() and scene.sent == [100]
    assert w.toggle_visible(prefer_hud=True)
    late = scene.shots / "2026-12-14[14-10]_10, 2, -90_0, 0, 0, 1_15 (0).png"
    late.touch()
    w._poll_tarkov_screenshots()
    assert w._last_coord is None and not w._player_trail_uv and scene.sent == [100]
    scene.clock = 108
    scene.write("tick")
    w._poll_tarkov_screenshots()
    assert scene.sent == [100, 108] and w._last_coord is None
    fresh = scene.shots / "2026-12-14[14-11]_20, 2, -80_0, 0, 0, 1_15 (0).png"
    fresh.touch()
    os.utime(fresh, (late.stat().st_mtime + 10,) * 2)
    w._poll_tarkov_screenshots()
    assert w._last_coord.x == 20 and fresh.exists() and late.exists()


def test_rapid_close_reopen_does_not_reset_capture_deadline(manual_scene):
    scene = manual_scene
    w = scene.win
    scene.active = True
    scene.write("application|Location: bigmap\napplication|GameStarted")
    for _ in range(4):
        assert w.toggle_visible(prefer_hud=True)
        assert w.toggle_visible(prefer_hud=True)
        assert not w.toggle_visible(prefer_hud=True)
    assert scene.sent == [100]
    scene.clock = 104.999
    w.toggle_visible(prefer_hud=True)
    assert scene.sent == [100]
    scene.clock = 105
    scene.write("tick")
    assert scene.sent == [100, 105]


@pytest.mark.parametrize("setting,value", [
    ("read_only", True), ("auto_screenshot_interval", 0),
    ("auto_track_screenshots", False), ("auto_switch_from_logs", False),
    ("enabled", False), ("screenshot_hotkey", ""),
])
def test_hotkey_preserves_capture_opt_outs(manual_scene, setting, value):
    scene = manual_scene
    w = scene.win
    scene.active = True
    w.apply_config(replace(w._cfg, **{setting: value}))
    scene.write("application|Location: bigmap\napplication|GameStarted")
    w.toggle_visible(prefer_hud=True)
    scene.clock += 30
    scene.write("tick")
    assert not scene.sent
    if setting == "enabled":
        assert not w.isVisible()
    elif setting == "auto_switch_from_logs":
        assert w.isVisible() and not w.is_hud_locked
    else:
        assert w.isVisible() and w.is_hud_locked


def test_hotkey_uses_saved_screenshot_binding_and_honors_live_focus(manual_scene):
    scene = manual_scene
    w = scene.win
    w.apply_config(replace(w._cfg, screenshot_hotkey="F8"))
    scene.write("application|Location: bigmap\napplication|GameStarted")
    assert not w.toggle_visible(prefer_hud=True)
    scene.active = True
    w.set_paused(True)
    assert not w.toggle_visible(prefer_hud=True) and not scene.sent
    w.set_paused(False)
    assert w.toggle_visible(prefer_hud=True)
    assert scene.keys == ["F8"]


def test_unconfirmed_raid_and_tray_keep_manual_full_map(manual_scene):
    from tkf_price.main import TarkovPriceApp

    scene = manual_scene
    w = scene.win
    runtime = SimpleNamespace(cfg=AppConfig(maps=w._cfg), map_viewer=w)
    scene.active = True
    # 构造时已存在的历史 GameStarted 不授权自动定位。
    assert not w.raid_session["live"]
    TarkovPriceApp._on_map_toggle_requested(runtime, True)
    assert w.isVisible() and not w.is_hud_locked and not scene.sent
    w.hide()
    scene.write("application|Location: bigmap\napplication|GameStarted")
    TarkovPriceApp._on_toggle_map_from_tray(runtime)
    assert w.isVisible() and not w.is_hud_locked and not scene.sent


def test_hud_opened_before_a_confirmed_raid_is_not_carried_forward(manual_scene):
    scene = manual_scene
    w = scene.win
    scene.active = True
    w.toggle_visible(prefer_hud=True)
    w.set_hud_locked(True)
    assert w.isVisible() and w.is_hud_locked and not scene.sent
    scene.write("application|Location: bigmap, raidId: A\napplication|GameStarted")
    assert not w.isVisible() and not scene.sent


@pytest.mark.parametrize("suspended", [False, True])
def test_disabling_raid_entry_opt_in_cancels_existing_display_intent(scene, suspended):
    w = scene.win
    scene.active = True
    scene.write("application|Location: bigmap\napplication|GameStarted")
    assert scene.sent == [100]
    if suspended:
        scene.active = False
        scene.write("tick")
    w.apply_config(replace(w._cfg, auto_show_hud=False))
    assert not w.isVisible()
    scene.active = True
    scene.clock += 5
    scene.write("tick")
    assert not w.isVisible() and scene.sent == [100]


def test_queued_hotkey_does_not_activate_full_map_after_game_loses_focus(manual_scene, monkeypatch):
    from tkf_price.main import TarkovPriceApp

    scene = manual_scene
    w = scene.win
    runtime = SimpleNamespace(cfg=AppConfig(maps=w._cfg), map_viewer=w)
    scene.active = True
    scene.write("application|Location: bigmap, raidId: A\napplication|GameStarted")
    TarkovPriceApp._on_map_toggle_requested(runtime, True)
    assert w.isVisible() and w.is_hud_locked
    scene.active = False
    activate = Mock()
    monkeypatch.setattr(w, "activateWindow", activate)
    monkeypatch.setattr(w, "raise_", activate)
    TarkovPriceApp._on_map_toggle_requested(runtime, True)
    assert not w.isVisible() and scene.sent == [100]
    activate.assert_not_called()
    scene.active = True
    scene.write("tick")
    assert w.isVisible() and w.is_hud_locked and scene.sent == [100]
    activate.assert_not_called()


def test_focus_lost_while_hotkey_opens_never_falls_back_to_activating_map(manual_scene, monkeypatch):
    scene = manual_scene
    w = scene.win
    scene.active = True
    scene.write("application|Location: bigmap\napplication|GameStarted")
    # 第一次入口检查在前台；日志轮询与后续检查时已切到其他应用。
    monkeypatch.setattr(w, "_game_foreground", Mock(side_effect=[True, False, False]))
    activate = Mock()
    monkeypatch.setattr(w, "activateWindow", activate)
    monkeypatch.setattr(w, "raise_", activate)
    assert not w.toggle_visible(prefer_hud=True)
    assert not w.isVisible() and not scene.sent
    activate.assert_not_called()


@pytest.mark.parametrize("setting,value", [("read_only", True), ("auto_screenshot_interval", 0)])
def test_manual_hud_stays_visible_when_stopping_location_updates(manual_scene, setting, value):
    scene = manual_scene
    w = scene.win
    scene.active = True
    scene.write("application|Location: bigmap\napplication|GameStarted")
    w.toggle_visible(prefer_hud=True)
    assert scene.sent == [100]
    w.apply_config(replace(w._cfg, **{setting: value}))
    scene.clock += 5
    scene.write("tick")
    assert w.isVisible() and w.is_hud_locked and scene.sent == [100]


def test_paused_unanswered_and_disabled_capture(scene):
    scene.active = True
    w = scene.win
    scene.write("application|Location: bigmap\napplication|GameStarted")
    for _ in range(5):
        scene.clock += 16
        scene.write("info")
    assert len(scene.sent) == 3 and "暂停" in w._hud_time.text()
    w.apply_screenshot_coord(ScreenshotCoord(123, 1, 0, 0, 0, 0, 1, 0))
    scene.clock += 16
    scene.write("info")
    assert len(scene.sent) == 4
    w.set_paused(True)
    scene.clock += 16
    scene.write("info")
    assert len(scene.sent) == 4 and not w.isVisible()
    w.set_paused(False)
    w.apply_config(replace(w._cfg, auto_screenshot_interval=0))
    scene.clock += 60
    scene.write("info")
    assert len(scene.sent) == 4 and w.is_hud_locked
    w.apply_config(replace(w._cfg, enabled=False))
    assert (
        not w._ss_poll_timer.isActive() and not w._log_poll_timer.isActive() and not w.isVisible()
    )
    w.apply_config(replace(w._cfg, enabled=True, auto_screenshot_interval=15))
    scene.write("info")
    assert not w.isVisible() and len(scene.sent) == 4


def test_floor_manual_override_hud_center_and_restored_pan(scene):
    from PySide6.QtCore import QPointF

    w = scene.win
    c = w._canvas
    scene.active = True
    scene.write("application|Location: bigmap\napplication|GameStarted")
    w.toggle_visible()
    scene.app.processEvents()
    w.apply_screenshot_coord(ScreenshotCoord(123, 5, 0, 0, 0, 0, 1, 0))
    assert w._current_bundle.floor_key == "2nd"
    w._floor_buttons["main"].click()
    w.apply_screenshot_coord(ScreenshotCoord(150, 8, 0, 0, 0, 0, 1, 0))
    assert w._current_bundle.floor_key == "main"
    w._floor_auto_btn.click()
    assert w._current_bundle.floor_key == "3rd"
    w._follow_btn.setChecked(False)
    c.zoom_by(1.8)
    c.center_on_uv(0.56, 0.48)
    w.set_hud_locked(True)
    scene.app.processEvents()
    w.apply_screenshot_coord(ScreenshotCoord(310, 8, 20, 0, 0, 0, 1, 90))
    center = c._uv_to_widget(*c._player_pos_uv)
    assert center.x() == pytest.approx(c.width() / 2) and center.y() == pytest.approx(
        c.height() / 2
    )
    assert c._scale / c._fit_scale == pytest.approx(2.5)
    assert w.width() == 360 and "东" in w._hud_heading.text()
    w.apply_config(replace(w._cfg, hud_size=280, hud_zoom=3.0, hud_corner="bottom_left"))
    scene.app.processEvents()
    assert w.width() == 280 and w.x() == w.screen().availableGeometry().left() + 16
    assert c._scale / c._fit_scale == pytest.approx(3.0)
    assert not w.grab().isNull()
    scene.active = False
    scene.write("info")
    assert not w.isVisible()
    scene.active = True
    scene.write("info")
    assert w.isVisible() and w.is_hud_locked
    w.toggle_visible()
    scene.app.processEvents()
    assert c._widget_to_uv(QPointF(c.width() / 2, c.height() / 2)) == pytest.approx((0.56, 0.48))
    assert c._scale / c._fit_scale == pytest.approx(1.8)
    w._follow_btn.click()
    assert c._widget_to_uv(QPointF(c.width() / 2, c.height() / 2)) == pytest.approx(
        c._player_pos_uv
    )
    assert not w.grab().isNull()


def test_ignore_superseded_map_and_floor_requests(scene):
    w = scene.win
    stale = w._current_bundle
    old_request = w._tactical_req_seq
    w.apply_screenshot_coord(ScreenshotCoord(120, 2, 5, 0, 0, 0, 1, 90))
    w.select_category("工厂")
    w._on_tactical_bundle_ready(old_request, stale, "")
    assert w._current_bundle.spec.key == "factory" and w._last_coord is None
    assert w._canvas._nearest_extract is None and w._canvas._player_pos_uv is None
    w._on_tactical_bundle_ready(w._tactical_req_seq, None, "offline")
    assert w._current_bundle.spec.key == "factory" and w.view_mode == "tactical"
    assert not w._canvas._loading_message


def test_capture_requires_physical_game_foreground_and_unmodified_key():
    backend = WindowsCaptureBackend.__new__(WindowsCaptureBackend)
    backend.window_title = "EscapeFromTarkov"
    u = backend._user32 = Mock()
    u.FindWindowW.return_value = 9876
    u.IsIconic.return_value = False
    u.IsWindowVisible.return_value = True
    u.GetForegroundWindow.return_value = 3333
    u.GetAsyncKeyState.return_value = 0
    assert not backend.request_map_screenshot()
    u.FindWindowW.assert_called_with("UnityWndClass", "EscapeFromTarkov")
    u.GetForegroundWindow.return_value = 9876
    u.GetAsyncKeyState.side_effect = lambda vk: 0x8000 if vk == 0x12 else 0
    assert not backend.request_map_screenshot()
    u.GetAsyncKeyState.side_effect = None
    u.IsIconic.return_value = True
    assert not backend.request_map_screenshot()
    u.SendInput.assert_not_called()
    u.IsIconic.return_value = False
    u.SendInput.return_value = 2
    assert backend.request_map_screenshot()
    count, events, _ = u.SendInput.call_args.args
    assert count == 2
    assert [(e.type, e.data.key.vk, e.data.key.flags) for e in events] == [(1, 44, 1), (1, 44, 3)]


@pytest.mark.parametrize(
    "setting", ["auto_track_screenshots", "auto_show_hud", "auto_switch_from_logs", "enabled"]
)
def test_opt_out_does_not_trigger_screenshot_or_activate_window(scene, setting, monkeypatch):
    w = scene.win
    activate = Mock()
    monkeypatch.setattr(w, "activateWindow", activate)
    monkeypatch.setattr(w, "raise_", activate)
    scene.active = True
    w.apply_config(replace(w._cfg, **{setting: False}))
    scene.write("application|Location: bigmap\napplication|GameStarted")
    assert not scene.sent
    assert w.isVisible() == (setting == "auto_track_screenshots")
    activate.assert_not_called()


def test_no_activation_and_overview_keeps_edge_in_view(scene, monkeypatch):
    w = scene.win
    activate = Mock()
    monkeypatch.setattr(w, "activateWindow", activate)
    monkeypatch.setattr(w, "raise_", activate)
    scene.active = True
    scene.write("application|Location: bigmap\napplication|GameStarted")
    assert w.is_hud_locked and scene.sent == [100]
    activate.assert_not_called()
    w.set_hud_locked(False)
    scene.app.processEvents()
    w.apply_screenshot_coord(ScreenshotCoord(630, 2, 0, 0, 0, 0, 1, 0))
    c = w._canvas
    assert c._uv_to_widget(0, 0).x() >= 0 and c._uv_to_widget(1, 1).x() <= c.width()
    assert c._uv_to_widget(0, 0).y() >= 0 and c._uv_to_widget(1, 1).y() <= c.height()
    w.set_hud_locked(True)
    w._track_btn.setChecked(False)
    scene.clock += 16
    scene.write("info")
    assert len(scene.sent) == 1 and c._player_pos_uv is None
    w.close()
    assert not w._ss_poll_timer.isActive() and not w._log_poll_timer.isActive()


@pytest.mark.parametrize("period", [5, 15, 60])
def test_default_and_custom_intervals_have_exact_lower_bound(scene, period):
    scene.active = True
    if period != 5:
        scene.win.apply_config(replace(scene.win._cfg, auto_screenshot_interval=period))
    scene.write("application|Location: bigmap\napplication|GameStarted")
    scene.clock = 100 + period - 0.001
    scene.write("tick")
    assert scene.sent == [100]
    scene.clock = 100 + period
    scene.write("tick")
    assert scene.sent == [100, 100 + period]
    scene.clock += 0.6
    scene.win.apply_screenshot_coord(ScreenshotCoord(123, 1, 0, 0, 0, 0, 1, 0))
    scene.clock = 100 + 2 * period
    scene.write("tick")
    assert scene.sent == [100, 100 + period, 100 + 2 * period]
    assert scene.keys == ["PrtScr"] * 3


def test_reopen_after_closing_during_map_download(scene, monkeypatch):
    win = scene.win
    win.show()
    scene.app.processEvents()
    starts = Mock()
    monkeypatch.setattr(map_viewer, "threading", SimpleNamespace(Thread=starts))
    with monkeypatch.context() as patch:
        patch.setattr(win, "_try_load_cached_bundle_sync", lambda *_args: None)
        win.select_category("工厂")
        assert starts.return_value.start.call_count == 1
        assert win._current_bundle is None and win._pending_floor == "main"
        first = win._tactical_req_seq
        win.close()
        assert not win._ss_poll_timer.isActive() and not win._log_poll_timer.isActive()
    assert win.toggle_visible()
    win._on_tactical_bundle_ready(first, None, "late timeout")
    assert win._current_bundle.spec.key == "factory" and not win._canvas._loading_message
    assert win._ss_poll_timer.isActive() and win._log_poll_timer.isActive()
    assert not scene.sent


def test_raid_layers_group_hover_zoom_and_share_visibility_with_hud(scene):
    from PySide6.QtTest import QTest

    from tkf_price.overlay.tactical_maps import TacticalPoi

    win = scene.win
    win.resize(1120, 740)
    win.show()
    scene.app.processEvents()
    canvas = win._canvas
    win._on_pois_loaded({"customs": [
        TacticalPoi("pmc_extract", "出口", 60, 2, 0),
        TacticalPoi("boss", "Reshala", 250, 2, 0),
        TacticalPoi("key_door", "203", 160, 5, 0),
        TacticalPoi("key_door", "103", 160, 2, 0),
        TacticalPoi("valuable", "显卡", 169, 2, 0),
    ]}, True)
    win._other_floors_btn.setChecked(True)
    canvas.fit_to_view()
    canvas.grab()
    assert all(win._layer_buttons[k].isChecked() for k in ("boss", "valuable", "key_door"))
    assert {group[0].poi.name for _, group in canvas._poi_pins} == {"出口", "Reshala", "103"}
    pt, stack = next((pt, group) for pt, group in canvas._poi_pins if group[0].poi.name == "103")
    assert {p.poi.name for p in stack} == {"103", "203", "显卡"}
    QTest.mouseMove(canvas, pt.toPoint())
    canvas.grab()
    assert canvas._hovered_poi.poi.name == "103"
    canvas.zoom_by(5, pt)
    canvas.grab()
    assert "显卡" in {group[0].poi.name for _, group in canvas._poi_pins}
    win._layer_buttons["key_door"].click()
    canvas.grab()
    assert not canvas._hovered_poi
    assert {p.poi.kind for _, group in canvas._poi_pins for p in group} == {"boss", "valuable", "pmc_extract"}
    win.set_hud_locked(True)
    scene.app.processEvents()
    canvas.grab()
    assert canvas._hud_compact
    assert {p.poi.kind for _, group in canvas._poi_pins for p in group} == {"boss", "valuable", "pmc_extract"}
    win._layer_buttons["valuable"].click()
    win._layer_buttons["boss"].click()
    canvas.grab()
    assert [p.poi.name for _, group in canvas._poi_pins for p in group] == ["出口"]


def test_legacy_cache_retry_on_reopen_after_network_recovers(scene, monkeypatch, tmp_path):
    import httpx

    # 同步执行线程入口，只替换网络响应，不替换读取、解析、投影或重试逻辑。
    monkeypatch.setattr(map_viewer, "threading", SimpleNamespace(
        Thread=lambda target, daemon: SimpleNamespace(start=target)
    ))
    path = tmp_path / "tactical_pois_zh.json"
    raw = json.loads(path.read_text())
    raw.pop("version")
    path.write_text(json.dumps(raw))
    calls = []

    def get(self, url):
        calls.append(url)
        data = {"k Name": "门卡", "maps": {"m": {
            "normalizedName": "customs",
            "extracts": [{"name": "岸边", "position": {"x": 10, "y": 2, "z": 10}}],
            "locks": [{"lockType": "door", "key": "k", "position": {"x": 60, "y": 2, "z": 10}}],
        }}}
        return httpx.Response(503 if len(calls) == 1 else 200, json={"data": data}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", get)
    w = map_viewer.MapViewerWindow(
        MapConfig(maps_dir=str(tmp_path / "maps"), logs_dir=str(tmp_path), auto_switch_from_logs=False),
        cache_dir=tmp_path,
    )
    try:
        w.show()
        scene.app.processEvents()
        assert len(calls) == 1 and [p.poi.name for p in w._canvas._pois] == ["岸边"]
        w.hide()
        scene.clock += 59
        w.show()
        assert len(calls) == 1
        w.hide()
        scene.clock += 1
        w.show()
        scene.app.processEvents()
        assert {p.poi.name for p in w._canvas._pois} == {"岸边", "门卡"}
        assert json.loads(path.read_text())["version"] == POI_CACHE_VERSION
        successful = len(calls)
        w.hide()
        scene.clock += 61
        w.show()
        assert successful == len(calls)
    finally:
        w.close()


@pytest.fixture
def position_dialog(scene, tmp_path):
    from tkf_price.overlay.settings_dialog import SettingsDialog

    dialog = SettingsDialog(
        AppConfig(maps=scene.win._cfg),
        tmp_path / "config.yaml",
        on_saved=lambda cfg: scene.win.apply_config(cfg.maps),
        map_viewer=scene.win,
    )
    dialog._tabs.setCurrentIndex(3)
    dialog.show()
    scene.app.processEvents()
    dialog._screenshot_key_combo.setCurrentIndex(dialog._screenshot_key_combo.findData("F8"))
    yield dialog
    dialog.close()


def test_trial_draft_is_passive_unsaved_and_needs_a_new_coordinate(scene, position_dialog, tmp_path):
    dlg = position_dialog
    folder = tmp_path / "draft"
    folder.mkdir()
    existing = folder / "2026-12-14[14-10]_10, 2, -90_0, 0, 0, 1_15 (0).png"
    existing.touch()
    dlg._ss_dir_edit.setText(str(folder))
    dlg._position_test_btn.click()
    assert "新战局" in dlg._position_test_hint.text() and not scene.keys
    scene.write("application|Location: bigmap\napplication|GameStarted")
    dlg._position_test_btn.click()
    assert "自行" in dlg._position_test_hint.text() and "不会发键" in dlg._position_test_hint.text()
    scene.clock += 2
    scene.write("tick")
    assert not scene.keys and dlg._testing_position
    (folder / "ordinary.png").touch()
    (scene.shots / "2026-12-14[14-11]_12, 2, -93_0, 0, 0, 1_15 (0).png").touch()
    scene.write("tick")
    assert dlg._testing_position and not scene.keys
    (folder / "2026-12-14[14-11]_42, 2, -98_0, 0, 0, 1_15 (0).png").touch()
    scene.write("tick")
    assert "定位成功" in dlg._position_test_hint.text() and "42.0" in dlg._position_test_hint.text()
    assert not dlg._testing_position and not scene.keys and existing.exists()
    assert scene.win._cfg.screenshot_hotkey == "PrtScr" and not (tmp_path / "config.yaml").exists()
    dlg._on_save_clicked()
    assert load_config(tmp_path / "config.yaml").maps.screenshot_hotkey == "F8"


@pytest.mark.parametrize("stop", ["exit", "next_raid", "pause", "cancel", "hide", "edit", "directory", "tab", "expiry", "config"])
def test_pending_passive_trial_cancels_on_state_change(scene, position_dialog, stop):
    dlg = position_dialog
    scene.win.apply_config(replace(scene.win._cfg, auto_screenshot_interval=0))
    scene.write("application|Location: bigmap, raidId: A\napplication|GameStarted")
    dlg._position_test_btn.click()
    assert dlg._testing_position
    if stop in ("exit", "next_raid"):
        scene.write("application|GameStopped")
        if stop == "next_raid":
            scene.write("application|Location: bigmap, raidId: B\napplication|GameStarted")
    elif stop == "pause":
        scene.win.set_paused(True)
        scene.win.set_paused(False)
    elif stop == "cancel":
        dlg._position_test_btn.click()
    elif stop == "hide":
        dlg.reject()
    elif stop == "edit":
        dlg._screenshot_key_combo.setCurrentIndex(0)
    elif stop == "directory":
        dlg._ss_dir_edit.setText(str(scene.shots / "other"))
    elif stop == "tab":
        dlg._tabs.setCurrentIndex(0)
    elif stop == "config":
        scene.win.apply_config(replace(scene.win._cfg, enabled=False))
    else:
        scene.clock += 30
    scene.active = True
    scene.write("tick")
    assert not scene.keys and not dlg._testing_position and scene.win._position_test is None


def test_passive_trial_timeout_does_not_call_input_backend(scene, position_dialog):
    dlg = position_dialog
    w = scene.win
    w.apply_config(replace(w._cfg, auto_screenshot_interval=0))
    w._request_screenshot = Mock(return_value=False)
    scene.write("application|Location: bigmap\napplication|GameStarted")
    dlg._position_test_btn.click()
    scene.active = True
    scene.clock += 30
    scene.write("tick")
    assert "未收到新坐标" in dlg._position_test_hint.text() and not dlg._testing_position
    w._request_screenshot.assert_not_called()
    assert not scene.keys


@pytest.mark.parametrize("action", ["complete", "cancel", "exit", "late"])
def test_passive_trial_deadline_and_late_file(scene, position_dialog, action):
    dlg = position_dialog
    scene.win.apply_config(replace(scene.win._cfg, auto_screenshot_interval=0))
    scene.write("application|Location: bigmap\napplication|GameStarted")
    dlg._position_test_btn.click()
    if action == "cancel":
        dlg._position_test_btn.click()
    elif action == "exit":
        scene.write("application|GameStopped")
    scene.clock += 30 if action == "late" else 29.999
    path = scene.shots / "2026-12-14[14-11]_41, 2, -93_0, 0, 0, 1_15 (0).png"
    path.touch()
    scene.write("tick")
    assert not dlg._testing_position and not scene.keys and path.exists()
    assert ("定位成功" in dlg._position_test_hint.text()) == (action == "complete")


def test_pending_auto_screenshot_cannot_confirm_passive_trial(scene, position_dialog):
    scene.active = True
    scene.write("application|Location: bigmap\napplication|GameStarted")
    assert scene.keys == ["PrtScr"]
    scene.active = False
    position_dialog._position_test_btn.click()
    scene.clock += 2
    (scene.shots / "2026-12-14[14-11]_91, 2, -93_0, 0, 0, 1_15 (0).png").touch()
    scene.write("tick")
    assert position_dialog._testing_position
    scene.clock += 7
    scene.write("tick")
    assert position_dialog._testing_position and scene.keys == ["PrtScr"]
    (scene.shots / "2026-12-14[14-11]_92, 2, -93_0, 0, 0, 1_15 (0).png").touch()
    scene.write("tick")
    assert "定位成功" in position_dialog._position_test_hint.text() and scene.keys == ["PrtScr"]
