"""地图偏好：默认值、旧配置兼容、边界处理与图形设置持久化。"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from tkf_price.config import AppConfig, MapConfig, load_config, save_config


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_map_defaults_and_legacy_config_keep_automatic_preferences(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("maps:\n  hotkey: F6\n  opacity: 0.8\n", encoding="utf-8")
    maps = load_config(path).maps
    defaults = MapConfig()
    assert maps.hotkey == "F6"
    assert maps.opacity == 0.8
    assert maps.auto_show_hud is defaults.auto_show_hud is False
    assert maps.auto_floor is defaults.auto_floor is True
    assert maps.auto_track_screenshots is defaults.auto_track_screenshots is True
    assert maps.hud_corner == defaults.hud_corner == "top_right"
    assert maps.hud_size == defaults.hud_size == 360
    assert maps.hud_zoom == defaults.hud_zoom == 2.5
    assert maps.auto_screenshot_interval == defaults.auto_screenshot_interval == 5
    assert maps.auto_clean_screenshots is defaults.auto_clean_screenshots is False


@pytest.mark.parametrize("shown", [False, True])
def test_saved_raid_entry_display_choice_is_preserved(tmp_path: Path, shown: bool) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"maps": {"auto_show_hud": shown}}), encoding="utf-8")
    cfg = load_config(path)
    assert cfg.maps.auto_show_hud is shown
    save_config(cfg, path)
    assert load_config(path).maps.auto_show_hud is shown


@pytest.mark.parametrize("value", ["true", "false", 1, None, [], {}])
def test_automatic_raid_entry_display_requires_explicit_boolean(tmp_path: Path, value) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"maps": {"auto_show_hud": value}}), encoding="utf-8")
    assert load_config(path).maps.auto_show_hud is False


def test_shipped_map_defaults_match_missing_config(tmp_path: Path) -> None:
    defaults = load_config(Path(__file__).resolve().parents[1] / "config.default.yaml").maps
    missing = load_config(tmp_path / "missing.yaml").maps
    assert defaults.auto_show_hud is missing.auto_show_hud is False
    assert defaults.enabled is missing.enabled is True
    assert defaults.hotkey == missing.hotkey == "F4"
    assert defaults.auto_screenshot_interval == missing.auto_screenshot_interval == 5


@pytest.mark.parametrize(
    ("size", "zoom", "expected_size", "expected_zoom"),
    [
        (120, 0.5, 280, 1.0),
        (800, 9.0, 520, 5.0),
        (280, 1.0, 280, 1.0),
        (520, 5.0, 520, 5.0),
        ("440", "3.75", 440, 3.75),
        (None, None, 360, 2.5),
        ("invalid", float("nan"), 360, 2.5),
        (float("inf"), float("inf"), 360, 2.5),
    ],
)
def test_hud_preferences_normalize_invalid_values(size, zoom, expected_size, expected_zoom) -> None:
    maps = MapConfig(hud_size=size, hud_zoom=zoom)
    assert maps.hud_size == expected_size
    assert maps.hud_zoom == expected_zoom
    assert MapConfig(hud_corner="middle").hud_corner == "top_right"


@pytest.mark.parametrize("interval", [0, -1, 1, 4, 121, 10.0, 30.0, "30", True, None, [], {}])
def test_invalid_screenshot_interval_disables_timer_in_yaml(tmp_path: Path, interval) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"maps": {"auto_screenshot_interval": interval}}), encoding="utf-8")
    assert load_config(path).maps.auto_screenshot_interval == 0
    assert MapConfig(auto_screenshot_interval=interval).auto_screenshot_interval == 0


@pytest.mark.parametrize("interval", [5, 9, 10, 15, 30, 60, 120])
def test_map_preferences_roundtrip_preserves_timer_and_independent_cleanup(tmp_path: Path, interval: int) -> None:
    cfg = AppConfig(maps=MapConfig(
        auto_show_hud=False,
        auto_floor=False,
        hud_corner="bottom_left",
        hud_size=440,
        hud_zoom=3.75,
        auto_track_screenshots=False,
        auto_screenshot_interval=interval,
        logs_dir=str(tmp_path / "自定义 Logs"),
    ))
    path = tmp_path / "config.yaml"
    save_config(cfg, path)
    reloaded = load_config(path)
    assert asdict(reloaded.maps) == asdict(cfg.maps)
    assert reloaded.maps.auto_clean_screenshots is False


def test_map_settings_save_new_preferences_without_changing_advanced_options(qapp, tmp_path: Path) -> None:
    from tkf_price.overlay.settings_dialog import SettingsDialog

    cfg = AppConfig()
    cfg.maps.opacity = 0.81
    cfg.maps.exclude_from_capture = False
    cfg.assistant.opacity = 0.73
    cfg.data.icon_download_concurrency = 3
    saved: list[AppConfig] = []
    path = tmp_path / "config.yaml"
    dialog = SettingsDialog(cfg, path, on_saved=saved.append)
    try:
        assert not dialog._auto_show_hud_cb.isChecked()
        assert dialog._auto_floor_cb.isChecked()
        assert dialog._auto_screenshot_cb.isChecked()
        assert dialog._screenshot_interval_spin.value() == 5
        assert dialog._screenshot_interval_spin.minimum() == 5
        assert dialog._screenshot_interval_spin.singleStep() == 5
        assert not dialog._read_only_cb.isChecked()

        dialog._auto_show_hud_cb.setChecked(True)
        dialog._auto_floor_cb.setChecked(False)
        dialog._hud_corner_combo.setCurrentIndex(dialog._hud_corner_combo.findData("bottom_left"))
        dialog._hud_size_spin.setValue(440)
        dialog._hud_zoom_spin.setValue(3.75)
        dialog._auto_track_ss_cb.setChecked(False)
        dialog._logs_dir_edit.setText("  " + str(tmp_path / "Logs") + "  ")
        dialog._screenshot_interval_spin.setValue(60)
        dialog._on_save_clicked()

        assert len(saved) == 1
        reloaded = load_config(path)
        assert reloaded.maps.auto_show_hud is True
        assert reloaded.maps.auto_floor is False
        assert reloaded.maps.hud_corner == "bottom_left"
        assert reloaded.maps.hud_size == 440
        assert reloaded.maps.hud_zoom == 3.75
        assert reloaded.maps.auto_track_screenshots is False
        assert reloaded.maps.logs_dir == str(tmp_path / "Logs")
        assert reloaded.maps.auto_screenshot_interval == 60
        assert reloaded.maps.auto_clean_screenshots is False
        assert reloaded.maps.opacity == 0.81
        assert reloaded.maps.exclude_from_capture is False
        assert reloaded.assistant.opacity == 0.73
        assert reloaded.data.icon_download_concurrency == 3
        assert asdict(saved[0].maps) == asdict(reloaded.maps)
        assert cfg.maps.auto_show_hud is False
    finally:
        dialog.close()
    assert qapp is not None


def test_legacy_cleanup_stays_off_when_toggling_timer_or_resetting(qapp, tmp_path: Path) -> None:
    from tkf_price.overlay.settings_dialog import SettingsDialog

    cfg = AppConfig(maps=MapConfig(auto_screenshot_interval=0, auto_clean_screenshots=True))
    dialog = SettingsDialog(cfg, tmp_path / "config.yaml")
    try:
        assert not dialog._auto_screenshot_cb.isChecked()
        assert not dialog._screenshot_interval_spin.isEnabled()
        assert dialog.build_config().maps.auto_screenshot_interval == 0
        assert not cfg.maps.auto_clean_screenshots
        assert not hasattr(dialog, "_auto_clean_ss_cb")

        dialog._auto_screenshot_cb.setChecked(True)
        dialog._screenshot_interval_spin.setValue(30)
        assert dialog._screenshot_interval_spin.isEnabled()
        assert dialog.build_config().maps.auto_screenshot_interval == 30
        assert dialog.build_config().maps.auto_clean_screenshots is False
        dialog._auto_screenshot_cb.setChecked(False)
        assert dialog.build_config().maps.auto_screenshot_interval == 0
        assert dialog.build_config().maps.auto_clean_screenshots is False

        dialog._reset_defaults()
        assert dialog.build_config().maps.auto_screenshot_interval == 5
        assert dialog.build_config().maps.auto_show_hud is False
        assert dialog.build_config().maps.auto_clean_screenshots is False
        assert dialog._screenshot_interval_spin.isEnabled()
    finally:
        dialog.close()
    assert qapp is not None


def test_map_settings_have_scroll_access_and_directory_browser(qapp, tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QFileDialog, QScrollArea

    from tkf_price.overlay.settings_dialog import SettingsDialog

    dialog = SettingsDialog(AppConfig(), tmp_path / "config.yaml")
    try:
        map_index = next(i for i in range(dialog._tabs.count()) if dialog._tabs.tabText(i) == "地图")
        dialog._tabs.setCurrentIndex(map_index)
        dialog.show()
        qapp.processEvents()
        scroll = dialog._tabs.currentWidget()
        assert isinstance(scroll, QScrollArea)
        for control in (dialog._read_only_cb, dialog._screenshot_interval_spin, dialog._screenshot_key_combo,
                        dialog._ss_dir_edit, dialog._logs_dir_edit):
            assert control.isVisibleTo(scroll)
            assert scroll.viewport().rect().contains(control.mapTo(scroll.viewport(), control.rect().center()))
        assert "720" in dialog._timer_hint.text()
        dialog._screenshot_interval_spin.setValue(30)
        assert "120" in dialog._timer_hint.text() and "720" not in dialog._timer_hint.text()
        dialog._read_only_cb.click()
        assert "不发送截图键" in dialog._timer_hint.text() and "120" not in dialog._timer_hint.text()
        dialog._read_only_cb.click()
        dialog._auto_switch_logs_cb.click()
        assert "无法确认新战局" in dialog._timer_hint.text()
        dialog._auto_switch_logs_cb.click()
        # 小窗仍可以滚动到目录操作；默认尺寸已经无需为外观设置滚动。
        dialog.resize(610, 500)
        qapp.processEvents()
        assert scroll.verticalScrollBar().maximum() > 0
        scroll.ensureWidgetVisible(dialog._open_screenshots_btn)
        qapp.processEvents()
        point = dialog._open_screenshots_btn.mapTo(scroll.viewport(), dialog._open_screenshots_btn.rect().center())
        assert scroll.viewport().rect().contains(point)

        chosen = str(tmp_path / "游戏 Logs")
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: chosen)
        dialog._browse_logs_dir()
        assert dialog._logs_dir_edit.text() == chosen
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: "")
        dialog._browse_logs_dir()
        assert dialog._logs_dir_edit.text() == chosen

        appearance = next(i for i in range(dialog._tabs.count()) if dialog._tabs.tabText(i) == "地图外观")
        dialog._tabs.setCurrentIndex(appearance)
        qapp.processEvents()
        assert dialog._map_opacity_slider.isVisible() and dialog._hud_size_spin.isVisible()
        assert not dialog._read_only_cb.isVisible()
        dialog._map_opacity_slider.setValue(76)
        assert dialog.build_config().maps.opacity == pytest.approx(0.76)
        from PySide6.QtWidgets import QPushButton
        dialog._tabs.setCurrentIndex(0)
        next(b for b in dialog.findChildren(QPushButton) if b.text() == "检查与修复").click()
        assert dialog._tabs.tabText(dialog._tabs.currentIndex()) == "检查与维护"
    finally:
        dialog.close()


@pytest.mark.parametrize("key", ["", "  ", "Alt+F4", "F25", "XBUTTON1", "💡", 1, False, [], None])
def test_invalid_screenshot_hotkey_never_defaults_to_a_real_key(tmp_path, key):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"maps": {"screenshot_hotkey": key}}))
    assert load_config(path).maps.screenshot_hotkey == ""


def test_screenshot_single_key_entry_conflicts_and_restore(qapp, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from tkf_price.overlay.settings_dialog import SettingsDialog

    path = tmp_path / "config.yaml"
    path.write_text("maps:\n  auto_screenshot_interval: 5\n")
    dialog = SettingsDialog(load_config(path), path)
    try:
        combo = dialog._screenshot_key_combo
        assert combo.currentData() == "PrtScr"
        for key, label in [
            (Qt.Key.Key_F8, "F8"), (Qt.Key.Key_Home, "HOME"),
            (Qt.Key.Key_PageDown, "PAGEDOWN"), (Qt.Key.Key_A, "A"), (Qt.Key.Key_0, "0"),
        ]:
            QTest.keyClick(combo, key)
            assert dialog.build_config().maps.screenshot_hotkey == label
            assert dialog.validate_config(dialog.build_config()) is None
        QTest.keyClick(combo, Qt.Key.Key_5, Qt.KeyboardModifier.KeypadModifier)
        assert combo.currentData() == "NUMPAD5"
        QTest.keyClick(combo, Qt.Key.Key_F8, Qt.KeyboardModifier.ControlModifier)
        assert not combo.currentData() and "单键" in dialog.validate_config(dialog.build_config())
        for conflict in ("F2", "F3", "F4", "F5"):
            combo.setCurrentIndex(combo.findData(conflict))
            assert "冲突" in dialog.validate_config(dialog.build_config())
        dialog._reset_defaults()
        assert combo.currentData() == "PrtScr"
        QTest.keyClick(combo, Qt.Key.Key_F8)
        dialog._on_save_clicked()
        assert load_config(path).maps.screenshot_hotkey == "F8"
    finally:
        dialog.close()
