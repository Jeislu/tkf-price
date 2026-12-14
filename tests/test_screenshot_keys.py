"""截图单键的离线 Win32 契约：精确按键、前台限制与冲突保护。"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from tkf_price.capture.win_capture import VK_MAP, WindowsCaptureBackend
from tkf_price.config import load_config


@pytest.fixture
def backend():
    # 不初始化真实 Win32、COM 或截屏驱动；保留真实的按键构造和前台判断逻辑。
    capture = WindowsCaptureBackend.__new__(WindowsCaptureBackend)
    capture.window_title = "EscapeFromTarkov"
    capture._user32 = Mock()
    capture._user32.FindWindowW.return_value = 9876
    capture._user32.IsWindowVisible.return_value = True
    capture._user32.IsIconic.return_value = False
    capture._user32.GetForegroundWindow.return_value = 9876
    capture._user32.GetAsyncKeyState.return_value = 0
    capture._user32.SendInput.return_value = 2
    return capture


@pytest.mark.parametrize(
    ("hotkey", "vk", "mapped", "scan", "flags"),
    [
        ("F8", 0x77, 0x42, 0x42, 0x0008),
        ("a", 0x41, 0x1E, 0x1E, 0x0008),
        ("7", 0x37, 0x08, 0x08, 0x0008),
        ("NUMPAD2", 0x62, 0x50, 0x50, 0x0008),
        ("HOME", 0x24, 0xE047, 0x47, 0x0009),
        ("INSERT", 0x2D, 0xE052, 0x52, 0x0009),
    ],
)
def test_custom_key_sends_exact_scan_code(backend, hotkey, vk, mapped, scan, flags):
    backend._user32.MapVirtualKeyW.return_value = mapped

    assert backend.request_map_screenshot(hotkey)

    backend._user32.MapVirtualKeyW.assert_called_once_with(vk, 4)
    count, events, _ = backend._user32.SendInput.call_args.args
    assert count == 2
    assert [
        (event.type, event.data.key.vk, event.data.key.scan, event.data.key.flags)
        for event in events
    ] == [(1, 0, scan, flags), (1, 0, scan, flags | 0x0002)]
    assert vk in [call.args[0] for call in backend._user32.GetAsyncKeyState.call_args_list]


def test_scan_mapping_uses_windows_layout_result(backend):
    # 非美式布局的 A 可能位于别的物理扫描码，不得硬编码 US A 的 0x1E。
    backend._user32.MapVirtualKeyW.return_value = 0x10

    assert backend.request_map_screenshot("A")

    _, events, _ = backend._user32.SendInput.call_args.args
    assert [event.data.key.scan for event in events] == [0x10, 0x10]


def test_default_print_screen_preserves_existing_win32_events(backend):
    assert backend.request_map_screenshot()

    backend._user32.MapVirtualKeyW.assert_not_called()
    _, events, _ = backend._user32.SendInput.call_args.args
    assert [
        (event.data.key.vk, event.data.key.scan, event.data.key.flags) for event in events
    ] == [(0x2C, 0x37, 1), (0x2C, 0x37, 3)]


@pytest.mark.parametrize("hotkey", ["", "F13", "Ctrl+F8", "XBUTTON1", "ENTER", "Ä", None, 8])
def test_invalid_key_has_no_fallback_or_win32_side_effect(backend, hotkey):
    assert not backend.request_map_screenshot(hotkey)

    backend._user32.assert_not_called()
    assert not backend._user32.mock_calls


@pytest.mark.parametrize("held_vk", [0x10, 0x11, 0x12, 0x5B, 0x5C, 0x77])
def test_modifiers_or_target_already_held_skip_capture(backend, held_vk):
    backend._user32.GetAsyncKeyState.side_effect = (
        lambda vk: 0x8000 if vk == held_vk else 0
    )

    assert not backend.request_map_screenshot("F8")

    backend._user32.MapVirtualKeyW.assert_not_called()
    backend._user32.SendInput.assert_not_called()


def test_print_screen_already_held_skips_capture(backend):
    backend._user32.GetAsyncKeyState.side_effect = lambda vk: 0x8000 if vk == 0x2C else 0

    assert not backend.request_map_screenshot()

    backend._user32.SendInput.assert_not_called()


@pytest.mark.parametrize(
    "attribute", ["vk_code", "clear_vk_code", "map_vk_code", "assistant_vk_code"]
)
def test_registered_app_hotkey_conflict_has_no_input_side_effect(backend, attribute):
    setattr(backend, attribute, VK_MAP["F8"])

    assert not backend.request_map_screenshot("F8")

    assert not backend._user32.mock_calls


@pytest.mark.parametrize(
    ("section", "name"),
    [("vision", "scan_hotkey"), ("vision", "clear_hotkey"), ("maps", "hotkey"), ("assistant", "hotkey")],
)
def test_yaml_hotkey_conflict_is_enforced_after_registration(backend, tmp_path, section, name):
    path = tmp_path / "config.yaml"
    path.write_text(f"{section}:\n  {name}: F8\n", encoding="utf-8")
    cfg = load_config(path)
    backend.set_hotkeys(
        cfg.vision.scan_hotkey, cfg.vision.clear_hotkey, cfg.maps.hotkey, cfg.assistant.hotkey
    )
    backend._user32.reset_mock()

    assert not backend.request_map_screenshot("F8")

    assert not backend._user32.mock_calls


def test_conflict_uses_current_binding_after_hotkey_update(backend):
    backend.set_hotkeys("F8", "F3", "F4", "F5")
    assert not backend.request_map_screenshot("F8")
    backend.set_hotkeys("F9", "F3", "F4", "F5")
    backend._user32.MapVirtualKeyW.return_value = 0x42

    assert backend.request_map_screenshot("F8")


@pytest.mark.parametrize("mapped", [0, 0xE142, 0x10042])
def test_unavailable_or_unsupported_scan_mapping_never_sends(backend, mapped):
    backend._user32.MapVirtualKeyW.return_value = mapped

    assert not backend.request_map_screenshot("F8")

    backend._user32.SendInput.assert_not_called()


@pytest.mark.parametrize("foreground", [0, 3333])
def test_other_foreground_window_never_receives_screenshot(backend, foreground):
    backend._user32.GetForegroundWindow.return_value = foreground
    backend._game_was_fg = True  # 逻辑前台状态不能授权向助手窗或其他窗口发送按键。

    assert not backend.request_map_screenshot("F8")

    backend._user32.GetAsyncKeyState.assert_not_called()
    backend._user32.MapVirtualKeyW.assert_not_called()
    backend._user32.SendInput.assert_not_called()


def test_foreground_is_rechecked_immediately_before_sending(backend):
    backend._user32.MapVirtualKeyW.return_value = 0x42
    backend._user32.GetForegroundWindow.side_effect = [9876, 3333]

    assert not backend.request_map_screenshot("F8")

    backend._user32.SendInput.assert_not_called()


@pytest.mark.parametrize("sent", [0, 1])
def test_failed_or_partial_send_is_not_reported_as_success(backend, sent):
    backend._user32.MapVirtualKeyW.return_value = 0x42
    backend._user32.SendInput.side_effect = [sent, 1]

    assert not backend.request_map_screenshot("F8")
    calls = backend._user32.SendInput.call_args_list
    assert [call.args[0] for call in calls] == ([2, 1] if sent else [2])
    if sent:
        _, release, _ = calls[1].args
        assert len(release) == 1
        key = release[0].data.key
        assert (key.vk, key.scan, key.flags) == (0, 0x42, 0x000A)
