"""多显示器混合 DPI 坐标映射与配置空段健壮性单元测试。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from tkf_price.capture.base import WindowRect
from tkf_price.config import load_config
from tkf_price.overlay.renderer import PriceOverlayWindow


@dataclass
class _FakeGeo:
    _x: int
    _y: int
    _w: int
    _h: int

    def x(self) -> int:
        return self._x

    def y(self) -> int:
        return self._y

    def width(self) -> int:
        return self._w

    def height(self) -> int:
        return self._h


class _FakeScreen:
    def __init__(self, x: int, y: int, w: int, h: int, dpr: float) -> None:
        self._geo = _FakeGeo(x, y, w, h)
        self._dpr = dpr

    def geometry(self) -> _FakeGeo:
        return self._geo

    def devicePixelRatio(self) -> float:
        return self._dpr


def test_multimonitor_mixed_dpi_physical_to_logical() -> None:
    # 场景 A: 主屏 1080p@100% + 右侧副屏 1440p@150%（Qt 6 原生虚拟桌面原点 (1920, 0)）
    screens_a = [
        _FakeScreen(0, 0, 1920, 1080, 1.0),
        _FakeScreen(1920, 0, 1707, 960, 1.5),
    ]
    with (
        patch("tkf_price.overlay.renderer.QGuiApplication.screens", return_value=screens_a),
        patch("tkf_price.overlay.renderer.QGuiApplication.primaryScreen", return_value=screens_a[0]),
    ):
        lx, ly, lw, lh = PriceOverlayWindow._physical_rect_to_logical(
            WindowRect(1920, 0, 2560, 1440, True)
        )
        assert (lx, ly, lw, lh) == (1920, 0, 1707, 960)

    # 场景 B: 双 4K@150%（副屏全屏 & 副屏左半窗口化）
    screens_b = [
        _FakeScreen(0, 0, 2560, 1440, 1.5),
        _FakeScreen(3840, 0, 2560, 1440, 1.5),
    ]
    with (
        patch("tkf_price.overlay.renderer.QGuiApplication.screens", return_value=screens_b),
        patch("tkf_price.overlay.renderer.QGuiApplication.primaryScreen", return_value=screens_b[0]),
    ):
        assert PriceOverlayWindow._physical_rect_to_logical(
            WindowRect(3840, 0, 3840, 2160, True)
        ) == (3840, 0, 2560, 1440)
        assert PriceOverlayWindow._physical_rect_to_logical(
            WindowRect(3840, 0, 1920, 1080, True)
        ) == (3840, 0, 1280, 720)

    # 场景 C: 左侧负坐标副屏 1080p@125%
    screens_c = [
        _FakeScreen(0, 0, 1920, 1080, 1.0),
        _FakeScreen(-1920, 0, 1536, 864, 1.25),
    ]
    with (
        patch("tkf_price.overlay.renderer.QGuiApplication.screens", return_value=screens_c),
        patch("tkf_price.overlay.renderer.QGuiApplication.primaryScreen", return_value=screens_c[0]),
    ):
        assert PriceOverlayWindow._physical_rect_to_logical(
            WindowRect(-1920, 0, 1920, 1080, True)
        ) == (-1920, 0, 1536, 864)


def test_load_config_tolerates_empty_yaml_sections(tmp_path: Path) -> None:
    cfg_file = tmp_path / "empty_sections.yaml"
    cfg_file.write_text("game:\nvision:\ndisplay:\n  tiers:\n", encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg.game.mode in ("pve", "pvp")
    assert cfg.display.tiers.red_min == 500_000


def test_windows_capture_backend_init_and_hotkey_mocked_win32() -> None:
    """回归测试：在非 Windows CI 上也全链路验证 WindowsCaptureBackend 初始化顺序与 Win32 API 签名。"""
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import tkf_price.capture.win_capture as wc

    fake_user32 = SimpleNamespace(
        FindWindowW=MagicMock(return_value=0),
        IsWindowVisible=MagicMock(return_value=1),
        IsIconic=MagicMock(return_value=0),
        GetForegroundWindow=MagicMock(return_value=0),
        GetWindowThreadProcessId=MagicMock(return_value=0),
        GetClientRect=MagicMock(return_value=1),
        ClientToScreen=MagicMock(return_value=1),
        GetCursorPos=MagicMock(return_value=1),
        GetAsyncKeyState=MagicMock(
            side_effect=[
                0x0001,  # init clear scan_hotkey (F2)
                0x0001,  # init clear clear_hotkey (F3)
                0x0000,  # poll 1: F2 up
                0x0000,  # poll 1: F3 up
                0x8001,  # poll 2: F2 tapped
                0x0000,  # poll 2: F3 up
                0x8000,  # poll 3: F2 held
                0x8001,  # poll 3: F3 tapped
                0x0000,  # poll 4: F2 up
                0x0000,  # poll 4: F3 up
            ]
        ),
    )
    fake_ole32 = SimpleNamespace(
        CoInitializeEx=MagicMock(return_value=0),
        CoUninitialize=MagicMock(return_value=None),
    )
    fake_windll = SimpleNamespace(user32=fake_user32, ole32=fake_ole32)

    with (
        patch.object(wc.sys, "platform", "win32"),
        patch.object(wc.ctypes, "windll", fake_windll, create=True),
    ):
        backend = wc.WindowsCaptureBackend(
            window_title="EscapeFromTarkov", manual_hotkey="F2", clear_hotkey="F3"
        )
        # 确认在绑定 _user32 并配置 64 位签名后才调用 GetAsyncKeyState 清零历史锁存位
        assert fake_user32.GetAsyncKeyState.argtypes == [ctypes.c_int]
        assert fake_user32.GetAsyncKeyState.restype == ctypes.c_short
        assert fake_user32.GetAsyncKeyState.call_count == 2

        # 边缘触发校验：(F2扫描键, F3清空键) 互不干扰且按住不连发
        assert backend.poll_hotkeys() == (False, False)
        assert backend.poll_hotkeys() == (True, False)
        assert backend.poll_hotkeys() == (False, True)
        assert backend.poll_hotkeys() == (False, False)
        assert backend.get_foreground_window_rect() is None

        # 验证 dxcam 边界检查与安全关闭
        backend._dxcam_camera = object()
        backend._dxcam_size = (1920, 1080)
        assert backend._dxcam_supports_rect(WindowRect(0, 0, 1920, 1080, True)) is True
        assert backend._dxcam_supports_rect(WindowRect(1920, 0, 1920, 1080, True)) is False
        assert backend._dxcam_supports_rect(WindowRect(-1920, 0, 1920, 1080, True)) is False
        backend.close()
        assert backend._dxcam_camera is None

