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
