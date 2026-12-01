"""截屏后端抽象接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class WindowRect:
    left: int
    top: int
    width: int
    height: int
    is_foreground: bool = True


@dataclass(slots=True)
class FrameGrab:
    frame_bgr: np.ndarray
    window_rect: WindowRect
    cursor_rel_pos: tuple[int, int] | None = None
    manual_hotkey_pressed: bool = False


class CaptureBackend(ABC):
    @abstractmethod
    def grab(self) -> FrameGrab | None:
        """捕获一帧游戏画面及窗口/光标信息；游戏未运行或未在前台时返回 None。"""

    def close(self) -> None:
        return None
