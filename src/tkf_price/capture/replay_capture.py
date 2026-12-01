"""离线截图 / 录屏回放截屏后端（供 macOS 开发调试与自动化验证）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tkf_price.capture.base import CaptureBackend, FrameGrab, WindowRect


class ImageReplayCaptureBackend(CaptureBackend):
    """反复返回本地静态截图，便于在 macOS 或无游戏环境下完整验证识别与 UI。"""

    def __init__(self, image_path: str | Path) -> None:
        p = Path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"测试截图不存在: {p}")
        raw = np.fromfile(str(p), dtype=np.uint8)
        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法解码截图文件: {p}")
        self._frame = frame
        h, w = frame.shape[:2]
        self._rect = WindowRect(left=0, top=0, width=w, height=h, is_foreground=True)

    @property
    def frame(self) -> np.ndarray:
        return self._frame

    def grab(self) -> FrameGrab:
        return FrameGrab(
            frame_bgr=self._frame.copy(),
            window_rect=self._rect,
            cursor_rel_pos=None,
            manual_hotkey_pressed=False,
        )
