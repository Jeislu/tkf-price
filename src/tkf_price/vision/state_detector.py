"""背包 / 搜刮界面激活状态检测器 v2（双区暗度兼顾白天战局内开包 + 正交网格长直线密度门控）。"""

from __future__ import annotations

import cv2
import numpy as np


class InventoryStateDetector:
    """快速判断当前帧是否打开了塔科夫背包、仓库或搜索箱子界面（< 2ms）。

    相比早期单区暗度启发式：
    1. 同时检查左中区 (x: 4%..68%) 与中右区 (x: 32%..98%)，兼顾战局内白天按 Tab 开包（右侧露出室外亮景也不漏检）
    2. 要求水平与竖直长直线密度同时达标 (>= 0.0085)，彻底滤除跳蚤市场列表误触发并大幅压低室外跑图误唤醒
    """

    def __init__(self, wake_frames: int = 1, sleep_frames: int = 4) -> None:
        self.wake_frames = max(1, wake_frames)
        self.sleep_frames = max(1, sleep_frames)
        self._active = False
        self._positive_streak = 0
        self._negative_streak = 0

    @property
    def is_active(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._active = False
        self._positive_streak = 0
        self._negative_streak = 0

    def detect_raw(self, bgr_frame: np.ndarray, already_active: bool = False) -> bool:
        """单帧毫秒级判定：暗色 UI 面板 + 塔科夫标准格距正交周期峰（兼容战局内白天开包与仓库）。"""
        h, w = bgr_frame.shape[:2]
        if h < 360 or w < 640:
            return False

        # 下采样至宽 640（~1.3ms）
        scale = 640.0 / w
        sw, sh = 640, max(180, int(round(h * scale)))
        small = cv2.resize(bgr_frame, (sw, sh), interpolation=cv2.INTER_AREA)

        # 1. 同时检查“左中背包区 (x: 4%..68%)”与“中右仓库/搜刮区 (x: 32%..98%)”的暗色低饱和比例
        #    战局内白天开包左侧 65% 是暗色 UI、右侧露出室外亮景；主菜单仓库则全屏偏暗
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        dark_mask = (hsv[:, :, 2] < 125) & (hsv[:, :, 1] < 95)
        y0, y1 = int(sh * 0.10), int(sh * 0.90)
        dark_left_mid = float(np.mean(dark_mask[y0:y1, int(sw * 0.04) : int(sw * 0.68)]))
        dark_mid_right = float(np.mean(dark_mask[y0:y1, int(sw * 0.32) : int(sw * 0.98)]))
        if max(dark_left_mid, dark_mid_right) < 0.42:
            return False

        # 2. 提取全画幅中下区正交网格长直线密度：
        #    实测全量真实中文截图（含战局内白天开包 extra_02 / extra_08）与 B 站实机视频：
        #    - 所有真实背包/仓库/舔包界面：hd ∈ [0.0094, 0.046], vd ∈ [0.012, 0.046]
        #    - 跳蚤市场界面：vd ≈ 0.0030（彻底过滤）
        #    - 街区室外 FPS 跑图：hd/vd 大多 < 0.008（大幅压低误触发）
        roi = small[int(sh * 0.08) : int(sh * 0.90), int(sw * 0.04) : int(sw * 0.98)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 26, 80)
        h_lines = cv2.morphologyEx(
            edges, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (16, 1))
        )
        v_lines = cv2.morphologyEx(
            edges, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 16))
        )

        h_density = float(np.count_nonzero(h_lines)) / h_lines.size
        v_density = float(np.count_nonzero(v_lines)) / v_lines.size
        # 滞回保护：已进入背包界面时略微放宽退出阈值（0.0062 vs 唤醒 0.0085），防止检查物品弹窗/大面积暗窗误关闭悬浮窗
        min_density = 0.0062 if already_active else 0.0085
        return h_density >= min_density and v_density >= min_density

    def update(self, bgr_frame: np.ndarray) -> bool:
        """带滞回的状态更新，避免单帧抖动导致悬浮窗闪烁。"""
        detected = self.detect_raw(bgr_frame, already_active=self._active)
        if detected:
            self._positive_streak += 1
            self._negative_streak = 0
            if not self._active and self._positive_streak >= self.wake_frames:
                self._active = True
        else:
            self._negative_streak += 1
            self._positive_streak = 0
            if self._active and self._negative_streak >= self.sleep_frames:
                self._active = False
        return self._active
