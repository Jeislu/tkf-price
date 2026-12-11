"""背包 / 搜刮界面激活状态检测器 v2（双区暗度兼顾白天战局内开包 + 正交网格长直线密度门控）。"""

from __future__ import annotations

import cv2
import numpy as np

from tkf_price.vision.grid_detector import compute_ui_horizontal_bounds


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
        """单帧毫秒级判定：暗色 UI 面板 + 塔科夫标准格距正交周期峰（兼容 1080p/2K/21:9/4K 及白天开包）。"""
        h, w = bgr_frame.shape[:2]
        if h < 360 or w < 640:
            return False

        # 21:9 超宽带鱼屏下塔科夫背包 UI 居中在 16:9 画幅内，裁取中心有效 UI 区防止两侧留白稀释网格密度
        ui_x0, ui_w = compute_ui_horizontal_bounds(w, h)
        work_bgr = bgr_frame[:, ui_x0 : ui_x0 + ui_w] if (ui_x0 > 0 and ui_w < w) else bgr_frame
        wh, ww = work_bgr.shape[:2]

        # 4K 使用宽 1280、2K 使用宽 960、1080p 使用宽 640 下采样避免细网格线模糊消失
        target_w = 1280.0 if ww >= 3200 else (960.0 if ww >= 2200 else 640.0)
        scale = target_w / ww
        sw, sh = int(target_w), max(180, int(round(wh * scale)))
        small = cv2.resize(work_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

        # 1. 三区暗度检查（左中 / 居中 / 中右）
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        dark_mask = (hsv[:, :, 2] < 125) & (hsv[:, :, 1] < 95)
        y0, y1 = int(sh * 0.10), int(sh * 0.90)
        dark_left_mid = float(np.mean(dark_mask[y0:y1, int(sw * 0.04) : int(sw * 0.65)]))
        dark_center = float(np.mean(dark_mask[y0:y1, int(sw * 0.25) : int(sw * 0.72)]))
        dark_mid_right = float(np.mean(dark_mask[y0:y1, int(sw * 0.35) : int(sw * 0.98)]))
        dark_best = max(dark_left_mid, dark_center, dark_mid_right)
        if dark_best < 0.26:
            return False

        # 2. 正交网格长直线密度（核长随 target_w 等比缩放）
        roi = small[int(sh * 0.08) : int(sh * 0.90), int(sw * 0.04) : int(sw * 0.98)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 26, 80)
        k_len = max(14, int(round(sh * 0.044)))
        h_lines = cv2.morphologyEx(
            edges, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
        )
        v_lines = cv2.morphologyEx(
            edges, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_len))
        )

        h_density = float(np.count_nonzero(h_lines)) / h_lines.size
        v_density = float(np.count_nonzero(v_lines)) / v_lines.size

        # 3. 3px 平滑后的塔科夫方形网格双轴周期峰检验（< 0.5ms）
        k3 = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        hp = np.convolve(np.sum(h_lines > 0, axis=1).astype(np.float64), k3, mode="same")
        vp = np.convolve(np.sum(v_lines > 0, axis=0).astype(np.float64), k3, mode="same")
        p_exp = sh * (63.0 / 1080.0)
        p_lo = max(10, int(round(p_exp * 0.55)))
        p_hi = min(min(len(hp), len(vp)) // 3, max(p_lo + 4, int(round(p_exp * 1.45))))
        best_joint = 0.0
        h_peak_r = 0.0
        v_peak_r = 0.0
        if p_hi > p_lo:
            h_acs = np.array([float(np.dot(hp[:-p], hp[p:])) for p in range(p_lo, p_hi + 1)])
            v_acs = np.array([float(np.dot(vp[:-p], vp[p:])) for p in range(p_lo, p_hi + 1)])
            h_med = max(1.0, float(np.median(h_acs)))
            v_med = max(1.0, float(np.median(v_acs)))
            joint_ratio = (h_acs / h_med) * (v_acs / v_med)
            best_idx = int(np.argmax(joint_ratio))
            best_joint = float(joint_ratio[best_idx])
            h_peak_r = float(h_acs[best_idx] / h_med)
            v_peak_r = float(v_acs[best_idx] / v_med)

        # 强方形网格周期（如 2K 白天舔包、高密度箱子仓库、右半模糊的战局内 Tab 开包）可放宽背景暗度与绝对密度门槛
        has_strong_square_grid = best_joint >= 6.0 and h_peak_r >= 1.45 and v_peak_r >= 3.2
        if dark_best < 0.42 and not has_strong_square_grid:
            return False

        # 跳蚤市场与横幅室外场景具有极端横/竖密度失衡（hd/vd > 2.15），真实方形格子面板必均衡
        hd_vd_ratio = h_density / max(1e-6, v_density)
        if v_density <= 0.0 or hd_vd_ratio > 2.15:
            return False

        if has_strong_square_grid and h_density >= 0.0060 and v_density >= 0.0068:
            return True

        # 普通背包/仓库面板：要求竖线密度 >= 0.0110（彻底过滤海关/街区/室外 3D FPS 与改枪界面的低竖线密度误触发，
        # 横线冷启动放宽至 0.0076 修复 extra_08 暗色战局搜包漏唤醒！）
        min_h = 0.0072 if already_active else 0.0076
        min_v = 0.0102 if already_active else 0.0110
        return h_density >= min_h and v_density >= min_v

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
