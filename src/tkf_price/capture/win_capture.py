"""Windows 生产截屏后端：Win32 窗口/光标跟踪 + DXGI(dxcam) / mss 外部抓帧。

严格不读取游戏内存、不注入任何 DLL。
已修复：
- DXGI 静态帧返回 None 时复用上一帧（避免仓库/背包静止时悬浮窗反复消失与清缓存闪烁）
- 64 位 Win32 ctypes 显式签名（杜绝高 32 位 HWND 截断/溢出）
- 优先按 UnityWndClass 查找游戏窗口（避免同名浏览器标签页劫持）
- 多显示器 / 越界客户区自动平滑切至 mss（避免每帧抛 dxcam ValueError）
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import time
from ctypes import wintypes

import numpy as np

from tkf_price.capture.base import CaptureBackend, FrameGrab, WindowRect
from tkf_price.config import normalize_screenshot_hotkey

logger = logging.getLogger(__name__)

# Win32 COM 线程模型常量（工作线程初始化 DXGI/COM 必须显式绑定 MTA）
_COINIT_MULTITHREADED = 0x0
_DXGI_RETRY_COOLDOWN_SEC = 5.0

# 常见虚拟键码映射（用于快捷键触发扫描与清空价签）
VK_MAP: dict[str, int] = {
    "F1": 0x70,
    "F2": 0x71,
    "F3": 0x72,
    "F4": 0x73,
    "F5": 0x74,
    "F6": 0x75,
    "F7": 0x76,
    "F8": 0x77,
    "F9": 0x78,
    "F10": 0x79,
    "F11": 0x7A,
    "F12": 0x7B,
    "XBUTTON1": 0x05,
    "XBUTTON2": 0x06,
    "TAB": 0x09,
    "CAPSLOCK": 0x14,
    "PAUSE": 0x13,
    "PAGEUP": 0x21,
    "PAGEDOWN": 0x22,
    "END": 0x23,
    "HOME": 0x24,
    "INSERT": 0x2D,
    "DELETE": 0x2E,
    "SCROLLLOCK": 0x91,
    "GRAVE": 0xC0,
    "~": 0xC0,
    "`": 0xC0,
    **{f"NUMPAD{i}": 0x60 + i for i in range(10)},
}


class WindowsCaptureBackend(CaptureBackend):
    """仅限 Windows：自动跟踪 EscapeFromTarkov 客户区并高速外部抓帧。"""

    def __init__(
        self,
        window_title: str = "EscapeFromTarkov",
        manual_hotkey: str = "F2",
        clear_hotkey: str = "F3",
        map_hotkey: str = "",
        assistant_hotkey: str = "",
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsCaptureBackend 仅支持在 Windows 系统运行")

        self.window_title = window_title
        self.vk_code = VK_MAP.get(manual_hotkey.upper().strip(), 0)
        self.clear_vk_code = VK_MAP.get(clear_hotkey.upper().strip(), 0)
        self.map_vk_code = VK_MAP.get(map_hotkey.upper().strip(), 0)
        self.assistant_vk_code = VK_MAP.get(assistant_hotkey.upper().strip(), 0)
        self._prev_hotkey_down = False
        self._prev_clear_down = False
        self._prev_map_down = False
        self._prev_assistant_down = False

        self._user32 = ctypes.windll.user32
        self._configure_win32_signatures()
        # 构造时先读取一次清零 GetAsyncKeyState 的历史 LSB 锁存位，防止启动前按过快捷键导致首帧误触发
        if self.vk_code:
            self._user32.GetAsyncKeyState(self.vk_code)
        if self.clear_vk_code:
            self._user32.GetAsyncKeyState(self.clear_vk_code)
        if self.map_vk_code:
            self._user32.GetAsyncKeyState(self.map_vk_code)
        if self.assistant_vk_code:
            self._user32.GetAsyncKeyState(self.assistant_vk_code)

        self._dxcam_camera = None
        self._dxcam_size: tuple[int, int] | None = None
        self._dxcam_retry_after: float = 0.0
        self._driver_initialized = False
        self._com_initialized = False
        self._mss = None

        # 缓存最近一次有效帧与客户区：DXGI 在画面完全静止时返回 None，必须复用缓存帧而非视作失焦！
        self._last_frame_bgr: np.ndarray | None = None
        self._last_rect_sig: tuple[int, int, int, int] | None = None
        self._capture_error_streak: int = 0
        self._own_pid: int = os.getpid()
        # 记录在呼出本程序自身辅助窗（F4 地图 / F5 助手）前游戏是否处于前台，
        # 防止看图/查价瞬间抢焦点导致屏幕上已锁定的 F2 价签被误清空，同时不误把桌面/浏览器当作游戏前台。
        self._game_was_fg: bool = False
        # 注意：不在此处（Qt 主线程 STA）初始化 DXGI/GDI，延迟至 VisionWorker 后台线程首次抓帧时初始化，
        # 严格满足 Win32 COM 套间与 GDI ReleaseDC 同线程释放约束！

    def _configure_win32_signatures(self) -> None:
        """显式声明 64 位安全的 Win32 API 参数与返回类型。"""
        u = self._user32
        u.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        u.FindWindowW.restype = wintypes.HWND
        u.IsWindowVisible.argtypes = [wintypes.HWND]
        u.IsWindowVisible.restype = wintypes.BOOL
        u.IsIconic.argtypes = [wintypes.HWND]
        u.IsIconic.restype = wintypes.BOOL
        u.GetForegroundWindow.argtypes = []
        u.GetForegroundWindow.restype = wintypes.HWND
        if hasattr(u, "GetWindowThreadProcessId"):
            u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            u.GetWindowThreadProcessId.restype = wintypes.DWORD
        u.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        u.GetClientRect.restype = wintypes.BOOL
        u.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        u.ClientToScreen.restype = wintypes.BOOL
        u.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        u.GetCursorPos.restype = wintypes.BOOL
        u.GetAsyncKeyState.argtypes = [ctypes.c_int]
        u.GetAsyncKeyState.restype = ctypes.c_short

    def _ensure_worker_initialized(self) -> None:
        if self._driver_initialized:
            return
        self._driver_initialized = True
        try:
            ole32 = ctypes.windll.ole32
            ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
            ole32.CoInitializeEx.restype = ctypes.c_long
            hr = int(ole32.CoInitializeEx(None, _COINIT_MULTITHREADED))
            # S_OK (0) 或 S_FALSE (1) 表示当前线程需配对调用 CoUninitialize
            if hr in (0, 1):
                self._com_initialized = True
        except Exception:
            pass
        self._init_dxcam()

    def _init_dxcam(self) -> None:
        self._release_dxcam()
        try:
            import dxcam

            cam = dxcam.create(output_color="BGR")
            self._dxcam_camera = cam
            w = int(getattr(cam, "width", 0) or 0)
            h = int(getattr(cam, "height", 0) or 0)
            if w > 0 and h > 0:
                self._dxcam_size = (w, h)
            self._dxcam_retry_after = 0.0
            logger.info("Windows 截屏驱动已启用: DXGI (dxcam, %s)", self._dxcam_size)
        except Exception as exc:
            winerr = getattr(exc, "winerror", None)
            if winerr == -2147417850:  # RPC_E_CHANGED_MODE: QThread STA 套间下不可切换 MTA，永久使用 mss 不再每 5 秒重试刷屏
                logger.info("当前线程 COM 模式与 DXGI 冲突 (RPC_E_CHANGED_MODE)，已稳定使用 mss 截屏")
                self._dxcam_retry_after = 0.0
            else:
                logger.info("DXGI (dxcam) 暂不可用，回退至 mss: %s", exc)
                self._dxcam_retry_after = time.monotonic() + _DXGI_RETRY_COOLDOWN_SEC
            self._ensure_mss()

    def _release_dxcam(self) -> None:
        if self._dxcam_camera is not None:
            try:
                release_fn = getattr(self._dxcam_camera, "release", None)
                if callable(release_fn):
                    release_fn()
            except Exception:
                pass
            try:
                del self._dxcam_camera
            except Exception:
                pass
            self._dxcam_camera = None
            self._dxcam_size = None

    def _ensure_mss(self) -> None:
        if self._mss is None:
            import mss

            self._mss = mss.mss()

    def _is_own_process_window(self, hwnd: int) -> bool:
        if not hwnd or not hasattr(self._user32, "GetWindowThreadProcessId"):
            return False
        pid = wintypes.DWORD(0)
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value) == self._own_pid

    def _find_game_window(self) -> tuple[int, WindowRect] | None:
        # 优先精确匹配 Unity 窗口类名，避免同名浏览器标签页/资源管理器窗口劫持抓帧
        hwnd = self._user32.FindWindowW("UnityWndClass", self.window_title)
        if not hwnd:
            hwnd = self._user32.FindWindowW(None, self.window_title)
        if not hwnd:
            self._game_was_fg = False
            return None
        if not self._user32.IsWindowVisible(hwnd) or self._user32.IsIconic(hwnd):
            self._game_was_fg = False
            return None

        fg = self._user32.GetForegroundWindow()
        if fg == hwnd:
            self._game_was_fg = True
            is_fg = True
        elif fg and self._game_was_fg and self._is_own_process_window(fg):
            # 游戏前台状态下呼出本程序 F4 地图 / F5 查价窗：保持逻辑前台态，
            # 既保留已锁定的 F2 价签，也支持在启用防截屏保护时继续按 F2 重扫
            is_fg = True
        else:
            self._game_was_fg = False
            is_fg = False

        client_rect = wintypes.RECT()
        if not self._user32.GetClientRect(hwnd, ctypes.byref(client_rect)):
            return None
        pt_tl = wintypes.POINT(client_rect.left, client_rect.top)
        pt_br = wintypes.POINT(client_rect.right, client_rect.bottom)
        self._user32.ClientToScreen(hwnd, ctypes.byref(pt_tl))
        self._user32.ClientToScreen(hwnd, ctypes.byref(pt_br))

        w = pt_br.x - pt_tl.x
        h = pt_br.y - pt_tl.y
        if w < 320 or h < 240:
            return None

        return int(hwnd), WindowRect(
            left=int(pt_tl.x),
            top=int(pt_tl.y),
            width=int(w),
            height=int(h),
            is_foreground=is_fg,
        )

    def _get_cursor_rel(self, rect: WindowRect) -> tuple[int, int] | None:
        pt = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(pt)):
            return None
        rx = int(pt.x) - rect.left
        ry = int(pt.y) - rect.top
        if 0 <= rx < rect.width and 0 <= ry < rect.height:
            return rx, ry
        return None

    def set_hotkeys(
        self,
        scan_hotkey: str,
        clear_hotkey: str,
        map_hotkey: str | None = None,
        assistant_hotkey: str | None = None,
    ) -> None:
        """热更新配置时在线切换触发键、清空键、地图呼出键与战局助手呼出键。"""
        self.vk_code = VK_MAP.get(scan_hotkey.upper().strip(), 0)
        self.clear_vk_code = VK_MAP.get(clear_hotkey.upper().strip(), 0)
        self._prev_hotkey_down = False
        self._prev_clear_down = False
        if self.vk_code:
            self._user32.GetAsyncKeyState(self.vk_code)
        if self.clear_vk_code:
            self._user32.GetAsyncKeyState(self.clear_vk_code)
        if map_hotkey is not None:
            self.map_vk_code = VK_MAP.get(map_hotkey.upper().strip(), 0)
            self._prev_map_down = False
            if self.map_vk_code:
                self._user32.GetAsyncKeyState(self.map_vk_code)
        if assistant_hotkey is not None:
            self.assistant_vk_code = VK_MAP.get(assistant_hotkey.upper().strip(), 0)
            self._prev_assistant_down = False
            if self.assistant_vk_code:
                self._user32.GetAsyncKeyState(self.assistant_vk_code)

    def _poll_hotkey_edge(self) -> bool:
        if not self.vk_code:
            return False
        state = self._user32.GetAsyncKeyState(self.vk_code)
        is_down = bool(state & 0x8000)
        # 同时检查 LSB 锁存位 (0x0001)：即便单帧处理 150ms+，玩家快速轻点 60ms 的快捷键也不会漏检
        was_tapped = bool(state & 0x0001)
        triggered = (is_down or was_tapped) and not self._prev_hotkey_down
        self._prev_hotkey_down = is_down
        return triggered

    def _poll_clear_edge(self) -> bool:
        if not self.clear_vk_code:
            return False
        state = self._user32.GetAsyncKeyState(self.clear_vk_code)
        is_down = bool(state & 0x8000)
        was_tapped = bool(state & 0x0001)
        triggered = (is_down or was_tapped) and not self._prev_clear_down
        self._prev_clear_down = is_down
        return triggered

    def poll_map_hotkey(self) -> bool:
        """边缘检测悬浮地图呼出/隐藏快捷键（如 F4）。"""
        if not self.map_vk_code:
            return False
        state = self._user32.GetAsyncKeyState(self.map_vk_code)
        is_down = bool(state & 0x8000)
        was_tapped = bool(state & 0x0001)
        triggered = (is_down or was_tapped) and not self._prev_map_down
        self._prev_map_down = is_down
        return triggered

    def poll_assistant_hotkey(self) -> bool:
        """边缘检测战局助手窗（离线查价/扫描记录）呼出/隐藏快捷键（如 F5）。"""
        if not self.assistant_vk_code:
            return False
        state = self._user32.GetAsyncKeyState(self.assistant_vk_code)
        is_down = bool(state & 0x8000)
        was_tapped = bool(state & 0x0001)
        triggered = (is_down or was_tapped) and not self._prev_assistant_down
        self._prev_assistant_down = is_down
        return triggered

    def poll_hotkeys(self) -> tuple[bool, bool]:
        """轻量轮询 (scan_pressed, clear_pressed)，零截屏开销。"""
        return self._poll_hotkey_edge(), self._poll_clear_edge()

    def is_game_foreground(self) -> bool:
        """严格检查游戏本身。不能借用允许地图/助手在前台的抓帧判定。"""
        if not self.window_title:
            return False
        u = self._user32
        hwnd = u.FindWindowW("UnityWndClass", self.window_title)
        return bool(hwnd and u.IsWindowVisible(hwnd) and not u.IsIconic(hwnd)
                    and u.GetForegroundWindow() == hwnd)

    def request_map_screenshot(self, hotkey: str = "PrtScr") -> bool:
        """发送游戏配置的单键截图。按键冲突、已有按键或前台变化时放弃本次。"""
        key = normalize_screenshot_hotkey(hotkey)
        vk = VK_MAP.get(key.upper(), 0)
        if key == "PrtScr":
            vk = 0x2C
        elif len(key) == 1:
            vk = ord(key)
        if not vk or vk in (
            getattr(self, "vk_code", 0),
            getattr(self, "clear_vk_code", 0),
            getattr(self, "map_vk_code", 0),
            getattr(self, "assistant_vk_code", 0),
        ):
            return False
        if not self.is_game_foreground():
            return False
        u = self._user32
        if any(u.GetAsyncKeyState(code) & 0x8000 for code in (0x10, 0x11, 0x12, 0x5B, 0x5C, vk)):
            return False

        if key == "PrtScr":
            input_vk, scan, flags = vk, 0x37, 0x0001
        else:
            # MAPVK_VK_TO_VSC_EX 保留 E0 前缀，区分 Home/Insert 等独立扩展键与数字小键盘。
            map_key = u.MapVirtualKeyW
            map_key.argtypes = [wintypes.UINT, wintypes.UINT]
            map_key.restype = wintypes.UINT
            mapped = int(map_key(vk, 4))
            prefix, scan = mapped >> 8, mapped & 0xFF
            if not scan or prefix not in (0, 0xE0):
                return False
            input_vk = 0  # KEYEVENTF_SCANCODE 时使用扫描码，避免被当前修饰键/布局重新解释。
            flags = 0x0008 | (0x0001 if prefix == 0xE0 else 0)

        class KeyboardInput(ctypes.Structure):
            _fields_ = [("vk", wintypes.WORD), ("scan", wintypes.WORD),
                        ("flags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("extra", ctypes.c_size_t)]

        class InputData(ctypes.Union):
            # INPUT 的联合体按最大的 MOUSEINPUT 对齐。
            _fields_ = [("key", KeyboardInput), ("mouse", ctypes.c_byte * (32 if ctypes.sizeof(ctypes.c_void_p) == 8 else 24))]

        class Input(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("data", InputData)]

        events = (Input * 2)()
        for event, event_flags in zip(events, (flags, flags | 0x0002), strict=True):
            event.type = 1
            event.data.key = KeyboardInput(input_vk, scan, event_flags, 0, 0)
        send = u.SendInput
        send.argtypes = [wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int]
        send.restype = wintypes.UINT
        if not self.is_game_foreground():
            return False
        sent = send(2, events, ctypes.sizeof(Input))
        if sent == 1:
            # 按下已生效，尽力释放同一按键。绝不重发按下，也不把半次输入报告为成功。
            release = (Input * 1)(events[1])
            if send(1, release, ctypes.sizeof(Input)) != 1:
                logger.warning("截图键 %s 的释放事件未送达", key)
        return sent == 2

    def get_foreground_window_rect(self) -> WindowRect | None:
        """零截屏开销查询塔科夫窗口矩形与前台状态（供快捷键模式待机使用）。"""
        found = self._find_game_window()
        return found[1] if found is not None else None

    def grab_single_frame(self) -> FrameGrab | None:
        """立即抓取一帧当前塔科夫前台画面（专供快捷键触发高精度扫描与轻量化关包检测）。"""
        self._ensure_worker_initialized()
        found = self._find_game_window()
        if found is None:
            self._last_frame_bgr = None
            self._last_rect_sig = None
            return None
        _, rect = found
        if not rect.is_foreground:
            return FrameGrab(
                frame_bgr=np.empty((0, 0, 3), dtype=np.uint8),
                window_rect=rect,
                cursor_rel_pos=None,
                manual_hotkey_pressed=False,
            )
        frame_bgr = self._capture_region(rect)
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        return FrameGrab(
            frame_bgr=frame_bgr,
            window_rect=rect,
            cursor_rel_pos=self._get_cursor_rel(rect),
            manual_hotkey_pressed=False,
        )

    def grab(self) -> FrameGrab | None:
        self._ensure_worker_initialized()
        found = self._find_game_window()
        if found is None:
            self._last_frame_bgr = None
            self._last_rect_sig = None
            return None
        _, rect = found
        if not rect.is_foreground:
            self._last_frame_bgr = None
            self._last_rect_sig = None
            return FrameGrab(
                frame_bgr=np.empty((0, 0, 3), dtype=np.uint8),
                window_rect=rect,
                cursor_rel_pos=None,
                manual_hotkey_pressed=False,
            )

        frame_bgr = self._capture_region(rect)
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        return FrameGrab(
            frame_bgr=frame_bgr,
            window_rect=rect,
            cursor_rel_pos=self._get_cursor_rel(rect),
            manual_hotkey_pressed=self._poll_hotkey_edge(),
        )

    def _dxcam_supports_rect(self, rect: WindowRect) -> bool:
        if self._dxcam_camera is None:
            return False
        if rect.left < 0 or rect.top < 0:
            return False
        if self._dxcam_size is not None:
            dw, dh = self._dxcam_size
            if (rect.left + rect.width) > dw or (rect.top + rect.height) > dh:
                return False
        return True

    def _capture_region(self, rect: WindowRect) -> np.ndarray | None:
        rect_sig = (rect.left, rect.top, rect.width, rect.height)

        # 若此前因 Alt+Tab / UAC / 独占全屏切换导致 DXGI_ERROR_ACCESS_LOST，冷却期后自动重建 DXGI
        if (
            self._dxcam_camera is None
            and self._dxcam_retry_after > 0.0
            and time.monotonic() >= self._dxcam_retry_after
        ):
            self._init_dxcam()

        if self._dxcam_supports_rect(rect):
            region = (rect.left, rect.top, rect.left + rect.width, rect.top + rect.height)
            try:
                frame = self._dxcam_camera.grab(region=region)
                if frame is not None and frame.size > 0:
                    self._last_frame_bgr = frame
                    self._last_rect_sig = rect_sig
                    self._capture_error_streak = 0
                    return frame
                # DXGI 桌面复制在画面无刷新时正常返回 None：复用上一帧，绝不触发清缓存/隐藏悬浮窗！
                if self._last_frame_bgr is not None and self._last_rect_sig == rect_sig:
                    self._capture_error_streak = 0
                    return self._last_frame_bgr
                # 首次抓帧遇到 DXGI None（刚切入完全静止画面），临时用 mss 补一帧底图
                self._ensure_mss()
            except Exception as exc:
                logger.warning("dxcam 抓帧异常，暂切 mss 并将在 %.0fs 后自动尝试重建 DXGI: %s", _DXGI_RETRY_COOLDOWN_SEC, exc)
                self._release_dxcam()
                self._dxcam_retry_after = time.monotonic() + _DXGI_RETRY_COOLDOWN_SEC
                self._ensure_mss()
        else:
            self._ensure_mss()

        if self._mss is not None:
            monitor = {
                "left": rect.left,
                "top": rect.top,
                "width": rect.width,
                "height": rect.height,
            }
            try:
                shot = self._mss.grab(monitor)
                bgra = np.asarray(shot, dtype=np.uint8)
                frame = bgra[:, :, :3].copy()
                self._last_frame_bgr = frame
                self._last_rect_sig = rect_sig
                self._capture_error_streak = 0
                return frame
            except Exception as exc:
                self._capture_error_streak += 1
                # 高负载单帧偶发 GDI 截屏失败时先复用最近帧防闪烁，连续失败 >=3 次再重建 mss
                if (
                    self._capture_error_streak < 3
                    and self._last_frame_bgr is not None
                    and self._last_rect_sig == rect_sig
                ):
                    return self._last_frame_bgr
                logger.warning("mss 抓帧异常，尝试重置 mss 句柄: %s", exc)
                try:
                    self._mss.close()
                except Exception:
                    pass
                self._mss = None
        return None

    def close(self) -> None:
        self._last_frame_bgr = None
        self._last_rect_sig = None
        self._release_dxcam()
        if self._mss is not None:
            try:
                self._mss.close()
            except Exception:
                pass
            self._mss = None
        if self._com_initialized:
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass
            self._com_initialized = False
        self._driver_initialized = False
