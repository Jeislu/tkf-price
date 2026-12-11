"""系统托盘菜单：支持 PvP/PvE 切换、暂停、立即同步物价、开关调试框与退出。"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def _create_tray_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor("#111827"))
    painter.setPen(QColor("#FF4D4F"))
    painter.drawRoundedRect(4, 4, 56, 56, 12, 12)
    font = QFont("Arial")
    font.setPixelSize(34)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor("#FDE68A"))
    painter.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "₽")
    painter.end()
    return QIcon(pix)


class TrayController:
    """管理极简系统托盘交互。"""

    def __init__(
        self,
        initial_mode: str,
        on_toggle_pause: Callable[[bool], None],
        on_switch_mode: Callable[[str], None],
        on_refresh_prices: Callable[[], None],
        on_toggle_debug: Callable[[bool], None],
        on_quit: Callable[[], None],
        on_check_update: Callable[[], None] | None = None,
        initial_trigger_mode: str = "hotkey",
        scan_hotkey: str = "F2",
        map_hotkey: str = "F4",
        assistant_hotkey: str = "F5",
        on_switch_trigger_mode: Callable[[str], None] | None = None,
        on_toggle_map: Callable[[], None] | None = None,
        on_toggle_assistant: Callable[[], None] | None = None,
        on_open_settings: Callable[[], None] | None = None,
    ) -> None:
        self.tray = QSystemTrayIcon(_create_tray_icon())
        self.tray.setToolTip("塔科夫物价悬浮窗")

        menu = QMenu()
        self._status_action = QAction("状态：初始化中...", menu)
        self._status_action.setEnabled(False)
        menu.addAction(self._status_action)
        menu.addSeparator()

        map_label = (
            f"打开中文地图 ({map_hotkey.upper()})" if map_hotkey.strip() else "打开中文地图"
        )
        self._map_action = QAction(map_label, menu)
        if on_toggle_map is not None:
            self._map_action.triggered.connect(lambda _checked=False: on_toggle_map())
        else:
            self._map_action.setEnabled(False)
        menu.addAction(self._map_action)

        asst_label = (
            f"查价与扫描记录 ({assistant_hotkey.upper()})"
            if assistant_hotkey.strip()
            else "查价与扫描记录"
        )
        self._assistant_action = QAction(asst_label, menu)
        if on_toggle_assistant is not None:
            self._assistant_action.triggered.connect(lambda _checked=False: on_toggle_assistant())
        else:
            self._assistant_action.setEnabled(False)
        menu.addAction(self._assistant_action)

        self._settings_action = QAction("设置...", menu)
        if on_open_settings is not None:
            self._settings_action.triggered.connect(lambda _checked=False: on_open_settings())
        else:
            self._settings_action.setEnabled(False)
        menu.addAction(self._settings_action)
        menu.addSeparator()

        self._pause_action = QAction("暂停识别", menu)
        self._pause_action.setCheckable(True)
        self._pause_action.toggled.connect(on_toggle_pause)
        menu.addAction(self._pause_action)

        # PvP / PvE 模式单选组
        mode_menu = menu.addMenu("游戏模式")
        mode_group = QActionGroup(mode_menu)
        self._pvp_action = QAction("PvP 正式服", mode_menu, checkable=True)
        self._pve_action = QAction("PvE 模式", mode_menu, checkable=True)
        mode_group.addAction(self._pvp_action)
        mode_group.addAction(self._pve_action)
        if initial_mode.lower() == "pve":
            self._pve_action.setChecked(True)
        else:
            self._pvp_action.setChecked(True)
        self._pvp_action.triggered.connect(lambda: on_switch_mode("pvp"))
        self._pve_action.triggered.connect(lambda: on_switch_mode("pve"))
        mode_menu.addAction(self._pvp_action)
        mode_menu.addAction(self._pve_action)

        # 触发模式切换（默认快捷键高精度单次锁屏扫描 / 可选后台持续识别）
        trigger_menu = menu.addMenu("识别模式")
        trigger_group = QActionGroup(trigger_menu)
        self._hotkey_mode_action = QAction(
            f"快捷键高精度 ({scan_hotkey.upper()} · 推荐)", trigger_menu, checkable=True
        )
        self._auto_mode_action = QAction("持续自动识别", trigger_menu, checkable=True)
        trigger_group.addAction(self._hotkey_mode_action)
        trigger_group.addAction(self._auto_mode_action)
        if initial_trigger_mode.lower() == "auto":
            self._auto_mode_action.setChecked(True)
        else:
            self._hotkey_mode_action.setChecked(True)
        if on_switch_trigger_mode is not None:
            self._hotkey_mode_action.triggered.connect(lambda: on_switch_trigger_mode("hotkey"))
            self._auto_mode_action.triggered.connect(lambda: on_switch_trigger_mode("auto"))
        trigger_menu.addAction(self._hotkey_mode_action)
        trigger_menu.addAction(self._auto_mode_action)

        refresh_action = QAction("立即更新物价库", menu)
        refresh_action.triggered.connect(lambda _checked=False: on_refresh_prices())
        menu.addAction(refresh_action)

        self._update_action = QAction("检查并热更新程序", menu)
        if on_check_update is not None:
            self._update_action.triggered.connect(lambda _checked=False: on_check_update())
        else:
            self._update_action.setEnabled(False)
        menu.addAction(self._update_action)

        debug_action = QAction("显示识别调试框", menu)
        debug_action.setCheckable(True)
        debug_action.toggled.connect(on_toggle_debug)
        menu.addAction(debug_action)

        menu.addSeparator()
        quit_action = QAction("退出", menu)
        # QAction.triggered(bool checked) 会传入 False；显式吞掉参数防止误绑到 shutdown(quit_app=...) 导致无法退出！
        quit_action.triggered.connect(lambda _checked=False: on_quit())
        menu.addAction(quit_action)

        # 强引用挂载到 self，防止 Python GC 提前销毁 QMenu 导致 Windows 右键托盘菜单空白或崩溃
        self._menu = menu
        self._mode_menu = mode_menu
        self._mode_group = mode_group
        self._trigger_menu = trigger_menu
        self._trigger_group = trigger_group
        self.tray.setContextMenu(self._menu)
        self.tray.show()

    def update_status(self, text: str) -> None:
        self._status_action.setText(f"状态：{text}")
        self.tray.setToolTip(f"塔科夫物价悬浮窗 - {text}")

    def sync_preferences(
        self,
        *,
        mode: str,
        trigger_mode: str,
        scan_hotkey: str,
        map_hotkey: str,
        assistant_hotkey: str | None = None,
    ) -> None:
        """配置热重载或设置窗口保存后同步托盘勾选状态与快捷键文案。"""
        if mode.lower() == "pve":
            self._pve_action.setChecked(True)
        else:
            self._pvp_action.setChecked(True)
        if trigger_mode.lower() == "auto":
            self._auto_mode_action.setChecked(True)
        else:
            self._hotkey_mode_action.setChecked(True)
        hk = (scan_hotkey or "F2").strip().upper()
        self._hotkey_mode_action.setText(f"快捷键高精度 ({hk} · 推荐)")
        mhk = (map_hotkey or "").strip().upper()
        self._map_action.setText(f"打开中文地图 ({mhk})" if mhk else "打开中文地图")
        if assistant_hotkey is not None:
            ahk = assistant_hotkey.strip().upper()
            self._assistant_action.setText(
                f"查价与扫描记录 ({ahk})" if ahk else "查价与扫描记录"
            )

    def set_update_hint(self, text: str) -> None:
        self._update_action.setText(text)

    def show_message(self, title: str, message: str, duration_ms: int = 3500) -> None:
        self.tray.showMessage(title, message, QSystemTrayIcon.MessageIcon.Information, duration_ms)

    def hide(self) -> None:
        """退出时立即隐藏系统托盘图标，避免 Windows 任务栏残留幽灵图标。"""
        self.tray.hide()
