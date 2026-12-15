"""图形化设置窗口：可视化修改快捷键、模式、档位阈值/配色、单格价、任务/藏身处角标与地图目录，保存后即时热重载。"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from tkf_price.config import (
    SCREENSHOT_HOTKEYS,
    AppConfig,
    load_config,
    normalize_screenshot_hotkey,
    save_config,
)
from tkf_price.overlay.eft_log_watcher import discover_eft_logs_dir

if TYPE_CHECKING:
    from tkf_price.overlay.map_viewer import MapViewerWindow

HOTKEY_OPTIONS: tuple[str, ...] = (
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "F7",
    "F8",
    "F9",
    "F10",
    "F11",
    "F12",
    "XBUTTON1",
    "XBUTTON2",
    "INSERT",
    "HOME",
    "END",
    "PAGEUP",
    "PAGEDOWN",
    "CAPSLOCK",
    "PAUSE",
    "~",
)

RESOLUTION_OPTIONS: tuple[tuple[str, str], ...] = (
    ("auto", "自动识别（推荐 · 1080p / 2K / 21:9 / 4K）"),
    ("1920x1080", "1920 × 1080 (1080p)"),
    ("2560x1440", "2560 × 1440 (2K / 1440p)"),
    ("2560x1080", "2560 × 1080 (21:9 1080p 带鱼屏)"),
    ("3440x1440", "3440 × 1440 (21:9 2K 带鱼屏)"),
    ("3840x2160", "3840 × 2160 (4K / 2160p)"),
    ("1728x1080", "1728 × 1080 (16:10 拉伸)"),
    ("1440x1080", "1440 × 1080 (4:3 拉伸)"),
    ("2304x1440", "2304 × 1440 (16:10 2K)"),
    ("1920x1440", "1920 × 1440 (4:3 2K)"),
)

_SETTINGS_QSS = """
QDialog {
    background-color: #11151C;
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "PingFang SC", sans-serif;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #2A3548;
    border-radius: 5px;
    background-color: #151B24;
    padding: 6px;
}
QTabBar::tab {
    background-color: #1A2230;
    color: #94A3B8;
    border: 1px solid #2A3548;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    padding: 7px 12px;
    margin-right: 3px;
}
QTabBar::tab:selected {
    background-color: #151B24;
    color: #7EE9D3;
    font-weight: bold;
    border-color: #117465;
}
QGroupBox {
    border: 1px solid #283344;
    border-radius: 5px;
    margin-top: 10px;
    padding-top: 12px;
    font-weight: bold;
    color: #7EE9D3;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}
QLabel {
    color: #E2E8F0;
}
QCheckBox {
    color: #E2E8F0;
    spacing: 8px;
    padding: 2px 0;
}
QWidget:focus { outline: none; }
QPushButton:focus, QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QPlainTextEdit:focus {
    border: 2px solid #74E5CD;
}
QCheckBox:focus { color: #7EE9D3; }
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #70859B;
    border-radius: 3px;
    background-color: #0F172A;
}
QCheckBox::indicator:checked { background-color: #74E5CD; border-color: #74E5CD; }
QCheckBox::indicator:disabled { background-color: #252F3C; border-color: #526578; }
QCheckBox::indicator:checked:disabled { background-color: #8FA4B8; border-color: #8FA4B8; }
QCheckBox::indicator:focus { border-color: #FFFFFF; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #0F172A;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 22px;
}
QComboBox QAbstractItemView {
    background-color: #0F172A;
    color: #F8FAFC;
    selection-background-color: #117465;
    selection-color: #FFFFFF;
}
QPushButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 6px 14px;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #A1B4C9;
}
QPushButton#SavePrimaryBtn {
    background-color: #117465;
    border-color: #0C645B;
    color: #FFFBEB;
    font-weight: bold;
}
QPushButton#SavePrimaryBtn:hover {
    background-color: #0C645B;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #334155;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #65D9C3;
    width: 13px;
    height: 13px;
    margin: -4px 0;
    border-radius: 6px;
}
QScrollArea, QScrollArea > QWidget > QWidget {
    background-color: #151B24;
}
QScrollBar:vertical {
    background-color: #151B24;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background-color: #475569;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


class _ColorSwatchButton(QPushButton):
    """可视化十六进制颜色选择按钮。"""

    def __init__(self, initial_hex: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._hex = "#FFFFFF"
        self.setFixedWidth(96)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.set_color(initial_hex)
        self.clicked.connect(self._pick_color)

    @property
    def color_hex(self) -> str:
        return self._hex

    def set_color(self, hex_str: str) -> None:
        c = QColor(hex_str)
        if not c.isValid():
            c = QColor("#E5E7EB")
        self._hex = c.name().upper()
        # 对任意自定义色选择与背景对比更强的黑字或白字。
        linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
                  for v in (c.redF(), c.greenF(), c.blueF())]
        luma = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
        fg = "#000000" if (luma + 0.05) ** 2 >= 0.0525 else "#FFFFFF"
        self.setText(self._hex)
        self.setStyleSheet(
            f"QPushButton {{ background-color: {self._hex}; color: {fg}; "
            f"border: 1px solid #475569; border-radius: 4px; font-weight: bold; padding: 3px 6px; }}"
        )

    def _pick_color(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._hex), self, "选择价值档位颜色")
        if chosen.isValid():
            self.set_color(chosen.name())


def _populate_hotkey_combo(combo: QComboBox, *, allow_empty: bool) -> None:
    combo.clear()
    if allow_empty:
        combo.addItem("（禁用）", "")
    for key in HOTKEY_OPTIONS:
        combo.addItem(key, key)


def _select_combo_data(combo: QComboBox, value: str, *, case_insensitive: bool = True) -> None:
    target = value.strip()
    cmp_target = target.upper() if case_insensitive else target
    for i in range(combo.count()):
        data = str(combo.itemData(i) or "")
        cmp_data = data.upper() if case_insensitive else data
        if cmp_data == cmp_target:
            combo.setCurrentIndex(i)
            return
    if target:
        combo.addItem(target, target)
        combo.setCurrentIndex(combo.count() - 1)


class _ScreenshotKeyCombo(QComboBox):
    """在控件聚焦时录入单键，也可从列表选择系统拦截的按键。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setPlaceholderText("请选择支持的单键")
        for key in SCREENSHOT_HOTKEYS:
            self.addItem(key, key)
        self.setMaxVisibleItems(12)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter,
                   Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Space):
            super().keyPressEvent(event)
            return
        mods = event.modifiers()
        name = QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText).upper()
        name = {"INS": "INSERT", "DEL": "DELETE", "PGUP": "PAGEUP", "PGDOWN": "PAGEDOWN"}.get(name, name)
        if mods & Qt.KeyboardModifier.KeypadModifier and name.isdigit():
            name = "NUMPAD" + name
        if mods & ~Qt.KeyboardModifier.KeypadModifier:
            name = ""
        self.setCurrentIndex(self.findData(normalize_screenshot_hotkey(name)))
        event.accept()

    def wheelEvent(self, event) -> None:
        # 滚动设置页不应意外改变定时发送的键。
        event.ignore()


def merge_form_updates(original: AppConfig, edited: AppConfig, latest: AppConfig) -> AppConfig:
    """把实际编辑的字段覆盖到最新配置。并行维护的清单按增删差量合并。"""
    result = copy.deepcopy(latest)

    def merge(old, draft, live):
        for field in fields(old):
            key = field.name
            before, after = getattr(old, key), getattr(draft, key)
            if before == after:
                continue
            if is_dataclass(before):
                merge(before, after, getattr(live, key))
            elif key == "wishlist_items":
                removed = {x.casefold() for x in before} - {x.casefold() for x in after}
                kept = [x for x in live.wishlist_items if x.casefold() not in removed]
                known = {x.casefold() for x in before + kept}
                live.wishlist_items = kept + [x for x in after if x.casefold() not in known]
            else:
                setattr(live, key, copy.deepcopy(after))

    merge(original, edited, result)
    return result


class _SettingCheckBox(QCheckBox):
    """深色面板上保留原生键盘与读屏语义，给选中状态补一个高对比勾。"""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self.isChecked():
            return
        options = QStyleOptionButton()
        self.initStyleOption(options)
        rect = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, options, self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(rect.center())
        pen = QPen(QColor("#09221F"), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(-4, 0, -1, 3)
        painter.drawLine(-1, 3, 5, -3)
        painter.end()


class SettingsDialog(QDialog):
    """塔科夫物价悬浮窗图形化配置界面（保存后原子落盘 config.yaml 并即时生效）。"""

    def __init__(
        self,
        cfg: AppConfig,
        config_file: Path,
        on_saved: Callable[[AppConfig], None] | None = None,
        parent: QWidget | None = None,
        *,
        map_viewer: MapViewerWindow | None = None,
        current_config: Callable[[], AppConfig] | None = None,
        health: Callable[[], str] | None = None,
        repair: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._map_viewer = map_viewer
        self._current_config = current_config
        self._health, self._repair = health, repair
        self._testing_position = False
        self._base_cfg = copy.deepcopy(cfg)
        self._config_file = config_file
        self._on_saved = on_saved

        self.setWindowTitle("逃离塔科夫物价悬浮窗 - 设置")
        self.setMinimumSize(598, 500)
        self.resize(730, 710)
        self.setStyleSheet(_SETTINGS_QSS)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._scrollable(self._build_general_tab()), "常规与快捷键")
        self._tabs.addTab(self._scrollable(self._build_display_tab()), "物价与显示")
        self._tabs.addTab(self._scrollable(self._build_badges_maps_tab()), "任务与愿望单")
        self._tabs.addTab(self._scrollable(self._build_maps_tab()), "地图")
        self._tabs.addTab(self._scrollable(self._build_map_appearance_tab()), "地图外观")
        self._maintenance = self._scrollable(self._build_maintenance_tab())
        self._tabs.addTab(self._maintenance, "检查与维护")
        self._tabs.currentChanged.connect(
            lambda i: self.refresh_health() if self._tabs.widget(i) is self._maintenance else None
        )
        main_layout.addWidget(self._tabs, 1)

        path_hint = QLabel(f"配置文件：{self._config_file}", self)
        path_hint.setStyleSheet("color: #A1B4C9; font-size: 13px;")
        path_hint.setWordWrap(True)
        main_layout.addWidget(path_hint)

        btn_row = QHBoxLayout()
        reset_btn = QPushButton("恢复默认", self)
        reset_btn.clicked.connect(self._reset_defaults)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch(1)

        cancel_btn = QPushButton("取消", self)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("保存并立即生效", self)
        save_btn.setObjectName("SavePrimaryBtn")
        save_btn.clicked.connect(self._on_save_clicked)
        btn_row.addWidget(save_btn)
        main_layout.addLayout(btn_row)

        self.load_from_config(cfg)

    def _build_general_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        self._quick_health = self._hint("", tab)
        inspect_btn = QPushButton("检查与修复", tab)
        inspect_btn.clicked.connect(lambda: self._tabs.setCurrentWidget(self._maintenance))
        layout.addWidget(self._hbox(self._quick_health, inspect_btn))
        game_box = QGroupBox("PvE · 识别与分辨率", tab)
        game_form = QFormLayout(game_box)
        game_form.setSpacing(8)

        self._trigger_combo = QComboBox(game_box)
        self._trigger_combo.addItem("按快捷键扫描一次（默认）", "hotkey")
        self._trigger_combo.addItem("后台持续自动识别", "auto")
        game_form.addRow("识别触发模式：", self._trigger_combo)

        self._res_combo = QComboBox(game_box)
        for val, label in RESOLUTION_OPTIONS:
            self._res_combo.addItem(label, val)
        game_form.addRow("分辨率适配：", self._res_combo)

        self._cell_override_spin = QSpinBox(game_box)
        self._cell_override_spin.setRange(0, 140)
        self._cell_override_spin.setSpecialValueText("0（自动检测）")
        self._cell_override_spin.setSuffix(" px")
        game_form.addRow("单格像素微调：", self._cell_override_spin)
        layout.addWidget(game_box)

        hk_box = QGroupBox("全局快捷键", tab)
        hk_form = QFormLayout(hk_box)
        hk_form.setSpacing(8)

        self._scan_hk_combo = QComboBox(hk_box)
        _populate_hotkey_combo(self._scan_hk_combo, allow_empty=False)
        hk_form.addRow("全屏高精度扫描：", self._scan_hk_combo)

        self._clear_hk_combo = QComboBox(hk_box)
        _populate_hotkey_combo(self._clear_hk_combo, allow_empty=True)
        hk_form.addRow("隐藏/清空价签：", self._clear_hk_combo)

        self._map_hk_combo = QComboBox(hk_box)
        _populate_hotkey_combo(self._map_hk_combo, allow_empty=True)
        hk_form.addRow("呼出/隐藏中文地图：", self._map_hk_combo)

        self._assistant_hk_combo = QComboBox(hk_box)
        _populate_hotkey_combo(self._assistant_hk_combo, allow_empty=True)
        hk_form.addRow("呼出/隐藏查价助手：", self._assistant_hk_combo)
        hk_form.addRow(self._hint("两种模式均可用隐藏键清屏。按扫描键重新显示，切出游戏自动隐藏。", hk_box))
        layout.addWidget(hk_box)

        layout.addStretch(1)
        return tab

    def _build_display_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        price_box = QGroupBox("物价口径与显示", tab)
        price_form = QFormLayout(price_box)
        price_form.setSpacing(8)

        self._depth_cb = _SettingCheckBox("按需查询公开 PvE 挂单", price_box)
        price_form.addRow("跳蚤市场", self._depth_cb)
        price_form.addRow(self._hint(
            "「市」取挂单第 5%–10% 的均价。少于 20 单优先用本机历史「历」，其次用公开历史「估」。"
            "商人价更高或缺少可靠历史时标「商」。仅向 Tarkovstammtisch 发送公开物品 ID 和 PvE 模式，关闭后使用有效缓存。",
            price_box,
        ))
        self._deduct_fee_cb = _SettingCheckBox("扣除预估手续费后与商人取高（缺计费基准时不扣）", price_box)
        self._deduct_fee_cb.toggled.connect(
            lambda checked: self._intel_spin.setEnabled(bool(checked))
        )
        self._deduct_fee_cb.toggled.connect(
            lambda checked: self._hideout_management_spin.setEnabled(bool(checked))
        )
        price_form.addRow("", self._deduct_fee_cb)

        self._intel_spin = QSpinBox(price_box)
        self._intel_spin.setRange(0, 3)
        self._intel_spin.setSuffix(" 级（3 级基础减免 30%）")
        price_form.addRow("藏身处情报中心：", self._intel_spin)

        self._hideout_management_spin = QSpinBox(price_box)
        self._hideout_management_spin.setRange(0, 50)
        self._hideout_management_spin.setSuffix(" 级（手填，仅情报中心 3 级生效）")
        price_form.addRow("藏身处管理技能：", self._hideout_management_spin)

        self._price_mode_combo = QComboBox(price_box)
        self._price_mode_combo.addItem("显示物品总价（默认，如 12.5万）", "total")
        self._price_mode_combo.addItem("多格物品显示单格均价（如 3.1万/格）", "per_slot")
        price_form.addRow("价签数值口径：", self._price_mode_combo)

        self._tier_per_slot_cb = _SettingCheckBox("按单格价值（而非总价）划分四档稀有度颜色", price_box)
        price_form.addRow("", self._tier_per_slot_cb)

        self._region_totals_cb = _SettingCheckBox("在检测到的容器/背包/仓库上方显示总价汇总条", price_box)
        price_form.addRow("", self._region_totals_cb)

        self._font_size_spin = QSpinBox(price_box)
        self._font_size_spin.setRange(8, 18)
        self._font_size_spin.setSuffix(" px（1080p 基准）")
        price_form.addRow("价签基准字号：", self._font_size_spin)

        self._show_low_conf_cb = _SettingCheckBox("显示低置信度估算价（带 ? 提示，可能增加误标）", price_box)
        price_form.addRow("", self._show_low_conf_cb)
        layout.addWidget(price_box)

        tier_box = QGroupBox("RPG 四档价值阈值与配色（点击色块自定义颜色）", tab)
        tier_form = QFormLayout(tier_box)
        tier_form.setSpacing(7)

        self._white_color_btn = _ColorSwatchButton("#E5E7EB", tier_box)
        tier_form.addRow("普通（白档）配色：", self._white_color_btn)

        self._blue_spin = QSpinBox(tier_box)
        self._blue_spin.setRange(1_000, 50_000_000)
        self._blue_spin.setSingleStep(5_000)
        self._blue_spin.setSuffix(" ₽")
        self._blue_color_btn = _ColorSwatchButton("#4EA8FF", tier_box)
        tier_form.addRow("精良（蓝档）下限：", self._hbox(self._blue_spin, self._blue_color_btn))

        self._purple_spin = QSpinBox(tier_box)
        self._purple_spin.setRange(2_000, 50_000_000)
        self._purple_spin.setSingleStep(10_000)
        self._purple_spin.setSuffix(" ₽")
        self._purple_color_btn = _ColorSwatchButton("#C084FC", tier_box)
        tier_form.addRow("稀有（紫档）下限：", self._hbox(self._purple_spin, self._purple_color_btn))

        self._red_spin = QSpinBox(tier_box)
        self._red_spin.setRange(5_000, 100_000_000)
        self._red_spin.setSingleStep(50_000)
        self._red_spin.setSuffix(" ₽")
        self._red_color_btn = _ColorSwatchButton("#FF7886", tier_box)
        tier_form.addRow("大红（红档）下限：", self._hbox(self._red_spin, self._red_color_btn))
        layout.addWidget(tier_box)

        layout.addStretch(1)
        return tab

    def _build_badges_maps_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        badge_box = QGroupBox("拾取建议与需求角标", tab)
        badge_layout = QVBoxLayout(badge_box)
        badge_layout.setSpacing(7)
        self._pickup_cb = _SettingCheckBox("显示拾取建议和高单格价值提示", badge_box)
        self._pickup_cb.setToolTip("结合个人目标、愿望单、市场风险与单格价值。关闭后保留缺口和风险提示。")
        badge_layout.addWidget(self._pickup_cb)

        self._show_quest_cb = _SettingCheckBox("在任务所需物品左上角显示「任」角标", badge_box)
        self._show_quest_cb.toggled.connect(
            lambda checked: self._quest_fir_cb.setEnabled(bool(checked))
        )
        badge_layout.addWidget(self._show_quest_cb)

        self._quest_fir_cb = _SettingCheckBox("仅标记需要战局带出 (FIR) 的任务物品（推荐，最防手滑）", badge_box)
        badge_layout.addWidget(self._quest_fir_cb)

        self._show_hideout_cb = _SettingCheckBox("在藏身处升级材料左上角显示「藏」角标", badge_box)
        self._show_hideout_cb.toggled.connect(
            lambda checked: self._hideout_fir_cb.setEnabled(bool(checked))
        )
        badge_layout.addWidget(self._show_hideout_cb)

        self._hideout_fir_cb = _SettingCheckBox("仅标记需要战局带出 (FIR) 的藏身处材料", badge_box)
        badge_layout.addWidget(self._hideout_fir_cb)
        layout.addWidget(badge_box)

        wl_box = QGroupBox("自定义愿望单高亮（命中叠加金框 + ★ 角标）", tab)
        wl_layout = QVBoxLayout(wl_box)
        wl_layout.setSpacing(6)

        self._wl_enabled_cb = _SettingCheckBox("启用愿望单金框高亮（亦可在 F5 查价窗一键添加/移除）", wl_box)
        self._wl_enabled_cb.toggled.connect(
            lambda checked: self._wl_text.setEnabled(bool(checked))
        )
        wl_layout.addWidget(self._wl_enabled_cb)

        self._merge_info = self._hint("", wl_box)
        self._merge_info.hide()
        wl_layout.addWidget(self._merge_info)
        self._wl_text = QPlainTextEdit(wl_box)
        self._wl_text.setTabChangesFocus(True)
        self._wl_text.setFixedHeight(68)
        self._wl_text.setPlaceholderText("每行或用逗号分隔关键字，支持中文/简称/英文，如：显卡, LEDX, 软管, 东316")
        self._wl_text.setStyleSheet(
            "background-color: #0F172A; color: #FEF08A; border: 1px solid #334155; "
            "border-radius: 4px; padding: 4px 6px; font-size: 13px;"
        )
        wl_layout.addWidget(self._wl_text)
        layout.addWidget(wl_box)

        assistant_box = QGroupBox("战局助手", tab)
        assistant_layout = QVBoxLayout(assistant_box)
        self._assistant_enabled_cb = _SettingCheckBox("启用战局助手（查价、目标与扫描历史）", assistant_box)
        assistant_layout.addWidget(self._assistant_enabled_cb)
        self._assistant_excl_cb = _SettingCheckBox("请求 Windows 在捕获画面时排除助手窗口", assistant_box)
        assistant_layout.addWidget(self._assistant_excl_cb)
        layout.addWidget(assistant_box)

        layout.addStretch(1)
        return tab

    def _build_maintenance_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        health_box = QGroupBox("本机可用性", tab)
        health_layout = QVBoxLayout(health_box)
        self._health_text = self._hint("", health_box)
        self._health_text.setTextFormat(Qt.TextFormat.PlainText)
        health_layout.addWidget(self._health_text)
        actions = QHBoxLayout()
        self._repair_buttons = []
        for action, text in (("prices", "刷新物品"), ("icons", "补全图标"), ("models", "修复模型")):
            btn = QPushButton(text, health_box)
            btn.setEnabled(self._repair is not None)
            btn.clicked.connect(lambda _checked=False, key=action: self._repair(key))
            actions.addWidget(btn)
            self._repair_buttons.append(btn)
        check = QPushButton("重新检查", health_box)
        check.clicked.connect(self.refresh_health)
        actions.addWidget(check)
        health_layout.addLayout(actions)
        health_layout.addWidget(self._hint("请在地图页设置日志与截图目录。没有图标或模型时仍可查已缓存的文字资料。", health_box))
        layout.addWidget(health_box)
        upd_box = QGroupBox("程序更新", tab)
        upd_layout = QVBoxLayout(upd_box)
        self._update_enabled_cb = _SettingCheckBox("启动时后台静默检查 GitHub 新版本", upd_box)
        upd_layout.addWidget(self._update_enabled_cb)
        update_btn = QPushButton("检查程序更新", upd_box)
        update_btn.setEnabled(self._repair is not None)
        update_btn.clicked.connect(lambda: self._repair("update"))
        upd_layout.addWidget(update_btn)
        upd_layout.addWidget(self._hint("本地改动或未发布的源码包将保留原样。自动更新仅适用于可验证的版本。", upd_box))
        layout.addWidget(upd_box)

        layout.addStretch(1)
        return tab

    def refresh_health(self, *_args) -> None:
        status = self._health() if self._health else "未连接运行中的助手"
        self._quick_health.setText(status.splitlines()[0] if status else "等待本地检查")
        self._health_text.setText(status)

    def _build_maps_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setSpacing(12)

        auto_box = QGroupBox("进局与楼层自动化", tab)
        auto_form = QFormLayout(auto_box)
        auto_form.setSpacing(7)
        auto_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        self._auto_switch_logs_cb = _SettingCheckBox("根据官方游戏日志自动切换地图", auto_box)
        auto_form.addRow("", self._auto_switch_logs_cb)
        self._auto_show_hud_cb = _SettingCheckBox("进局自动显示小地图（默认关闭）", auto_box)
        self._auto_show_hud_cb.setToolTip("默认按地图快捷键开启小地图，开启后按所选间隔更新位置。勾选后新战局自动显示。")
        self._auto_floor_cb = _SettingCheckBox("按截图高度切换楼层", auto_box)
        auto_form.addRow("", self._hbox(self._auto_show_hud_cb, self._auto_floor_cb))

        self._logs_dir_edit = QLineEdit(auto_box)
        self._logs_dir_edit.setPlaceholderText("留空自动探测游戏 Logs 目录")
        browse_logs_btn = QPushButton("浏览...", auto_box)
        browse_logs_btn.clicked.connect(self._browse_logs_dir)
        auto_form.addRow("游戏日志目录：", self._hbox(self._logs_dir_edit, browse_logs_btn))

        tracking_box = QGroupBox("当前位置更新", tab)
        tracking_form = QFormLayout(tracking_box)
        tracking_form.setSpacing(7)
        tracking_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        self._map_enabled_cb = _SettingCheckBox("启用地图", tracking_box)
        self._read_only_cb = _SettingCheckBox("只读模式 · 不发送截图键", tracking_box)
        tracking_form.addRow("定位模式", self._hbox(self._map_enabled_cb, self._read_only_cb))
        self._auto_track_ss_cb = _SettingCheckBox("读取游戏截图文件名中的坐标", tracking_box)
        tracking_form.addRow("位置来源", self._auto_track_ss_cb)
        self._ss_dir_edit = QLineEdit(tracking_box)
        self._ss_dir_edit.setPlaceholderText("留空使用我的文档中的 EFT 截图目录")
        self._ss_dir_edit.setToolTip("我的文档\\Escape from Tarkov\\Screenshots")
        browse_ss_btn = QPushButton("浏览...", tracking_box)
        browse_ss_btn.clicked.connect(self._browse_screenshots_dir)
        tracking_form.addRow("游戏截图目录：", self._hbox(self._ss_dir_edit, browse_ss_btn))

        self._screenshot_key_combo = _ScreenshotKeyCombo(tracking_box)
        self._position_test_btn = QPushButton("测试定位", tracking_box)
        self._position_test_btn.setEnabled(self._map_viewer is not None)
        self._position_test_btn.setAutoDefault(False)
        self._position_test_btn.clicked.connect(self._toggle_position_test)
        tracking_form.addRow("游戏截图键：", self._hbox(self._screenshot_key_combo, self._position_test_btn))
        self._position_test_hint = self._hint("", tracking_box)
        self._position_test_hint.setTextFormat(Qt.TextFormat.PlainText)
        tracking_form.addRow(self._position_test_hint)
        if self._map_viewer is not None:
            self._map_viewer.position_test_status.connect(self._show_position_test_status)
        self._screenshot_key_combo.currentIndexChanged.connect(self._reset_position_test)
        self._ss_dir_edit.textChanged.connect(self._reset_position_test)
        self._tabs.currentChanged.connect(self._reset_position_test)

        self._auto_screenshot_cb = _SettingCheckBox("定时触发游戏截图", tracking_box)
        self._screenshot_interval_spin = QSpinBox(tracking_box)
        self._screenshot_interval_spin.setRange(5, 120)
        self._screenshot_interval_spin.setSingleStep(5)
        self._screenshot_interval_spin.setSuffix(" 秒")
        self._auto_screenshot_cb.toggled.connect(self._update_timer_controls)
        self._read_only_cb.toggled.connect(self._update_timer_controls)
        tracking_form.addRow("定时定位：", self._hbox(self._auto_screenshot_cb, self._screenshot_interval_spin))
        self._timer_hint = self._hint("", tracking_box)
        tracking_form.addRow(self._timer_hint)
        self._screenshot_interval_spin.valueChanged.connect(self._update_timer_controls)
        for check in (self._map_enabled_cb, self._auto_track_ss_cb, self._auto_switch_logs_cb):
            check.toggled.connect(self._update_timer_controls)

        self._open_screenshots_btn = QPushButton("打开截图目录", tracking_box)
        self._open_screenshots_btn.clicked.connect(self._open_screenshots)
        self._paths_hint = self._hint("", tracking_box)
        self._paths_hint.setTextFormat(Qt.TextFormat.PlainText)
        self._ss_dir_edit.textChanged.connect(self._update_paths_hint)
        self._logs_dir_edit.textChanged.connect(self._update_paths_hint)
        tracking_form.addRow(self._hbox(self._paths_hint, self._open_screenshots_btn))
        layout.addWidget(tracking_box)
        layout.addWidget(auto_box)
        layout.addStretch(1)
        return tab

    def _build_map_appearance_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setSpacing(12)

        map_box = QGroupBox("完整地图", tab)
        map_form = QFormLayout(map_box)
        map_form.setSpacing(8)
        map_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        self._maps_dir_edit = QLineEdit(map_box)
        self._maps_dir_edit.setPlaceholderText("本地中文地图目录，默认 maps")
        browse_btn = QPushButton("浏览...", map_box)
        browse_btn.clicked.connect(self._browse_maps_dir)
        map_form.addRow("本地地图目录：", self._hbox(self._maps_dir_edit, browse_btn))

        self._prefer_tactical_2d_cb = _SettingCheckBox("默认打开 2D 战术图（免校准，带中文撤离点）", map_box)
        map_form.addRow("", self._prefer_tactical_2d_cb)

        self._map_opacity_slider = QSlider(Qt.Orientation.Horizontal, map_box)
        self._map_opacity_slider.setRange(30, 100)
        self._map_opacity_lbl = QLabel("92%", map_box)
        self._map_opacity_lbl.setFixedWidth(40)
        self._map_opacity_slider.valueChanged.connect(
            lambda v: self._map_opacity_lbl.setText(f"{v}%")
        )
        map_form.addRow("默认透明度：", self._hbox(self._map_opacity_slider, self._map_opacity_lbl))

        self._map_excl_cb = _SettingCheckBox("请求 Windows 在捕获画面时排除地图窗口", map_box)
        map_form.addRow("", self._map_excl_cb)
        layout.addWidget(map_box)

        hud_box = QGroupBox("小地图外观", tab)
        hud_form = QFormLayout(hud_box)
        hud_form.setSpacing(8)
        self._hud_corner_combo = QComboBox(hud_box)
        for label, corner in (("右上角", "top_right"), ("左上角", "top_left"),
                              ("右下角", "bottom_right"), ("左下角", "bottom_left")):
            self._hud_corner_combo.addItem(label, corner)
        hud_form.addRow("停靠位置：", self._hud_corner_combo)

        self._hud_size_spin = QSpinBox(hud_box)
        self._hud_size_spin.setRange(280, 520)
        self._hud_size_spin.setSingleStep(20)
        self._hud_size_spin.setSuffix(" px")
        hud_form.addRow("小地图宽度：", self._hud_size_spin)

        self._hud_zoom_spin = QDoubleSpinBox(hud_box)
        self._hud_zoom_spin.setRange(1.0, 5.0)
        self._hud_zoom_spin.setDecimals(2)
        self._hud_zoom_spin.setSingleStep(0.5)
        self._hud_zoom_spin.setSuffix(" 倍")
        hud_form.addRow("跟随玩家倍率：", self._hud_zoom_spin)
        layout.addWidget(hud_box)

        layout.addStretch(1)
        return tab

    def _update_timer_controls(self) -> None:
        active = not self._read_only_cb.isChecked()
        self._auto_screenshot_cb.setEnabled(active)
        timed = active and self._auto_screenshot_cb.isChecked()
        self._screenshot_interval_spin.setEnabled(timed)
        if not self._map_enabled_cb.isChecked():
            text = "地图已关闭，自动弹出与定位均停用。"
        elif not self._auto_track_ss_cb.isChecked():
            text = "读取坐标已关闭。开启后可使用手动截图或定时定位。"
        elif not self._auto_switch_logs_cb.isChecked():
            text = "未启用日志切图，无法确认新战局。请在游戏中手动截图定位。"
        elif not timed:
            text = "请在游戏中手动截图刷新位置。插件保留全部截图，不发送截图键。"
        else:
            per_hour = 3600 // self._screenshot_interval_spin.value()
            text = (f"仅在新战局、游戏前台且小地图显示时触发。每小时约 {per_hour} 张，"
                    "文件全部保留，可能改变剪贴板。")
        self._timer_hint.setText(text)

    def _update_paths_hint(self, *_args) -> None:
        maps = copy.copy(self._base_cfg.maps)
        maps.screenshots_dir = self._ss_dir_edit.text().strip()
        try:
            exists = maps.resolved_screenshots_dir().is_dir()
            logs = discover_eft_logs_dir(self._logs_dir_edit.text().strip())
        except (OSError, ValueError, RuntimeError):
            exists, logs = False, None
        self._open_screenshots_btn.setEnabled(exists)
        self._paths_hint.setText(
            f"截图目录{'已找到' if exists else '未找到'}   ·   日志目录{'已找到' if logs else '未找到'}"
        )

    def _open_screenshots(self) -> None:
        path = self.build_config().maps.resolved_screenshots_dir()
        if path.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    @staticmethod
    def _scrollable(content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    @staticmethod
    def _hint(text: str, parent: QWidget) -> QLabel:
        hint = QLabel(text, parent)
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #94A3B8; font-size: 13px; font-weight: normal;")
        return hint

    @staticmethod
    def _hbox(left: QWidget, right: QWidget) -> QWidget:
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(left, 1)
        lay.addWidget(right, 0)
        return box

    def _show_position_test_status(self, message: str, busy: bool) -> None:
        self._testing_position = busy
        self._position_test_btn.setText("取消测试" if busy else "测试定位")
        self._position_test_hint.setText(message)

    def _reset_position_test(self) -> None:
        if self._testing_position and self._map_viewer is not None:
            self._map_viewer.cancel_position_test()
        self._show_position_test_status(
            "选择与游戏一致的单键。测试时请在游戏中自行截图，插件不会发送按键。", False
        )

    def _toggle_position_test(self) -> None:
        if self._map_viewer is None:
            return
        if self._testing_position:
            self._map_viewer.cancel_position_test()
            return
        cfg = self.build_config()
        error = self.validate_config(cfg)
        if error or not cfg.maps.enabled or not cfg.maps.auto_switch_from_logs:
            self._show_position_test_status(error or "请先启用地图和日志自动切图。", False)
            return
        self._map_viewer.start_position_test(cfg.maps)

    def hideEvent(self, event) -> None:
        self._reset_position_test()
        super().hideEvent(event)

    def _browse_maps_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "选择高清中文地图文件夹 (maps)", self._maps_dir_edit.text().strip()
        )
        if chosen:
            self._maps_dir_edit.setText(chosen)

    def _browse_screenshots_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "选择塔科夫官方截屏目录 (Screenshots)", self._ss_dir_edit.text().strip()
        )
        if chosen:
            self._ss_dir_edit.setText(chosen)

    def _browse_logs_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "选择塔科夫游戏日志目录 (Logs)", self._logs_dir_edit.text().strip()
        )
        if chosen:
            self._logs_dir_edit.setText(chosen)

    def load_from_config(self, cfg: AppConfig) -> None:
        self._reset_position_test()
        self._base_cfg = copy.deepcopy(cfg)
        self._live_cfg = cfg
        self._merge_info.hide()
        self._loaded_mtime = self._config_file.stat().st_mtime_ns if self._config_file.is_file() else None

        _select_combo_data(
            self._trigger_combo,
            "auto" if cfg.vision.trigger_mode.lower() == "auto" else "hotkey",
        )
        _select_combo_data(self._res_combo, cfg.game.resolution or "auto")
        self._cell_override_spin.setValue(int(round(cfg.game.cell_px_override or 0)))

        scan_hk = cfg.vision.scan_hotkey or cfg.vision.manual_scan_hotkey or "F2"
        _select_combo_data(self._scan_hk_combo, scan_hk)
        _select_combo_data(self._clear_hk_combo, cfg.vision.clear_hotkey or "")
        _select_combo_data(self._map_hk_combo, cfg.maps.hotkey or "")
        _select_combo_data(self._assistant_hk_combo, cfg.assistant.hotkey or "")

        self._depth_cb.setChecked(cfg.data.market_depth_enabled is True)
        self._deduct_fee_cb.setChecked(bool(cfg.data.flea_deduct_fee))
        self._intel_spin.setValue(max(0, min(3, int(cfg.data.intel_center_level))))
        self._intel_spin.setEnabled(bool(cfg.data.flea_deduct_fee))
        self._hideout_management_spin.setValue(cfg.data.hideout_management_level)
        self._hideout_management_spin.setEnabled(bool(cfg.data.flea_deduct_fee))

        _select_combo_data(self._price_mode_combo, cfg.display.price_display_mode or "total")
        self._tier_per_slot_cb.setChecked(bool(cfg.display.tier_by_per_slot))
        self._region_totals_cb.setChecked(bool(cfg.display.show_region_totals))
        self._font_size_spin.setValue(max(8, min(18, int(cfg.display.base_font_size))))
        self._show_low_conf_cb.setChecked(bool(cfg.display.show_low_confidence_tags))

        self._white_color_btn.set_color(cfg.display.colors.white)
        self._blue_spin.setValue(max(1_000, int(cfg.display.tiers.blue_min)))
        self._blue_color_btn.set_color(cfg.display.colors.blue)
        self._purple_spin.setValue(max(2_000, int(cfg.display.tiers.purple_min)))
        self._purple_color_btn.set_color(cfg.display.colors.purple)
        self._red_spin.setValue(max(5_000, int(cfg.display.tiers.red_min)))
        self._red_color_btn.set_color(cfg.display.colors.red)

        self._pickup_cb.setChecked(cfg.display.show_pickup_advice)
        self._show_quest_cb.setChecked(bool(cfg.display.show_quest_badge))
        self._quest_fir_cb.setChecked(bool(cfg.display.quest_fir_only))
        self._quest_fir_cb.setEnabled(bool(cfg.display.show_quest_badge))
        self._show_hideout_cb.setChecked(bool(cfg.display.show_hideout_badge))
        self._hideout_fir_cb.setChecked(bool(cfg.display.hideout_fir_only))
        self._hideout_fir_cb.setEnabled(bool(cfg.display.show_hideout_badge))

        self._wl_enabled_cb.setChecked(bool(cfg.display.wishlist_enabled))
        self._wl_text.setPlainText("\n".join(cfg.display.wishlist_items))
        self._wl_text.setEnabled(bool(cfg.display.wishlist_enabled))

        self._map_enabled_cb.setChecked(bool(cfg.maps.enabled))
        self._maps_dir_edit.setText(cfg.maps.maps_dir or "maps")
        self._ss_dir_edit.setText(cfg.maps.screenshots_dir or "")
        self._screenshot_key_combo.setCurrentIndex(self._screenshot_key_combo.findData(cfg.maps.screenshot_hotkey))
        self._read_only_cb.setChecked(cfg.maps.read_only)
        self._prefer_tactical_2d_cb.setChecked(bool(cfg.maps.prefer_tactical_2d))
        self._auto_switch_logs_cb.setChecked(bool(cfg.maps.auto_switch_from_logs))
        self._auto_show_hud_cb.setChecked(bool(cfg.maps.auto_show_hud))
        self._auto_floor_cb.setChecked(bool(cfg.maps.auto_floor))
        _select_combo_data(self._hud_corner_combo, cfg.maps.hud_corner)
        self._hud_size_spin.setValue(cfg.maps.hud_size)
        self._hud_zoom_spin.setValue(cfg.maps.hud_zoom)
        self._auto_track_ss_cb.setChecked(bool(cfg.maps.auto_track_screenshots))
        self._logs_dir_edit.setText(cfg.maps.logs_dir or "")
        interval = cfg.maps.auto_screenshot_interval
        timed = type(interval) is int and 5 <= interval <= 120
        self._auto_screenshot_cb.setChecked(timed)
        self._screenshot_interval_spin.setValue(interval if timed else 5)
        self._update_timer_controls()
        op_pct = int(round(max(0.30, min(1.0, float(cfg.maps.opacity))) * 100))
        self._map_opacity_slider.setValue(op_pct)
        self._map_opacity_lbl.setText(f"{op_pct}%")
        self._map_excl_cb.setChecked(bool(cfg.maps.exclude_from_capture))
        self._assistant_enabled_cb.setChecked(bool(cfg.assistant.enabled))
        self._update_enabled_cb.setChecked(bool(cfg.update.enabled))
        self._assistant_excl_cb.setChecked(bool(cfg.assistant.exclude_from_capture))
        self._update_paths_hint()
        self.refresh_health()
        self._original_form = self.build_config()

    def build_config(self) -> AppConfig:
        """从当前表单控件构造完整 AppConfig（保留高级底层字段不被误覆盖）。"""
        cfg = copy.deepcopy(self._base_cfg)

        cfg.game.resolution = str(self._res_combo.currentData() or "auto")
        cfg.game.cell_px_override = float(self._cell_override_spin.value())

        cfg.vision.trigger_mode = str(self._trigger_combo.currentData() or "hotkey")
        scan_hk = str(self._scan_hk_combo.currentData() or "F2")
        cfg.vision.scan_hotkey = scan_hk
        cfg.vision.manual_scan_hotkey = scan_hk
        cfg.vision.clear_hotkey = str(self._clear_hk_combo.currentData() or "")

        cfg.data.market_depth_enabled = self._depth_cb.isChecked()
        cfg.data.flea_deduct_fee = bool(self._deduct_fee_cb.isChecked())
        cfg.data.intel_center_level = int(self._intel_spin.value())
        cfg.data.hideout_management_level = int(self._hideout_management_spin.value())

        cfg.display.price_display_mode = str(self._price_mode_combo.currentData() or "total")
        cfg.display.tier_by_per_slot = bool(self._tier_per_slot_cb.isChecked())
        cfg.display.show_region_totals = bool(self._region_totals_cb.isChecked())
        cfg.display.base_font_size = int(self._font_size_spin.value())
        cfg.display.show_low_confidence_tags = bool(self._show_low_conf_cb.isChecked())

        cfg.display.tiers.blue_min = int(self._blue_spin.value())
        cfg.display.tiers.purple_min = int(self._purple_spin.value())
        cfg.display.tiers.red_min = int(self._red_spin.value())
        cfg.display.colors.white = self._white_color_btn.color_hex
        cfg.display.colors.blue = self._blue_color_btn.color_hex
        cfg.display.colors.purple = self._purple_color_btn.color_hex
        cfg.display.colors.red = self._red_color_btn.color_hex

        cfg.display.show_pickup_advice = self._pickup_cb.isChecked()
        cfg.display.show_quest_badge = bool(self._show_quest_cb.isChecked())
        cfg.display.quest_fir_only = bool(self._quest_fir_cb.isChecked())
        cfg.display.show_hideout_badge = bool(self._show_hideout_cb.isChecked())
        cfg.display.hideout_fir_only = bool(self._hideout_fir_cb.isChecked())

        cfg.display.wishlist_enabled = bool(self._wl_enabled_cb.isChecked())
        raw_wl_text = self._wl_text.toPlainText()
        parsed_wl: list[str] = []
        seen_wl: set[str] = set()
        for chunk in raw_wl_text.replace("，", ",").replace("；", ",").replace(";", ",").splitlines():
            for part in chunk.split(","):
                kw = part.strip()
                low = kw.lower()
                if kw and low not in seen_wl:
                    seen_wl.add(low)
                    parsed_wl.append(kw)
        cfg.display.wishlist_items = parsed_wl

        cfg.maps.enabled = bool(self._map_enabled_cb.isChecked())
        cfg.maps.hotkey = str(self._map_hk_combo.currentData() or "")
        cfg.maps.maps_dir = self._maps_dir_edit.text().strip() or "maps"
        cfg.maps.screenshots_dir = self._ss_dir_edit.text().strip()
        cfg.maps.screenshot_hotkey = str(self._screenshot_key_combo.currentData() or "")
        cfg.maps.auto_clean_screenshots = False
        cfg.maps.read_only = self._read_only_cb.isChecked()
        cfg.maps.prefer_tactical_2d = bool(self._prefer_tactical_2d_cb.isChecked())
        cfg.maps.auto_switch_from_logs = bool(self._auto_switch_logs_cb.isChecked())
        cfg.maps.auto_show_hud = bool(self._auto_show_hud_cb.isChecked())
        cfg.maps.auto_floor = bool(self._auto_floor_cb.isChecked())
        cfg.maps.hud_corner = str(self._hud_corner_combo.currentData() or "top_right")
        cfg.maps.hud_size = int(self._hud_size_spin.value())
        cfg.maps.hud_zoom = float(self._hud_zoom_spin.value())
        cfg.maps.auto_track_screenshots = bool(self._auto_track_ss_cb.isChecked())
        cfg.maps.logs_dir = self._logs_dir_edit.text().strip()
        cfg.maps.auto_screenshot_interval = (
            int(self._screenshot_interval_spin.value()) if self._auto_screenshot_cb.isChecked() else 0
        )
        cfg.maps.opacity = round(self._map_opacity_slider.value() / 100.0, 2)
        cfg.maps.exclude_from_capture = bool(self._map_excl_cb.isChecked())

        cfg.assistant.enabled = bool(self._assistant_enabled_cb.isChecked())
        cfg.assistant.exclude_from_capture = self._assistant_excl_cb.isChecked()
        cfg.assistant.hotkey = str(self._assistant_hk_combo.currentData() or "")

        cfg.update.enabled = bool(self._update_enabled_cb.isChecked())
        return cfg

    def validate_config(self, cfg: AppConfig) -> str | None:
        """校验阈值单调性与快捷键冲突；合法返回 None，否则返回中文错误提示。"""
        if not (cfg.display.tiers.blue_min < cfg.display.tiers.purple_min < cfg.display.tiers.red_min):
            return "四档价值阈值必须严格递增（蓝档 < 紫档 < 大红）。"
        if cfg.maps.hud_corner not in ("top_left", "top_right", "bottom_left", "bottom_right"):
            return "请选择小地图的四个屏幕停靠角之一。"
        if not 280 <= cfg.maps.hud_size <= 520:
            return "小地图宽度必须在 280～520 像素之间。"
        if not 1.0 <= cfg.maps.hud_zoom <= 5.0:
            return "小地图跟随倍率必须在 1～5 倍之间。"
        if type(cfg.maps.auto_screenshot_interval) is not int or not (
            cfg.maps.auto_screenshot_interval == 0 or 5 <= cfg.maps.auto_screenshot_interval <= 120
        ):
            return "定时定位间隔必须为 0（仅手动），或 5～120 秒。"
        used_keys: list[tuple[str, str]] = []
        if cfg.vision.scan_hotkey:
            used_keys.append(("扫描键", cfg.vision.scan_hotkey.upper()))
        if cfg.vision.clear_hotkey:
            used_keys.append(("隐藏键", cfg.vision.clear_hotkey.upper()))
        if cfg.maps.enabled and cfg.maps.hotkey:
            used_keys.append(("地图键", cfg.maps.hotkey.upper()))
        if cfg.assistant.enabled and cfg.assistant.hotkey:
            used_keys.append(("查价助手键", cfg.assistant.hotkey.upper()))
        if cfg.maps.enabled:
            key = normalize_screenshot_hotkey(cfg.maps.screenshot_hotkey)
            if not key:
                return "请选择支持的游戏截图单键，暂不支持组合键。"
            used_keys.append(("游戏截图键", key.upper()))
        seen: dict[str, str] = {}
        for label, key in used_keys:
            if key in seen:
                return f"快捷键冲突：{seen[key]} 与 {label} 不能同时绑定为 {key}。"
            seen[key] = label
        return None

    def _reset_defaults(self) -> None:
        original, live, base = self._original_form, self._live_cfg, self._base_cfg
        defaults = AppConfig()
        defaults.display.wishlist_items = list(live.display.wishlist_items)
        self.load_from_config(defaults)
        self._original_form, self._live_cfg, self._base_cfg = original, live, base

    def _on_save_clicked(self) -> None:
        edited = self.build_config()
        latest = self._current_config() if self._current_config else self._live_cfg
        try:
            if self._config_file.is_file() and self._config_file.stat().st_mtime_ns != self._loaded_mtime:
                latest = load_config(self._config_file)
        except Exception as exc:
            QMessageBox.warning(self, "配置文件已变化", f"无法读取最新配置，已停止保存。{exc}")
            return
        new_cfg = merge_form_updates(self._original_form, edited, latest)
        before = self._original_form.display.wishlist_items
        live = latest.display.wishlist_items
        draft = edited.display.wishlist_items
        if draft != before and live != before and draft != live:
            self._original_form.display.wishlist_items = list(live)
            self._wl_text.setPlainText("\n".join(new_cfg.display.wishlist_items))
            self._merge_info.setText(
                f"助手也修改了清单。已合并 {len(new_cfg.display.wishlist_items)} 项，"
                "请检查下方内容再保存。取消可放弃表单修改，保留助手中的清单。"
            )
            self._merge_info.show()
            self._tabs.setCurrentIndex(2)
            self._wl_text.setFocus()
            return
        err = self.validate_config(new_cfg)
        if err:
            QMessageBox.warning(self, "配置校验未通过", err)
            return
        try:
            save_config(new_cfg, self._config_file)
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", f"写入配置文件失败：\n{exc}")
            return
        self._base_cfg = copy.deepcopy(new_cfg)
        if self._on_saved is not None:
            self._on_saved(new_cfg)
        self.accept()
