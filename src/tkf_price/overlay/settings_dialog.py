"""图形化设置窗口：可视化修改快捷键、模式、档位阈值/配色、单格价、任务/藏身处角标与地图目录，保存后即时热重载。"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from tkf_price.config import AppConfig, save_config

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
    font-size: 12px;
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
    padding: 7px 16px;
    margin-right: 3px;
}
QTabBar::tab:selected {
    background-color: #151B24;
    color: #FDE68A;
    font-weight: bold;
    border-color: #B45309;
}
QGroupBox {
    border: 1px solid #283344;
    border-radius: 5px;
    margin-top: 10px;
    padding-top: 12px;
    font-weight: bold;
    color: #FDE68A;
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
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #475569;
    background-color: #0F172A;
}
QCheckBox::indicator:hover {
    border-color: #F59E0B;
}
QCheckBox::indicator:checked {
    background-color: #B45309;
    border-color: #F59E0B;
}
QCheckBox::indicator:disabled {
    background-color: #1E293B;
    border-color: #334155;
}
QComboBox, QSpinBox, QLineEdit {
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
    selection-background-color: #B45309;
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
    border-color: #64748B;
}
QPushButton#SavePrimaryBtn {
    background-color: #B45309;
    border-color: #D97706;
    color: #FFFBEB;
    font-weight: bold;
}
QPushButton#SavePrimaryBtn:hover {
    background-color: #D97706;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #334155;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #F59E0B;
    width: 13px;
    height: 13px;
    margin: -4px 0;
    border-radius: 6px;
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
        luma = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
        fg = "#0F172A" if luma >= 150 else "#F8FAFC"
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


class SettingsDialog(QDialog):
    """塔科夫物价悬浮窗图形化配置界面（保存后原子落盘 config.yaml 并即时生效）。"""

    def __init__(
        self,
        cfg: AppConfig,
        config_file: Path,
        on_saved: Callable[[AppConfig], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_cfg = copy.deepcopy(cfg)
        self._config_file = config_file
        self._on_saved = on_saved

        self.setWindowTitle("逃离塔科夫物价悬浮窗 - 设置")
        self.setMinimumSize(580, 610)
        self.resize(620, 650)
        self.setStyleSheet(_SETTINGS_QSS)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_general_tab(), "常规与快捷键")
        self._tabs.addTab(self._build_display_tab(), "物价与显示")
        self._tabs.addTab(self._build_badges_maps_tab(), "任务 / 藏身处与地图")
        main_layout.addWidget(self._tabs, 1)

        path_hint = QLabel(f"配置文件：{self._config_file}", self)
        path_hint.setStyleSheet("color: #64748B; font-size: 11px;")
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

        game_box = QGroupBox("游戏与识别模式", tab)
        game_form = QFormLayout(game_box)
        game_form.setSpacing(8)

        self._mode_combo = QComboBox(game_box)
        self._mode_combo.addItem("PvE 模式（推荐默认）", "pve")
        self._mode_combo.addItem("PvP 正式服", "pvp")
        game_form.addRow("经济数据模式：", self._mode_combo)

        self._trigger_combo = QComboBox(game_box)
        self._trigger_combo.addItem("快捷键高精度锁屏扫描（推荐·平时零占用）", "hotkey")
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

        self._strategy_combo = QComboBox(price_box)
        self._strategy_combo.addItem("24 小时均价 (avg24h · 抗虚标毛刺)", "avg24h")
        self._strategy_combo.addItem("实时最低挂单价 (last_low)", "last_low")
        price_form.addRow("跳蚤价格策略：", self._strategy_combo)

        self._deduct_fee_cb = QCheckBox("跳蚤与商人比价时扣除预估上架手续费", price_box)
        self._deduct_fee_cb.toggled.connect(
            lambda checked: self._intel_spin.setEnabled(bool(checked))
        )
        price_form.addRow("", self._deduct_fee_cb)

        self._intel_spin = QSpinBox(price_box)
        self._intel_spin.setRange(0, 3)
        self._intel_spin.setSuffix(" 级（3 级手续费 -30%）")
        price_form.addRow("藏身处情报中心：", self._intel_spin)

        self._price_mode_combo = QComboBox(price_box)
        self._price_mode_combo.addItem("显示物品总价（默认，如 12.5万）", "total")
        self._price_mode_combo.addItem("多格物品显示单格均价（如 3.1万/格）", "per_slot")
        price_form.addRow("价签数值口径：", self._price_mode_combo)

        self._tier_per_slot_cb = QCheckBox("按单格价值（而非总价）划分四档稀有度颜色", price_box)
        price_form.addRow("", self._tier_per_slot_cb)

        self._region_totals_cb = QCheckBox("在检测到的容器/背包/仓库上方显示总价汇总条", price_box)
        price_form.addRow("", self._region_totals_cb)

        self._font_size_spin = QSpinBox(price_box)
        self._font_size_spin.setRange(8, 18)
        self._font_size_spin.setSuffix(" px（1080p 基准）")
        price_form.addRow("价签基准字号：", self._font_size_spin)

        self._show_low_conf_cb = QCheckBox("显示低置信度估算价（带 ? 提示，可能增加误标）", price_box)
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
        self._red_color_btn = _ColorSwatchButton("#FF4D4F", tier_box)
        tier_form.addRow("大红（红档）下限：", self._hbox(self._red_spin, self._red_color_btn))
        layout.addWidget(tier_box)

        layout.addStretch(1)
        return tab

    def _build_badges_maps_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        badge_box = QGroupBox("任务与藏身处需求角标（数据来源：json.tarkov.dev）", tab)
        badge_layout = QVBoxLayout(badge_box)
        badge_layout.setSpacing(7)

        self._show_quest_cb = QCheckBox("在任务所需物品左上角显示「任」角标", badge_box)
        self._show_quest_cb.toggled.connect(
            lambda checked: self._quest_fir_cb.setEnabled(bool(checked))
        )
        badge_layout.addWidget(self._show_quest_cb)

        self._quest_fir_cb = QCheckBox("仅标记需要战局带出 (FIR) 的任务物品（推荐，最防手滑）", badge_box)
        badge_layout.addWidget(self._quest_fir_cb)

        self._show_hideout_cb = QCheckBox("在藏身处升级材料左上角显示「藏」角标", badge_box)
        self._show_hideout_cb.toggled.connect(
            lambda checked: self._hideout_fir_cb.setEnabled(bool(checked))
        )
        badge_layout.addWidget(self._show_hideout_cb)

        self._hideout_fir_cb = QCheckBox("仅标记需要战局带出 (FIR) 的藏身处材料", badge_box)
        badge_layout.addWidget(self._hideout_fir_cb)
        layout.addWidget(badge_box)

        wl_box = QGroupBox("自定义愿望单高亮（命中叠加金框 + ★ 角标）", tab)
        wl_layout = QVBoxLayout(wl_box)
        wl_layout.setSpacing(6)

        self._wl_enabled_cb = QCheckBox("启用愿望单金框高亮（亦可在 F5 查价窗一键添加/移除）", wl_box)
        self._wl_enabled_cb.toggled.connect(
            lambda checked: self._wl_text.setEnabled(bool(checked))
        )
        wl_layout.addWidget(self._wl_enabled_cb)

        self._wl_text = QPlainTextEdit(wl_box)
        self._wl_text.setFixedHeight(68)
        self._wl_text.setPlaceholderText("每行或用逗号分隔关键字，支持中文/简称/英文，如：显卡, LEDX, 软管, 东316")
        self._wl_text.setStyleSheet(
            "background-color: #0F172A; color: #FEF08A; border: 1px solid #334155; "
            "border-radius: 4px; padding: 4px 6px; font-size: 12px;"
        )
        wl_layout.addWidget(self._wl_text)
        layout.addWidget(wl_box)

        map_box = QGroupBox("悬浮中文地图查阅器（图源：takefu.cn）", tab)
        map_form = QFormLayout(map_box)
        map_form.setSpacing(8)

        self._map_enabled_cb = QCheckBox("启用快捷键悬浮地图窗口", map_box)
        map_form.addRow("", self._map_enabled_cb)

        self._maps_dir_edit = QLineEdit(map_box)
        browse_btn = QPushButton("浏览...", map_box)
        browse_btn.clicked.connect(self._browse_maps_dir)
        map_form.addRow("地图目录：", self._hbox(self._maps_dir_edit, browse_btn))

        self._ss_dir_edit = QLineEdit(map_box)
        self._ss_dir_edit.setPlaceholderText("留空自动探测 我的文档\\Escape from Tarkov\\Screenshots")
        browse_ss_btn = QPushButton("浏览...", map_box)
        browse_ss_btn.clicked.connect(self._browse_screenshots_dir)
        map_form.addRow("PrtScr 截屏目录：", self._hbox(self._ss_dir_edit, browse_ss_btn))

        self._auto_clean_ss_cb = QCheckBox("解析完 PrtScr 局内坐标后自动清理该临时截图（防占空间）", map_box)
        map_form.addRow("", self._auto_clean_ss_cb)

        self._prefer_tactical_2d_cb = QCheckBox("默认打开高颜值 2D 卫星/矢量战术图（免校准、带中文撤离点图层）", map_box)
        map_form.addRow("", self._prefer_tactical_2d_cb)

        self._auto_switch_logs_cb = QCheckBox("只读监听游戏官方纯文本日志，实现进局自动切换地图", map_box)
        map_form.addRow("", self._auto_switch_logs_cb)

        self._map_opacity_slider = QSlider(Qt.Orientation.Horizontal, map_box)
        self._map_opacity_slider.setRange(30, 100)
        self._map_opacity_lbl = QLabel("92%", map_box)
        self._map_opacity_lbl.setFixedWidth(40)
        self._map_opacity_slider.valueChanged.connect(
            lambda v: self._map_opacity_lbl.setText(f"{v}%")
        )
        map_form.addRow("默认透明度：", self._hbox(self._map_opacity_slider, self._map_opacity_lbl))

        self._map_excl_cb = QCheckBox("防截屏隐藏保护（开地图时按 F2 也不会扫到地图，推荐）", map_box)
        map_form.addRow("", self._map_excl_cb)

        self._assistant_enabled_cb = QCheckBox("启用 F5 悬浮战局助手窗（离线查价、跳蚤税费净赚与扫描历史）", map_box)
        map_form.addRow("", self._assistant_enabled_cb)
        layout.addWidget(map_box)

        upd_box = QGroupBox("更新检查", tab)
        upd_layout = QVBoxLayout(upd_box)
        self._update_enabled_cb = QCheckBox("启动时后台静默检查 GitHub 新版本", upd_box)
        upd_layout.addWidget(self._update_enabled_cb)
        layout.addWidget(upd_box)

        layout.addStretch(1)
        return tab

    @staticmethod
    def _hbox(left: QWidget, right: QWidget) -> QWidget:
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(left, 1)
        lay.addWidget(right, 0)
        return box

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

    def load_from_config(self, cfg: AppConfig) -> None:
        self._base_cfg = copy.deepcopy(cfg)

        _select_combo_data(self._mode_combo, cfg.game.mode.lower(), case_insensitive=True)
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

        _select_combo_data(self._strategy_combo, cfg.data.flea_price_strategy or "avg24h")
        self._deduct_fee_cb.setChecked(bool(cfg.data.flea_deduct_fee))
        self._intel_spin.setValue(max(0, min(3, int(cfg.data.intel_center_level))))
        self._intel_spin.setEnabled(bool(cfg.data.flea_deduct_fee))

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
        self._auto_clean_ss_cb.setChecked(bool(cfg.maps.auto_clean_screenshots))
        self._prefer_tactical_2d_cb.setChecked(bool(cfg.maps.prefer_tactical_2d))
        self._auto_switch_logs_cb.setChecked(bool(cfg.maps.auto_switch_from_logs))
        op_pct = int(round(max(0.30, min(1.0, float(cfg.maps.opacity))) * 100))
        self._map_opacity_slider.setValue(op_pct)
        self._map_opacity_lbl.setText(f"{op_pct}%")
        self._map_excl_cb.setChecked(bool(cfg.maps.exclude_from_capture))
        self._assistant_enabled_cb.setChecked(bool(cfg.assistant.enabled))
        self._update_enabled_cb.setChecked(bool(cfg.update.enabled))

    def build_config(self) -> AppConfig:
        """从当前表单控件构造完整 AppConfig（保留高级底层字段不被误覆盖）。"""
        cfg = copy.deepcopy(self._base_cfg)

        cfg.game.mode = str(self._mode_combo.currentData() or "pve")
        cfg.game.resolution = str(self._res_combo.currentData() or "auto")
        cfg.game.cell_px_override = float(self._cell_override_spin.value())

        cfg.vision.trigger_mode = str(self._trigger_combo.currentData() or "hotkey")
        scan_hk = str(self._scan_hk_combo.currentData() or "F2")
        cfg.vision.scan_hotkey = scan_hk
        cfg.vision.manual_scan_hotkey = scan_hk
        cfg.vision.clear_hotkey = str(self._clear_hk_combo.currentData() or "")

        cfg.data.flea_price_strategy = str(self._strategy_combo.currentData() or "avg24h")
        cfg.data.flea_deduct_fee = bool(self._deduct_fee_cb.isChecked())
        cfg.data.intel_center_level = int(self._intel_spin.value())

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
        cfg.maps.auto_clean_screenshots = bool(self._auto_clean_ss_cb.isChecked())
        cfg.maps.prefer_tactical_2d = bool(self._prefer_tactical_2d_cb.isChecked())
        cfg.maps.auto_switch_from_logs = bool(self._auto_switch_logs_cb.isChecked())
        cfg.maps.opacity = round(self._map_opacity_slider.value() / 100.0, 2)
        cfg.maps.exclude_from_capture = bool(self._map_excl_cb.isChecked())

        cfg.assistant.enabled = bool(self._assistant_enabled_cb.isChecked())
        cfg.assistant.hotkey = str(self._assistant_hk_combo.currentData() or "")

        cfg.update.enabled = bool(self._update_enabled_cb.isChecked())
        return cfg

    def validate_config(self, cfg: AppConfig) -> str | None:
        """校验阈值单调性与快捷键冲突；合法返回 None，否则返回中文错误提示。"""
        if not (cfg.display.tiers.blue_min < cfg.display.tiers.purple_min < cfg.display.tiers.red_min):
            return "四档价值阈值必须严格递增（蓝档 < 紫档 < 大红）。"
        used_keys: list[tuple[str, str]] = []
        if cfg.vision.scan_hotkey:
            used_keys.append(("扫描键", cfg.vision.scan_hotkey.upper()))
        if cfg.vision.clear_hotkey:
            used_keys.append(("隐藏键", cfg.vision.clear_hotkey.upper()))
        if cfg.maps.enabled and cfg.maps.hotkey:
            used_keys.append(("地图键", cfg.maps.hotkey.upper()))
        if cfg.assistant.enabled and cfg.assistant.hotkey:
            used_keys.append(("查价助手键", cfg.assistant.hotkey.upper()))
        seen: dict[str, str] = {}
        for label, key in used_keys:
            if key in seen:
                return f"快捷键冲突：{seen[key]} 与 {label} 不能同时绑定为 {key}。"
            seen[key] = label
        return None

    def _reset_defaults(self) -> None:
        self.load_from_config(AppConfig())

    def _on_save_clicked(self) -> None:
        new_cfg = self.build_config()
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
