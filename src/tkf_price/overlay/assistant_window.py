"""快捷键悬浮战局助手窗（默认 F5 呼出/隐藏）：离线极速双语查价、跳蚤税费净赚对比、愿望单一键维护与本局 F2 扫描历史。

100% 离线复用本地 SQLite 物价库与图标缓存（零新增网络依赖），并在 Win10 2004+ 启用
`WDA_EXCLUDEFROMCAPTURE` 防截屏保护，开窗查价期间按 F2 扫描绝不干扰识别。
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import sys
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QKeyEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizeGrip,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from rapidfuzz import fuzz

from tkf_price.config import AppConfig, TierConfig
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import (
    build_scan_history_entry,
    classify_tier,
    compute_price_breakdown,
    format_price_zh,
    format_scan_history_clipboard,
    matches_wishlist,
)
from tkf_price.data.weapon_meta import (
    WEAPON_TIER_COLORS,
    ResolvedWeaponBuild,
    WeaponTierProfile,
    filter_weapon_profiles,
    format_weapon_build_clipboard,
    lookup_weapon_tier,
    resolve_weapon_build_pricing,
)
from tkf_price.models import (
    ItemRecord,
    OverlayTag,
    PriceSource,
    RegionValueSummary,
    ScanHistoryEntry,
    ValueTier,
)

logger = logging.getLogger(__name__)

# 常见英文玩家缩写别名（离线零开销映射到标准中文/英文检索词）
_SEARCH_ALIASES: dict[str, str] = {
    "gpu": "显示卡",
    "显卡": "显示卡",
    "btc": "实体比特币",
    "比特币": "实体比特币",
    "ledx": "ledx皮肤透照仪",
    "defib": "便携式除颤器",
    "intel": "情报文件夹",
    "moonshine": "私酿",
    "sugar": "糖",
    "hose": "软管",
    "bolts": "螺栓",
    "nuts": "螺母",
    "nails": "钉子",
    "relay": "继电器",
    "psu": "电源",
    "ssd": "固态硬盘",
    "sas": "sas",
    "smt": "smt",
    "vpx": "vpx",
    "cofdm": "无线电信号发射器",
    "virtex": "virtex",
    "tetriz": "掌上游戏机",
    "rolex": "劳力",
    "keycard": "钥匙卡",
    "red": "实验室钥匙卡·红",
    "blue": "实验室钥匙卡·蓝",
    "green": "实验室钥匙卡·绿",
    "violet": "实验室钥匙卡·紫",
    "black": "实验室钥匙卡·黑",
    "yellow": "实验室钥匙卡·黄",
}


def _has_ascii_word_match(needle: str, text: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", text))


def _matching_wishlist_rules(item: ItemRecord, wishlist_items: list[str]) -> tuple[list[str], list[str]]:
    """拆分命中当前物品的愿望单规则为 (精确匹配规则, 宽泛子串规则)。"""
    uid_low = (item.uid or "").strip().lower()
    exact_forms = {
        f
        for f in (
            uid_low,
            (item.name or "").strip().lower(),
            (item.short_name or "").strip().lower(),
            (item.en_name or "").strip().lower(),
            (item.en_short_name or "").strip().lower(),
        )
        if f
    }
    exact_hits: list[str] = []
    broad_hits: list[str] = []
    for kw in wishlist_items:
        if not matches_wishlist(item, [kw]):
            continue
        if kw.strip().lower() in exact_forms:
            exact_hits.append(kw)
        else:
            broad_hits.append(kw)
    return exact_hits, broad_hits


def search_items_offline(
    items: list[ItemRecord],
    query: str = "",
    *,
    filter_mode: str = "all",
    wishlist_items: list[str] | tuple[str, ...] = (),
    tier_cfg: TierConfig | None = None,
    limit: int = 80,
) -> list[ItemRecord]:
    """超快本地离线双语检索（<15ms 扫完 5,500+ 物品，支持中英文、简称、多词子串与轻量模糊兜底）。"""
    tiers = tier_cfg or TierConfig()
    wl_list = list(wishlist_items)
    mode = (filter_mode or "all").strip().lower()

    filtered: list[ItemRecord] = []
    for it in items:
        if mode == "wishlist" and not matches_wishlist(it, wl_list):
            continue
        elif mode == "quest" and it.quest_total_count <= 0:
            continue
        elif mode == "hideout" and it.hideout_total_count <= 0:
            continue
        elif mode == "red" and it.best_price < tiers.red_min:
            continue
        filtered.append(it)

    q_raw = (query or "").strip()
    if not q_raw:
        filtered.sort(
            key=lambda x: (
                1 if (wl_list and matches_wishlist(x, wl_list)) else 0,
                x.best_price,
                x.quest_fir_count,
                x.hideout_total_count,
            ),
            reverse=True,
        )
        return filtered[: max(1, limit)]

    q_low = q_raw.lower()
    alias_mapped = _SEARCH_ALIASES.get(q_low, "")
    tokens = [t for t in q_low.split() if t]
    is_short_ascii = q_low.isascii() and len(q_low) <= 4

    scored: list[tuple[float, int, int, ItemRecord]] = []
    fuzzy_pool: list[tuple[ItemRecord, str]] = []

    for it in filtered:
        cn_name = (it.name or "").lower()
        cn_short = (it.short_name or "").lower()
        en_name = (it.en_name or "").lower()
        en_short = (it.en_short_name or "").lower()
        uid_low = (it.uid or "").lower()
        joined = f"{cn_name} {cn_short} {en_name} {en_short}"

        rank = 0.0
        if alias_mapped and alias_mapped in (cn_name, en_name, cn_short, en_short):
            # 强别名精确命主目标（如 btc -> 实体比特币、gpu -> 显示卡）高于半边比特币等同名干扰项
            rank = 102.0
        elif q_low in (cn_short, en_short, cn_name, en_name, uid_low):
            rank = 100.0
        elif any(f.startswith(q_low) for f in (cn_short, en_short, cn_name, en_name) if f):
            rank = 88.0
        elif alias_mapped and alias_mapped in joined:
            rank = 84.0
        elif q_low in joined:
            # 短 ASCII 词（如 gpu/red）若只是夹在无关英文单词内部（如 magpul 里的 gpu），大幅降权
            if is_short_ascii and not _has_ascii_word_match(q_low, joined):
                rank = 58.0
            else:
                rank = 76.0
        elif len(tokens) > 1 and all(tok in joined for tok in tokens):
            rank = 70.0
        else:
            fuzzy_pool.append((it, joined))
            continue

        is_wl = 1 if (wl_list and matches_wishlist(it, wl_list)) else 0
        scored.append((rank, is_wl, it.best_price, it))

    # 精确/子串命中较少时补充 RapidFuzz 容错模糊匹配（容忍拼写误差与漏字）
    if len(scored) < min(20, limit) and len(q_low) >= 2 and fuzzy_pool:
        for it, joined in fuzzy_pool:
            sc = float(fuzz.partial_ratio(q_low, joined, score_cutoff=68.0))
            if sc >= 68.0:
                is_wl = 1 if (wl_list and matches_wishlist(it, wl_list)) else 0
                scored.append((sc * 0.65, is_wl, it.best_price, it))

    scored.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
    return [row[3] for row in scored[: max(1, limit)]]


def _tier_hex(tier: ValueTier, cfg: AppConfig) -> str:
    c = cfg.display.colors
    if tier == ValueTier.RED:
        return c.red
    if tier == ValueTier.PURPLE:
        return c.purple
    if tier == ValueTier.BLUE:
        return c.blue
    return c.white


_ASSISTANT_STYLE = """
QWidget#AssistantRoot {
    background-color: #0B1120;
    border: 1px solid #334155;
    border-radius: 10px;
}
QWidget#TitleBar {
    background-color: #0F172A;
    border-bottom: 1px solid #1E293B;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
}
QLabel {
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "PingFang SC", sans-serif;
}
QTabWidget::pane {
    border: none;
    background-color: #0B1120;
}
QTabBar::tab {
    background-color: #111827;
    color: #94A3B8;
    border: 1px solid #1E293B;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 14px;
    margin-right: 4px;
    font-weight: bold;
}
QTabBar::tab:selected {
    background-color: #1E293B;
    color: #FDE68A;
    border-color: #475569;
}
QLineEdit {
    background-color: #0F172A;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
}
QLineEdit:focus {
    border-color: #F59E0B;
}
QListWidget {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #1E293B;
    border-radius: 6px;
    outline: none;
    font-size: 12px;
}
QListWidget::item {
    padding: 5px 8px;
    border-bottom: 1px solid #162033;
}
QListWidget::item:selected {
    background-color: #1E3A5F;
    color: #FFFFFF;
}
QListWidget::item:hover:!selected {
    background-color: #162236;
}
QPushButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 4px 10px;
    font-size: 12px;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #64748B;
}
QPushButton:checked {
    background-color: #92400E;
    color: #FEF08A;
    border-color: #F59E0B;
    font-weight: bold;
}
QPushButton#WishlistBtn {
    background-color: #854D0E;
    color: #FEF08A;
    border: 1px solid #FACC15;
    font-weight: bold;
    padding: 6px 12px;
}
QPushButton#WishlistBtn:hover {
    background-color: #A16207;
}
QPushButton#CloseBtn {
    background-color: transparent;
    border: none;
    color: #94A3B8;
    font-weight: bold;
    padding: 2px 8px;
}
QPushButton#CloseBtn:hover {
    background-color: #7F1D1D;
    color: #FEE2E2;
}
QFrame#DetailCard {
    background-color: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 8px;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #334155;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #F59E0B;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
"""


class BattleAssistantWindow(QWidget):
    """快捷键置顶悬浮战局助手窗（F5 呼出/隐藏：离线查价器 + 跳蚤净赚对比 + 愿望单 + 本局扫描记录）。"""

    def __init__(
        self,
        cfg: AppConfig,
        db: PriceDatabase,
        *,
        icons_dir: Path | None = None,
        state_file: Path | None = None,
        on_wishlist_changed: Callable[[list[str]], None] | None = None,
    ) -> None:
        super().__init__(None)
        self._cfg = cfg
        self._db = db
        self._icons_dir = icons_dir
        self._state_file = state_file
        self._on_wishlist_changed = on_wishlist_changed
        self._drag_pos: QPoint | None = None
        self._filter_mode: str = "all"
        self._search_results: list[ItemRecord] = []
        self._current_item: ItemRecord | None = None
        self._weapon_tier_filter: str = "ALL"
        self._weapon_profiles: list[WeaponTierProfile] = []
        self._current_weapon_profile: WeaponTierProfile | None = None
        self._current_build_idx: int = 0
        self._current_resolved_build: ResolvedWeaponBuild | None = None
        self._history: list[ScanHistoryEntry] = []
        self._icon_cache: OrderedDict[str, QPixmap] = OrderedDict()

        self.setObjectName("AssistantRoot")
        self.setWindowTitle("塔科夫战局助手 - 查价与扫描记录")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        self.setMinimumSize(680, 440)
        self.resize(840, 540)
        self.setStyleSheet(_ASSISTANT_STYLE)

        self._search_debounce = QTimer(self)
        self._search_debounce.setSingleShot(True)
        self._search_debounce.setInterval(90)
        self._search_debounce.timeout.connect(self._run_search)

        # 所有按钮反馈重置均使用挂载在 self 下的子定时器，杜绝快速退出程序时悬空 singleShot 异常
        self._reset_w_add_wl_timer = QTimer(self)
        self._reset_w_add_wl_timer.setSingleShot(True)
        self._reset_w_add_wl_timer.setInterval(1800)
        self._reset_w_add_wl_timer.timeout.connect(
            lambda: self._w_add_wl_btn.setText("★ 将本套改枪配件加入愿望单")
        )
        self._reset_w_copy_timer = QTimer(self)
        self._reset_w_copy_timer.setSingleShot(True)
        self._reset_w_copy_timer.setInterval(1600)
        self._reset_w_copy_timer.timeout.connect(
            lambda: self._w_copy_btn.setText("📋 复制改枪清单")
        )
        self._reset_copy_hist_timer = QTimer(self)
        self._reset_copy_hist_timer.setSingleShot(True)
        self._reset_copy_hist_timer.setInterval(1600)
        self._reset_copy_hist_timer.timeout.connect(
            lambda: self._copy_hist_btn.setText("📋 复制估价清单")
        )

        self._build_ui()
        self._apply_opacity(cfg.assistant.opacity)
        self._restore_ui_state()
        self._apply_capture_exclusion()

    def _build_ui(self) -> None:
        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        # 顶栏（支持左键拖动 + 模式标签 + 透明度调节 + 关闭按钮）
        self._title_bar = QWidget(self)
        self._title_bar.setObjectName("TitleBar")
        self._title_bar.setFixedHeight(38)
        tb_lay = QHBoxLayout(self._title_bar)
        tb_lay.setContentsMargins(12, 0, 8, 0)
        tb_lay.setSpacing(8)

        self._title_label = QLabel(self._build_title_text())
        self._title_label.setStyleSheet("font-weight: bold; font-size: 13px; color: #FDE68A;")
        tb_lay.addWidget(self._title_label)

        self._mode_badge = QLabel(self._cfg.game.mode.upper())
        self._mode_badge.setStyleSheet(
            "background-color: #1E3A5F; color: #7DD3FC; border: 1px solid #38BDF8; "
            "border-radius: 4px; padding: 1px 7px; font-size: 11px; font-weight: bold;"
        )
        tb_lay.addWidget(self._mode_badge)
        tb_lay.addStretch(1)

        op_lbl = QLabel("透明")
        op_lbl.setStyleSheet("color: #94A3B8; font-size: 11px;")
        tb_lay.addWidget(op_lbl)

        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(40, 100)
        self._opacity_slider.setFixedWidth(72)
        self._opacity_slider.setValue(int(round(self._cfg.assistant.opacity * 100)))
        self._opacity_slider.valueChanged.connect(lambda v: self._apply_opacity(v / 100.0))
        tb_lay.addWidget(self._opacity_slider)

        close_btn = QPushButton("✕")
        close_btn.setObjectName("CloseBtn")
        close_btn.setFixedSize(28, 26)
        close_btn.setToolTip("隐藏 (Esc)")
        close_btn.clicked.connect(self.hide)
        tb_lay.addWidget(close_btn)
        root_lay.addWidget(self._title_bar)

        # 主体三标签页：离线查价 / 枪械梯队与改枪 / 本局扫描记录
        body = QWidget(self)
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(10, 8, 10, 6)
        body_lay.setSpacing(6)

        self._tabs = QTabWidget(body)
        self._tabs.addTab(self._build_lookup_tab(), "🔍 离线查价与愿望单")
        self._tabs.addTab(self._build_weapon_meta_tab(), "🔫 枪械梯队与改枪 (T0-T3)")
        self._tabs.addTab(self._build_history_tab(), "📊 本局扫描记录")
        body_lay.addWidget(self._tabs, 1)

        # 底部状态条 + 缩放手柄
        footer = QHBoxLayout()
        footer.setContentsMargins(4, 0, 0, 2)
        self._footer_hint = QLabel("提示：Esc 快速隐藏 · 查价窗已启用防截屏保护，开窗按 F2 扫描互不干扰")
        self._footer_hint.setStyleSheet("color: #64748B; font-size: 11px;")
        footer.addWidget(self._footer_hint)
        footer.addStretch(1)
        grip = QSizeGrip(self)
        grip.setFixedSize(16, 16)
        footer.addWidget(grip)
        body_lay.addLayout(footer)

        root_lay.addWidget(body, 1)

    def _build_title_text(self) -> str:
        hk = (self._cfg.assistant.hotkey or "F5").strip().upper()
        return f"塔科夫战局助手 ({hk})" if hk else "塔科夫战局助手"

    def _build_lookup_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(2, 8, 2, 2)
        lay.setSpacing(8)

        # 搜索框 + 快捷筛选条
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self._search_input = QLineEdit()
        self._search_input.setPlaceholderText("输入中文/英文名或简称，如：显卡、LEDX、gpu、东316、M995、软管...")
        self._search_input.setClearButtonEnabled(True)
        self._search_input.textChanged.connect(lambda _t: self._search_debounce.start())
        top_row.addWidget(self._search_input, 1)

        self._result_count_lbl = QLabel("0 条")
        self._result_count_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; min-width: 56px;")
        self._result_count_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top_row.addWidget(self._result_count_lbl)
        lay.addLayout(top_row)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self._filter_btns: dict[str, QPushButton] = {}
        for mode_key, text in (
            ("all", "全部物品"),
            ("wishlist", "★ 愿望单"),
            ("quest", "任 任务物品"),
            ("hideout", "藏 藏身处"),
            ("red", "大红高价"),
        ):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setChecked(mode_key == "all")
            btn.clicked.connect(lambda _checked=False, k=mode_key: self._set_filter_mode(k))
            self._filter_btns[mode_key] = btn
            filter_row.addWidget(btn)
        filter_row.addStretch(1)
        lay.addLayout(filter_row)

        # 左右分栏：列表 + 详情卡
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(4)

        self._item_list = QListWidget()
        self._item_list.currentRowChanged.connect(self._on_item_selected)
        splitter.addWidget(self._item_list)

        detail_card = QFrame()
        detail_card.setObjectName("DetailCard")
        d_lay = QVBoxLayout(detail_card)
        d_lay.setContentsMargins(12, 12, 12, 12)
        d_lay.setSpacing(10)

        head_row = QHBoxLayout()
        head_row.setSpacing(10)
        self._icon_label = QLabel()
        self._icon_label.setFixedSize(72, 72)
        self._icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon_label.setStyleSheet(
            "background-color: #111827; border: 1px solid #334155; border-radius: 6px; color: #475569;"
        )
        head_row.addWidget(self._icon_label)

        name_col = QVBoxLayout()
        name_col.setSpacing(3)
        self._detail_name = QLabel("请选择左侧物品查看详价")
        self._detail_name.setWordWrap(True)
        self._detail_name.setStyleSheet("font-size: 14px; font-weight: bold; color: #F8FAFC;")
        name_col.addWidget(self._detail_name)

        self._detail_sub = QLabel("")
        self._detail_sub.setWordWrap(True)
        self._detail_sub.setStyleSheet("font-size: 11px; color: #94A3B8;")
        name_col.addWidget(self._detail_sub)

        self._detail_meta = QLabel("")
        self._detail_meta.setStyleSheet("font-size: 11px; color: #CBD5E1;")
        name_col.addWidget(self._detail_meta)
        head_row.addLayout(name_col, 1)
        d_lay.addLayout(head_row)

        self._detail_recommend = QLabel("")
        self._detail_recommend.setWordWrap(True)
        self._detail_recommend.setStyleSheet(
            "background-color: #162236; border: 1px solid #334155; border-radius: 6px; "
            "padding: 8px 10px; font-size: 12px; font-weight: bold; color: #FDE68A;"
        )
        d_lay.addWidget(self._detail_recommend)

        self._detail_prices = QLabel("")
        self._detail_prices.setWordWrap(True)
        self._detail_prices.setTextFormat(Qt.TextFormat.RichText)
        self._detail_prices.setStyleSheet("font-size: 12px; line-height: 1.5; color: #E2E8F0;")
        d_lay.addWidget(self._detail_prices)

        self._detail_reqs = QLabel("")
        self._detail_reqs.setWordWrap(True)
        self._detail_reqs.setStyleSheet(
            "background-color: #111827; border: 1px solid #1E293B; border-radius: 6px; "
            "padding: 7px 10px; font-size: 12px; color: #A7F3D0;"
        )
        d_lay.addWidget(self._detail_reqs)

        d_lay.addStretch(1)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self._wishlist_btn = QPushButton("★ 加入愿望单高亮")
        self._wishlist_btn.setObjectName("WishlistBtn")
        self._wishlist_btn.setEnabled(False)
        self._wishlist_btn.clicked.connect(self._toggle_current_wishlist)
        action_row.addWidget(self._wishlist_btn, 1)

        self._jump_build_btn = QPushButton("🔫 查看改枪方案")
        self._jump_build_btn.setVisible(False)
        self._jump_build_btn.clicked.connect(self._jump_to_current_weapon_build)
        action_row.addWidget(self._jump_build_btn)
        d_lay.addLayout(action_row)

        splitter.addWidget(detail_card)
        splitter.setSizes([410, 390])
        lay.addWidget(splitter, 1)
        return tab

    def _build_weapon_meta_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(2, 8, 2, 2)
        lay.setSpacing(8)

        # 梯队筛选条 + 枪种下拉 + 搜索框
        top_row = QHBoxLayout()
        top_row.setSpacing(5)
        self._wtier_btns: dict[str, QPushButton] = {}
        for t_key, t_lbl in (
            ("ALL", "全部梯队"),
            ("T0", "T0 版本答案"),
            ("T1", "T1 一线主力"),
            ("T2", "T2 性价比"),
            ("T3", "T3 开荒娱乐"),
        ):
            btn = QPushButton(t_lbl)
            btn.setCheckable(True)
            btn.setChecked(t_key == "ALL")
            btn.clicked.connect(lambda _c=False, k=t_key: self._set_weapon_tier_filter(k))
            self._wtier_btns[t_key] = btn
            top_row.addWidget(btn)

        self._wcat_combo = QComboBox()
        self._wcat_combo.setStyleSheet(
            "background-color: #0F172A; color: #F8FAFC; border: 1px solid #334155; "
            "border-radius: 5px; padding: 3px 8px; font-size: 12px;"
        )
        for cat in ("全部", "突击步枪", "精确射手步枪", "冲锋枪", "栓动狙击", "霰弹枪", "轻机枪"):
            self._wcat_combo.addItem(cat, cat)
        self._wcat_combo.currentIndexChanged.connect(lambda _i: self._refresh_weapon_list())
        top_row.addWidget(self._wcat_combo)

        self._wsearch_input = QLineEdit()
        self._wsearch_input.setPlaceholderText("搜枪名/口径（如 M4、7.62、MP7）")
        self._wsearch_input.setClearButtonEnabled(True)
        self._wsearch_input.textChanged.connect(lambda _t: self._refresh_weapon_list())
        top_row.addWidget(self._wsearch_input, 1)
        lay.addLayout(top_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(4)

        self._weapon_list = QListWidget()
        self._weapon_list.currentRowChanged.connect(self._on_weapon_selected)
        splitter.addWidget(self._weapon_list)

        w_card = QFrame()
        w_card.setObjectName("DetailCard")
        wc_lay = QVBoxLayout(w_card)
        wc_lay.setContentsMargins(12, 10, 12, 10)
        wc_lay.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(10)
        self._w_icon_lbl = QLabel()
        self._w_icon_lbl.setFixedSize(96, 54)
        self._w_icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._w_icon_lbl.setStyleSheet(
            "background-color: #111827; border: 1px solid #334155; border-radius: 6px; color: #64748B;"
        )
        head.addWidget(self._w_icon_lbl)

        info_col = QVBoxLayout()
        info_col.setSpacing(3)
        title_line = QHBoxLayout()
        title_line.setSpacing(6)
        self._w_tier_badge = QLabel("T0")
        self._w_tier_badge.setStyleSheet(
            "background-color: #7F1D1D; color: #FCA5A5; border-radius: 4px; "
            "padding: 1px 7px; font-weight: bold; font-size: 12px;"
        )
        title_line.addWidget(self._w_tier_badge)
        self._w_name_lbl = QLabel("选择左侧武器查看梯队与改枪推荐")
        self._w_name_lbl.setStyleSheet("font-size: 14px; font-weight: bold; color: #F8FAFC;")
        title_line.addWidget(self._w_name_lbl, 1)
        info_col.addLayout(title_line)

        self._w_ammo_lbl = QLabel("")
        self._w_ammo_lbl.setWordWrap(True)
        self._w_ammo_lbl.setStyleSheet("font-size: 11px; color: #FDE68A;")
        info_col.addWidget(self._w_ammo_lbl)
        head.addLayout(info_col, 1)
        wc_lay.addLayout(head)

        self._w_summary_lbl = QLabel("")
        self._w_summary_lbl.setWordWrap(True)
        self._w_summary_lbl.setStyleSheet("font-size: 12px; color: #CBD5E1;")
        wc_lay.addWidget(self._w_summary_lbl)

        # 改枪方案切换条 + 实时成本条
        plan_row = QHBoxLayout()
        plan_row.setSpacing(6)
        self._w_plan_combo = QComboBox()
        self._w_plan_combo.setStyleSheet(
            "background-color: #1E293B; color: #FDE68A; border: 1px solid #475569; "
            "border-radius: 5px; padding: 3px 8px; font-size: 12px; font-weight: bold;"
        )
        self._w_plan_combo.currentIndexChanged.connect(self._on_build_plan_changed)
        plan_row.addWidget(self._w_plan_combo)

        self._w_cost_lbl = QLabel("")
        self._w_cost_lbl.setStyleSheet("font-size: 12px; font-weight: bold; color: #7DD3FC;")
        plan_row.addWidget(self._w_cost_lbl, 1)
        wc_lay.addLayout(plan_row)

        self._w_mods_list = QListWidget()
        wc_lay.addWidget(self._w_mods_list, 1)

        self._w_tips_lbl = QLabel("")
        self._w_tips_lbl.setWordWrap(True)
        self._w_tips_lbl.setStyleSheet(
            "background-color: #111827; border: 1px solid #1E293B; border-radius: 5px; "
            "padding: 6px 8px; font-size: 11px; color: #94A3B8;"
        )
        wc_lay.addWidget(self._w_tips_lbl)

        w_act_row = QHBoxLayout()
        w_act_row.setSpacing(8)
        self._w_add_wl_btn = QPushButton("★ 将本套改枪配件加入愿望单")
        self._w_add_wl_btn.setObjectName("WishlistBtn")
        self._w_add_wl_btn.setEnabled(False)
        self._w_add_wl_btn.clicked.connect(self._add_current_build_to_wishlist)
        w_act_row.addWidget(self._w_add_wl_btn, 1)

        self._w_copy_btn = QPushButton("📋 复制改枪清单")
        self._w_copy_btn.setEnabled(False)
        self._w_copy_btn.clicked.connect(self._copy_current_weapon_build)
        w_act_row.addWidget(self._w_copy_btn)
        wc_lay.addLayout(w_act_row)

        splitter.addWidget(w_card)
        splitter.setSizes([310, 490])
        lay.addWidget(splitter, 1)
        self._refresh_weapon_list()
        return tab

    def _build_history_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(2, 8, 2, 2)
        lay.setSpacing(8)

        kpi_row = QHBoxLayout()
        self._kpi_label = QLabel("本局暂无 F2 扫描记录（在游戏中打开背包按 F2 后自动归档）")
        self._kpi_label.setStyleSheet(
            "background-color: #0F172A; border: 1px solid #1E293B; border-radius: 6px; "
            "padding: 6px 10px; font-size: 12px; color: #FDE68A; font-weight: bold;"
        )
        kpi_row.addWidget(self._kpi_label, 1)

        self._copy_hist_btn = QPushButton("📋 复制估价清单")
        self._copy_hist_btn.setEnabled(False)
        self._copy_hist_btn.clicked.connect(self._copy_selected_history)
        kpi_row.addWidget(self._copy_hist_btn)

        self._clear_hist_btn = QPushButton("清空记录")
        self._clear_hist_btn.setEnabled(False)
        self._clear_hist_btn.clicked.connect(self.clear_history)
        kpi_row.addWidget(self._clear_hist_btn)
        lay.addLayout(kpi_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(4)

        self._history_list = QListWidget()
        self._history_list.currentRowChanged.connect(self._on_history_selected)
        splitter.addWidget(self._history_list)

        right_panel = QFrame()
        right_panel.setObjectName("DetailCard")
        r_lay = QVBoxLayout(right_panel)
        r_lay.setContentsMargins(10, 10, 10, 10)
        r_lay.setSpacing(6)

        self._hist_regions_lbl = QLabel("选择左侧任意一次 F2 扫描查看高价值战利品明细")
        self._hist_regions_lbl.setWordWrap(True)
        self._hist_regions_lbl.setStyleSheet("color: #93C5FD; font-size: 12px; font-weight: bold;")
        r_lay.addWidget(self._hist_regions_lbl)

        self._hist_items_list = QListWidget()
        r_lay.addWidget(self._hist_items_list, 1)

        splitter.addWidget(right_panel)
        splitter.setSizes([280, 520])
        lay.addWidget(splitter, 1)
        return tab

    def _set_filter_mode(self, mode_key: str) -> None:
        self._filter_mode = mode_key
        for k, btn in self._filter_btns.items():
            btn.setChecked(k == mode_key)
        self._run_search()

    def _run_search(self) -> None:
        all_items = self._db.all_items()
        results = search_items_offline(
            all_items,
            self._search_input.text(),
            filter_mode=self._filter_mode,
            wishlist_items=self._cfg.display.wishlist_items,
            tier_cfg=self._cfg.display.tiers,
            limit=80,
        )
        self._search_results = results
        self._result_count_lbl.setText(f"{len(results)} 条")
        self._item_list.blockSignals(True)
        self._item_list.clear()
        wl_items = self._cfg.display.wishlist_items
        for it in results:
            is_wl = matches_wishlist(it, wl_items)
            flags = "".join(
                f
                for cond, f in (
                    (is_wl, "★"),
                    (it.quest_fir_count > 0 or it.quest_total_count > 0, "任"),
                    (it.hideout_total_count > 0, "藏"),
                )
                if cond
            )
            flag_txt = f"[{flags}] " if flags else ""
            p_txt = format_price_zh(it.best_price) if it.best_price > 0 else "无价"
            src_txt = "市" if it.best_source == PriceSource.FLEA else ("商" if it.best_source == PriceSource.TRADER else "-")
            slot_txt = (
                f" ({format_price_zh(int(round(it.best_price / max(1, it.slots))))}/格)"
                if it.slots > 1 and it.best_price > 0
                else ""
            )
            tier_prof = lookup_weapon_tier(it)
            tier_tag = f"[{tier_prof.tier}] " if tier_prof is not None else ""
            row = QListWidgetItem(f"{tier_tag}{flag_txt}{it.name}  —  {p_txt} [{src_txt}]{slot_txt}")
            tier = classify_tier(it.best_price, self._cfg.display.tiers)
            row.setForeground(QColor(self._cfg.display.colors.wishlist if is_wl else _tier_hex(tier, self._cfg)))
            self._item_list.addItem(row)
        self._item_list.blockSignals(False)
        if results:
            self._item_list.setCurrentRow(0)
            self._on_item_selected(0)
        else:
            self._current_item = None
            self._render_item_detail(None)

    def _load_item_icon(self, uid: str) -> QPixmap | None:
        if not uid or self._icons_dir is None:
            return None
        cached = self._icon_cache.get(uid)
        if cached is not None:
            self._icon_cache.move_to_end(uid)
            return cached
        icon_path = self._icons_dir / f"{uid}.png"
        if not icon_path.exists():
            return None
        pix = QPixmap(str(icon_path))
        if pix.isNull():
            return None
        scaled = pix.scaled(64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self._icon_cache[uid] = scaled
        while len(self._icon_cache) > 128:
            self._icon_cache.popitem(last=False)
        return scaled

    def _on_item_selected(self, row: int) -> None:
        if 0 <= row < len(self._search_results):
            item = self._search_results[row]
            self._current_item = item
            self._render_item_detail(item)
        else:
            self._current_item = None
            self._render_item_detail(None)

    def _render_item_detail(self, item: ItemRecord | None) -> None:
        if item is None:
            self._icon_label.setPixmap(QPixmap())
            self._icon_label.setText("无")
            self._detail_name.setText("未匹配到物品")
            self._detail_sub.setText("尝试输入简称、英文名或清空搜索词浏览高价物")
            self._detail_meta.setText("")
            self._detail_recommend.setText("")
            self._detail_prices.setText("")
            self._detail_reqs.setText("")
            self._wishlist_btn.setEnabled(False)
            self._wishlist_btn.setToolTip("")
            self._jump_build_btn.setVisible(False)
            return

        pix = self._load_item_icon(item.uid)
        if pix is not None:
            self._icon_label.setPixmap(pix)
            self._icon_label.setText("")
        else:
            self._icon_label.setPixmap(QPixmap())
            self._icon_label.setText(item.short_name[:4] or "物品")

        tier = classify_tier(item.best_price, self._cfg.display.tiers)
        self._detail_name.setText(item.name)
        self._detail_name.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {_tier_hex(tier, self._cfg)};")
        en_line = f"{item.en_name}" if item.en_name else ""
        short_line = f"简称：{item.short_name}" if item.short_name else ""
        self._detail_sub.setText(" · ".join(x for x in (short_line, en_line) if x))

        dims = f"{item.width}×{item.height}" if (item.width > 0 and item.height > 0) else f"{item.slots}格"
        stack_tip = f" · 单组上限 {item.stack_max_size}" if item.stack_max_size > 1 else ""
        self._detail_meta.setText(f"占格：{dims} ({max(1, item.slots)}格){stack_tip} · 模式：{self._cfg.game.mode.upper()}")

        bd = compute_price_breakdown(
            item,
            strategy=self._cfg.data.flea_price_strategy,
            intel_center_level=self._cfg.data.intel_center_level,
        )
        if bd.recommended_source == PriceSource.FLEA and bd.flea_net > 0:
            if bd.trader_price > 0 and bd.net_delta_flea_minus_trader > 0:
                rec_msg = f"推荐挂跳蚤：扣税实得 {format_price_zh(bd.flea_net)}（比卖 {bd.trader_name} 多赚 +{format_price_zh(bd.net_delta_flea_minus_trader)}）"
            else:
                rec_msg = f"推荐挂跳蚤：扣税实得 {format_price_zh(bd.flea_net)}（单格 {format_price_zh(bd.per_slot_best)}/格）"
        elif bd.recommended_source == PriceSource.TRADER and bd.trader_price > 0:
            if bd.flea_gross > 0 and bd.flea_net < bd.trader_price:
                diff = bd.trader_price - bd.flea_net
                rec_msg = f"推荐卖 {bd.trader_name}：直售 {format_price_zh(bd.trader_price)}（跳蚤扣税后反而少赚 {format_price_zh(diff)}）"
            elif bd.low_liquidity and bd.flea_gross > 0:
                rec_msg = f"推荐卖 {bd.trader_name}：{format_price_zh(bd.trader_price)}（跳蚤挂单极少，已触发防虚标保护）"
            else:
                rec_msg = f"推荐卖 {bd.trader_name}：{format_price_zh(bd.trader_price)}（单格 {format_price_zh(bd.per_slot_best)}/格）"
        else:
            rec_msg = "暂无有效交易价格（可能为不可售任务/特殊物品）"
        self._detail_recommend.setText(rec_msg)

        intel_lv = int(self._cfg.data.intel_center_level)
        fee_note = f"情报中心 {intel_lv} 级 (-30%)" if intel_lv >= 3 else "标准税率"
        offer_txt = (
            f"<span style='color:#F87171;'>仅 {item.last_offer_count} 单（低流动性）</span>"
            if bd.low_liquidity
            else (f"{item.last_offer_count} 单" if item.last_offer_count >= 0 else "未知")
        )
        price_html = (
            f"<b>跳蚤市场</b>：24h均价 <b>{format_price_zh(item.flea_avg24h) or '-'}</b>"
            f" · 实时最低 <b>{format_price_zh(item.flea_last_low) or '-'}</b><br>"
            f"<b>跳蚤手续费</b>：{format_price_zh(bd.flea_fee) or '0'}（{fee_note}）"
            f" · <b>扣税实得 {format_price_zh(bd.flea_net) or '-'}</b><br>"
            f"<b>在售挂单</b>：{offer_txt}<br>"
            f"<b>商人最高收购</b>：{bd.trader_name} <b>{format_price_zh(bd.trader_price) or '-'}</b>"
            f" · <b>单格均价 {format_price_zh(bd.per_slot_best) or '-'}/格</b>"
        )
        self._detail_prices.setText(price_html)

        req_parts: list[str] = []
        if item.quest_total_count > 0:
            fir_part = f"（其中带出 FIR {item.quest_fir_count}）" if item.quest_fir_count > 0 else "（不限带出）"
            req_parts.append(f"任务共需 {item.quest_total_count} 件{fir_part}")
        if item.hideout_total_count > 0:
            hfir_part = f"（带出 FIR {item.hideout_fir_count}）" if item.hideout_fir_count > 0 else ""
            req_parts.append(f"藏身处共需 {item.hideout_total_count} 件{hfir_part}")
        self._detail_reqs.setText(" · ".join(req_parts) if req_parts else "无任务 / 藏身处升级需求")

        exact_wl, broad_wl = _matching_wishlist_rules(item, self._cfg.display.wishlist_items)
        if exact_wl:
            self._wishlist_btn.setEnabled(True)
            self._wishlist_btn.setText("★ 已在愿望单中（点击移出）")
            self._wishlist_btn.setToolTip("")
        elif broad_wl:
            rule_preview = "、".join(broad_wl[:2])
            self._wishlist_btn.setEnabled(False)
            self._wishlist_btn.setText(f"★ 已由规则「{rule_preview}」命中")
            self._wishlist_btn.setToolTip(
                f"当前物品由自定义宽泛规则「{rule_preview}」高亮；为防止误删同类物品，如需移出请在托盘「设置」中编辑愿望单。"
            )
        else:
            self._wishlist_btn.setEnabled(True)
            self._wishlist_btn.setText("★ 加入愿望单金框高亮")
            self._wishlist_btn.setToolTip("")

        w_prof = lookup_weapon_tier(item)
        if w_prof is not None:
            self._jump_build_btn.setText(f"🔫 {w_prof.tier} 改枪推荐")
            self._jump_build_btn.setVisible(True)
        else:
            self._jump_build_btn.setVisible(False)

    def _jump_to_current_weapon_build(self) -> None:
        item = self._current_item
        if item is None:
            return
        prof = lookup_weapon_tier(item)
        if prof is None:
            return
        # 批量重置筛选控件时屏蔽信号，避免连续 3 次重复扫描全库
        self._weapon_tier_filter = "ALL"
        for k, btn in self._wtier_btns.items():
            btn.setChecked(k == "ALL")
        self._wcat_combo.blockSignals(True)
        self._wcat_combo.setCurrentIndex(0)
        self._wcat_combo.blockSignals(False)
        self._wsearch_input.blockSignals(True)
        self._wsearch_input.clear()
        self._wsearch_input.blockSignals(False)
        self._refresh_weapon_list()
        self._tabs.setCurrentIndex(1)
        for idx, p in enumerate(self._weapon_profiles):
            if p.key == prof.key:
                self._weapon_list.setCurrentRow(idx)
                self._on_weapon_selected(idx)
                break

    def _set_weapon_tier_filter(self, tier_key: str) -> None:
        self._weapon_tier_filter = tier_key
        for k, btn in self._wtier_btns.items():
            btn.setChecked(k == tier_key)
        self._refresh_weapon_list()

    def _refresh_weapon_list(self) -> None:
        cat = str(self._wcat_combo.currentData() or "全部")
        profiles = filter_weapon_profiles(
            tier=self._weapon_tier_filter,
            category=cat,
            query=self._wsearch_input.text(),
        )
        self._weapon_profiles = profiles
        self._weapon_list.blockSignals(True)
        self._weapon_list.clear()
        for p in profiles:
            row = QListWidgetItem(f"[{p.tier}] {p.name}  ({p.caliber} · {p.category})")
            _bg, fg = WEAPON_TIER_COLORS.get(p.tier, ("#1F2937", "#E2E8F0"))
            row.setForeground(QColor(fg))
            self._weapon_list.addItem(row)
        self._weapon_list.blockSignals(False)
        if profiles:
            self._weapon_list.setCurrentRow(0)
            self._on_weapon_selected(0)
        else:
            self._current_weapon_profile = None
            self._current_resolved_build = None
            self._w_mods_list.clear()
            self._w_add_wl_btn.setEnabled(False)
            self._w_copy_btn.setEnabled(False)

    def _on_weapon_selected(self, row: int) -> None:
        if not (0 <= row < len(self._weapon_profiles)):
            return
        prof = self._weapon_profiles[row]
        self._current_weapon_profile = prof
        bg, fg = WEAPON_TIER_COLORS.get(prof.tier, ("#1F2937", "#E2E8F0"))
        self._w_tier_badge.setText(f"{prof.tier} · {prof.category}")
        self._w_tier_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 4px; "
            "padding: 1px 7px; font-weight: bold; font-size: 12px;"
        )
        self._w_name_lbl.setText(prof.name)
        self._w_ammo_lbl.setText(f"口径 {prof.caliber} · 推荐弹药：{prof.recommended_ammo}")
        self._w_summary_lbl.setText(prof.summary)

        self._w_plan_combo.blockSignals(True)
        self._w_plan_combo.clear()
        for idx, b in enumerate(prof.builds):
            self._w_plan_combo.addItem(f"{b.title} ({b.style})", idx)
        self._w_plan_combo.blockSignals(False)
        self._on_build_plan_changed(0)

    def _on_build_plan_changed(self, idx: int) -> None:
        prof = self._current_weapon_profile
        if prof is None or not (0 <= idx < len(prof.builds)):
            return
        self._current_build_idx = idx
        build = prof.builds[idx]
        resolved = resolve_weapon_build_pricing(prof, build, self._db)
        self._current_resolved_build = resolved

        # 武器图标预览
        pix = self._load_item_icon(resolved.base_item.uid) if resolved.base_item is not None else None
        if pix is not None:
            scaled = pix.scaled(90, 48, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self._w_icon_lbl.setPixmap(scaled)
            self._w_icon_lbl.setText("")
        else:
            self._w_icon_lbl.setPixmap(QPixmap())
            self._w_icon_lbl.setText(prof.tier)

        tot_s = format_price_zh(resolved.total_estimated_price) or "-"
        base_s = format_price_zh(resolved.base_price) or "-"
        mods_s = format_price_zh(resolved.mods_total_price) or "0"
        self._w_cost_lbl.setText(f"实时估价({self._cfg.game.mode.upper()})：约 {tot_s}（底枪 {base_s} + 配件 {mods_s}）")

        self._w_mods_list.clear()
        if resolved.mods:
            for m in resolved.mods:
                p_s = format_price_zh(m.price) if m.price > 0 else "按需"
                note_s = f" · {m.note}" if m.note else ""
                item_row = QListWidgetItem(f"[{m.slot}] {m.display_name}  —  {p_s}{note_s}")
                if m.item is not None and matches_wishlist(m.item, self._cfg.display.wishlist_items):
                    item_row.setForeground(QColor(self._cfg.display.colors.wishlist))
                self._w_mods_list.addItem(item_row)
        else:
            self._w_mods_list.addItem("该枪裸枪即达推荐战力，按需补充弹药与瞄具即可。")

        self._w_tips_lbl.setText(f"配枪建议：{build.tips}" if build.tips else f"推荐弹药：{build.ammo}")
        self._w_add_wl_btn.setEnabled(True)
        self._w_copy_btn.setEnabled(True)

    def _add_current_build_to_wishlist(self) -> None:
        resolved = self._current_resolved_build
        if resolved is None:
            return
        cur = list(self._cfg.display.wishlist_items)
        seen = {x.strip().lower() for x in cur if x.strip()}
        added = 0
        for m in resolved.mods:
            key = (m.item.name if m.item is not None else m.display_name).strip()
            if key and key.lower() not in seen:
                seen.add(key.lower())
                cur.append(key)
                added += 1
        if added > 0:
            self._cfg.display.wishlist_items = cur
            if self._on_wishlist_changed is not None:
                self._on_wishlist_changed(cur)
            self._on_build_plan_changed(self._current_build_idx)
        self._w_add_wl_btn.setText(f"✓ 已加入 {added} 件配件至愿望单" if added > 0 else "✓ 配件均已在愿望单中")
        self._reset_w_add_wl_timer.start()

    def _copy_current_weapon_build(self) -> None:
        prof = self._current_weapon_profile
        resolved = self._current_resolved_build
        if prof is None or resolved is None or not (0 <= self._current_build_idx < len(prof.builds)):
            return
        text = format_weapon_build_clipboard(
            prof,
            prof.builds[self._current_build_idx],
            resolved,
            mode=self._cfg.game.mode,
        )
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
            self._w_copy_btn.setText("✓ 已复制方案")
            self._reset_w_copy_timer.start()

    def _toggle_current_wishlist(self) -> None:
        item = self._current_item
        if item is None:
            return
        cur = list(self._cfg.display.wishlist_items)
        exact_wl, broad_wl = _matching_wishlist_rules(item, cur)
        if exact_wl:
            # 仅移除精确命中该物品的条目，绝不误删玩家手写的宽泛子串规则（如“钥匙”）
            exact_low = {k.strip().lower() for k in exact_wl}
            new_list = [kw for kw in cur if kw.strip().lower() not in exact_low]
        elif broad_wl:
            return
        else:
            key = (item.name or item.short_name or item.uid).strip()
            if key:
                cur.append(key)
            new_list = cur
        self._cfg.display.wishlist_items = new_list
        if self._on_wishlist_changed is not None:
            self._on_wishlist_changed(new_list)
        self._run_search()

    def record_scan(
        self,
        tags: list[OverlayTag],
        region_summaries: list[RegionValueSummary],
        *,
        mode: str,
        elapsed_ms: float,
    ) -> ScanHistoryEntry | None:
        """记录一次 F2 高精度扫描快照至本局历史，并刷新统计标签。"""
        entry = build_scan_history_entry(
            tags,
            region_summaries,
            mode=mode,
            elapsed_ms=elapsed_ms,
        )
        if entry is None:
            return None
        self._history.insert(0, entry)
        max_keep = max(5, int(self._cfg.assistant.max_history or 30))
        if len(self._history) > max_keep:
            self._history = self._history[:max_keep]
        self._refresh_history_ui()
        return entry

    def clear_history(self) -> None:
        self._history.clear()
        self._refresh_history_ui()

    @property
    def history_entries(self) -> list[ScanHistoryEntry]:
        return list(self._history)

    def _refresh_history_ui(self) -> None:
        self._history_list.blockSignals(True)
        self._history_list.clear()
        for entry in self._history:
            wl_s = f" · ★{entry.wishlist_hits}" if entry.wishlist_hits > 0 else ""
            red_s = f" · 红{entry.red_hits}" if entry.red_hits > 0 else ""
            row = QListWidgetItem(
                f"[{entry.timestamp}] 总值 {format_price_zh(entry.total_price)} · {entry.item_count}件{wl_s}{red_s}"
            )
            if entry.red_hits > 0:
                row.setForeground(QColor(self._cfg.display.colors.red))
            elif entry.wishlist_hits > 0:
                row.setForeground(QColor(self._cfg.display.colors.wishlist))
            self._history_list.addItem(row)
        self._history_list.blockSignals(False)

        if self._history:
            best_total = max(e.total_price for e in self._history)
            total_reds = sum(e.red_hits for e in self._history)
            total_wl = sum(e.wishlist_hits for e in self._history)
            self._kpi_label.setText(
                f"本局已扫描 {len(self._history)} 次 · 单屏最高 {format_price_zh(best_total)}"
                f" · 大红 {total_reds} 件 · ★愿望单 {total_wl} 次"
            )
            self._copy_hist_btn.setEnabled(True)
            self._clear_hist_btn.setEnabled(True)
            self._history_list.setCurrentRow(0)
            self._on_history_selected(0)
        else:
            self._kpi_label.setText("本局暂无 F2 扫描记录（在游戏中打开背包按 F2 后自动归档）")
            self._copy_hist_btn.setEnabled(False)
            self._clear_hist_btn.setEnabled(False)
            self._hist_regions_lbl.setText("选择左侧任意一次 F2 扫描查看高价值战利品明细")
            self._hist_items_list.clear()

    def _on_history_selected(self, row: int) -> None:
        self._hist_items_list.clear()
        if not (0 <= row < len(self._history)):
            return
        entry = self._history[row]
        avg_slot = int(round(entry.total_price / float(max(1, entry.total_slots))))
        reg_txt = " | ".join(entry.region_labels) if entry.region_labels else "全屏合计"
        self._hist_regions_lbl.setText(
            f"{entry.timestamp} ({entry.mode} · {entry.elapsed_ms / 1000.0:.2f}s) · "
            f"总值 {format_price_zh(entry.total_price)} · 均 {format_price_zh(avg_slot)}/格\n{reg_txt}"
        )
        for it in entry.items:
            flags = "".join(
                f
                for cond, f in (
                    (it.is_wishlist, "★"),
                    (it.need_quest, "任"),
                    (it.need_hideout, "藏"),
                )
                if cond
            )
            flag_s = f"[{flags}] " if flags else ""
            prefix = ">" if it.is_weapon_base_estimate else ""
            src_s = "市" if it.source == PriceSource.FLEA else ("商" if it.source == PriceSource.TRADER else "-")
            qty_s = f" ×{it.stack_count}" if it.stack_count > 1 else ""
            slot_s = f" ({format_price_zh(it.per_slot_price)}/格)" if it.slots > 1 and it.per_slot_price > 0 else ""
            item_row = QListWidgetItem(
                f"{flag_s}{it.name}{qty_s}  —  {prefix}{format_price_zh(it.price)} [{src_s}]{slot_s}"
            )
            item_row.setForeground(
                QColor(self._cfg.display.colors.wishlist if it.is_wishlist else _tier_hex(it.tier, self._cfg))
            )
            self._hist_items_list.addItem(item_row)

    def _copy_selected_history(self) -> None:
        row = self._history_list.currentRow()
        if not (0 <= row < len(self._history)):
            return
        text = format_scan_history_clipboard(self._history[row])
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
            self._copy_hist_btn.setText("✓ 已复制清单")
            self._reset_copy_hist_timer.start()

    def apply_config(self, cfg: AppConfig) -> None:
        self._cfg = cfg
        self._title_label.setText(self._build_title_text())
        self._mode_badge.setText(cfg.game.mode.upper())
        self._apply_opacity(cfg.assistant.opacity)
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(int(round(cfg.assistant.opacity * 100)))
        self._opacity_slider.blockSignals(False)
        self._apply_capture_exclusion()
        if self.isVisible():
            self._run_search()
            self._on_build_plan_changed(self._current_build_idx)

    def refresh_data(self) -> None:
        """物价库重载或切换 PvE/PvP 后刷新查价列表、改枪实时估价与模式角标。"""
        self._mode_badge.setText(self._cfg.game.mode.upper())
        if self.isVisible():
            self._run_search()
            self._on_build_plan_changed(self._current_build_idx)

    def toggle_visible(self, *, tab_index: int | None = None) -> None:
        if self.isVisible() and (tab_index is None or self._tabs.currentIndex() == tab_index):
            self.hide()
            return
        if tab_index is not None:
            self._tabs.setCurrentIndex(tab_index)
        self._mode_badge.setText(self._cfg.game.mode.upper())
        self._run_search()
        if self._current_weapon_profile is not None:
            self._on_build_plan_changed(self._current_build_idx)
        self._ensure_on_screen()
        self.show()
        self._apply_capture_exclusion()
        self.raise_()
        self.activateWindow()
        if self._tabs.currentIndex() == 0:
            self._search_input.setFocus()
            self._search_input.selectAll()

    def _apply_opacity(self, opacity: float) -> None:
        clamped = max(0.35, min(1.0, float(opacity)))
        self.setWindowOpacity(clamped)

    def _apply_capture_exclusion(self) -> None:
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes

            hwnd = int(self.winId())
            if hwnd == 0:
                return
            user32 = ctypes.windll.user32
            user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
            user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
            affinity = 0x00000011 if self._cfg.assistant.exclude_from_capture else 0x00000000
            user32.SetWindowDisplayAffinity(hwnd, affinity)
        except Exception:
            pass

    def _ensure_on_screen(self) -> None:
        screens = QGuiApplication.screens()
        cur_rect = self.geometry()
        if any(s.availableGeometry().intersects(cur_rect.adjusted(40, 20, -40, -40)) for s in screens):
            return
        self._center_on_screen()

    def _restore_ui_state(self) -> None:
        if self._state_file is None or not self._state_file.exists():
            self._center_on_screen()
            return
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
            st = raw.get("assistant_viewer") if isinstance(raw, dict) else None
            if isinstance(st, dict):
                geom = st.get("geometry")
                if isinstance(geom, list) and len(geom) == 4:
                    x, y, w, h = [int(v) for v in geom]
                    if w >= 640 and h >= 420:
                        screens = QGuiApplication.screens()
                        cand = QRect(x, y, w, h)
                        if (not screens) or any(
                            s.availableGeometry().intersects(cand.adjusted(40, 20, -40, -40))
                            for s in screens
                        ):
                            self.setGeometry(x, y, w, h)
                            return
        except Exception:
            pass
        self._center_on_screen()

    def _center_on_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            g = screen.availableGeometry()
            self.move(
                g.x() + max(20, (g.width() - self.width()) // 2),
                g.y() + max(20, (g.height() - self.height()) // 2),
            )

    def _save_ui_state(self) -> None:
        if self._state_file is None:
            return
        try:
            data: dict = {}
            if self._state_file.exists():
                loaded = json.loads(self._state_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            g = self.geometry()
            data["assistant_viewer"] = {
                "geometry": [g.x(), g.y(), g.width(), g.height()],
            }
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._state_file.with_name(f".{self._state_file.name}.asst.{os.getpid()}.tmp")
            tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, self._state_file)
        except Exception:
            pass

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._title_bar.geometry().contains(event.position().toPoint())
        ):
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos is not None:
            self._drag_pos = None
            self._save_ui_state()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def hideEvent(self, event) -> None:
        self._save_ui_state()
        super().hideEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            event.accept()
            return
        super().keyPressEvent(event)
