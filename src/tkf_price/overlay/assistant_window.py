"""PvE 战局助手。查询本地快照，供主程序按需补充公开挂单分布。"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import sys
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from html import escape
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QImage, QKeyEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSlider,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from rapidfuzz import fuzz

from tkf_price.config import AppConfig, CollectionGoal, TierConfig
from tkf_price.data.market_depth import MIN_OFFERS, age_seconds, format_local_time
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import (
    build_scan_history_entry,
    compute_price_breakdown,
    estimate_flea_fee,
    format_price_zh,
    format_scan_history_clipboard,
    item_tier,
    market_attention,
    matches_wishlist,
    pickup_advice,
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
    tier_by_per_slot: bool = False,
    goals: dict[str, CollectionGoal] | None = None,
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
        elif mode == "red":
            value = round(it.best_price / max(1, it.slots)) if tier_by_per_slot else it.best_price
            if value < tiers.red_min:
                continue
        elif mode == "watch" and market_attention(it) in ("", "待查"):
            continue
        elif mode == "goals" and (not goals or it.uid not in goals):
            continue
        filtered.append(it)

    q_raw = (query or "").strip()
    if not q_raw:
        filtered.sort(
            key=lambda x: (
                bool(goals and x.uid in goals and goals[x.uid].remaining),
                1 if (wl_list and matches_wishlist(x, wl_list)) else 0,
                round(x.best_price / max(1, x.slots)) if tier_by_per_slot else x.best_price,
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
    if tier == ValueTier.WATCH:
        return "#FFD477"
    if tier == ValueTier.RED:
        return c.red
    if tier == ValueTier.PURPLE:
        return c.purple
    if tier == ValueTier.BLUE:
        return c.blue
    return c.white


_ASSISTANT_STYLE = """
QWidget#AssistantRoot {
    background-color: #0C141C;
    border: 1px solid #334155;
    border-radius: 10px;
}
QWidget#TitleBar {
    background-color: #121F29;
    border-bottom: 1px solid #21313E;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
}
QLabel {
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "PingFang SC", sans-serif;
}
QTabWidget::pane {
    border: none;
    background-color: #0C141C;
}
QTabBar::tab {
    background-color: #111827;
    color: #94A3B8;
    border: 1px solid #21313E;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 14px;
    margin-right: 4px;
    font-weight: bold;
}
QTabBar::tab:selected {
    background-color: #21313E;
    color: #79E7D2;
    border-color: #475569;
}
QCheckBox { color: #DFEBF4; }
QScrollArea, QScrollArea > QWidget > QWidget { background: #0C141C; border: none; }
QScrollBar:vertical { width: 10px; background: #12202A; }
QScrollBar::handle:vertical { background: #385263; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QComboBox, QSpinBox, QLineEdit {
    background-color: #121F29;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
}
QPushButton:focus, QListWidget:focus, QComboBox:focus, QSpinBox:focus, QLineEdit:focus {
    border-color: #67DCC8;
}
QListWidget {
    background-color: #121F29;
    color: #E2E8F0;
    border: 1px solid #21313E;
    border-radius: 6px;
    outline: none;
    font-size: 13px;
}
QListWidget::item {
    padding: 5px 8px;
    border-bottom: 1px solid #162033;
}
QListWidget::item:selected {
    background-color: #143C3E;
    color: #FFFFFF;
}
QListWidget::item:hover:!selected {
    background-color: #162236;
}
QPushButton {
    background-color: #21313E;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 4px 10px;
    font-size: 13px;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #A8BACE;
}
QPushButton:checked {
    background-color: #16544C;
    color: #FEF08A;
    border-color: #67DCC8;
    font-weight: bold;
}
QPushButton:disabled { color: #9AABBA; background: #17232F; }
QPushButton#Primary { background: #65DCC6; color: #072321; font-weight: bold; padding: 6px 12px; }
QPushButton#Primary:hover { background: #90F1DF; }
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
    background-color: #121F29;
    border: 1px solid #21313E;
    border-radius: 8px;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #334155;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #67DCC8;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
"""


class _ResultRow(QStyledItemDelegate):
    """同列对齐价钱与渠道，长名称优先省略，完整名称仍可搜索和复制。"""

    def sizeHint(self, option, index) -> QSize:
        return QSize(190, 56)

    def paint(self, painter, option, index) -> None:
        data = index.data(Qt.ItemDataRole.UserRole)
        if not data:
            super().paint(painter, option, index)
            return
        name, subtitle, price, channel, color = data
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        rect = option.rect
        painter.save()
        painter.setClipRect(rect)
        painter.fillRect(rect, QColor("#14343A" if chosen else "#1B2F3B" if hover else "#111D27"))
        if chosen:
            painter.fillRect(rect.x(), rect.y(), 3, rect.height(), QColor("#70E0CA"))
        painter.fillRect(rect.x() + 10, rect.bottom(), rect.width() - 20, 1, QColor("#273947"))
        font = painter.font()
        for idx, (text, value) in enumerate(((name, price), (subtitle, channel))):
            font.setPixelSize(14 if idx == 0 else 13)
            font.setBold(idx == 0)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            y = rect.y() + 7 + idx * 22
            right_width = min(rect.width() // 2, metrics.horizontalAdvance(value) + 4)
            left_width = max(0, rect.width() - right_width - 32)
            painter.setPen(QColor("#F1F5F9" if idx == 0 else "#B5C6D4"))
            painter.drawText(QRect(rect.x() + 12, y, left_width, 20),
                             Qt.AlignmentFlag.AlignVCenter,
                             metrics.elidedText(text, Qt.TextElideMode.ElideRight, left_width))
            painter.setPen(QColor(color if idx == 0 else "#B7D4CF"))
            painter.drawText(QRect(rect.right() - 11 - right_width, y, right_width, 20),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             metrics.elidedText(value, Qt.TextElideMode.ElideRight, right_width))
        painter.restore()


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
        on_goals_changed: Callable[[], None] | None = None,
        on_quote: Callable[[str], None] | None = None,
        on_map_targets: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(None)
        self._cfg = cfg
        self._db = db
        self._icons_dir = icons_dir
        self._state_file = state_file
        self._on_wishlist_changed = on_wishlist_changed
        self._on_goals_changed = on_goals_changed
        self._on_quote, self._on_map_targets = on_quote, on_map_targets
        self._last_goal_change: tuple[str, CollectionGoal | None] | None = None
        self._page_limit = 80
        self._last_query = None
        self._source_status = ""
        self._quote_status: dict[str, str] = {}
        self._ended_session = None
        self._last_live_serial = None
        self._visible_history: list[ScanHistoryEntry] = []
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
        self.setMinimumSize(720, 480)
        self.resize(970, 650)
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

        self._quote_timer = QTimer(self)
        self._quote_timer.setSingleShot(True)
        self._quote_timer.setInterval(260)
        self._quote_timer.timeout.connect(self._request_selected)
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
        self._title_label.setStyleSheet("font-weight: bold; font-size: 14px; color: #77E1CC;")
        tb_lay.addWidget(self._title_label)

        pve_badge = QLabel("PvE")
        pve_badge.setStyleSheet(
            "background-color: #1E3A5F; color: #7DD3FC; border: 1px solid #38BDF8; "
            "border-radius: 4px; padding: 1px 7px; font-size: 13px; font-weight: bold;"
        )
        pve_badge.setFixedHeight(23)
        tb_lay.addWidget(pve_badge)
        tb_lay.addStretch(1)

        op_lbl = QLabel("透明")
        op_lbl.setStyleSheet("color: #94A3B8; font-size: 13px;")
        tb_lay.addWidget(op_lbl)

        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(30, 100)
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
        self._tabs.addTab(self._build_lookup_tab(), "查价与目标")
        self._tabs.addTab(self._build_weapon_meta_tab(), "🔫 枪械梯队与改枪 (T0-T3)")
        self._tabs.addTab(self._build_history_tab(), "最近扫描")
        body_lay.addWidget(self._tabs, 1)

        # 底部状态条 + 缩放手柄
        footer = QHBoxLayout()
        footer.setContentsMargins(4, 0, 0, 2)
        self._footer_hint = QLabel("Esc 隐藏 · 截图排除状态待检查")
        self._footer_hint.setStyleSheet("color: #A8BACE; font-size: 13px;")
        self._footer_hint.setWordWrap(True)
        footer.addWidget(self._footer_hint, 1)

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
        self._search_input.setPlaceholderText("查名称或简称，例如 显卡、LEDX、东316…")
        self._search_input.returnPressed.connect(self._focus_results)
        self._search_input.setClearButtonEnabled(True)
        self._search_input.textChanged.connect(lambda _t: self._search_debounce.start())
        top_row.addWidget(self._search_input, 1)

        self._result_count_lbl = QLabel("0 条")
        self._result_count_lbl.setStyleSheet("color: #94A3B8; font-size: 13px; min-width: 56px;")
        self._result_count_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top_row.addWidget(self._result_count_lbl)
        lay.addLayout(top_row)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self._filter_btns: dict[str, QPushButton] = {}
        for mode_key, text in (
            ("all", "全部物品"),
            ("goals", "我的目标"),
            ("wishlist", "★ 愿望"),
            ("quest", "任务"),
            ("hideout", "藏身处"),
            ("watch", "少单与待核"),
            ("red", "高价"),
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

        browser = QWidget()
        rows = QVBoxLayout(browser)
        rows.setContentsMargins(0, 0, 0, 0)
        self._item_list = QListWidget()
        self._item_list.setItemDelegate(_ResultRow(self._item_list))
        self._item_list.setUniformItemSizes(True)
        self._item_list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerItem)
        self._item_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._item_list.currentRowChanged.connect(self._on_item_selected)
        rows.addWidget(self._item_list, 1)
        self._more_btn = QPushButton("再显示 80 项")
        self._more_btn.clicked.connect(self._load_more)
        rows.addWidget(self._more_btn)
        self._clear_filter_btn = QPushButton("清除搜索与筛选")
        self._clear_filter_btn.clicked.connect(self._clear_search)
        self._clear_filter_btn.hide()
        rows.addWidget(self._clear_filter_btn)
        splitter.addWidget(browser)

        detail_card = QFrame()
        detail_card.setObjectName("DetailCard")
        d_lay = QVBoxLayout(detail_card)
        d_lay.setContentsMargins(10, 8, 10, 8)
        d_lay.setSpacing(5)

        head_row = QHBoxLayout()
        head_row.setSpacing(10)
        self._icon_label = QLabel()
        self._icon_label.setFixedSize(62, 62)
        self._icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon_label.setStyleSheet(
            "background-color: #111827; border: 1px solid #334155; border-radius: 6px; color: #A8BACE;"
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
        self._detail_sub.setStyleSheet("font-size: 13px; color: #94A3B8;")
        name_col.addWidget(self._detail_sub)

        self._detail_meta = QLabel("")
        self._detail_meta.setWordWrap(True)
        self._detail_meta.setStyleSheet("font-size: 13px; color: #CBD5E1;")
        name_col.addWidget(self._detail_meta)
        head_row.addLayout(name_col, 1)
        d_lay.addLayout(head_row)

        self._detail_recommend = QLabel("")
        self._detail_recommend.setWordWrap(True)
        for label in (self._detail_meta, self._detail_name, self._detail_sub, self._detail_recommend):
            label.setTextFormat(Qt.TextFormat.PlainText)
        self._detail_recommend.setStyleSheet(
            "background:#123632; border:1px solid #246256; border-radius:7px;"
            "color:#BFFAF0; padding:6px 10px; font-size:16px; font-weight:bold;"
        )
        d_lay.addWidget(self._detail_recommend)
        self._pickup_hint = QLabel()
        self._pickup_hint.setTextFormat(Qt.TextFormat.PlainText)
        self._pickup_hint.setWordWrap(True)
        self._pickup_hint.setStyleSheet("color:#A7F3D0;font-size:13px;font-weight:600;")
        d_lay.addWidget(self._pickup_hint)
        self._decision_hint = QLabel()
        self._decision_hint.setWordWrap(True)
        self._decision_hint.setTextFormat(Qt.TextFormat.PlainText)
        self._decision_hint.setStyleSheet("color:#FFD477;font-size:13px;")
        d_lay.addWidget(self._decision_hint)
        self._history_timer = QTimer(self)
        self._history_timer.setInterval(30_000)
        self._history_timer.timeout.connect(lambda: self._render_supply(self._current_item))
        self._supply_card = self._build_supply_card()
        d_lay.addWidget(self._supply_card)

        self._detail_prices = QLabel("")
        self._detail_prices.setWordWrap(True)
        self._detail_prices.setTextFormat(Qt.TextFormat.RichText)
        self._detail_prices.setStyleSheet("font-size: 13px; line-height: 1.5; color: #E2E8F0;")
        d_lay.addWidget(self._detail_prices)

        self._detail_reqs = QLabel("")
        self._detail_reqs.setWordWrap(True)
        self._detail_reqs.setStyleSheet(
            "background-color: #111827; border: 1px solid #1E293B; border-radius: 6px; "
            "padding: 4px 9px; font-size: 13px; color: #A7F3D0;"
        )
        d_lay.addWidget(self._detail_reqs)

        self._goal_status = QLabel()
        self._goal_status.setWordWrap(True)
        self._goal_status.setTextFormat(Qt.TextFormat.PlainText)
        self._goal_status.setStyleSheet("color:#FFD477;font-weight:bold;")
        d_lay.addWidget(self._goal_status)
        self._goal_btn = QPushButton("设为目标")
        self._goal_btn.clicked.connect(self._edit_goal)
        self._confirm_btn = QPushButton("确认取得 1")
        self._confirm_btn.clicked.connect(self._confirm_goal)
        self._undo_goal_btn = QPushButton("撤销")
        self._undo_goal_btn.clicked.connect(self._undo_goal)
        self._map_goal_btn = QPushButton("地图找点")
        self._map_goal_btn.setToolTip("在当前地图筛选可能出现该目标的已知点位")
        self._map_goal_btn.clicked.connect(self._locate_goal)
        goal_actions = QHBoxLayout()
        goal_actions.setSpacing(4)
        for btn in (self._goal_btn, self._confirm_btn, self._map_goal_btn, self._undo_goal_btn):
            goal_actions.addWidget(btn)
        d_lay.addLayout(goal_actions)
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

        details = QScrollArea()
        details.setWidgetResizable(True)
        details.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        details.setWidget(detail_card)
        details.setMinimumWidth(370)
        self._detail_scroll = details
        splitter.addWidget(details)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([400, 520])
        lay.addWidget(splitter, 1)
        return tab

    def _build_supply_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("SupplyCard")
        card.setStyleSheet(
            "QFrame#SupplyCard {background:#101D2B; border:1px solid #2D4657; border-radius:6px;}"
            "QLabel {color:#CEE1EE; font-size:12px; background:transparent;}"
            "QProgressBar {background:#304455;border:none;border-radius:2px;}"
            "QProgressBar::chunk {background:#5AD2BA;border-radius:2px;}"
        )
        box = QVBoxLayout(card)
        box.setContentsMargins(9, 6, 9, 6)
        box.setSpacing(4)
        self._supply_title = QLabel()
        self._supply_title.setWordWrap(True)
        self._supply_title.setStyleSheet("color:#A7F3D0;font-weight:bold;")
        box.addWidget(self._supply_title)
        pair = QHBoxLayout()
        pair.setSpacing(18)
        self._supply_bars: list[tuple[QLabel, QProgressBar]] = []
        for days in (7, 30):
            column = QVBoxLayout()
            column.setSpacing(3)
            text = QLabel()
            bar = QProgressBar()
            bar.setFixedHeight(4)
            bar.setTextVisible(False)
            bar.setAccessibleName(f"来源快照前 {days} 天挂单达到 {MIN_OFFERS} 笔的采样占比")
            column.addWidget(text)
            column.addWidget(bar)
            pair.addLayout(column, 1)
            self._supply_bars.append((text, bar))
        box.addLayout(pair)
        self._historical_price = QLabel()
        self._historical_price.setTextFormat(Qt.TextFormat.PlainText)
        self._historical_price.setWordWrap(True)
        box.addWidget(self._historical_price)
        card.setToolTip(
            "以挂单源时间为准，排除当前快照。同一时刻只计一次，缺失样本不补零。"
            "条形越长，历史采样中至少有 20 单的比例越高。挂单不代表成交。\n"
            "历取本机近 7 天的可靠区间价。估取快照前 48 小时内至少 3 次足量挂单的公开均价。"
            "行情明显波动时停用历史估值。"
        )
        card.hide()
        return card

    def _render_supply(self, item: ItemRecord | None) -> None:
        self._history_timer.stop()
        self._supply_title.clear()
        self._historical_price.clear()
        self._historical_price.hide()
        if not item or item.market_state not in ("thin", "empty", "band"):
            self._supply_card.hide()
            return
        supply = item.supply
        sparse = item.market_state in ("thin", "empty")
        history = self._db.band_history(item) if sparse else None
        if not supply.samples_30d and not (history and history.samples_30d):
            self._supply_card.hide()
            return
        self._supply_card.show()
        label = (supply.pattern or "少单待核") if sparse else "历史供给"
        self._supply_title.setText(f"{label}   ·   挂单达到 {MIN_OFFERS} 笔的采样占比" if supply.samples_30d else "本机历史")
        spans = ((7, supply.full_7d, supply.samples_7d), (30, supply.full_30d, supply.samples_30d))
        for (text, bar), (days, full, total) in zip(self._supply_bars, spans, strict=True):
            text.setVisible(bool(supply.samples_30d))
            bar.setVisible(bool(total))
            ratio = f"{full}/{total}   {full / total:.1%}" if total else "无记录"
            text.setText(f"{days} 天   {ratio}")
            bar.setRange(0, max(1, total))
            bar.setValue(full)
            bar.setAccessibleDescription(text.text())
        if not history:
            return
        if history.samples_30d and self.isVisible():
            self._history_timer.start()
        reference = 0
        if history.reference:
            reference = history.reference
            text = (
                f"历 · 本机 5%–10% 税前 {history.reference:,} ₽   ·   {format_local_time(history.observed)}\n"
                f"近 7 天有 {history.samples_7d} 次可靠记录，取最近一次。"
            )
        elif history.volatile:
            text = "历史挂牌波动较大，暂不提供参考价。"
        elif supply.estimate:
            reference = supply.estimate
            text = (
                f"估 · 公开历史税前 {supply.estimate:,} ₽   ·   最近 {format_local_time(supply.estimate_as_of)}\n"
                f"本机记录不足，取此前 48 小时内 {supply.estimate_samples} 次足量挂单的均价。"
            )
        else:
            text = "可靠历史记录不足，暂不估算。"
        if reference and self._cfg.data.flea_deduct_fee:
            if item.base_price > 0:
                fee = estimate_flea_fee(
                    reference, item.base_price,
                    intel_center_level=self._cfg.data.intel_center_level,
                    hideout_management_level=self._cfg.data.hideout_management_level,
                )
                text += f"\n预估手续费 {fee:,} ₽（{fee / reference:.1%}） · 预计到手 {max(0, reference - fee):,} ₽"
            else:
                text += "\n缺少计费基准，无法估算手续费与到手金额。"
        if item.best_source == PriceSource.TRADER and (history.reference or supply.estimate) and not history.volatile:
            text += " 商人回收更划算。"
        self._historical_price.setText(text)
        self._historical_price.show()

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
            "border-radius: 5px; padding: 3px 8px; font-size: 13px;"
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
            "background-color: #111827; border: 1px solid #334155; border-radius: 6px; color: #A8BACE;"
        )
        head.addWidget(self._w_icon_lbl)

        info_col = QVBoxLayout()
        info_col.setSpacing(3)
        title_line = QHBoxLayout()
        title_line.setSpacing(6)
        self._w_tier_badge = QLabel("T0")
        self._w_tier_badge.setStyleSheet(
            "background-color: #7F1D1D; color: #FCA5A5; border-radius: 4px; "
            "padding: 1px 7px; font-weight: bold; font-size: 13px;"
        )
        title_line.addWidget(self._w_tier_badge)
        self._w_name_lbl = QLabel("选择左侧武器查看梯队与改枪推荐")
        self._w_name_lbl.setStyleSheet("font-size: 14px; font-weight: bold; color: #F8FAFC;")
        title_line.addWidget(self._w_name_lbl, 1)
        info_col.addLayout(title_line)

        self._w_ammo_lbl = QLabel("")
        self._w_ammo_lbl.setWordWrap(True)
        self._w_ammo_lbl.setStyleSheet("font-size: 14px; color: #77E1CC;")
        info_col.addWidget(self._w_ammo_lbl)
        head.addLayout(info_col, 1)
        wc_lay.addLayout(head)

        self._w_summary_lbl = QLabel("")
        self._w_summary_lbl.setWordWrap(True)
        self._w_summary_lbl.setStyleSheet("font-size: 13px; color: #CBD5E1;")
        wc_lay.addWidget(self._w_summary_lbl)

        # 改枪方案切换条 + 实时成本条
        plan_row = QHBoxLayout()
        plan_row.setSpacing(6)
        self._w_plan_combo = QComboBox()
        self._w_plan_combo.setStyleSheet(
            "background-color: #1E293B; color: #FDE68A; border: 1px solid #475569; "
            "border-radius: 5px; padding: 3px 8px; font-size: 13px; font-weight: bold;"
        )
        self._w_plan_combo.currentIndexChanged.connect(self._on_build_plan_changed)
        plan_row.addWidget(self._w_plan_combo)

        self._w_cost_lbl = QLabel("")
        self._w_cost_lbl.setStyleSheet("font-size: 13px; font-weight: bold; color: #7DD3FC;")
        plan_row.addWidget(self._w_cost_lbl, 1)
        wc_lay.addLayout(plan_row)

        self._w_mods_list = QListWidget()
        wc_lay.addWidget(self._w_mods_list, 1)

        self._w_tips_lbl = QLabel("")
        self._w_tips_lbl.setWordWrap(True)
        self._w_tips_lbl.setStyleSheet(
            "background-color: #111827; border: 1px solid #1E293B; border-radius: 5px; "
            "padding: 6px 8px; font-size: 13px; color: #94A3B8;"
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
        self._scope_combo = QComboBox()
        self._scope_combo.setMinimumWidth(142)
        self._scope_combo.addItem("最近扫描")
        self._scope_combo.currentIndexChanged.connect(lambda _idx: self._refresh_history_ui())
        self._end_session_btn = QPushButton("结束本局记录")
        self._end_session_btn.setEnabled(False)
        self._end_session_btn.clicked.connect(self._end_session)
        scopes = QHBoxLayout()
        scopes.addWidget(self._scope_combo)
        scope_help = QLabel("保留扫描时估价，取得数量由你确认。")
        scopes.addWidget(scope_help, 1)
        scopes.addWidget(self._end_session_btn)
        lay.addLayout(scopes)
        self._kpi_label = QLabel("还没有扫描记录")
        self._kpi_label.setWordWrap(True)
        self._kpi_label.setStyleSheet(
            "background-color: #0F172A; border: 1px solid #1E293B; border-radius: 6px; "
            "padding: 6px 10px; font-size: 14px; color: #77E1CC; font-weight: bold;"
        )
        kpi_row.addWidget(self._kpi_label, 1)

        self._copy_hist_btn = QPushButton("📋 复制估价清单")
        self._copy_hist_btn.setEnabled(False)
        self._copy_hist_btn.clicked.connect(self._copy_selected_history)
        kpi_row.addWidget(self._copy_hist_btn)

        self._clear_hist_btn = QPushButton("清空全部")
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
        self._hist_regions_lbl.setStyleSheet("color: #93C5FD; font-size: 13px; font-weight: bold;")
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

    def _clear_search(self) -> None:
        self._search_input.clear()
        self._set_filter_mode("all")
        self._search_input.setFocus()

    def _load_more(self) -> None:
        old_count = len(self._search_results)
        self._page_limit += 80
        self._run_search()
        if len(self._search_results) > old_count:
            self._item_list.setCurrentRow(old_count)
            self._item_list.setFocus()

    def _focus_results(self) -> None:
        self._run_search()
        if self._search_results:
            self._item_list.setFocus()

    def _run_search(self, *, quotes_only: bool = False) -> None:
        self._search_debounce.stop()
        query = self._search_input.text()
        key = (query, self._filter_mode)
        current = self._current_item.uid if self._current_item and self._last_query == key else ""
        top_uid = ""
        if current and (
            self._item_list.verticalScrollBar().value() > 0
            or not self._item_list.visualRect(self._item_list.currentIndex()).intersects(
                self._item_list.viewport().rect()
            )
        ):
            # 分布返回可能改变排序。保留浏览首行，包括用户选中下方物品后又滚回顶部的情形。
            row = self._item_list.indexAt(QPoint(2, 2)).row()
            if 0 <= row < len(self._search_results):
                top_uid = self._search_results[row].uid
        if key != self._last_query:
            self._page_limit = 80
            self._last_query = key
        cfg = self._cfg.display
        all_items = self._db.all_items()
        results = search_items_offline(
            all_items, query, filter_mode=self._filter_mode,
            wishlist_items=cfg.wishlist_items, tier_cfg=cfg.tiers,
            tier_by_per_slot=cfg.tier_by_per_slot, goals=cfg.goals, limit=len(all_items),
        )
        count = len(results)
        selected = next((i for i, it in enumerate(results) if it.uid == current), 0) if current else 0
        top = next((i for i, it in enumerate(results) if it.uid == top_uid), None) if top_uid else None
        needed = selected + 1
        if top is not None:
            # 接近页尾时，新报价挤入会把可见行推向下一页，先补齐这一屏。
            visible_rows = max(1, self._item_list.count() - self._item_list.verticalScrollBar().maximum())
            needed = max(needed, top + visible_rows)
        self._page_limit = max(self._page_limit, ((needed + 79) // 80) * 80)
        previous = self._search_results
        self._search_results = results[:self._page_limit]
        self._result_count_lbl.setText(f"显示 {len(self._search_results):,} / {count:,}")
        self._filter_btns["red"].setText("高价 · 单格" if cfg.tier_by_per_slot else "高价 · 总价")
        self._more_btn.setVisible(self._page_limit < count)
        self._more_btn.setText(f"再显示 {min(80, max(0, count - self._page_limit))} 项")
        self._clear_filter_btn.setVisible(not results and bool(query or self._filter_mode != "all"))
        self._item_list.blockSignals(True)
        # 报价按物品陆续返回。无需为一次局部更新销毁已加载的整张列表。
        reuse = quotes_only and len(previous) == len(self._search_results) == self._item_list.count()
        if not reuse:
            self._item_list.clear()
        for index, it in enumerate(self._search_results):
            if reuse and previous[index] is it:
                continue
            wish = matches_wishlist(it, cfg.wishlist_items)
            attention = market_attention(it)
            goal = cfg.goals.get(it.uid)
            flags = []
            if goal:
                flags.append(f"缺 {goal.remaining}" if goal.remaining else "已达标")
            if attention:
                flags.append(attention)
            elif "旧快照" in it.market_warning:
                flags.append("旧快照")
            if it.quest_total_count:
                flags.append("任务")
            if it.hideout_total_count:
                flags.append("藏身处")
            flags.append(f"{max(1, it.slots)} 格")
            subtitle = "  ·  ".join(flags)
            amount = it.best_price
            if cfg.price_display_mode == "per_slot" and it.slots > 1:
                amount = round(amount / it.slots)
            price = format_price_zh(amount) or "暂无报价"
            if amount and cfg.price_display_mode == "per_slot" and it.slots > 1:
                price += "/格"
            if it.best_source.historical_badge:
                channel = "历 · 本机" if it.best_source == PriceSource.HISTORY else "估 · 公开"
                if it.fee_deducted:
                    channel += "净额"
            elif it.best_source == PriceSource.FLEA:
                channel = "市 · 净" if it.fee_deducted else "市 · 5–10%"
            else:
                channel = "商人" if it.best_source == PriceSource.TRADER else "待核"
            name = ("★ " if wish else "") + it.name
            row = self._item_list.item(index) if reuse else QListWidgetItem()
            row.setText(f"{name}  {price}  {channel}  {subtitle}")
            color = _tier_hex(item_tier(it, cfg), self._cfg)
            row.setData(Qt.ItemDataRole.UserRole, (name, subtitle, price, channel, color))
            row.setToolTip(row.text())
            row.setForeground(QColor(color))
            if not reuse:
                self._item_list.addItem(row)
        self._item_list.blockSignals(False)
        if results:
            if self._item_list.currentRow() == selected:
                if self._current_item is not self._search_results[selected]:
                    self._on_item_selected(selected)
            else:
                self._item_list.setCurrentRow(selected)
            if top is not None:
                self._item_list.scrollToItem(
                    self._item_list.item(top), QListWidget.ScrollHint.PositionAtTop,
                )
        else:
            self._current_item = None
            self._render_item_detail(None)

    def _request_selected(self) -> None:
        if self._current_item and self._on_quote and self._cfg.data.market_depth_enabled and self.isVisible():
            self._on_quote(self._current_item.uid)

    def quote_result(self, uid: str, note: str) -> None:
        was_pending = uid in self._quote_status
        if note:
            self._quote_status[uid] = note
        else:
            self._quote_status.pop(uid, None)
        # 先前不在第一页的物品也可能凭新报价进入结果。失败只需更新当前详情。
        if self.isVisible() and uid:
            if not note:
                self._run_search(quotes_only=True)
            if (note or was_pending) and self._current_item and self._current_item.uid == uid:
                self._render_item_detail(self._current_item)

    def _load_item_icon(self, uid: str) -> QPixmap | None:
        if not uid or self._icons_dir is None:
            return None
        cached = self._icon_cache.get(uid)
        if cached is not None:
            self._icon_cache.move_to_end(uid)
            return cached
        if not re.fullmatch(r"[A-Za-z0-9_-]+", uid):
            return None
        # 同步器保存 WebP，部分 Qt 分发包没有 WebP 插件。保留本地旧 PNG。
        for ext in ("webp", "png"):
            icon_path = self._icons_dir / f"{uid}.{ext}"
            if not icon_path.is_file():
                continue
            try:
                with Image.open(icon_path) as icon:
                    rgba = icon.convert("RGBA")
                    buf = rgba.tobytes()
                    pix = QPixmap.fromImage(QImage(buf, rgba.width, rgba.height, QImage.Format.Format_RGBA8888))
                if not pix.isNull():
                    break
            except (OSError, ValueError, SyntaxError):
                continue
        else:
            return None
        scaled = pix.scaled(58, 58, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self._icon_cache[uid] = scaled
        while len(self._icon_cache) > 128:
            self._icon_cache.popitem(last=False)
        return scaled

    def _on_item_selected(self, row: int) -> None:
        if 0 <= row < len(self._search_results):
            item = self._search_results[row]
            if self._current_item is None or item.uid != self._current_item.uid:
                self._detail_scroll.verticalScrollBar().setValue(0)
            self._current_item = item
            self._render_item_detail(item)
            self._quote_timer.start()
        else:
            self._current_item = None
            self._render_item_detail(None)

    def _render_item_detail(self, item: ItemRecord | None) -> None:
        self._render_supply(item)
        if item is None:
            self._icon_label.setPixmap(QPixmap())
            self._icon_label.setText("无")
            self._detail_name.setText("未匹配到物品")
            self._detail_sub.setText("尝试输入简称、英文名或清空搜索词浏览高价物")
            self._detail_meta.setText("")
            self._detail_recommend.setText("")
            self._pickup_hint.clear()
            self._pickup_hint.hide()
            self._detail_prices.setText("")
            self._decision_hint.setText("基础物品库待同步，可在设置的检查与维护页刷新。" if not self._db.item_count else "")
            self._decision_hint.setVisible(not self._db.item_count)
            self._goal_status.clear()
            self._goal_status.hide()
            self._goal_btn.setEnabled(False)
            self._confirm_btn.hide()
            self._undo_goal_btn.setVisible(self._last_goal_change is not None)
            self._map_goal_btn.hide()
            self._detail_reqs.setText("")
            self._wishlist_btn.setEnabled(False)
            self._wishlist_btn.setText("★ 加入愿望单高亮")
            self._wishlist_btn.setToolTip("")
            self._jump_build_btn.setVisible(False)
            return

        pix = self._load_item_icon(item.uid)
        if pix is not None:
            self._icon_label.setPixmap(pix)
        else:
            self._icon_label.setPixmap(QPixmap())
            name = item.short_name or "物品"
            self._icon_label.setText(self._icon_label.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 56))

        tier = item_tier(item, self._cfg.display)
        self._detail_name.setText(item.name)
        self._detail_name.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {_tier_hex(tier, self._cfg)};")
        en_line = f"{item.en_name}" if item.en_name else ""
        short_line = f"简称：{item.short_name}" if item.short_name else ""
        self._detail_sub.setText(" · ".join(x for x in (short_line, en_line) if x))

        dims = f"{item.width}×{item.height}" if (item.width > 0 and item.height > 0) else f"{item.slots}格"
        stack_tip = f" · 单组上限 {item.stack_max_size}" if item.stack_max_size > 1 else ""
        self._detail_meta.setText(f"占格：{dims} ({max(1, item.slots)}格){stack_tip}")

        bd = compute_price_breakdown(
            item, intel_center_level=self._cfg.data.intel_center_level,
            hideout_management_level=self._cfg.data.hideout_management_level,
        )
        goal = self._cfg.display.goals.get(item.uid)
        self._goal_btn.setEnabled(True)
        self._goal_btn.setText("编辑目标" if goal else "设为目标")
        self._confirm_btn.setVisible(bool(goal and goal.remaining))
        self._confirm_btn.setText("确认带出 1" if goal and goal.fir else "确认取得 1")
        self._undo_goal_btn.setVisible(self._last_goal_change is not None)
        self._map_goal_btn.setVisible(
            bool(goal and goal.remaining and self._cfg.maps.enabled and self._on_map_targets)
        )
        self._goal_status.setText(
            f"★ {goal.origin}    已确认 {goal.owned} / {goal.target}"
            + ("   需战局带出" if goal.fir else "") if goal else ""
        )
        if item.best_source.historical_badge:
            channel = "本机历史 5%–10%" if item.best_source == PriceSource.HISTORY else "公开历史估算"
            if item.fee_deducted:
                channel += " · 净额"
        elif item.best_source == PriceSource.TRADER:
            channel = "商人收购"
        else:
            channel = "市场净额" if item.fee_deducted else "市场 5%–10%"
        goal_note = (f"还缺 {goal.remaining} 件   ·   " if goal.remaining else "已达标   ·   ") if goal else ""
        summary = f"{channel}    {item.best_price:,} ₽" if item.best_price else "暂无可靠报价"
        self._detail_recommend.setText(goal_note + summary)
        advice = pickup_advice(item, self._cfg.display)
        active_goal = bool(goal and goal.remaining and advice.action)
        self._goal_status.setVisible(bool(goal and not active_goal))
        reason = self._goal_status.text() if active_goal else advice.reason
        self._pickup_hint.setText(f"{advice.action}    ·    {reason}" if advice.action else "")
        self._pickup_hint.setVisible(bool(advice.action))
        explanations = {
            "thin": f"挂单不足 {MIN_OFFERS} 笔，可能稀缺。请先核对用途。",
            "empty": "暂时没有挂单，保留价值待核。",
            "pending": "暂缺完整挂单分布，先参考商人回收价。",
            "unavailable": "该物品不能在跳蚤市场交易。",
            "expired": "行情已过期，等待新挂单分布。",
            "cost": "预估费用不低于报价，市场价值待核。",
            "incomplete": "挂单分布不完整，市场价值待核。",
        }
        notes = []
        if item.market_state in explanations and not (
            item.market_state in ("thin", "empty") and item.supply.pattern
        ):
            notes.append(explanations[item.market_state])
        if item.supply.volatile and advice.reason != "近期挂牌波动大":
            notes.append("近期挂牌波动大")
        if item.market_warning:
            notes.append(item.market_warning)
        if not self._cfg.data.market_depth_enabled:
            notes.append("联网挂单已关闭")
        elif item.uid in self._quote_status:
            notes.append(self._quote_status[item.uid])
        if self._source_status == "离线缓存":
            notes.append("基础资料离线缓存")
        self._decision_hint.setVisible(bool(notes))
        self._decision_hint.setText("  ·  ".join(notes))
        lines = []
        if bd.flea_gross:
            lines.append(f"挂单 5%–10% 均价   <b>{bd.flea_gross:,} ₽</b>　·　{item.last_offer_count} 单")
            if item.base_price > 0:
                lines.append(
                    f"预计手续费 {bd.flea_fee:,} ₽（{bd.flea_fee / bd.flea_gross:.1%}）　·　净额 {bd.flea_net:,} ₽"
                )
            else:
                lines.append("缺少计费基准，未扣手续费")
        trader = f"{escape(bd.trader_name)}　{bd.trader_price:,} ₽" if bd.trader_price else "暂无收购价"
        if item.best_source.historical_badge:
            lines.append(f"当前 {item.last_offer_count} 单 · 历史参考已计入估值，实际成交价可能不同")
        elif not bd.flea_gross and item.last_offer_count >= 0 and item.market_state != "unavailable":
            lines.append(f"快照共 {item.last_offer_count} 单 · 市场价待核　｜　{trader}")
        else:
            lines.append(f"商人收购　{trader}")
        if item.best_price and item.slots > 1:
            lines.append(f"每格 <b>{bd.per_slot_best:,} ₽</b>　·　分档按{'单格' if self._cfg.display.tier_by_per_slot else '总价'}")
        if item.market_as_of:
            lines.append(f"挂单源 {format_local_time(item.market_as_of)}　·　检查 {format_local_time(item.market_checked_at)}")
        elif item.last_offer_count >= 0 and item.updated_at and item.market_state != "unavailable":
            lines.append(f"物品快照 {format_local_time(item.updated_at)}　·　仅提供挂单笔数")
        checked = self._db.last_synced_at()
        if not checked:
            cache = "资料未初始化"
        elif not 0 <= age_seconds(checked) < 3600:
            cache = "旧缓存"
        else:
            cache = "本地缓存"
        lines.append(f"物品资料 {cache}　·　检查 {format_local_time(checked)}")
        self._detail_prices.setText("<br>".join(lines))
        self._detail_prices.setToolTip("物品与商人来自 tarkov.dev，挂单来自 Tarkovstammtisch PvE。时间为本机时区，挂单不代表成交。")
        req_parts: list[str] = []
        if item.quest_total_count > 0:
            fir_part = f"（其中带出 FIR {item.quest_fir_count}）" if item.quest_fir_count > 0 else "（不限带出）"
            req_parts.append(f"任务共需 {item.quest_total_count} 件{fir_part}")
        if item.hideout_total_count > 0:
            hfir_part = f"（带出 FIR {item.hideout_fir_count}）" if item.hideout_fir_count > 0 else ""
            req_parts.append(f"藏身处共需 {item.hideout_total_count} 件{hfir_part}")
        if not self._db.has_item_requirements():
            req_parts.append("需求待同步，现有资料仅供参考")
        self._detail_reqs.setText(" · ".join(req_parts) if req_parts else "未发现任务或藏身处需求")

        exact_wl, broad_wl = _matching_wishlist_rules(item, self._cfg.display.wishlist_items)
        if exact_wl:
            self._wishlist_btn.setEnabled(True)
            self._wishlist_btn.setText("★ 移出愿望单")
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
            self._wishlist_btn.setText("★ 加入愿望单")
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
            "padding: 1px 7px; font-weight: bold; font-size: 13px;"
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
        self._w_cost_lbl.setText(f"PvE 估价：约 {tot_s}（底枪 {base_s} + 配件 {mods_s}）")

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
            key = item.uid.strip()
            if key:
                cur.append(key)
            new_list = cur
        self._cfg.display.wishlist_items = new_list
        if self._on_wishlist_changed is not None:
            self._on_wishlist_changed(new_list)
        self._run_search()

    def _edit_goal(self) -> None:
        item = self._current_item
        if not item:
            return
        previous = self._cfg.display.goals.get(item.uid)
        goal = previous or CollectionGoal()
        dialog = QDialog(self)
        dialog.setWindowTitle("个人目标")
        dialog.setMinimumWidth(355)
        dialog.setStyleSheet("QDialog { background: #111D27; }")
        form = QFormLayout(dialog)
        title = QLabel(item.name)
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        form.addRow(title)
        origin = QComboBox()
        origin.addItems(["自选", "任务", "藏身处", "愿望单"])
        origin.setCurrentText(goal.origin)
        target, owned = QSpinBox(), QSpinBox()
        target.setRange(1, 9999)
        owned.setRange(0, 9999)
        target.setValue(goal.target)
        owned.setValue(goal.owned)
        fir = QCheckBox("需战局带出")
        fir.setChecked(goal.fir)
        form.addRow("用途", origin)
        form.addRow("目标数量", target)
        form.addRow("已确认数量", owned)
        form.addRow(fir)
        form.addRow(QLabel("只按手动确认更新。反复扫描不改变进度。"))
        buttons = QDialogButtonBox()
        buttons.addButton("保存目标", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        if previous:
            remove = buttons.addButton("移除目标", QDialogButtonBox.ButtonRole.DestructiveRole)
            remove.clicked.connect(lambda: dialog.done(2))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        result = dialog.exec()
        if result == 2:
            self._save_goal(item.uid, None)
        elif result == QDialog.DialogCode.Accepted:
            self._save_goal(item.uid, CollectionGoal(target.value(), owned.value(), origin.currentText(), fir.isChecked()))
        dialog.deleteLater()

    def _save_goal(self, uid: str, new: CollectionGoal | None, *, undo: bool = False) -> None:
        goals = self._cfg.display.goals
        before = goals.get(uid)
        if new == before:
            return
        self._last_goal_change = None if undo else (uid, before)
        item = self._db.get(uid)
        self._undo_goal_btn.setToolTip(f"撤销上次目标变更 · {item.name if item else uid}")
        if new is None:
            goals.pop(uid, None)
        else:
            goals[uid] = new
        if self._on_goals_changed:
            self._on_goals_changed()
        self._run_search()

    def _confirm_goal(self) -> None:
        item = self._current_item
        goal = self._cfg.display.goals.get(item.uid) if item else None
        if goal and goal.remaining:
            self._save_goal(item.uid, replace(goal, owned=goal.owned + 1))

    def _undo_goal(self) -> None:
        if self._last_goal_change:
            self._save_goal(*self._last_goal_change, undo=True)

    def _locate_goal(self) -> None:
        if self._current_item and self._on_map_targets and self._cfg.maps.enabled:
            self._on_map_targets(self._current_item.uid)

    def record_scan(
        self,
        tags: list[OverlayTag],
        region_summaries: list[RegionValueSummary],
        *,
        elapsed_ms: float,
        session: dict | None = None,
        frame_id: int = 0,
    ) -> ScanHistoryEntry | None:
        """记录一次 F2 高精度扫描快照至本局历史，并刷新统计标签。"""
        entry = build_scan_history_entry(
            tags,
            region_summaries,
            elapsed_ms=elapsed_ms,
        )
        if entry is None:
            return None
        entry.frame_id = frame_id
        serial = (session or {}).get("serial")
        self._last_live_serial = None
        if session and serial and session.get("live") and session.get("in_raid"):
            if self._ended_session != serial:
                self._last_live_serial = serial
                entry.scope = f"战局 {serial} · {session.get('map_key') or '地图待确认'}"
        elif session and not session.get("in_raid") and serial:
            entry.scope = "局外仓库"
        self._end_session_btn.setEnabled(self._last_live_serial is not None)
        self._history.insert(0, entry)
        max_keep = max(5, int(self._cfg.assistant.max_history or 30))
        if len(self._history) > max_keep:
            self._history = self._history[:max_keep]
        self._sync_scopes()
        self._refresh_history_ui()
        return entry

    def _end_session(self) -> None:
        self._ended_session = self._last_live_serial
        self._end_session_btn.setEnabled(False)
        self._end_session_btn.setToolTip("后续扫描归入未分组，直到日志确认下一局")

    def _sync_scopes(self) -> None:
        previous = self._scope_combo.currentText()
        self._scope_combo.blockSignals(True)
        self._scope_combo.clear()
        self._scope_combo.addItems(["最近扫描", *dict.fromkeys(e.scope for e in self._history)])
        self._scope_combo.setCurrentText(previous)
        self._scope_combo.blockSignals(False)

    def clear_history(self) -> None:
        self._history.clear()
        self._sync_scopes()
        self._refresh_history_ui()

    @property
    def history_entries(self) -> list[ScanHistoryEntry]:
        return list(self._history)

    def _refresh_history_ui(self) -> None:
        scope = self._scope_combo.currentText()
        self._visible_history = [
            entry for entry in self._history if scope == "最近扫描" or entry.scope == scope
        ]
        self._history_list.blockSignals(True)
        self._history_list.clear()
        for entry in self._visible_history:
            wl_s = f" · ★{entry.wishlist_hits}" if entry.wishlist_hits > 0 else ""
            red_s = f" · 红{entry.red_hits}" if entry.red_hits > 0 else ""
            kind = "单品估值" if entry.detail_only else f"已估 {entry.item_count} 件"
            row = QListWidgetItem(
                f"{entry.timestamp}   {entry.scope}\n"
                f"{kind}   {format_price_zh(entry.total_price) or '待核'}{wl_s}{red_s}"
            )
            if entry.red_hits > 0:
                row.setForeground(QColor(self._cfg.display.colors.red))
            elif entry.wishlist_hits > 0:
                row.setForeground(QColor(self._cfg.display.colors.wishlist))
            self._history_list.addItem(row)
        self._history_list.blockSignals(False)

        if self._visible_history:
            best_total = max(e.total_price for e in self._visible_history)
            total_reds = sum(e.red_hits for e in self._visible_history)
            total_wl = sum(e.wishlist_hits for e in self._visible_history)
            self._kpi_label.setText(
                f"{scope} {len(self._visible_history)} 次 · 单屏最高 {format_price_zh(best_total) or '待核'}"
                f" · 高价命中 {total_reds} 次 · 愿望命中 {total_wl} 次"
            )
            self._copy_hist_btn.setEnabled(True)
            self._clear_hist_btn.setEnabled(True)
            self._history_list.setCurrentRow(0)
            self._on_history_selected(0)
        else:
            self._kpi_label.setText("还没有扫描记录。背包中按扫描键即可归档。")
            self._copy_hist_btn.setEnabled(False)
            self._clear_hist_btn.setEnabled(False)
            self._hist_regions_lbl.setText("选择左侧任意一次 F2 扫描查看高价值战利品明细")
            self._hist_items_list.clear()

    def _on_history_selected(self, row: int) -> None:
        self._hist_items_list.clear()
        if not (0 <= row < len(self._visible_history)):
            return
        entry = self._visible_history[row]
        avg_slot = int(round(entry.total_price / float(max(1, entry.total_slots))))
        kind = "单品估值" if entry.detail_only else "全屏估值"
        regions = " | ".join(entry.region_labels)
        reg_txt = f"\n分区（从左到右） {regions}" if regions else ""
        self._hist_regions_lbl.setText(
            f"{entry.timestamp} ({entry.elapsed_ms / 1000.0:.2f}s) · "
            f"{kind} {format_price_zh(entry.total_price) or '待核'} · 均 {format_price_zh(avg_slot) or '—'}/格{reg_txt}"
        )
        for it in entry.items:
            flags = "".join(
                f
                for cond, f in (
                    (it.is_wishlist, "★"),
                    (it.attention, it.attention),
                    (it.pickup, it.pickup),
                    (it.goal_remaining, f"缺{it.goal_remaining}"),
                    (it.need_quest, "任"),
                    (it.need_hideout, "藏"),
                )
                if cond
            )
            flag_s = f"[{flags}] " if flags else ""
            prefix = ">" if it.is_weapon_base_estimate else ""
            src_s = it.source_label
            qty_s = f" ×{it.stack_count}" if it.stack_count > 1 else ""
            slot_s = f" ({format_price_zh(it.per_slot_price)}/格)" if it.slots > 1 and it.per_slot_price > 0 else ""
            item_row = QListWidgetItem(
                f"{flag_s}{it.name}{qty_s}  —  {prefix}{format_price_zh(it.price) or '待核'} [{src_s}]{slot_s}"
            )
            item_row.setForeground(
                QColor(self._cfg.display.colors.wishlist if it.is_wishlist else _tier_hex(it.tier, self._cfg))
            )
            self._hist_items_list.addItem(item_row)

    def _copy_selected_history(self) -> None:
        row = self._history_list.currentRow()
        if not (0 <= row < len(self._visible_history)):
            return
        text = format_scan_history_clipboard(self._visible_history[row])
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
            self._copy_hist_btn.setText("✓ 已复制清单")
            self._reset_copy_hist_timer.start()

    def apply_config(self, cfg: AppConfig) -> None:
        if self._cfg.display.goals != cfg.display.goals:
            self._last_goal_change = None
        self._cfg = cfg
        self._title_label.setText(self._build_title_text())
        self._apply_opacity(cfg.assistant.opacity)
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(int(round(cfg.assistant.opacity * 100)))
        self._opacity_slider.blockSignals(False)
        self._apply_capture_exclusion()
        if self.isVisible():
            self._run_search()
            self._on_build_plan_changed(self._current_build_idx)

    def refresh_data(self, note: str = "") -> None:
        """基础库变化时原位刷新，保留选中物品和搜索条件。"""
        self._source_status = note
        if self.isVisible():
            self._run_search()
            self._on_build_plan_changed(self._current_build_idx)

    def toggle_visible(self, *, tab_index: int | None = None) -> None:
        if self.isVisible() and (tab_index is None or self._tabs.currentIndex() == tab_index):
            self.hide()
            return
        if tab_index is not None:
            self._tabs.setCurrentIndex(tab_index)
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
        clamped = max(0.30, min(1.0, float(opacity)))
        self.setWindowOpacity(clamped)

    @staticmethod
    def _set_affinity(hwnd: int, enabled: bool) -> bool:
        from ctypes import wintypes

        apply = ctypes.windll.user32.SetWindowDisplayAffinity
        apply.argtypes = [wintypes.HWND, wintypes.DWORD]
        apply.restype = wintypes.BOOL
        return bool(apply(hwnd, 0x00000011 if enabled else 0))

    def _apply_capture_exclusion(self) -> None:
        enabled = self._cfg.assistant.exclude_from_capture
        state = "当前系统不支持" if enabled else "已关闭"
        if sys.platform == "win32":
            try:
                hwnd = int(self.winId())
                if not hwnd:
                    state = "窗口未就绪"
                elif not self._set_affinity(hwnd, enabled):
                    state = "请求失败，请检查系统支持"
                elif enabled:
                    state = "已向系统请求"
            except Exception:
                state = "调用失败"
        self._footer_hint.setText(f"Esc 隐藏   ·   市价按挂单笔数计算，不能证明成交   ·   截图排除 {state}")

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

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._render_supply(self._current_item)

    def hideEvent(self, event) -> None:
        self._history_timer.stop()
        self._save_ui_state()
        super().hideEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_F and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._tabs.setCurrentIndex(0)
            self._search_input.setFocus()
            self._search_input.selectAll()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            event.accept()
            return
        super().keyPressEvent(event)
