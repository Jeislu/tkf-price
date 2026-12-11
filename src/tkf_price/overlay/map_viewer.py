"""快捷键悬浮中文地图查阅器（默认 F4 呼出/隐藏，支持滚轮定点缩放、拖拽平移与目录记忆）。

内置读取仓库 `maps/` 目录下的 44 张高清中文地图（来源：takefu.cn），
并在 Win10 2004+ 启用 `WDA_EXCLUDEFROMCAPTURE` 防止开启地图时误干扰 `F2` 截屏识别。
"""

from __future__ import annotations

import ctypes
import json
import logging
import sys
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizeGrip,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from tkf_price.config import MapConfig

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})

# 标准塔科夫地图常用排序（用户自定义新增目录自动附于其后）
CANONICAL_MAP_ORDER: tuple[str, ...] = (
    "中心区",
    "工厂",
    "海关",
    "森林",
    "海岸线",
    "立交桥",
    "储备站",
    "灯塔",
    "实验室",
    "塔科夫街区",
    "任务指南",
)

# 紧凑分类按钮简称映射（保留清晰语义且不拉宽顶栏）
_SHORT_TAB_LABELS: dict[str, str] = {
    "塔科夫街区": "街区",
    "任务指南": "任务线",
}


@dataclass(slots=True)
class MapEntry:
    """单张本地高清地图条目。"""

    title: str
    path: Path
    category: str


@dataclass
class MapCategory:
    """按地图分组的目录节点。"""

    name: str
    entries: list[MapEntry] = field(default_factory=list)


def _compact_entry_title(category: str, path: Path) -> str:
    stem = path.stem.strip()
    for sep in ("-", "_", " ", "·"):
        prefix = f"{category}{sep}"
        if stem.startswith(prefix) and len(stem) > len(prefix):
            return stem[len(prefix) :].strip()
    return stem


def discover_map_catalog(maps_root: Path) -> list[MapCategory]:
    """扫描地图目录，按塔科夫标准顺序返回分类与所有图片条目。"""
    if not maps_root or not maps_root.exists() or not maps_root.is_dir():
        return []

    by_cat: dict[str, list[MapEntry]] = {}
    root_entries: list[MapEntry] = []

    for child in sorted(maps_root.iterdir(), key=lambda p: p.name):
        if child.is_dir() and not child.name.startswith("."):
            imgs = [
                p
                for p in sorted(child.iterdir(), key=lambda x: x.name)
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if imgs:
                cat_name = child.name.strip()
                by_cat[cat_name] = [
                    MapEntry(
                        title=_compact_entry_title(cat_name, p),
                        path=p,
                        category=cat_name,
                    )
                    for p in imgs
                ]
        elif child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
            root_entries.append(MapEntry(title=child.stem, path=child, category="其他地图"))

    ordered_names: list[str] = [c for c in CANONICAL_MAP_ORDER if c in by_cat]
    extra_names = sorted(c for c in by_cat if c not in CANONICAL_MAP_ORDER)
    ordered_names.extend(extra_names)

    categories = [MapCategory(name=name, entries=by_cat[name]) for name in ordered_names]
    if root_entries:
        categories.append(MapCategory(name="其他地图", entries=root_entries))
    return categories


class _MapCanvas(QWidget):
    """支持鼠标滚轮定点缩放、左键拖拽平移、双击还原的高清地图画布。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 260)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._pixmap: QPixmap | None = None
        self._pixmap_cache: OrderedDict[str, QPixmap] = OrderedDict()
        self._cache_limit = 3
        self._scale = 1.0
        self._fit_scale = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._dragging = False
        self._drag_start = QPointF(0.0, 0.0)
        self._drag_origin = QPointF(0.0, 0.0)
        self._empty_message = "未找到本地地图文件，请点击右上角「目录」选择 maps 文件夹。"
        self._current_title = ""

    def set_empty_message(self, message: str) -> None:
        self._pixmap = None
        self._current_title = ""
        self._empty_message = message
        self.update()

    def load_image(self, path: Path, title: str = "") -> bool:
        key = str(path.resolve()) if path.exists() else str(path)
        pix = self._pixmap_cache.get(key)
        if pix is not None:
            self._pixmap_cache.move_to_end(key)
        else:
            loaded = QPixmap(str(path))
            if loaded.isNull():
                self.set_empty_message(f"无法加载地图图片：\n{path}")
                return False
            self._pixmap_cache[key] = loaded
            while len(self._pixmap_cache) > self._cache_limit:
                self._pixmap_cache.popitem(last=False)
            pix = loaded

        self._pixmap = pix
        self._current_title = title or path.stem
        self.fit_to_view()
        return True

    def fit_to_view(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            self.update()
            return
        cw = max(1.0, float(self.width()) - 16.0)
        ch = max(1.0, float(self.height()) - 16.0)
        pw = max(1.0, float(self._pixmap.width()))
        ph = max(1.0, float(self._pixmap.height()))
        self._fit_scale = min(cw / pw, ch / ph)
        self._scale = self._fit_scale
        self._offset = QPointF(
            (self.width() - pw * self._scale) * 0.5,
            (self.height() - ph * self._scale) * 0.5,
        )
        self.update()

    def zoom_to_actual_size(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        center = QPointF(self.width() * 0.5, self.height() * 0.5)
        self._zoom_around(center, 1.0 / max(1e-4, self._scale))

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        pt = anchor if anchor is not None else QPointF(self.width() * 0.5, self.height() * 0.5)
        self._zoom_around(pt, factor)

    def _zoom_around(self, anchor: QPointF, factor: float) -> None:
        old_scale = self._scale
        min_s = min(0.15, self._fit_scale * 0.75)
        new_scale = max(min_s, min(6.0, old_scale * factor))
        if abs(new_scale - old_scale) < 1e-5:
            return
        img_pt = (anchor - self._offset) / max(1e-5, old_scale)
        self._scale = new_scale
        self._offset = anchor - img_pt * new_scale
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._pixmap is not None and abs(self._scale - self._fit_scale) <= 0.03:
            self.fit_to_view()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        self._zoom_around(event.position(), factor)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_start = event.position()
            self._drag_origin = QPointF(self._offset)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        elif event.button() == Qt.MouseButton.MiddleButton:
            self.fit_to_view()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            diff = event.position() - self._drag_start
            self._offset = self._drag_origin + diff
            self.update()
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._pixmap is None:
            return
        if self._scale <= self._fit_scale * 1.15:
            target = max(self._fit_scale * 2.0, 0.85)
            self._zoom_around(event.position(), target / max(1e-4, self._scale))
        else:
            self.fit_to_view()
        event.accept()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor("#0B0E14"))

        font_family = "Microsoft YaHei UI" if sys.platform == "win32" else "PingFang SC"

        if self._pixmap is None or self._pixmap.isNull():
            font = QFont(font_family, 11)
            painter.setFont(font)
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(
                self.rect().adjusted(32, 32, -32, -32),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._empty_message,
            )
            painter.end()
            return

        target_rect = QRectF(
            self._offset.x(),
            self._offset.y(),
            self._pixmap.width() * self._scale,
            self._pixmap.height() * self._scale,
        )
        painter.drawPixmap(target_rect, self._pixmap, QRectF(self._pixmap.rect()))

        # 左下角缩放倍率 + 右下角图源与操作提示条
        hint_font = QFont(font_family)
        hint_font.setPixelSize(11)
        painter.setFont(hint_font)

        zoom_pct = f"{int(round(self._scale * 100))}%"
        z_rect = QRectF(10, self.height() - 28, 56, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 20, 28, 210))
        painter.drawRoundedRect(z_rect, 4, 4)
        painter.setPen(QColor("#FDE68A"))
        painter.drawText(z_rect, Qt.AlignmentFlag.AlignCenter, zoom_pct)

        credit = "图源: takefu.cn · 滚轮缩放 / 拖拽平移 / 双击放大还原 / ←→切换版本 / Esc隐藏"
        fm = painter.fontMetrics()
        cw = fm.horizontalAdvance(credit) + 16
        c_rect = QRectF(max(74.0, self.width() - cw - 24.0), self.height() - 28, cw, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 20, 28, 195))
        painter.drawRoundedRect(c_rect, 4, 4)
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(c_rect, Qt.AlignmentFlag.AlignCenter, credit)
        painter.end()


_MAP_WINDOW_QSS = """
QWidget#MapViewerRoot {
    background-color: #11151C;
    border: 1px solid #334155;
    border-radius: 6px;
}
QWidget#MapTitleBar {
    background-color: #161B24;
    border-bottom: 1px solid #263040;
}
QWidget#MapTabBar {
    background-color: #131820;
    border-bottom: 1px solid #242D3B;
}
QLabel {
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "PingFang SC", sans-serif;
    font-size: 12px;
}
QLabel#MapBrandTitle {
    color: #FDE68A;
    font-weight: bold;
    font-size: 13px;
}
QComboBox {
    background-color: #0F172A;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 3px 8px;
    min-height: 22px;
    font-size: 12px;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #0F172A;
    color: #F1F5F9;
    selection-background-color: #B45309;
    selection-color: #FFFFFF;
    border: 1px solid #475569;
}
QPushButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 3px 9px;
    font-size: 12px;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #64748B;
}
QPushButton#MapCloseBtn {
    background-color: #7F1D1D;
    border-color: #991B1B;
    color: #FEE2E2;
    font-weight: bold;
    padding: 3px 10px;
}
QPushButton#MapCloseBtn:hover {
    background-color: #B91C1C;
}
QPushButton[mapTab="true"] {
    background-color: #18202C;
    color: #CBD5E1;
    border: 1px solid #283447;
    border-radius: 4px;
    padding: 3px 8px;
    font-size: 11px;
}
QPushButton[mapTab="true"]:hover {
    background-color: #263244;
    color: #F8FAFC;
}
QPushButton[mapTab="true"]:checked {
    background-color: #92400E;
    color: #FEF08A;
    border: 1px solid #F59E0B;
    font-weight: bold;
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


class MapViewerWindow(QWidget):
    """独立可交互的置顶高清中文地图查阅悬浮窗。"""

    def __init__(
        self,
        map_cfg: MapConfig,
        state_file: Path | None = None,
        on_maps_dir_changed: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self._cfg = map_cfg
        self._state_file = state_file
        self._on_maps_dir_changed = on_maps_dir_changed
        self._categories: list[MapCategory] = []
        self._cat_buttons: dict[str, QPushButton] = {}
        self._current_category: str = ""
        self._last_entry_by_cat: dict[str, str] = {}
        self._last_map_path: str = ""
        self._drag_pos: QPoint | None = None
        self._win32_affinity_hwnd: int = 0
        self._loading_ui = False

        self.setObjectName("MapViewerRoot")
        self.setWindowTitle("逃离塔科夫中文地图查阅")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setStyleSheet(_MAP_WINDOW_QSS)
        self.resize(1120, 740)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(1, 1, 1, 1)
        root_layout.setSpacing(0)

        # Row 1: 可拖拽标题栏 + 版本下拉 + 适应/1:1 + 透明度 + 目录 + 关闭
        self._title_bar = QWidget(self)
        self._title_bar.setObjectName("MapTitleBar")
        title_layout = QHBoxLayout(self._title_bar)
        title_layout.setContentsMargins(10, 6, 8, 6)
        title_layout.setSpacing(8)

        self._title_label = QLabel(self._format_title(), self._title_bar)
        self._title_label.setObjectName("MapBrandTitle")
        title_layout.addWidget(self._title_label)

        self._variant_combo = QComboBox(self._title_bar)
        self._variant_combo.setMinimumWidth(240)
        self._variant_combo.setMaximumWidth(460)
        self._variant_combo.currentIndexChanged.connect(self._on_variant_selected)
        title_layout.addWidget(self._variant_combo, 1)

        fit_btn = QPushButton("适应", self._title_bar)
        fit_btn.setToolTip("重置缩放以完整显示地图 (R)")
        fit_btn.clicked.connect(lambda: self._canvas.fit_to_view())
        title_layout.addWidget(fit_btn)

        actual_btn = QPushButton("1:1", self._title_bar)
        actual_btn.setToolTip("按原图 100% 像素查看")
        actual_btn.clicked.connect(lambda: self._canvas.zoom_to_actual_size())
        title_layout.addWidget(actual_btn)

        op_label = QLabel("透明", self._title_bar)
        title_layout.addWidget(op_label)

        self._opacity_slider = QSlider(Qt.Orientation.Horizontal, self._title_bar)
        self._opacity_slider.setRange(30, 100)
        self._opacity_slider.setFixedWidth(78)
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)
        title_layout.addWidget(self._opacity_slider)

        dir_btn = QPushButton("目录", self._title_bar)
        dir_btn.setToolTip("选择本地中文地图文件夹 (maps)")
        dir_btn.clicked.connect(self._choose_maps_dir)
        title_layout.addWidget(dir_btn)

        close_btn = QPushButton("×", self._title_bar)
        close_btn.setObjectName("MapCloseBtn")
        close_btn.setToolTip("隐藏地图窗口 (Esc 或快捷键)")
        close_btn.clicked.connect(self.hide)
        title_layout.addWidget(close_btn)
        root_layout.addWidget(self._title_bar)

        # Row 2: 快捷地图分类标签栏
        self._tab_bar = QWidget(self)
        self._tab_bar.setObjectName("MapTabBar")
        self._tab_layout = QHBoxLayout(self._tab_bar)
        self._tab_layout.setContentsMargins(8, 5, 8, 5)
        self._tab_layout.setSpacing(5)
        root_layout.addWidget(self._tab_bar)

        # Row 3: 高清地图画布 + 右下角缩放手柄
        self._canvas = _MapCanvas(self)
        root_layout.addWidget(self._canvas, 1)

        bottom_grip_bar = QHBoxLayout()
        bottom_grip_bar.setContentsMargins(0, 0, 2, 2)
        bottom_grip_bar.addStretch(1)
        self._size_grip = QSizeGrip(self)
        self._size_grip.setFixedSize(16, 16)
        bottom_grip_bar.addWidget(self._size_grip)
        root_layout.addLayout(bottom_grip_bar)

        self._load_ui_state()
        init_op = int(round(max(0.30, min(1.0, float(map_cfg.opacity))) * 100))
        self._opacity_slider.setValue(init_op)
        self.setWindowOpacity(init_op / 100.0)
        self.reload_catalog()

    def _format_title(self) -> str:
        hk = (self._cfg.hotkey or "").strip().upper()
        return f"中文地图 ({hk})" if hk else "中文地图"

    def _apply_win32_capture_exclusion(self) -> None:
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes

            hwnd = int(self.winId())
            if hwnd == 0 or hwnd == self._win32_affinity_hwnd:
                return
            user32 = ctypes.windll.user32
            user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
            user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
            affinity = 0x00000011 if self._cfg.exclude_from_capture else 0x00000000
            user32.SetWindowDisplayAffinity(hwnd, affinity)
            self._win32_affinity_hwnd = hwnd
        except Exception as exc:
            logger.debug("设置地图窗口防截屏属性失败: %s", exc)

    def apply_config(self, map_cfg: MapConfig) -> None:
        old_dir = self._cfg.resolved_maps_dir()
        old_excl = self._cfg.exclude_from_capture
        self._cfg = map_cfg
        self._title_label.setText(self._format_title())
        op_pct = int(round(max(0.30, min(1.0, float(map_cfg.opacity))) * 100))
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(op_pct)
        self._opacity_slider.blockSignals(False)
        self.setWindowOpacity(op_pct / 100.0)
        if map_cfg.exclude_from_capture != old_excl:
            self._win32_affinity_hwnd = 0
            if self.isVisible():
                self._apply_win32_capture_exclusion()
        if map_cfg.resolved_maps_dir() != old_dir:
            self.reload_catalog()

    def reload_catalog(self) -> int:
        maps_root = self._cfg.resolved_maps_dir()
        self._categories = discover_map_catalog(maps_root)

        # 清空旧分类按钮
        while self._tab_layout.count():
            item = self._tab_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._cat_buttons.clear()

        if not self._categories:
            self._variant_combo.clear()
            self._canvas.set_empty_message(
                f"当前目录未发现地图图片：\n{maps_root}\n\n"
                "可点击右上角「目录」选择已下载的 maps 文件夹，\n"
                "或将项目仓库的 maps/ 目录复制到程序同级目录即可使用（图源：takefu.cn）。"
            )
            self._tab_layout.addStretch(1)
            return 0

        for cat in self._categories:
            label = _SHORT_TAB_LABELS.get(cat.name, cat.name)
            btn = QPushButton(label, self._tab_bar)
            btn.setCheckable(True)
            btn.setProperty("mapTab", True)
            btn.setToolTip(f"{cat.name}（共 {len(cat.entries)} 张）")
            btn.clicked.connect(lambda _checked=False, name=cat.name: self.select_category(name))
            self._tab_layout.addWidget(btn)
            self._cat_buttons[cat.name] = btn
        self._tab_layout.addStretch(1)

        # 优先恢复上次查阅的地图；否则默认打开第一张（优先海关或中心区）
        restored = False
        if self._last_map_path:
            target_p = Path(self._last_map_path)
            for cat in self._categories:
                for idx, entry in enumerate(cat.entries):
                    if entry.path == target_p or entry.path.name == target_p.name:
                        self.select_category(cat.name, entry_index=idx)
                        restored = True
                        break
                if restored:
                    break
        if not restored:
            default_cat = "海关" if "海关" in self._cat_buttons else self._categories[0].name
            self.select_category(default_cat)

        return sum(len(c.entries) for c in self._categories)

    def select_category(self, category_name: str, entry_index: int | None = None) -> None:
        cat = next((c for c in self._categories if c.name == category_name), None)
        if cat is None or not cat.entries:
            return
        self._current_category = cat.name
        for name, btn in self._cat_buttons.items():
            btn.setChecked(name == cat.name)

        self._loading_ui = True
        self._variant_combo.clear()
        for entry in cat.entries:
            self._variant_combo.addItem(entry.title, str(entry.path))

        chosen_idx = 0
        if entry_index is not None and 0 <= entry_index < len(cat.entries):
            chosen_idx = entry_index
        else:
            prev_path = self._last_entry_by_cat.get(cat.name, "")
            if prev_path:
                for idx, entry in enumerate(cat.entries):
                    if str(entry.path) == prev_path or entry.path.name == Path(prev_path).name:
                        chosen_idx = idx
                        break

        self._variant_combo.setCurrentIndex(chosen_idx)
        self._loading_ui = False
        self._display_entry(cat.entries[chosen_idx])

    def _on_variant_selected(self, idx: int) -> None:
        if self._loading_ui or idx < 0:
            return
        cat = next((c for c in self._categories if c.name == self._current_category), None)
        if cat is None or idx >= len(cat.entries):
            return
        self._display_entry(cat.entries[idx])

    def _display_entry(self, entry: MapEntry) -> None:
        if self._canvas.load_image(entry.path, title=entry.title):
            self._last_map_path = str(entry.path)
            self._last_entry_by_cat[entry.category] = str(entry.path)
            self._save_ui_state()

    def _on_opacity_changed(self, value: int) -> None:
        self.setWindowOpacity(max(0.30, min(1.0, value / 100.0)))
        self._save_ui_state()

    def _choose_maps_dir(self) -> None:
        start_dir = str(self._cfg.resolved_maps_dir())
        chosen = QFileDialog.getExistingDirectory(self, "选择中文地图目录 (maps)", start_dir)
        if not chosen:
            return
        self._cfg.maps_dir = chosen
        self.reload_catalog()
        if self._on_maps_dir_changed is not None:
            self._on_maps_dir_changed(chosen)

    def toggle_visible(self) -> bool:
        """切换地图窗显示/隐藏状态，返回切换后的可见性。"""
        if self.isVisible():
            self.hide()
            return False
        self._ensure_on_screen()
        self.show()
        self._apply_win32_capture_exclusion()
        self.raise_()
        self.activateWindow()
        return True

    def _ensure_on_screen(self) -> None:
        scr = QGuiApplication.primaryScreen()
        if scr is None:
            return
        avail = scr.availableGeometry()
        w = min(self.width(), max(640, int(avail.width() * 0.90)))
        h = min(self.height(), max(460, int(avail.height() * 0.90)))
        x = self.x()
        y = self.y()
        if x < avail.left() - w + 80 or x > avail.right() - 80:
            x = avail.left() + (avail.width() - w) // 2
        if y < avail.top() - 20 or y > avail.bottom() - 80:
            y = avail.top() + (avail.height() - h) // 2
        self.setGeometry(x, y, w, h)

    def _load_ui_state(self) -> None:
        if self._state_file is None or not self._state_file.exists():
            return
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            self._last_map_path = str(raw.get("last_map_path") or "")
            by_cat = raw.get("last_entry_by_cat")
            if isinstance(by_cat, dict):
                self._last_entry_by_cat = {str(k): str(v) for k, v in by_cat.items()}
            geo = raw.get("geometry")
            if isinstance(geo, list) and len(geo) == 4:
                gx, gy, gw, gh = [int(v) for v in geo]
                if gw >= 480 and gh >= 320:
                    self.setGeometry(gx, gy, gw, gh)
            saved_op = raw.get("opacity")
            if isinstance(saved_op, (int, float)) and 0.30 <= float(saved_op) <= 1.0:
                self._cfg.opacity = float(saved_op)
        except Exception:
            pass

    def _save_ui_state(self) -> None:
        if self._state_file is None:
            return
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "last_map_path": self._last_map_path,
                "last_entry_by_cat": self._last_entry_by_cat,
                "geometry": [self.x(), self.y(), self.width(), self.height()],
                "opacity": round(self._opacity_slider.value() / 100.0, 2),
            }
            self._state_file.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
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
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.hide()
            event.accept()
            return
        if key == Qt.Key.Key_R:
            self._canvas.fit_to_view()
            event.accept()
            return
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._canvas.zoom_by(1.2)
            event.accept()
            return
        if key == Qt.Key.Key_Minus:
            self._canvas.zoom_by(1.0 / 1.2)
            event.accept()
            return
        if key == Qt.Key.Key_Left and self._variant_combo.count() > 1:
            nxt = (self._variant_combo.currentIndex() - 1) % self._variant_combo.count()
            self._variant_combo.setCurrentIndex(nxt)
            event.accept()
            return
        if key == Qt.Key.Key_Right and self._variant_combo.count() > 1:
            nxt = (self._variant_combo.currentIndex() + 1) % self._variant_combo.count()
            self._variant_combo.setCurrentIndex(nxt)
            event.accept()
            return
        super().keyPressEvent(event)
