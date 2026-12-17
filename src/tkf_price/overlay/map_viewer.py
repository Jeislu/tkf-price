"""局内地图。根据游戏文本日志切图和管理小地图，从官方截图文件名读取位置。

新战局前台按地图快捷键开启小地图，再按展开大图。定时截图只在新战局和游戏前台启用。
2D 图使用地图坐标投影，本地图片保留两点及四点校准。
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QGuiApplication,
    QIcon,
    QImage,
    QImageReader,
    QKeyEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QWheelEvent,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from tkf_price.config import MapConfig, normalize_screenshot_hotkey
from tkf_price.overlay.eft_log_watcher import EftLogMapWatcher
from tkf_price.overlay.in_raid_map import (
    MARKER_STYLES,
    MapCalibration,
    MapHomographyCalibration,
    ScreenshotCoord,
    TacticalMarker,
    get_extract_guide,
    parse_tarkov_screenshot_coords,
)
from tkf_price.overlay.tactical_maps import (
    TACTICAL_MAPS,
    TacticalMapBundle,
    TacticalMapSpec,
    TacticalPoi,
    ensure_tactical_map_bundle,
    get_tactical_map_by_category,
    load_cached_tactical_pois,
    load_or_fetch_tactical_pois,
)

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

# 官方点位图层样式（标签名、主色、字徽、默认显示；全选用雅黑/GBK 原生符号确保零方框）
POI_LAYER_STYLES: dict[str, tuple[str, str, str, bool]] = {
    "pmc_extract": ("PMC 撤离", "#53DEAC", "●", True),
    "scav_extract": ("Scav 撤离", "#68BDFF", "●", True),
    "switch": ("拉闸开关", "#F59E0B", "◆", True),
    "btr": ("BTR 站点", "#FB923C", "■", True),
    "boss": ("BOSS 区", "#FF7886", "★", True),
    "valuable": ("高价值物资", "#FFE071", "◆", True),
    "key_door": ("钥匙门", "#C5A0FF", "●", True),
    "transit": ("地图转场", "#A855F7", "▲", False),
    "hazard": ("雷区/狙击", "#EF4444", "!", True),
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


@dataclass(slots=True)
class _ProjectedPoi:
    poi: TacticalPoi
    u: float
    v: float
    floor_hint: str = ""


def _compact_entry_title(category: str, path: Path) -> str:
    stem = path.stem.strip()
    for sep in ("-", "_", " ", "·"):
        prefix = f"{category}{sep}"
        if stem.startswith(prefix) and len(stem) > len(prefix):
            return stem[len(prefix) :].strip()
    return stem


def discover_map_catalog(maps_root: Path) -> list[MapCategory]:
    """扫描本地地图目录，按塔科夫标准顺序返回分类与所有图片条目。"""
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


def _compass_label(yaw_deg: float) -> str:
    dirs = ("北 N", "东北 NE", "东 E", "东南 SE", "南 S", "西南 SW", "西 W", "西北 NW")
    idx = int(((yaw_deg % 360.0) + 22.5) // 45.0) % 8
    return dirs[idx]


class _MapCanvas(QWidget):
    """高颜值交互战术地图画布（支持高清瓦片/SVG、官方中文 POI 悬停卡、60°雷达视野锥、最近撤离测距与旋转指北针）。"""

    inspected = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        on_right_click_uv: Callable[[float, float], None] | None = None,
        on_calibration_click_uv: Callable[[float, float], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(260, 200)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._on_right_click_uv = on_right_click_uv
        self._on_calibration_click_uv = on_calibration_click_uv

        self._pixmap: QPixmap | None = None
        self._pixmap_cache: OrderedDict[str, QPixmap] = OrderedDict()
        self._cache_limit = 5
        self._scale = 1.0
        self._fit_scale = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._dragging = False
        self._drag_start = QPointF(0.0, 0.0)
        self._drag_origin = QPointF(0.0, 0.0)
        self._empty_message = "正在准备高清战术地图..."
        self._loading_message: str = ""
        self._current_title = ""
        self._source_credit = "tarkov.dev 开源 2D 战术底图"

        # 局内战术叠加层状态
        self._markers: list[TacticalMarker] = []
        self._pois: list[_ProjectedPoi] = []
        self._visible_poi_kinds: set[str] = {k for k, v in POI_LAYER_STYLES.items() if v[3]}
        self._hovered_poi: _ProjectedPoi | None = None
        self._poi_pins: list[tuple[QPointF, list[_ProjectedPoi]]] = []
        self._player_pos_uv: tuple[float, float] | None = None
        self._player_world_xz: tuple[float, float] | None = None
        self._player_heading_deg: float = 0.0
        self._position_stale = False
        self._player_trail_uv: list[tuple[float, float]] = []
        self._nearest_extract: tuple[_ProjectedPoi, float] | None = None
        self._north_arrow_deg: float | None = None  # 2D 战术模式显示精确旋转指北针
        self._calibration_mode: bool = False
        self._calibration_points_uv: list[tuple[float, float]] = []
        self._banner_text: str = ""
        self._hud_compact: bool = False
        self._hud_zoom = 2.5
        self._world_width_m = 0.0
        self._notice_timer = QTimer(self, singleShot=True, interval=3600)
        self._notice_timer.timeout.connect(self._dismiss_notice)

    def _dismiss_notice(self) -> None:
        if not self._calibration_mode:
            self.set_banner_text("")

    def set_empty_message(self, message: str) -> None:
        self._pixmap = None
        self._current_title = ""
        self._empty_message = message
        self.update()

    def set_loading_message(self, message: str) -> None:
        self._loading_message = message
        self.update()

    def set_source_credit(self, credit: str) -> None:
        self._source_credit = credit
        self.update()

    def set_north_arrow_deg(self, deg: float | None) -> None:
        self._north_arrow_deg = deg
        self.update()

    def set_markers(self, markers: list[TacticalMarker]) -> None:
        self._markers = list(markers)
        self.update()

    def set_tactical_pois(
        self,
        pois: list[_ProjectedPoi],
        *,
        nearest_extract: tuple[_ProjectedPoi, float] | None = None,
    ) -> None:
        self._pois = list(pois)
        self._poi_pins.clear()
        self._nearest_extract = nearest_extract
        self._hovered_poi = None
        self.update()

    def set_visible_poi_kinds(self, kinds: set[str]) -> None:
        self._visible_poi_kinds = set(kinds)
        self._poi_pins.clear()
        self._hovered_poi = None
        self.update()

    def set_player_state(
        self,
        pos_uv: tuple[float, float] | None,
        heading_deg: float = 0.0,
        trail_uv: list[tuple[float, float]] | None = None,
        *,
        world_xz: tuple[float, float] | None = None,
        nearest_extract: tuple[_ProjectedPoi, float] | None = None,
        center_on_player: bool = False,
    ) -> None:
        self._player_pos_uv = pos_uv
        self._player_heading_deg = float(heading_deg)
        if world_xz is not None or pos_uv is None:
            self._player_world_xz = world_xz
        self._nearest_extract = nearest_extract
        if trail_uv is not None:
            self._player_trail_uv = list(trail_uv)
        if center_on_player and pos_uv is not None and self._pixmap is not None:
            if self._hud_compact:
                self.fit_to_view()
            elif self._scale > self._fit_scale * 1.01:
                self.center_on_uv(*pos_uv)
            else:
                self.fit_to_view()
        else:
            self.update()

    def set_calibration_mode(
        self,
        enabled: bool,
        banner_text: str = "",
        points_uv: list[tuple[float, float]] | None = None,
    ) -> None:
        self._calibration_mode = bool(enabled)
        self._banner_text = banner_text
        if points_uv is not None:
            self._calibration_points_uv = list(points_uv)
        elif not enabled:
            self._calibration_points_uv = []
        self.setCursor(
            Qt.CursorShape.CrossCursor if self._calibration_mode else Qt.CursorShape.OpenHandCursor
        )
        self.update()

    def set_banner_text(self, text: str) -> None:
        self._banner_text = text
        if text and not self._calibration_mode:
            self._notice_timer.start()
        self.update()

    def set_hud_compact(self, compact: bool) -> None:
        self._hud_compact = bool(compact)
        self._hovered_poi = None
        self.update()

    def load_image(self, path: Path, title: str = "", *, preserve_view: bool = False) -> bool:
        """加载本地图片或 SVG 矢量地图（支持 512MB 上限与 >24MP 平滑等比降采样）。"""
        key = str(path.resolve()) if path.exists() else str(path)
        pix = self._pixmap_cache.get(key)
        if pix is not None:
            self._pixmap_cache.move_to_end(key)
        else:
            if path.suffix.lower() == ".svg":
                loaded = self._render_svg_to_pixmap(path)
            else:
                loaded = self._load_raster_to_pixmap(path)
            if loaded is None or loaded.isNull():
                self.set_empty_message(f"无法加载地图图片：\n{path}")
                return False
            self._pixmap_cache[key] = loaded
            while len(self._pixmap_cache) > self._cache_limit:
                self._pixmap_cache.popitem(last=False)
            pix = loaded

        old_same_size = (
            preserve_view
            and self._pixmap is not None
            and self._pixmap.width() == pix.width()
            and self._pixmap.height() == pix.height()
        )
        self._pixmap = pix
        self._current_title = title or path.stem
        self._loading_message = ""
        if old_same_size:
            self.update()
        else:
            self.fit_to_view()
        return True

    @staticmethod
    def _render_svg_to_pixmap(path: Path) -> QPixmap | None:
        try:
            ren = QSvgRenderer(str(path))
            if not ren.isValid():
                return None
            sz = ren.defaultSize()
            ow = sz.width() if sz.width() > 0 else 1600
            oh = sz.height() if sz.height() > 0 else 1600
            target_long = 2400.0
            ratio = target_long / float(max(ow, oh))
            tw = max(256, int(round(ow * ratio)))
            th = max(256, int(round(oh * ratio)))
            img = QImage(tw, th, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(QColor("#080C14"))
            p = QPainter(img)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            ren.render(p)
            p.end()
            return QPixmap.fromImage(img)
        except Exception as exc:
            logger.warning("渲染 SVG 战术地图失败 (%s): %s", path, exc)
            return None

    @staticmethod
    def _load_raster_to_pixmap(path: Path) -> QPixmap | None:
        try:
            if QImageReader.allocationLimit() < 512:
                QImageReader.setAllocationLimit(512)
        except Exception:
            pass
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        orig_sz = reader.size()
        if orig_sz.isValid() and orig_sz.width() > 0 and orig_sz.height() > 0:
            max_edge = 6144
            max_pixels = 24_000_000
            ow, oh = orig_sz.width(), orig_sz.height()
            if max(ow, oh) > max_edge or (ow * oh) > max_pixels:
                scale_edge = max_edge / float(max(ow, oh))
                scale_px = math.sqrt(max_pixels / float(ow * oh))
                ratio = min(scale_edge, scale_px)
                tw = max(1, int(round(ow * ratio)))
                th = max(1, int(round(oh * ratio)))
                reader.setScaledSize(orig_sz.scaled(tw, th, Qt.AspectRatioMode.KeepAspectRatio))
        img = reader.read()
        return QPixmap.fromImage(img) if not img.isNull() else None

    def image_aspect(self) -> float:
        if self._pixmap is None or self._pixmap.isNull() or self._pixmap.height() <= 0:
            return 1.0
        return float(self._pixmap.width()) / float(self._pixmap.height())

    def pixel_distance_uv(self, u1: float, v1: float, u2: float, v2: float) -> float | None:
        if self._pixmap is None or self._pixmap.isNull():
            return None
        p1 = self._uv_to_widget(u1, v1)
        p2 = self._uv_to_widget(u2, v2)
        return math.hypot(p1.x() - p2.x(), p1.y() - p2.y())

    def _widget_to_uv(self, pt: QPointF) -> tuple[float, float] | None:
        if self._pixmap is None or self._pixmap.isNull() or self._scale <= 1e-6:
            return None
        pw = float(self._pixmap.width())
        ph = float(self._pixmap.height())
        if pw <= 0 or ph <= 0:
            return None
        ix = (pt.x() - self._offset.x()) / self._scale
        iy = (pt.y() - self._offset.y()) / self._scale
        u = ix / pw
        v = iy / ph
        if -0.02 <= u <= 1.02 and -0.02 <= v <= 1.02:
            return max(0.0, min(1.0, u)), max(0.0, min(1.0, v))
        return None

    def _uv_to_widget(self, u: float, v: float) -> QPointF:
        assert self._pixmap is not None
        x = self._offset.x() + u * self._pixmap.width() * self._scale
        y = self._offset.y() + v * self._pixmap.height() * self._scale
        return QPointF(x, y)

    def center_on_uv(self, u: float, v: float) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        px = u * self._pixmap.width() * self._scale
        py = v * self._pixmap.height() * self._scale
        self._offset = QPointF(self.width() * 0.5 - px, self.height() * 0.5 - py)
        self.update()

    def fit_to_view(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            self.update()
            return
        pad = 6.0 if self._hud_compact else 18.0
        cw = max(1.0, float(self.width()) - pad)
        ch = max(1.0, float(self.height()) - pad)
        pw = max(1.0, float(self._pixmap.width()))
        ph = max(1.0, float(self._pixmap.height()))
        self._fit_scale = min(cw / pw, ch / ph)
        self._scale = self._fit_scale
        if self._hud_compact and self._player_pos_uv is not None:
            self._scale = self._fit_scale * self._hud_zoom
            self.center_on_uv(*self._player_pos_uv)
            return
        self._offset = QPointF(
            (self.width() - pw * self._scale) * 0.5,
            (self.height() - ph * self._scale) * 0.5,
        )
        self.update()

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        pt = anchor if anchor is not None else QPointF(self.width() * 0.5, self.height() * 0.5)
        self._zoom_around(pt, factor)

    def _zoom_around(self, anchor: QPointF, factor: float) -> None:
        old_scale = self._scale
        min_s = min(0.15, self._fit_scale * 0.72)
        new_scale = max(min_s, min(6.0, old_scale * factor))
        if abs(new_scale - old_scale) < 1e-5:
            return
        img_pt = (anchor - self._offset) / max(1e-5, old_scale)
        self._scale = new_scale
        self._offset = anchor - img_pt * new_scale
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._pixmap is None:
            return
        if self._hud_compact or abs(self._scale - self._fit_scale) < 1e-6:
            self.fit_to_view()
        elif event.oldSize().isValid():
            self._offset += QPointF(self.width() - event.oldSize().width(), self.height() - event.oldSize().height()) * 0.5

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        self.inspected.emit()
        self._zoom_around(event.position(), factor)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton and self._pixmap is not None:
            uv = self._widget_to_uv(event.position())
            if uv is not None and self._on_right_click_uv is not None:
                self._on_right_click_uv(uv[0], uv[1])
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton:
            if self._calibration_mode and self._pixmap is not None:
                uv = self._widget_to_uv(event.position())
                if uv is not None and self._on_calibration_click_uv is not None:
                    self._on_calibration_click_uv(uv[0], uv[1])
                    event.accept()
                    return
            self._dragging = True
            self._drag_start = event.position()
            self._drag_origin = QPointF(self._offset)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        elif event.button() == Qt.MouseButton.MiddleButton:
            self.inspected.emit()
            self.fit_to_view()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            diff = event.position() - self._drag_start
            self.inspected.emit()
            self._offset = self._drag_origin + diff
            self.update()
            event.accept()
            return
        # 悬停检测官方 POI 点位
        if self._pixmap is not None and self._pois and not self._hud_compact:
            pos = event.position()
            best: _ProjectedPoi | None = None
            best_d = 16.0
            for pt, group in self._poi_pins:
                d = math.hypot(pt.x() - pos.x(), pt.y() - pos.y())
                if d < best_d:
                    best_d = d
                    best = group[0]
            if best is not self._hovered_poi:
                self._hovered_poi = best
                self.update()

    def leaveEvent(self, event) -> None:
        self._hovered_poi = None
        self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(
                Qt.CursorShape.CrossCursor if self._calibration_mode else Qt.CursorShape.OpenHandCursor
            )
            event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._pixmap is None or self._calibration_mode:
            return
        self.inspected.emit()
        if self._scale <= self._fit_scale * 1.15:
            target = max(self._fit_scale * 2.2, 0.9)
            self._zoom_around(event.position(), target / max(1e-4, self._scale))
        else:
            self.fit_to_view()
        event.accept()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor("#0B1016"))
        # 底图比例与窗口不同时，留白处沿用细网格。
        painter.setPen(QPen(QColor("#141C24"), 1))
        for x in range(0, self.width(), 32):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), 32):
            painter.drawLine(0, y, self.width(), y)

        font_family = "Microsoft YaHei UI" if sys.platform == "win32" else "PingFang SC"

        if self._pixmap is None or self._pixmap.isNull():
            font = QFont(font_family, 11)
            painter.setFont(font)
            painter.setPen(QColor("#94A3B8"))
            msg = self._loading_message or self._empty_message
            painter.drawText(
                self.rect().adjusted(28, 28, -28, -28),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                msg,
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

        if self._hud_compact:
            for edge, direction in ((0, 1), (self.height(), -1)):
                shade = QLinearGradient(0, edge, 0, edge + 36 * direction)
                shade.setColorAt(0, QColor(7, 14, 21, 180))
                shade.setColorAt(1, QColor(7, 14, 21, 0))
                painter.fillRect(self.rect(), shade)
            if self._player_pos_uv:
                pp = self._uv_to_widget(*self._player_pos_uv)
                painter.setPen(QPen(QColor(223, 250, 255, 108), 1, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for radius in (45, 90):
                    painter.drawEllipse(pp, radius, radius)
                    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                        painter.drawLine(pp + QPointF(dx, dy) * (radius - 3), pp + QPointF(dx, dy) * (radius + 3))

        # 最近撤离点使用金色虚线，与蓝色足迹区分。
        if self._player_pos_uv is not None and self._nearest_extract is not None:
            near_poi, near_dist = self._nearest_extract
            p_pt = self._uv_to_widget(*self._player_pos_uv)
            e_pt = self._uv_to_widget(near_poi.u, near_poi.v)
            line_pen = QPen(QColor(255, 206, 107, 220), 2.0, Qt.PenStyle.DashLine)
            painter.setPen(line_pen)
            painter.drawLine(p_pt, e_pt)
            if self._hud_compact and not QRectF(self.rect()).adjusted(12, 12, -12, -12).contains(e_pt):
                # 玩家始终在 HUD 中心，将画面外的撤离点投到边缘。
                d = e_pt - p_pt
                t = min((self.width() / 2 - 16) / max(0.01, abs(d.x())),
                        (self.height() / 2 - 16) / max(0.01, abs(d.y())))
                tip = p_pt + d * t
                painter.save()
                painter.translate(tip)
                painter.rotate(math.degrees(math.atan2(d.y(), d.x())))
                painter.setBrush(QColor("#FFD475"))
                painter.setPen(QPen(QColor("#10171D"), 1.6))
                painter.drawPolygon(QPolygonF([QPointF(9, 0), QPointF(-6, -7), QPointF(-3, 0), QPointF(-6, 7)]))
                painter.restore()
            if not self._hud_compact and math.hypot(e_pt.x() - p_pt.x(), e_pt.y() - p_pt.y()) >= 36.0:
                mid = QPointF((p_pt.x() + e_pt.x()) * 0.5, (p_pt.y() + e_pt.y()) * 0.5)
                d_txt = f"{int(round(near_dist))}m"
                df = QFont(font_family)
                df.setPixelSize(10)
                df.setBold(True)
                painter.setFont(df)
                fm_d = painter.fontMetrics()
                dw = fm_d.horizontalAdvance(d_txt) + 12.0
                d_rect = QRectF(mid.x() - dw * 0.5, mid.y() - 9.0, dw, 18.0)
                painter.setPen(QPen(QColor("#E6B95D"), 1.1))
                painter.setBrush(QColor(8, 12, 20, 232))
                painter.drawRoundedRect(d_rect, 9.0, 9.0)
                painter.setPen(QColor("#FFDD92"))
                painter.drawText(d_rect, Qt.AlignmentFlag.AlignCenter, d_txt)

        # 3) 截图定位足迹轨迹（半透明天蓝连线 + 历史航点）+ 60° 视野扇形锥 + 雷达脉冲光环 + 朝向箭头
        if len(self._player_trail_uv) >= 2:
            painter.save()
            painter.setOpacity(0.3 if self._position_stale else 1.0)
            trail_pen = QPen(QColor(56, 189, 248, 185), 2.2, Qt.PenStyle.SolidLine)
            painter.setPen(trail_pen)
            pts = [self._uv_to_widget(u, v) for u, v in self._player_trail_uv]
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])
            painter.setPen(QPen(QColor("#080C14"), 1.2))
            painter.setBrush(QColor(56, 189, 248, 220))
            for pt_old in pts[:-1]:
                painter.drawEllipse(pt_old, 3.2, 3.2)
            painter.restore()

        if self._pois:
            self._paint_tactical_pois(painter, font_family)

        if self._player_pos_uv is not None:
            p_pt = self._uv_to_widget(*self._player_pos_uv)
            painter.save()
            painter.setOpacity(0.3 if self._position_stale else 1.0)
            self._paint_player_radar(painter, p_pt, self._player_heading_deg)
            painter.restore()

        # 4) 校准锚点预览（1/2/3/4 序号点）
        if self._calibration_mode and self._calibration_points_uv:
            cf = QFont(font_family)
            cf.setPixelSize(10)
            cf.setBold(True)
            painter.setFont(cf)
            for idx, (cu, cv) in enumerate(self._calibration_points_uv, 1):
                cpt = self._uv_to_widget(cu, cv)
                painter.setPen(QPen(QColor("#FEF08A"), 2.0))
                painter.setBrush(QColor(245, 158, 11, 210))
                painter.drawEllipse(cpt, 9.0, 9.0)
                painter.setPen(QColor("#0B0E14"))
                painter.drawText(QRectF(cpt.x() - 9, cpt.y() - 9, 18, 18), Qt.AlignmentFlag.AlignCenter, str(idx))

        # 5) 用户右键放置的自定义战术标点
        if self._markers:
            pin_font = QFont(font_family)
            pin_font.setPixelSize(10)
            pin_font.setBold(True)
            painter.setFont(pin_font)
            for mk in self._markers:
                m_pt = self._uv_to_widget(mk.u, mk.v)
                _title, hex_col, glyph = MARKER_STYLES.get(mk.kind, ("标记", "#FACC15", "●"))
                col = QColor(hex_col)
                painter.setPen(QPen(QColor("#080C14"), 2.0))
                painter.setBrush(col)
                painter.drawEllipse(m_pt, 7.5, 7.5)
                painter.setPen(QColor("#080C14"))
                painter.drawText(
                    QRectF(m_pt.x() - 7.5, m_pt.y() - 7.5, 15.0, 15.0),
                    Qt.AlignmentFlag.AlignCenter,
                    glyph,
                )
                if mk.label and not self._hud_compact:
                    fm_p = painter.fontMetrics()
                    lw = fm_p.horizontalAdvance(mk.label) + 10.0
                    l_rect = QRectF(m_pt.x() + 10, m_pt.y() - 9, lw, 18)
                    painter.setPen(QPen(col, 1.0))
                    painter.setBrush(QColor(8, 12, 20, 225))
                    painter.drawRoundedRect(l_rect, 4, 4)
                    painter.setPen(col)
                    painter.drawText(l_rect, Qt.AlignmentFlag.AlignCenter, mk.label)

        # 6) 鼠标悬停 POI 玻璃信息卡
        if self._hovered_poi is not None and not self._hud_compact:
            self._paint_poi_tooltip(painter, self._hovered_poi, font_family)

        # 7) 顶部悬浮胶囊状态横幅
        if self._banner_text and not self._hud_compact:
            b_font = QFont(font_family)
            b_font.setPixelSize(11)
            b_font.setBold(True)
            painter.setFont(b_font)
            fm_b = painter.fontMetrics()
            bw = min(self.width() - 28.0, fm_b.horizontalAdvance(self._banner_text) + 26.0)
            b_rect = QRectF((self.width() - bw) * 0.5, 10.0, bw, 26.0)
            accent = QColor("#F59E0B" if self._calibration_mode else "#22C55E")
            painter.setPen(QPen(accent, 1.2))
            painter.setBrush(QColor(13, 19, 33, 232))
            painter.drawRoundedRect(b_rect, 13.0, 13.0)
            painter.setPen(QColor("#FEF08A" if self._calibration_mode else "#DCFCE7"))
            painter.drawText(b_rect, Qt.AlignmentFlag.AlignCenter, self._banner_text)

        # 8) 异步下载加载胶囊提示
        if self._loading_message:
            lf = QFont(font_family)
            lf.setPixelSize(12)
            lf.setBold(True)
            painter.setFont(lf)
            fm_l = painter.fontMetrics()
            lw = min(self.width() - 40.0, fm_l.horizontalAdvance(self._loading_message) + 32.0)
            l_rect = QRectF((self.width() - lw) * 0.5, self.height() * 0.5 - 18.0, lw, 36.0)
            painter.setPen(QPen(QColor("#38BDF8"), 1.3))
            painter.setBrush(QColor(13, 19, 33, 240))
            painter.drawRoundedRect(l_rect, 10.0, 10.0)
            painter.setPen(QColor("#E0F2FE"))
            painter.drawText(l_rect, Qt.AlignmentFlag.AlignCenter, self._loading_message)

        if self._north_arrow_deg is not None:
            self._paint_compass_rose(painter, QPointF(self.width() - 34, 34), self._north_arrow_deg, font_family)
        if self._world_width_m > 0 and self._pixmap is not None:
            ppm = self._pixmap.width() * self._scale / self._world_width_m
            length = next((m for m in (1000, 500, 200, 100, 50, 20, 10, 5, 2, 1) if m * ppm <= 82), 1)
            font = QFont(font_family)
            font.setPixelSize(11)
            font.setBold(True)
            painter.setFont(font)
            y = self.height() - 15
            w = round(length * ppm)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(7, 16, 21, 200))
            painter.drawRoundedRect(QRectF(12, y - 22, max(w + 16, 54), 29), 5, 5)
            painter.setPen(QPen(QColor("#EDF8FF"), 1.5))
            painter.drawText(QPointF(20, y - 7), f"{length} m")
            painter.drawLine(20, y, 20 + w, y)
            for x in (20, 20 + w):
                painter.drawLine(x, y - 3, x, y)
        if not self._hud_compact:
            font = QFont(font_family)
            font.setPixelSize(11)
            painter.setFont(font)
            credit = f"{self._source_credit}   /   {self._scale / max(self._fit_scale, 1e-6):.1f}×"
            fm = painter.fontMetrics()
            credit = fm.elidedText(credit, Qt.TextElideMode.ElideRight, max(40, self.width() - 155))
            cw = fm.horizontalAdvance(credit) + 18
            rect = QRectF(self.width() - cw - 12, self.height() - 30, cw, 22)
            painter.setBrush(QColor(7, 16, 21, 210))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(rect, 5, 5)
            painter.setPen(QColor("#C0CFDB"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, credit)
        painter.end()

    def _paint_player_radar(self, painter: QPainter, center: QPointF, heading_deg: float) -> None:
        cone_r = 82.0 if not self._hud_compact else 72.0
        start_deg = 60.0 - heading_deg
        grad = QRadialGradient(center, cone_r)
        grad.setColorAt(0.0, QColor(71, 235, 255, 220))
        grad.setColorAt(0.75, QColor(71, 235, 255, 75))
        grad.setColorAt(1.0, QColor(71, 235, 255, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(grad))
        pie_rect = QRectF(center.x() - cone_r, center.y() - cone_r, cone_r * 2.0, cone_r * 2.0)
        painter.drawPie(pie_rect, int(round(start_deg * 16)), 60 * 16)
        painter.setPen(QPen(QColor("#8EF6FF"), 2))
        painter.setBrush(QColor(3, 35, 47, 235))
        painter.drawEllipse(center, 15, 15)

        # 高对比朝向箭头
        rad = math.radians(heading_deg)
        sin_a, cos_a = math.sin(rad), math.cos(rad)

        def _rot(lx: float, ly: float) -> QPointF:
            return QPointF(
                center.x() + lx * cos_a - ly * sin_a,
                center.y() + lx * sin_a + ly * cos_a,
            )

        arrow = QPolygonF([_rot(0, -11.5), _rot(7.2, 8.0), _rot(0, 3.8), _rot(-7.2, 8.0)])
        painter.setPen(QPen(QColor("#FFFFFF"), 1.8))
        painter.setBrush(QColor("#55E8FC"))
        painter.drawPolygon(arrow)

    def _paint_tactical_pois(self, painter: QPainter, font_family: str) -> None:
        pin_font = QFont(font_family)
        pin_font.setPixelSize(9)
        pin_font.setBold(True)
        lbl_font = QFont(font_family)
        lbl_font.setPixelSize(11 if self._hud_compact else 12)
        lbl_font.setBold(True)

        occupied_rects = [QRectF(self.width() - 68, 0, 68, 68),
                          QRectF(0, self.height() - 44, 115, 44)]
        if not self._hud_compact:
            occupied_rects.append(QRectF(self.width() - 290, self.height() - 36, 290, 36))
        # 将玩家自身雷达图标区设为标签禁入区，防止撤离点文字挡住玩家朝向箭头
        if self._player_pos_uv is not None:
            pp = self._uv_to_widget(*self._player_pos_uv)
            occupied_rects.append(QRectF(pp.x() - 28.0, pp.y() - 28.0, 56.0, 56.0))
        # 优先给最近撤离点和 PMC 标签留位置。
        order = {"pmc_extract": 9, "boss": 8, "scav_extract": 7, "switch": 6, "btr": 5,
                 "key_door": 4, "valuable": 3, "hazard": 2, "transit": 1}
        visible = [p for p in self._pois if p.poi.kind in self._visible_poi_kinds]
        near = self._nearest_extract[0].poi if self._nearest_extract else None
        visible.sort(key=lambda p: (p.poi is near, order.get(p.poi.kind, 0)), reverse=True)

        # 按屏幕距离合并，放大后自然展开。悬停命中与实际绘制共用同一组点位。
        self._poi_pins.clear()
        gap = 14 if self._hud_compact else 16
        for item in visible:
            pt = self._uv_to_widget(item.u, item.v)
            if not (-10 <= pt.x() <= self.width() + 10 and -10 <= pt.y() <= self.height() + 10):
                if item.poi.kind != "hazard":
                    continue
                center = QPointF(self.width() / 2, self.height() / 2)
                direction = pt - center
                t = min((self.width() / 2 - 16) / max(0.01, abs(direction.x())),
                        (self.height() / 2 - 16) / max(0.01, abs(direction.y())))
                pt = center + direction * t
            for center, group in self._poi_pins:
                if math.hypot(pt.x() - center.x(), pt.y() - center.y()) < gap:
                    group.append(item)
                    break
            else:
                self._poi_pins.append((pt, [item]))
                occupied_rects.append(QRectF(pt.x() - 9, pt.y() - 9, 18, 18))
        if not any(group[0] is self._hovered_poi for _, group in self._poi_pins):
            self._hovered_poi = None

        named: set[str] = set()
        show_all_labels = (self._scale >= self._fit_scale * 1.45) and (not self._hud_compact)
        for pt, group in self._poi_pins:
            item = group[0]
            painter.setOpacity(0.4 if item.floor_hint else 1.0)
            _lbl_k, hex_col, glyph, _def = POI_LAYER_STYLES.get(item.poi.kind, ("点位", "#94A3B8", "●", True))
            col = QColor("#FFD277" if item.poi is near else hex_col)
            is_hover = item is self._hovered_poi

            r = 8.5 if is_hover else (7.0 if not self._hud_compact else 6.0)
            self._paint_poi_badge(painter, pt, r, item.poi.kind, col, pin_font)
            if item.floor_hint:
                painter.setFont(pin_font)
                painter.setPen(QColor("#FFFFFF"))
                painter.drawText(QPointF(pt.x() + r + 2, pt.y() - r), item.floor_hint)
            if len(group) > 1:
                count_rect = QRectF(pt.x() + r - 2, pt.y() - r - 8, 17, 14)
                painter.setPen(QPen(QColor("#101923"), 1))
                painter.setBrush(QColor("#F4E9C8"))
                painter.drawRoundedRect(count_rect, 4, 4)
                painter.setPen(QColor("#101923"))
                painter.setFont(pin_font)
                painter.drawText(count_rect, Qt.AlignmentFlag.AlignCenter, str(len(group)))

            if item.poi.name in named:
                continue
            if self._hud_compact and (len(named) >= 3 or item.poi.kind not in ("pmc_extract", "scav_extract", "boss", "hazard")):
                continue
            if not show_all_labels and item.poi.kind not in ("pmc_extract", "scav_extract", "switch", "btr", "boss", "hazard"):
                continue
            painter.setFont(lbl_font)
            fm = painter.fontMetrics()
            label = item.poi.name
            if item.poi.kind in ("boss", "valuable"):
                label = "可能出现 · " + label
            if item.poi.kind == "hazard" and not QRectF(self.rect()).contains(self._uv_to_widget(item.u, item.v)):
                label = "危险方向 · " + label
            txt = fm.elidedText(label, Qt.TextElideMode.ElideRight, 100 if self._hud_compact else 146)
            tw, th = fm.horizontalAdvance(txt) + 14, 21
            x, y = pt.x(), pt.y()
            for tx, ty in ((x + 11, y - th / 2), (x - tw - 11, y - th / 2),
                           (x - tw / 2, y - th - 11), (x - tw / 2, y + 11)):
                cand = QRectF(tx, ty, tw, th)
                if not QRectF(self.rect()).adjusted(4, 4, -4, -4).contains(cand):
                    continue
                if any(cand.intersects(oc) for oc in occupied_rects):
                    continue
                named.add(item.poi.name)
                occupied_rects.append(cand.adjusted(-2, -3, 2, 3))
                painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 140), 1))
                painter.setBrush(QColor(8, 18, 24, 232))
                painter.drawRoundedRect(cand, 5, 5)
                painter.setPen(QColor("#FFFFFF") if is_hover else col.lighter(115))
                painter.drawText(cand, Qt.AlignmentFlag.AlignCenter, txt)
                break

        painter.setOpacity(1.0)

    @staticmethod
    def _paint_poi_badge(painter: QPainter, pt: QPointF, r: float, kind: str, color: QColor, font: QFont) -> None:
        """Shared map/legend symbols; shape carries meaning without color."""
        painter.setPen(QPen(QColor("#080C14"), 1.4))
        painter.setBrush(color)
        if kind == "hazard":
            painter.drawPolygon(QPolygonF([pt + QPointF(0, -r - 2), pt + QPointF(-r - 1, r), pt + QPointF(r + 1, r)]))
            painter.setPen(QColor("#080C14"))
            font = QFont(font)
            font.setPixelSize(max(10, int(r * 1.6)))
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(QRectF(pt.x() - r, pt.y() - r, r * 2, r * 2), Qt.AlignmentFlag.AlignCenter, "!")
            return
        if kind == "scav_extract":
            painter.drawRoundedRect(QRectF(pt.x() - r, pt.y() - r, 2 * r, 2 * r), 1, 1)
        else:
            painter.drawEllipse(pt, r, r)
        _MapCanvas._paint_poi_vector_glyph(painter, pt, r, kind, font)

    @staticmethod
    def _paint_poi_vector_glyph(
        painter: QPainter,
        pt: QPointF,
        r: float,
        kind: str,
        pin_font: QFont,
    ) -> None:
        """在圆点徽章内部用原生矢量图形绘制高清晰图标（零字库依赖，永不出现方框）。"""
        s = r * 0.56
        ink = QColor("#080C14")
        if kind in ("pmc_extract", "scav_extract"):
            # 极简逃生出口门框 + 向右箭头
            pen = QPen(ink, max(1.2, r * 0.21))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            # 左侧门框 '['
            path = QPainterPath()
            path.moveTo(pt.x() - s * 0.05, pt.y() - s * 0.78)
            path.lineTo(pt.x() - s * 0.72, pt.y() - s * 0.78)
            path.lineTo(pt.x() - s * 0.72, pt.y() + s * 0.78)
            path.lineTo(pt.x() - s * 0.05, pt.y() + s * 0.78)
            painter.drawPath(path)
            # 向右逃生箭头 '->'
            painter.drawLine(QPointF(pt.x() - s * 0.22, pt.y()), QPointF(pt.x() + s * 0.82, pt.y()))
            painter.drawLine(
                QPointF(pt.x() + s * 0.36, pt.y() - s * 0.45),
                QPointF(pt.x() + s * 0.82, pt.y()),
            )
            painter.drawLine(
                QPointF(pt.x() + s * 0.36, pt.y() + s * 0.45),
                QPointF(pt.x() + s * 0.82, pt.y()),
            )
        elif kind in ("boss", "valuable"):
            if kind == "boss":
                vertices = [(-1, -0.7), (-0.45, -0.05), (0, -1), (0.45, -0.05),
                            (1, -0.7), (0.72, 0.68), (-0.72, 0.68)]
            else:
                vertices = [(-1, -0.22), (-0.53, -0.84), (0.53, -0.84), (1, -0.22), (0, 1)]
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ink)
            painter.drawPolygon(QPolygonF([pt + QPointF(x * s, y * s) for x, y in vertices]))
        elif kind == "key_door":
            pen = QPen(ink, max(1.3, r * 0.22))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(pt + QPointF(s * 0.44, -s * 0.44), s * 0.5, s * 0.5)
            painter.drawLine(pt, pt + QPointF(-s * 0.86, s * 0.86))
            painter.drawLine(pt + QPointF(-s * 0.6, s * 0.6), pt + QPointF(-s * 0.25, s * 0.95))
        elif kind == "switch":
            # 几何闪电折线
            bolt = QPolygonF(
                [
                    QPointF(pt.x() + s * 0.12, pt.y() - s * 0.92),
                    QPointF(pt.x() - s * 0.55, pt.y() + s * 0.08),
                    QPointF(pt.x() + s * 0.02, pt.y() + s * 0.08),
                    QPointF(pt.x() - s * 0.16, pt.y() + s * 0.92),
                    QPointF(pt.x() + s * 0.56, pt.y() - s * 0.12),
                    QPointF(pt.x() - s * 0.02, pt.y() - s * 0.12),
                ]
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ink)
            painter.drawPolygon(bolt)
        elif kind == "btr":
            painter.setFont(pin_font)
            painter.setPen(ink)
            painter.drawText(QRectF(pt.x() - r, pt.y() - r, r * 2, r * 2), Qt.AlignmentFlag.AlignCenter, "B")
        elif kind == "transit":
            painter.setFont(pin_font)
            painter.setPen(ink)
            painter.drawText(QRectF(pt.x() - r, pt.y() - r, r * 2, r * 2), Qt.AlignmentFlag.AlignCenter, "T")
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ink)
            painter.drawEllipse(pt, s * 0.45, s * 0.45)

    def _paint_poi_tooltip(self, painter: QPainter, item: _ProjectedPoi, font_family: str) -> None:
        poi = item.poi
        kind_lbl, hex_col, _g, _d = POI_LAYER_STYLES.get(poi.kind, ("点位", "#E2E8F0", "●", True))
        col = QColor(hex_col)
        lines = [f"{poi.name}", f"类型：{kind_lbl}", "来源：tarkov.dev 静态候选数据"]
        if item.floor_hint:
            lines.append(f"其他楼层：{item.floor_hint}")
        if poi.kind in ("boss", "valuable"):
            lines.append("仅可能出现，不代表本局已刷新")
        if poi.kind == "hazard" and not QRectF(self.rect()).contains(self._uv_to_widget(item.u, item.v)):
            lines.append("边缘图标仅指方向，实际点位在画面外")
        if poi.kind in ("pmc_extract", "scav_extract"):
            lines.append("角色：" + ("PMC / Scav 共享" if poi.faction == "shared" else
                                     "PMC" if poi.kind == "pmc_extract" else "Scav"))
            lines.append("本局可用性与条件须在游戏内确认")
        if poi.detail:
            lines.append(f"说明：{poi.detail}")
        if self._player_world_xz is not None:
            dist = math.hypot(poi.x - self._player_world_xz[0], poi.z - self._player_world_xz[1])
            lines.append(f"距截图位置：直线约 {int(round(dist))} 米")

        group = next((points for _, points in self._poi_pins if points[0] is item), [])
        if len(group) > 1:
            nearby = dict.fromkeys(
                p.poi.detail if p.poi.kind in ("key_door", "valuable") else p.poi.name
                for p in group[1:]
            )
            lines.append(f"附近另有 {len(group) - 1} 个点位 · 放大查看")
            lines.extend(list(nearby)[:4])

        tf = QFont(font_family)
        tf.setPixelSize(11)
        tf.setBold(True)
        sf = QFont(font_family)
        sf.setPixelSize(10)
        painter.setFont(tf)
        limit = max(1, self.width() - 42)
        lines[0] = painter.fontMetrics().elidedText(lines[0], Qt.TextElideMode.ElideRight, limit)
        w0 = painter.fontMetrics().horizontalAdvance(lines[0])
        painter.setFont(sf)
        fm = painter.fontMetrics()
        lines[1:] = [fm.elidedText(line, Qt.TextElideMode.ElideRight, limit) for line in lines[1:]]
        w_rest = max((fm.horizontalAdvance(s) for s in lines[1:]), default=0)
        box_w = max(w0, w_rest) + 22.0
        box_h = 18.0 + len(lines) * 16.0
        pt = self._uv_to_widget(item.u, item.v)
        bx = min(self.width() - box_w - 10.0, max(10.0, pt.x() + 14.0))
        by = min(self.height() - box_h - 10.0, max(10.0, pt.y() - box_h * 0.5))
        rect = QRectF(bx, by, box_w, box_h)

        painter.setPen(QPen(col, 1.3))
        painter.setBrush(QColor(13, 19, 33, 242))
        painter.drawRoundedRect(rect, 7.0, 7.0)

        cur_y = by + 18.0
        painter.setFont(tf)
        painter.setPen(col)
        painter.drawText(QPointF(bx + 10.0, cur_y), lines[0])
        painter.setFont(sf)
        painter.setPen(QColor("#CBD5E1"))
        for sub in lines[1:]:
            cur_y += 16.0
            painter.drawText(QPointF(bx + 10.0, cur_y), sub)

    @staticmethod
    def _paint_compass_rose(painter: QPainter, center: QPointF, north_deg: float, font_family: str) -> None:
        r = 18.0
        painter.setPen(QPen(QColor(148, 163, 184, 90), 1.1))
        painter.setBrush(QColor(13, 19, 33, 215))
        painter.drawEllipse(center, r, r)

        rad = math.radians(north_deg)
        nx = center.x() + math.sin(rad) * (r - 5.0)
        ny = center.y() - math.cos(rad) * (r - 5.0)
        sx = center.x() - math.sin(rad) * (r - 6.0)
        sy = center.y() + math.cos(rad) * (r - 6.0)
        painter.setPen(QPen(QColor("#EF4444"), 2.0))
        painter.drawLine(center, QPointF(nx, ny))
        painter.setPen(QPen(QColor("#64748B"), 1.6))
        painter.drawLine(center, QPointF(sx, sy))

        cf = QFont(font_family)
        cf.setPixelSize(9)
        cf.setBold(True)
        painter.setFont(cf)
        painter.setPen(QColor("#FCA5A5"))
        lx = center.x() + math.sin(rad) * (r + 7.0)
        ly = center.y() - math.cos(rad) * (r + 7.0)
        painter.drawText(QRectF(lx - 8, ly - 8, 16, 16), Qt.AlignmentFlag.AlignCenter, "N")


_MAP_WINDOW_QSS = """
QWidget#MapViewerRoot { background: #0C1219; border: 1px solid #384854; }
QWidget#MapTitleBar, QWidget#MapHudBanner { background: #111D25; border-bottom: 1px solid #273843; }
QFrame#ControlDrawer { background: #101820; border-right: 1px solid #283741; }
QFrame#DrawerCard { background: #15212B; border: 1px solid #253540; border-radius: 9px; }
QLabel, QPushButton, QComboBox {
    font-family: "Microsoft YaHei UI", "PingFang SC", sans-serif;
    font-size: 12px; color: #D4E2E9;
}
QLabel#MapBrandTitle { color: #79EDD6; font-size: 15px; font-weight: bold; }
QLabel#SectionTitle { color: #AFBFCA; font-size: 12px; font-weight: bold; }
QComboBox, QPushButton {
    background: #1A2934; border: 1px solid #2A3C49; border-radius: 6px;
    padding: 5px 10px; font-weight: bold;
}
QComboBox { color: #F2F8FB; padding: 5px 8px; }
QComboBox:hover, QPushButton:hover { background: #233947; border-color: #517382; color: white; }
QComboBox QAbstractItemView {
    background-color: #15212B; color: #F1F5F9;
    selection-background-color: #195755; selection-color: #FFFFFF;
    border: 1px solid #475569; outline: none;
}
QPushButton:checked { background: #16433F; color: #88F4DC; border-color: #28786C; }
QPushButton[seg="true"] { border: none; background: #0C151C; color: #98ACBA; padding: 5px 13px; }
QPushButton[seg="true"]:checked { background: #26404A; color: #F0F8FA; }
QPushButton[floorPill="true"] { padding: 3px; font-size: 12px; }
QPushButton#HudMiniBtn { background: #76E4CC; border-color: #76E4CC; color: #082720; }
QPushButton#HudMiniBtn:hover { background: #A2F9E4; }
QPushButton#MapCloseBtn { background: transparent; border: none; color: #B4C2CF; font-size: 16px; padding: 0; }
QPushButton#MapCloseBtn:hover { background: #7F1D1D; color: #FEE2E2; }
QPushButton#FloatZoomBtn { padding: 3px 8px; font-size: 13px; }
QSlider::groove:horizontal { height: 4px; background: #2C414D; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #54C7B0; border-radius: 2px; }
QSlider::handle:horizontal { background: #92F1D9; width: 12px; margin: -4px 0; border-radius: 6px; }
QScrollArea { background: transparent; border: none; }
QScrollBar:vertical { background: #101820; width: 5px; border: none; }
QScrollBar::handle:vertical { background: #374957; min-height: 28px; border-radius: 2px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
"""


_SCREENSHOT_WAIT_SECONDS = 8


@dataclass
class _PositionTest:
    key: str
    directory: Path
    raid: int
    deadline: float
    before: set[str] = field(default_factory=set)


class MapViewerWindow(QWidget):
    """高颜值双模式局内中文战术地图窗（零校准 2D 卫星/矢量图 + 项目 3D/全物资图秒切 + 自动跟图）。"""

    _tactical_loaded = Signal(int, object, str)  # (req_id, TacticalMapBundle | None, err_msg)
    _tactical_progress = Signal(int, str)  # (req_id, progress_text)
    position_test_status = Signal(str, bool)  # 提示、是否仍在测试
    _pois_loaded = Signal(object, bool)  # 点位、缓存是否已刷新

    def __init__(
        self,
        map_cfg: MapConfig,
        state_file: Path | None = None,
        on_maps_dir_changed: Callable[[str], None] | None = None,
        cache_dir: Path | None = None,
        game_foreground: Callable[[], bool] | None = None,
        request_screenshot: Callable[[str], bool] | None = None,
        on_read_only_changed: Callable[[bool], None] | None = None,
    ) -> None:
        super().__init__()
        self._cfg = map_cfg
        self._state_file = state_file
        self._on_maps_dir_changed = on_maps_dir_changed
        self._on_read_only_changed = on_read_only_changed
        if cache_dir is not None:
            self._tactical_cache_dir = Path(cache_dir)
        elif state_file is not None:
            self._tactical_cache_dir = state_file.parent / "maps_cache" / "tactical"
        else:
            self._tactical_cache_dir = Path("data") / "maps_cache" / "tactical"

        self._categories: list[MapCategory] = []
        self._current_category: str = "海关"
        self._last_entry_by_cat: dict[str, str] = {}
        self._last_map_path: str = ""
        self._drag_pos: QPoint | None = None
        self._win32_affinity_hwnd: int = 0
        self._loading_ui = False

        # 双模式状态： "tactical" (官方零校准2D) | "local" (项目 3D/全物资图)
        self._view_mode: str = "tactical" if map_cfg.prefer_tactical_2d else "local"
        self._active_floor_key: str = "main"
        self._current_bundle: TacticalMapBundle | None = None
        self._tactical_req_seq: int = 0
        self._pois_by_map, self._pois_cache_fresh = load_cached_tactical_pois(self._tactical_cache_dir)
        self._pois_retry_after = 0.0
        self._visible_poi_kinds: set[str] = {k for k, v in POI_LAYER_STYLES.items() if v[3]}
        self._map_preferences: dict[str, dict] = {}
        self._raid_role = ""
        self._selected_exit = ""
        self._target_names: set[str] = set()
        self._focused_target_names: set[str] | None = None
        self._floor_buttons: dict[str, QPushButton] = {}
        self._layer_buttons: dict[str, QPushButton] = {}

        # 局内战术状态
        self._hud_locked: bool = False
        self._normal_geometry: QRect | None = None
        self._markers_by_map: dict[str, list[TacticalMarker]] = {}
        self._calibrations: dict[str, MapCalibration | MapHomographyCalibration] = {}
        self._active_marker_kind: str = "self"
        self._tracking_enabled: bool = False
        self._seen_screenshot_mtime: float = 0.0
        self._seen_screenshot_name: str = ""
        self._player_trail_uv: list[tuple[float, float]] = []
        self._last_coord: ScreenshotCoord | None = None
        # 校准状态机（兼容 2 点相似变换 + 3D 4 点透视单应性）
        self._cal_stage: int = 0
        self._cal_preview: MapCalibration | MapHomographyCalibration | None = None
        self._cal_target_points: int = 2
        self._cal_world_pts: list[tuple[float, float]] = []
        self._cal_uv_pts: list[tuple[float, float]] = []
        self._cal_pending_world: tuple[float, float] | None = None
        # 向后兼容属性（供单测与外部检查）
        self._cal_p1_world: tuple[float, float] | None = None
        self._cal_p1_uv: tuple[float, float] | None = None

        # 官方纯文本日志进局自动切图监听器
        self._raid_offset = 0
        self._log_watcher = EftLogMapWatcher(map_cfg.logs_dir)
        self._game_foreground = game_foreground
        self._request_screenshot = request_screenshot
        self._position_test: _PositionTest | None = None
        self._screenshot_settle_until = 0.0
        self._pending_shot_raid = 0
        self._auto_hud = False  # 当前战局的小地图显示/恢复意图，含快捷键手动开启
        self._paused = False
        self._observed_raid = 0
        self._last_fix_time: float | None = None
        self._next_shot = 0.0
        self._missed_shots = 0
        self._full_view: tuple[str, float, float, float] | None = None
        self._pending_floor = ""
        self._retry_floor_after = 0.0

        self.setObjectName("MapViewerRoot")
        self.setWindowTitle("逃离塔科夫战术地图")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setStyleSheet(_MAP_WINDOW_QSS)
        self.resize(1180, 760)

        self._tactical_loaded.connect(self._on_tactical_bundle_ready)
        self._tactical_progress.connect(self._on_tactical_progress)
        self._pois_loaded.connect(self._on_pois_loaded)

        self._build_ui()

        # 截图目录变更检查与战局状态轮询
        self._ss_dir_stamp: int | None = None
        self._ss_poll_timer = QTimer(self)
        self._ss_poll_timer.setInterval(650)
        self._ss_poll_timer.timeout.connect(self._poll_tarkov_screenshots)

        self._log_poll_timer = QTimer(self)
        self._log_poll_timer.setInterval(1000)
        self._log_poll_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._log_poll_timer.timeout.connect(self._poll_eft_logs)

        self._load_ui_state()
        self._restore_map_preferences()
        self.setWindowOpacity(max(0.30, min(1.0, float(self._cfg.opacity))))
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(int(round(max(0.30, min(1.0, float(self._cfg.opacity))) * 100)))
        self._opacity_slider.blockSignals(False)

        self.reload_catalog()

        self._status_timer = QTimer(self, interval=500)
        self._status_timer.timeout.connect(self._refresh_status)
        self._configure_automation()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(1, 1, 1, 1)
        root_layout.setSpacing(0)

        self._hud_banner = QWidget(self)
        self._hud_banner.setObjectName("MapHudBanner")
        hb = QHBoxLayout(self._hud_banner)
        hb.setContentsMargins(12, 7, 12, 7)
        self._hud_banner_lbl = QLabel()
        self._hud_banner_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._hud_banner_lbl.setStyleSheet("color: #F2FAFC; font-size: 14px; font-weight: bold;")
        self._hud_heading = QLabel()
        self._hud_heading.setStyleSheet("color: #8EEBFF; font-size: 13px; font-weight: bold;")
        hb.addWidget(self._hud_banner_lbl, 1)
        hb.addWidget(self._hud_heading)
        self._hud_banner.hide()
        root_layout.addWidget(self._hud_banner)

        # Row 1: 极简单行悬浮感顶栏（告别双排大灰按钮！）
        self._title_bar = QWidget(self)
        self._title_bar.setObjectName("MapTitleBar")
        self._title_bar.setFixedHeight(54)
        tb = QHBoxLayout(self._title_bar)
        tb.setContentsMargins(12, 0, 10, 0)
        tb.setSpacing(8)

        self._title_label = QLabel(self._format_title(), self._title_bar)
        self._title_label.setObjectName("MapBrandTitle")
        tb.addWidget(self._title_label)

        self._map_selector = QComboBox(self._title_bar)
        self._map_selector.setFixedHeight(28)
        self._map_selector.setMinimumWidth(114)
        self._map_selector.setMaximumWidth(190)
        self._map_selector.currentIndexChanged.connect(self._on_map_selector_changed)
        tb.addWidget(self._map_selector)

        # 分段模式切换胶囊：2D 战术图 (免校准)  |  3D / 物资图
        seg_box = QWidget(self._title_bar)
        seg_lay = QHBoxLayout(seg_box)
        seg_lay.setContentsMargins(0, 0, 0, 0)
        seg_lay.setSpacing(1)
        self._mode_2d_btn = QPushButton("2D 战术", seg_box)
        self._mode_2d_btn.setProperty("seg", True)
        self._mode_2d_btn.setFixedHeight(28)
        self._mode_2d_btn.setCheckable(True)
        self._mode_2d_btn.setToolTip("tarkov.dev 高清卫星/矢量 2D 底图：零校准开箱自动定位 + 官方中文撤离点图层")
        self._mode_2d_btn.clicked.connect(lambda: self.set_view_mode("tactical"))
        seg_lay.addWidget(self._mode_2d_btn)

        self._mode_local_btn = QPushButton("3D 物资", seg_box)
        self._mode_local_btn.setProperty("seg", True)
        self._mode_local_btn.setFixedHeight(28)
        self._mode_local_btn.setCheckable(True)
        self._mode_local_btn.setToolTip("查看自己添加的本地图片，可在面板中更换目录")
        self._mode_local_btn.clicked.connect(lambda: self.set_view_mode("local"))
        seg_lay.addWidget(self._mode_local_btn)
        tb.addWidget(seg_box)

        self._auto_log_badge = QLabel("", self._title_bar)
        self._auto_log_badge.setFixedHeight(24)
        self._auto_log_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._auto_log_badge.setStyleSheet("color: #80E3CA; font-size: 12px;")
        self._auto_log_badge.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._auto_log_badge.setVisible(False)
        tb.addWidget(self._auto_log_badge, 1)
        tb.addStretch(0)

        self._drawer_btn = QPushButton("图层", self._title_bar)
        self._drawer_btn.setFixedHeight(28)
        self._drawer_btn.setCheckable(True)
        self._drawer_btn.setChecked(True)
        self._drawer_btn.setToolTip("展开/收起左侧楼层、点位图层与撤离速查抽屉")
        self._drawer_btn.toggled.connect(self._on_toggle_drawer)
        tb.addWidget(self._drawer_btn)

        self._track_btn = QPushButton("定位", self._title_bar)
        self._track_btn.setFixedHeight(28)
        self._track_btn.setCheckable(True)
        self._track_btn.setToolTip(
            "监听玩家截图文件名中的坐标。定时定位仅在只读模式关闭、新战局、小地图显示且游戏前台时发键。"
        )
        self._track_btn.toggled.connect(self._on_toggle_tracking)
        tb.addWidget(self._track_btn)

        self._hud_btn = QPushButton("小地图  M", self._title_bar)
        self._hud_btn.setObjectName("HudMiniBtn")
        self._hud_btn.setFixedHeight(28)
        self._hud_btn.setToolTip("缩至右上角半透明无边框雷达并锁定鼠标穿透（快捷键 M；再按 F4 解锁）")
        self._hud_btn.clicked.connect(lambda: self.set_hud_locked(True))
        tb.addWidget(self._hud_btn)

        close_btn = QPushButton("×", self._title_bar)
        close_btn.setObjectName("MapCloseBtn")
        close_btn.setFixedSize(28, 28)
        close_btn.setToolTip("隐藏地图窗口 (Esc 或 F4)")
        close_btn.clicked.connect(self.hide)
        tb.addWidget(close_btn)
        root_layout.addWidget(self._title_bar)

        # Row 2: 左侧可折叠精美暗黑玻璃抽屉 + 主地图画布（95% 视觉聚焦）
        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)

        self._drawer = self._build_control_drawer()
        body_row.addWidget(self._drawer)

        canvas_wrap = QWidget(self)
        cw_lay = QVBoxLayout(canvas_wrap)
        cw_lay.setContentsMargins(0, 0, 0, 0)
        cw_lay.setSpacing(0)

        self._canvas = _MapCanvas(
            canvas_wrap,
            on_right_click_uv=self._on_canvas_right_click,
            on_calibration_click_uv=self._on_calibration_canvas_click,
        )
        self._canvas.inspected.connect(lambda: self._follow_btn.setChecked(False))
        self._canvas.inspected.connect(self._remember_map_preferences)
        cw_lay.addWidget(self._canvas, 1)
        self._hud_footer = QWidget(canvas_wrap)
        self._hud_footer.setStyleSheet("background-color: #111D25;")
        foot = QHBoxLayout(self._hud_footer)
        foot.setContentsMargins(10, 4, 10, 4)
        foot.setSpacing(6)
        self._hud_exit = QLabel()
        self._hud_exit.setStyleSheet("color: #FFD277; font-size: 12px; font-weight: bold;")
        self._hud_exit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._hud_time = QLabel()
        self._hud_time.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        self._hud_time.setStyleSheet("color: #BFCDD7; font-size: 11px;")
        foot.addWidget(self._hud_exit, 1)
        foot.addWidget(self._hud_time)
        self._hud_footer.hide()
        cw_lay.addWidget(self._hud_footer)

        # 底部极细状态与缩放控制条（保留 QSizeGrip 自由拖放缩放）
        self._bottom_grip_widget = QWidget(canvas_wrap)
        self._bottom_grip_widget.setStyleSheet("QWidget#MapBottom { background: #111D25; border-top: 1px solid #263944; }")
        self._bottom_grip_widget.setObjectName("MapBottom")
        bg_lay = QHBoxLayout(self._bottom_grip_widget)
        bg_lay.setContentsMargins(14, 8, 6, 8)
        bg_lay.setSpacing(6)

        self._nearest_lbl = QLabel()
        self._nearest_lbl.setStyleSheet("color: #E2EDF4; font-size: 13px; font-weight: bold;")
        self._nearest_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bg_lay.addWidget(self._nearest_lbl, 1)
        self._age_label = QLabel()
        bg_lay.addWidget(self._age_label)
        self._follow_btn = QPushButton("跟随位置")
        self._follow_btn.setToolTip("回到最新定位，拖动地图暂停跟随")
        self._follow_btn.setCheckable(True)
        self._follow_btn.setChecked(True)
        self._follow_btn.toggled.connect(self._on_follow)
        bg_lay.addWidget(self._follow_btn)

        z_out_btn = QPushButton("−", self._bottom_grip_widget)
        z_out_btn.setObjectName("FloatZoomBtn")
        z_out_btn.setFixedWidth(26)
        z_out_btn.clicked.connect(lambda: self._canvas.zoom_by(1.0 / 1.25))
        bg_lay.addWidget(z_out_btn)

        z_in_btn = QPushButton("+", self._bottom_grip_widget)
        z_in_btn.setObjectName("FloatZoomBtn")
        z_in_btn.setFixedWidth(26)
        z_in_btn.clicked.connect(lambda: self._canvas.zoom_by(1.25))
        bg_lay.addWidget(z_in_btn)

        fit_btn = QPushButton("全图  R", self._bottom_grip_widget)
        fit_btn.setObjectName("FloatZoomBtn")
        fit_btn.clicked.connect(self._overview)
        bg_lay.addWidget(fit_btn)

        grip = QSizeGrip(self._bottom_grip_widget)
        grip.setFixedSize(16, 16)
        bg_lay.addWidget(grip)
        cw_lay.addWidget(self._bottom_grip_widget)

        body_row.addWidget(canvas_wrap, 1)
        root_layout.addLayout(body_row, 1)

    def _build_control_drawer(self) -> QFrame:
        drawer = QFrame(self)
        drawer.setObjectName("ControlDrawer")
        drawer.setFixedWidth(232)
        outer_lay = QVBoxLayout(drawer)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(0)

        scroll = QScrollArea(drawer)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("background: transparent;")

        inner = QWidget(scroll)
        inner.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        raid_card = QFrame(inner)
        raid_card.setObjectName("DrawerCard")
        raid_layout = QVBoxLayout(raid_card)
        self._read_only_btn = QPushButton("只读模式 · 不发送截图键", raid_card)
        self._read_only_btn.setCheckable(True)
        self._read_only_btn.setChecked(self._cfg.read_only)
        self._read_only_btn.setToolTip("开启后立即停止程序发键，仍监听日志和玩家截图；关闭恢复已配置的定时定位。")
        self._read_only_btn.toggled.connect(self._on_read_only_toggled)
        raid_layout.addWidget(self._read_only_btn)
        raid_layout.addWidget(QLabel("本局撤离 · 玩家手动确认"))
        self._raid_role_combo = QComboBox(raid_card)
        for title, role in (("选择本局角色", ""), ("PMC", "pmc"), ("Scav", "scav")):
            self._raid_role_combo.addItem(title, role)
        self._raid_role_combo.currentIndexChanged.connect(self._on_raid_role_changed)
        raid_layout.addWidget(self._raid_role_combo)
        self._raid_exit_combo = QComboBox(raid_card)
        self._raid_exit_combo.addItem("未确认出口 · 不绘制指引", "")
        self._raid_exit_combo.currentIndexChanged.connect(self._on_raid_exit_changed)
        raid_layout.addWidget(self._raid_exit_combo)
        self._raid_exit_hint = QLabel("静态候选不代表本局可用；请对照游戏出口列表。")
        self._raid_exit_hint.setWordWrap(True)
        self._raid_exit_hint.setStyleSheet("color: #D8C492; font-size: 12px;")
        raid_layout.addWidget(self._raid_exit_hint)
        lay.addWidget(raid_card)

        # 卡片 1：2D 战术图专属（楼层 + 官方点位图层）
        self._tactical_panel = QFrame(inner)
        self._tactical_panel.setObjectName("DrawerCard")
        tp_lay = QVBoxLayout(self._tactical_panel)
        tp_lay.setContentsMargins(10, 9, 10, 10)
        tp_lay.setSpacing(8)

        fl_row = QHBoxLayout()
        fl_hdr = QLabel("楼层", self._tactical_panel)
        fl_hdr.setObjectName("SectionTitle")
        fl_row.addWidget(fl_hdr, 1)
        self._floor_auto_btn = QPushButton("自动切层")
        self._floor_auto_btn.setCheckable(True)
        self._floor_auto_btn.setChecked(self._cfg.auto_floor)
        self._floor_auto_btn.clicked.connect(self._follow_floor)
        fl_row.addWidget(self._floor_auto_btn)
        tp_lay.addLayout(fl_row)

        self._floor_container = QWidget(self._tactical_panel)
        self._floor_grid = QGridLayout(self._floor_container)
        self._floor_grid.setContentsMargins(0, 0, 0, 0)
        self._floor_grid.setSpacing(5)
        tp_lay.addWidget(self._floor_container)

        lyr_hdr = QLabel("点位图层", self._tactical_panel)
        lyr_hdr.setObjectName("SectionTitle")
        tp_lay.addWidget(lyr_hdr)

        lyr_grid = QGridLayout()
        lyr_grid.setContentsMargins(0, 0, 0, 0)
        lyr_grid.setSpacing(5)
        for idx, (k, (title_zh, hex_col, _glyph, def_on)) in enumerate(POI_LAYER_STYLES.items()):
            btn = QPushButton(title_zh, self._tactical_panel)
            icon_pixmap = QPixmap(22, 22)
            icon_pixmap.fill(Qt.GlobalColor.transparent)
            icon_painter = QPainter(icon_pixmap)
            icon_painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            _MapCanvas._paint_poi_badge(icon_painter, QPointF(11, 11), 8, k, QColor(hex_col), QFont())
            icon_painter.end()
            btn.setIcon(QIcon(icon_pixmap))
            btn.setToolTip(f"{title_zh}：只改变可见图层，不改变本局角色与出口。")
            btn.setProperty("layerChip", True)
            btn.setFixedHeight(26)
            btn.setCheckable(True)
            btn.setChecked(def_on)
            btn.setStyleSheet(
                "QPushButton { background-color: #131E27; color: #8195A5; border: 1px solid #24343F; "
                "border-radius: 6px; padding: 2px 7px; font-size: 11px; font-weight: bold; text-align: left; } "
                f"QPushButton:checked {{ background-color: #1C2C37; color: {hex_col}; border: 1px solid #354957; }} "
                "QPushButton:hover { background-color: #1E2D45; }"
            )
            btn.toggled.connect(lambda checked, kind=k: self._on_poi_layer_toggled(kind, checked))
            self._layer_buttons[k] = btn
            lyr_grid.addWidget(btn, idx // 2, idx % 2)
        tp_lay.addLayout(lyr_grid)
        self._other_floors_btn = QPushButton("显示其他楼层 ↑ / ↓", self._tactical_panel)
        self._other_floors_btn.setCheckable(True)
        self._other_floors_btn.setToolTip("楼层按高度推定，仅筛选钥匙门、物资、BOSS 区和开关。出口与边界按地图显示。")
        self._other_floors_btn.toggled.connect(self._on_floor_filter_changed)
        tp_lay.addWidget(self._other_floors_btn)
        self._targets_only_btn = QPushButton("只看我的目标", self._tactical_panel)
        self._targets_only_btn.setCheckable(True)
        self._targets_only_btn.toggled.connect(self._on_target_filter_changed)
        tp_lay.addWidget(self._targets_only_btn)
        self._target_filter_hint = QLabel("仅筛选有来源的物资和钥匙门；不推断刷新。")
        self._target_filter_hint.setWordWrap(True)
        self._target_filter_hint.setStyleSheet("color: #C4CDD8; font-size: 12px;")
        tp_lay.addWidget(self._target_filter_hint)
        self._retry_tiles_btn = QPushButton("重试缺块", self._tactical_panel)
        self._retry_tiles_btn.clicked.connect(self._retry_tactical_tiles)
        tp_lay.addWidget(self._retry_tiles_btn)
        lay.addWidget(self._tactical_panel)

        # 卡片 2：项目本地 3D / 全物资图专属（版本选择 + 2点/4点校准 + 目录）
        self._local_panel = QFrame(inner)
        self._local_panel.setObjectName("DrawerCard")
        lp_lay = QVBoxLayout(self._local_panel)
        lp_lay.setContentsMargins(10, 9, 10, 10)
        lp_lay.setSpacing(7)

        ver_hdr = QLabel("本地图片", self._local_panel)
        ver_hdr.setObjectName("SectionTitle")
        lp_lay.addWidget(ver_hdr)
        source_link = QLabel('<a href="https://takefu.cn/html/sy/">在塔科夫百科查找地图</a>', self._local_panel)
        source_link.setOpenExternalLinks(True)
        lp_lay.addWidget(source_link)

        self._variant_combo = QComboBox(self._local_panel)
        self._variant_combo.currentIndexChanged.connect(self._on_variant_selected)
        lp_lay.addWidget(self._variant_combo)

        cal_row = QHBoxLayout()
        cal_row.setSpacing(6)
        self._cal_btn = QPushButton("2点校准", self._local_panel)
        self._cal_btn.setCheckable(True)
        self._cal_btn.setToolTip("2D 社区图两步校准（按两次游戏截图键并点击地图，永久保存）")
        self._cal_btn.toggled.connect(self._on_toggle_calibration)
        cal_row.addWidget(self._cal_btn, 1)

        self._cal4_btn = QPushButton("3D四点校准", self._local_panel)
        self._cal4_btn.setCheckable(True)
        self._cal4_btn.setToolTip("3D 斜视角地图四点透视单应性校准（按四次游戏截图键并点击地图）")
        self._cal4_btn.toggled.connect(self._on_toggle_calibration_4pt)
        cal_row.addWidget(self._cal4_btn, 1)
        lp_lay.addLayout(cal_row)
        self._cal_confirm_btn = QPushButton("保存校准预览", self._local_panel)
        self._cal_confirm_btn.clicked.connect(self._confirm_calibration)
        self._cal_confirm_btn.hide()
        lp_lay.addWidget(self._cal_confirm_btn)
        self._cal_cancel_btn = QPushButton("撤销预览 / 取消校准", self._local_panel)
        self._cal_cancel_btn.clicked.connect(self._cancel_calibration)
        lp_lay.addWidget(self._cal_cancel_btn)

        dir_btn = QPushButton("更换本地 maps 目录...", self._local_panel)
        dir_btn.clicked.connect(self._choose_maps_dir)
        lp_lay.addWidget(dir_btn)
        lay.addWidget(self._local_panel)

        # 卡片 3：自定义右键战术标点 + 透明度
        tool_card = QFrame(inner)
        tool_card.setObjectName("DrawerCard")
        tc_lay = QVBoxLayout(tool_card)
        tc_lay.setContentsMargins(10, 9, 10, 10)
        tc_lay.setSpacing(7)

        mk_hdr = QLabel("右键标记", tool_card)
        mk_hdr.setObjectName("SectionTitle")
        tc_lay.addWidget(mk_hdr)

        mk_row = QHBoxLayout()
        mk_row.setSpacing(6)
        self._marker_combo = QComboBox(tool_card)
        for m_key, (m_lbl, _m_col, m_glyph) in MARKER_STYLES.items():
            self._marker_combo.addItem(f"{m_glyph} {m_lbl}", m_key)
        self._marker_combo.currentIndexChanged.connect(self._on_marker_kind_changed)
        mk_row.addWidget(self._marker_combo, 1)

        clear_mk_btn = QPushButton("清空", tool_card)
        clear_mk_btn.setToolTip("清空当前地图的全部自定义标点与足迹轨迹")
        clear_mk_btn.clicked.connect(self.clear_current_markers)
        mk_row.addWidget(clear_mk_btn)
        tc_lay.addLayout(mk_row)

        op_row = QHBoxLayout()
        op_row.setSpacing(8)
        op_lbl = QLabel("透明度", tool_card)
        op_lbl.setObjectName("SectionTitle")
        op_row.addWidget(op_lbl)
        self._opacity_slider = QSlider(Qt.Orientation.Horizontal, tool_card)
        self._opacity_slider.setRange(30, 100)
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)
        op_row.addWidget(self._opacity_slider, 1)
        tc_lay.addLayout(op_row)
        lay.addWidget(tool_card)

        # 卡片 4：撤离点与地区提示要点（折叠按钮保持兼容 `_extract_btn` / `_extract_content`）
        ex_card = QFrame(inner)
        ex_card.setObjectName("DrawerCard")
        ex_lay = QVBoxLayout(ex_card)
        ex_lay.setContentsMargins(10, 9, 10, 10)
        ex_lay.setSpacing(6)

        self._extract_btn = QPushButton("撤离点与地区提示", ex_card)
        self._extract_btn.setCheckable(True)
        self._extract_btn.setChecked(False)
        self._extract_btn.toggled.connect(self._on_toggle_extract_sidebar)
        ex_lay.addWidget(self._extract_btn)

        self._extract_content = QLabel("", ex_card)
        self._extract_content.setWordWrap(True)
        self._extract_content.setTextFormat(Qt.TextFormat.RichText)
        self._extract_content.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._extract_content.setStyleSheet("color: #CBD5E1; font-size: 11px; line-height: 1.4;")
        self._extract_content.hide()
        ex_lay.addWidget(self._extract_content)
        lay.addWidget(ex_card)

        lay.addStretch(1)
        scroll.setWidget(inner)
        outer_lay.addWidget(scroll, 1)
        return drawer

    def _format_title(self) -> str:
        hk = (self._cfg.hotkey or "").strip().upper()
        return f"◈  战术地图  {hk}".rstrip()

    def _current_map_key(self) -> str:
        if self._view_mode == "tactical":
            spec = get_tactical_map_by_category(self._current_category)
            if spec is not None:
                return f"tactical:{spec.key}"
        return Path(self._last_map_path).name if self._last_map_path else ""

    @property
    def is_hud_locked(self) -> bool:
        return self._hud_locked

    @property
    def view_mode(self) -> str:
        return self._view_mode

    def _set_mode_ui_state(self, mode: str) -> None:
        if mode == "local":
            self._tactical_req_seq += 1
            self._pending_floor = ""
            self._current_bundle = None
            self._canvas.set_loading_message("")
            self._canvas._world_width_m = 0
        self._view_mode = "tactical" if mode == "tactical" else "local"
        self._mode_2d_btn.blockSignals(True)
        self._mode_local_btn.blockSignals(True)
        self._mode_2d_btn.setChecked(self._view_mode == "tactical")
        self._mode_local_btn.setChecked(self._view_mode == "local")
        self._mode_2d_btn.blockSignals(False)
        self._mode_local_btn.blockSignals(False)
        self._tactical_panel.setVisible(self._view_mode == "tactical")
        self._local_panel.setVisible(self._view_mode == "local")

    def set_view_mode(self, mode: str) -> None:
        """在「2D 官方零校准战术图」与「项目 3D / 全物资图」间一键切换。"""
        target = "tactical" if mode == "tactical" else "local"
        if target == "tactical" and get_tactical_map_by_category(self._current_category) is None:
            # 如当前在「任务指南」切 2D 战术图，自动跳到海关
            self._current_category = "海关"
            self._sync_map_selector_to_category("海关")
        if self._cal_stage > 0:
            self._cancel_calibration()
        self._set_mode_ui_state(target)
        if target == "tactical":
            self._restore_map_preferences()
            self._load_tactical_for_current_category(floor_key=self._active_floor_key)
        else:
            self._canvas.set_tactical_pois([])
            self._canvas.set_north_arrow_deg(None)
            self._canvas.set_source_credit("本地图片")
            self._display_local_category(self._current_category)
        self._save_ui_state()

    def _on_follow(self, enabled: bool) -> None:
        self._follow_btn.setText("跟随位置" if enabled else "已暂停跟随 · 恢复")
        if enabled and self._canvas._player_pos_uv:
            if self._canvas._scale <= self._canvas._fit_scale * 1.01:
                self._canvas.zoom_by(1.8)
            self._canvas.center_on_uv(*self._canvas._player_pos_uv)

    def _overview(self) -> None:
        self._follow_btn.setChecked(False)
        self._canvas.fit_to_view()

    def _position_hud(self) -> None:
        scr = self.screen() or QGuiApplication.primaryScreen()
        w = self._cfg.hud_size
        h = max(280, round(w * 0.88))
        self._canvas._hud_zoom = self._cfg.hud_zoom
        if scr:
            av = scr.availableGeometry().adjusted(16, 16, -16, -16)
            corner = self._cfg.hud_corner
            x = av.left() if corner.endswith("left") else av.right() - w + 1
            y = av.top() if corner.startswith("top") else av.bottom() - h + 1
            self.setGeometry(x, y, w, h)
        else:
            self.resize(w, h)
        self.setWindowOpacity(min(self._opacity_slider.value() / 100.0, 0.92))
        self._canvas.fit_to_view()

    def set_hud_locked(self, locked: bool) -> None:
        """大小地图使用独立视口。恢复大图时保留手动查看的位置和倍率。"""
        if locked == self._hud_locked:
            return
        c = self._canvas
        if locked:
            self._normal_geometry = QRect(self.geometry())
            if self._cal_stage > 0:
                self._cancel_calibration()
            if self.isVisible() and c._pixmap is not None:
                u = (c.width() / 2 - c._offset.x()) / (c._pixmap.width() * c._scale)
                v = (c.height() / 2 - c._offset.y()) / (c._pixmap.height() * c._scale)
                self._full_view = self._current_map_key(), c._scale / c._fit_scale, u, v
        # 从有焦点的大图切回小图时先让出键盘焦点，再无激活显示。
        reshow = locked and self.isVisible() and self.isActiveWindow()
        if reshow:
            self.hide()
        self._hud_locked = locked
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, locked)
        self._title_bar.setVisible(not locked)
        self._drawer.setVisible(not locked and self._drawer_btn.isChecked())
        self._bottom_grip_widget.setVisible(not locked)
        self._hud_banner.setVisible(locked)
        self._hud_footer.setVisible(locked)
        c.set_hud_compact(locked)
        self.layout().activate()
        if locked:
            self._position_hud()
        else:
            self._auto_hud = False
            if self._normal_geometry is not None:
                self.setGeometry(self._normal_geometry)
            self.setWindowOpacity(self._opacity_slider.value() / 100.0)
        if reshow:
            self.show()
            self._apply_win32_capture_exclusion()
        if locked and self._cfg.enabled and self._cfg.auto_switch_from_logs and self._log_watcher.live_raid:
            self._auto_hud = True
        self._set_click_through(locked)
        self._refresh_status()
        self._restore_view()
        QTimer.singleShot(0, self._restore_view)

    def _restore_view(self) -> None:
        c = self._canvas
        c.fit_to_view()
        if self._hud_locked:
            return
        if self._full_view and self._full_view[0] == self._current_map_key():
            _, zoom, u, v = self._full_view
            c.zoom_by(zoom)
            c.center_on_uv(u, v)
        if self._follow_btn.isChecked() and c._player_pos_uv and c._scale > c._fit_scale * 1.01:
            c.center_on_uv(*c._player_pos_uv)

    @property
    def _screenshot_key_label(self) -> str:
        return self._cfg.screenshot_hotkey or "游戏截图键"

    def _capture_timed_out(self) -> bool:
        # 第三次请求也要给游戏完整的落盘时间。
        return not self._cfg.read_only and self._missed_shots >= 3 and time.monotonic() >= self._next_shot

    def _refresh_status(self) -> None:
        coord = self._last_coord
        age = int(time.monotonic() - self._last_fix_time) if self._last_fix_time is not None else None
        floor = ""
        if self._view_mode == "tactical" and self._current_bundle:
            floor = next((f.label_zh for f in self._current_bundle.spec.floors
                          if f.key == self._current_bundle.floor_key), "")
        heading = ""
        if coord and self._canvas._player_pos_uv:
            heading = f"{_compass_label(coord.yaw_deg).split()[0]}  {round(coord.yaw_deg) % 360:03}°"
        stale = age is not None and age > max(30, self._cfg.auto_screenshot_interval * 2)
        self._canvas._position_stale = stale
        if stale:
            # 同一帧撤销画布、侧栏和两种底栏的距离，不让旧位置看起来仍可导航。
            self._canvas._nearest_extract = None
        near = self._canvas._nearest_extract
        role = {"pmc": "PMC", "scav": "Scav"}.get(self._raid_role, "未选角色")
        if not self._log_watcher.live_raid:
            role += " · 战局未确认"
        condition = ""
        if near:
            poi = near[0].poi
            condition = poi.detail or ("需拉闸 / 通电" if poi.needs_switch else "其他条件请对照游戏出口列表")
        exit_text = f"{role} · {near[0].poi.name} · 直线 {round(near[1])} m · {condition}" if near else ""
        self._raid_exit_hint.setText(f"已选 {exit_text}；本局可用性请在游戏确认。" if near else "静态候选不代表本局可用；先选角色和游戏列表中的出口。")
        age_text = "等待定位"
        if not self._tracking_enabled:
            age_text = "定位已关"
        elif self._capture_timed_out():
            age_text = "定时已暂停"
        elif age is not None and heading:
            age_text = "刚刚更新" if age <= 2 else f"{age} 秒前"
        elif self._view_mode == "local" and self._current_map_key() not in self._calibrations:
            age_text = "未校准"
        if stale:
            age_text = f"位置过期 · {age} 秒前"
        self._canvas.update()
        tint = "#FFC56F" if stale or self._capture_timed_out() else "#86E4CF"
        self._age_label.setText(age_text)
        self._age_label.setStyleSheet(f"color: {tint}; font-weight: bold; padding: 0 8px;")
        hk = (self._cfg.hotkey or "").strip().upper() or "托盘"
        self._hud_heading.setText(heading or "全图")
        floor_mode = "高度推定" if self._floor_auto_btn.isChecked() else "手动楼层"
        label = f"{self._current_category} / {floor} · {floor_mode}" if floor else self._current_category
        self._hud_banner_lbl.setText(self._hud_banner_lbl.fontMetrics().elidedText(
            label, Qt.TextElideMode.ElideRight, max(95, self.width() - 36 - self._hud_heading.sizeHint().width())))
        compact_age = f"过期 {age}秒" if stale else age_text
        mode = "只读 · " if self._cfg.read_only else ""
        self._hud_time.setStyleSheet(f"color: {tint}; font-size: 12px;")
        expand = hk if self.width() < 330 else f"{hk} 展开"
        self._hud_time.setText(f"{mode}{compact_age} · {expand}")
        exit_name = ""
        if stale:
            detail = f"按 {self._screenshot_key_label} 更新"
        elif self._capture_timed_out():
            detail = f"按 {self._screenshot_key_label} 重试"
        elif self._view_mode == "local" and self._current_map_key() not in self._calibrations:
            detail = "展开后切至 2D"
        elif not self._tracking_enabled:
            detail = "展开后开启定位"
        elif near:
            detail = f"直线 {round(near[1])} m"
            exit_name = near[0].poi.name
        elif not self._log_watcher.live_raid:
            detail = "战局未确认"
        elif not heading and (self._cfg.read_only or not self._cfg.auto_screenshot_interval):
            detail = f"按 {self._screenshot_key_label} 定位"
        elif not self._raid_role:
            detail = "选择本局角色"
        elif not self._selected_exit:
            detail = f"{role} · 选择出口"
        else:
            detail = "已选"
            exit_name = self._selected_exit
        # 字体回退和系统缩放会改变实际字宽。操作或距离放不下时分两行，只省略出口名。
        foot = self._hud_footer.layout()
        inner = self.contentsRect().marginsRemoved(self.layout().contentsMargins())
        line_width = inner.marginsRemoved(foot.contentsMargins()).width()
        inline_width = line_width - self._hud_time.sizeHint().width() - 6
        fm = self._hud_exit.fontMetrics()
        stacked = fm.horizontalAdvance(detail) > inline_width
        text = detail
        if exit_name:
            remaining = (line_width if stacked else inline_width) - fm.horizontalAdvance(detail)
            text += fm.elidedText(f" · {exit_name}", Qt.TextElideMode.ElideRight, remaining)
        self._hud_exit.setText(text)
        self._hud_exit.setToolTip(exit_text or (f"{detail} · {exit_name}" if exit_name else detail))
        direction = QHBoxLayout.Direction.TopToBottom if stacked else QHBoxLayout.Direction.LeftToRight
        if foot.direction() != direction:
            foot.setDirection(direction)
            foot.setSpacing(1 if stacked else 6)
            # 在同一帧为新行分配高度，避免两行短暂挤在上一帧的单行区域里。
            foot.activate()
            self._hud_footer.parentWidget().layout().activate()
        info = "    /    ".join(filter(None, (f"{floor} ({floor_mode})" if floor else "", heading, f"自选出口  {exit_text}" if near else f"{role} · 未确认本局出口")))
        if not heading:
            info = f"{role} · 未确认本局出口    /    拖动查看    /    滚轮缩放    /    右键标记    /    {self._screenshot_key_label} 定位"
        available = self._nearest_lbl.width()
        short = f"{heading}   /   {exit_text}" if heading and near else info
        fm = self._nearest_lbl.fontMetrics()
        text = info if fm.horizontalAdvance(info) <= available else short
        self._nearest_lbl.setText(fm.elidedText(text, Qt.TextElideMode.ElideRight, available)
                                  if self.isVisible() else info)
        self._nearest_lbl.setToolTip(info)

    def _set_click_through(self, enabled: bool) -> None:
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, enabled)
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes

            hwnd = int(self.winId())
            if hwnd == 0:
                return
            user32 = ctypes.windll.user32
            user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.GetWindowLongW.restype = ctypes.c_long
            user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
            user32.SetWindowLongW.restype = ctypes.c_long
            user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL

            gwl_exstyle = -20
            ws_ex_transparent = 0x00000020 | 0x08000000  # TRANSPARENT | NOACTIVATE
            ws_ex_layered = 0x00080000
            style = int(user32.GetWindowLongW(hwnd, gwl_exstyle))
            new_style = (style | ws_ex_layered | ws_ex_transparent) if enabled else (style & (~ws_ex_transparent))
            user32.SetWindowLongW(hwnd, gwl_exstyle, new_style)
            user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
        except Exception as exc:
            logger.debug("切换地图鼠标穿透属性失败: %s", exc)

    def _on_toggle_drawer(self, checked: bool) -> None:
        if not self._hud_locked:
            self._drawer.setVisible(bool(checked))

    def _on_read_only_toggled(self, enabled: bool) -> None:
        self._cfg.read_only = bool(enabled)
        self._missed_shots = 0
        self._next_shot = time.monotonic() + self._cfg.auto_screenshot_interval
        self._refresh_status()
        if self._on_read_only_changed is not None:
            self._on_read_only_changed(bool(enabled))

    @property
    def raid_session(self) -> dict:
        """返回独立快照；调用方不能修改地图的战局状态。"""
        watcher = self._log_watcher
        serial = self._raid_offset + watcher.raid_serial if watcher.raid_serial else 0
        return {"serial": serial, "in_raid": watcher.in_raid,
                "live": watcher.live_raid, "map_key": watcher.last_map.key if watcher.last_map else "",
                "role": self._raid_role}

    def set_target_filter(self, names: set[str] | None) -> None:
        updated = {str(name).strip().casefold() for name in names or set() if str(name).strip()}
        focused = self._focused_target_names
        if focused and focused <= self._target_names and not focused <= updated:
            # 当前目标达标或移除，恢复其余未完成目标。
            self._focused_target_names = None
        self._target_names = updated
        if names is None:
            self._focused_target_names = None
            self._targets_only_btn.setChecked(False)
        self._refresh_canvas_pois_for_bundle()

    def show_target_pois(self, names: set[str]) -> None:
        """从助手打开完整地图，仅显示所选目标的有来源候选点。"""
        if not self._cfg.enabled:
            return
        self._focused_target_names = {str(name).strip().casefold() for name in names if str(name).strip()}
        if self._hud_locked:
            self.set_hud_locked(False)
        self._auto_hud = False
        if self._view_mode != "tactical":
            self.set_view_mode("tactical")
        self._targets_only_btn.setChecked(True)
        self._drawer_btn.setChecked(True)
        self._drawer.show()
        self._refresh_canvas_pois_for_bundle()
        self._prepare_map()
        self._ensure_on_screen()
        self.show()
        self._apply_win32_capture_exclusion()
        self.raise_()
        self.activateWindow()

    def _on_target_filter_changed(self, checked: bool) -> None:
        if not checked:
            self._focused_target_names = None
        self._refresh_canvas_pois_for_bundle()
        self._remember_map_preferences()
        self._save_ui_state()

    def _on_floor_filter_changed(self, _checked: bool) -> None:
        self._refresh_canvas_pois_for_bundle()
        self._remember_map_preferences()
        self._save_ui_state()

    def _on_raid_role_changed(self, _index: int) -> None:
        self._raid_role = self._raid_role_combo.currentData() or ""
        self._selected_exit = ""
        self._refresh_raid_exits()
        self._reproject_last_coord_on_tactical()
        self._refresh_status()

    def _refresh_raid_exits(self) -> None:
        spec = get_tactical_map_by_category(self._current_category)
        self._raid_exit_combo.blockSignals(True)
        self._raid_exit_combo.clear()
        self._raid_exit_combo.addItem("未确认出口 · 不绘制指引", "")
        kind = {"pmc": "pmc_extract", "scav": "scav_extract"}.get(self._raid_role)
        for poi in self._pois_by_map.get(spec.key, []) if spec else []:
            if kind is not None and (poi.kind == kind or (
                    poi.faction == "shared" and poi.kind in ("pmc_extract", "scav_extract"))):
                self._raid_exit_combo.addItem(poi.name, poi.name)
        index = self._raid_exit_combo.findData(self._selected_exit)
        self._raid_exit_combo.setCurrentIndex(max(0, index))
        self._selected_exit = self._raid_exit_combo.currentData() or ""
        self._raid_exit_combo.blockSignals(False)

    def _on_raid_exit_changed(self, _index: int) -> None:
        self._selected_exit = self._raid_exit_combo.currentData() or ""
        self._reproject_last_coord_on_tactical()
        self._refresh_status()

    def _on_poi_layer_toggled(self, kind: str, checked: bool) -> None:
        if checked:
            self._visible_poi_kinds.add(kind)
        else:
            self._visible_poi_kinds.discard(kind)
        self._canvas.set_visible_poi_kinds(self._visible_poi_kinds)
        self._remember_map_preferences()
        self._save_ui_state()

    def _on_marker_kind_changed(self, _idx: int) -> None:
        self._active_marker_kind = str(self._marker_combo.currentData() or "self")

    def _on_canvas_right_click(self, u: float, v: float) -> None:
        key = self._current_map_key()
        if not key:
            return
        markers = self._markers_by_map.setdefault(key, [])
        hit_idx = -1
        best_dist = float("inf")
        for idx, mk in enumerate(markers):
            px_dist = self._canvas.pixel_distance_uv(mk.u, mk.v, u, v)
            if px_dist is not None:
                if px_dist <= 18.0 and px_dist < best_dist:
                    best_dist = px_dist
                    hit_idx = idx
            else:
                uv_dist = math.hypot(mk.u - u, mk.v - v)
                if uv_dist <= 0.028 and uv_dist < best_dist:
                    best_dist = uv_dist
                    hit_idx = idx
        if hit_idx >= 0:
            markers.pop(hit_idx)
            self._canvas.set_markers(markers)
            return
        title, _col, _glyph = MARKER_STYLES.get(self._active_marker_kind, ("标记", "#FACC15", "●"))
        markers.append(TacticalMarker(u=u, v=v, kind=self._active_marker_kind, label=title))
        self._canvas.set_markers(markers)

    def clear_current_markers(self) -> None:
        key = self._current_map_key()
        if key:
            self._markers_by_map[key] = []
        self._canvas.set_markers([])
        self._reset_position()

    def _on_toggle_extract_sidebar(self, checked: bool) -> None:
        self._extract_content.setVisible(bool(checked))
        if checked:
            self._refresh_extract_sidebar()

    def _refresh_extract_sidebar(self) -> None:
        guide = get_extract_guide(self._current_category)
        if guide is None:
            self._extract_content.setText(
                "<p style='color:#94A3B8;'>当前分类暂无撤离点清单（任务流程图或自定义目录）。</p>"
            )
            return
        parts = [f"<p style='color:#FDE68A;font-weight:bold;margin:0 0 4px 0;'>{guide.map_name}</p>"]
        if guide.pmc_always:
            items_html = "".join(f"<li>{e}</li>" for e in guide.pmc_always)
            parts.append(f"<p style='color:#4ADE80;font-weight:bold;margin:5px 0 2px 0;'>PMC 常驻</p><ul style='margin:0 0 4px 14px;padding:0;'>{items_html}</ul>")
        if guide.pmc_conditional:
            items_html = "".join(f"<li>{e}</li>" for e in guide.pmc_conditional)
            parts.append(f"<p style='color:#FBBF24;font-weight:bold;margin:5px 0 2px 0;'>PMC 条件 / 车撤 / 拉闸</p><ul style='margin:0 0 4px 14px;padding:0;'>{items_html}</ul>")
        if guide.scav_extracts:
            items_html = "".join(f"<li>{e}</li>" for e in guide.scav_extracts)
            parts.append(f"<p style='color:#38BDF8;font-weight:bold;margin:5px 0 2px 0;'>Scav 常用</p><ul style='margin:0 0 4px 14px;padding:0;'>{items_html}</ul>")
        if guide.tips:
            parts.append(f"<p style='color:#FCA5A5;margin:6px 0 0 0;'><b>要点：</b>{guide.tips}</p>")
        self._extract_content.setText("".join(parts))

    # ==================== 官方 2D 零校准战术图加载与 POI 渲染 ====================

    def _rebuild_floor_pills(self, spec: TacticalMapSpec) -> None:
        while self._floor_grid.count():
            it = self._floor_grid.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        self._floor_buttons.clear()
        self._floor_auto_btn.setEnabled(len(spec.floors) > 1)
        for idx, fl in enumerate(spec.floors):
            btn = QPushButton(fl.label_zh, self._floor_container)
            btn.setProperty("floorPill", True)
            btn.setFixedHeight(25)
            btn.setCheckable(True)
            btn.setChecked(fl.key == self._active_floor_key)
            btn.clicked.connect(lambda _c=False, fk=fl.key: self._select_floor(fk))
            self._floor_buttons[fl.key] = btn
            self._floor_grid.addWidget(btn, idx // 2, idx % 2)

    def _follow_floor(self) -> None:
        self._remember_map_preferences()
        if (not self._floor_auto_btn.isChecked() or self._last_coord is None
                or self._view_mode != "tactical" or self._current_bundle is None
                or time.monotonic() < self._retry_floor_after):
            return
        target = self._current_bundle.spec.detect_floor_key(self._last_coord.y)
        if target != self._active_floor_key:
            self._load_tactical_for_current_category(floor_key=target, preserve_view=True)

    def _select_floor(self, floor_key: str) -> None:
        self._floor_auto_btn.setChecked(False)
        self._active_floor_key = floor_key
        self._remember_map_preferences()
        if self._current_bundle is not None and floor_key == self._current_bundle.floor_key:
            for k, btn in self._floor_buttons.items():
                btn.setChecked(k == floor_key)
            return
        self._load_tactical_for_current_category(floor_key=floor_key, preserve_view=True)

    def _load_tactical_for_current_category(
        self,
        *,
        floor_key: str = "main",
        preserve_view: bool = False,
    ) -> None:
        spec = get_tactical_map_by_category(self._current_category)
        if spec is None:
            # 任务指南等无 2D 战术底图的分类自动切本地视图
            self._set_mode_ui_state("local")
            self._display_local_category(self._current_category)
            return

        if not any(f.key == floor_key for f in spec.floors):
            floor_key = "main"
        self._tactical_req_seq += 1  # 同步命中也必须使旧的异步请求失效
        self._pending_floor = ""
        if self._current_bundle is None or self._current_bundle.spec.key != spec.key:
            self._current_bundle = None
            self._canvas.set_empty_message("正在准备地图…")
            self._canvas.set_tactical_pois([])
            self._canvas.set_player_state(None, trail_uv=[])
            self._player_trail_uv.clear()
        self._active_floor_key = floor_key
        self._rebuild_floor_pills(spec)
        self._canvas.set_north_arrow_deg(spec.north_arrow_deg())
        self._canvas.set_source_credit(f"tarkov.dev  ·  {spec.display_name_zh}")
        self._canvas.set_markers(self._markers_by_map.get(f"tactical:{spec.key}", []))

        # 先检查本地磁盘是否已有缓存（命中则 <30ms 零延迟同步加载！）
        cached = self._try_load_cached_bundle_sync(spec, floor_key)
        if cached is not None:
            self._apply_tactical_bundle(cached, preserve_view=preserve_view)
            self._ensure_pois_async()
            if cached.complete:
                return
            self._canvas.set_banner_text("旧底图完整度未验证，正在补验；失败时保留原图")

        # 异步后台拉取瓦片/SVG（绝不阻塞 Qt 界面线程）
        self._pending_floor = floor_key
        req_id = self._tactical_req_seq
        self._canvas.set_loading_message(f"正在下载 {spec.category_zh} 高清 2D 战术底图（首次缓存后永久离线秒开）...")

        def _worker() -> None:
            try:
                bundle = ensure_tactical_map_bundle(
                    spec,
                    self._tactical_cache_dir,
                    floor_key=floor_key,
                    progress_cb=lambda txt: self._tactical_progress.emit(req_id, txt),
                )
                self._tactical_loaded.emit(req_id, bundle, "")
            except Exception as exc:
                self._tactical_loaded.emit(req_id, None, str(exc))

        threading.Thread(target=_worker, daemon=True).start()
        self._ensure_pois_async()

    def _try_load_cached_bundle_sync(self, spec: TacticalMapSpec, floor_key: str) -> TacticalMapBundle | None:
        if spec.is_tile_map:
            z = spec.stitch_zoom
            img_p = self._tactical_cache_dir / f"{spec.key}_{floor_key}_z{z}.png"
            meta_p = self._tactical_cache_dir / f"{spec.key}_{floor_key}_z{z}.meta.json"
            if img_p.exists() and meta_p.exists():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    crop_crs = tuple(float(v) for v in meta["crop_crs"])
                    if len(crop_crs) == 4:
                        return TacticalMapBundle(
                            spec=spec,
                            floor_key=floor_key,
                            image_path=img_p,
                            crop_crs=crop_crs,  # type: ignore[arg-type]
                            width=int(meta["width"]),
                            height=int(meta["height"]),
                            complete=meta.get("complete") is True,
                        )
                except Exception:
                    return None
        elif spec.svg_path:
            svg_p = self._tactical_cache_dir / f"{spec.key}.svg"
            if svg_p.exists():
                return TacticalMapBundle(
                    spec=spec,
                    floor_key="main",
                    image_path=svg_p,
                    crop_crs=spec.crs_bounds(),
                    width=0,
                    height=0,
                )
        return None

    def _retry_tactical_tiles(self) -> None:
        self._retry_floor_after = 0.0
        self._load_tactical_for_current_category(floor_key=self._active_floor_key, preserve_view=True)

    def _on_tactical_progress(self, req_id: int, text: str) -> None:
        if req_id == self._tactical_req_seq and self._view_mode == "tactical":
            self._canvas.set_loading_message(text)

    def _on_tactical_bundle_ready(self, req_id: int, bundle: object, err_msg: str) -> None:
        if req_id != self._tactical_req_seq or self._view_mode != "tactical":
            return
        self._pending_floor = ""
        if isinstance(bundle, TacticalMapBundle):
            self._apply_tactical_bundle(bundle, preserve_view=self._current_bundle is not None)
        elif self._current_bundle is not None:
            self._canvas.set_loading_message("")
            self._retry_floor_after = time.monotonic() + 60
            self._active_floor_key = self._current_bundle.floor_key
            self._rebuild_floor_pills(self._current_bundle.spec)
            self._canvas.set_banner_text(f"底图未更新，已保留原图；可点重试缺块。{err_msg[:55]}")
        else:
            self._canvas.set_loading_message("")
            logger.warning("加载战术地图失败：%s", err_msg[:160])
            self._set_mode_ui_state("local")
            self._display_local_category(self._current_category)
            self._canvas.set_banner_text("2D 底图暂不可用，已切换本地图")

    def _apply_tactical_bundle(self, bundle: TacticalMapBundle, *, preserve_view: bool = False) -> None:
        self._current_bundle = bundle
        self._canvas._world_width_m = (bundle.crop_crs[2] - bundle.crop_crs[0]) / abs(bundle.spec.transform[0])
        self._canvas.load_image(
            bundle.image_path,
            title=bundle.spec.display_name_zh,
            preserve_view=preserve_view,
        )
        self._refresh_canvas_pois_for_bundle()
        if not preserve_view:
            camera = self._map_preferences.get(self._current_category, {}).get("camera")
            if isinstance(camera, list) and len(camera) == 3:
                zoom, u, v = camera
                self._canvas._scale = self._canvas._fit_scale * zoom
                self._canvas.center_on_uv(u, v)
        self._refresh_raid_exits()
        self._refresh_status()
        self._follow_floor()
        self._save_ui_state()

    def _ensure_pois_async(self) -> None:
        if self._pois_cache_fresh or time.monotonic() < self._pois_retry_after:
            return
        self._pois_retry_after = math.inf  # 请求进行中，避免切图时重复拉取

        def _job() -> None:
            pois = load_or_fetch_tactical_pois(self._tactical_cache_dir)
            _, fresh = load_cached_tactical_pois(self._tactical_cache_dir)
            self._pois_loaded.emit(pois, fresh)

        threading.Thread(target=_job, daemon=True).start()

    def _on_pois_loaded(self, pois: object, fresh: bool) -> None:
        self._pois_cache_fresh = fresh
        self._pois_retry_after = time.monotonic() + 60
        if isinstance(pois, dict) and pois:
            self._pois_by_map = pois
            self._refresh_raid_exits()
            if self._view_mode == "tactical" and self._current_bundle is not None:
                self._refresh_canvas_pois_for_bundle()

    def _refresh_canvas_pois_for_bundle(self) -> None:
        bundle = self._current_bundle
        if bundle is None or self._view_mode != "tactical":
            self._canvas.set_tactical_pois([])
            if self._targets_only_btn.isChecked():
                self._target_filter_hint.setText("当前地图点位数据尚不可用，无法确认匹配；不推断本局刷新。")
            return
        projected: list[_ProjectedPoi] = []
        target_count = 0
        active_floor = next((f for f in bundle.spec.floors if f.key == bundle.floor_key), None)
        for poi in self._pois_by_map.get(bundle.spec.key, []):
            floor_key = bundle.spec.detect_floor_key(poi.y)
            # 边界和撤离点的海拔随地形起伏，不能拿室内层高判断入口在哪层。
            level_specific = poi.kind in ("key_door", "valuable", "boss", "switch")
            other_floor = level_specific and len(bundle.spec.floors) > 1 and floor_key != bundle.floor_key
            if other_floor and not self._other_floors_btn.isChecked():
                continue
            if self._targets_only_btn.isChecked() and poi.kind in ("valuable", "key_door", "boss"):
                text = f"{poi.name} {poi.detail}".casefold()
                targets = self._focused_target_names if self._focused_target_names is not None else self._target_names
                if not any(name in text for name in targets):
                    continue
                target_count += 1
            u, v = bundle.spec.world_to_uv(poi.x, poi.z, crop_crs=bundle.crop_crs)
            if poi.kind == "hazard" or (-0.05 <= u <= 1.05 and -0.05 <= v <= 1.05):
                hint = ""
                if other_floor:
                    floor = next((f for f in bundle.spec.floors if f.key == floor_key), None)
                    above = active_floor is not None and poi.y > active_floor.height_max
                    hint = ("↑" if above else "↓") + (floor.label_zh if floor else "其他层")
                projected.append(_ProjectedPoi(poi=poi, u=u, v=v, floor_hint=hint))
        projected.sort(key=lambda item: bool(item.floor_hint))
        hint = "仅筛选有来源的物资和钥匙门，不推断刷新。"
        if self._targets_only_btn.isChecked():
            hint = f"匹配 {target_count} 个点，仅可能出现。" if target_count else "当前地图 / 楼层无匹配，可关闭筛选。"
            if self._focused_target_names:
                label = min(self._focused_target_names, key=lambda n: (n.isascii(), len(n), n))
                hint = f"{label} · {hint}"
            elif not self._target_names:
                hint = "暂无未完成目标，可在 F5 添加或关闭筛选。"
        self._target_filter_hint.setText(hint)
        self._canvas.set_tactical_pois(projected)
        if self._last_coord:
            self._reproject_last_coord_on_tactical()

    # ==================== 官方日志自动切图 + 游戏截屏坐标定位 ====================

    def _configure_automation(self) -> None:
        enabled = self._cfg.enabled
        self._track_btn.setChecked(bool(enabled and self._cfg.auto_track_screenshots))
        if enabled and self._cfg.auto_switch_from_logs:
            if not self._log_watcher.primed:
                self._poll_eft_logs()
            self._log_poll_timer.start()
        else:
            self._log_poll_timer.stop()
            self._auto_log_badge.hide()
            self._end_auto_hud()
        if not enabled:
            self._cancel_calibration()
            self.hide()
        self._refresh_status()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        if paused:
            self.cancel_position_test("插件已暂停，测试已取消。")
            self._suspend_auto_hud()

    def start_position_test(self, draft: MapConfig) -> None:
        """只等待玩家主动截图；草稿键仅用于提示，不发送系统输入。"""
        if self._position_test is not None:
            return
        watcher = self._log_watcher
        if self._paused or self._cal_stage:
            self.position_test_status.emit("请先恢复插件或结束地图校准。", False)
            return
        if not self._log_poll_timer.isActive() or not watcher.live_raid or not watcher.last_map:
            self.position_test_status.emit("尚未识别到新战局。请启用日志自动切图并进入战局。", False)
            return
        try:
            directory = draft.resolved_screenshots_dir()
            before = self._screenshot_names(directory)
        except (ValueError, RuntimeError, OSError):
            self.position_test_status.emit("无法读取截图目录，请检查路径和权限。", False)
            return
        key = normalize_screenshot_hotkey(draft.screenshot_hotkey) or "游戏内截图键"
        self._position_test = _PositionTest(key, directory, watcher.raid_serial, time.monotonic() + 30, before)
        self.position_test_status.emit(f"请切回游戏，在 30 秒内自行按 {key} 截图；程序不会发键。", True)

    @staticmethod
    def _screenshot_names(directory: Path) -> set[str]:
        try:
            with os.scandir(directory) as entries:
                return {entry.name for entry in entries if entry.is_file() and entry.name.lower().endswith((".png", ".jpg"))}
        except FileNotFoundError:
            return set()

    def cancel_position_test(self, message: str = "已取消测试。") -> None:
        if self._position_test is not None:
            self._position_test = None
            self.position_test_status.emit(message, False)

    def _send_screenshot_key(self, key: str) -> bool:
        if self._cfg.read_only or not self._request_screenshot:
            return False
        sent = self._request_screenshot(key)
        self._screenshot_settle_until = time.monotonic() + _SCREENSHOT_WAIT_SECONDS
        if sent:
            self._pending_shot_raid = self._raid_offset + self._log_watcher.raid_serial
        return sent

    def _waiting_for_prior_raid_shot(self) -> bool:
        """文件名不含战局编号。上局有未返回的请求时，先等落盘窗口结束再取新水位。"""
        serial = self._raid_offset + self._log_watcher.raid_serial
        if not self._pending_shot_raid or self._pending_shot_raid == serial:
            return False
        if time.monotonic() < self._screenshot_settle_until:
            return True
        self._pending_shot_raid = 0
        self._prime_screenshot_watermark()
        return False

    def _poll_position_test(self, test: _PositionTest) -> None:
        watcher = self._log_watcher
        if (self._paused or self._cal_stage or not watcher.live_raid
                or watcher.raid_serial != test.raid or not watcher.last_map):
            self.cancel_position_test("战局或定位状态已改变，测试已取消。")
            return
        now = time.monotonic()
        if now >= test.deadline:
            self.cancel_position_test(f"未收到新坐标。请检查游戏内的 {test.key} 绑定和截图目录。")
            return
        try:
            names = self._screenshot_names(test.directory)
        except (OSError, ValueError):
            self.cancel_position_test("无法读取截图目录，请检查路径和权限。")
            return
        # Previous automatic attempts may still write a delayed screenshot.
        if now < self._screenshot_settle_until:
            test.before.update(names)
            return
        for name in sorted(names - test.before):
            coord = parse_tarkov_screenshot_coords(name)
            if coord is not None:
                self._next_shot = now + self._cfg.auto_screenshot_interval
                self.cancel_position_test(f"定位成功 · 玩家截图 · X {coord.x:.1f} / Z {coord.z:.1f}。保存后应用。")
                return

    def _reset_position(self) -> None:
        self._last_coord = None
        self._canvas._position_stale = False
        self._last_fix_time = None
        self._player_trail_uv.clear()
        self._full_view = None
        self._canvas.set_player_state(None, trail_uv=[])
        if self._hud_locked:
            self._canvas.fit_to_view()
        self._canvas.set_banner_text("")
        self._missed_shots = 0
        self._next_shot = 0.0
        self._refresh_status()

    def _suspend_auto_hud(self) -> None:
        if self._auto_hud and self._hud_locked:
            self.hide()
            self._auto_hud = True  # 临时离开游戏，保留本局恢复意图

    def _end_auto_hud(self) -> None:
        if self._hud_locked:
            self.hide()
        self._auto_hud = False

    def _poll_eft_logs(self) -> None:
        if not self._cfg.enabled or not self._cfg.auto_switch_from_logs:
            return
        watcher = self._log_watcher
        ev = watcher.poll()
        self._refresh_status()
        test = self._position_test
        if test is not None:
            self._poll_position_test(test)
        if ev:
            self._auto_log_badge.setText(f"●  自动跟图  {ev.spec.category_zh}")
            self._auto_log_badge.show()
            if ev.spec.category_zh != self._current_category:
                self.select_category(ev.spec.category_zh)
        if not watcher.live_raid:
            if self._observed_raid:
                self._end_auto_hud()
                self._observed_raid = 0
                self._raid_role_combo.setCurrentIndex(0)
                self._selected_exit = ""
                self._refresh_raid_exits()
                self._reset_position()
                if self._view_mode == "tactical" and self._active_floor_key != "main":
                    self._load_tactical_for_current_category()
            if not watcher.in_raid:
                self._auto_log_badge.hide()
            return
        if self._observed_raid != watcher.raid_serial:
            # 连续进局也必须结束上一局手动打开的小地图，不能继承显示意图。
            self._end_auto_hud()
            self._observed_raid = watcher.raid_serial
            self._raid_role_combo.setCurrentIndex(0)
            self._selected_exit = ""
            self._refresh_raid_exits()
            self._reset_position()
            self._prime_screenshot_watermark()
            self._floor_auto_btn.setChecked(self._cfg.auto_floor)
            self._follow_btn.setChecked(True)
            self._auto_hud = self._cfg.auto_show_hud and not self.isVisible()
            if watcher.last_map and self._current_category != watcher.last_map.category_zh:
                self.select_category(watcher.last_map.category_zh)
            elif self._view_mode == "tactical" and self._active_floor_key != "main":
                self._load_tactical_for_current_category()
        if self._paused or not self._game_foreground or not self._game_foreground():
            self._suspend_auto_hud()
            return
        if self._auto_hud and not self.isVisible():
            self._prepare_map()
            self.set_hud_locked(True)
            self.show()
            self._apply_win32_capture_exclusion()
            self._set_click_through(True)
        if test is not None or self._waiting_for_prior_raid_shot():
            return  # 独占测试或等待上局截图落盘时，不再发起新请求
        interval = self._cfg.auto_screenshot_interval
        if self._capture_timed_out():
            self._refresh_status()
            return
        if (self._cfg.read_only or not self._hud_locked or not self.isVisible() or not self._tracking_enabled
                or not self._request_screenshot or not interval or not self._cfg.screenshot_hotkey
                or not watcher.last_map or watcher.last_map.category_zh != self._current_category
                or self._cal_stage or time.monotonic() < self._next_shot):
            return
        if self._view_mode == "local" and self._current_map_key() not in self._calibrations:
            return
        self._next_shot = time.monotonic() + interval
        if self._send_screenshot_key(self._cfg.screenshot_hotkey):
            self._missed_shots += 1

    def _on_toggle_tracking(self, enabled: bool) -> None:
        self._tracking_enabled = bool(enabled)
        self._missed_shots = 0
        if enabled:
            self._prime_screenshot_watermark()
            self._ss_poll_timer.start()
        elif self._cal_stage == 0:
            self._ss_poll_timer.stop()
            self._reset_position()
        self._refresh_status()

    def _cancel_calibration(self) -> None:
        was_cal = self._cal_stage > 0
        self._cal_stage = 0
        self._cal_preview = None
        self._cal_confirm_btn.hide()
        self._cal_world_pts.clear()
        self._cal_uv_pts.clear()
        self._cal_p1_world = None
        self._cal_p1_uv = None
        self._cal_pending_world = None
        self._cal_btn.blockSignals(True)
        self._cal_btn.setChecked(False)
        self._cal_btn.blockSignals(False)
        self._cal4_btn.blockSignals(True)
        self._cal4_btn.setChecked(False)
        self._cal4_btn.blockSignals(False)
        self._canvas.set_calibration_mode(False, "", [])
        if was_cal and self._last_coord is not None:
            self._project_local(self._last_coord, preserve_banner=True)
        elif was_cal:
            last_pos = self._player_trail_uv[-1] if self._player_trail_uv else None
            self._canvas.set_player_state(last_pos, 0.0, self._player_trail_uv)
        if not self._tracking_enabled:
            self._ss_poll_timer.stop()

    def _start_calibration(self, target_points: int) -> None:
        if self._view_mode != "local":
            self.set_view_mode("local")
        self._cal_preview = None
        self._cal_confirm_btn.hide()
        self._cal_target_points = 4 if target_points == 4 else 2
        self._cal_stage = 1
        self._cal_world_pts = []
        self._cal_uv_pts = []
        self._cal_p1_world = None
        self._cal_p1_uv = None
        self._cal_pending_world = None
        self._prime_screenshot_watermark()
        self._ss_poll_timer.start()
        self._canvas.set_calibration_mode(
            True,
            f"校准第 1/{self._cal_target_points} 步：在游戏里按一次 {self._screenshot_key_label}，再在下方地图上【左键点击】当前位置",
            [],
        )

    def _on_toggle_calibration(self, enabled: bool) -> None:
        if enabled:
            self._cal4_btn.blockSignals(True)
            self._cal4_btn.setChecked(False)
            self._cal4_btn.blockSignals(False)
            self._start_calibration(2)
        else:
            self._cancel_calibration()

    def _on_toggle_calibration_4pt(self, enabled: bool) -> None:
        if enabled:
            self._cal_btn.blockSignals(True)
            self._cal_btn.setChecked(False)
            self._cal_btn.blockSignals(False)
            self._start_calibration(4)
        else:
            self._cancel_calibration()

    def _prime_screenshot_watermark(self) -> None:
        ss_dir = self._cfg.resolved_screenshots_dir()
        self._ss_dir_stamp = None
        latest_key = (0.0, "")
        if ss_dir.is_dir():
            try:
                for entry in os.scandir(ss_dir):
                    if entry.is_file() and entry.name.lower().endswith((".png", ".jpg")):
                        cur_key = (float(entry.stat().st_mtime), entry.name)
                        if cur_key > latest_key and parse_tarkov_screenshot_coords(entry.name) is not None:
                            latest_key = cur_key
            except OSError:
                pass
        self._seen_screenshot_mtime = latest_key[0]
        self._seen_screenshot_name = latest_key[1]

    def _poll_tarkov_screenshots(self) -> None:
        # 测试先观察新文件，不会删除玩家截图。
        if self._position_test is not None:
            return
        if not self._cfg.enabled or not (self._tracking_enabled or self._cal_stage):
            return
        if self._waiting_for_prior_raid_shot():
            return
        ss_dir = self._cfg.resolved_screenshots_dir()
        if not ss_dir.is_dir():
            return
        seen_key = (float(self._seen_screenshot_mtime), str(self._seen_screenshot_name))
        best_key = seen_key
        newest_path: Path | None = None
        try:
            stamp = ss_dir.stat().st_mtime_ns
            if self._ss_dir_stamp == stamp:
                return
            self._ss_dir_stamp = stamp
            for entry in os.scandir(ss_dir):
                if not entry.is_file() or not entry.name.lower().endswith((".png", ".jpg")):
                    continue
                cur_key = (float(entry.stat().st_mtime), entry.name)
                if cur_key > best_key and parse_tarkov_screenshot_coords(entry.name) is not None:
                    best_key = cur_key
                    newest_path = Path(entry.path)
        except OSError:
            self._ss_dir_stamp = None
            return
        if newest_path is None:
            return
        self._seen_screenshot_mtime = best_key[0]
        self._seen_screenshot_name = best_key[1]
        coord = parse_tarkov_screenshot_coords(newest_path.name)
        if coord is None:
            return
        active = self._log_watcher.last_map
        # 截图异步写入，离局后迟到的文件只推进水位，不恢复旧坐标或触发清理。
        if not self._cal_stage and (self._paused or (active and (
                not self._log_watcher.in_raid or active.category_zh != self._current_category))):
            return
        self.apply_screenshot_coord(coord)

    def _reproject_last_coord_on_tactical(self) -> None:
        coord = self._last_coord
        bundle = self._current_bundle
        if coord is None or bundle is None:
            return
        u, v = bundle.spec.world_to_uv(coord.x, coord.z, crop_crs=bundle.crop_crs)
        u, v = max(0.0, min(1.0, u)), max(0.0, min(1.0, v))
        heading = bundle.spec.map_heading_deg(coord.yaw_deg)
        kind = {"pmc": "pmc_extract", "scav": "scav_extract"}.get(self._raid_role)
        selected = next((poi for poi in self._pois_by_map.get(bundle.spec.key, [])
                         if kind is not None and poi.name == self._selected_exit and (
                             poi.kind == kind or poi.faction == "shared" and poi.kind in ("pmc_extract", "scav_extract"))), None)
        nearest_pair = None
        if selected is not None and self._log_watcher.live_raid:
            dist = math.hypot(selected.x - coord.x, selected.z - coord.z)
            nu, nv = bundle.spec.world_to_uv(selected.x, selected.z, crop_crs=bundle.crop_crs)
            nearest_pair = (_ProjectedPoi(poi=selected, u=nu, v=nv), dist)
        self._canvas.set_player_state(
            (u, v),
            heading,
            self._player_trail_uv,
            world_xz=(coord.x, coord.z),
            nearest_extract=nearest_pair,
            center_on_player=self._hud_locked or self._follow_btn.isChecked(),
        )
        self._refresh_status()

    def apply_screenshot_coord(self, coord: ScreenshotCoord, *, preserve_banner: bool = False) -> None:
        """处理一次新解析的游戏截图坐标（2D 战术图零校准直落；本地 3D/社区图走已保存校准）。"""
        self._pending_shot_raid = 0
        self._last_coord = coord
        self._last_fix_time = time.monotonic()
        self._canvas._position_stale = False
        self._missed_shots = 0
        if self._last_fix_time >= self._next_shot:
            self._next_shot = self._last_fix_time + self._cfg.auto_screenshot_interval
        if self._cal_preview is not None:
            uv = self._cal_preview.world_to_uv(coord.x, coord.z)
            if uv is not None:
                self._canvas.set_player_state(uv, trail_uv=list(self._cal_uv_pts))
            return
        if self._cal_stage > 0:
            self._cal_pending_world = (coord.x, coord.z)
            self._canvas.set_banner_text(
                f"已收到点 {self._cal_stage}/{self._cal_target_points} 坐标 ({coord.x:.1f}, {coord.z:.1f})：请在地图上【左键点击】当前位置！"
            )
            return

        # 模式 1：官方 2D 战术图 — 零校准直接精确落点！
        if self._view_mode == "tactical":
            bundle = self._current_bundle
            if bundle is None:
                return
            u, v = bundle.spec.world_to_uv(coord.x, coord.z, crop_crs=bundle.crop_crs)
            u, v = max(0.0, min(1.0, u)), max(0.0, min(1.0, v))
            self._player_trail_uv.append((u, v))
            if len(self._player_trail_uv) > 50:
                self._player_trail_uv = self._player_trail_uv[-50:]
            self._reproject_last_coord_on_tactical()
            self._follow_floor()
            return

        self._project_local(coord, preserve_banner=preserve_banner)

    def _project_local(self, coord: ScreenshotCoord, *, preserve_banner: bool) -> None:
        key = self._current_map_key()
        cal = self._calibrations.get(key)
        compass = _compass_label(coord.yaw_deg)
        if cal is not None:
            uv = cal.world_to_uv(coord.x, coord.z)
            if uv is not None:
                u, v = max(0.0, min(1.0, uv[0])), max(0.0, min(1.0, uv[1]))
                self._player_trail_uv.append((u, v))
                if len(self._player_trail_uv) > 50:
                    self._player_trail_uv = self._player_trail_uv[-50:]
                if isinstance(cal, MapHomographyCalibration):
                    heading = cal.map_heading_deg(coord.yaw_deg, at_world=(coord.x, coord.z))
                else:
                    heading = cal.map_heading_deg(coord.yaw_deg)
                self._canvas.set_player_state(
                    (u, v),
                    heading,
                    self._player_trail_uv,
                    world_xz=(coord.x, coord.z),
                    center_on_player=self._hud_locked or self._follow_btn.isChecked(),
                )
                self._refresh_status()
                if not preserve_banner:
                    self._canvas.set_banner_text(
                        f"● 位置已更新 · 朝向 {compass} ({coord.yaw_deg:.0f}°) · 海拔 {coord.y:.1f}m"
                    )
                return
        self._canvas.set_player_state(None, trail_uv=[])
        if not preserve_banner:
            self._canvas.set_banner_text(
                f"● X={coord.x:.1f}, Z={coord.z:.1f}（当前本地图未校准，可切「2D 战术图」免校准或点左侧校准）"
            )

    def _on_calibration_canvas_click(self, u: float, v: float) -> None:
        if self._cal_stage <= 0 or self._cal_preview is not None:
            return
        if self._cal_pending_world is None:
            self._canvas.set_banner_text(
                f"请先在游戏里按第 {self._cal_stage} 次 {self._screenshot_key_label} 生成坐标截图，再点击地图！"
            )
            return

        self._cal_world_pts.append(self._cal_pending_world)
        self._cal_uv_pts.append((u, v))
        if len(self._cal_world_pts) == 1:
            self._cal_p1_world = self._cal_pending_world
            self._cal_p1_uv = (u, v)
        self._cal_pending_world = None

        if len(self._cal_world_pts) < self._cal_target_points:
            self._cal_stage = len(self._cal_world_pts) + 1
            self._canvas.set_player_state((u, v), 0.0, list(self._cal_uv_pts))
            self._canvas.set_calibration_mode(
                True,
                f"校准第 {self._cal_stage}/{self._cal_target_points} 步：走到远处新地标后按一次 {self._screenshot_key_label}，再点击地图新位置",
                self._cal_uv_pts,
            )
            return

        # 已收集满 2 点或 4 点，求解并永久保存
        cal: MapCalibration | MapHomographyCalibration
        if self._cal_target_points == 4:
            cal = MapHomographyCalibration(
                world_pts=tuple(self._cal_world_pts[:4]),  # type: ignore[arg-type]
                uv_pts=tuple(self._cal_uv_pts[:4]),  # type: ignore[arg-type]
                aspect=self._canvas.image_aspect(),
            )
        else:
            cal = MapCalibration(
                x1=self._cal_world_pts[0][0],
                z1=self._cal_world_pts[0][1],
                u1=self._cal_uv_pts[0][0],
                v1=self._cal_uv_pts[0][1],
                x2=self._cal_world_pts[1][0],
                z2=self._cal_world_pts[1][1],
                u2=self._cal_uv_pts[1][0],
                v2=self._cal_uv_pts[1][1],
                aspect=self._canvas.image_aspect(),
            )

        if not cal.is_valid():
            self._cal_world_pts.pop()
            self._cal_uv_pts.pop()
            self._canvas.set_banner_text(f"校准点距离过近或共线无法求解，请走远一点重按 {self._screenshot_key_label} 再点击！")
            return

        self._cal_preview = cal
        self._cal_confirm_btn.show()
        self._canvas.set_calibration_mode(True, "校准预览：核对锚点和当前位置，保存后才替换旧参数；可撤销", self._cal_uv_pts)
        if self._last_coord is not None:
            uv = cal.world_to_uv(self._last_coord.x, self._last_coord.z)
            if uv is not None:
                self._canvas.set_player_state(uv, trail_uv=list(self._cal_uv_pts))

    def _confirm_calibration(self) -> None:
        cal = self._cal_preview
        if cal is None or not cal.is_valid():
            return
        key = self._current_map_key()
        if not key:
            return
        trail_seed = list(self._cal_uv_pts[:-1])
        self._calibrations[key] = cal
        self._cal_preview = None
        self._cal_confirm_btn.hide()
        self._save_ui_state()
        self._cal_stage = 0
        self._cal_world_pts.clear()
        self._cal_uv_pts.clear()
        self._cal_p1_world = None
        self._cal_p1_uv = None
        self._cal_pending_world = None
        self._cal_btn.blockSignals(True)
        self._cal_btn.setChecked(False)
        self._cal_btn.blockSignals(False)
        self._cal4_btn.blockSignals(True)
        self._cal4_btn.setChecked(False)
        self._cal4_btn.blockSignals(False)
        self._tracking_enabled = True
        self._track_btn.blockSignals(True)
        self._track_btn.setChecked(True)
        self._track_btn.blockSignals(False)
        if not self._ss_poll_timer.isActive():
            self._ss_poll_timer.start()
        self._player_trail_uv = trail_seed
        self._canvas.set_calibration_mode(
            False,
            f"● 本图校准完成并已永久保存！此后按 {self._screenshot_key_label} 将自动标出你的位置与朝向",
            [],
        )
        if self._last_coord is not None:
            self.apply_screenshot_coord(self._last_coord, preserve_banner=True)

    # ==================== 目录管理与分类切换 ====================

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
        self.cancel_position_test("配置已更新，测试已取消。")
        old_dir = self._cfg.resolved_maps_dir()
        old_excl = self._cfg.exclude_from_capture
        old = self._cfg
        self._cfg = map_cfg
        if old.auto_show_hud and not map_cfg.auto_show_hud:
            self._end_auto_hud()
        self._read_only_btn.blockSignals(True)
        self._read_only_btn.setChecked(map_cfg.read_only)
        self._read_only_btn.blockSignals(False)
        self._title_label.setText(self._format_title())
        if (old.logs_dir, old.auto_switch_from_logs, old.enabled) != (
            map_cfg.logs_dir, map_cfg.auto_switch_from_logs, map_cfg.enabled
        ):
            self._end_auto_hud()
            self._observed_raid = 0
            self._raid_offset += self._log_watcher.raid_serial
            self._log_watcher = EftLogMapWatcher(map_cfg.logs_dir)
            self._reset_position()
        if old.screenshots_dir != map_cfg.screenshots_dir:
            self._prime_screenshot_watermark()
            self._reset_position()
        if old.auto_floor != map_cfg.auto_floor:
            self._floor_auto_btn.setChecked(map_cfg.auto_floor)
            self._follow_floor()
        if (map_cfg.read_only or old.read_only != map_cfg.read_only
                or old.auto_screenshot_interval != map_cfg.auto_screenshot_interval
                or old.screenshot_hotkey != map_cfg.screenshot_hotkey):
            self._next_shot = time.monotonic() + map_cfg.auto_screenshot_interval
            self._missed_shots = 0
        self._configure_automation()
        op_pct = int(round(max(0.30, min(1.0, float(map_cfg.opacity))) * 100))
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(op_pct)
        self._opacity_slider.blockSignals(False)
        if not self._hud_locked:
            self.setWindowOpacity(op_pct / 100.0)
        else:
            self._position_hud()
        if old.prefer_tactical_2d != map_cfg.prefer_tactical_2d:
            self.set_view_mode("tactical" if map_cfg.prefer_tactical_2d else "local")
        if map_cfg.exclude_from_capture != old_excl:
            self._win32_affinity_hwnd = 0
            if self.isVisible():
                self._apply_win32_capture_exclusion()
        if map_cfg.resolved_maps_dir() != old_dir:
            self.reload_catalog()

    def reload_catalog(self) -> int:
        maps_root = self._cfg.resolved_maps_dir()
        self._categories = discover_map_catalog(maps_root)

        # 构建统一的顶部地图下拉（涵盖 10 大官方战术主图 + 本地额外分类如任务指南）
        ordered_cats: list[str] = [m.category_zh for m in TACTICAL_MAPS]
        for c in self._categories:
            if c.name not in ordered_cats:
                ordered_cats.append(c.name)

        self._loading_ui = True
        self._map_selector.clear()
        for cname in ordered_cats:
            self._map_selector.addItem(cname, cname)
        self._loading_ui = False

        # 决定默认选中地图
        target_cat = self._current_category if self._current_category in ordered_cats else ""
        if not target_cat and self._last_map_path:
            tp = Path(self._last_map_path)
            for cat in self._categories:
                if any(e.path == tp or e.path.name == tp.name for e in cat.entries):
                    target_cat = cat.name
                    break
        if not target_cat:
            target_cat = "海关" if "海关" in ordered_cats else (ordered_cats[0] if ordered_cats else "海关")

        self._sync_map_selector_to_category(target_cat)
        self._current_category = target_cat
        self._refresh_extract_sidebar()

        if self._view_mode == "local" or get_tactical_map_by_category(target_cat) is None:
            self._set_mode_ui_state("local")
            self._display_local_category(target_cat)
        else:
            self._set_mode_ui_state("tactical")
            self._populate_local_variant_combo(target_cat)
            spec = get_tactical_map_by_category(target_cat)
            if spec and self._try_load_cached_bundle_sync(spec, self._active_floor_key):
                self._load_tactical_for_current_category(floor_key=self._active_floor_key)
        return sum(len(c.entries) for c in self._categories)

    def _sync_map_selector_to_category(self, category_name: str) -> None:
        self._loading_ui = True
        for idx in range(self._map_selector.count()):
            if self._map_selector.itemData(idx) == category_name:
                self._map_selector.setCurrentIndex(idx)
                break
        self._loading_ui = False

    def _on_map_selector_changed(self, idx: int) -> None:
        if self._loading_ui or idx < 0:
            return
        cname = str(self._map_selector.itemData(idx) or "")
        if cname:
            self.select_category(cname)

    def select_category(self, category_name: str, entry_index: int | None = None) -> None:
        if category_name != self._current_category:
            self._remember_map_preferences()
            self._selected_exit = ""
            self._cancel_calibration()
            self._reset_position()
            self._floor_auto_btn.setChecked(self._cfg.auto_floor)
            self._follow_btn.setChecked(True)
            self._current_bundle = None
            self._retry_floor_after = 0.0
        self._current_category = category_name
        self._restore_map_preferences()
        self._refresh_raid_exits()
        self._sync_map_selector_to_category(category_name)
        self._refresh_extract_sidebar()

        if self._view_mode == "tactical" and entry_index is None and get_tactical_map_by_category(category_name) is not None:
            self._populate_local_variant_combo(category_name)
            self._load_tactical_for_current_category(floor_key=self._active_floor_key)
        else:
            self._set_mode_ui_state("local")
            self._display_local_category(category_name, entry_index=entry_index)

    def _populate_local_variant_combo(self, category_name: str, entry_index: int | None = None) -> MapEntry | None:
        cat = next((c for c in self._categories if c.name == category_name), None)
        self._loading_ui = True
        self._variant_combo.clear()
        if cat is None or not cat.entries:
            self._loading_ui = False
            return None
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
            else:
                # 切入本地模式时优先默认展示该图的 3D 中文图（更贴合「3D / 物资图」定位）
                for idx, entry in enumerate(cat.entries):
                    if "3D" in entry.title.upper():
                        chosen_idx = idx
                        break

        self._variant_combo.setCurrentIndex(chosen_idx)
        self._loading_ui = False
        return cat.entries[chosen_idx]

    def _display_local_category(self, category_name: str, entry_index: int | None = None) -> None:
        entry = self._populate_local_variant_combo(category_name, entry_index=entry_index)
        if entry is None:
            self._canvas.set_empty_message(
                f"当前本地目录中未找到「{category_name}」的图片。\n可在本地图面板查找图片并选择目录，或切换到「2D 战术图」。"
            )
            return
        self._display_entry(entry)

    def _on_variant_selected(self, idx: int) -> None:
        if self._loading_ui or idx < 0:
            return
        cat = next((c for c in self._categories if c.name == self._current_category), None)
        if cat is None or idx >= len(cat.entries):
            return
        self._display_entry(cat.entries[idx])

    def _display_entry(self, entry: MapEntry) -> None:
        if (self._cal_stage or self._cal_preview is not None) and str(entry.path) != self._last_map_path:
            self._cancel_calibration()
        self._canvas.set_tactical_pois([])
        self._canvas.set_north_arrow_deg(None)
        self._canvas.set_source_credit("本地图片")
        if self._canvas.load_image(entry.path, title=entry.title):
            self._last_map_path = str(entry.path)
            self._last_entry_by_cat[entry.category] = str(entry.path)
            key = entry.path.name
            self._canvas.set_markers(self._markers_by_map.get(key, []))
            self._player_trail_uv.clear()
            self._canvas.set_player_state(None, 0.0, [])
            if key in self._calibrations and self._last_coord is not None and not self._cal_stage:
                self._project_local(self._last_coord, preserve_banner=True)
            self._refresh_status()
            if self._tracking_enabled and self._cal_stage == 0:
                if key in self._calibrations:
                    self._canvas.set_banner_text(f"● 本图已校准：游戏内按 {self._screenshot_key_label} 自动标出当前位置与朝向")
                else:
                    self._canvas.set_banner_text("● 本图未校准：点左侧校准，或切顶部「2D 战术图」零校准使用")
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

    def toggle_visible(self, *, prefer_hud: bool = False) -> bool:
        """快捷键在已确认战局先开小地图；托盘及未确认战局仍打开交互大图。"""
        if not self._cfg.enabled:
            return False
        if prefer_hud and (self._paused or not self._game_foreground or not self._game_foreground()):
            self._suspend_auto_hud()
            return False
        if self.isVisible():
            if self._hud_locked:
                self.set_hud_locked(False)
                self.raise_()
                self.activateWindow()
                return True
            self.hide()
            return False
        if self._cfg.enabled and self._cfg.auto_switch_from_logs and not self._log_poll_timer.isActive():
            self._configure_automation()
        if self._tracking_enabled and not self._ss_poll_timer.isActive():
            self._prime_screenshot_watermark()
            self._ss_poll_timer.start()
        if prefer_hud:
            # 先处理排队的进出局日志，避免把上局的身份带入新开的小地图。
            self._poll_eft_logs()
            if self._paused or not self._game_foreground or not self._game_foreground():
                self._suspend_auto_hud()
                return False
            if self.isVisible():
                return True
            if self._log_poll_timer.isActive() and self._log_watcher.live_raid:
                self._auto_hud = True
                # 复用现有显示、首次定位门禁和截止时间，连按不能重置限速。
                self._poll_eft_logs()
                return self.isVisible()
        self._ensure_on_screen()
        self._auto_hud = False
        self._prepare_map()
        self.show()
        self._apply_win32_capture_exclusion()
        self.raise_()
        self.activateWindow()
        return True

    def _prepare_map(self) -> None:
        if self._view_mode == "tactical" and self._current_bundle is None and not self._pending_floor:
            self._load_tactical_for_current_category()

    def _ensure_on_screen(self) -> None:
        screens = QGuiApplication.screens()
        cur_rect = self.geometry()
        if any(s.availableGeometry().intersects(cur_rect.adjusted(40, 20, -40, -40)) for s in screens):
            return
        scr = self.screen() or QGuiApplication.primaryScreen()
        if scr is None:
            return
        avail = scr.availableGeometry()
        w = min(self.width(), max(680, int(avail.width() * 0.88)))
        h = min(self.height(), max(480, int(avail.height() * 0.88)))
        x = avail.left() + (avail.width() - w) // 2
        y = avail.top() + (avail.height() - h) // 2
        self.setGeometry(x, y, w, h)

    def _remember_map_preferences(self) -> None:
        if not hasattr(self, "_canvas"):
            return
        pref = dict(self._map_preferences.get(self._current_category, {}))
        pref.update(layers=sorted(self._visible_poi_kinds), floor=self._active_floor_key,
                    auto_floor=self._floor_auto_btn.isChecked(),
                    other_floors=self._other_floors_btn.isChecked(), targets_only=self._targets_only_btn.isChecked())
        canvas = self._canvas
        if (not self._hud_locked and canvas._pixmap is not None
                and (self._current_bundle is None or self._current_bundle.spec.category_zh == self._current_category)):
            center = canvas._widget_to_uv(QPointF(canvas.width() / 2, canvas.height() / 2))
            if center:
                pref["camera"] = [canvas._scale / max(canvas._fit_scale, 1e-6), *center]
        self._map_preferences[self._current_category] = pref

    def _restore_map_preferences(self) -> None:
        pref = self._map_preferences.get(self._current_category, {})
        layers = pref.get("layers")
        self._visible_poi_kinds = ({kind for kind in layers if kind in POI_LAYER_STYLES}
                                   if isinstance(layers, list) else {k for k, v in POI_LAYER_STYLES.items() if v[3]})
        for kind, button in self._layer_buttons.items():
            button.blockSignals(True)
            button.setChecked(kind in self._visible_poi_kinds)
            button.blockSignals(False)
        self._canvas.set_visible_poi_kinds(self._visible_poi_kinds)
        self._floor_auto_btn.setChecked(pref.get("auto_floor", self._cfg.auto_floor) is True)
        self._active_floor_key = str(pref.get("floor", "main"))
        spec = get_tactical_map_by_category(self._current_category)
        if spec is not None and not any(floor.key == self._active_floor_key for floor in spec.floors):
            self._active_floor_key = "main"
        for button, key in ((self._other_floors_btn, "other_floors"), (self._targets_only_btn, "targets_only")):
            button.blockSignals(True)
            button.setChecked(pref.get(key) is True)
            button.blockSignals(False)

    def _load_ui_state(self) -> None:
        if self._state_file is None or not self._state_file.exists():
            return
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            self._last_map_path = str(raw.get("last_map_path") or "")
            saved_cat = str(raw.get("last_category") or "").strip()
            if saved_cat:
                self._current_category = saved_cat
            saved_mode = str(raw.get("view_mode") or "").strip()
            if saved_mode in ("tactical", "local"):
                self._view_mode = saved_mode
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
            preferences = raw.get("map_preferences")
            if isinstance(preferences, dict):
                self._map_preferences = {str(k): v for k, v in preferences.items() if isinstance(v, dict)}
                for pref in self._map_preferences.values():
                    camera = pref.get("camera")
                    if (not isinstance(camera, list) or len(camera) != 3
                            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in camera)
                            or not 0.1 <= camera[0] <= 20 or not all(0 <= v <= 1 for v in camera[1:])):
                        pref.pop("camera", None)
            cals = raw.get("map_calibrations")
            if isinstance(cals, dict):
                for mk, cv in cals.items():
                    if isinstance(cv, dict):
                        parsed = (
                            MapHomographyCalibration.from_dict(cv)
                            if cv.get("kind") == "homography4"
                            else MapCalibration.from_dict(cv)
                        )
                        if parsed is not None:
                            self._calibrations[str(mk)] = parsed
        except Exception:
            pass

    def _save_ui_state(self) -> None:
        if self._state_file is None:
            return
        try:
            self._remember_map_preferences()
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            data: dict = {}
            if self._state_file.exists():
                loaded = json.loads(self._state_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            geo_src = (
                self._normal_geometry
                if (self._hud_locked and self._normal_geometry is not None)
                else self.geometry()
            )
            data["last_map_path"] = self._last_map_path
            data["last_category"] = self._current_category
            data["view_mode"] = self._view_mode
            data["last_entry_by_cat"] = self._last_entry_by_cat
            data["geometry"] = [geo_src.x(), geo_src.y(), geo_src.width(), geo_src.height()]
            data["opacity"] = round(self._opacity_slider.value() / 100.0, 2)
            data["map_preferences"] = self._map_preferences
            data["map_calibrations"] = {k: v.to_dict() for k, v in self._calibrations.items()}
            tmp_path = self._state_file.with_name(f".{self._state_file.name}.map.{os.getpid()}.tmp")
            tmp_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, self._state_file)
        except Exception:
            pass

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            not self._hud_locked
            and event.button() == Qt.MouseButton.LeftButton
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
        self._status_timer.start()
        if self._view_mode == "tactical":
            self._ensure_pois_async()
        self._refresh_status()

    def hideEvent(self, event) -> None:
        self._status_timer.stop()
        self._auto_hud = False
        if self._hud_locked:
            self.set_hud_locked(False)
        self._save_ui_state()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self.cancel_position_test()
        self._ss_poll_timer.stop()
        self._log_poll_timer.stop()
        self._status_timer.stop()
        self._tactical_req_seq += 1
        self._pending_floor = ""
        if self._hud_locked:
            self.set_hud_locked(False)
        self._save_ui_state()
        super().closeEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            if self._cal_stage > 0:
                self._cancel_calibration()
            else:
                self.hide()
            event.accept()
            return
        if key == Qt.Key.Key_M:
            self.set_hud_locked(not self._hud_locked)
            event.accept()
            return
        if key == Qt.Key.Key_R:
            self._overview()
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
        if key == Qt.Key.Key_Left and self._view_mode == "local" and self._variant_combo.count() > 1:
            nxt = (self._variant_combo.currentIndex() - 1) % self._variant_combo.count()
            self._variant_combo.setCurrentIndex(nxt)
            event.accept()
            return
        if key == Qt.Key.Key_Right and self._view_mode == "local" and self._variant_combo.count() > 1:
            nxt = (self._variant_combo.currentIndex() + 1) % self._variant_combo.count()
            self._variant_combo.setCurrentIndex(nxt)
            event.accept()
            return
        super().keyPressEvent(event)
