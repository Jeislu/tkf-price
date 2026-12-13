"""快捷键悬浮局内高颜值中文战术地图（默认 F4 呼出/隐藏）。

核心能力（100% 纯视觉、官方截屏与纯文本日志合规，零读内存/零注入/零抓包）：
1. 双模式一键无缝切换：
   - **🛰 2D 卫星/矢量战术图（默认，零校准开箱即用）**：基于 tarkov.dev 官方开源 0.16 实景俯视航拍瓦片与暗色矢量图，
     内置全 10 张主图精确 CRS 投影边界，自动叠加中文 PMC/Scav 撤离点、拉闸开关、BTR 停靠站、转场与危险区图层，
     支持多层建筑楼层切换与鼠标悬停详情卡；首次拉取后永久缓存于 `data/maps_cache/tactical/`，后续 `< 30ms` 离线秒开。
   - **🗺 3D / 全物资中文图**：完整保留仓库 44 张 `takefu.cn` 3D 写实图与 MR茼蒿全物资图，支持 2 点相似变换与 3D 4 点透视校准。
2. 只读监听游戏官方 `Logs\\*\\application_*.log` 纯文本日志，实现**进局自动切地图**；
3. 自动监听官方 `PrtScr` 截屏文件名 3D 坐标与朝向四元数，绘制**绿色雷达脉冲环 + 60° 半透明视野扇形锥 + 移动足迹 + 最近 PMC 撤离点测距连线**；
4. 极简暗黑毛玻璃 UI + 左侧可折叠图层抽屉 + 无边框圆角小地图 HUD 鼠标穿透锁窗（`M` 键锁窗，`F4` 一键恢复交互）。
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import sys
import threading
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
    QImage,
    QImageReader,
    QKeyEvent,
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
    QSlider,
    QVBoxLayout,
    QWidget,
)

from tkf_price.config import MapConfig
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
    find_nearest_extract,
    get_tactical_map_by_category,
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
    "pmc_extract": ("PMC 撤离", "#22C55E", "●", True),
    "scav_extract": ("Scav 撤离", "#38BDF8", "●", True),
    "switch": ("拉闸开关", "#F59E0B", "◆", True),
    "btr": ("BTR 站点", "#FB923C", "■", True),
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
        self._hover_mouse_pt: QPointF = QPointF(0.0, 0.0)
        self._player_pos_uv: tuple[float, float] | None = None
        self._player_world_xz: tuple[float, float] | None = None
        self._player_heading_deg: float = 0.0
        self._player_trail_uv: list[tuple[float, float]] = []
        self._nearest_extract: tuple[_ProjectedPoi, float] | None = None
        self._north_arrow_deg: float | None = None  # 2D 战术模式显示精确旋转指北针
        self._calibration_mode: bool = False
        self._calibration_points_uv: list[tuple[float, float]] = []
        self._banner_text: str = ""
        self._hud_compact: bool = False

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
        self._nearest_extract = nearest_extract
        self._hovered_poi = None
        self.update()

    def set_visible_poi_kinds(self, kinds: set[str]) -> None:
        self._visible_poi_kinds = set(kinds)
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
        if nearest_extract is not None or pos_uv is None:
            self._nearest_extract = nearest_extract
        if trail_uv is not None:
            self._player_trail_uv = list(trail_uv)
        if center_on_player and pos_uv is not None and self._pixmap is not None:
            self.center_on_uv(pos_uv[0], pos_uv[1])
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
        self.update()

    def set_hud_compact(self, compact: bool) -> None:
        self._hud_compact = bool(compact)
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
        if self._pixmap is not None and abs(self._scale - self._fit_scale) <= 0.04:
            self.fit_to_view()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else (1.0 / 1.18)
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
            self.fit_to_view()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            diff = event.position() - self._drag_start
            self._offset = self._drag_origin + diff
            self.update()
            event.accept()
            return
        # 悬停检测官方 POI 点位
        if self._pixmap is not None and self._pois and not self._hud_compact:
            pos = event.position()
            self._hover_mouse_pt = pos
            best: _ProjectedPoi | None = None
            best_d = 16.0
            for item in self._pois:
                if item.poi.kind not in self._visible_poi_kinds:
                    continue
                pt = self._uv_to_widget(item.u, item.v)
                d = math.hypot(pt.x() - pos.x(), pt.y() - pos.y())
                if d < best_d:
                    best_d = d
                    best = item
            if best is not self._hovered_poi:
                self._hovered_poi = best
                self.update()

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
        painter.fillRect(self.rect(), QColor("#080C14"))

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

        # 1) 官方中文 POI 图层（含屏幕空间防重叠标签避让）
        if self._pois:
            self._paint_tactical_pois(painter, font_family)

        # 2) 最近 PMC 撤离点测距虚线（亮翠绿虚线 + 中点距离徽章，与足迹轨迹视觉明确区分）
        if self._player_pos_uv is not None and self._nearest_extract is not None:
            near_poi, near_dist = self._nearest_extract
            p_pt = self._uv_to_widget(*self._player_pos_uv)
            e_pt = self._uv_to_widget(near_poi.u, near_poi.v)
            line_pen = QPen(QColor(52, 211, 153, 215), 1.8, Qt.PenStyle.DashLine)
            painter.setPen(line_pen)
            painter.drawLine(p_pt, e_pt)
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
                painter.setPen(QPen(QColor(52, 211, 153, 220), 1.1))
                painter.setBrush(QColor(8, 12, 20, 232))
                painter.drawRoundedRect(d_rect, 9.0, 9.0)
                painter.setPen(QColor("#A7F3D0"))
                painter.drawText(d_rect, Qt.AlignmentFlag.AlignCenter, d_txt)

        # 3) PrtScr 局内足迹轨迹（半透明天蓝连线 + 历史航点）+ 60° 视野扇形锥 + 雷达脉冲光环 + 朝向箭头
        if len(self._player_trail_uv) >= 2:
            trail_pen = QPen(QColor(56, 189, 248, 185), 2.2, Qt.PenStyle.SolidLine)
            painter.setPen(trail_pen)
            pts = [self._uv_to_widget(u, v) for u, v in self._player_trail_uv]
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])
            painter.setPen(QPen(QColor("#080C14"), 1.2))
            painter.setBrush(QColor(56, 189, 248, 220))
            for pt_old in pts[:-1]:
                painter.drawEllipse(pt_old, 3.2, 3.2)

        if self._player_pos_uv is not None:
            p_pt = self._uv_to_widget(*self._player_pos_uv)
            self._paint_player_radar(painter, p_pt, self._player_heading_deg)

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

        # 9) 旋转指北针（右上角）与极简底角缩放/图源胶囊
        if not self._hud_compact:
            if self._north_arrow_deg is not None:
                self._paint_compass_rose(painter, QPointF(self.width() - 32.0, 32.0), self._north_arrow_deg, font_family)

            hint_font = QFont(font_family)
            hint_font.setPixelSize(10)
            painter.setFont(hint_font)

            zoom_pct = f"{int(round(self._scale * 100))}%"
            z_rect = QRectF(12, self.height() - 28, 52, 20)
            painter.setPen(QPen(QColor(148, 163, 184, 55), 1.0))
            painter.setBrush(QColor(13, 19, 33, 215))
            painter.drawRoundedRect(z_rect, 10, 10)
            painter.setPen(QColor("#FDE68A"))
            painter.drawText(z_rect, Qt.AlignmentFlag.AlignCenter, zoom_pct)

            credit = f"{self._source_credit} · 滚轮缩放 / 右键放钉 / M小地图 / Esc隐藏"
            fm = painter.fontMetrics()
            cw = min(self.width() - 96.0, fm.horizontalAdvance(credit) + 18.0)
            c_rect = QRectF(max(72.0, self.width() - cw - 22.0), self.height() - 28, cw, 20)
            painter.setPen(QPen(QColor(148, 163, 184, 40), 1.0))
            painter.setBrush(QColor(13, 19, 33, 205))
            painter.drawRoundedRect(c_rect, 10, 10)
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(c_rect, Qt.AlignmentFlag.AlignCenter, credit)
        painter.end()

    def _paint_player_radar(self, painter: QPainter, center: QPointF, heading_deg: float) -> None:
        # 60° 柔和绿色雷达视野扇形锥（0°=正上方，Qt drawPie 0°=正右、逆时针，需要转换）
        cone_r = 56.0 if not self._hud_compact else 40.0
        qt_center_deg = 90.0 - heading_deg
        start_deg = qt_center_deg - 30.0
        grad = QRadialGradient(center, cone_r)
        grad.setColorAt(0.0, QColor(34, 197, 94, 130))
        grad.setColorAt(0.7, QColor(34, 197, 94, 48))
        grad.setColorAt(1.0, QColor(34, 197, 94, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(grad))
        pie_rect = QRectF(center.x() - cone_r, center.y() - cone_r, cone_r * 2.0, cone_r * 2.0)
        painter.drawPie(pie_rect, int(round(start_deg * 16)), int(round(60.0 * 16)))

        # 外圈柔和雷达脉冲环
        painter.setPen(QPen(QColor(74, 222, 128, 225), 1.8))
        painter.setBrush(QColor(34, 197, 94, 45))
        painter.drawEllipse(center, 13.5, 13.5)

        # 高对比朝向箭头
        rad = math.radians(heading_deg)
        sin_a, cos_a = math.sin(rad), math.cos(rad)

        def _rot(lx: float, ly: float) -> QPointF:
            return QPointF(
                center.x() + lx * cos_a - ly * sin_a,
                center.y() + lx * sin_a + ly * cos_a,
            )

        arrow = QPolygonF([_rot(0, -11.5), _rot(7.2, 8.0), _rot(0, 3.8), _rot(-7.2, 8.0)])
        painter.setPen(QPen(QColor("#F0FDF4"), 1.4))
        painter.setBrush(QColor("#22C55E"))
        painter.drawPolygon(arrow)

    def _paint_tactical_pois(self, painter: QPainter, font_family: str) -> None:
        pin_font = QFont(font_family)
        pin_font.setPixelSize(9)
        pin_font.setBold(True)
        lbl_font = QFont(font_family)
        lbl_font.setPixelSize(9 if self._hud_compact else 10)
        lbl_font.setBold(True)

        occupied_rects: list[QRectF] = []
        # 将玩家自身雷达图标区设为标签禁入区，防止撤离点文字挡住玩家朝向箭头
        if self._player_pos_uv is not None:
            pp = self._uv_to_widget(*self._player_pos_uv)
            occupied_rects.append(QRectF(pp.x() - 28.0, pp.y() - 28.0, 56.0, 56.0))
        # 优先画危险/转场，再画拉闸/BTR，最后画 PMC/Scav 撤离点置于最顶层
        order = {"hazard": 0, "transit": 1, "btr": 2, "switch": 3, "scav_extract": 4, "pmc_extract": 5}
        visible = [p for p in self._pois if p.poi.kind in self._visible_poi_kinds]
        visible.sort(key=lambda item: order.get(item.poi.kind, 1))

        # 画面内优先显示 PMC/开关/BTR 标签，避免低缩放文字挤成一团
        show_all_labels = (self._scale >= self._fit_scale * 1.45) and (not self._hud_compact)

        for item in visible:
            pt = self._uv_to_widget(item.u, item.v)
            if not (-20 <= pt.x() <= self.width() + 20 and -20 <= pt.y() <= self.height() + 20):
                continue
            _lbl_k, hex_col, glyph, _def = POI_LAYER_STYLES.get(item.poi.kind, ("点位", "#94A3B8", "●", True))
            col = QColor(hex_col)
            is_hover = item is self._hovered_poi

            if item.poi.kind == "hazard":
                r = 7.5 if is_hover else 6.0
                painter.setPen(QPen(QColor(239, 68, 68, 210), 1.4))
                painter.setBrush(QColor(239, 68, 68, 70))
                painter.drawEllipse(pt, r, r)
                painter.setFont(pin_font)
                painter.setPen(QColor("#FCA5A5"))
                painter.drawText(QRectF(pt.x() - r, pt.y() - r, r * 2, r * 2), Qt.AlignmentFlag.AlignCenter, "!")
                continue

            r = 8.5 if is_hover else (6.5 if not self._hud_compact else 5.0)
            # 外圈微光
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), 85 if is_hover else 45))
            painter.drawEllipse(pt, r + 3.5, r + 3.5)

            painter.setPen(QPen(QColor("#080C14"), 1.6))
            painter.setBrush(col)
            painter.drawEllipse(pt, r, r)
            self._paint_poi_vector_glyph(painter, pt, r, item.poi.kind, pin_font)

            if self._hud_compact:
                # 小地图仅显示 PMC 撤离点简短标签防挡视野
                if item.poi.kind != "pmc_extract":
                    continue
            elif not show_all_labels and item.poi.kind not in ("pmc_extract", "switch", "btr"):
                continue

            painter.setFont(lbl_font)
            fm = painter.fontMetrics()
            txt = item.poi.name
            if len(txt) > 10 and not is_hover:
                txt = txt[:9] + "…"
            tw = fm.horizontalAdvance(txt) + 10.0
            th = 17.0
            cand = QRectF(pt.x() + r + 4.0, pt.y() - th * 0.5, tw, th)
            if cand.right() > self.width() - 8:
                cand.moveLeft(pt.x() - r - 4.0 - tw)
            if (not is_hover) and any(cand.intersects(oc) for oc in occupied_rects):
                continue
            occupied_rects.append(cand)
            painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 170), 1.0))
            painter.setBrush(QColor(8, 12, 20, 215))
            painter.drawRoundedRect(cand, 4.0, 4.0)
            painter.setPen(QColor("#F8FAFC") if is_hover else col)
            painter.drawText(cand, Qt.AlignmentFlag.AlignCenter, txt)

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
        lines = [f"{poi.name}", f"类型：{kind_lbl}"]
        if poi.detail:
            lines.append(f"说明：{poi.detail}")
        if self._player_world_xz is not None:
            dist = math.hypot(poi.x - self._player_world_xz[0], poi.z - self._player_world_xz[1])
            lines.append(f"距当前位置：约 {int(round(dist))} 米")

        tf = QFont(font_family)
        tf.setPixelSize(11)
        tf.setBold(True)
        sf = QFont(font_family)
        sf.setPixelSize(10)
        painter.setFont(tf)
        w0 = painter.fontMetrics().horizontalAdvance(lines[0])
        painter.setFont(sf)
        w_rest = max((painter.fontMetrics().horizontalAdvance(s) for s in lines[1:]), default=0)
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
QWidget#MapViewerRoot {
    background-color: #080C14;
    border: 1px solid #263348;
    border-radius: 10px;
}
QWidget#MapTitleBar {
    background-color: #0D1321;
    border-bottom: 1px solid #1E293B;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
}
QWidget#MapHudBanner {
    background-color: rgba(13, 19, 33, 235);
    border-bottom: 1px solid #22C55E;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}
QFrame#ControlDrawer {
    background-color: #0B1120;
    border-right: 1px solid #1E293B;
}
QFrame#DrawerCard {
    background-color: #111827;
    border: 1px solid #1F2937;
    border-radius: 8px;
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
QLabel#SectionTitle {
    color: #94A3B8;
    font-size: 11px;
    font-weight: bold;
}
QComboBox {
    background-color: #111827;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 10px;
    min-height: 22px;
    font-size: 12px;
    font-weight: bold;
}
QComboBox:hover {
    border-color: #64748B;
}
QComboBox::drop-down {
    border: none;
    width: 18px;
}
QComboBox QAbstractItemView {
    background-color: #0F172A;
    color: #F1F5F9;
    selection-background-color: #B45309;
    selection-color: #FFFFFF;
    border: 1px solid #475569;
    outline: none;
}
QPushButton {
    background-color: #162033;
    color: #CBD5E1;
    border: 1px solid #273549;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #1E2D45;
    color: #F8FAFC;
    border-color: #475569;
}
QPushButton:checked {
    background-color: #14532D;
    color: #BBF7D0;
    border-color: #22C55E;
}
QPushButton[seg="true"] {
    border-radius: 6px;
    padding: 4px 11px;
    background-color: #111827;
    color: #94A3B8;
    border: 1px solid #243044;
}
QPushButton[seg="true"]:checked {
    background-color: #78350F;
    color: #FEF08A;
    border: 1px solid #F59E0B;
}
QPushButton[floorPill="true"] {
    padding: 3px 8px;
    font-size: 11px;
    background-color: #0F172A;
    color: #94A3B8;
    border: 1px solid #263348;
    border-radius: 5px;
}
QPushButton[floorPill="true"]:checked {
    background-color: #1E3A5F;
    color: #7DD3FC;
    border-color: #38BDF8;
}
QPushButton[layerChip="true"] {
    padding: 4px 6px;
    font-size: 11px;
    background-color: #0F172A;
    color: #64748B;
    border: 1px solid #1E293B;
    border-radius: 6px;
    text-align: left;
}
QPushButton[layerChip="true"]:checked {
    background-color: #17253B;
    color: #F8FAFC;
    border-color: #475569;
}
QPushButton#HudMiniBtn {
    background-color: #1E293B;
    color: #7DD3FC;
    border-color: #0369A1;
}
QPushButton#HudMiniBtn:hover {
    background-color: #0C4A6E;
    color: #E0F2FE;
}
QPushButton#MapCloseBtn {
    background-color: transparent;
    border: 1px solid transparent;
    color: #94A3B8;
    font-size: 13px;
    padding: 3px 8px;
}
QPushButton#MapCloseBtn:hover {
    background-color: #7F1D1D;
    color: #FEE2E2;
    border-color: #B91C1C;
}
QPushButton#FloatZoomBtn {
    background-color: rgba(13, 19, 33, 220);
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 2px 7px;
    font-size: 12px;
}
QPushButton#FloatZoomBtn:hover {
    background-color: #1E293B;
    border-color: #F59E0B;
    color: #FEF08A;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #1E293B;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #F59E0B;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #FDE68A;
    border: 1px solid #B45309;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QScrollArea {
    background: transparent;
    border: none;
}
QScrollBar:vertical {
    background: #0B1120;
    width: 6px;
    margin: 2px 1px 2px 0px;
    border: none;
}
QScrollBar::handle:vertical {
    background: #334155;
    min-height: 28px;
    border-radius: 3px;
}
QScrollBar::handle:vertical:hover {
    background: #64748B;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
    background: none;
    border: none;
}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
}
"""


class MapViewerWindow(QWidget):
    """高颜值双模式局内中文战术地图窗（零校准 2D 卫星/矢量图 + 项目 3D/全物资图秒切 + 自动跟图）。"""

    _tactical_loaded = Signal(int, object, str)  # (req_id, TacticalMapBundle | None, err_msg)
    _tactical_progress = Signal(int, str)  # (req_id, progress_text)
    _pois_loaded = Signal(object)  # dict[str, list[TacticalPoi]]

    def __init__(
        self,
        map_cfg: MapConfig,
        state_file: Path | None = None,
        on_maps_dir_changed: Callable[[str], None] | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self._cfg = map_cfg
        self._state_file = state_file
        self._on_maps_dir_changed = on_maps_dir_changed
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
        self._pois_by_map: dict[str, list[TacticalPoi]] = {}
        self._pois_fetch_started: bool = False
        self._visible_poi_kinds: set[str] = {k for k, v in POI_LAYER_STYLES.items() if v[3]}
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
        self._cal_target_points: int = 2
        self._cal_world_pts: list[tuple[float, float]] = []
        self._cal_uv_pts: list[tuple[float, float]] = []
        self._cal_pending_world: tuple[float, float] | None = None
        # 向后兼容属性（供单测与外部检查）
        self._cal_p1_world: tuple[float, float] | None = None
        self._cal_p1_uv: tuple[float, float] | None = None

        # 官方纯文本日志进局自动切图监听器
        self._log_watcher = EftLogMapWatcher(map_cfg.logs_dir)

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

        # 截屏坐标轮询（650ms）与官方日志自动切图轮询（1800ms）
        self._ss_poll_timer = QTimer(self)
        self._ss_poll_timer.setInterval(650)
        self._ss_poll_timer.timeout.connect(self._poll_tarkov_screenshots)

        self._log_poll_timer = QTimer(self)
        self._log_poll_timer.setInterval(1800)
        self._log_poll_timer.timeout.connect(self._poll_eft_logs)

        self._load_ui_state()
        self.setWindowOpacity(max(0.35, min(1.0, float(self._cfg.opacity))))
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(int(round(max(0.35, min(1.0, float(self._cfg.opacity))) * 100)))
        self._opacity_slider.blockSignals(False)

        # 同步加载本地目录与已落盘的 POI 缓存（零网络阻塞，保证测试与离线秒开）
        self._load_cached_pois_only()
        self.reload_catalog()

        # 真实运行环境下默认开启自动追踪与官方日志跟图；offscreen 单测环境避免隐式后台线程干扰
        is_offscreen = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
        if not is_offscreen:
            if self._cfg.auto_track_screenshots:
                self._track_btn.setChecked(True)
            if self._cfg.auto_switch_from_logs:
                self._log_poll_timer.start()
        else:
            # offscreen 测试中如本地目录已加载地图，保持立即可操作，测试显式调用 set_view_mode("tactical") 可测 2D 战术引擎
            if self._categories:
                self._set_mode_ui_state("local")

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(1, 1, 1, 1)
        root_layout.setSpacing(0)

        # 小地图穿透锁窗极简顶部条（仅 HUD 锁窗态显示）
        self._hud_banner = QWidget(self)
        self._hud_banner.setObjectName("MapHudBanner")
        hb_lay = QHBoxLayout(self._hud_banner)
        hb_lay.setContentsMargins(10, 4, 10, 4)
        self._hud_banner_lbl = QLabel("", self._hud_banner)
        self._hud_banner_lbl.setStyleSheet("color: #A7F3D0; font-size: 11px; font-weight: bold;")
        hb_lay.addWidget(self._hud_banner_lbl)
        self._hud_banner.setVisible(False)
        root_layout.addWidget(self._hud_banner)

        # Row 1: 极简单行悬浮感顶栏（告别双排大灰按钮！）
        self._title_bar = QWidget(self)
        self._title_bar.setObjectName("MapTitleBar")
        self._title_bar.setFixedHeight(44)
        tb = QHBoxLayout(self._title_bar)
        tb.setContentsMargins(12, 0, 10, 0)
        tb.setSpacing(8)

        self._title_label = QLabel(self._format_title(), self._title_bar)
        self._title_label.setObjectName("MapBrandTitle")
        tb.addWidget(self._title_label)

        self._map_selector = QComboBox(self._title_bar)
        self._map_selector.setFixedHeight(28)
        self._map_selector.setMinimumWidth(144)
        self._map_selector.setMaximumWidth(190)
        self._map_selector.currentIndexChanged.connect(self._on_map_selector_changed)
        tb.addWidget(self._map_selector)

        # 分段模式切换胶囊：2D 战术图 (免校准)  |  3D / 物资图
        seg_box = QWidget(self._title_bar)
        seg_lay = QHBoxLayout(seg_box)
        seg_lay.setContentsMargins(0, 0, 0, 0)
        seg_lay.setSpacing(4)
        self._mode_2d_btn = QPushButton("2D 战术图 (免校准)", seg_box)
        self._mode_2d_btn.setProperty("seg", True)
        self._mode_2d_btn.setFixedHeight(28)
        self._mode_2d_btn.setCheckable(True)
        self._mode_2d_btn.setToolTip("tarkov.dev 高清卫星/矢量 2D 底图：零校准开箱自动定位 + 官方中文撤离点图层")
        self._mode_2d_btn.clicked.connect(lambda: self.set_view_mode("tactical"))
        seg_lay.addWidget(self._mode_2d_btn)

        self._mode_local_btn = QPushButton("3D / 物资图", seg_box)
        self._mode_local_btn.setProperty("seg", True)
        self._mode_local_btn.setFixedHeight(28)
        self._mode_local_btn.setCheckable(True)
        self._mode_local_btn.setToolTip("切换到项目内置 44 张 takefu.cn 3D 写实图与全物资标注图")
        self._mode_local_btn.clicked.connect(lambda: self.set_view_mode("local"))
        seg_lay.addWidget(self._mode_local_btn)
        tb.addWidget(seg_box)

        self._auto_log_badge = QLabel("", self._title_bar)
        self._auto_log_badge.setFixedHeight(24)
        self._auto_log_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._auto_log_badge.setStyleSheet(
            "color: #34D399; font-size: 11px; font-weight: bold; padding: 0px 10px; "
            "background-color: rgba(20, 83, 45, 130); border: 1px solid #166534; border-radius: 12px;"
        )
        self._auto_log_badge.setVisible(False)
        tb.addWidget(self._auto_log_badge)

        tb.addStretch(1)

        self._drawer_btn = QPushButton("图层", self._title_bar)
        self._drawer_btn.setFixedHeight(28)
        self._drawer_btn.setCheckable(True)
        self._drawer_btn.setChecked(True)
        self._drawer_btn.setToolTip("展开/收起左侧楼层、点位图层与撤离速查抽屉")
        self._drawer_btn.toggled.connect(self._on_toggle_drawer)
        tb.addWidget(self._drawer_btn)

        self._track_btn = QPushButton("自动定位", self._title_bar)
        self._track_btn.setFixedHeight(28)
        self._track_btn.setCheckable(True)
        self._track_btn.setToolTip(
            "监听官方 PrtScr 截屏坐标自动绘制玩家位置与朝向视野锥（100% 合规，2D 战术图免校准）"
        )
        self._track_btn.toggled.connect(self._on_toggle_tracking)
        tb.addWidget(self._track_btn)

        self._hud_btn = QPushButton("小地图 (M)", self._title_bar)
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
        cw_lay.addWidget(self._canvas, 1)

        # 底部极细状态与缩放控制条（保留 QSizeGrip 自由拖放缩放）
        self._bottom_grip_widget = QWidget(canvas_wrap)
        self._bottom_grip_widget.setStyleSheet("background-color: #0A0F1A; border-top: 1px solid #162033;")
        bg_lay = QHBoxLayout(self._bottom_grip_widget)
        bg_lay.setContentsMargins(10, 3, 6, 3)
        bg_lay.setSpacing(6)

        self._nearest_lbl = QLabel("提示：局内按 PrtScr 刷新位置与视野扇形（可改绑至鼠标侧键）", self._bottom_grip_widget)
        self._nearest_lbl.setStyleSheet("color: #94A3B8; font-size: 11px;")
        bg_lay.addWidget(self._nearest_lbl, 1)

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

        fit_btn = QPushButton("适应", self._bottom_grip_widget)
        fit_btn.setObjectName("FloatZoomBtn")
        fit_btn.clicked.connect(lambda: self._canvas.fit_to_view())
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
        drawer.setFixedWidth(244)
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

        # 卡片 1：2D 战术图专属（楼层 + 官方点位图层）
        self._tactical_panel = QFrame(inner)
        self._tactical_panel.setObjectName("DrawerCard")
        tp_lay = QVBoxLayout(self._tactical_panel)
        tp_lay.setContentsMargins(10, 9, 10, 10)
        tp_lay.setSpacing(8)

        fl_hdr = QLabel("楼层切换", self._tactical_panel)
        fl_hdr.setObjectName("SectionTitle")
        tp_lay.addWidget(fl_hdr)

        self._floor_container = QWidget(self._tactical_panel)
        self._floor_grid = QGridLayout(self._floor_container)
        self._floor_grid.setContentsMargins(0, 0, 0, 0)
        self._floor_grid.setSpacing(5)
        tp_lay.addWidget(self._floor_container)

        lyr_hdr = QLabel("官方点位图层（悬停看详情）", self._tactical_panel)
        lyr_hdr.setObjectName("SectionTitle")
        tp_lay.addWidget(lyr_hdr)

        lyr_grid = QGridLayout()
        lyr_grid.setContentsMargins(0, 0, 0, 0)
        lyr_grid.setSpacing(5)
        for idx, (k, (title_zh, hex_col, glyph, def_on)) in enumerate(POI_LAYER_STYLES.items()):
            btn = QPushButton(f"{glyph} {title_zh}", self._tactical_panel)
            btn.setProperty("layerChip", True)
            btn.setFixedHeight(26)
            btn.setCheckable(True)
            btn.setChecked(def_on)
            btn.setStyleSheet(
                "QPushButton { background-color: #0F172A; color: #64748B; border: 1px solid #1E293B; "
                "border-radius: 6px; padding: 2px 7px; font-size: 11px; font-weight: bold; text-align: left; } "
                f"QPushButton:checked {{ background-color: #17253B; color: {hex_col}; border: 1px solid {hex_col}; }} "
                "QPushButton:hover { background-color: #1E2D45; }"
            )
            btn.toggled.connect(lambda checked, kind=k: self._on_poi_layer_toggled(kind, checked))
            self._layer_buttons[k] = btn
            lyr_grid.addWidget(btn, idx // 2, idx % 2)
        tp_lay.addLayout(lyr_grid)
        lay.addWidget(self._tactical_panel)

        # 卡片 2：项目本地 3D / 全物资图专属（版本选择 + 2点/4点校准 + 目录）
        self._local_panel = QFrame(inner)
        self._local_panel.setObjectName("DrawerCard")
        lp_lay = QVBoxLayout(self._local_panel)
        lp_lay.setContentsMargins(10, 9, 10, 10)
        lp_lay.setSpacing(7)

        ver_hdr = QLabel("3D / 全物资中文图版本 (takefu.cn)", self._local_panel)
        ver_hdr.setObjectName("SectionTitle")
        lp_lay.addWidget(ver_hdr)

        self._variant_combo = QComboBox(self._local_panel)
        self._variant_combo.currentIndexChanged.connect(self._on_variant_selected)
        lp_lay.addWidget(self._variant_combo)

        cal_row = QHBoxLayout()
        cal_row.setSpacing(6)
        self._cal_btn = QPushButton("2点校准", self._local_panel)
        self._cal_btn.setCheckable(True)
        self._cal_btn.setToolTip("2D 社区图两步校准（按两次 PrtScr 并点击地图，永久保存）")
        self._cal_btn.toggled.connect(self._on_toggle_calibration)
        cal_row.addWidget(self._cal_btn, 1)

        self._cal4_btn = QPushButton("3D四点校准", self._local_panel)
        self._cal4_btn.setCheckable(True)
        self._cal4_btn.setToolTip("3D 斜视角地图四点透视单应性校准（按四次 PrtScr 并点击地图）")
        self._cal4_btn.toggled.connect(self._on_toggle_calibration_4pt)
        cal_row.addWidget(self._cal4_btn, 1)
        lp_lay.addLayout(cal_row)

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

        mk_hdr = QLabel("右键战术标点（右键放钉 / 删钉）", tool_card)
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
        self._opacity_slider.setRange(35, 100)
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)
        op_row.addWidget(self._opacity_slider, 1)
        tc_lay.addLayout(op_row)
        lay.addWidget(tool_card)

        # 卡片 4：本图撤离点与 BOSS 速查要点（折叠按钮保持兼容 `_extract_btn` / `_extract_content`）
        ex_card = QFrame(inner)
        ex_card.setObjectName("DrawerCard")
        ex_lay = QVBoxLayout(ex_card)
        ex_lay.setContentsMargins(10, 9, 10, 10)
        ex_lay.setSpacing(6)

        self._extract_btn = QPushButton("本图撤离点与 BOSS 速查", ex_card)
        self._extract_btn.setCheckable(True)
        self._extract_btn.setChecked(True)
        self._extract_btn.toggled.connect(self._on_toggle_extract_sidebar)
        ex_lay.addWidget(self._extract_btn)

        self._extract_content = QLabel("", ex_card)
        self._extract_content.setWordWrap(True)
        self._extract_content.setTextFormat(Qt.TextFormat.RichText)
        self._extract_content.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._extract_content.setStyleSheet("color: #CBD5E1; font-size: 11px; line-height: 1.4;")
        ex_lay.addWidget(self._extract_content)
        lay.addWidget(ex_card)

        lay.addStretch(1)
        scroll.setWidget(inner)
        outer_lay.addWidget(scroll, 1)
        return drawer

    def _format_title(self) -> str:
        hk = (self._cfg.hotkey or "").strip().upper()
        return f"战术地图 ({hk})" if hk else "战术地图"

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
            self._load_tactical_for_current_category(floor_key="main")
        else:
            self._canvas.set_tactical_pois([])
            self._canvas.set_north_arrow_deg(None)
            self._canvas.set_source_credit("图源: takefu.cn（本地 3D / 全物资图）")
            self._display_local_category(self._current_category)
        self._save_ui_state()

    def set_hud_locked(self, locked: bool) -> None:
        """切换「无边框圆角雷达小地图穿透锁窗」与「完整交互战术地图」模式。"""
        locked = bool(locked)
        if locked == self._hud_locked:
            return
        self._hud_locked = locked
        if locked:
            self._normal_geometry = QRect(self.geometry())
            if self._cal_stage > 0:
                self._cancel_calibration()
            self._title_bar.setVisible(False)
            self._drawer.setVisible(False)
            self._bottom_grip_widget.setVisible(False)
            self._update_hud_banner_text()
            self._hud_banner.setVisible(True)
            self._canvas.set_hud_compact(True)

            scr = self.screen() or QGuiApplication.primaryScreen()
            hud_w, hud_h = 396, 332
            if scr is not None:
                av = scr.availableGeometry()
                self.setGeometry(av.right() - hud_w - 16, av.top() + 16, hud_w, hud_h)
            else:
                self.resize(hud_w, hud_h)
            self.setWindowOpacity(min(self._opacity_slider.value() / 100.0, 0.80))
            self._set_click_through(True)
            self._canvas.fit_to_view()
            QTimer.singleShot(0, self._refit_after_hud_toggle)
        else:
            self._set_click_through(False)
            self._hud_banner.setVisible(False)
            self._title_bar.setVisible(True)
            self._drawer.setVisible(self._drawer_btn.isChecked())
            self._bottom_grip_widget.setVisible(True)
            self._canvas.set_hud_compact(False)
            if self._normal_geometry is not None and self._normal_geometry.width() >= 480:
                self.setGeometry(self._normal_geometry)
            self.setWindowOpacity(self._opacity_slider.value() / 100.0)
            self._canvas.fit_to_view()
            QTimer.singleShot(0, self._canvas.fit_to_view)

    def _refit_after_hud_toggle(self) -> None:
        if self._hud_locked and self._canvas._player_pos_uv is not None:
            self._canvas.fit_to_view()
            self._canvas.zoom_by(1.65)
            self._canvas.center_on_uv(*self._canvas._player_pos_uv)
        else:
            self._canvas.fit_to_view()

    def _update_hud_banner_text(self) -> None:
        hk = (self._cfg.hotkey or "F4").strip().upper()
        near_s = ""
        if self._canvas._nearest_extract is not None:
            np_item, dist = self._canvas._nearest_extract
            near_s = f" · 最近: {np_item.poi.name} {int(round(dist))}m"
        self._hud_banner_lbl.setText(f"● {self._current_category}{near_s} · 按 {hk} 解锁")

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
            ws_ex_transparent = 0x00000020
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

    def _on_poi_layer_toggled(self, kind: str, checked: bool) -> None:
        if checked:
            self._visible_poi_kinds.add(kind)
        else:
            self._visible_poi_kinds.discard(kind)
        self._canvas.set_visible_poi_kinds(self._visible_poi_kinds)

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
        self._player_trail_uv.clear()
        self._canvas.set_markers([])
        self._canvas.set_player_state(None, 0.0, [], world_xz=None, nearest_extract=None)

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
        for idx, fl in enumerate(spec.floors):
            btn = QPushButton(fl.label_zh, self._floor_container)
            btn.setProperty("floorPill", True)
            btn.setFixedHeight(25)
            btn.setCheckable(True)
            btn.setChecked(fl.key == self._active_floor_key)
            btn.clicked.connect(lambda _c=False, fk=fl.key: self._select_floor(fk))
            self._floor_buttons[fl.key] = btn
            self._floor_grid.addWidget(btn, idx // 2, idx % 2)

    def _select_floor(self, floor_key: str) -> None:
        if floor_key == self._active_floor_key and self._current_bundle is not None:
            for k, btn in self._floor_buttons.items():
                btn.setChecked(k == floor_key)
            return
        self._active_floor_key = floor_key
        for k, btn in self._floor_buttons.items():
            btn.setChecked(k == floor_key)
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
        self._active_floor_key = floor_key
        self._rebuild_floor_pills(spec)
        self._canvas.set_north_arrow_deg(spec.north_arrow_deg())
        self._canvas.set_source_credit(f"tarkov.dev 开源 2D 战术图 · {spec.display_name_zh}")
        self._canvas.set_markers(self._markers_by_map.get(f"tactical:{spec.key}", []))

        # 先检查本地磁盘是否已有缓存（命中则 <30ms 零延迟同步加载！）
        cached = self._try_load_cached_bundle_sync(spec, floor_key)
        if cached is not None:
            self._apply_tactical_bundle(cached, preserve_view=preserve_view)
            self._ensure_pois_async()
            return

        # 异步后台拉取瓦片/SVG（绝不阻塞 Qt 界面线程）
        self._tactical_req_seq += 1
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

    def _on_tactical_progress(self, req_id: int, text: str) -> None:
        if req_id == self._tactical_req_seq and self._view_mode == "tactical":
            self._canvas.set_loading_message(text)

    def _on_tactical_bundle_ready(self, req_id: int, bundle: object, err_msg: str) -> None:
        if req_id != self._tactical_req_seq or self._view_mode != "tactical":
            return
        if isinstance(bundle, TacticalMapBundle):
            self._apply_tactical_bundle(bundle, preserve_view=False)
        else:
            self._canvas.set_loading_message("")
            self._canvas.set_banner_text(f"! 2D 在线底图暂不可用（{err_msg[:40]}），已自动回退本地图")
            self._set_mode_ui_state("local")
            self._display_local_category(self._current_category)

    def _apply_tactical_bundle(self, bundle: TacticalMapBundle, *, preserve_view: bool = False) -> None:
        self._current_bundle = bundle
        self._canvas.load_image(
            bundle.image_path,
            title=bundle.spec.display_name_zh,
            preserve_view=preserve_view,
        )
        self._refresh_canvas_pois_for_bundle()
        if self._last_coord is not None:
            # 切楼层/重载后立即重绘最新玩家位置
            self._reproject_last_coord_on_tactical(preserve_banner=True)
        elif self._tracking_enabled:
            self._canvas.set_banner_text(
                f"● {bundle.spec.category_zh} 免校准已就绪 · 局内按 PrtScr 直接显示位置、视野扇形与最近撤离点"
            )

    def _load_cached_pois_only(self) -> None:
        cache_file = self._tactical_cache_dir / "tactical_pois_zh.json"
        if not cache_file.exists():
            return
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("maps"), dict):
                from tkf_price.overlay.tactical_maps import _deserialize_pois

                self._pois_by_map = _deserialize_pois(raw["maps"])
        except Exception:
            pass

    def _ensure_pois_async(self) -> None:
        if self._pois_by_map or self._pois_fetch_started:
            return
        self._pois_fetch_started = True

        def _job() -> None:
            pois = load_or_fetch_tactical_pois(self._tactical_cache_dir)
            self._pois_loaded.emit(pois)

        threading.Thread(target=_job, daemon=True).start()

    def _on_pois_loaded(self, pois: object) -> None:
        if isinstance(pois, dict) and pois:
            self._pois_by_map = pois
            if self._view_mode == "tactical" and self._current_bundle is not None:
                self._refresh_canvas_pois_for_bundle()

    def _refresh_canvas_pois_for_bundle(self) -> None:
        bundle = self._current_bundle
        if bundle is None or self._view_mode != "tactical":
            self._canvas.set_tactical_pois([])
            return
        raw_pois = self._pois_by_map.get(bundle.spec.key, [])
        projected: list[_ProjectedPoi] = []
        for p in raw_pois:
            u, v = bundle.spec.world_to_uv(p.x, p.z, crop_crs=bundle.crop_crs)
            if -0.05 <= u <= 1.05 and -0.05 <= v <= 1.05:
                projected.append(_ProjectedPoi(poi=p, u=u, v=v))
        nearest_pair = None
        if self._last_coord is not None and raw_pois:
            nr = find_nearest_extract(raw_pois, self._last_coord.x, self._last_coord.z, prefer_pmc=True)
            if nr is not None:
                np_poi, dist = nr
                nu, nv = bundle.spec.world_to_uv(np_poi.x, np_poi.z, crop_crs=bundle.crop_crs)
                nearest_pair = (_ProjectedPoi(poi=np_poi, u=nu, v=nv), dist)
        self._canvas.set_tactical_pois(projected, nearest_extract=nearest_pair)

    # ==================== 官方日志自动切图 + PrtScr 截屏坐标定位 ====================

    def _poll_eft_logs(self) -> None:
        if not self._cfg.auto_switch_from_logs:
            return
        ev = self._log_watcher.poll()
        if ev is None:
            return
        target_cat = ev.spec.category_zh
        self._auto_log_badge.setText(f"● 自动跟图: {target_cat}")
        self._auto_log_badge.setVisible(True)
        if target_cat != self._current_category:
            logger.info("检测到官方日志进入新战局地图: %s (%s)", target_cat, ev.raw_token)
            self._player_trail_uv.clear()
            self._last_coord = None
            self.select_category(target_cat)

    def _on_toggle_tracking(self, enabled: bool) -> None:
        self._tracking_enabled = bool(enabled)
        if self._tracking_enabled:
            self._prime_screenshot_watermark()
            self._ss_poll_timer.start()
            if self._view_mode == "tactical" and self._current_bundle is not None:
                self._canvas.set_banner_text(
                    f"● {self._current_bundle.spec.category_zh} 免校准定位已开启：局内按 PrtScr 自动标位与绘制视野"
                )
            else:
                key = self._current_map_key()
                if key in self._calibrations:
                    self._canvas.set_banner_text("● 坐标定位已开启（本图已校准）：游戏内按 PrtScr 即可更新位置")
                else:
                    self._canvas.set_banner_text("● 坐标定位已开启：3D/社区图首次需点左侧「校准」，或切「2D 战术图」免校准")
        else:
            if self._cal_stage == 0:
                self._ss_poll_timer.stop()
                self._canvas.set_banner_text("")

    def _cancel_calibration(self) -> None:
        was_cal = self._cal_stage > 0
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
        self._canvas.set_calibration_mode(False, "", [])
        if was_cal:
            last_pos = self._player_trail_uv[-1] if self._player_trail_uv else None
            self._canvas.set_player_state(last_pos, 0.0, self._player_trail_uv)
        if not self._tracking_enabled:
            self._ss_poll_timer.stop()

    def _start_calibration(self, target_points: int) -> None:
        if self._view_mode != "local":
            self.set_view_mode("local")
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
            f"校准第 1/{self._cal_target_points} 步：在游戏里按一次 PrtScr，再在下方地图上【左键点击】当前位置",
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
        latest_key = (0.0, "")
        if ss_dir.is_dir():
            try:
                for entry in os.scandir(ss_dir):
                    if entry.is_file() and entry.name.lower().endswith((".png", ".jpg")):
                        cur_key = (float(entry.stat().st_mtime), entry.name)
                        if cur_key > latest_key:
                            latest_key = cur_key
            except OSError:
                pass
        self._seen_screenshot_mtime = latest_key[0]
        self._seen_screenshot_name = latest_key[1]

    def _poll_tarkov_screenshots(self) -> None:
        ss_dir = self._cfg.resolved_screenshots_dir()
        if not ss_dir.is_dir():
            return
        seen_key = (float(self._seen_screenshot_mtime), str(self._seen_screenshot_name))
        best_key = seen_key
        newest_path: Path | None = None
        try:
            for entry in os.scandir(ss_dir):
                if not entry.is_file() or not entry.name.lower().endswith((".png", ".jpg")):
                    continue
                cur_key = (float(entry.stat().st_mtime), entry.name)
                if cur_key > best_key:
                    best_key = cur_key
                    newest_path = Path(entry.path)
        except OSError:
            return
        if newest_path is None:
            return
        self._seen_screenshot_mtime = best_key[0]
        self._seen_screenshot_name = best_key[1]
        coord = parse_tarkov_screenshot_coords(newest_path.name)
        if coord is None:
            return
        self.apply_screenshot_coord(coord)
        if self._cfg.auto_clean_screenshots:
            try:
                newest_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _reproject_last_coord_on_tactical(self, *, preserve_banner: bool = False) -> None:
        coord = self._last_coord
        bundle = self._current_bundle
        if coord is None or bundle is None:
            return
        u, v = bundle.spec.world_to_uv(coord.x, coord.z, crop_crs=bundle.crop_crs)
        u, v = max(0.0, min(1.0, u)), max(0.0, min(1.0, v))
        heading = bundle.spec.map_heading_deg(coord.yaw_deg)
        raw_pois = self._pois_by_map.get(bundle.spec.key, [])
        nearest_pair = None
        near_txt = ""
        if raw_pois:
            nr = find_nearest_extract(raw_pois, coord.x, coord.z, prefer_pmc=True)
            if nr is not None:
                np_poi, dist = nr
                nu, nv = bundle.spec.world_to_uv(np_poi.x, np_poi.z, crop_crs=bundle.crop_crs)
                nearest_pair = (_ProjectedPoi(poi=np_poi, u=nu, v=nv), dist)
                near_txt = f" · 最近撤离: {np_poi.name} ({int(round(dist))}m)"
        self._canvas.set_player_state(
            (u, v),
            heading,
            self._player_trail_uv,
            world_xz=(coord.x, coord.z),
            nearest_extract=nearest_pair,
            center_on_player=self._hud_locked,
        )
        compass = _compass_label(coord.yaw_deg)
        det_fl = bundle.spec.detect_floor_key(coord.y)
        fl_obj = next((f for f in bundle.spec.floors if f.key == det_fl), None)
        fl_tip = f" · {fl_obj.label_zh}" if fl_obj and len(bundle.spec.floors) > 1 else ""
        self._nearest_lbl.setText(
            f"● 朝向 {compass} ({coord.yaw_deg:.0f}°) · 海拔 {coord.y:.1f}m{fl_tip}{near_txt}"
        )
        if self._hud_locked:
            self._update_hud_banner_text()
        if not preserve_banner:
            self._canvas.set_banner_text(
                f"● 位置已更新 · 朝向 {compass}{fl_tip}{near_txt}"
            )

    def apply_screenshot_coord(self, coord: ScreenshotCoord, *, preserve_banner: bool = False) -> None:
        """处理一次新解析的官方 PrtScr 坐标（2D 战术图零校准直落；本地 3D/社区图走已保存校准）。"""
        self._last_coord = coord
        if self._cal_stage > 0:
            self._cal_pending_world = (coord.x, coord.z)
            self._canvas.set_banner_text(
                f"已收到点 {self._cal_stage}/{self._cal_target_points} 坐标 ({coord.x:.1f}, {coord.z:.1f})：请在地图上【左键点击】当前位置！"
            )
            return

        # 模式 1：官方 2D 战术图 — 零校准直接精确落点！
        if self._view_mode == "tactical" and self._current_bundle is not None:
            bundle = self._current_bundle
            u, v = bundle.spec.world_to_uv(coord.x, coord.z, crop_crs=bundle.crop_crs)
            u, v = max(0.0, min(1.0, u)), max(0.0, min(1.0, v))
            self._player_trail_uv.append((u, v))
            if len(self._player_trail_uv) > 50:
                self._player_trail_uv = self._player_trail_uv[-50:]
            self._reproject_last_coord_on_tactical(preserve_banner=preserve_banner)
            return

        # 模式 2：本地 3D / 社区图 — 使用已保存的 2 点或 4 点透视校准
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
                    center_on_player=self._hud_locked,
                )
                if not preserve_banner:
                    self._canvas.set_banner_text(
                        f"● 位置已更新 · 朝向 {compass} ({coord.yaw_deg:.0f}°) · 海拔 {coord.y:.1f}m"
                    )
                return
        if not preserve_banner:
            self._canvas.set_banner_text(
                f"● X={coord.x:.1f}, Z={coord.z:.1f}（当前本地图未校准，可切「2D 战术图」免校准或点左侧校准）"
            )

    def _on_calibration_canvas_click(self, u: float, v: float) -> None:
        if self._cal_stage <= 0:
            return
        if self._cal_pending_world is None:
            self._canvas.set_banner_text(
                f"请先在游戏里按第 {self._cal_stage} 次 PrtScr 生成坐标截图，再点击地图！"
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
                f"校准第 {self._cal_stage}/{self._cal_target_points} 步：走到远处新地标后按一次 PrtScr，再点击地图新位置",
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
            self._canvas.set_banner_text("校准点距离过近或共线无法求解，请走远一点重按 PrtScr 再点击！")
            return

        trail_seed = list(self._cal_uv_pts[:-1])
        key = self._current_map_key()
        if key:
            self._calibrations[key] = cal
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
            "● 本图校准完成并已永久保存！此后按 PrtScr 将自动标出你的位置与朝向",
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
        old_dir = self._cfg.resolved_maps_dir()
        old_excl = self._cfg.exclude_from_capture
        self._cfg = map_cfg
        self._title_label.setText(self._format_title())
        self._log_watcher.set_custom_logs_dir(map_cfg.logs_dir)
        op_pct = int(round(max(0.35, min(1.0, float(map_cfg.opacity))) * 100))
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(op_pct)
        self._opacity_slider.blockSignals(False)
        if not self._hud_locked:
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

        # 构建统一的顶部地图下拉（涵盖 10 大官方战术主图 + 本地额外分类如任务指南）
        ordered_cats: list[str] = [m.category_zh for m in TACTICAL_MAPS]
        for c in self._categories:
            if c.name not in ordered_cats:
                ordered_cats.append(c.name)

        self._loading_ui = True
        self._map_selector.clear()
        for cname in ordered_cats:
            spec = get_tactical_map_by_category(cname)
            label = f"● {cname}" if spec is not None else f"◆ {cname}"
            self._map_selector.addItem(label, cname)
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

        # 初始化先填充本地版本列表（若在本地模式或 offscreen 单测则直接渲染本地图）
        if self._view_mode == "local" or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            self._set_mode_ui_state("local")
            self._display_local_category(target_cat)
        else:
            self._set_mode_ui_state("tactical")
            self._populate_local_variant_combo(target_cat)
            cached = self._try_load_cached_bundle_sync(
                get_tactical_map_by_category(target_cat) or TACTICAL_MAPS[2],
                "main",
            )
            if cached is not None:
                self._apply_tactical_bundle(cached)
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
        self._current_category = category_name
        self._sync_map_selector_to_category(category_name)
        self._refresh_extract_sidebar()

        if self._view_mode == "tactical" and entry_index is None and get_tactical_map_by_category(category_name) is not None:
            self._populate_local_variant_combo(category_name)
            self._load_tactical_for_current_category(floor_key="main")
        else:
            if get_tactical_map_by_category(category_name) is None:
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
                f"当前本地目录中未找到「{category_name}」的图片。\n可点击顶部「2D 战术图」直接使用官方高清底图。"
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
        self._canvas.set_tactical_pois([])
        self._canvas.set_north_arrow_deg(None)
        self._canvas.set_source_credit("图源: takefu.cn（本地 3D / 全物资图）")
        if self._canvas.load_image(entry.path, title=entry.title):
            self._last_map_path = str(entry.path)
            self._last_entry_by_cat[entry.category] = str(entry.path)
            key = entry.path.name
            self._canvas.set_markers(self._markers_by_map.get(key, []))
            self._player_trail_uv.clear()
            self._canvas.set_player_state(None, 0.0, [])
            if self._tracking_enabled and self._cal_stage == 0:
                if key in self._calibrations:
                    self._canvas.set_banner_text("● 本图已校准：游戏内按 PrtScr 自动标出当前位置与朝向")
                else:
                    self._canvas.set_banner_text("● 本图未校准：点左侧校准，或切顶部「2D 战术图」零校准使用")
            self._save_ui_state()

    def _on_opacity_changed(self, value: int) -> None:
        self.setWindowOpacity(max(0.35, min(1.0, value / 100.0)))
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
        """切换地图窗状态：若处于小地图穿透锁窗则先解锁回交互模式，否则切换显示/隐藏。"""
        if self.isVisible():
            if self._hud_locked:
                self.set_hud_locked(False)
                self.raise_()
                self.activateWindow()
                return True
            self.hide()
            return False
        self._ensure_on_screen()
        # 首次打开时在真实环境自动检查官方日志并加载高颜值 2D 战术底图
        if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            if self._cfg.auto_switch_from_logs:
                ev = self._log_watcher.poll()
                if ev is not None:
                    self._auto_log_badge.setText(f"● 自动跟图: {ev.spec.category_zh}")
                    self._auto_log_badge.setVisible(True)
                    self._current_category = ev.spec.category_zh
                    self._sync_map_selector_to_category(self._current_category)
                    self._refresh_extract_sidebar()
            if self._view_mode == "tactical" and (
                self._current_bundle is None or self._current_bundle.spec.category_zh != self._current_category
            ):
                self._load_tactical_for_current_category(floor_key="main")
        self.show()
        self._apply_win32_capture_exclusion()
        self.raise_()
        self.activateWindow()
        return True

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
            if isinstance(saved_op, (int, float)) and 0.35 <= float(saved_op) <= 1.0:
                self._cfg.opacity = float(saved_op)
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

    def hideEvent(self, event) -> None:
        if self._hud_locked:
            self.set_hud_locked(False)
        self._save_ui_state()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._ss_poll_timer.stop()
        self._log_poll_timer.stop()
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
