"""快捷键悬浮局内中文战术地图（默认 F4 呼出/隐藏）。

核心能力（100% 纯视觉与官方截屏合规，零读内存/零注入/零抓包）：
1. 内置读取仓库 `maps/` 44 张高清中文地图（来源：takefu.cn），支持滚轮定点缩放、拖拽平移、双击放大还原与目录记忆；
2. 局内小地图 HUD 鼠标穿透锁窗模式：一键缩至角落半透明置顶并穿透鼠标，边跑图开枪边盯撤离点，按 F4 一键恢复交互；
3. 局内交互战术标点：右键放置/删除「当前位置 / 撤离点 / 任务目标 / 危险」彩色图钉，缩放与切小地图自动精准贴合；
4. 10 大主图内置中文撤离点速查侧栏（PMC 常驻 / 条件车撤 / Scav / BOSS 提醒）；
5. 选配官方 `PrtScr` 截屏文件名坐标定位与两步校准（仅解析 `Documents/Escape from Tarkov/Screenshots` 官方截屏文件名中的
   3D 坐标与四元数朝向，自动绘制玩家位置方向箭头与本局移动轨迹）。
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import sys
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QImageReader,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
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
from tkf_price.overlay.in_raid_map import (
    MARKER_STYLES,
    MapCalibration,
    ScreenshotCoord,
    TacticalMarker,
    get_extract_guide,
    parse_tarkov_screenshot_coords,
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


def _compass_label(yaw_deg: float) -> str:
    dirs = ("北 N", "东北 NE", "东 E", "东南 SE", "南 S", "西南 SW", "西 W", "西北 NW")
    idx = int(((yaw_deg % 360.0) + 22.5) // 45.0) % 8
    return dirs[idx]


class _MapCanvas(QWidget):
    """支持缩放平移、右键战术标点、玩家方向箭头轨迹与两点校准的高清地图画布。"""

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
        self._cache_limit = 3
        self._scale = 1.0
        self._fit_scale = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._dragging = False
        self._drag_start = QPointF(0.0, 0.0)
        self._drag_origin = QPointF(0.0, 0.0)
        self._empty_message = "未找到本地地图文件，请点击右上角「目录」选择 maps 文件夹。"
        self._current_title = ""

        # 局内战术叠加层状态
        self._markers: list[TacticalMarker] = []
        self._player_pos_uv: tuple[float, float] | None = None
        self._player_heading_deg: float = 0.0
        self._player_trail_uv: list[tuple[float, float]] = []
        self._calibration_mode: bool = False
        self._banner_text: str = ""
        self._hud_compact: bool = False

    def set_empty_message(self, message: str) -> None:
        self._pixmap = None
        self._current_title = ""
        self._empty_message = message
        self.update()

    def set_markers(self, markers: list[TacticalMarker]) -> None:
        self._markers = list(markers)
        self.update()

    def set_player_state(
        self,
        pos_uv: tuple[float, float] | None,
        heading_deg: float = 0.0,
        trail_uv: list[tuple[float, float]] | None = None,
        *,
        center_on_player: bool = False,
    ) -> None:
        self._player_pos_uv = pos_uv
        self._player_heading_deg = float(heading_deg)
        if trail_uv is not None:
            self._player_trail_uv = list(trail_uv)
        if center_on_player and pos_uv is not None and self._pixmap is not None:
            self.center_on_uv(pos_uv[0], pos_uv[1])
        else:
            self.update()

    def set_calibration_mode(self, enabled: bool, banner_text: str = "") -> None:
        self._calibration_mode = bool(enabled)
        self._banner_text = banner_text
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

    def load_image(self, path: Path, title: str = "") -> bool:
        key = str(path.resolve()) if path.exists() else str(path)
        pix = self._pixmap_cache.get(key)
        if pix is not None:
            self._pixmap_cache.move_to_end(key)
        else:
            # Qt6 默认 QImageReader 内存上限为 256MB，13440×6656 等超大图解码前会直接失败；
            # 放宽解码上限并在像素总数 > 24MP / 长边 > 6144px 时解码阶段平滑等比降采样，既保证 44/44 张 100% 秒开又控内存。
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
            loaded = QPixmap.fromImage(img) if not img.isNull() else QPixmap()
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

    def image_aspect(self) -> float:
        """返回当前地图图片的实际宽高比 (width / height)，供两点校准在等距像素空间求解。"""
        if self._pixmap is None or self._pixmap.isNull() or self._pixmap.height() <= 0:
            return 1.0
        return float(self._pixmap.width()) / float(self._pixmap.height())

    def pixel_distance_uv(self, u1: float, v1: float, u2: float, v2: float) -> float | None:
        """计算两个归一化 UV 坐标在当前缩放画布上的真实屏幕像素距离。"""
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
        pad = 6.0 if self._hud_compact else 16.0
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
                self.rect().adjusted(24, 24, -24, -24),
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

        # 1) 绘制 PrtScr 局内足迹轨迹 + 玩家实时方向箭头
        if len(self._player_trail_uv) >= 2:
            trail_pen = QPen(QColor(34, 197, 94, 185), 2.2, Qt.PenStyle.DashLine)
            painter.setPen(trail_pen)
            pts = [self._uv_to_widget(u, v) for u, v in self._player_trail_uv]
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])

        if self._player_pos_uv is not None:
            p_pt = self._uv_to_widget(*self._player_pos_uv)
            # 外圈柔和雷达脉冲环
            painter.setPen(QPen(QColor(74, 222, 128, 220), 2.0))
            painter.setBrush(QColor(34, 197, 94, 55))
            painter.drawEllipse(p_pt, 14.0, 14.0)
            # 朝向方向箭头（0°=图片正上方，顺时针旋转）
            rad = math.radians(self._player_heading_deg)
            sin_a, cos_a = math.sin(rad), math.cos(rad)

            def _rot(lx: float, ly: float) -> QPointF:
                return QPointF(
                    p_pt.x() + lx * cos_a - ly * sin_a,
                    p_pt.y() + lx * sin_a + ly * cos_a,
                )

            arrow = QPolygonF([_rot(0, -11), _rot(7, 8), _rot(0, 4), _rot(-7, 8)])
            painter.setPen(QPen(QColor("#052E16"), 1.6))
            painter.setBrush(QColor("#22C55E"))
            painter.drawPolygon(arrow)

        # 2) 绘制用户右键放置的战术标点
        pin_font = QFont(font_family)
        pin_font.setPixelSize(10)
        pin_font.setBold(True)
        painter.setFont(pin_font)
        for mk in self._markers:
            m_pt = self._uv_to_widget(mk.u, mk.v)
            _title, hex_col, glyph = MARKER_STYLES.get(mk.kind, ("标记", "#FACC15", "●"))
            col = QColor(hex_col)
            painter.setPen(QPen(QColor("#0B0E14"), 2.0))
            painter.setBrush(col)
            painter.drawEllipse(m_pt, 7.5, 7.5)
            painter.setPen(QColor("#0B0E14"))
            painter.drawText(QRectF(m_pt.x() - 7.5, m_pt.y() - 7.5, 15.0, 15.0), Qt.AlignmentFlag.AlignCenter, glyph)
            if mk.label:
                fm_p = painter.fontMetrics()
                lw = fm_p.horizontalAdvance(mk.label) + 8
                l_rect = QRectF(m_pt.x() + 10, m_pt.y() - 9, lw, 18)
                painter.setPen(QPen(col, 1.0))
                painter.setBrush(QColor(11, 17, 32, 225))
                painter.drawRoundedRect(l_rect, 3, 3)
                painter.setPen(col)
                painter.drawText(l_rect, Qt.AlignmentFlag.AlignCenter, mk.label)

        # 3) 顶部校准 / 坐标状态横幅
        if self._banner_text:
            b_font = QFont(font_family)
            b_font.setPixelSize(11)
            b_font.setBold(True)
            painter.setFont(b_font)
            fm_b = painter.fontMetrics()
            bw = min(self.width() - 20.0, fm_b.horizontalAdvance(self._banner_text) + 22.0)
            b_rect = QRectF((self.width() - bw) * 0.5, 8.0, bw, 24.0)
            painter.setPen(QPen(QColor("#F59E0B" if self._calibration_mode else "#22C55E"), 1.2))
            painter.setBrush(QColor(15, 23, 42, 230))
            painter.drawRoundedRect(b_rect, 5, 5)
            painter.setPen(QColor("#FEF08A" if self._calibration_mode else "#BBF7D0"))
            painter.drawText(b_rect, Qt.AlignmentFlag.AlignCenter, self._banner_text)

        # 4) 左下角缩放倍率 + 右下角图源与操作提示条（小地图 HUD 模式下隐藏冗长提示保持清爽）
        if not self._hud_compact:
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

            credit = "图源: takefu.cn · 滚轮缩放 / 右键放钉或删钉 / 双击放大还原 / ←→换版 / M小地图穿透 / Esc隐藏"
            fm = painter.fontMetrics()
            cw = min(self.width() - 96.0, fm.horizontalAdvance(credit) + 16.0)
            c_rect = QRectF(max(74.0, self.width() - cw - 20.0), self.height() - 28, cw, 20)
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
QWidget#MapHudBanner {
    background-color: rgba(15, 23, 42, 220);
    border-bottom: 1px solid #F59E0B;
}
QFrame#ExtractSidebar {
    background-color: #0F172A;
    border-left: 1px solid #263040;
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
    width: 18px;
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
    padding: 3px 8px;
    font-size: 11px;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #64748B;
}
QPushButton:checked {
    background-color: #166534;
    color: #DCFCE7;
    border-color: #22C55E;
    font-weight: bold;
}
QPushButton#MapCloseBtn {
    background-color: #7F1D1D;
    border-color: #991B1B;
    color: #FEE2E2;
    font-weight: bold;
    padding: 3px 9px;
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
    """独立可交互的置顶高清中文局内战术地图（支持小地图穿透 HUD、战术标点、撤离点速查与 PrtScr 坐标定位）。"""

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

        # 局内战术状态
        self._hud_locked: bool = False
        self._normal_geometry: QRect | None = None
        self._markers_by_map: dict[str, list[TacticalMarker]] = {}
        self._calibrations: dict[str, MapCalibration] = {}
        self._active_marker_kind: str = "self"
        self._tracking_enabled: bool = False
        self._seen_screenshot_mtime: float = 0.0
        self._seen_screenshot_name: str = ""
        self._player_trail_uv: list[tuple[float, float]] = []
        self._last_coord: ScreenshotCoord | None = None
        # 两步校准状态机：0=关闭，1=等第1个点点击，2=等第2次 PrtScr + 点击
        self._cal_stage: int = 0
        self._cal_p1_world: tuple[float, float] | None = None
        self._cal_p1_uv: tuple[float, float] | None = None
        self._cal_pending_world: tuple[float, float] | None = None

        self.setObjectName("MapViewerRoot")
        self.setWindowTitle("逃离塔科夫局内战术地图")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setStyleSheet(_MAP_WINDOW_QSS)
        self.resize(1160, 740)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(1, 1, 1, 1)
        root_layout.setSpacing(0)

        # 小地图穿透锁窗提示条（仅在 HUD 锁窗模式下显示）
        self._hud_banner = QWidget(self)
        self._hud_banner.setObjectName("MapHudBanner")
        hb_lay = QHBoxLayout(self._hud_banner)
        hb_lay.setContentsMargins(8, 3, 8, 3)
        self._hud_banner_lbl = QLabel("", self._hud_banner)
        self._hud_banner_lbl.setStyleSheet("color: #FDE68A; font-size: 11px; font-weight: bold;")
        hb_lay.addWidget(self._hud_banner_lbl)
        self._hud_banner.setVisible(False)
        root_layout.addWidget(self._hud_banner)

        # Row 1: 可拖拽标题栏 + 版本下拉 + 局内战术工具按钮 + 透明度 + 目录 + 关闭
        self._title_bar = QWidget(self)
        self._title_bar.setObjectName("MapTitleBar")
        title_layout = QHBoxLayout(self._title_bar)
        title_layout.setContentsMargins(10, 6, 8, 6)
        title_layout.setSpacing(6)

        self._title_label = QLabel(self._format_title(), self._title_bar)
        self._title_label.setObjectName("MapBrandTitle")
        title_layout.addWidget(self._title_label)

        self._variant_combo = QComboBox(self._title_bar)
        self._variant_combo.setMinimumWidth(180)
        self._variant_combo.setMaximumWidth(340)
        self._variant_combo.currentIndexChanged.connect(self._on_variant_selected)
        title_layout.addWidget(self._variant_combo, 1)

        self._marker_combo = QComboBox(self._title_bar)
        self._marker_combo.setToolTip("选择右键在地图上放置的战术图钉类型")
        for m_key, (m_lbl, _m_col, m_glyph) in MARKER_STYLES.items():
            self._marker_combo.addItem(f"{m_glyph} {m_lbl}", m_key)
        self._marker_combo.currentIndexChanged.connect(self._on_marker_kind_changed)
        title_layout.addWidget(self._marker_combo)

        clear_mk_btn = QPushButton("清标", self._title_bar)
        clear_mk_btn.setToolTip("清空当前地图的全部右键标点与足迹轨迹")
        clear_mk_btn.clicked.connect(self.clear_current_markers)
        title_layout.addWidget(clear_mk_btn)

        self._extract_btn = QPushButton("撤离点", self._title_bar)
        self._extract_btn.setCheckable(True)
        self._extract_btn.setToolTip("展开/折叠本图中文撤离点速查清单")
        self._extract_btn.toggled.connect(self._on_toggle_extract_sidebar)
        title_layout.addWidget(self._extract_btn)

        self._track_btn = QPushButton("📍定位", self._title_bar)
        self._track_btn.setCheckable(True)
        self._track_btn.setToolTip(
            "开启官方 PrtScr 截屏坐标定位（100% 合规：仅解析 Documents\\Escape from Tarkov\\Screenshots 文件名坐标）"
        )
        self._track_btn.toggled.connect(self._on_toggle_tracking)
        title_layout.addWidget(self._track_btn)

        self._cal_btn = QPushButton("校准", self._title_bar)
        self._cal_btn.setCheckable(True)
        self._cal_btn.setToolTip("两步快速校准当前社区地图（按两次 PrtScr 并在图上点击对应位置，永久保存）")
        self._cal_btn.toggled.connect(self._on_toggle_calibration)
        title_layout.addWidget(self._cal_btn)

        self._hud_btn = QPushButton("小地图", self._title_bar)
        self._hud_btn.setToolTip("切换右上角半透明小地图并锁定鼠标穿透（快捷键 M；再按 F4 解锁交互）")
        self._hud_btn.clicked.connect(lambda: self.set_hud_locked(True))
        title_layout.addWidget(self._hud_btn)

        fit_btn = QPushButton("适应", self._title_bar)
        fit_btn.setToolTip("重置缩放以完整显示地图 (R)")
        fit_btn.clicked.connect(lambda: self._canvas.fit_to_view())
        title_layout.addWidget(fit_btn)

        self._opacity_slider = QSlider(Qt.Orientation.Horizontal, self._title_bar)
        self._opacity_slider.setRange(30, 100)
        self._opacity_slider.setFixedWidth(64)
        self._opacity_slider.setToolTip("地图窗口透明度")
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

        # Row 3: 地图画布 + 可折叠右侧撤离点速查侧栏
        mid_row = QHBoxLayout()
        mid_row.setContentsMargins(0, 0, 0, 0)
        mid_row.setSpacing(0)

        self._canvas = _MapCanvas(
            self,
            on_right_click_uv=self._on_canvas_right_click,
            on_calibration_click_uv=self._on_calibration_canvas_click,
        )
        mid_row.addWidget(self._canvas, 1)

        self._extract_sidebar = QFrame(self)
        self._extract_sidebar.setObjectName("ExtractSidebar")
        self._extract_sidebar.setFixedWidth(268)
        sb_lay = QVBoxLayout(self._extract_sidebar)
        sb_lay.setContentsMargins(10, 8, 10, 8)
        sb_lay.setSpacing(6)
        sb_title = QLabel("本图撤离点速查", self._extract_sidebar)
        sb_title.setStyleSheet("color: #FDE68A; font-weight: bold; font-size: 13px;")
        sb_lay.addWidget(sb_title)

        scroll = QScrollArea(self._extract_sidebar)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("background: transparent;")
        self._extract_content = QLabel("")
        self._extract_content.setWordWrap(True)
        self._extract_content.setTextFormat(Qt.TextFormat.RichText)
        self._extract_content.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._extract_content.setStyleSheet("font-size: 12px; color: #CBD5E1; line-height: 1.45;")
        scroll.setWidget(self._extract_content)
        sb_lay.addWidget(scroll, 1)

        self._extract_sidebar.setVisible(False)
        mid_row.addWidget(self._extract_sidebar)
        root_layout.addLayout(mid_row, 1)

        bottom_grip_bar = QHBoxLayout()
        bottom_grip_bar.setContentsMargins(0, 0, 2, 2)
        bottom_grip_bar.addStretch(1)
        self._size_grip = QSizeGrip(self)
        self._size_grip.setFixedSize(16, 16)
        bottom_grip_bar.addWidget(self._size_grip)
        self._bottom_grip_widget = QWidget(self)
        self._bottom_grip_widget.setLayout(bottom_grip_bar)
        root_layout.addWidget(self._bottom_grip_widget)

        # 官方 PrtScr 截屏坐标轻量化目录轮询定时器（仅开启「📍定位」或校准时运行，650ms 一次目录 mtime 扫描）
        self._ss_poll_timer = QTimer(self)
        self._ss_poll_timer.setInterval(650)
        self._ss_poll_timer.timeout.connect(self._poll_tarkov_screenshots)

        self._load_ui_state()
        init_op = int(round(max(0.30, min(1.0, float(map_cfg.opacity))) * 100))
        self._opacity_slider.setValue(init_op)
        self.setWindowOpacity(init_op / 100.0)
        self.reload_catalog()

    def _format_title(self) -> str:
        hk = (self._cfg.hotkey or "").strip().upper()
        return f"局内战术地图 ({hk})" if hk else "局内战术地图"

    def _current_map_key(self) -> str:
        return Path(self._last_map_path).name if self._last_map_path else ""

    @property
    def is_hud_locked(self) -> bool:
        return self._hud_locked

    def set_hud_locked(self, locked: bool) -> None:
        """切换「局内小地图 HUD 穿透锁窗」与「完整交互地图」模式。"""
        locked = bool(locked)
        if locked == self._hud_locked:
            return
        self._hud_locked = locked
        if locked:
            self._normal_geometry = QRect(self.geometry())
            # 退出校准态防误锁
            if self._cal_stage > 0:
                self._cal_btn.setChecked(False)
            self._title_bar.setVisible(False)
            self._tab_bar.setVisible(False)
            self._extract_sidebar.setVisible(False)
            self._bottom_grip_widget.setVisible(False)
            hk = (self._cfg.hotkey or "F4").strip().upper()
            self._hud_banner_lbl.setText(f"局内小地图已穿透锁定 ({self._current_category}) · 按 {hk} 解锁交互")
            self._hud_banner.setVisible(True)
            self._canvas.set_hud_compact(True)

            # 停靠至当前所在显示器右上角紧凑小地图尺寸（多屏用户不强制拉回主屏）
            scr = self.screen() or QGuiApplication.primaryScreen()
            hud_w, hud_h = 420, 340
            if scr is not None:
                av = scr.availableGeometry()
                self.setGeometry(av.right() - hud_w - 16, av.top() + 18, hud_w, hud_h)
            else:
                self.resize(hud_w, hud_h)
            self.setWindowOpacity(min(self._opacity_slider.value() / 100.0, 0.78))
            self._set_click_through(True)
            self._canvas.fit_to_view()
            QTimer.singleShot(0, self._canvas.fit_to_view)
        else:
            self._set_click_through(False)
            self._hud_banner.setVisible(False)
            self._title_bar.setVisible(True)
            self._tab_bar.setVisible(True)
            self._extract_sidebar.setVisible(self._extract_btn.isChecked())
            self._bottom_grip_widget.setVisible(True)
            self._canvas.set_hud_compact(False)
            if self._normal_geometry is not None and self._normal_geometry.width() >= 480:
                self.setGeometry(self._normal_geometry)
            self.setWindowOpacity(self._opacity_slider.value() / 100.0)
            self._canvas.fit_to_view()
            QTimer.singleShot(0, self._canvas.fit_to_view)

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
            if enabled:
                new_style = style | ws_ex_layered | ws_ex_transparent
            else:
                new_style = style & (~ws_ex_transparent)
            user32.SetWindowLongW(hwnd, gwl_exstyle, new_style)
            # 触发 DWM 立刻刷新窗口扩展样式命中测试 (SWP_NOSIZE|SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE|SWP_FRAMECHANGED)
            user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
        except Exception as exc:
            logger.debug("切换地图鼠标穿透属性失败: %s", exc)

    def _on_marker_kind_changed(self, _idx: int) -> None:
        self._active_marker_kind = str(self._marker_combo.currentData() or "self")

    def _on_canvas_right_click(self, u: float, v: float) -> None:
        key = self._current_map_key()
        if not key:
            return
        markers = self._markers_by_map.setdefault(key, [])
        # 按画布真实屏幕像素距离（<=18px）命中已有标点，杜绝高倍放大时按固定 UV 误删远处标点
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
        self._canvas.set_player_state(None, 0.0, [])

    def _on_toggle_extract_sidebar(self, checked: bool) -> None:
        if not self._hud_locked:
            self._extract_sidebar.setVisible(bool(checked))
        if checked:
            self._refresh_extract_sidebar()

    def _refresh_extract_sidebar(self) -> None:
        guide = get_extract_guide(self._current_category)
        if guide is None:
            self._extract_content.setText(
                "<p style='color:#94A3B8;'>当前分类暂无撤离点清单（任务流程图或自定义目录）。</p>"
            )
            return
        parts = [f"<p style='color:#FDE68A;font-weight:bold;margin:0 0 6px 0;'>{guide.map_name}</p>"]
        if guide.pmc_always:
            items_html = "".join(f"<li>{e}</li>" for e in guide.pmc_always)
            parts.append(f"<p style='color:#4ADE80;font-weight:bold;margin:6px 0 2px 0;'>PMC 常驻撤离</p><ul style='margin:0 0 6px 14px;padding:0;'>{items_html}</ul>")
        if guide.pmc_conditional:
            items_html = "".join(f"<li>{e}</li>" for e in guide.pmc_conditional)
            parts.append(f"<p style='color:#FBBF24;font-weight:bold;margin:6px 0 2px 0;'>PMC 条件 / 车撤 / 拉闸</p><ul style='margin:0 0 6px 14px;padding:0;'>{items_html}</ul>")
        if guide.scav_extracts:
            items_html = "".join(f"<li>{e}</li>" for e in guide.scav_extracts)
            parts.append(f"<p style='color:#38BDF8;font-weight:bold;margin:6px 0 2px 0;'>Scav 常用撤离</p><ul style='margin:0 0 6px 14px;padding:0;'>{items_html}</ul>")
        if guide.tips:
            parts.append(f"<p style='color:#FCA5A5;margin:8px 0 0 0;'><b>战术提醒：</b>{guide.tips}</p>")
        self._extract_content.setText("".join(parts))

    def _on_toggle_tracking(self, enabled: bool) -> None:
        self._tracking_enabled = bool(enabled)
        if self._tracking_enabled:
            self._prime_screenshot_watermark()
            self._ss_poll_timer.start()
            key = self._current_map_key()
            if key in self._calibrations:
                self._canvas.set_banner_text("📍 坐标定位已开启（本图已校准）：游戏内按 PrtScr 即可自动更新位置与朝向")
            else:
                self._canvas.set_banner_text("📍 坐标定位已开启（本图未校准）：点「校准」完成 2 步对齐后即可在图上标位")
        else:
            if self._cal_stage == 0:
                self._ss_poll_timer.stop()
                self._canvas.set_banner_text("")

    def _on_toggle_calibration(self, enabled: bool) -> None:
        if enabled:
            self._cal_stage = 1
            self._cal_p1_world = None
            self._cal_p1_uv = None
            self._cal_pending_world = None
            self._prime_screenshot_watermark()
            self._ss_poll_timer.start()
            self._canvas.set_calibration_mode(
                True,
                "校准第 1/2 步：在游戏里按一次 PrtScr，然后在下方地图上【左键点击】你的当前位置",
            )
        else:
            was_calibrating = self._cal_stage > 0
            self._cal_stage = 0
            self._cal_p1_world = None
            self._cal_p1_uv = None
            self._cal_pending_world = None
            self._canvas.set_calibration_mode(False, "")
            if was_calibrating:
                # 取消校准时清除第 1 步在画布上留下的临时锚点，恢复真实轨迹状态
                last_pos = self._player_trail_uv[-1] if self._player_trail_uv else None
                self._canvas.set_player_state(last_pos, 0.0, self._player_trail_uv)
            if not self._tracking_enabled:
                self._ss_poll_timer.stop()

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
                # 严格单调偏序 (mtime, filename)，杜绝两张同时间戳旧图之间死循环乒乓与误删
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

    def apply_screenshot_coord(self, coord: ScreenshotCoord, *, preserve_banner: bool = False) -> None:
        """处理一次新解析的官方 PrtScr 坐标（更新校准或绘制当前位置/朝向/足迹）。"""
        self._last_coord = coord
        if self._cal_stage == 1:
            self._cal_pending_world = (coord.x, coord.z)
            self._canvas.set_banner_text(
                f"已收到点 1 坐标 ({coord.x:.1f}, {coord.z:.1f})：请在地图上【左键点击】当前位置！"
            )
            return
        if self._cal_stage == 2:
            self._cal_pending_world = (coord.x, coord.z)
            self._canvas.set_banner_text(
                f"已收到点 2 坐标 ({coord.x:.1f}, {coord.z:.1f})：请在地图上【左键点击】新的当前位置完成校准！"
            )
            return

        key = self._current_map_key()
        cal = self._calibrations.get(key)
        compass = _compass_label(coord.yaw_deg)
        if cal is not None:
            uv = cal.world_to_uv(coord.x, coord.z)
            if uv is not None:
                u, v = max(0.0, min(1.0, uv[0])), max(0.0, min(1.0, uv[1]))
                self._player_trail_uv.append((u, v))
                if len(self._player_trail_uv) > 40:
                    self._player_trail_uv = self._player_trail_uv[-40:]
                heading = cal.map_heading_deg(coord.yaw_deg)
                self._canvas.set_player_state(
                    (u, v),
                    heading,
                    self._player_trail_uv,
                    center_on_player=self._hud_locked,
                )
                if not preserve_banner:
                    self._canvas.set_banner_text(
                        f"📍 位置已更新 · 朝向 {compass} ({coord.yaw_deg:.0f}°) · 海拔 {coord.y:.1f}m"
                    )
                return
        if not preserve_banner:
            self._canvas.set_banner_text(
                f"📍 X={coord.x:.1f}, Z={coord.z:.1f}, 朝向 {compass}（当前地图未校准，点「校准」2步对齐）"
            )

    def _on_calibration_canvas_click(self, u: float, v: float) -> None:
        if self._cal_stage == 1:
            if self._cal_pending_world is None:
                self._canvas.set_banner_text("请先在游戏里按一次 PrtScr 生成第 1 个坐标截图，再点击地图！")
                return
            self._cal_p1_world = self._cal_pending_world
            self._cal_p1_uv = (u, v)
            self._cal_pending_world = None
            self._cal_stage = 2
            self._canvas.set_player_state((u, v), 0.0, [(u, v)])
            self._canvas.set_banner_text(
                "校准第 2/2 步：在局内走一段距离后按一次 PrtScr，再在地图上【左键点击】新位置"
            )
            return
        if self._cal_stage == 2:
            if self._cal_pending_world is None or self._cal_p1_world is None or self._cal_p1_uv is None:
                self._canvas.set_banner_text("请先走一段距离并在游戏里按第 2 次 PrtScr，再点击地图！")
                return
            cal = MapCalibration(
                x1=self._cal_p1_world[0],
                z1=self._cal_p1_world[1],
                u1=self._cal_p1_uv[0],
                v1=self._cal_p1_uv[1],
                x2=self._cal_pending_world[0],
                z2=self._cal_pending_world[1],
                u2=u,
                v2=v,
                aspect=self._canvas.image_aspect(),
            )
            if not cal.is_valid():
                self._canvas.set_banner_text("两次坐标距离过近无法求解，请走远一点重按 PrtScr 再点击！")
                return
            p1_uv = self._cal_p1_uv
            key = self._current_map_key()
            if key:
                self._calibrations[key] = cal
                self._save_ui_state()
            self._cal_stage = 0
            self._cal_p1_world = None
            self._cal_p1_uv = None
            self._cal_pending_world = None
            self._cal_btn.blockSignals(True)
            self._cal_btn.setChecked(False)
            self._cal_btn.blockSignals(False)
            self._tracking_enabled = True
            self._track_btn.blockSignals(True)
            self._track_btn.setChecked(True)
            self._track_btn.blockSignals(False)
            if not self._ss_poll_timer.isActive():
                self._ss_poll_timer.start()
            self._player_trail_uv = [p1_uv]
            self._canvas.set_calibration_mode(
                False,
                "✓ 本图校准完成并已永久保存！此后按 PrtScr 将自动标出你的位置与朝向",
            )
            if self._last_coord is not None:
                self.apply_screenshot_coord(self._last_coord, preserve_banner=True)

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
        self._refresh_extract_sidebar()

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
            key = entry.path.name
            self._canvas.set_markers(self._markers_by_map.get(key, []))
            self._player_trail_uv.clear()
            self._canvas.set_player_state(None, 0.0, [])
            if self._tracking_enabled and self._cal_stage == 0:
                if key in self._calibrations:
                    self._canvas.set_banner_text("📍 本图已校准：游戏内按 PrtScr 自动标出当前位置与朝向")
                else:
                    self._canvas.set_banner_text("📍 本图未校准：点「校准」2步对齐后即可自动标位")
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
        w = min(self.width(), max(640, int(avail.width() * 0.90)))
        h = min(self.height(), max(460, int(avail.height() * 0.90)))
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
            cals = raw.get("map_calibrations")
            if isinstance(cals, dict):
                for mk, cv in cals.items():
                    if isinstance(cv, dict):
                        parsed = MapCalibration.from_dict(cv)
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
            geo_src = self._normal_geometry if (self._hud_locked and self._normal_geometry is not None) else self.geometry()
            data["last_map_path"] = self._last_map_path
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
        if self._hud_locked:
            self.set_hud_locked(False)
        self._save_ui_state()
        super().closeEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            if self._cal_stage > 0:
                self._cal_btn.setChecked(False)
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
