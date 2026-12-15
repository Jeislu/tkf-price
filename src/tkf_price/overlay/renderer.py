"""基于 PySide6 的无边框透明穿透悬浮窗（支持 Windows 实机叠加与 macOS 截图预览）。"""

from __future__ import annotations

import ctypes
import logging
import sys

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QWidget

from tkf_price.capture.base import WindowRect
from tkf_price.config import DisplayConfig
from tkf_price.data.pricing import tag_reminder
from tkf_price.models import OverlayTag, PriceSource, RegionValueSummary, ValueTier

logger = logging.getLogger(__name__)


def _parse_color(value: str) -> QColor:
    text = value.strip()
    if text.startswith("rgba(") and text.endswith(")"):
        parts = [int(p.strip()) for p in text[5:-1].split(",")]
        if len(parts) == 4:
            return QColor(parts[0], parts[1], parts[2], parts[3])
    return QColor(text)


def tier_qcolor(tier: ValueTier, cfg: DisplayConfig) -> QColor:
    if tier == ValueTier.WATCH:
        return _parse_color("#FFD477")
    if tier == ValueTier.RED:
        return _parse_color(cfg.colors.red)
    if tier == ValueTier.PURPLE:
        return _parse_color(cfg.colors.purple)
    if tier == ValueTier.BLUE:
        return _parse_color(cfg.colors.blue)
    return _parse_color(cfg.colors.white)


def paint_overlay_tags(
    painter: QPainter,
    tags: list[OverlayTag],
    display_cfg: DisplayConfig,
    cell_px: float = 63.0,
    debug_boxes: bool = False,
) -> None:
    """在任意 QPainter 画布上绘制极简四档价值价签与来源角标。"""
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    scale = max(0.75, min(2.2, cell_px / 63.0))
    pill_bg = _parse_color(display_cfg.colors.pill_bg)
    low_conf_color = _parse_color(display_cfg.colors.low_confidence)
    flea_bg = _parse_color(display_cfg.colors.badge_flea_bg)
    flea_fg = _parse_color(display_cfg.colors.badge_flea_fg)
    trader_bg = _parse_color(display_cfg.colors.badge_trader_bg)
    trader_fg = _parse_color(display_cfg.colors.badge_trader_fg)
    history_bg, history_fg = _parse_color("#4C3783"), _parse_color("#F0E9FF")
    quest_bg = _parse_color(display_cfg.colors.badge_quest_bg)
    quest_fg = _parse_color(display_cfg.colors.badge_quest_fg)
    hideout_bg = _parse_color(display_cfg.colors.badge_hideout_bg)
    hideout_fg = _parse_color(display_cfg.colors.badge_hideout_fg)
    wishlist_color = _parse_color(display_cfg.colors.wishlist)
    wishlist_bg = _parse_color(display_cfg.colors.badge_wishlist_bg)
    wishlist_fg = _parse_color(display_cfg.colors.badge_wishlist_fg)

    req_font = QFont("Microsoft YaHei UI" if sys.platform == "win32" else "PingFang SC")
    req_font.setPixelSize(max(8, int(round(8.8 * scale))))
    req_font.setBold(True)
    fm_req = QFontMetricsF(req_font)

    font_family = "Microsoft YaHei UI" if sys.platform == "win32" else "PingFang SC"

    for tag in tags:
        if debug_boxes:
            pen_color = QColor("#22C55E") if not tag.is_low_confidence else QColor("#F59E0B")
            painter.setPen(QPen(pen_color, 1.0, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(tag.x + 0.5, tag.y + 0.5, tag.w - 1, tag.h - 1))
        elif tag.is_wishlist and not tag.is_low_confidence and tag.w >= 20 and tag.h >= 20:
            # 愿望单命中物品叠加金色高亮外框（内缩 1px 防相邻格子互相遮挡）
            wl_pen = QPen(QColor(wishlist_color.red(), wishlist_color.green(), wishlist_color.blue(), 235), max(1.6, 1.9 * scale))
            painter.setPen(wl_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(
                QRectF(tag.x + 1.0, tag.y + 1.0, max(2.0, tag.w - 2.0), max(2.0, tag.h - 2.0)),
                3.0 * scale,
                3.0 * scale,
            )

        # 动态微调字号，保证 1x1 格子绝不溢出且尽量避开右下角耐久/数量
        is_inspect_card = bool(tag.detail_text) and tag.matched_via == "inspect_weapon"
        base_px = max(9.0, (display_cfg.base_font_size + (4.0 if is_inspect_card else 0.0)) * scale)
        if not is_inspect_card and tag.w <= int(72 * scale) and len(tag.price_text) >= 5:
            base_px *= 0.78
        elif not is_inspect_card and tag.w <= int(72 * scale) and len(tag.price_text) >= 4:
            base_px *= 0.86

        price_font = QFont(font_family)
        price_font.setPixelSize(int(round(base_px)))
        price_font.setBold(is_inspect_card or tag.tier == ValueTier.RED or tag.tier == ValueTier.PURPLE)
        fm_price = QFontMetricsF(price_font)

        badge_font = QFont(font_family)
        badge_font.setPixelSize(max(8, int(round(base_px * 0.76))))
        badge_font.setBold(True)
        fm_badge = QFontMetricsF(badge_font)

        has_badge = bool(tag.badge_text)
        badge_w = (fm_badge.horizontalAdvance(tag.badge_text) + 3.0 * scale) if has_badge else 0.0
        gap = (2.0 * scale) if has_badge else 0.0
        price_w = fm_price.horizontalAdvance(tag.price_text)

        pad_x = (5.0 if is_inspect_card else 2.0) * scale
        pad_y = (3.0 if is_inspect_card else 1.5) * scale
        text_h = max(fm_price.height(), fm_badge.height())
        detail_font: QFont | None = None
        fm_detail: QFontMetricsF | None = None
        detail_w = 0.0
        detail_h = 0.0
        detail_gap = 0.0
        title_suffix = " 整枪改配" if is_inspect_card else ""
        suffix_w = 0.0
        if is_inspect_card:
            detail_font = QFont(font_family)
            detail_font.setPixelSize(max(10, int(round(10.5 * scale))))
            fm_detail = QFontMetricsF(detail_font)
            suffix_w = fm_detail.horizontalAdvance(title_suffix)
            detail_w = fm_detail.horizontalAdvance(tag.detail_text)
            detail_h = fm_detail.height()
            detail_gap = 2.5 * scale

        line1_w = badge_w + gap + price_w + suffix_w
        pill_w = pad_x * 2 + max(line1_w, detail_w)
        pill_h = text_h + (detail_gap + detail_h if is_inspect_card else 0.0) + pad_y * 2

        # 若 1x1 格胶囊宽于 66% 格宽，二次微缩字号以保护右下角耐久/数量可读性
        if (not is_inspect_card) and tag.w <= int(72 * scale) and pill_w > tag.w * 0.66 and base_px > 8.5:
            shrink = max(0.74, (tag.w * 0.66) / max(1.0, pill_w))
            base_px = max(8.0, base_px * shrink)
            price_font.setPixelSize(int(round(base_px)))
            fm_price = QFontMetricsF(price_font)
            badge_font.setPixelSize(max(7, int(round(base_px * 0.76))))
            fm_badge = QFontMetricsF(badge_font)
            badge_w = (fm_badge.horizontalAdvance(tag.badge_text) + 2.5 * scale) if has_badge else 0.0
            gap = (1.5 * scale) if has_badge else 0.0
            price_w = fm_price.horizontalAdvance(tag.price_text)
            text_h = max(fm_price.height(), fm_badge.height())
            pill_w = pad_x * 2 + badge_w + gap + price_w
            pill_h = text_h + pad_y * 2

        # 若堆叠物品在格子头顶展示（anchor == "top"），贴顶左对齐，避开右下角数量与带出勾，同时尽量少遮挡右上角名称；
        # 普通单件贴在物品框左下角（避开原生右上角简称和右下角耐久/带出勾）
        if tag.anchor == "top":
            px = float(tag.x + 2)
            py = float(tag.y + 1)
        else:
            px = float(tag.x + 2)
            py = float(tag.y + tag.h - pill_h - 2)
            if py < tag.y + 1:
                py = float(tag.y + 1)

        # 小格里的双字来源缩到最小字号后仍可能过宽，给右下角数量留出空间。
        max_width = max(1.0, tag.w * 0.85 - 2)
        compact = not is_inspect_card and pill_w > max_width
        if compact:
            painter.save()
            painter.translate(px, py)
            painter.scale(max_width / pill_w, 1.0)
            painter.translate(-px, -py)
        pill_rect = QRectF(px, py, pill_w, pill_h)
        path = QPainterPath()
        path.addRoundedRect(pill_rect, 3.0 * scale, 3.0 * scale)

        painter.fillPath(path, pill_bg)

        # 愿望单金边 / 大红物品微红描边，视觉一眼锁定
        if tag.is_wishlist and not tag.is_low_confidence:
            border_pen = QPen(wishlist_color, 1.25)
        elif tag.tier == ValueTier.RED and not tag.is_low_confidence:
            border_pen = QPen(tier_qcolor(ValueTier.RED, display_cfg), 1.1)
        elif tag.tier == ValueTier.PURPLE and not tag.is_low_confidence:
            c = tier_qcolor(ValueTier.PURPLE, display_cfg)
            c.setAlpha(155)
            border_pen = QPen(c, 0.9)
        else:
            border_pen = QPen(QColor(255, 255, 255, 36), 0.7)

        painter.setPen(border_pen)
        painter.drawPath(path)

        cur_x = px + pad_x
        line1_y = py + pad_y
        if has_badge:
            badge_h = (text_h if is_inspect_card else pill_h) - 3.0 * scale
            badge_y0 = (
                line1_y + (text_h - badge_h) / 2.0
                if is_inspect_card
                else py + (pill_h - badge_h) / 2.0
            )
            badge_rect = QRectF(cur_x, badge_y0, badge_w, badge_h)
            b_bg = flea_bg if tag.source == PriceSource.FLEA else trader_bg
            b_fg = flea_fg if tag.source == PriceSource.FLEA else trader_fg
            if tag.source.historical_badge:
                b_bg, b_fg = history_bg, history_fg
            if tag.is_low_confidence:
                b_bg = QColor(b_bg.red(), b_bg.green(), b_bg.blue(), 145)

            b_path = QPainterPath()
            b_path.addRoundedRect(badge_rect, 2.0 * scale, 2.0 * scale)
            painter.fillPath(b_path, b_bg)
            painter.setFont(badge_font)
            painter.setPen(b_fg)
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, tag.badge_text)
            cur_x += badge_w + gap

        painter.setFont(price_font)
        p_color = low_conf_color if (tag.is_low_confidence and tag.price <= 0) else tier_qcolor(
            tag.tier, display_cfg
        )
        if tag.is_low_confidence and tag.price > 0:
            p_color = QColor(p_color.red(), p_color.green(), p_color.blue(), 195)
        painter.setPen(p_color)
        baseline_y = (
            line1_y + (text_h - fm_price.height()) / 2.0 + fm_price.ascent()
            if is_inspect_card
            else py + (pill_h - fm_price.height()) / 2.0 + fm_price.ascent()
        )
        painter.drawText(QPointF(cur_x, baseline_y), tag.price_text)
        if compact:
            painter.restore()

        if is_inspect_card and detail_font is not None and fm_detail is not None:
            painter.setFont(detail_font)
            painter.setPen(QColor(186, 230, 253, 230))
            suf_y = line1_y + (text_h - fm_detail.height()) / 2.0 + fm_detail.ascent()
            painter.drawText(QPointF(cur_x + price_w, suf_y), title_suffix)
            painter.setPen(QColor(226, 232, 240, 235))
            det_y = line1_y + text_h + detail_gap + fm_detail.ascent()
            painter.drawText(QPointF(px + pad_x, det_y), tag.detail_text)

        if debug_boxes and tag.item_name:
            dbg_font = QFont(font_family)
            dbg_font.setPixelSize(max(9, int(round(9 * scale))))
            painter.setFont(dbg_font)
            painter.setPen(QColor("#A7F3D0"))
            info = f"{tag.item_name[:8]} ({tag.matched_via}:{tag.confidence:.2f})"
            painter.drawText(QPointF(tag.x + 2, tag.y + 11 * scale), info)

        # 左上角超紧凑愿望单「★」/ 任务「任」/ 藏身处「藏」微角标（绝不侵占右上角简称与右下角耐久/数量）
        reminder = tag_reminder(tag)
        if (reminder or tag.is_wishlist or tag.need_quest or tag.need_hideout) and not debug_boxes:
            req_items: list[tuple[str, QColor, QColor]] = []
            if reminder:
                if tag.pickup and not tag.attention and not tag.goal_remaining:
                    req_items.append((reminder, hideout_bg, hideout_fg))
                else:
                    req_items.append((reminder, wishlist_bg, wishlist_fg))
            if not tag.goal_remaining and tag.is_wishlist and display_cfg.badges.wishlist:
                req_items.append((display_cfg.badges.wishlist, wishlist_bg, wishlist_fg))
            if tag.need_quest and display_cfg.badges.quest:
                req_items.append((display_cfg.badges.quest, quest_bg, quest_fg))
            if tag.need_hideout and display_cfg.badges.hideout:
                req_items.append((display_cfg.badges.hideout, hideout_bg, hideout_fg))
            if req_items:
                req_x = float(tag.x + 2)
                req_y = float(py + pill_h + 2) if tag.anchor == "top" else float(tag.y + 2)
                req_h = fm_req.height() + 2.0 * scale
                req_gap = 2.0 * scale
                for r_txt, r_bg, r_fg in req_items:
                    r_w = fm_req.horizontalAdvance(r_txt) + 4.5 * scale
                    if req_x + r_w > tag.x + tag.w:
                        break
                    r_rect = QRectF(req_x, req_y, r_w, req_h)
                    r_path = QPainterPath()
                    r_path.addRoundedRect(r_rect, 2.5 * scale, 2.5 * scale)
                    bg_c = QColor(r_bg.red(), r_bg.green(), r_bg.blue(), 235)
                    painter.fillPath(r_path, bg_c)
                    border_c = QColor(r_fg.red(), r_fg.green(), r_fg.blue(), 135)
                    painter.setPen(QPen(border_c, 0.8))
                    painter.drawPath(r_path)
                    painter.setFont(req_font)
                    painter.setPen(r_fg)
                    painter.drawText(r_rect, Qt.AlignmentFlag.AlignCenter, r_txt)
                    req_x += r_w + req_gap


def paint_region_summaries(
    painter: QPainter,
    summaries: list[RegionValueSummary],
    display_cfg: DisplayConfig,
    cell_px: float = 63.0,
) -> None:
    """在每个检测到的背包/容器/仓库网格区域上方绘制紧凑总价汇总条。"""
    if not summaries or not display_cfg.show_region_totals:
        return
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    scale = max(0.75, min(2.0, cell_px / 63.0))
    font_family = "Microsoft YaHei UI" if sys.platform == "win32" else "PingFang SC"
    font = QFont(font_family)
    font.setPixelSize(max(10, int(round(10.5 * scale))))
    font.setBold(True)
    fm = QFontMetricsF(font)

    pad_x = 6.5 * scale
    pad_y = 2.5 * scale
    for summary in summaries:
        if not summary.label:
            continue
        tw = fm.horizontalAdvance(summary.label)
        th = fm.height()
        pw = tw + pad_x * 2
        ph = th + pad_y * 2

        px = max(4.0, float(summary.x))
        py = float(summary.y) - ph - 3.0 * scale
        if py < 4.0:
            # 区域紧贴画面顶边时，贴区域右上角内侧展示以避免裁切且避开左上角格角标
            px = max(4.0, float(summary.x + summary.w) - pw - 2.0)
            py = max(4.0, float(summary.y) + 2.0)

        rect = QRectF(px, py, pw, ph)
        path = QPainterPath()
        path.addRoundedRect(rect, 4.0 * scale, 4.0 * scale)
        painter.fillPath(path, QColor(10, 14, 20, 224))

        accent = tier_qcolor(summary.tier, display_cfg)
        border = QColor(accent.red(), accent.green(), accent.blue(), 190)
        painter.setPen(QPen(border, 1.0))
        painter.drawPath(path)

        painter.setFont(font)
        painter.setPen(accent)
        baseline_y = py + (ph - th) / 2.0 + fm.ascent()
        painter.drawText(QPointF(px + pad_x, baseline_y), summary.label)


class PriceOverlayWindow(QWidget):
    """Windows 实机无焦点全穿透透明悬浮窗。"""

    def __init__(self, display_cfg: DisplayConfig) -> None:
        super().__init__()
        self.display_cfg = display_cfg
        self._tags: list[OverlayTag] = []
        self._region_summaries: list[RegionValueSummary] = []
        self._cell_px: float = 63.0
        self._status_text: str = ""
        self.debug_boxes: bool = False
        self._win32_hwnd: int = 0

        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

    def _apply_win32_clickthrough(self) -> None:
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes

            hwnd = int(self.winId())
            if hwnd == 0 or hwnd == self._win32_hwnd:
                return
            user32 = ctypes.windll.user32
            gwl_exstyle = -20
            ws_ex_layered = 0x00080000
            ws_ex_transparent = 0x00000020
            ws_ex_topmost = 0x00000008
            ws_ex_toolwindow = 0x00000080
            ws_ex_noactivate = 0x08000000
            swp_framechanged = 0x0020
            swp_nomove = 0x0002
            swp_nosize = 0x0001
            swp_nozorder = 0x0004
            swp_noactivate = 0x0010
            wda_excludefromcapture = 0x00000011

            get_fn = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
            set_fn = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
            get_fn.argtypes = [wintypes.HWND, ctypes.c_int]
            get_fn.restype = ctypes.c_ssize_t
            set_fn.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
            set_fn.restype = ctypes.c_ssize_t

            style = int(get_fn(hwnd, gwl_exstyle))
            new_style = (
                style
                | ws_ex_layered
                | ws_ex_transparent
                | ws_ex_topmost
                | ws_ex_toolwindow
                | ws_ex_noactivate
            )
            set_fn(hwnd, gwl_exstyle, new_style)

            user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL
            user32.SetWindowPos(
                hwnd,
                0,
                0,
                0,
                0,
                0,
                swp_framechanged | swp_nomove | swp_nosize | swp_nozorder | swp_noactivate,
            )

            # 关键防自捕闪烁：告知 Windows DWM 从 DXGI/BitBlt 截屏中排除本悬浮窗，
            # 彻底杜绝 dxcam/mss 把上一帧价签重新截回导致 2~3Hz 无限频闪死循环！
            user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
            user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
            if not user32.SetWindowDisplayAffinity(hwnd, wda_excludefromcapture):
                logger.warning(
                    "SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) 失败（系统可能低于 Win10 2004）"
                )
            else:
                logger.info("Win32 鼠标穿透与防自捕 (WDA_EXCLUDEFROMCAPTURE) 已生效 (hwnd=%s)", hwnd)
            self._win32_hwnd = hwnd
        except Exception as exc:
            logger.warning("应用 Win32 鼠标穿透/防自捕属性失败: %s", exc)

    @staticmethod
    def _physical_rect_to_logical(rect: WindowRect) -> tuple[int, int, int, int]:
        """将 Win32 物理像素客户区坐标转换为 Qt 6 逻辑坐标（精确支持多显示器混排与任意 DPI 缩放）。

        Qt 6 Windows Per-Monitor DPI v2 契约：
        QScreen.geometry().topLeft() 已是原生虚拟桌面物理原点（不除以 DPR），仅 width()/height() 按 DPR 缩放。
        因此命中判定与相对偏移均以 geo.x()/geo.y() 为原生原点，绝不可再乘以 dpr！
        """
        cx = rect.left + rect.width // 2
        cy = rect.top + rect.height // 2
        target_screen = None
        for scr in QGuiApplication.screens():
            dpr = max(1.0, float(scr.devicePixelRatio()))
            geo = scr.geometry()
            px_l = int(geo.x())
            px_t = int(geo.y())
            px_r = px_l + int(round(geo.width() * dpr))
            px_b = px_t + int(round(geo.height() * dpr))
            if px_l <= cx < px_r and px_t <= cy < px_b:
                target_screen = scr
                break
        if target_screen is None:
            target_screen = QGuiApplication.primaryScreen()
        dpr = max(1.0, float(target_screen.devicePixelRatio())) if target_screen else 1.0
        geo = target_screen.geometry() if target_screen else None
        if geo is not None and dpr != 1.0:
            origin_x = int(geo.x())
            origin_y = int(geo.y())
            log_x = origin_x + int(round((rect.left - origin_x) / dpr))
            log_y = origin_y + int(round((rect.top - origin_y) / dpr))
            log_w = max(1, int(round(rect.width / dpr)))
            log_h = max(1, int(round(rect.height / dpr)))
            return log_x, log_y, log_w, log_h
        return rect.left, rect.top, rect.width, rect.height

    def sync_to_window(self, rect: WindowRect) -> None:
        """使悬浮窗按真实物理像素精确对齐游戏客户区（兼容高分屏 DPI 缩放），失焦时自动隐藏。"""
        if not rect.is_foreground:
            if self.isVisible():
                self.hide()
            return
        lx, ly, lw, lh = self._physical_rect_to_logical(rect)
        if self.x() != lx or self.y() != ly or self.width() != lw or self.height() != lh:
            self.setGeometry(lx, ly, lw, lh)
        if not self.isVisible():
            # 先触发原生 HWND 创建并提前生效 WDA_EXCLUDEFROMCAPTURE，确保首帧显示即防自捕、绝不闪回抓帧！
            self._apply_win32_clickthrough()
            self.show()
            self._apply_win32_clickthrough()

    def set_tags(
        self,
        tags: list[OverlayTag],
        cell_px: float = 63.0,
        region_summaries: list[RegionValueSummary] | None = None,
    ) -> None:
        self._tags = tags
        self._region_summaries = list(region_summaries) if region_summaries else []
        self._cell_px = cell_px
        self.update()

    def clear_tags(self) -> None:
        if self._tags or self._region_summaries:
            self._tags = []
            self._region_summaries = []
            self.update()

    def set_status_banner(self, text: str | None) -> None:
        new_text = (text or "").strip()
        if new_text != self._status_text:
            self._status_text = new_text
            self.update()

    def _paint_status_banner(self, painter: QPainter, phys_w: float) -> None:
        if not self._status_text:
            return
        font_family = "Microsoft YaHei UI" if sys.platform == "win32" else "PingFang SC"
        scale = max(0.85, min(1.8, self._cell_px / 63.0))
        font = QFont(font_family)
        font.setPixelSize(int(round(13 * scale)))
        font.setBold(True)
        fm = QFontMetricsF(font)
        tw = fm.horizontalAdvance(self._status_text)
        th = fm.height()
        pad_x = 12.0 * scale
        pad_y = 5.0 * scale
        bw = tw + pad_x * 2
        bh = th + pad_y * 2
        bx = max(12.0, (phys_w - bw) * 0.5)
        by = 14.0 * scale

        rect = QRectF(bx, by, bw, bh)
        path = QPainterPath()
        path.addRoundedRect(rect, 6.0 * scale, 6.0 * scale)
        painter.fillPath(path, QColor(12, 16, 22, 220))
        painter.setPen(QPen(QColor("#38BDF8"), 1.2))
        painter.drawPath(path)
        painter.setFont(font)
        painter.setPen(QColor("#F8FAFC"))
        baseline_y = by + (bh - th) / 2.0 + fm.ascent()
        painter.drawText(QPointF(bx + pad_x, baseline_y), self._status_text)

    def paintEvent(self, event) -> None:
        if not self._tags and not self._region_summaries and not self._status_text:
            return
        painter = QPainter(self)
        # OverlayTag 坐标与 cell_px 均以抓帧物理像素为单位；按 1/dpr 反向缩放，确保与游戏画面 1:1 像素对齐
        dpr = float(self.devicePixelRatioF())
        if dpr > 0.0 and abs(dpr - 1.0) > 1e-3:
            painter.scale(1.0 / dpr, 1.0 / dpr)
        if self._tags:
            paint_overlay_tags(
                painter=painter,
                tags=self._tags,
                display_cfg=self.display_cfg,
                cell_px=self._cell_px,
                debug_boxes=self.debug_boxes,
            )
        if self._region_summaries:
            paint_region_summaries(
                painter=painter,
                summaries=self._region_summaries,
                display_cfg=self.display_cfg,
                cell_px=self._cell_px,
            )
        if self._status_text:
            phys_w = float(self.width()) * (dpr if dpr > 0.0 else 1.0)
            self._paint_status_banner(painter, phys_w)
        painter.end()
