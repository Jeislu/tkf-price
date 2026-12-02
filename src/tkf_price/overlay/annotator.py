"""无头离线截图渲染器（供命令行批量验证与生成可视化标注图）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tkf_price.config import DisplayConfig
from tkf_price.models import OverlayTag, PriceSource, ValueTier

_FONT_CANDIDATES = [
    # macOS 常见中文字体
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    # Windows 常见中文字体
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    # Linux 常见中文字体
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _hex_to_rgba(hex_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = hex_str.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha


def _tier_rgba(tier: ValueTier, cfg: DisplayConfig, alpha: int = 255) -> tuple[int, int, int, int]:
    if tier == ValueTier.RED:
        return _hex_to_rgba(cfg.colors.red, alpha)
    if tier == ValueTier.PURPLE:
        return _hex_to_rgba(cfg.colors.purple, alpha)
    if tier == ValueTier.BLUE:
        return _hex_to_rgba(cfg.colors.blue, alpha)
    return _hex_to_rgba(cfg.colors.white, alpha)


def render_tags_on_bgr(
    bgr_frame: np.ndarray,
    tags: list[OverlayTag],
    display_cfg: DisplayConfig,
    cell_px: float = 63.0,
    debug_boxes: bool = False,
) -> np.ndarray:
    """将价签直接渲染到 BGR 截图副本上（无需 GUI 事件循环）。"""
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    scale = max(0.75, min(2.2, cell_px / 63.0))
    flea_bg = _hex_to_rgba(display_cfg.colors.badge_flea_bg, 235)
    flea_fg = _hex_to_rgba(display_cfg.colors.badge_flea_fg, 255)
    trader_bg = _hex_to_rgba(display_cfg.colors.badge_trader_bg, 235)
    trader_fg = _hex_to_rgba(display_cfg.colors.badge_trader_fg, 255)
    low_fg = _hex_to_rgba(display_cfg.colors.low_confidence, 230)

    for tag in tags:
        if debug_boxes:
            box_col = (34, 197, 94, 210) if not tag.is_low_confidence else (245, 158, 11, 210)
            draw.rectangle(
                [tag.x, tag.y, tag.x + tag.w - 1, tag.y + tag.h - 1],
                outline=box_col,
                width=1,
            )

        font_sz = max(10, int(round(display_cfg.base_font_size * scale)))
        is_inspect_card = bool(tag.detail_text) and tag.matched_via == "inspect_weapon"
        if is_inspect_card:
            font_sz = max(13, int(round((display_cfg.base_font_size + 4) * scale)))
        elif tag.w <= int(72 * scale) and len(tag.price_text) >= 6:
            font_sz = max(8, int(round(font_sz * 0.76)))
        elif tag.w <= int(72 * scale) and len(tag.price_text) >= 5:
            font_sz = max(9, int(round(font_sz * 0.84)))
        price_font = _load_cjk_font(font_sz)
        badge_font = _load_cjk_font(max(8, int(round(font_sz * 0.76))))

        pb = draw.textbbox((0, 0), tag.price_text, font=price_font)
        price_w = pb[2] - pb[0]
        price_h = pb[3] - pb[1]

        has_badge = bool(tag.badge_text)
        if has_badge:
            bb = draw.textbbox((0, 0), tag.badge_text, font=badge_font)
            badge_w = (bb[2] - bb[0]) + int(round(3 * scale))
            badge_h = (bb[3] - bb[1]) + int(round(3 * scale))
            gap = int(round(2 * scale))
        else:
            badge_w, badge_h, gap = 0, 0, 0

        pad_x = max(1, int(round((5.0 if is_inspect_card else 2.0) * scale)))
        pad_y = max(1, int(round((3.0 if is_inspect_card else 1.5) * scale)))
        detail_font = _load_cjk_font(max(10, int(round(10.5 * scale)))) if is_inspect_card else None
        detail_w, detail_h, detail_gap = 0, 0, 0
        title_suffix = " 整枪改配" if is_inspect_card else ""
        suffix_w = 0
        if is_inspect_card and detail_font is not None:
            sb = draw.textbbox((0, 0), title_suffix, font=detail_font)
            suffix_w = sb[2] - sb[0]
            db_box = draw.textbbox((0, 0), tag.detail_text, font=detail_font)
            detail_w = db_box[2] - db_box[0]
            detail_h = db_box[3] - db_box[1]
            detail_gap = max(2, int(round(3 * scale)))

        line1_w = badge_w + gap + price_w + suffix_w
        line1_h = max(price_h, badge_h)
        pill_w = pad_x * 2 + max(line1_w, detail_w)
        pill_h = line1_h + (detail_gap + detail_h if is_inspect_card else 0) + pad_y * 2 + 2

        # 若 1x1 格胶囊宽于 66% 格宽，二次微缩字号以保护右下角堆叠数量/耐久可读性
        if (not is_inspect_card) and tag.w <= int(72 * scale) and pill_w > int(tag.w * 0.66) and font_sz > 8:
            shrink = max(0.74, (tag.w * 0.66) / max(1.0, float(pill_w)))
            font_sz = max(8, int(round(font_sz * shrink)))
            price_font = _load_cjk_font(font_sz)
            badge_font = _load_cjk_font(max(7, int(round(font_sz * 0.76))))
            pb = draw.textbbox((0, 0), tag.price_text, font=price_font)
            price_w = pb[2] - pb[0]
            price_h = pb[3] - pb[1]
            if has_badge:
                bb = draw.textbbox((0, 0), tag.badge_text, font=badge_font)
                badge_w = (bb[2] - bb[0]) + max(2, int(round(2.5 * scale)))
                badge_h = (bb[3] - bb[1]) + max(2, int(round(2.5 * scale)))
                gap = max(1, int(round(1.5 * scale)))
            pill_w = pad_x * 2 + badge_w + gap + price_w
            pill_h = max(price_h, badge_h) + pad_y * 2 + 2

        if tag.anchor == "top":
            px = tag.x + 2
            py = tag.y + 1
        else:
            px = tag.x + 2
            py = max(tag.y + 1, tag.y + tag.h - pill_h - 2)

        outline = (255, 255, 255, 42)
        if tag.tier == ValueTier.RED and not tag.is_low_confidence:
            outline = _tier_rgba(ValueTier.RED, display_cfg, 240)
        elif tag.tier == ValueTier.PURPLE and not tag.is_low_confidence:
            outline = _tier_rgba(ValueTier.PURPLE, display_cfg, 160)

        draw.rounded_rectangle(
            [px, py, px + pill_w, py + pill_h],
            radius=max(2, int(round(3 * scale))),
            fill=(12, 14, 18, 215),
            outline=outline,
            width=1,
        )

        cur_x = px + pad_x
        line1_y = py + pad_y
        if has_badge:
            b_bg = flea_bg if tag.source == PriceSource.FLEA else trader_bg
            b_fg = flea_fg if tag.source == PriceSource.FLEA else trader_fg
            by0 = line1_y + (line1_h - badge_h) // 2 if is_inspect_card else py + (pill_h - badge_h) // 2
            draw.rounded_rectangle(
                [cur_x, by0, cur_x + badge_w, by0 + badge_h],
                radius=2,
                fill=b_bg,
            )
            bb = draw.textbbox((0, 0), tag.badge_text, font=badge_font)
            draw.text(
                (cur_x + (badge_w - (bb[2] - bb[0])) // 2 - bb[0], by0 + (badge_h - (bb[3] - bb[1])) // 2 - bb[1]),
                tag.badge_text,
                font=badge_font,
                fill=b_fg,
            )
            cur_x += badge_w + gap

        p_col = low_fg if (tag.is_low_confidence and tag.price <= 0) else _tier_rgba(
            tag.tier, display_cfg, 200 if tag.is_low_confidence else 255
        )
        text_y1 = (
            line1_y + (line1_h - price_h) // 2 - pb[1]
            if is_inspect_card
            else py + (pill_h - price_h) // 2 - pb[1]
        )
        draw.text(
            (cur_x - pb[0], text_y1),
            tag.price_text,
            font=price_font,
            fill=p_col,
        )
        if is_inspect_card and detail_font is not None:
            sb = draw.textbbox((0, 0), title_suffix, font=detail_font)
            draw.text(
                (cur_x + price_w - sb[0], line1_y + (line1_h - (sb[3] - sb[1])) // 2 - sb[1]),
                title_suffix,
                font=detail_font,
                fill=(186, 230, 253, 230),
            )
            db_box = draw.textbbox((0, 0), tag.detail_text, font=detail_font)
            draw.text(
                (px + pad_x - db_box[0], line1_y + line1_h + detail_gap - db_box[1]),
                tag.detail_text,
                font=detail_font,
                fill=(226, 232, 240, 235),
            )

        if debug_boxes and tag.item_name:
            dbg_font = _load_cjk_font(max(9, int(round(9 * scale))))
            draw.text(
                (tag.x + 2, tag.y + 1),
                f"{tag.item_name[:8]}({tag.confidence:.2f})",
                font=dbg_font,
                fill=(167, 243, 208, 235),
            )

    out_rgb = Image.alpha_composite(base, layer).convert("RGB")
    return cv2.cvtColor(np.array(out_rgb), cv2.COLOR_RGB2BGR)
