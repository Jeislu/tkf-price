#!/usr/bin/env python3
"""Step 4B-5 高仿真零泄露 4 类检测器训练数据集生成器（支持 RTMDet-tiny / D-FINE / COCO 格式）。

4 个目标类别（0-indexed，兼容纯 Apache-2.0 检测器与标准 COCO JSON）：
  0: item_box        — 仓库/背包/胸挂/口袋/安全箱/容器弹窗/角色穿戴槽中的已占物品格（不含空槽与检视窗内部）
  1: popup_window    — 浮动容器弹窗（支持 1~3 层重叠）
  2: inspect_window  — 武器/单品检视弹窗（含黑底 3D 预览区、红 [X]、底部 1×1 配件槽与属性条）
  3: shortname_text  — 每个可见物品格右上角的紧凑简称文本框（直喂 rec-only，结构性取代 Wave 2/3 DBNet）

零泄露红线：
  - 仅使用本地 `data/tarkov_prices.db` 与 `data/icons/*.webp` 官方透明素材；
  - 强制独立种子区间（默认 train_seed=500_000_000, val_seed=600_000_000），与 dev/dev_hard_v2/dev_calib/holdout 完全隔离；
  - 绝不读取 `auto_gt/holdout/` 或任何实拍评测集。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tkf_price.config import load_config
from tkf_price.data.price_db import PriceDatabase
from tkf_price.models import ItemRecord

CLASSES: tuple[str, ...] = (
    "item_box",
    "popup_window",
    "inspect_window",
    "shortname_text",
)

TARKOV_BG_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "default": (22, 25, 28),
    "black": (17, 19, 21),
    "grey": (36, 39, 42),
    "blue": (24, 34, 46),
    "violet": (42, 26, 48),
    "green": (25, 38, 28),
    "yellow": (52, 46, 22),
    "orange": (56, 35, 20),
    "red": (54, 24, 24),
    "": (22, 25, 28),
}

_CJK_FONT_PATHS: tuple[str, ...] = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/Deng.ttf",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)

_ASCII_FONT_PATHS: tuple[str, ...] = (
    "C:/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/consola.ttf",
    *_CJK_FONT_PATHS,
)

_EQUIP_SLOT_SPECS: tuple[tuple[str, int, int, int, int, tuple[str, ...]], ...] = (
    ("耳机", 65, 164, 2, 2, ("headphones",)),
    ("头部装备", 249, 164, 2, 2, ("helmet",)),
    ("面部装备", 433, 164, 2, 2, ("facecover",)),
    ("臂带", 65, 316, 2, 1, ("armband",)),
    ("身体护甲", 249, 332, 2, 2, ("armor",)),
    ("眼部装备", 433, 330, 2, 2, ("eyewear",)),
    ("狗牌", 65, 405, 2, 1, ("dogtag",)),
    ("主武器(吊索)", 65, 500, 5, 2, ("gun", "preset")),
    ("枪套", 433, 499, 2, 2, ("pistol",)),
    ("主武器(背部)", 65, 668, 5, 2, ("gun", "preset")),
    ("刀鞘", 432, 668, 2, 2, ("knife",)),
)

_INSPECT_EMPTY_SLOTS: tuple[str, ...] = (
    "基座",
    "准星",
    "照门",
    "前握把",
    "枪托",
    "枪口",
    "瞄准镜",
    "战术配件",
    "枪膛",
    "拉机柄",
    "弹匣",
    "护木",
    "枪管",
    "防尘盖",
    "手枪式握把",
    "导气箍",
)

_POPUP_TITLES: tuple[str, ...] = (
    "弹药箱",
    "幸运Scav垃圾箱",
    "医疗箱",
    "文件包",
    "钥匙收纳工具",
    "物品箱",
    "武器箱",
    "弹匣箱",
    "食品保温箱",
    "注射器收纳盒",
    "狗牌收纳盒",
    "T H I C C 物品箱",
    "钱箱",
    "手雷箱",
    "Ammo case",
    "Medcase",
)

_RESOLUTION_CHOICES: tuple[tuple[int, int, int, float], ...] = (
    (1920, 1080, 63, 0.36),
    (2560, 1440, 84, 0.24),
    (1920, 1200, 63, 0.08),
    (2560, 1600, 84, 0.06),
    (1728, 1080, 63, 0.07),
    (1440, 1080, 63, 0.06),
    (2304, 1440, 84, 0.05),
    (1920, 1440, 84, 0.04),
    (3440, 1440, 84, 0.04),
)

_NEGATIVE_SUBKINDS: tuple[str, ...] = (
    "flea_market",
    "trader_shop",
    "main_menu",
    "outdoor_3d_day",
    "outdoor_3d_night",
    "loading_screen",
    "weapon_modding",
)


@dataclass(slots=True)
class _BoxRec:
    cls_id: int
    x: int
    y: int
    w: int
    h: int
    z_layer: int = 0


def _is_ascii_only(s: str) -> bool:
    return all(ord(ch) < 128 for ch in s)


class _WorkerState:
    """每个并行工作进程本地持有的图标与字体缓存，避免跨进程序列化大对象。"""

    def __init__(self, db_path: Path, icons_dir: Path, mode: str = "pve") -> None:
        self.db = PriceDatabase(db_path, mode=mode)
        self.icons_dir = icons_dir
        self.cjk_fonts = [p for p in _CJK_FONT_PATHS if Path(p).exists()]
        self.ascii_fonts = [p for p in _ASCII_FONT_PATHS if Path(p).exists()]
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
        self._sprite_cache: dict[str, Image.Image | None] = {}

        self.all_items: list[ItemRecord] = []
        self.by_dims: dict[tuple[int, int], list[ItemRecord]] = {}
        self.guns: list[ItemRecord] = []
        self.mods: list[ItemRecord] = []
        self.keys_and_small: list[ItemRecord] = []
        self.big_cases: list[ItemRecord] = []
        self.by_tag: dict[str, list[ItemRecord]] = {}

        for it in self.db.all_items():
            if not it.tags:
                continue
            if it.width <= 0 or it.height <= 0:
                continue
            if not (icons_dir / f"{it.uid}.webp").exists():
                continue
            self.all_items.append(it)
            self.by_dims.setdefault((it.width, it.height), []).append(it)
            for t in it.tags:
                self.by_tag.setdefault(t, []).append(it)
            if "gun" in it.tags or "preset" in it.tags:
                self.guns.append(it)
            if "mods" in it.tags or (it.width == 1 and it.height == 1 and "gun" not in it.tags):
                self.mods.append(it)
            if it.width == 1 and it.height == 1:
                self.keys_and_small.append(it)
            if it.width * it.height >= 9:
                self.big_cases.append(it)

        # 预热常用精灵路径映射（懒加载并限制单进程缓存上限，保证内存温和）
        self._sprite_limit = 2200

    def get_font(
        self,
        size: int,
        prefer_ascii: bool,
        rng: random.Random,
    ) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        pool = self.ascii_fonts if prefer_ascii else self.cjk_fonts
        if not pool:
            return ImageFont.load_default()
        path = rng.choice(pool[:4]) if len(pool) >= 2 else pool[0]
        key = (path, max(8, int(size)))
        cached = self._font_cache.get(key)
        if cached is not None:
            return cached
        try:
            f = ImageFont.truetype(path, key[1])
            self._font_cache[key] = f
            return f
        except OSError:
            return ImageFont.load_default()

    def load_sprite(self, uid: str) -> Image.Image | None:
        if uid in self._sprite_cache:
            return self._sprite_cache[uid]
        p = self.icons_dir / f"{uid}.webp"
        if not p.exists():
            self._sprite_cache[uid] = None
            return None
        try:
            with Image.open(p) as im:
                rgba = im.convert("RGBA").copy()
        except Exception:
            rgba = None
        if len(self._sprite_cache) >= self._sprite_limit:
            # 简单淘汰早期缓存避免内存无限增长
            for k in list(self._sprite_cache.keys())[:500]:
                self._sprite_cache.pop(k, None)
        self._sprite_cache[uid] = rgba
        return rgba


_WORKER: _WorkerState | None = None


def _init_worker(db_path_str: str, icons_dir_str: str, mode: str) -> None:
    global _WORKER
    _WORKER = _WorkerState(Path(db_path_str), Path(icons_dir_str), mode=mode)


def _draw_empty_mesh_grid(
    canvas: Image.Image,
    gx: int,
    gy: int,
    cols: int,
    rows: int,
    cell_px: int,
    border_rgb: tuple[int, int, int] = (74, 80, 86),
    bg_rgb: tuple[int, int, int] = (18, 21, 24),
) -> None:
    w = cols * cell_px + 1
    h = rows * cell_px + 1
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[:, :] = bg_rgb
    yy, xx = np.indices((h, w))
    diag = ((xx + yy) % 4) == 0
    arr[diag] = np.clip(np.array(bg_rgb, dtype=np.int16) + 6, 0, 255).astype(np.uint8)
    for c in range(cols + 1):
        cx = min(w - 1, c * cell_px)
        arr[:, cx] = border_rgb
    for r in range(rows + 1):
        ry = min(h - 1, r * cell_px)
        arr[ry, :] = border_rgb
    patch = Image.fromarray(arr, mode="RGB")
    canvas.paste(patch, (gx, gy))


def _draw_chrome(
    canvas: Image.Image,
    w: int,
    h: int,
    cell_px: int,
    rng: random.Random,
    st: _WorkerState,
) -> None:
    draw = ImageDraw.Draw(canvas)
    scale = cell_px / 63.0
    # 轻微渐变/暗噪底色（贴合真实塔科夫角色页暗蓝灰环境）
    base_rgb = (rng.randint(12, 20), rng.randint(15, 23), rng.randint(18, 27))
    draw.rectangle([0, 0, w, h], fill=base_rgb)

    top_h = int(round(46 * scale))
    draw.rectangle([0, 0, w, top_h], fill=(18, 21, 25))
    draw.line([(0, top_h), (w, top_h)], fill=(54, 60, 66), width=1)
    tabs = ("总览", "装备", "健康", "自定义", "技能", "地图", "任务", "成就", "转生")
    tab_font = st.get_font(max(10, int(round(13.5 * scale))), False, rng)
    tx = int(round(14 * scale))
    tab_w = int(round(108 * scale))
    for i, lbl in enumerate(tabs):
        if tx + tab_w > w - int(round(140 * scale)):
            break
        active = i == 1
        bg = (210, 214, 218) if active else (24, 29, 34)
        fg = (18, 20, 22) if active else (168, 174, 180)
        draw.rectangle([tx, int(round(7 * scale)), tx + tab_w, top_h - 4], fill=bg)
        draw.text((tx + int(round(24 * scale)), int(round(13 * scale))), lbl, font=tab_font, fill=fg)
        tx += tab_w + int(round(6 * scale))

    bal_font = st.get_font(max(10, int(round(13 * scale))), True, rng)
    draw.text(
        (w - int(round(255 * scale)), int(round(49 * scale))),
        f"P {rng.randint(15000, 9900000):,}   E {rng.randint(50, 9000)}   $ {rng.randint(100, 15000)}",
        font=bal_font,
        fill=(195, 200, 205),
    )

    # 底部状态栏 + 快捷栏 1..0
    bot_y = h - int(round(32 * scale))
    draw.rectangle([0, bot_y, w, h], fill=(14, 16, 19))
    draw.line([(0, bot_y), (w, bot_y)], fill=(48, 54, 58), width=1)
    qb_y = h - int(round(112 * scale))
    qb_x0 = int(round(w * 0.28))
    qb_sz = int(round(56 * scale))
    qb_font = st.get_font(max(9, int(round(10 * scale))), True, rng)
    for qi in range(min(9, max(4, int((w * 0.44) // max(1, qb_sz + 4))))):
        qx = qb_x0 + qi * (qb_sz + int(round(4 * scale)))
        draw.rectangle([qx, qb_y, qx + qb_sz, qb_y + qb_sz], fill=(20, 23, 26), outline=(66, 72, 78))
        draw.text((qx + 4, qb_y + 2), str((qi + 1) % 10), font=qb_font, fill=(175, 180, 186))

    # 左下角负重/血量/能量/水分 HUD
    hud_font = st.get_font(max(11, int(round(16 * scale))), True, rng)
    draw.text(
        (int(round(52 * scale)), h - int(round(170 * scale))),
        f"{rng.uniform(4.0, 52.0):.1f}kg   440/440   100/100   100/100",
        font=hud_font,
        fill=(175, 195, 175),
    )


def _paste_item(
    canvas: Image.Image,
    gx: int,
    gy: int,
    c0: int,
    r0: int,
    item: ItemRecord,
    cell_px: int,
    rng: random.Random,
    st: _WorkerState,
    *,
    rotate_cw: bool = False,
    stack_count: int = 1,
    add_fir: bool = False,
    add_insured: bool = False,
    hotkey_digit: str = "",
    clip_rect: tuple[int, int, int, int] | None = None,
    z_layer: int = 0,
    forced_dims: tuple[int, int] | None = None,
    emit_labels: bool = True,
) -> tuple[_BoxRec | None, _BoxRec | None]:
    sprite = st.load_sprite(item.uid)
    if sprite is None:
        return None, None
    if forced_dims is not None:
        cols, rows = forced_dims
        sp = sprite
    elif rotate_cw and item.width != item.height:
        sp = sprite.rotate(-90, expand=True)
        cols, rows = item.height, item.width
    else:
        sp = sprite
        cols, rows = item.width, item.height

    x = gx + c0 * cell_px
    y = gy + r0 * cell_px
    w = cols * cell_px + 1
    h = rows * cell_px + 1

    cell_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(cell_img)
    bg_rgb = TARKOV_BG_COLORS_RGB.get(item.background_color, (24, 28, 32))
    jitter = rng.randint(-4, 4)
    bg_fill = (
        max(10, min(84, bg_rgb[0] + jitter)),
        max(10, min(84, bg_rgb[1] + jitter)),
        max(10, min(84, bg_rgb[2] + jitter)),
        255,
    )
    cdraw.rectangle([1, 1, w - 2, h - 2], fill=bg_fill)
    if w >= 24 and h >= 24 and rng.random() < 0.80:
        mesh = np.array(cell_img, dtype=np.uint8)
        my, mx = np.indices((h, w))
        m = (((mx + my) % 4) == 0) & (my >= 1) & (my < h - 1) & (mx >= 1) & (mx < w - 1)
        mesh[m, :3] = np.clip(mesh[m, :3].astype(np.int16) + 5, 0, 255).astype(np.uint8)
        cell_img = Image.fromarray(mesh, mode="RGBA")
        cdraw = ImageDraw.Draw(cell_img)

    # 缩放精灵：装备槽（如 2×1 臂带槽放 1×1 臂带）居中保持比例贴合真实客户端
    if forced_dims is not None and (item.width != cols or item.height != rows):
        sc_sp = min((w - 4) / max(1, sp.width), (h - 4) / max(1, sp.height))
        nw = max(8, int(round(sp.width * sc_sp)))
        nh = max(8, int(round(sp.height * sc_sp)))
        sp_resized = sp.resize((nw, nh), Image.Resampling.LANCZOS)
        cell_img.alpha_composite(sp_resized, ((w - nw) // 2, (h - nh) // 2))
    else:
        sp_resized = sp.resize((w, h), Image.Resampling.LANCZOS)
        cell_img.alpha_composite(sp_resized, (0, 0))

    if add_insured:
        cdraw.rectangle([1, 1, w - 2, h - 2], outline=(196, 138, 34, 232), width=2)
    b_col = rng.randint(74, 98)
    cdraw.rectangle([0, 0, w - 1, h - 1], outline=(b_col, b_col + 6, b_col + 12, 255), width=1)

    scale = cell_px / 63.0
    sn_local: tuple[int, int, int, int] | None = None
    sn_text = (item.short_name or "").strip()
    if sn_text and rng.random() < 0.98:
        sn_sz = max(9, int(round(rng.uniform(9.8, 11.8) * scale)))
        sn_font = st.get_font(sn_sz, _is_ascii_only(sn_text), rng)
        tb = cdraw.textbbox((0, 0), sn_text, font=sn_font)
        tw_t = tb[2] - tb[0]
        min_tx = max(1, int(round(rng.uniform(1.5, 3.0) * scale)))
        rmargin = max(2, int(round(rng.uniform(2.0, 4.0) * scale)))
        tx = max(min_tx, w - tw_t - rmargin)
        ty = max(1, int(round(rng.uniform(1.5, 3.2) * scale))) - tb[1]
        lum = rng.randint(194, 224)
        cdraw.text((tx + 1, ty + 1), sn_text, font=sn_font, fill=(6, 8, 10, 235))
        cdraw.text((tx, ty), sn_text, font=sn_font, fill=(lum, lum + 3, lum + 5, 248))
        # 紧贴字形并留出 2px 水平 + 1px 垂直安全余量，供直喂 rec-only 不切笔画
        sb_x0 = max(1, int(tx + tb[0] - 2))
        sb_y0 = max(1, int(ty + tb[1] - 1))
        sb_x1 = min(w - 1, int(tx + tb[2] + 3))
        sb_y1 = min(h - 1, int(ty + tb[3] + 2))
        if sb_x1 - sb_x0 >= 6 and sb_y1 - sb_y0 >= 6:
            sn_local = (sb_x0, sb_y0, sb_x1 - sb_x0, sb_y1 - sb_y0)

    if hotkey_digit:
        hk_box = max(11, int(round(13 * scale)))
        cdraw.rectangle([2, 2, 2 + hk_box, 2 + hk_box], fill=(18, 20, 22, 224), outline=(95, 102, 108, 220))
        hk_font = st.get_font(max(9, int(round(10 * scale))), True, rng)
        cdraw.text((5, 2), hotkey_digit, font=hk_font, fill=(220, 224, 228, 255))

    if stack_count == 1 and any(t in ("keys", "meds", "armor") for t in item.tags) and rng.random() < 0.35:
        dur_str = rng.choice(("40/40", "25/25", "100/100", "38/40", "70/70", "1/1"))
        df = st.get_font(max(8, int(round(9.5 * scale))), True, rng)
        db = cdraw.textbbox((0, 0), dur_str, font=df)
        dh_s = db[3] - db[1]
        dx_s = max(3, int(round(3 * scale)))
        dy_s = h - dh_s - max(3, int(round(3 * scale))) - db[1]
        cdraw.text((dx_s + 1, dy_s + 1), dur_str, font=df, fill=(6, 8, 10, 235))
        cdraw.text((dx_s, dy_s), dur_str, font=df, fill=(210, 214, 216, 245))
    elif "magazine" in item.tags and rng.random() < 0.65:
        mag_str = rng.choice(("30/30", "0/30", "20/20", "10/10", "60/60", "0/20"))
        mf = st.get_font(max(8, int(round(9.5 * scale))), True, rng)
        mb = cdraw.textbbox((0, 0), mag_str, font=mf)
        mw_s, mh_s = mb[2] - mb[0], mb[3] - mb[1]
        mx_s = w - mw_s - max(3, int(round(3 * scale)))
        my_s = h - mh_s - max(3, int(round(3 * scale))) - mb[1]
        cdraw.text((mx_s + 1, my_s + 1), mag_str, font=mf, fill=(6, 8, 10, 235))
        cdraw.text((mx_s, my_s), mag_str, font=mf, fill=(212, 216, 218, 245))

    if stack_count > 1:
        stk_str = str(stack_count)
        sf = st.get_font(max(9, int(round(10.5 * scale))), True, rng)
        sb = cdraw.textbbox((0, 0), stk_str, font=sf)
        sw_s, sh_s = sb[2] - sb[0], sb[3] - sb[1]
        sx = w - sw_s - max(3, int(round(3.5 * scale)))
        sy = h - sh_s - max(3, int(round(3.5 * scale))) - sb[1]
        cdraw.text((sx + 1, sy + 1), stk_str, font=sf, fill=(6, 8, 10, 235))
        cdraw.text((sx, sy), stk_str, font=sf, fill=(214, 218, 220, 250))
    elif add_fir:
        r_dot = max(4, int(round(5.5 * scale)))
        cx_d = w - r_dot - max(3, int(round(4 * scale)))
        cy_d = h - r_dot - max(3, int(round(4 * scale)))
        cdraw.ellipse(
            [cx_d - r_dot, cy_d - r_dot, cx_d + r_dot, cy_d + r_dot],
            fill=(28, 32, 34, 220),
            outline=(175, 182, 185, 235),
            width=1,
        )

    vx0, vy0, vx1, vy1 = x, y, x + w, y + h
    cx0, cy0, cx1, cy1 = 0, 0, w, h
    if clip_rect is not None:
        rx0, ry0, rx1, ry1 = clip_rect
        vx0 = max(x, rx0)
        vy0 = max(y, ry0)
        vx1 = min(x + w, rx1)
        vy1 = min(y + h, ry1)
        if vx1 - vx0 < int(cell_px * 0.42) or vy1 - vy0 < int(cell_px * 0.42):
            return None, None
        cx0, cy0, cx1, cy1 = vx0 - x, vy0 - y, vx1 - x, vy1 - y

    fw, fh = canvas.size
    if vx1 <= 0 or vy1 <= 0 or vx0 >= fw or vy0 >= fh:
        return None, None
    # 严防贴图越界屏幕边界
    dvx0, dvy0 = max(0, vx0), max(0, vy0)
    dvx1, dvy1 = min(fw, vx1), min(fh, vy1)
    if dvx1 - dvx0 < int(cell_px * 0.40) or dvy1 - dvy0 < int(cell_px * 0.40):
        return None, None
    cx0 += dvx0 - vx0
    cy0 += dvy0 - vy0
    cx1 -= vx1 - dvx1
    cy1 -= vy1 - dvy1
    vx0, vy0, vx1, vy1 = dvx0, dvy0, dvx1, dvy1

    cropped = cell_img.crop((cx0, cy0, cx1, cy1))
    canvas.paste(cropped.convert("RGB"), (vx0, vy0), cropped.split()[3])
    if not emit_labels:
        return None, None

    item_box = _BoxRec(cls_id=0, x=vx0, y=vy0, w=vx1 - vx0, h=vy1 - vy0, z_layer=z_layer)
    sn_box: _BoxRec | None = None
    if sn_local is not None:
        lx, ly, lw, lh = sn_local
        gx0 = max(vx0, x + lx)
        gy0 = max(vy0, y + ly)
        gx1 = min(vx1, x + lx + lw)
        gy1 = min(vy1, y + ly + lh)
        # 仅保留至少 65% 面积仍在可见视口内的简称文本框
        if gx1 - gx0 >= 6 and gy1 - gy0 >= 6 and ((gx1 - gx0) * (gy1 - gy0)) >= 0.65 * (lw * lh):
            sn_box = _BoxRec(cls_id=3, x=gx0, y=gy0, w=gx1 - gx0, h=gy1 - gy0, z_layer=z_layer)
    return item_box, sn_box


def _pack_panel(
    canvas: Image.Image,
    gx: int,
    gy: int,
    cols: int,
    rows: int,
    cell_px: int,
    rng: random.Random,
    st: _WorkerState,
    *,
    fill_ratio: float,
    z_layer: int,
    clip_rect: tuple[int, int, int, int] | None = None,
    y_offset: int = 0,
    prefer_big_or_guns: bool = False,
) -> list[_BoxRec]:
    occ = np.zeros((rows, cols), dtype=bool)
    eff_gy = gy + y_offset
    out: list[_BoxRec] = []
    target = int(cols * rows * fill_ratio)
    filled = 0

    for _ in range(cols * rows * 3):
        if filled >= target:
            break
        free = np.argwhere(~occ)
        if free.size == 0:
            break
        r0, c0 = map(int, free[rng.randrange(len(free))])
        max_w = 0
        while c0 + max_w < cols and not occ[r0, c0 + max_w]:
            max_w += 1
        max_h = 0
        while r0 + max_h < rows and not occ[r0 + max_h, c0]:
            max_h += 1

        pick_r = rng.random()
        item: ItemRecord | None = None
        if prefer_big_or_guns and pick_r < 0.20 and st.big_cases and max_w >= 3 and max_h >= 3:
            cands = [it for it in st.big_cases if (it.width <= max_w and it.height <= max_h) or (it.height <= max_w and it.width <= max_h)]
            if cands:
                item = rng.choice(cands)
        elif pick_r < 0.24 and st.guns and max(max_w, max_h) >= 4:
            cands = [it for it in st.guns if (it.width <= max_w and it.height <= max_h) or (it.height <= max_w and it.width <= max_h)]
            if cands:
                item = rng.choice(cands)
        elif pick_r < 0.65 and st.keys_and_small:
            item = rng.choice(st.keys_and_small)

        if item is None:
            for _try in range(12):
                cand = rng.choice(st.all_items)
                if (cand.width <= max_w and cand.height <= max_h) or (cand.height <= max_w and cand.width <= max_h):
                    item = cand
                    break
        if item is None:
            continue

        can_norm = item.width <= max_w and item.height <= max_h
        can_rot = item.width != item.height and item.height <= max_w and item.width <= max_h
        if can_norm and can_rot:
            rotate_cw = rng.random() < (0.45 if ("gun" in item.tags or item.width >= 3) else 0.30)
        elif can_rot:
            rotate_cw = True
        elif can_norm:
            rotate_cw = False
        else:
            continue

        dw = item.height if rotate_cw else item.width
        dh = item.width if rotate_cw else item.height
        if c0 + dw > cols or r0 + dh > rows or np.any(occ[r0 : r0 + dh, c0 : c0 + dw]):
            continue

        stack_count = 1
        if item.stack_max_size > 1 and ("ammo" in item.tags or item.stack_max_size >= 1000):
            if item.stack_max_size >= 1000:
                stack_count = rng.choice([s for s in (5000, 15000, 50000, 120000, 500000) if s <= item.stack_max_size] or [item.stack_max_size])
            else:
                stack_count = rng.choice([s for s in (15, 20, 30, 40, 50, 60) if s <= item.stack_max_size] or [item.stack_max_size])

        ib, sb = _paste_item(
            canvas,
            gx,
            eff_gy,
            c0,
            r0,
            item,
            cell_px,
            rng,
            st,
            rotate_cw=rotate_cw,
            stack_count=stack_count,
            add_fir=(stack_count == 1 and rng.random() < 0.28),
            add_insured=(rng.random() < 0.12),
            hotkey_digit=(rng.choice(("4", "5", "6", "7")) if dw == 1 and dh == 1 and "meds" in item.tags and rng.random() < 0.14 else ""),
            clip_rect=clip_rect,
            z_layer=z_layer,
        )
        if ib is not None:
            occ[r0 : r0 + dh, c0 : c0 + dw] = True
            filled += dw * dh
            out.append(ib)
            if sb is not None:
                out.append(sb)
    return out


def _draw_equipment_slots(
    canvas: Image.Image,
    cell_px: int,
    rng: random.Random,
    st: _WorkerState,
) -> list[_BoxRec]:
    """绘制左侧角色装备区（含真实暗纹空槽占位 + 随机比例填充实装物品）。"""
    scale = cell_px / 63.0
    fw, fh = canvas.size
    draw = ImageDraw.Draw(canvas)
    hdr_font = st.get_font(max(9, int(round(11 * scale))), False, rng)
    out: list[_BoxRec] = []
    # 角色剪影背景块
    draw.rectangle(
        [int(round(160 * scale)), int(round(130 * scale)), int(round(415 * scale)), int(round(780 * scale))],
        fill=(22, 25, 29),
    )

    for lbl, bx_1080, by_1080, sc, sr, pref_tags in _EQUIP_SLOT_SPECS:
        x = int(round(bx_1080 * scale))
        y = int(round(by_1080 * scale))
        w = sc * cell_px + 1
        h = sr * cell_px + 1
        if x + w > int(fw * 0.44) or y + h > fh - int(round(125 * scale)):
            continue
        # 标题条
        draw.text((x + 2, max(48, y - int(round(16 * scale)))), lbl, font=hdr_font, fill=(160, 166, 172))
        # 空槽底纹
        _draw_empty_mesh_grid(canvas, x, y, 1, 1, cell_px, border_rgb=(66, 72, 78), bg_rgb=(17, 19, 22))
        draw.rectangle([x, y, x + w - 1, y + h - 1], fill=(18, 21, 24), outline=(70, 76, 82))
        # 淡灰武器/装备剪影斜线（空槽负样本，训练模型不误报空装备槽）
        if rng.random() < 0.50:
            item_pool: list[ItemRecord] = []
            for t in pref_tags:
                item_pool.extend(st.by_tag.get(t, []))
            if not item_pool:
                item_pool = st.by_dims.get((sc, sr), st.keys_and_small)
            if item_pool:
                chosen = rng.choice(item_pool)
                ib, sb = _paste_item(
                    canvas,
                    x,
                    y,
                    0,
                    0,
                    chosen,
                    cell_px,
                    rng,
                    st,
                    add_insured=(rng.random() < 0.20),
                    z_layer=0,
                    forced_dims=(sc, sr),
                )
                if ib is not None:
                    out.append(ib)
                    if sb is not None:
                        out.append(sb)
        else:
            # 空槽微弱轮廓（亮度 34..48，真实模拟空头盔/枪套剪影）
            sil_c = rng.randint(32, 46)
            pad_x = max(6, w // 5)
            pad_y = max(6, h // 5)
            draw.rounded_rectangle(
                [x + pad_x, y + pad_y, x + w - pad_x, y + h - pad_y],
                radius=max(3, int(6 * scale)),
                fill=(sil_c, sil_c + 2, sil_c + 4),
            )
    return out


def _draw_popup_window(
    canvas: Image.Image,
    cell_px: int,
    rng: random.Random,
    st: _WorkerState,
    z_layer: int,
) -> tuple[_BoxRec, list[_BoxRec]]:
    fw, fh = canvas.size
    scale = cell_px / 63.0
    p_cols = rng.choice((3, 4, 5, 6, 7))
    p_rows = rng.choice((3, 4, 5, 6))
    hdr_h = int(round(25 * scale))
    pad = max(2, int(round(3 * scale)))
    inner_w = p_cols * cell_px + 1
    inner_h = p_rows * cell_px + 1
    pw = inner_w + pad * 2
    ph = hdr_h + inner_h + pad * 2
    px = rng.randint(int(round(120 * scale)), max(int(round(121 * scale)), fw - pw - 16))
    py = rng.randint(int(round(58 * scale)), max(int(round(59 * scale)), fh - ph - 48))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([px - 5, py - 5, px + pw + 5, py + ph + 5], fill=(4, 5, 6))
    draw.rectangle([px, py, px + pw - 1, py + ph - 1], fill=(27, 30, 34), outline=(126, 132, 138), width=2)
    tfont = st.get_font(max(10, int(round(12 * scale))), False, rng)
    draw.text((px + int(round(8 * scale)), py + int(round(4 * scale))), rng.choice(_POPUP_TITLES), font=tfont, fill=(212, 216, 220))
    xb_w = int(round(20 * scale))
    xb_h = int(round(16 * scale))
    draw.rectangle([px + pw - xb_w - 4, py + 4, px + pw - 4, py + 4 + xb_h], fill=(82, 22, 24), outline=(128, 42, 44))
    draw.line([(px + pw - xb_w + 1, py + 8), (px + pw - 9, py + xb_h)], fill=(235, 235, 235), width=2)
    draw.line([(px + pw - 9, py + 8), (px + pw - xb_w + 1, py + xb_h)], fill=(235, 235, 235), width=2)
    draw.line([(px + 2, py + hdr_h), (px + pw - 3, py + hdr_h)], fill=(8, 9, 10), width=2)

    pgx, pgy = px + pad, py + hdr_h + pad - 1
    _draw_empty_mesh_grid(canvas, pgx, pgy, p_cols, p_rows, cell_px, border_rgb=(86, 92, 98))
    inner_boxes = _pack_panel(
        canvas,
        pgx,
        pgy,
        p_cols,
        p_rows,
        cell_px,
        rng,
        st,
        fill_ratio=rng.uniform(0.55, 0.88),
        z_layer=z_layer,
        prefer_big_or_guns=(p_cols >= 5),
    )
    return _BoxRec(cls_id=1, x=px, y=py, w=pw, h=ph, z_layer=z_layer), inner_boxes


def _draw_inspect_window(
    canvas: Image.Image,
    cell_px: int,
    rng: random.Random,
    st: _WorkerState,
    z_layer: int,
) -> _BoxRec:
    """绘制高保真武器/单品检视弹窗（cls=2，内部槽位不标为 item_box）。"""
    fw, fh = canvas.size
    scale = cell_px / 63.0
    is_weapon = bool(st.guns) and rng.random() < 0.72
    if is_weapon:
        iw = int(round(rng.uniform(740, 830) * scale))
        ih = int(round(rng.uniform(760, 930) * scale))
        subj = rng.choice(st.guns)
    else:
        iw = int(round(rng.uniform(430, 580) * scale))
        ih = int(round(rng.uniform(360, 540) * scale))
        subj = rng.choice(st.all_items)
    iw = min(iw, fw - 40)
    ih = min(ih, fh - 60)
    ix = rng.randint(20, max(21, fw - iw - 20))
    iy = rng.randint(max(46, int(round(48 * scale))), max(47, fh - ih - 24))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([ix - 6, iy - 6, ix + iw + 6, iy + ih + 6], fill=(3, 4, 5))
    draw.rectangle([ix, iy, ix + iw - 1, iy + ih - 1], fill=(22, 24, 27), outline=(96, 102, 108), width=2)

    # 顶标题栏 + 红 [X]
    hdr_h = int(round(28 * scale))
    draw.rectangle([ix + 1, iy + 1, ix + iw - 2, iy + hdr_h], fill=(28, 31, 35))
    tfont = st.get_font(max(10, int(round(13 * scale))), False, rng)
    draw.text((ix + int(round(18 * scale)), iy + int(round(5 * scale))), subj.name[:34], font=tfont, fill=(216, 220, 224))
    xb_w = int(round(22 * scale))
    xb_h = int(round(18 * scale))
    draw.rectangle([ix + iw - xb_w - 5, iy + 5, ix + iw - 5, iy + 5 + xb_h], fill=(96, 24, 26), outline=(145, 44, 46))
    draw.line([(ix + iw - xb_w + 1, iy + 9), (ix + iw - 10, iy + xb_h + 1)], fill=(240, 240, 240), width=2)
    draw.line([(ix + iw - 10, iy + 9), (ix + iw - xb_w + 1, iy + xb_h + 1)], fill=(240, 240, 240), width=2)

    # 黑色 3D 预览区
    prev_y0 = iy + hdr_h + int(round(20 * scale))
    prev_h = int(round(ih * (0.28 if is_weapon else 0.42)))
    draw.rectangle([ix + 3, prev_y0, ix + iw - 4, prev_y0 + prev_h], fill=(6, 7, 8))
    sp = st.load_sprite(subj.uid)
    if sp is not None:
        sc_p = min((iw - 48) / max(1, sp.width), (prev_h - 24) / max(1, sp.height))
        pw_s = max(24, int(round(sp.width * sc_p)))
        ph_s = max(24, int(round(sp.height * sc_p)))
        sp_r = sp.resize((pw_s, ph_s), Image.Resampling.LANCZOS)
        canvas.paste(sp_r.convert("RGB"), (ix + (iw - pw_s) // 2, prev_y0 + (prev_h - ph_s) // 2), sp_r.split()[3])

    cur_y = prev_y0 + prev_h + int(round(10 * scale))
    sfont = st.get_font(max(9, int(round(11 * scale))), False, rng)
    # 按钮与属性条
    n_bars = 7 if is_weapon else 4
    bar_h = int(round(22 * scale))
    for bi in range(n_bars):
        if cur_y + bar_h > iy + ih - int(round(180 * scale if is_weapon else 40 * scale)):
            break
        draw.rectangle([ix + 10, cur_y, ix + iw - 10, cur_y + bar_h - 3], fill=(14, 16, 19), outline=(48, 52, 56))
        fill_w = int((iw - 140) * rng.uniform(0.18, 0.85))
        draw.rectangle([ix + 110, cur_y + 4, ix + 110 + max(10, fill_w), cur_y + bar_h - 7], fill=(74, 96, 114))
        draw.text((ix + 16, cur_y + 2), f"属性 #{bi + 1}", font=sfont, fill=(182, 188, 194))
        cur_y += bar_h

    # 武器底部 1×1 配件槽阵列（视觉仿真，不标为 item_box！）
    if is_weapon and st.mods:
        slot_sz = int(round(cell_px * 0.98))
        n_cols = min(10, max(4, (iw - 24) // max(1, slot_sz + 4)))
        n_rows = 2 if (iy + ih - cur_y) >= slot_sz * 2 + int(round(55 * scale)) else 1
        gx0 = ix + (iw - n_cols * (slot_sz + 3)) // 2
        gy0 = cur_y + int(round(8 * scale))
        for rr in range(n_rows):
            for cc in range(n_cols):
                sx = gx0 + cc * (slot_sz + 3)
                sy = gy0 + rr * (slot_sz + 3)
                if sy + slot_sz > iy + ih - int(round(28 * scale)):
                    break
                draw.rectangle([sx, sy, sx + slot_sz, sy + slot_sz], fill=(20, 23, 27), outline=(72, 78, 84))
                if rng.random() < 0.72:
                    mod = rng.choice(st.mods)
                    _paste_item(
                        canvas,
                        sx,
                        sy,
                        0,
                        0,
                        mod,
                        slot_sz,
                        rng,
                        st,
                        z_layer=z_layer,
                        forced_dims=(1, 1),
                        emit_labels=False,
                    )
                else:
                    draw.text(
                        (sx + 6, sy + 4),
                        rng.choice(_INSPECT_EMPTY_SLOTS),
                        font=st.get_font(max(8, int(round(9.5 * scale))), False, rng),
                        fill=(145, 150, 156),
                    )
    return _BoxRec(cls_id=2, x=ix, y=iy, w=iw, h=ih, z_layer=z_layer)


def _draw_hover_tooltip(canvas: Image.Image, cell_px: int, rng: random.Random, st: _WorkerState) -> tuple[int, int, int, int]:
    fw, fh = canvas.size
    scale = cell_px / 63.0
    it = rng.choice(st.all_items)
    tw = int(round(rng.uniform(190, 340) * scale))
    th = int(round(rng.uniform(34, 58) * scale))
    tx = rng.randint(int(fw * 0.25), max(int(fw * 0.25) + 1, fw - tw - 20))
    ty = rng.randint(int(fh * 0.10), max(int(fh * 0.10) + 1, fh - th - 80))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([tx, ty, tx + tw, ty + th], fill=(12, 14, 17), outline=(104, 110, 118), width=1)
    draw.text(
        (tx + int(round(8 * scale)), ty + int(round(8 * scale))),
        it.name[:24],
        font=st.get_font(max(10, int(round(12 * scale))), False, rng),
        fill=(212, 216, 220),
    )
    return (tx, ty, tw, th)


def _apply_domain_aug(canvas: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.array(canvas, dtype=np.float32)
    # ReShade / PostFX / 暗夜色温 + gamma + 对比度扰动
    if rng.random() < 0.70:
        gains = np.array(
            [rng.uniform(0.84, 1.16), rng.uniform(0.88, 1.12), rng.uniform(0.84, 1.16)],
            dtype=np.float32,
        )
        gamma = rng.uniform(0.82, 1.22)
        bias = rng.uniform(-10.0, 10.0)
        arr = (np.clip(arr / 255.0, 0.0, 1.0) ** gamma) * 255.0 * gains[None, None, :] + bias
    if rng.random() < 0.15:
        # 暗底画面（模拟暗夜战局/低亮度 HUD）
        arr *= rng.uniform(0.68, 0.86)
    if rng.random() < 0.30:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        arr += np_rng.normal(0.0, rng.uniform(1.0, 3.2), size=arr.shape).astype(np.float32)
    img_u8 = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.20:
        img_u8 = cv2.GaussianBlur(img_u8, (3, 3), sigmaX=rng.uniform(0.3, 0.65))
    out = Image.fromarray(img_u8, mode="RGB")
    if rng.random() < 0.55:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(66, 90))
        buf.seek(0)
        with Image.open(buf) as deg:
            return deg.convert("RGB").copy()
    return out


def _generate_negative(w: int, h: int, cell_px: int, rng: random.Random, st: _WorkerState) -> Image.Image:
    subkind = rng.choice(_NEGATIVE_SUBKINDS)
    scale = cell_px / 63.0
    canvas = Image.new("RGB", (w, h), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    tfont = st.get_font(max(13, int(round(18 * scale))), False, rng)
    rfont = st.get_font(max(11, int(round(13 * scale))), False, rng)

    if subkind == "flea_market":
        draw.rectangle([0, 0, w, int(46 * scale)], fill=(20, 23, 27))
        draw.rectangle([int(240 * scale), int(6 * scale), int(420 * scale), int(42 * scale)], fill=(210, 214, 218))
        draw.text((int(275 * scale), int(12 * scale)), "跳蚤市场", font=tfont, fill=(16, 18, 20))
        for ri in range(11):
            ry = int((105 + ri * 78) * scale)
            draw.rectangle([int(250 * scale), ry, w - int(55 * scale), ry + int(68 * scale)], fill=(24, 27, 31), outline=(62, 68, 74))
            draw.text((int(290 * scale), ry + int(22 * scale)), f"报价 #{ri + 1} · {rng.randint(15000, 950000):,} 卢布", font=rfont, fill=(200, 205, 210))
    elif subkind == "trader_shop":
        draw.rectangle([0, 0, w, int(46 * scale)], fill=(20, 23, 27))
        draw.text((int(155 * scale), int(12 * scale)), "交易   购买   出售   任务", font=tfont, fill=(205, 210, 215))
        for ri in range(4):
            for ci in range(4):
                rx = int((90 + ci * 220) * scale)
                ry = int((130 + ri * 195) * scale)
                draw.rectangle([rx, ry, rx + int(195 * scale), ry + int(170 * scale)], fill=(28, 32, 36), outline=(70, 76, 82))
    elif subkind == "main_menu":
        draw.text((w // 2 - int(90 * scale), int(540 * scale)), "逃离塔科夫", font=tfont, fill=(215, 218, 222))
        for idx, txt in enumerate(("逃离塔科夫", "角色", "交易", "藏身处", "跳蚤市场")):
            draw.text((w // 2 - int(50 * scale), int((610 + idx * 54) * scale)), txt, font=rfont, fill=(185, 190, 195))
    elif subkind == "loading_screen":
        draw.rectangle([0, 0, w, h], fill=(10, 12, 14))
        draw.text((w // 2 - int(110 * scale), h // 2), "正在加载地图... 84%", font=tfont, fill=(200, 204, 208))
    elif subkind == "weapon_modding":
        draw.rectangle([0, 0, w, h], fill=(10, 11, 13))
        draw.text((int(40 * scale), int(24 * scale)), "预设 / 武器改装", font=tfont, fill=(210, 214, 218))
        for _mi in range(8):
            mx = rng.randint(int(w * 0.15), int(w * 0.80))
            my = rng.randint(int(h * 0.15), int(h * 0.80))
            draw.rectangle([mx, my, mx + int(84 * scale), my + int(62 * scale)], fill=(22, 26, 30), outline=(92, 98, 106))
    else:
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        sky_h = h // 2
        if subkind == "outdoor_3d_day":
            arr[:sky_h] = (rng.randint(100, 150), rng.randint(120, 165), rng.randint(140, 185))
            arr[sky_h:] = (rng.randint(40, 75), rng.randint(50, 82), rng.randint(36, 62))
        else:
            arr[:sky_h] = (rng.randint(12, 28), rng.randint(16, 34), rng.randint(24, 46))
            arr[sky_h:] = (rng.randint(8, 22), rng.randint(12, 26), rng.randint(10, 22))
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        arr = np.clip(arr.astype(np.int16) + np_rng.integers(-22, 23, size=arr.shape), 0, 255).astype(np.uint8)
        canvas = Image.fromarray(arr, mode="RGB")
    return canvas


def _filter_occluded(
    boxes: list[_BoxRec],
    occluders: list[tuple[int, int, int, int, int]],  # (x, y, w, h, z_layer)
) -> list[_BoxRec]:
    kept: list[_BoxRec] = []
    for b in boxes:
        area = max(1, b.w * b.h)
        occ_area = 0
        for ox, oy, ow, oh, oz in occluders:
            if oz <= b.z_layer:
                continue
            ix0, iy0 = max(b.x, ox), max(b.y, oy)
            ix1, iy1 = min(b.x + b.w, ox + ow), min(b.y + b.h, oy + oh)
            if ix1 > ix0 and iy1 > iy0:
                occ_area += (ix1 - ix0) * (iy1 - iy0)
        frac = occ_area / float(area)
        if b.cls_id == 3:
            if frac >= 0.20:
                continue
        elif b.cls_id == 0:
            if frac >= 0.25:
                continue
        elif b.cls_id in (1, 2):
            if frac >= 0.72:
                continue
        kept.append(b)
    return kept


def _generate_one(task: tuple[int, str, str, int]) -> dict[str, Any]:
    idx, split, img_dir_str, seed = task
    assert _WORKER is not None
    st = _WORKER
    rng = random.Random(seed)

    # 分辨率抽样
    r_val = rng.random()
    cum = 0.0
    w, h, cell_px = 1920, 1080, 63
    for rw, rh, rc, prob in _RESOLUTION_CHOICES:
        cum += prob
        if r_val <= cum:
            w, h, cell_px = rw, rh, rc
            break
    if rng.random() < 0.25:
        cell_px = max(58, min(88, cell_px + rng.choice((-1, 1))))

    is_negative = rng.random() < 0.10
    fname = f"{split}_{idx:06d}.jpg"
    out_path = Path(img_dir_str) / fname

    if is_negative:
        canvas = _generate_negative(w, h, cell_px, rng, st)
        canvas = _apply_domain_aug(canvas, rng) if rng.random() < 0.5 else canvas
        canvas.save(out_path, format="JPEG", quality=93)
        return {"id": idx, "file_name": fname, "width": w, "height": h, "boxes": []}

    canvas = Image.new("RGB", (w, h), (15, 18, 22))
    _draw_chrome(canvas, w, h, cell_px, rng, st)
    scale = cell_px / 63.0

    all_boxes: list[_BoxRec] = []
    occluders: list[tuple[int, int, int, int, int]] = []

    # 1) 左侧角色装备槽（仅在 16:9 / 16:10 宽屏有空间时绘制）
    if w >= int(round(1600 * scale)):
        all_boxes.extend(_draw_equipment_slots(canvas, cell_px, rng, st))

    # 2) 右侧主仓库面板（支持 10×13 / 10×14 滚动截半）
    stash_cols = 10
    stash_rows = 13
    stash_w = stash_cols * cell_px + 1
    stash_h = stash_rows * cell_px + 1
    stash_x = max(int(round(w * 0.52)), w - stash_w - int(round(rng.uniform(16, 36) * scale)))
    stash_y = int(round(rng.uniform(74, 82) * scale))
    stash_h = min(stash_h, h - stash_y - int(round(36 * scale)))
    stash_rows_vis = max(6, stash_h // cell_px)
    stash_rect = (stash_x, stash_y, stash_x + stash_w, stash_y + stash_rows_vis * cell_px + 1)

    is_scrolled = rng.random() < 0.36
    _draw_empty_mesh_grid(canvas, stash_x, stash_y, stash_cols, stash_rows_vis, cell_px)
    if is_scrolled:
        y_shift = -int(round(cell_px * rng.uniform(0.22, 0.56)))
        all_boxes.extend(
            _pack_panel(
                canvas,
                stash_x,
                stash_y,
                stash_cols,
                stash_rows_vis + 1,
                cell_px,
                rng,
                st,
                fill_ratio=rng.uniform(0.58, 0.88),
                z_layer=0,
                clip_rect=stash_rect,
                y_offset=y_shift,
                prefer_big_or_guns=True,
            )
        )
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([stash_x - 2, stash_y - 4, stash_rect[2] + 2, stash_y], fill=(15, 18, 22))
        draw.rectangle([stash_x - 2, stash_rect[3], stash_rect[2] + 2, min(h - 1, stash_rect[3] + 6)], fill=(15, 18, 22))
    else:
        all_boxes.extend(
            _pack_panel(
                canvas,
                stash_x,
                stash_y,
                stash_cols,
                stash_rows_vis,
                cell_px,
                rng,
                st,
                fill_ratio=rng.uniform(0.48, 0.86),
                z_layer=0,
                clip_rect=stash_rect,
                prefer_big_or_guns=True,
            )
        )

    # 3) 中部背包 + 不规则胸挂分仓 + 口袋 + 安全箱
    mid_x = max(int(round(20 * scale)), stash_x - int(round(rng.uniform(430, 560) * scale)))
    max_mid_cols = max(3, (stash_x - mid_x - int(round(18 * scale))) // cell_px)
    # 胸挂（多子格不规则排布）或大背包
    if rng.random() < 0.55 and max_mid_cols >= 4:
        rig_y = int(round(148 * scale))
        cur_rx = mid_x
        for sub_c, sub_r in ((1, 2), (2, 2), (1, 2), (1, 1)):
            if cur_rx + sub_c * cell_px + 4 >= stash_x - 10:
                break
            _draw_empty_mesh_grid(canvas, cur_rx, rig_y, sub_c, sub_r, cell_px)
            all_boxes.extend(
                _pack_panel(
                    canvas, cur_rx, rig_y, sub_c, sub_r, cell_px, rng, st,
                    fill_ratio=rng.uniform(0.55, 0.95), z_layer=0,
                )
            )
            cur_rx += sub_c * cell_px + int(round(8 * scale))
        # 口袋 4×1
        pkt_y = rig_y + 2 * cell_px + int(round(36 * scale))
        _draw_empty_mesh_grid(canvas, mid_x, pkt_y, min(4, max_mid_cols), 1, cell_px)
        all_boxes.extend(
            _pack_panel(
                canvas, mid_x, pkt_y, min(4, max_mid_cols), 1, cell_px, rng, st,
                fill_ratio=rng.uniform(0.50, 0.95), z_layer=0,
            )
        )
        bag_y = pkt_y + cell_px + int(round(34 * scale))
        bag_c = min(max_mid_cols, rng.choice((4, 5)))
        bag_r = min(4, max(2, (h - bag_y - int(round(230 * scale))) // cell_px))
    else:
        bag_y = int(round(160 * scale))
        bag_c = min(max_mid_cols, rng.choice((4, 5, 6)))
        bag_r = min(6, max(3, (h - bag_y - int(round(250 * scale))) // cell_px))

    if bag_c >= 3 and bag_r >= 2:
        _draw_empty_mesh_grid(canvas, mid_x, bag_y, bag_c, bag_r, cell_px)
        all_boxes.extend(
            _pack_panel(
                canvas, mid_x, bag_y, bag_c, bag_r, cell_px, rng, st,
                fill_ratio=rng.uniform(0.45, 0.85), z_layer=0, prefer_big_or_guns=True,
            )
        )

    # 安全箱（2×2 / 3×3 / 3×4）
    sec_c = min(max_mid_cols, rng.choice((2, 3, 3, 4)))
    sec_r = rng.choice((2, 3, 3))
    sec_x = mid_x + int(round(rng.uniform(0, 60) * scale))
    sec_y = max(bag_y + bag_r * cell_px + int(round(20 * scale)), h - int(round(125 * scale)) - sec_r * cell_px)
    if sec_x + sec_c * cell_px < stash_x - 8 and sec_y + sec_r * cell_px < h - int(round(40 * scale)):
        _draw_empty_mesh_grid(canvas, sec_x, sec_y, sec_c, sec_r, cell_px)
        all_boxes.extend(
            _pack_panel(
                canvas, sec_x, sec_y, sec_c, sec_r, cell_px, rng, st,
                fill_ratio=rng.uniform(0.65, 0.95), z_layer=0,
            )
        )

    # 4) 多层浮动容器弹窗（1~3 个）
    z_cur = 1
    if rng.random() < 0.46:
        n_pop = rng.choices((1, 2, 3), weights=(0.62, 0.28, 0.10), k=1)[0]
        for _ in range(n_pop):
            pbox, inner = _draw_popup_window(canvas, cell_px, rng, st, z_layer=z_cur)
            occluders.append((pbox.x - 5, pbox.y - 5, pbox.w + 10, pbox.h + 10, z_cur))
            all_boxes.append(pbox)
            all_boxes.extend(inner)
            z_cur += 1

    # 5) 武器/单品检视弹窗（1~2 个）
    if rng.random() < 0.30:
        n_insp = 2 if rng.random() < 0.18 else 1
        for _ in range(n_insp):
            ibox = _draw_inspect_window(canvas, cell_px, rng, st, z_layer=z_cur)
            occluders.append((ibox.x - 6, ibox.y - 6, ibox.w + 12, ibox.h + 12, z_cur))
            all_boxes.append(ibox)
            z_cur += 1

    # 6) 随机悬停 Tooltip（贴合实机鼠标悬停场景）
    if rng.random() < 0.18:
        tx, ty, tw, th = _draw_hover_tooltip(canvas, cell_px, rng, st)
        occluders.append((tx, ty, tw, th, z_cur))
        z_cur += 1

    final_boxes = _filter_occluded(all_boxes, occluders)

    if rng.random() < 0.48:
        canvas = _apply_domain_aug(canvas, rng)

    canvas.save(out_path, format="JPEG", quality=94)
    return {
        "id": idx,
        "file_name": fname,
        "width": w,
        "height": h,
        "boxes": [[b.cls_id, b.x, b.y, b.w, b.h] for b in final_boxes],
    }


def _build_split(
    out_dir: Path,
    split: str,
    count: int,
    base_seed: int,
    db_path: Path,
    icons_dir: Path,
    mode: str,
    workers: int,
) -> Path:
    img_dir = out_dir / "images" / split
    ann_dir = out_dir / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(i + 1, split, str(img_dir), base_seed + (i + 1) * 7919) for i in range(count)]
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(db_path), str(icons_dir), mode),
    ) as ex:
        futs = [ex.submit(_generate_one, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            records.append(fut.result())
            done += 1
            if done % 1000 == 0 or done == count:
                dt = time.perf_counter() - t0
                print(
                    f"[{split}] {done}/{count} images ({done / max(0.1, dt):.1f} img/s, elapsed={dt:.1f}s)",
                    flush=True,
                )

    records.sort(key=lambda r: r["id"])
    coco_images: list[dict[str, Any]] = []
    coco_anns: list[dict[str, Any]] = []
    cls_counts = [0] * len(CLASSES)
    ann_id = 1
    for rec in records:
        img_id = rec["id"]
        coco_images.append(
            {
                "id": img_id,
                "file_name": rec["file_name"],
                "width": rec["width"],
                "height": rec["height"],
            }
        )
        for cls_id, x, y, bw, bh in rec["boxes"]:
            if bw < 3 or bh < 3:
                continue
            cls_counts[cls_id] += 1
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(cls_id),
                    "bbox": [int(x), int(y), int(bw), int(bh)],
                    "area": int(bw * bh),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {
        "info": {
            "description": "tkf-price Step 4B-5 zero-leakage synthetic 4-class detector dataset",
            "split": split,
            "base_seed": base_seed,
        },
        "categories": [{"id": i, "name": name} for i, name in enumerate(CLASSES)],
        "images": coco_images,
        "annotations": coco_anns,
    }
    ann_path = ann_dir / f"instances_{split}.json"
    ann_path.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{split}] DONE: {len(coco_images)} images, {len(coco_anns)} boxes, per_cls={dict(zip(CLASSES, cls_counts, strict=True))} -> {ann_path}",
        flush=True,
    )
    return ann_path


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 Step 4B-5 零泄露 4 类检测器训练数据集")
    parser.add_argument("--out-dir", type=Path, required=True, help="数据集输出根目录（建议置于仓库外或 scratch）")
    parser.add_argument("--train-count", type=int, default=16000, help="训练集图像数（建议 15000-20000）")
    parser.add_argument("--val-count", type=int, default=1200, help="验证集图像数")
    parser.add_argument("--train-seed", type=int, default=500_000_000, help="训练集种子（必须 >= 500_000_000 隔离评测集）")
    parser.add_argument("--val-seed", type=int, default=600_000_000, help="验证集种子（必须与训练集隔离）")
    parser.add_argument("--mode", choices=["pve", "pvp"], default="pve")
    parser.add_argument("--workers", type=int, default=max(2, min(12, (os.cpu_count() or 8) - 2)))
    args = parser.parse_args()

    if args.train_seed < 100_000_000 or args.val_seed < 100_000_000 or abs(args.train_seed - args.val_seed) < 10_000_000:
        raise ValueError("train_seed 与 val_seed 必须 >= 100_000_000 且间距 >= 10_000_000，确保与评测/封存集零重叠！")
    if "holdout" in str(args.out_dir).lower():
        raise ValueError("禁止写入 holdout 目录！")

    cfg = load_config()
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = cfg.data.resolved_data_dir(base_dir=repo_root)
    db_path = data_dir / "tarkov_prices.db"
    icons_dir = data_dir / "icons"
    if not db_path.exists() or not icons_dir.exists():
        raise FileNotFoundError(f"Missing db or icons dir: {db_path}, {icons_dir}")
    _build_split(args.out_dir, "train", args.train_count, args.train_seed, db_path, icons_dir, args.mode, args.workers)
    _build_split(args.out_dir, "val", args.val_count, args.val_seed, db_path, icons_dir, args.mode, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
