#!/usr/bin/env python3
"""Step 4B-0 全自动零泄露合成真值集生成器（兼顾 Step 4B-5 检测器训练数据底座）。

特性：
1. 100% 自动化、零人工标注：使用本地 `tarkov_prices.db` 与 `data/icons/*.webp` 官方透明图标，
   按塔科夫真实格距（1080p `63px`、2K `84px`）合成高仿真仓库/背包/舔包/弹窗/滚动截半/退化帧与负样本；
2. 精确真值输出（`gt/<case>.json`）：同步导出每个物品的 `bbox`、`shortname_bbox`（供 Step 4B-5
   训练 `shortname_text` 类直喂 `rec-only`）、`uid`、`acceptable_price_uids`、`acceptable_price_range`、
   `is_ambiguous_twin`、`clipped_edge`、`occluded_frac`、`stack`、`expected_price_text`；
3. 严格 Dev / Frozen Holdout 物理隔离：通过独立种子与分层场景配额避免评测泄露。
"""

from __future__ import annotations

import argparse
import io
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tkf_price.config import TierConfig
from tkf_price.data.icon_index import IconIndex
from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.data.pricing import classify_tier, format_price_zh
from tkf_price.models import ItemRecord

# 塔科夫官方 9 种 backgroundColor 对应的实机暗色格底 RGB（基于 1080p PvE 客户端采样校准）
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

_FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/Deng.ttf",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)

_ASCII_FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    *_FONT_CANDIDATES,
)

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

_FIREARM_KW = (
    "步枪",
    "卡宾枪",
    "冲锋枪",
    "手枪",
    "霰弹枪",
    "狙击",
    "机枪",
    "发射器",
    "左轮",
    "枪",
    "rfb",
    "rifle",
    "carbine",
    "smg",
    "pistol",
    "shotgun",
    "sniper",
    "machine gun",
    "launcher",
    "revolver",
)
_NON_FIREARM_PRESET_TAGS = (
    "helmet",
    "armor",
    "rig",
    "headphones",
    "eyewear",
    "facecover",
    "backpack",
)

SCENARIO_ORDER: tuple[str, ...] = (
    "1080p_core_stash",
    "2k_stash",
    "visual_twins_keys_ammo",
    "scroll_clipped_edges",
    "popup_occlusion",
    "degraded_h264_reshade",
    "negative_non_inventory",
)

NEGATIVE_SUBKINDS: tuple[str, ...] = (
    "flea_market",
    "trader_shop",
    "main_menu",
    "outdoor_3d",
)


def _load_font(size: int, prefer_ascii: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    kind = "ascii" if prefer_ascii else "cjk"
    key = (kind, size)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    paths = _ASCII_FONT_CANDIDATES if prefer_ascii else _FONT_CANDIDATES
    for path in paths:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size=size)
                _FONT_CACHE[key] = font
                return font
            except Exception:
                continue
    font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _is_ascii_only(text: str) -> bool:
    return all(ord(ch) < 128 for ch in text)


def _is_firearm_weapon_base(item: ItemRecord, cols: int, rows: int) -> bool:
    if cols * rows < 2 or "specialSlot" in item.tags:
        return False
    name_low = item.name.lower()
    if "gun" in item.tags:
        return True
    return (
        "preset" in item.tags
        and not any(t in item.tags for t in _NON_FIREARM_PRESET_TAGS)
        and any(kw in name_low for kw in _FIREARM_KW)
    )


@dataclass
class _PlacedRecord:
    bbox: list[int]
    shortname_bbox: list[int] | None
    cols: int
    rows: int
    orig_cols: int
    orig_rows: int
    rotated: bool
    clipped_edge: str
    item: ItemRecord
    stack: int
    z_layer: int = 0
    occluded_frac: float = 0.0


class SyntheticTarkovGenerator:
    """高仿真塔科夫背包/仓库合成帧与精确 GT 生成引擎。"""

    def __init__(
        self,
        db: PriceDatabase,
        icons_dir: Path,
        icon_index: IconIndex | None = None,
        tiers: TierConfig | None = None,
    ) -> None:
        self.db = db
        self.icons_dir = icons_dir
        self.icon_index = icon_index
        self.tiers = tiers or TierConfig()
        self._rgba_cache: dict[str, Image.Image] = {}

        # 筛选本地具备完整透明图标且有效尺寸的物品池
        self.all_valid_items: list[ItemRecord] = []
        self.by_tier: dict[str, list[ItemRecord]] = defaultdict(list)
        self.twins_pool: list[ItemRecord] = []
        self.ammo_pool: list[ItemRecord] = []
        self.ammo_box_pool: list[ItemRecord] = []
        self.tall_clip_pool: list[ItemRecord] = []  # rows >= 2，适合做滚动截半
        self.small_1x1_pool: list[ItemRecord] = []
        self.short_norm_siblings: dict[tuple[str, int, int], list[ItemRecord]] = defaultdict(list)

        all_items = db.all_items()
        tradable_names = {
            it.name for it in all_items if it.best_price > 1000 and "noFlea" not in it.tags
        }
        tagged_canonical_names = {
            it.name for it in all_items if it.best_price > 0 and len(it.tags) > 0
        }
        tradable_en_shorts = {
            normalize_text(it.en_short_name)
            for it in all_items
            if it.best_price > 1000 and it.en_short_name
        }
        valued_ammo_box_names = {
            it.name for it in all_items if "ammoBox" in it.tags and it.best_price > 1000
        }
        for it in all_items:
            if it.width <= 0 or it.height <= 0 or it.width > 6 or it.height > 4:
                continue
            if it.best_price <= 0 and "安全箱" not in it.name:
                continue
            # 与 precision_guards.is_dead_clone_candidate 三条规则 100% 对齐，杜绝死克隆体污染合成 GT
            if not it.tags and it.name in tagged_canonical_names:
                continue
            if (
                "noFlea" in it.tags
                and "安全箱" not in it.name
                and (
                    ((it.best_price <= 1000 or "ammoBox" in it.tags) and it.name in tradable_names)
                    or (it.best_price == 0 and normalize_text(it.en_short_name) in tradable_en_shorts)
                )
            ):
                continue
            if (
                "ammoBox" in it.tags
                and it.best_price <= 1000
                and it.flea_price <= 0
                and it.name in valued_ammo_box_names
            ):
                continue
            if not (self.icons_dir / f"{it.uid}.webp").exists():
                continue
            self.all_valid_items.append(it)
            dim_key = (min(it.width, it.height), max(it.width, it.height))
            sn_norm = normalize_text(it.short_name)
            if sn_norm:
                self.short_norm_siblings[(sn_norm, dim_key[0], dim_key[1])].append(it)

            if it.best_price >= self.tiers.red_min:
                self.by_tier["red"].append(it)
            elif it.best_price >= self.tiers.purple_min:
                self.by_tier["purple"].append(it)
            elif it.best_price >= self.tiers.blue_min:
                self.by_tier["blue"].append(it)
            elif it.best_price > 0:
                self.by_tier["white"].append(it)

            if it.width == 1 and it.height == 1 and it.best_price > 0:
                self.small_1x1_pool.append(it)
            if "ammo" in it.tags and it.stack_max_size > 1 and it.best_price > 0:
                self.ammo_pool.append(it)
            if "ammoBox" in it.tags and it.best_price > 0:
                self.ammo_box_pool.append(it)
            if max(it.width, it.height) >= 2 and min(it.width, it.height) <= 2 and it.best_price > 0:
                self.tall_clip_pool.append(it)

            is_twin = False
            if self.icon_index is not None:
                has_t, _ = self.icon_index.get_twin_info(it.uid, it.width, it.height)
                is_twin = has_t
            if is_twin or any(t in ("keys", "key", "ammo", "ammoBox") for t in it.tags):
                if it.best_price > 0:
                    self.twins_pool.append(it)

        # 构建同模异色变体池（同 shortName 不同价格/颜色的配件/装备/耳机/头盔/钥匙卡）
        self.color_variant_pool: list[ItemRecord] = []
        self.exact_price_twins: set[str] = set()
        for (_sn, _d0, _d1), sibs in self.short_norm_siblings.items():
            if len(sibs) >= 2:
                self.color_variant_pool.extend(s for s in sibs if s.best_price > 0)

            # 独立于运行时索引，按生成器实际绘制的完整 RGBA、中文简称与底色分组。
            # 全组的视觉信息相同，不能根据某个成员的隐藏价格决定它是否可辨别。
            if len(sibs) < 2 or (_d0, _d1) != (1, 1):
                continue
            identical: dict[tuple, list[ItemRecord]] = defaultdict(list)
            for key in sibs:
                if key.stack_max_size != 1 or key.best_price <= 0 or not {"key", "keys"}.intersection(key.tags):
                    continue
                sprite = self._load_sprite(key.uid)
                if sprite is not None and key.short_name.strip():
                    # 标签会影响耐久和快捷栏角标，绘制资格不同也必须分组。
                    signature = (key.short_name.strip(), key.background_color, frozenset(key.tags),
                                 sprite.size, sprite.tobytes())
                    identical[signature].append(key)
            for group in identical.values():
                prices = [key.best_price for key in group]
                if max(prices) >= 2 * min(prices):
                    self.exact_price_twins.update(key.uid for key in group)

    def _load_sprite(self, uid: str) -> Image.Image | None:
        cached = self._rgba_cache.get(uid)
        if cached is not None:
            return cached
        path = self.icons_dir / f"{uid}.webp"
        if not path.exists():
            return None
        try:
            with Image.open(path) as im:
                rgba = im.convert("RGBA")
                rgba.load()
            if len(self._rgba_cache) >= 1500:
                self._rgba_cache.clear()
            self._rgba_cache[uid] = rgba
            return rgba
        except Exception:
            return None

    def _resolve_acceptable_set(
        self,
        item: ItemRecord,
        cols: int,
        rows: int,
    ) -> tuple[list[str], list[int], bool]:
        """计算某物品的可接受等价价格 UID 集、可接受单价区间及是否属于视觉+简称双不可分真双胞胎。"""
        base_p = max(0, int(item.best_price))
        if base_p <= 0:
            return [item.uid], [0, 0], False

        sn_norm = normalize_text(item.short_name)
        dim_key = (min(cols, rows), max(cols, rows))
        sibs = self.short_norm_siblings.get((sn_norm, dim_key[0], dim_key[1]), [item])
        twin_set: set[str] = {item.uid}
        if self.icon_index is not None:
            has_t, t_uids = self.icon_index.get_twin_info(item.uid, item.width, item.height)
            if has_t:
                twin_set.update(t_uids)

        acceptable_uids: list[str] = [item.uid]
        min_acc_p = base_p
        max_acc_p = base_p
        is_ambiguous_twin = False
        my_tier = classify_tier(base_p, self.tiers)

        # 武器裸机匣在多格展示时可能合法映射到其“默认”整枪预设
        if "gun" in item.tags and cols * rows > max(1, item.width * item.height):
            for cand, _ in self.db.match_short_name(
                f"{item.short_name} 默认", candidate_uids=None, limit=3, min_score=96.0
            ):
                if "preset" in cand.tags and cand.best_price > base_p:
                    acceptable_uids.append(cand.uid)
                    max_acc_p = max(max_acc_p, cand.best_price)

        # noFlea 弹药包若存在同名可上跳蚤兄弟项，允许映射到跳蚤价
        if "ammoBox" in item.tags and "noFlea" in item.tags:
            for cand, _ in self.db.match_full_name(item.name, limit=4, min_score=99.0):
                if cand.uid != item.uid and "noFlea" not in cand.tags and cand.best_price > base_p:
                    acceptable_uids.append(cand.uid)
                    min_acc_p = min(min_acc_p, cand.best_price)
                    max_acc_p = max(max_acc_p, cand.best_price)

        for s in sibs:
            if s.uid == item.uid or s.best_price <= 0:
                continue
            same_visual_twin = s.uid in twin_set
            p_hi = max(base_p, s.best_price)
            p_lo = min(base_p, s.best_price)
            ratio = p_hi / max(1, p_lo)
            pixel_identical = False
            if (
                same_visual_twin
                and (s.background_color or "default") == (item.background_color or "default")
            ):
                sp_a = self._load_sprite(item.uid)
                sp_b = self._load_sprite(s.uid)
                if sp_a is not None and sp_b is not None:
                    a_arr = np.asarray(sp_a.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.int16)
                    b_arr = np.asarray(sp_b.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.int16)
                    diff = np.abs(a_arr - b_arr)
                    if int(diff.max()) <= 8 and float(diff.mean()) <= 1.2:
                        pixel_identical = True
            if same_visual_twin and (
                (ratio <= 1.15 and classify_tier(s.best_price, self.tiers) == my_tier)
                or (pixel_identical and ratio <= 1.40 and classify_tier(s.best_price, self.tiers) == my_tier)
            ):
                acceptable_uids.append(s.uid)
                min_acc_p = min(min_acc_p, s.best_price)
                max_acc_p = max(max_acc_p, s.best_price)
            elif (
                same_visual_twin
                and p_hi >= 25_000
                and s.name != item.name
                and (ratio >= 3.0 or (pixel_identical and ratio >= 2.0))
            ):
                # 真正视觉全同 + 简称全同 + 高价差双胞胎（如海岸线同简称保险箱钥匙）：抑制不贴标属正确行为
                is_ambiguous_twin = True

        lo_bound = max(1, int(round(min_acc_p * 0.90)))
        hi_bound = max(lo_bound, int(round(max_acc_p * 1.10)))
        return sorted(set(acceptable_uids)), [lo_bound, hi_bound], is_ambiguous_twin

    @staticmethod
    def _draw_empty_mesh_grid(
        canvas: Image.Image,
        gx: int,
        gy: int,
        cols: int,
        rows: int,
        cell_px: int,
        border_rgb: tuple[int, int, int] = (76, 83, 87),
    ) -> None:
        """绘制带细微暗灰斜向网纹的塔科夫空格网格面板（精确匹配 1080p/2K 格线密度）。"""
        w = cols * cell_px + 1
        h = rows * cell_px + 1
        arr = np.full((h, w, 3), (24, 27, 30), dtype=np.uint8)
        yy, xx = np.indices((h, w))
        stripe = ((xx + yy) % 4) == 0
        arr[stripe] = (30, 33, 37)
        patch = Image.fromarray(arr, mode="RGB")
        canvas.paste(patch, (gx, gy))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([gx, gy, gx + w - 1, gy + h - 1], outline=border_rgb, width=1)
        for c in range(1, cols):
            x = gx + c * cell_px
            draw.line([(x, gy), (x, gy + h - 1)], fill=border_rgb, width=1)
        for r in range(1, rows):
            y = gy + r * cell_px
            draw.line([(gx, y), (gx + w - 1, y)], fill=border_rgb, width=1)

    @staticmethod
    def _draw_tarkov_chrome(
        canvas: Image.Image,
        w: int,
        h: int,
        cell_px: int,
        rng: random.Random,
        mode: str = "stash",
    ) -> None:
        """绘制塔科夫顶栏导航、背景渐变与左侧装备轮廓框架（确保通过真实 InventoryStateDetector 门控）。"""
        scale = cell_px / 63.0
        draw = ImageDraw.Draw(canvas)
        # 顶栏深灰背景与标签：总览 | 装备(激活白底) | 健康 | 技能 | 任务
        top_h = int(round(44 * scale))
        draw.rectangle([0, 0, w, top_h], fill=(18, 22, 26))
        draw.line([(0, top_h), (w, top_h)], fill=(58, 66, 72), width=1)
        tabs = ["总览", "装备", "健康", "自定义", "技能", "地图", "任务"]
        tab_font = _load_font(max(11, int(round(14 * scale))), prefer_ascii=False)
        tx = int(round(16 * scale))
        tab_w = int(round(118 * scale))
        for idx, lbl in enumerate(tabs):
            active = idx == 1
            bg = (210, 214, 218) if active else (24, 29, 34)
            fg = (18, 20, 22) if active else (168, 174, 180)
            draw.rectangle([tx, int(round(8 * scale)), tx + tab_w, top_h - 4], fill=bg)
            draw.text((tx + int(round(26 * scale)), int(round(14 * scale))), lbl, font=tab_font, fill=fg)
            tx += tab_w + int(round(8 * scale))

        # 右上角货币余额栏
        bal_font = _load_font(max(10, int(round(13 * scale))), prefer_ascii=True)
        draw.text(
            (w - int(round(260 * scale)), int(round(48 * scale))),
            f"P {rng.randint(80000, 9500000):,}   $ {rng.randint(200, 9000)}",
            font=bal_font,
            fill=(195, 200, 205),
        )
        # 底部任务栏
        bot_y = h - int(round(32 * scale))
        draw.rectangle([0, bot_y, w, h], fill=(14, 16, 19))
        draw.line([(0, bot_y), (w, bot_y)], fill=(48, 54, 58), width=1)

        if mode == "stash":
            # 左侧角色装备暗色占位标题（不含误触发轮廓框）
            sec_font = _load_font(max(10, int(round(12 * scale))), prefer_ascii=False)
            for lbl, sx, sy in [
                ("耳机", int(round(62 * scale)), int(round(140 * scale))),
                ("头部装备", int(round(248 * scale)), int(round(140 * scale))),
                ("身体护甲", int(round(248 * scale)), int(round(310 * scale))),
                ("战术胸挂", int(round(654 * scale)), int(round(140 * scale))),
                ("背包", int(round(654 * scale)), int(round(460 * scale))),
                ("安全箱栏", int(round(654 * scale)), int(round(648 * scale))),
            ]:
                draw.text((sx, sy), lbl, font=sec_font, fill=(145, 152, 158))

    def _paste_item_on_grid(
        self,
        canvas: Image.Image,
        gx: int,
        gy: int,
        c0: int,
        r0: int,
        item: ItemRecord,
        cell_px: int,
        rng: random.Random,
        *,
        rotate_cw: bool = False,
        stack_count: int = 1,
        add_fir: bool = False,
        add_insured: bool = False,
        hotkey_digit: str = "",
        clip_rect: tuple[int, int, int, int] | None = None,
        z_layer: int = 0,
    ) -> _PlacedRecord | None:
        """按塔科夫渲染规则绘制单个物品（含 9 色底色、图标、右上角简称、右下角堆叠/FIR、可选视口裁切）。"""
        sprite = self._load_sprite(item.uid)
        if sprite is None:
            return None
        if rotate_cw and item.width != item.height:
            sp = sprite.rotate(-90, expand=True)
            cols, rows = item.height, item.width
            rotated = True
        else:
            sp = sprite
            cols, rows = item.width, item.height
            rotated = False

        x = gx + c0 * cell_px
        y = gy + r0 * cell_px
        w = cols * cell_px + 1
        h = rows * cell_px + 1

        # 先在临时 RGBA 层绘制完整物品，再按 clip_rect（如滚动截半视口）精确裁切贴合！
        cell_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        cdraw = ImageDraw.Draw(cell_img)
        bg_rgb = TARKOV_BG_COLORS_RGB.get(item.background_color, (24, 28, 32))
        # 微小亮度抖动贴合实机渲染差异
        jitter = rng.randint(-3, 3)
        bg_fill = (
            max(10, min(80, bg_rgb[0] + jitter)),
            max(10, min(80, bg_rgb[1] + jitter)),
            max(10, min(80, bg_rgb[2] + jitter)),
            255,
        )
        cdraw.rectangle([1, 1, w - 2, h - 2], fill=bg_fill)
        # 叠加微弱塔科夫斜向暗纹底格（贴近实机半透明格底，降低纯色矩形自洽性）
        if w >= 24 and h >= 24:
            mesh_arr = np.array(cell_img, dtype=np.uint8)
            my, mx = np.indices((h, w))
            m_mask = (((mx + my) % 4) == 0) & (my >= 1) & (my < h - 1) & (mx >= 1) & (mx < w - 1)
            mesh_arr[m_mask, :3] = np.clip(mesh_arr[m_mask, :3].astype(np.int16) + 5, 0, 255).astype(np.uint8)
            cell_img = Image.fromarray(mesh_arr, mode="RGBA")
            cdraw = ImageDraw.Draw(cell_img)

        # 缩放图标至目标占格像素（附加极轻微实机亮度衰减 ~0.95× 贴合游戏暗UI）
        sp_resized = sp.resize((w, h), Image.Resampling.LANCZOS)
        cell_img.alpha_composite(sp_resized, (0, 0))

        # 外边框（已投保物品带 2px 暗橙黄内描边，贴近实机投保框宽度）
        if add_insured:
            cdraw.rectangle([1, 1, w - 2, h - 2], outline=(196, 138, 34, 230), width=2)
        cdraw.rectangle([0, 0, w - 1, h - 1], outline=(82, 90, 96, 255), width=1)

        scale = cell_px / 63.0
        # 右上角塔科夫简称文本（精确记录 tight shortname_bbox！）
        shortname_bbox_local: tuple[int, int, int, int] | None = None
        sn_text = (item.short_name or "").strip()
        if sn_text:
            sn_font_sz = max(9, int(round(10.5 * scale)))
            sn_font = _load_font(sn_font_sz, prefer_ascii=_is_ascii_only(sn_text))
            tb = cdraw.textbbox((0, 0), sn_text, font=sn_font)
            tw_txt = tb[2] - tb[0]
            # 塔科夫规则：右对齐，距离右边 3px，顶部 2px；超出格宽时左端贴边（>= 2px），右侧自然裁切（如实机 "9x19 Gloc"）
            min_tx = max(1, int(round(2 * scale)))
            tx = max(min_tx, w - tw_txt - max(2, int(round(3 * scale))))
            ty = max(1, int(round(2 * scale))) - tb[1]
            # 1px 暗影 + 浅灰主字
            cdraw.text((tx + 1, ty + 1), sn_text, font=sn_font, fill=(8, 10, 12, 230))
            cdraw.text((tx, ty), sn_text, font=sn_font, fill=(208, 212, 214, 245))
            sb_x0 = max(1, tx + tb[0] - 1)
            sb_y0 = max(1, ty + tb[1] - 1)
            sb_x1 = min(w - 1, tx + tb[2] + 2)
            sb_y1 = min(h - 1, ty + tb[3] + 2)
            if sb_x1 > sb_x0 + 3 and sb_y1 > sb_y0 + 3:
                shortname_bbox_local = (sb_x0, sb_y0, sb_x1 - sb_x0, sb_y1 - sb_y0)

        # 左上角快捷栏数字角标（如 4/5/6）
        if hotkey_digit:
            hk_sz = max(9, int(round(10 * scale)))
            hk_box = max(11, int(round(13 * scale)))
            cdraw.rectangle([2, 2, 2 + hk_box, 2 + hk_box], fill=(18, 20, 22, 220), outline=(95, 102, 108, 220))
            hk_font = _load_font(hk_sz, prefer_ascii=True)
            cdraw.text((5, 2), hotkey_digit, font=hk_font, fill=(220, 224, 228, 255))

        # 左下角耐久/使用次数角标（钥匙/护甲/医疗品常见 40/40 或 100/100）
        if stack_count == 1 and any(t in ("keys", "meds", "armor") for t in item.tags) and rng.random() < 0.35:
            dur_str = rng.choice(["40/40", "25/25", "100/100", "38/40"])
            dur_font = _load_font(max(8, int(round(9.5 * scale))), prefer_ascii=True)
            db = cdraw.textbbox((0, 0), dur_str, font=dur_font)
            dh_s = db[3] - db[1]
            dx_s = max(3, int(round(3 * scale)))
            dy_s = h - dh_s - max(3, int(round(3 * scale))) - db[1]
            cdraw.text((dx_s + 1, dy_s + 1), dur_str, font=dur_font, fill=(6, 8, 10, 235))
            cdraw.text((dx_s, dy_s), dur_str, font=dur_font, fill=(210, 214, 216, 245))

        # 右下角堆叠数量（子弹/现金）或战局发现(FIR)小对勾
        if stack_count > 1:
            stk_str = str(stack_count)
            stk_font = _load_font(max(9, int(round(10.5 * scale))), prefer_ascii=True)
            sb = cdraw.textbbox((0, 0), stk_str, font=stk_font)
            sw_s = sb[2] - sb[0]
            sh_s = sb[3] - sb[1]
            sx = w - sw_s - max(3, int(round(3.5 * scale)))
            sy = h - sh_s - max(3, int(round(3.5 * scale))) - sb[1]
            cdraw.text((sx + 1, sy + 1), stk_str, font=stk_font, fill=(6, 8, 10, 235))
            cdraw.text((sx, sy), stk_str, font=stk_font, fill=(214, 218, 220, 250))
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

        # 处理视口滚动截半裁切
        clipped_edge = "none"
        vx0, vy0, vx1, vy1 = x, y, x + w, y + h
        cx0, cy0, cx1, cy1 = 0, 0, w, h
        if clip_rect is not None:
            rx0, ry0, rx1, ry1 = clip_rect
            if y < ry0:
                clipped_edge = "top"
            elif y + h > ry1:
                clipped_edge = "bottom"
            vx0 = max(x, rx0)
            vy0 = max(y, ry0)
            vx1 = min(x + w, rx1)
            vy1 = min(y + h, ry1)
            if vx1 - vx0 < int(cell_px * 0.45) or vy1 - vy0 < int(cell_px * 0.45):
                return None
            cx0, cy0, cx1, cy1 = vx0 - x, vy0 - y, vx1 - x, vy1 - y

        cropped_cell = cell_img.crop((cx0, cy0, cx1, cy1))
        canvas.paste(cropped_cell.convert("RGB"), (vx0, vy0), cropped_cell.split()[3])

        # 换算全局 shortname_bbox（仅保留仍落入可见区的文字框）
        sn_global: list[int] | None = None
        if shortname_bbox_local is not None:
            lx, ly, lw, lh = shortname_bbox_local
            gx0 = max(vx0, x + lx)
            gy0 = max(vy0, y + ly)
            gx1 = min(vx1, x + lx + lw)
            gy1 = min(vy1, y + ly + lh)
            if gx1 - gx0 >= 4 and gy1 - gy0 >= 4:
                sn_global = [int(gx0), int(gy0), int(gx1 - gx0), int(gy1 - gy0)]

        vis_cols = max(1, int(round((vx1 - vx0) / float(cell_px))))
        vis_rows = max(1, int(round((vy1 - vy0) / float(cell_px))))
        return _PlacedRecord(
            bbox=[int(vx0), int(vy0), int(vx1 - vx0), int(vy1 - vy0)],
            shortname_bbox=sn_global,
            cols=vis_cols,
            rows=vis_rows,
            orig_cols=cols,
            orig_rows=rows,
            rotated=rotated,
            clipped_edge=clipped_edge,
            item=item,
            stack=stack_count,
            z_layer=z_layer,
        )

    def _pick_weighted_item(
        self,
        rng: random.Random,
        scenario: str,
        max_w: int,
        max_h: int,
    ) -> ItemRecord | None:
        """按场景分层抽样物品，确保红/紫/蓝/白档、孪生钥匙/弹药与同模异色均有高代表性覆盖。"""
        if scenario == "visual_twins_keys_ammo":
            r = rng.random()
            if r < 0.36 and self.twins_pool:
                pool = self.twins_pool
            elif r < 0.56 and self.ammo_pool:
                pool = self.ammo_pool
            elif r < 0.72 and self.ammo_box_pool:
                pool = self.ammo_box_pool
            elif r < 0.88 and self.color_variant_pool:
                pool = self.color_variant_pool
            else:
                pool = self.by_tier["red"] or self.all_valid_items
        else:
            r = rng.random()
            if r < 0.14 and self.by_tier["red"]:
                pool = self.by_tier["red"]
            elif r < 0.34 and self.by_tier["purple"]:
                pool = self.by_tier["purple"]
            elif r < 0.62 and self.by_tier["blue"]:
                pool = self.by_tier["blue"]
            elif r < 0.74 and self.ammo_pool:
                pool = self.ammo_pool
            elif r < 0.82 and self.ammo_box_pool:
                pool = self.ammo_box_pool
            else:
                pool = self.by_tier["white"] or self.all_valid_items

        for _ in range(24):
            cand = rng.choice(pool)
            if (cand.width <= max_w and cand.height <= max_h) or (
                cand.height <= max_w and cand.width <= max_h
            ):
                return cand
        return None

    def _pack_grid_items(
        self,
        canvas: Image.Image,
        gx: int,
        gy: int,
        grid_cols: int,
        grid_rows: int,
        cell_px: int,
        rng: random.Random,
        scenario: str,
        *,
        fill_ratio: float = 0.65,
        z_layer: int = 0,
        clip_rect: tuple[int, int, int, int] | None = None,
        y_pixel_offset: int = 0,
    ) -> list[_PlacedRecord]:
        """在指定网格区域内无重叠随机排布物品，返回所有成功放置的 GT 记录。"""
        occ = np.zeros((grid_rows, grid_cols), dtype=bool)
        placed: list[_PlacedRecord] = []
        target_cells = int(grid_cols * grid_rows * fill_ratio)
        filled_cells = 0

        eff_gy = gy + y_pixel_offset
        attempts = 0
        while filled_cells < target_cells and attempts < grid_cols * grid_rows * 4:
            attempts += 1
            r0 = rng.randrange(grid_rows)
            c0 = rng.randrange(grid_cols)
            if occ[r0, c0]:
                continue
            max_w = 0
            while c0 + max_w < grid_cols and not occ[r0, c0 + max_w]:
                max_w += 1
            max_h = 0
            while r0 + max_h < grid_rows and not occ[r0 + max_h, c0]:
                max_h += 1

            # 滚动截半场景在顶行/底行强制放置纵向 >=2 格的多格物品（底行允许向下延伸出 clip_rect，修复原 max_h==1 死代码！）
            is_top_clip_row = clip_rect is not None and r0 == 0
            is_bot_clip_row = clip_rect is not None and (r0 == grid_rows - 1 or r0 == grid_rows - 2)
            is_clip_row = is_top_clip_row or is_bot_clip_row
            eff_max_h = max(max_h, 3) if is_bot_clip_row else max_h
            item: ItemRecord | None = None
            rotate_cw = False
            if is_clip_row and self.tall_clip_pool and eff_max_h >= 2:
                for _ in range(20):
                    cand = rng.choice(self.tall_clip_pool)
                    if cand.height >= 2 and cand.width <= max_w and cand.height <= eff_max_h:
                        item = cand
                        rotate_cw = False
                        break
                    if cand.width >= 2 and cand.height <= max_w and cand.width <= eff_max_h:
                        item = cand
                        rotate_cw = True
                        break
            if item is None:
                item = self._pick_weighted_item(rng, scenario, max_w=max_w, max_h=max_h)
            if item is None:
                continue

            if not is_clip_row:
                can_norm = item.width <= max_w and item.height <= max_h
                can_rot = item.width != item.height and item.height <= max_w and item.width <= max_h
                if can_norm and can_rot:
                    rotate_cw = rng.random() < 0.25
                elif can_rot:
                    rotate_cw = True
                elif can_norm:
                    rotate_cw = False
                else:
                    continue

            dw = item.height if rotate_cw else item.width
            dh = item.width if rotate_cw else item.height
            occ_r1 = min(grid_rows, r0 + dh)
            if c0 + dw > grid_cols or (not is_bot_clip_row and r0 + dh > grid_rows):
                continue
            if np.any(occ[r0:occ_r1, c0 : c0 + dw]):
                continue

            stack_count = 1
            if item.stack_max_size > 1 and ("ammo" in item.tags or item.stack_max_size >= 1000):
                if item.stack_max_size >= 1000:
                    cash_choices = [
                        s for s in (5000, 15000, 30000, 50000, 120000, 500000) if s <= item.stack_max_size
                    ]
                    stack_count = rng.choice(cash_choices or [item.stack_max_size])
                else:
                    stack_count = rng.choice(
                        [s for s in (15, 20, 30, 40, 50, 60) if s <= item.stack_max_size]
                        or [item.stack_max_size]
                    )

            rec = self._paste_item_on_grid(
                canvas=canvas,
                gx=gx,
                gy=eff_gy,
                c0=c0,
                r0=r0,
                item=item,
                cell_px=cell_px,
                rng=rng,
                rotate_cw=rotate_cw,
                stack_count=stack_count,
                add_fir=(stack_count == 1 and rng.random() < 0.30),
                add_insured=(rng.random() < 0.12),
                hotkey_digit=(
                    rng.choice(["4", "5", "6"])
                    if (dw == 1 and dh == 1 and "meds" in item.tags and rng.random() < 0.15)
                    else ""
                ),
                clip_rect=clip_rect,
                z_layer=z_layer,
            )
            if rec is not None:
                occ[r0:occ_r1, c0 : c0 + dw] = True
                filled_cells += dw * (occ_r1 - r0)
                placed.append(rec)
        return placed

    @staticmethod
    def _apply_h264_and_reshade(canvas: Image.Image, rng: random.Random) -> Image.Image:
        """施加 H.264/JPEG 压缩块噪点与 ReShade 色偏/对比度扰动（检验跨域鲁棒性）。"""
        arr = np.array(canvas, dtype=np.float32)
        # ReShade/PostFX 暖/冷色调 + gamma + 轻度亮度漂移（覆盖真实 Cognac/Boost 等滤镜）
        gains = np.array(
            [rng.uniform(0.86, 1.14), rng.uniform(0.90, 1.10), rng.uniform(0.86, 1.14)],
            dtype=np.float32,
        )
        gamma = rng.uniform(0.86, 1.15)
        bias = rng.uniform(-6.0, 10.0)
        arr = np.clip((arr / 255.0) ** gamma * 255.0 * gains[None, None, :] + bias, 0.0, 255.0).astype(
            np.uint8
        )
        # JPEG 压缩模拟 H.264 4:2:0 色度子采样与量化伪影
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=rng.randint(74, 86))
        buf.seek(0)
        with Image.open(buf) as degraded:
            return degraded.convert("RGB").copy()

    def _generate_negative_frame(
        self,
        rng: random.Random,
        w: int,
        h: int,
        subkind: str,
    ) -> Image.Image:
        """生成非背包负样本帧（跳蚤市场列表 / 商人交易页 / 主菜单 / 室外 3D 场景），门控 0 误报。"""
        scale = h / 1080.0
        canvas = Image.new("RGB", (w, h), (16, 18, 21))
        draw = ImageDraw.Draw(canvas)
        title_font = _load_font(max(13, int(round(18 * scale))), prefer_ascii=False)
        row_font = _load_font(max(11, int(round(13 * scale))), prefer_ascii=False)

        if subkind == "flea_market":
            # 顶栏带「跳蚤市场」激活标签 + 横向列表行（高横线/低竖线比）
            draw.rectangle([0, 0, w, int(46 * scale)], fill=(20, 23, 27))
            draw.rectangle(
                [int(240 * scale), int(6 * scale), int(420 * scale), int(42 * scale)],
                fill=(210, 214, 218),
            )
            draw.text((int(275 * scale), int(12 * scale)), "跳蚤市场", font=title_font, fill=(16, 18, 20))
            for r_i in range(11):
                ry = int((110 + r_i * 78) * scale)
                draw.rectangle(
                    [int(260 * scale), ry, w - int(60 * scale), ry + int(68 * scale)],
                    fill=(24, 27, 31),
                    outline=(62, 68, 74),
                    width=1,
                )
                draw.text(
                    (int(300 * scale), ry + int(22 * scale)),
                    f"报价 #{r_i + 1} · {rng.randint(15000, 950000):,} 卢布",
                    font=row_font,
                    fill=(200, 205, 210),
                )
        elif subkind == "trader_shop":
            draw.rectangle([0, 0, w, int(46 * scale)], fill=(20, 23, 27))
            draw.rectangle(
                [int(120 * scale), int(6 * scale), int(260 * scale), int(42 * scale)],
                fill=(210, 214, 218),
            )
            draw.text((int(155 * scale), int(12 * scale)), "交易", font=title_font, fill=(16, 18, 20))
            draw.text((int(420 * scale), int(60 * scale)), "购买   出售   任务", font=title_font, fill=(190, 195, 200))
            # 商人非标准窄长卡片区
            for r_i in range(4):
                for c_i in range(3):
                    rx = int((120 + c_i * 220) * scale)
                    ry = int((140 + r_i * 190) * scale)
                    draw.rectangle(
                        [rx, ry, rx + int(190 * scale), ry + int(165 * scale)],
                        fill=(28, 32, 36),
                        outline=(70, 76, 82),
                    )
        elif subkind == "main_menu":
            draw.text((w // 2 - int(80 * scale), int(560 * scale)), "逃离塔科夫", font=title_font, fill=(215, 218, 222))
            draw.text((w // 2 - int(40 * scale), int(640 * scale)), "角色", font=title_font, fill=(185, 190, 195))
            draw.text((w // 2 - int(40 * scale), int(720 * scale)), "藏身处", font=title_font, fill=(185, 190, 195))
        else:
            # 3D 室外跑图暗/亮噪声景
            arr = np.zeros((h, w, 3), dtype=np.uint8)
            sky_h = h // 2
            arr[:sky_h] = (128, 145, 162)
            arr[sky_h:] = (58, 66, 52)
            np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
            arr = np.clip(arr.astype(np.int16) + np_rng.integers(-18, 19, size=arr.shape), 0, 255).astype(np.uint8)
            canvas = Image.fromarray(arr, mode="RGB")
        return canvas

    def generate_case(
        self,
        case_name: str,
        scenario: str,
        split: str,
        seed: int,
        out_img_path: Path,
        out_gt_path: Path,
        *,
        subkind_override: str | None = None,
        bg_image_path: Path | None = None,
    ) -> dict[str, Any]:
        """生成单张合成测试图与对应的 `gt/<case>.json`。"""
        rng = random.Random(seed)
        is_2k = scenario == "2k_stash" or (scenario == "degraded_h264_reshade" and rng.random() < 0.35)
        w, h = (2560, 1440) if is_2k else (1920, 1080)
        cell_px = 84 if is_2k else 63
        scale = cell_px / 63.0

        if scenario == "negative_non_inventory":
            subkind = subkind_override or rng.choice(NEGATIVE_SUBKINDS)
            canvas = self._generate_negative_frame(rng, w, h, subkind)
            out_img_path.parent.mkdir(parents=True, exist_ok=True)
            out_gt_path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(out_img_path, format="PNG")
            gt_obj: dict[str, Any] = {
                "case_name": case_name,
                "image_path": str(out_img_path),
                "split": split,
                "scenario": scenario,
                "subkind": subkind,
                "resolution": [w, h],
                "cell_px": float(cell_px),
                "is_negative": True,
                "popups": [],
                "items": [],
            }
            out_gt_path.write_text(json.dumps(gt_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            return gt_obj

        if bg_image_path is not None and bg_image_path.exists():
            with Image.open(bg_image_path) as bg_im:
                canvas = bg_im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        else:
            canvas = Image.new("RGB", (w, h), (15, 18, 22))
            self._draw_tarkov_chrome(canvas, w, h, cell_px, rng, mode="stash")

        placed_all: list[_PlacedRecord] = []
        popups: list[list[int]] = []

        # 1) 右侧主仓库面板（10 列 × 13 行，对齐实机 1080p x=1262, y=77）
        stash_x = int(round(1262 * scale))
        stash_y = int(round(77 * scale))
        stash_cols = 10
        stash_rows = 13
        stash_rect = (
            stash_x,
            stash_y,
            stash_x + stash_cols * cell_px + 1,
            stash_y + stash_rows * cell_px + 1,
        )

        if scenario == "scroll_clipped_edges":
            # 模拟仓库向上滚动半格（顶行截掉 ~45% 且底行截掉 ~45%！）
            y_shift = -int(round(cell_px * rng.uniform(0.38, 0.52)))
            self._draw_empty_mesh_grid(canvas, stash_x, stash_y, stash_cols, stash_rows, cell_px)
            # 额外填充 14 行但在 stash_rect 视口内裁切，自然制造顶/底截半物品
            placed_all.extend(
                self._pack_grid_items(
                    canvas,
                    stash_x,
                    stash_y,
                    stash_cols,
                    stash_rows + 1,
                    cell_px,
                    rng,
                    scenario,
                    fill_ratio=0.78,
                    z_layer=0,
                    clip_rect=stash_rect,
                    y_pixel_offset=y_shift,
                )
            )
            # 重绘视口上下界限黑条，还原真实滚动窗边界
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([stash_x - 2, stash_y - 4, stash_rect[2] + 2, stash_y], fill=(15, 18, 22))
            draw.rectangle([stash_x - 2, stash_rect[3], stash_rect[2] + 2, stash_rect[3] + 6], fill=(15, 18, 22))
        else:
            self._draw_empty_mesh_grid(canvas, stash_x, stash_y, stash_cols, stash_rows, cell_px)
            placed_all.extend(
                self._pack_grid_items(
                    canvas,
                    stash_x,
                    stash_y,
                    stash_cols,
                    stash_rows,
                    cell_px,
                    rng,
                    scenario,
                    fill_ratio=0.72 if scenario == "visual_twins_keys_ammo" else 0.64,
                    z_layer=0,
                )
            )

        # 2) 中间安全箱（3×3）与背包/口袋区域（模拟双面板，提高状态门控与多容器覆盖）
        sec_x = int(round(787 * scale))
        sec_y = int(round(679 * scale))
        self._draw_empty_mesh_grid(canvas, sec_x, sec_y, 3, 3, cell_px)
        placed_all.extend(
            self._pack_grid_items(
                canvas,
                sec_x,
                sec_y,
                3,
                3,
                cell_px,
                rng,
                "visual_twins_keys_ammo" if rng.random() < 0.5 else scenario,
                fill_ratio=0.78,
                z_layer=0,
            )
        )

        bag_x = int(round(654 * scale))
        bag_y = int(round(200 * scale))
        bag_c, bag_r = (5, 5) if scenario != "popup_occlusion" else (6, 6)
        self._draw_empty_mesh_grid(canvas, bag_x, bag_y, bag_c, bag_r, cell_px)
        placed_all.extend(
            self._pack_grid_items(
                canvas,
                bag_x,
                bag_y,
                bag_c,
                bag_r,
                cell_px,
                rng,
                scenario,
                fill_ratio=0.60,
                z_layer=0,
            )
        )

        # 3) 浮动容器弹窗（带标题栏 + 暗红 [X] + 阴影 + z-order 遮挡计算）
        if scenario == "popup_occlusion" or (scenario in ("1080p_core_stash", "2k_stash") and rng.random() < 0.30):
            p_cols = rng.choice([3, 4, 5])
            p_rows = rng.choice([3, 4, 5])
            hdr_h = int(round(26 * scale))
            pad = max(2, int(round(3 * scale)))
            inner_w = p_cols * cell_px + 1
            inner_h = p_rows * cell_px + 1
            pw = inner_w + pad * 2
            ph = hdr_h + inner_h + pad * 2
            # 故意与中间背包或右侧仓库部分重叠，验证 z-order 弹窗不吞背景也不被背景吞
            px = int(round(rng.uniform(760, 1180) * scale))
            py = int(round(rng.uniform(160, 420) * scale))
            px = min(px, w - pw - 20)
            py = min(py, h - ph - 50)
            popups.append([px, py, pw, ph])

            pdraw = ImageDraw.Draw(canvas)
            pdraw.rectangle([px - 5, py - 5, px + pw + 4, py + ph + 4], fill=(4, 5, 6))
            pdraw.rectangle([px, py, px + pw - 1, py + ph - 1], fill=(28, 31, 34), outline=(130, 134, 138), width=2)
            # 弹窗标题 + 右上角暗红 [X]
            p_title_font = _load_font(max(10, int(round(12 * scale))), prefer_ascii=False)
            pdraw.text(
                (px + int(round(8 * scale)), py + int(round(5 * scale))),
                rng.choice(["弹药箱", "钥匙收纳", "医疗箱", "文件包"]),
                font=p_title_font,
                fill=(210, 214, 218),
            )
            xb_w = int(round(20 * scale))
            xb_h = int(round(16 * scale))
            pdraw.rectangle(
                [px + pw - xb_w - 4, py + 4, px + pw - 4, py + 4 + xb_h],
                fill=(78, 22, 24),
                outline=(120, 40, 42),
            )
            pdraw.line(
                [(px + pw - xb_w + 1, py + 8), (px + pw - 9, py + xb_h)],
                fill=(235, 235, 235),
                width=2,
            )
            pdraw.line(
                [(px + pw - 9, py + 8), (px + pw - xb_w + 1, py + xb_h)],
                fill=(235, 235, 235),
                width=2,
            )
            pdraw.line([(px + 2, py + hdr_h), (px + pw - 3, py + hdr_h)], fill=(8, 9, 10), width=2)

            pgx, pgy = px + pad, py + hdr_h + pad - 1
            self._draw_empty_mesh_grid(canvas, pgx, pgy, p_cols, p_rows, cell_px, border_rgb=(88, 94, 100))
            placed_all.extend(
                self._pack_grid_items(
                    canvas,
                    pgx,
                    pgy,
                    p_cols,
                    p_rows,
                    cell_px,
                    rng,
                    "visual_twins_keys_ammo" if rng.random() < 0.5 else scenario,
                    fill_ratio=0.75,
                    z_layer=1,
                )
            )

        # 计算底层物品被弹窗遮挡的比例（供评分器准确区分可见/遮挡格）
        for rec in placed_all:
            if rec.z_layer > 0 or not popups:
                continue
            bx, by, bw, bh = rec.bbox
            area = max(1, bw * bh)
            occ_area = 0
            for px, py, pw, ph in popups:
                ix0, iy0 = max(bx, px - 5), max(by, py - 5)
                ix1, iy1 = min(bx + bw, px + pw + 5), min(by + bh, py + ph + 5)
                if ix1 > ix0 and iy1 > iy0:
                    occ_area += (ix1 - ix0) * (iy1 - iy0)
            rec.occluded_frac = min(1.0, occ_area / float(area))

        # H.264 / ReShade 跨域退化增强
        if scenario == "degraded_h264_reshade":
            canvas = self._apply_h264_and_reshade(canvas, rng)

        out_img_path.parent.mkdir(parents=True, exist_ok=True)
        out_gt_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_img_path, format="PNG")

        gt_items: list[dict[str, Any]] = []
        for rec in placed_all:
            it = rec.item
            acc_uids, acc_unit_range, is_ambig = self._resolve_acceptable_set(it, rec.cols, rec.rows)
            exact_key_twin = it.uid in self.exact_price_twins
            unit_p = max(0, int(it.best_price))
            total_p = unit_p * max(1, rec.stack)
            is_wb = _is_firearm_weapon_base(it, rec.cols, rec.rows)
            disp_val = unit_p if (it.stack_max_size > 1 and rec.stack > 1) else total_p
            exp_txt = format_price_zh(disp_val)
            if is_wb and exp_txt:
                exp_txt = f">{exp_txt}"
            gt_items.append(
                {
                    "bbox": rec.bbox,
                    "shortname_bbox": rec.shortname_bbox,
                    "cols": rec.cols,
                    "rows": rec.rows,
                    "orig_cols": rec.orig_cols,
                    "orig_rows": rec.orig_rows,
                    "rotated": rec.rotated,
                    "clipped_edge": rec.clipped_edge,
                    "occluded_frac": round(float(rec.occluded_frac), 3),
                    "z_layer": rec.z_layer,
                    "uid": it.uid,
                    "name": it.name,
                    "short_name": it.short_name,
                    "background_color": it.background_color,
                    "tags": list(it.tags),
                    "stack": rec.stack,
                    "unit_price": unit_p,
                    "total_price": total_p,
                    "tier": classify_tier(total_p, self.tiers).value if total_p > 0 else "none",
                    "is_weapon_base": is_wb,
                    "expected_price_text": exp_txt,
                    "acceptable_price_uids": acc_uids,
                    "acceptable_unit_price_range": acc_unit_range,
                    "acceptable_total_price_range": [
                        acc_unit_range[0] * max(1, rec.stack),
                        acc_unit_range[1] * max(1, rec.stack),
                    ],
                    "is_ambiguous_twin": is_ambig or exact_key_twin,
                    "is_exact_price_twin": exact_key_twin,
                }
            )

        gt_obj = {
            "case_name": case_name,
            "image_path": str(out_img_path),
            "split": split,
            "scenario": scenario,
            "resolution": [w, h],
            "cell_px": float(cell_px),
            "is_negative": False,
            "popups": popups,
            "items": gt_items,
        }
        out_gt_path.write_text(json.dumps(gt_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        return gt_obj


def build_synthetic_suite(
    out_dir: Path,
    db: PriceDatabase,
    icons_dir: Path,
    icon_index: IconIndex | None = None,
    *,
    split: str = "dev",
    cases_per_scenario: int = 3,
    seed: int = 20260401,
    bg_dir: Path | None = None,
) -> Path:
    """批量生成分层合成真值集，输出 `images/`、`gt/` 与 `manifest.json`，返回 manifest 路径。"""
    gen = SyntheticTarkovGenerator(db=db, icons_dir=icons_dir, icon_index=icon_index)
    img_dir = out_dir / "images"
    gt_dir = out_dir / "gt"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    bg_paths: list[Path] = []
    if bg_dir is not None and bg_dir.exists():
        bg_paths = sorted(
            p for p in bg_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        )

    manifest: list[dict[str, Any]] = []
    idx = 0
    for sc in SCENARIO_ORDER:
        n_sc = max(1, cases_per_scenario)
        for k in range(n_sc):
            idx += 1
            case_name = f"synth_{split}_{idx:03d}_{sc}_{k + 1:02d}.png"
            img_path = img_dir / case_name
            gt_path = gt_dir / f"{Path(case_name).stem}.json"
            subkind_ov = NEGATIVE_SUBKINDS[k % len(NEGATIVE_SUBKINDS)] if sc == "negative_non_inventory" else None
            bg_p = bg_paths[idx % len(bg_paths)] if (bg_paths and sc != "negative_non_inventory") else None
            gt_obj = gen.generate_case(
                case_name=case_name,
                scenario=sc,
                split=split,
                seed=seed + idx * 997,
                out_img_path=img_path,
                out_gt_path=gt_path,
                subkind_override=subkind_ov,
                bg_image_path=bg_p,
            )
            manifest.append(
                {
                    "name": case_name,
                    "path": str(img_path),
                    "gt_path": str(gt_path),
                    "tier": sc,
                    "split": split,
                    "is_negative": bool(gt_obj["is_negative"]),
                    "tags": [split, sc],
                }
            )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 Step 4B-0 全自动合成真值评测集")
    parser.add_argument("--out-dir", type=Path, required=True, help="输出目录（生成 images/、gt/、manifest.json）")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev", help="数据集划分")
    parser.add_argument("--cases-per-scenario", type=int, default=3, help="每类场景生成帧数（默认 3 × 7 = 21 帧）")
    parser.add_argument("--seed", type=int, default=20260401, help="随机种子（dev 与 holdout 必须使用不同种子）")
    parser.add_argument("--mode", choices=["pve"], default="pve", help=argparse.SUPPRESS)
    parser.add_argument("--bg-dir", type=Path, default=None, help="可选：真实空仓库/背包背景截图目录")
    args = parser.parse_args()

    from tkf_price.config import load_config

    cfg = load_config()
    data_dir = cfg.data.resolved_data_dir()
    db = PriceDatabase(data_dir / "tarkov_prices.db")
    icon_idx = IconIndex.load(data_dir / "icon_index.npz")
    manifest_path = build_synthetic_suite(
        out_dir=args.out_dir,
        db=db,
        icons_dir=data_dir / "icons",
        icon_index=icon_idx,
        split=args.split,
        cases_per_scenario=args.cases_per_scenario,
        seed=args.seed if args.split == "dev" else (args.seed + 100_000),
        bg_dir=args.bg_dir,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    total_gt = sum(len(json.loads(Path(e["gt_path"]).read_text(encoding="utf-8"))["items"]) for e in manifest)
    print(f"Generated {len(manifest)} synthetic {args.split} cases ({total_gt} GT items) -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
