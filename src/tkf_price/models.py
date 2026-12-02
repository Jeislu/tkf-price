"""核心领域模型定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class PriceSource(StrEnum):
    FLEA = "flea"
    TRADER = "trader"
    NONE = "none"


class ValueTier(StrEnum):
    WHITE = "white"
    BLUE = "blue"
    PURPLE = "purple"
    RED = "red"


@dataclass(slots=True)
class ItemRecord:
    """数据库中的单条物品与价格记录。"""

    uid: str
    name: str
    short_name: str
    en_name: str = ""
    en_short_name: str = ""
    tags: list[str] = field(default_factory=list)
    slots: int = 1
    width: int = 0
    height: int = 0
    stack_max_size: int = 1
    flea_avg24h: int = 0
    flea_last_low: int = 0
    flea_price: int = 0
    trader_price_rub: int = 0
    trader_name: str = ""
    base_price: int = 0
    best_price: int = 0
    best_source: PriceSource = PriceSource.NONE
    icon_url: str = ""
    grid_image_url: str = ""
    base_image_url: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class GridCellBox:
    """视觉管线分割出的单个物品包围盒（像素坐标 + 占格数）。"""

    x: int
    y: int
    w: int
    h: int
    cols: int
    rows: int
    is_searching: bool = False
    fingerprint: bytes = b""


@dataclass(slots=True)
class RecognitionResult:
    """视觉识别与融合输出。"""

    cell: GridCellBox
    item: ItemRecord | None
    confidence: float
    is_low_confidence: bool
    matched_via: str  # "icon" | "icon+ocr" | "hover_ocr" | "cache" | "unknown"
    ocr_text: str = ""
    stack_count: int = 1
    ocr_conf: float = 0.0


@dataclass(slots=True)
class OverlayTag:
    """悬浮窗渲染所需的最终极简价签对象。"""

    x: int
    y: int
    w: int
    h: int
    price: int
    price_text: str
    tier: ValueTier
    source: PriceSource
    badge_text: str
    is_low_confidence: bool
    confidence: float = 1.0
    item_name: str = ""
    matched_via: str = ""
    stack_count: int = 1
    unit_price: int = 0
    anchor: str = "bottom_left"  # "bottom_left" | "top"（堆叠物品在格子头顶展示）
    is_weapon_base_estimate: bool = False  # 整枪未展开配件检视时标记为 ">基础价格" 下界估算
