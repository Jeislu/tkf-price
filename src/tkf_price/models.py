"""核心领域模型定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class PriceSource(StrEnum):
    FLEA = "flea"
    HISTORY = "history"
    ESTIMATE = "estimate"
    TRADER = "trader"
    NONE = "none"

    @property
    def historical_badge(self) -> str:
        if self == PriceSource.HISTORY:
            return "历"
        return "估" if self == PriceSource.ESTIMATE else ""


class ValueTier(StrEnum):
    WATCH = "watch"
    WHITE = "white"
    BLUE = "blue"
    PURPLE = "purple"
    RED = "red"


@dataclass(frozen=True, slots=True)
class SupplyHistory:
    """以来源快照为截止点。公开估算和本机逐笔区间价分开保存。"""

    samples_7d: int = 0
    full_7d: int = 0
    samples_30d: int = 0
    full_30d: int = 0
    pattern: str = ""
    volatile: bool = False
    thin_48h: bool = False
    estimate: int = 0
    estimate_samples: int = 0
    estimate_as_of: str = ""


NO_SUPPLY = SupplyHistory()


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
    background_color: str = ""
    last_offer_count: int = -1
    catalog_offer_count: int = -1  # 基础资料的原始笔数，不被后到的分布请求覆盖
    market_state: str = ""
    market_as_of: str = ""
    market_checked_at: str = ""
    market_warning: str = ""
    fee_deducted: bool = False
    quest_fir_count: int = 0
    quest_total_count: int = 0
    hideout_fir_count: int = 0
    hideout_total_count: int = 0
    supply: SupplyHistory = NO_SUPPLY
    # 仅少单时载入，按时间倒序。渲染及识别不逐格访问 SQLite。
    local_bands: tuple[tuple[str, int], ...] = field(default=(), repr=False)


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
    matched_via: str  # "icon" | "icon+ocr" | "hover_ocr" | "inspect_weapon" | "inspect_mod" | "inspect_item" | "cache" | "unknown"
    ocr_text: str = ""
    stack_count: int = 1
    ocr_conf: float = 0.0
    override_price: int = 0  # >0 时覆盖单品价（用于武器检视窗完整改配总价）
    detail_text: str = ""  # 可选紧凑明细副标题（如 "含12配件: TANGO6T 3.3万 · SLX68 2.3万"）
    variant_uncertain: bool = False


@dataclass(slots=True)
class InspectModEntry:
    """武器检视窗口中识别出的单个已安装配件及其价格。"""

    x: int
    y: int
    w: int
    h: int
    item: ItemRecord
    price: int
    confidence: float
    ocr_text: str = ""


@dataclass(slots=True)
class InspectWindowSummary:
    """物品/武器检视窗口的完整结构化估价结果。"""

    x: int
    y: int
    w: int
    h: int
    is_weapon: bool
    title_text: str
    base_item: ItemRecord
    base_price: int
    mods: list[InspectModEntry]
    total_price: int
    detail_text: str = ""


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
    detail_text: str = ""  # 武器检视窗完整改配估价明细副标题（普通格为空）
    slots: int = 1  # 实际占格数（cols * rows）
    per_slot_price: int = 0  # 单格价值（total_price / slots）
    need_quest: bool = False  # 是否显示任务所需「任」角标
    need_hideout: bool = False  # 是否显示藏身处所需「藏」角标
    is_wishlist: bool = False  # 是否命中玩家自定义愿望单（金框 + 「★」角标）
    attention: str = ""
    goal_remaining: int = 0
    goal_fir: bool = False
    fee_deducted: bool = False
    uid: str = ""  # 对应物品 UID（用于扫描历史与愿望单精准追踪）
    pickup: str = ""


@dataclass(slots=True)
class RegionValueSummary:
    """单个容器/背包/仓库检测区域的已识别物品总价汇总条。"""

    x: int
    y: int
    w: int
    h: int
    total_price: int
    item_count: int
    total_slots: int = 0
    avg_per_slot: int = 0
    tier: ValueTier = ValueTier.WHITE
    label: str = ""


@dataclass(slots=True)
class ScanHistoryItem:
    """单次 F2 扫描记录中的单件高置信识别物品摘要。"""

    uid: str
    name: str
    price: int
    per_slot_price: int
    slots: int
    tier: ValueTier
    source: PriceSource
    stack_count: int = 1
    is_wishlist: bool = False
    need_quest: bool = False
    need_hideout: bool = False
    is_weapon_base_estimate: bool = False
    attention: str = ""
    goal_remaining: int = 0
    fee_deducted: bool = False
    pickup: str = ""

    @property
    def source_label(self) -> str:
        if self.source.historical_badge:
            return self.source.historical_badge + ("净" if self.fee_deducted else "")
        if self.source == PriceSource.FLEA:
            return "净" if self.fee_deducted else "市"
        return "商" if self.source == PriceSource.TRADER else "-"


@dataclass(slots=True)
class ScanHistoryEntry:
    """单次 F2 高精度扫描的结构化历史快照（供 F5 战局助手回顾与一键复制）。"""

    timestamp: str
    total_price: int
    item_count: int
    total_slots: int
    elapsed_ms: float
    wishlist_hits: int
    red_hits: int
    region_labels: list[str] = field(default_factory=list)
    items: list[ScanHistoryItem] = field(default_factory=list)
    scope: str = "未分组"
    detail_only: bool = False
    frame_id: int = 0
