"""比价决策、RPG 四档价值分级与国人习惯价格格式化。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

from tkf_price.config import DisplayConfig, TierConfig
from tkf_price.data.market_depth import MIN_OFFERS
from tkf_price.models import (
    ItemRecord,
    OverlayTag,
    PriceSource,
    RecognitionResult,
    RegionValueSummary,
    ScanHistoryEntry,
    ScanHistoryItem,
    ValueTier,
)


def format_price_zh(price: int) -> str:
    """将卢布价格格式化为贴合中国玩家习惯的紧凑文本（4~5 字符以内）。

    规则：
    - <= 0: 空字符串
    - < 10,000: 4 位直读（如 8500、3200、650）
    - 10,000 ~ 999,999: 万字缩略保留 1 位小数，省略末尾 .0（如 1.5万、5万、28.6万）
    - >= 1,000,000: 取整数万（如 100万、125万、380万）
    """
    if price <= 0:
        return ""
    if price < 10_000:
        return str(int(price))
    if price < 1_000_000:
        wan = round(price / 10_000, 1)
        if wan >= 100.0:
            return f"{int(round(wan))}万"
        if wan.is_integer():
            return f"{int(wan)}万"
        return f"{wan:.1f}万"
    return f"{int(round(price / 10_000))}万"


def classify_tier(price: int, tiers: TierConfig) -> ValueTier:
    """按总价划分传统 RPG 四档价值稀有度（白 / 蓝 / 紫 / 红）。"""
    if price >= tiers.red_min:
        return ValueTier.RED
    if price >= tiers.purple_min:
        return ValueTier.PURPLE
    if price >= tiers.blue_min:
        return ValueTier.BLUE
    return ValueTier.WHITE


def estimate_flea_fee(
    flea_price: int,
    base_price: int,
    *,
    intel_center_level: int = 0,
    hideout_management_level: int = 0,
    tax_ti: float = 0.05,
    tax_tr: float = 0.05,
) -> int:
    """估算单件挂单费。情报中心 3 级减免受手填藏身处管理等级影响，减免后取整。"""
    vr = float(flea_price)
    vo = float(base_price)
    if vr <= 0.0 or vo <= 0.0:
        return 0
    ratio = vr / vo
    if ratio < 1.0:
        po = math.log10(vo / vr) ** 1.08
        pr = math.log10(ratio)
    else:
        po = math.log10(vo / vr)
        pr = math.log10(ratio) ** 1.08
    po = max(-10.0, min(10.0, po))
    pr = max(-10.0, min(10.0, pr))
    raw_fee = vo * tax_ti * (4.0**po) + vr * tax_tr * (4.0**pr)
    management = max(0, min(50, int(hideout_management_level)))
    discount = 1.0 - 0.30 * (1.0 + management / 100.0) if int(intel_center_level) >= 3 else 1.0
    # 本项目估算在减免后取最接近整数；恰好 0.5 时沿用 Python round 的取偶数规则。
    return max(0, int(round(raw_fee * discount)))


def compute_best_price(
    band_price: int,
    trader_price_rub: int,
    *,
    last_offer_count: int = -1,
    base_price: int = 0,
    deduct_fee: bool = False,
    intel_center_level: int = 0,
    hideout_management_level: int = 0,
    history_price: int = 0,
    history_source: PriceSource = PriceSource.NONE,
) -> tuple[int, int, PriceSource]:
    """返回当前市场毛价、选定金额和来源。扣费模式与商人择高，历史仅参与少单估值。"""
    trader = max(0, int(trader_price_rub or 0))
    gross = band_price if last_offer_count >= MIN_OFFERS and band_price > 0 else 0
    if gross:
        fee = estimate_flea_fee(
            gross, base_price, intel_center_level=intel_center_level,
            hideout_management_level=hideout_management_level,
        )
        # 已知手续费吃掉全部报价时，不把虚高挂单标成可实现价值。
        if fee < gross:
            value = gross - fee if deduct_fee else gross
            if deduct_fee and trader > value:
                return gross, trader, PriceSource.TRADER
            return gross, value, PriceSource.FLEA
    if 0 <= last_offer_count < MIN_OFFERS and history_price > 0 and history_source.historical_badge:
        fee = estimate_flea_fee(
            history_price, base_price, intel_center_level=intel_center_level,
            hideout_management_level=hideout_management_level,
        )
        value = history_price - fee if deduct_fee else history_price
        if fee < history_price and value >= trader:
            return 0, value, history_source
    return 0, trader, PriceSource.TRADER if trader else PriceSource.NONE


def market_attention(item: ItemRecord) -> str:
    """对供给不足和未知行情单独提示。挂单数不能证明已经成交或无人购买。"""
    if "noFlea" in item.tags or item.market_state == "unavailable":
        return ""
    if item.market_state == "expired":
        return "少单过期" if 0 <= item.last_offer_count < MIN_OFFERS else "过期"
    if item.market_state in ("thin", "empty") or 0 <= item.last_offer_count < MIN_OFFERS:
        if item.supply.pattern:
            return item.supply.pattern
        if item.market_warning and "低置信" in item.market_warning:
            return "少单待核"
        return "少单" if item.last_offer_count else "暂无单"
    if item.market_state == "incomplete":
        return "缺档"
    if item.market_state == "cost":
        return "费用异常"
    if item.market_state == "pending":
        return "待查"
    if "低置信" in item.market_warning:
        return "待核"
    if item.supply.volatile:
        return "价格波动"
    return ""


@dataclass(frozen=True, slots=True)
class PickupAdvice:
    action: str = ""
    reason: str = ""
    badge: str = ""


def pickup_advice(item: ItemRecord, cfg: DisplayConfig, *, per_slot: int | None = None) -> PickupAdvice:
    """给出一条可解释的人工选择建议。公开需求不等于个人缺口。"""
    if not cfg.show_pickup_advice:
        return PickupAdvice()
    goal = cfg.goals.get(item.uid)
    if goal and goal.remaining:
        action = "优先带出" if goal.fir else "优先留"
        return PickupAdvice(action, f"{goal.origin}目标，{'带出' if goal.fir else '取得'}后手动确认")
    if cfg.wishlist_enabled and matches_wishlist(item, cfg.wishlist_items):
        return PickupAdvice("优先留", "已在你的愿望单")
    if item.market_state in ("thin", "empty"):
        reason = {
            "长期少单": "长期少单，商人价可能低估价值",
            "短时少单": "此前供应较多，等挂单恢复再比价",
            "供应不稳": "挂单时多时少，留意补货时的价格",
        }.get(item.supply.pattern, "样本不足，先核对用途和后续报价")
        return PickupAdvice("先留核价", reason)
    if item.supply.volatile or "低置信" in item.market_warning:
        return PickupAdvice("先核价", "近期挂牌波动大" if item.supply.volatile else "来源提示报价可信度低")
    if item.market_state in ("cost", "incomplete", "expired") or "旧快照" in item.market_warning:
        return PickupAdvice("先核价", "等有效的新报价再决定")
    if goal is None and (item.quest_fir_count or item.hideout_fir_count):
        return PickupAdvice("核对带出要求", "有战局带出用途，确认自己的进度")
    if not item.best_price:
        return PickupAdvice("查用途", "没有可靠报价")
    if item.market_state == "pending":
        return PickupAdvice("先核价", "还缺市场分布")
    if per_slot is None:
        per_slot = round(item.best_price / max(1, item.slots))
    if per_slot >= cfg.tiers.purple_min:
        return PickupAdvice("优先拿", f"每格 {per_slot:,} ₽，达到紫档", "优先")
    if goal is None and (item.quest_total_count or item.hideout_total_count):
        return PickupAdvice("按需留", "有任务或藏身处用途，先确认进度")
    return PickupAdvice("看空间", f"每格 {per_slot:,} ₽，可与背包里的物品比较")


def item_tier(item: ItemRecord, cfg: DisplayConfig, *, amount: int | None = None) -> ValueTier:
    if amount is None:
        amount = item.best_price
        if cfg.tier_by_per_slot:
            amount = round(amount / max(1, item.slots))
    tier = classify_tier(amount, cfg.tiers)
    if market_attention(item) and tier not in (ValueTier.RED, ValueTier.PURPLE):
        return ValueTier.WATCH
    return tier


def badge_for_source(source: PriceSource, display_cfg: DisplayConfig, *, net: bool = False) -> str:
    if source == PriceSource.FLEA:
        return "净" if net else display_cfg.badges.flea
    if source == PriceSource.TRADER:
        return display_cfg.badges.trader
    return source.historical_badge + ("净" if net and source.historical_badge else "")


def build_overlay_tag(
    result: RecognitionResult,
    display_cfg: DisplayConfig,
) -> OverlayTag | None:
    """将识别结果转换为悬浮窗可直接渲染的极简价签。"""
    cell = result.cell
    if cell.is_searching:
        return None

    item = result.item
    if item is None:
        if not (
            display_cfg.show_low_confidence_tags
            and display_cfg.show_low_confidence_hint
            and display_cfg.show_unknown_question_mark
        ):
            return None
        return OverlayTag(
            x=cell.x,
            y=cell.y,
            w=cell.w,
            h=cell.h,
            price=0,
            price_text="?",
            tier=ValueTier.WHITE,
            source=PriceSource.NONE,
            badge_text="",
            is_low_confidence=True,
            confidence=result.confidence,
            item_name="",
            matched_via=result.matched_via,
        )

    if result.is_low_confidence and not display_cfg.show_low_confidence_tags:
        return None

    qty = max(1, int(result.stack_count))
    if result.override_price > 0:
        unit_price = int(result.override_price)
        total_price = unit_price
    else:
        unit_price = max(0, int(item.best_price))
        total_price = unit_price * qty

    slots = max(1, int(cell.cols) * int(cell.rows)) if (cell.cols > 0 and cell.rows > 0) else max(
        1, int(item.slots)
    )
    per_slot_price = int(round(total_price / float(slots))) if total_price > 0 else 0
    need_quest = bool(
        not result.is_low_confidence and display_cfg.show_quest_badge
        and (
            (item.quest_fir_count > 0)
            if display_cfg.quest_fir_only
            else (item.quest_total_count > 0)
        )
    )
    need_hideout = bool(
        not result.is_low_confidence and display_cfg.show_hideout_badge
        and (
            (item.hideout_fir_count > 0)
            if display_cfg.hideout_fir_only
            else (item.hideout_total_count > 0)
        )
    )
    is_wishlist = bool(
        display_cfg.wishlist_enabled
        and (not result.is_low_confidence)
        and matches_wishlist(item, display_cfg.wishlist_items)
    )

    goal = display_cfg.goals.get(item.uid)
    remaining = goal.remaining if goal and not result.is_low_confidence else 0
    attention = market_attention(item) if not result.is_low_confidence else ""
    protect = is_wishlist or remaining or attention or (
        not result.is_low_confidence and (need_quest or need_hideout)
    )
    if total_price < max(1, display_cfg.min_display_price) and not protect:
        if total_price or result.is_low_confidence or (result.matched_via != "inspect_item" and not attention):
            return None

    # 堆叠物品（子弹/现金等）仅显示紧凑单价并统一放左下角（绝不遮挡右上角名称与右下角原生数量），
    # 颜色稀有度仍按整组总价（或单格价值）划分以体现整堆真实价值。
    is_stacked_multi = item.stack_max_size > 1 and qty > 1
    is_per_slot_mode = (display_cfg.price_display_mode or "total").strip().lower() == "per_slot"
    is_inspect_special = result.matched_via in ("inspect_weapon", "inspect_item")
    if is_per_slot_mode and (not is_inspect_special) and slots > 1:
        price_text = f"{format_price_zh(per_slot_price)}/格"
    else:
        display_value = unit_price if is_stacked_multi else total_price
        price_text = format_price_zh(display_value)
    if total_price <= 0:
        price_text = "待核" if attention else "愿望单" if is_wishlist else "目标" if remaining else "不可售"
    anchor = "bottom_left"

    # 整枪/枪械预设（占格 >= 2）在背包全屏扫描阶段无法确认全部改装配件，统一以 ">基础价格" 标示保底价值；
    # 仅 1×1 裸下机匣、非枪械预设（防弹衣/胸挂/头盔/狗牌默认预设、信号棒 specialSlot）或经“武器检视窗口完整改配估价”
    # 子功能核实 (matched_via=='inspect_weapon') 时显示精确价。
    _firearm_kw = (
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
    _non_firearm_preset_tags = ("helmet", "armor", "rig", "headphones", "eyewear", "facecover", "backpack")
    name_low = item.name.lower()
    is_firearm_item = (
        "specialSlot" not in item.tags
        and (
            "gun" in item.tags
            or (
                "preset" in item.tags
                and not any(t in item.tags for t in _non_firearm_preset_tags)
                and any(kw in name_low for kw in _firearm_kw)
            )
        )
    )
    is_weapon_base_estimate = (
        is_firearm_item
        and (cell.cols * cell.rows >= 2)
        and result.matched_via != "inspect_weapon"
        and bool(price_text)
    )
    if is_weapon_base_estimate:
        price_text = f">{price_text}"
    elif result.variant_uncertain and total_price > 0:
        price_text = f"≈{price_text}"

    if result.is_low_confidence and display_cfg.show_low_confidence_hint:
        price_text = f"?{price_text}"

    tier_basis = per_slot_price if display_cfg.tier_by_per_slot else total_price
    pickup = ""
    if not result.is_low_confidence and not result.override_price and not is_weapon_base_estimate:
        pickup = pickup_advice(item, display_cfg, per_slot=per_slot_price).badge

    return OverlayTag(
        x=cell.x,
        y=cell.y,
        w=cell.w,
        h=cell.h,
        price=total_price,
        price_text=price_text,
        tier=item_tier(item, display_cfg, amount=tier_basis),
        source=item.best_source,
        badge_text=badge_for_source(item.best_source, display_cfg, net=item.fee_deducted),
        attention=attention or ("旧快照" if not result.is_low_confidence and "旧快照" in item.market_warning else ""),
        goal_remaining=remaining,
        goal_fir=bool(remaining and goal.fir),
        pickup=pickup,
        fee_deducted=item.fee_deducted,
        is_low_confidence=result.is_low_confidence,
        confidence=result.confidence,
        item_name=f"{item.short_name}（款式待核）" if result.variant_uncertain else item.name,
        matched_via=result.matched_via,
        stack_count=qty,
        unit_price=unit_price,
        anchor=anchor,
        is_weapon_base_estimate=is_weapon_base_estimate,
        detail_text=result.detail_text,
        slots=slots,
        per_slot_price=per_slot_price,
        need_quest=need_quest,
        need_hideout=need_hideout,
        is_wishlist=is_wishlist,
        uid=item.uid,
    )


def tag_reminder(tag: OverlayTag) -> str:
    """窄格优先展示个人缺口或风险。完整原因在 F5 中查看。"""
    if tag.goal_remaining:
        count = str(tag.goal_remaining) if tag.goal_remaining < 100 else "99+"
        return ("带出" if tag.goal_fir else "缺") + count
    if tag.attention:
        return {
            "少单待核": "少单!", "费用异常": "费高", "旧快照": "旧",
            "价格波动": "波动",
        }.get(tag.attention, tag.attention)
    if tag.stack_count > 1:
        return ("优" if tag.pickup else "") + f"×{tag.stack_count}"
    return tag.pickup


def matches_wishlist(item: ItemRecord, wishlist_items: list[str]) -> bool:
    """判断物品是否命中玩家自定义愿望单（支持 UID 精确匹配及中/英文名/简称不区分大小写子串匹配）。"""
    if not wishlist_items:
        return False
    uid_low = (item.uid or "").strip().lower()
    fields = (
        (item.name or "").lower(),
        (item.short_name or "").lower(),
        (item.en_name or "").lower(),
        (item.en_short_name or "").lower(),
    )
    for raw in wishlist_items:
        kw = str(raw or "").strip().lower()
        if not kw:
            continue
        if uid_low and kw == uid_low:
            return True
        if any(kw in f for f in fields if f):
            return True
    return False


@dataclass(slots=True)
class PriceBreakdown:
    """单件物品的跳蚤税费净赚 vs 商人收购价完整对比分析。"""

    flea_gross: int
    flea_fee: int
    flea_net: int
    trader_price: int
    trader_name: str
    best_net_price: int
    recommended_source: PriceSource
    net_delta_flea_minus_trader: int
    per_slot_best: int
    slots: int
    low_liquidity: bool


def compute_price_breakdown(
    item: ItemRecord,
    *,
    intel_center_level: int = 0,
    hideout_management_level: int = 0,
) -> PriceBreakdown:
    """计算单件挂单毛价、预估手续费、到手净额与商人回收价。"""
    market_available = "noFlea" not in item.tags and item.market_state not in (
        "unavailable", "expired", "pending", "cost", "incomplete", "thin", "empty",
    )
    flea_gross, best_net, rec_src = compute_best_price(
        item.flea_price if market_available else 0,
        item.trader_price_rub,
        base_price=item.base_price,
        last_offer_count=item.last_offer_count,
        deduct_fee=item.fee_deducted,
        intel_center_level=intel_center_level,
        hideout_management_level=hideout_management_level,
    )
    # 商人胜出时没有「净」角标，不能据此把主价重新切回市场毛价。
    if (flea_gross and item.best_source == PriceSource.TRADER
            and item.best_price == max(0, int(item.trader_price_rub or 0))):
        best_net, rec_src = item.best_price, item.best_source
    if (item.best_source.historical_badge and item.best_price > 0
            and "noFlea" not in item.tags and item.market_state in ("", "thin", "empty")
            and 0 <= item.last_offer_count < MIN_OFFERS):
        best_net, rec_src = item.best_price, item.best_source
    flea_fee = (
        estimate_flea_fee(
            flea_gross,
            item.base_price,
            intel_center_level=intel_center_level,
            hideout_management_level=hideout_management_level,
        )
        if (flea_gross > 0 and item.base_price > 0)
        else 0
    )
    flea_net = max(0, flea_gross - flea_fee) if flea_gross > 0 else 0
    trader_price = max(0, int(item.trader_price_rub or 0))
    trader_name = (item.trader_name or "").strip() or "商人"

    slots = max(1, int(item.slots or 1))
    per_slot = int(round(best_net / float(slots))) if best_net > 0 else 0
    low_liq = 0 <= item.last_offer_count < MIN_OFFERS and "noFlea" not in item.tags
    delta = (flea_net - trader_price) if (flea_gross > 0 and trader_price > 0) else 0
    return PriceBreakdown(
        flea_gross=flea_gross,
        flea_fee=flea_fee,
        flea_net=flea_net,
        trader_price=trader_price,
        trader_name=trader_name,
        best_net_price=best_net,
        recommended_source=rec_src,
        net_delta_flea_minus_trader=delta,
        per_slot_best=per_slot,
        slots=slots,
        low_liquidity=low_liq,
    )


def countable_scan_tags(tags: list[OverlayTag]) -> list[OverlayTag]:
    """每个可信实格单独计入。浮窗不代表另一件物品。"""
    return [
        tag for tag in tags
        if not tag.is_low_confidence and tag.price > 0 and not tag.matched_via.startswith("inspect_")
    ]


def build_scan_history_entry(
    tags: list[OverlayTag],
    region_summaries: list[RegionValueSummary],
    *,
    elapsed_ms: float,
    timestamp: str | None = None,
) -> ScanHistoryEntry | None:
    """将单次 F2 高精度扫描结果汇总为结构化战利品历史条目（去重武器检视子配件防重复计价）。"""
    valid = countable_scan_tags(tags)
    detail_only = False
    if not valid and not any(not t.matched_via.startswith("inspect_") for t in tags):
        valid = [
            t for t in tags
            if t.matched_via in ("inspect_item", "inspect_weapon")
            and not t.is_low_confidence and t.price > 0
        ][:1]
        detail_only = True
    # 无报价的目标仍保留提醒，不把它伪装成 0 ₽ 的可计价物品。
    notices = [
        t for t in tags if not t.is_low_confidence and t.price <= 0
        and (t.is_wishlist or t.attention or t.goal_remaining or t.need_quest or t.need_hideout)
        and not t.matched_via.startswith("inspect_")
    ]
    if not valid and notices:
        detail_only = False
    if not valid and not notices:
        return None
    valued_count = len(valid)
    valid.extend(notices)
    items = [
        ScanHistoryItem(
            uid=t.uid,
            name=t.item_name or t.price_text,
            price=int(t.price),
            per_slot_price=int(t.per_slot_price),
            slots=max(1, int(t.slots)),
            tier=t.tier,
            source=t.source,
            stack_count=max(1, int(t.stack_count)),
            is_wishlist=bool(t.is_wishlist),
            need_quest=bool(t.need_quest),
            need_hideout=bool(t.need_hideout),
            is_weapon_base_estimate=bool(t.is_weapon_base_estimate),
            attention=t.attention,
            pickup=t.pickup,
            goal_remaining=t.goal_remaining,
            fee_deducted=t.fee_deducted,
        )
        for t in valid
    ]
    items.sort(key=lambda x: (x.is_wishlist, x.price, x.per_slot_price), reverse=True)
    total_price = sum(x.price for x in items)
    total_slots = sum(x.slots for x in items if x.price > 0)
    wishlist_hits = sum(1 for x in items if x.is_wishlist)
    red_hits = sum(1 for x in items if x.tier == ValueTier.RED)
    ts = timestamp or datetime.now().strftime("%H:%M:%S")
    return ScanHistoryEntry(
        timestamp=ts,
        total_price=total_price,
        item_count=valued_count,
        detail_only=detail_only,
        total_slots=total_slots,
        elapsed_ms=float(elapsed_ms),
        wishlist_hits=wishlist_hits,
        red_hits=red_hits,
        region_labels=[s.label for s in region_summaries if s.label],
        items=items,
    )


def format_scan_history_clipboard(entry: ScanHistoryEntry, *, top_n: int = 12) -> str:
    """将单次扫描快照格式化为简洁中文清单，便于一键复制分享到群聊。"""
    avg_slot = int(round(entry.total_price / float(max(1, entry.total_slots))))
    kind = "单品估值" if entry.detail_only else "单次扫描 · 全屏估值"
    header = (
        f"[tkf-price PvE] {entry.timestamp} · {entry.scope} {kind} {format_price_zh(entry.total_price) or '暂无报价'}"
        f"（{entry.item_count}件 / {entry.total_slots}格 · 均{format_price_zh(avg_slot)}/格）"
    )
    lines = [
        header if entry.item_count else header.split("（")[0],
        "市 = 挂单 5%–10% 均价 · 历 = 本机历史区间价 · 估 = 公开历史估价 · 净 = 估算扣费后 · 商 = 商人价 · 仅供扫描时参考",
    ]
    if entry.region_labels:
        lines.append("分区汇总：" + " | ".join(entry.region_labels))
    for idx, it in enumerate(entry.items[: max(1, top_n)], 1):
        flags = "".join(
            f
            for cond, f in (
                (it.is_wishlist, "★"),
                (it.goal_remaining, f"缺{it.goal_remaining}"),
                (it.attention, it.attention),
                (it.pickup, it.pickup),
                (it.need_quest, "任"),
                (it.need_hideout, "藏"),
            )
            if cond
        )
        flag_str = f"[{flags}] " if flags else ""
        src_str = it.source_label
        prefix = ">" if it.is_weapon_base_estimate else ""
        qty_str = f" ×{it.stack_count}" if it.stack_count > 1 else ""
        slot_str = f" ({format_price_zh(it.per_slot_price)}/格)" if it.slots > 1 and it.per_slot_price > 0 else ""
        lines.append(
            f"{idx:2d}. {flag_str}{it.name}{qty_str} — {prefix}{format_price_zh(it.price) or '暂无报价'} [{src_str}]{slot_str}"
        )
    if len(entry.items) > top_n:
        lines.append(f"... 其余 {len(entry.items) - top_n} 件已省略")
    return "\n".join(lines)


def compute_region_summaries(
    tags: list[OverlayTag],
    regions: list[tuple[int, int, int, int, int, int]],
    display_cfg: DisplayConfig,
    *,
    min_items: int = 2,
) -> list[RegionValueSummary]:
    """按已检测到的背包/容器/仓库网格区域汇总高置信识别物品总价与平均格价（零视觉开销）。"""
    if (not display_cfg.show_region_totals) or (not tags) or (not regions):
        return []

    # 过滤单品/武器检视卡片，避免浮在网格上的检视窗被重复计入底层容器总价
    grid_tags = countable_scan_tags(tags)
    if len(grid_tags) < min_items:
        return []

    # 按面积升序排列，保证顶层小弹窗（如打开的背包/箱子）优先归属内部物品而不漏计到底层仓库
    indexed_regions = [
        (idx, rx, ry, rw, rh, max(1, rw * rh))
        for idx, (rx, ry, rw, rh, _rc, _rr) in enumerate(regions)
        if rw > 0 and rh > 0
    ]
    indexed_regions.sort(key=lambda item: item[5])

    bucket_total: dict[int, int] = {}
    bucket_count: dict[int, int] = {}
    bucket_slots: dict[int, int] = {}
    bucket_rect: dict[int, tuple[int, int, int, int]] = {}
    pad = 6

    for tag in grid_tags:
        cx = tag.x + tag.w * 0.5
        cy = tag.y + tag.h * 0.5
        for idx, rx, ry, rw, rh, _area in indexed_regions:
            if (rx - pad) <= cx <= (rx + rw + pad) and (ry - pad) <= cy <= (ry + rh + pad):
                bucket_total[idx] = bucket_total.get(idx, 0) + int(tag.price)
                bucket_count[idx] = bucket_count.get(idx, 0) + 1
                bucket_slots[idx] = bucket_slots.get(idx, 0) + max(1, int(tag.slots))
                bucket_rect[idx] = (rx, ry, rw, rh)
                break

    is_per_slot = (display_cfg.price_display_mode or "total").strip().lower() == "per_slot"
    summaries: list[RegionValueSummary] = []
    for idx in sorted(bucket_count.keys()):
        cnt = bucket_count[idx]
        total = bucket_total[idx]
        if cnt < min_items or total <= 0:
            continue
        rx, ry, rw, rh = bucket_rect[idx]
        slots_sum = max(1, bucket_slots[idx])
        avg_slot = int(round(total / float(slots_sum)))
        tier = classify_tier(avg_slot if display_cfg.tier_by_per_slot else total, display_cfg.tiers)
        total_txt = format_price_zh(total)
        if is_per_slot:
            label = f"小计 {total_txt} · {cnt}件 · 均{format_price_zh(avg_slot)}/格"
        else:
            label = f"小计 {total_txt} · {cnt}件"
        summaries.append(
            RegionValueSummary(
                x=rx,
                y=ry,
                w=rw,
                h=rh,
                total_price=total,
                item_count=cnt,
                total_slots=slots_sum,
                avg_per_slot=avg_slot,
                tier=tier,
                label=label,
            )
        )
    summaries.sort(key=lambda s: (s.x, s.y))
    return summaries
