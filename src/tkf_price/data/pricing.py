"""比价决策、RPG 四档价值分级与国人习惯价格格式化。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

from tkf_price.config import DisplayConfig, TierConfig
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
    tax_ti: float = 0.03,
    tax_tr: float = 0.03,
) -> int:
    """按塔科夫官方跳蚤税率公式估算单件挂单手续费（含情报中心 3 级 -30% 减免）。"""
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
    discount = 0.70 if int(intel_center_level) >= 3 else 1.0
    return max(0, int(round(raw_fee * discount)))


def compute_best_price(
    flea_avg24h: int | None,
    flea_last_low: int | None,
    trader_price_rub: int | None,
    strategy: str = "avg24h",
    *,
    base_price: int = 0,
    last_offer_count: int = -1,
    is_mod: bool = False,
    deduct_fee: bool = False,
    intel_center_level: int = 0,
) -> tuple[int, int, PriceSource]:
    """比较跳蚤市场与商人收购价，返回 (flea_price, best_price, best_source)。"""
    avg24h = max(0, int(flea_avg24h or 0))
    last_low = max(0, int(flea_last_low or 0))
    trader = max(0, int(trader_price_rub or 0))
    base = max(0, int(base_price or 0))

    if strategy == "last_low":
        # 抗实时最低价异常冲高（如挂单被秒空只剩天价单）：超 24h 均价 2.5 倍时回退 avg24h
        if last_low > 0 and avg24h > 0 and last_low > avg24h * 2.5:
            flea = avg24h
        else:
            flea = last_low if last_low > 0 else avg24h
    else:
        # 抗跳蚤刷单/手滑天价毛刺保护：当 24h 均价虚高超过实时最低价 3.5 倍时自动回退至 last_low
        if avg24h > 0 and last_low > 0 and avg24h > last_low * 3.5:
            flea = last_low
        else:
            flea = avg24h if avg24h > 0 else last_low

    # Tier S-3 通用 PvE 低流动性/亏税天价虚标护栏（覆盖全部物品类型，不限于枪械配件）：
    # 1) 挂单手续费 >= 售价（或 >=10万且税超售价 1.1 倍）属于经济学不可能的亏税虚标单（如 1500₽ 盔罩 1 单标 53 万、光手续费 71 万）；
    # 2) 仅 1~2 笔孤单挂单且跳蚤价超基准价 15 倍，同时为低价配件 (<5,000₽) 或跳蚤税吞噬 >=55% 售价（如 7100 万假钥匙卡/113 万消焰器），
    #    自动回退商人收购价，杜绝 PvE 孤单挂单制造假大红。
    anchor = max(base, trader)
    fee0 = estimate_flea_fee(flea, base, intel_center_level=0) if (flea > 0 and base > 0) else 0
    if trader > 0 and flea > 0 and base > 0:
        if (0 < int(last_offer_count) <= 3 and fee0 >= flea) or (
            flea >= 100_000 and fee0 >= int(round(flea * 1.10))
        ):
            return flea, trader, PriceSource.TRADER
    if (
        0 < int(last_offer_count) <= 2
        and anchor > 0
        and flea > anchor * 15
        and trader > 0
        and ((is_mod and anchor < 5_000) or (base > 0 and fee0 >= int(round(flea * 0.55))))
    ):
        return flea, trader, PriceSource.TRADER

    effective_flea = flea
    if deduct_fee and flea > 0 and base > 0:
        fee = estimate_flea_fee(flea, base, intel_center_level=intel_center_level)
        effective_flea = max(0, flea - fee)

    if effective_flea > trader and effective_flea > 0:
        return flea, effective_flea, PriceSource.FLEA
    if trader > 0:
        return flea, trader, PriceSource.TRADER
    return 0, 0, PriceSource.NONE


def badge_for_source(source: PriceSource, display_cfg: DisplayConfig) -> str:
    if source == PriceSource.FLEA:
        return display_cfg.badges.flea
    if source == PriceSource.TRADER:
        return display_cfg.badges.trader
    return ""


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
        display_cfg.show_quest_badge
        and (
            (item.quest_fir_count > 0)
            if display_cfg.quest_fir_only
            else (item.quest_total_count > 0)
        )
    )
    need_hideout = bool(
        display_cfg.show_hideout_badge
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

    if total_price < display_cfg.min_display_price:
        if (
            total_price <= 0
            and (result.matched_via == "inspect_item" or is_wishlist)
            and (not result.is_low_confidence)
        ):
            return OverlayTag(
                x=cell.x,
                y=cell.y,
                w=cell.w,
                h=cell.h,
                price=0,
                price_text="不可售" if result.matched_via == "inspect_item" else "愿望单",
                tier=ValueTier.WHITE,
                source=PriceSource.NONE,
                badge_text="",
                is_low_confidence=False,
                confidence=result.confidence,
                item_name=item.name,
                matched_via=result.matched_via,
                stack_count=qty,
                unit_price=0,
                anchor="bottom_left",
                detail_text=result.detail_text,
                slots=slots,
                per_slot_price=0,
                need_quest=need_quest,
                need_hideout=need_hideout,
                is_wishlist=is_wishlist,
                uid=item.uid,
            )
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

    if result.is_low_confidence and display_cfg.show_low_confidence_hint:
        price_text = f"?{price_text}"

    tier_basis = per_slot_price if (display_cfg.tier_by_per_slot and not is_inspect_special) else total_price

    return OverlayTag(
        x=cell.x,
        y=cell.y,
        w=cell.w,
        h=cell.h,
        price=total_price,
        price_text=price_text,
        tier=classify_tier(tier_basis, display_cfg.tiers),
        source=item.best_source,
        badge_text=badge_for_source(item.best_source, display_cfg),
        is_low_confidence=result.is_low_confidence,
        confidence=result.confidence,
        item_name=item.name,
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
    strategy: str = "avg24h",
    intel_center_level: int = 0,
) -> PriceBreakdown:
    """计算单件物品的跳蚤毛价、精确挂单手续费、跳蚤扣税实得与商人直售对比结论。"""
    flea_gross, _best_raw, _src_raw = compute_best_price(
        item.flea_avg24h,
        item.flea_last_low,
        item.trader_price_rub,
        strategy=strategy,
        base_price=item.base_price,
        last_offer_count=item.last_offer_count,
        deduct_fee=False,
        intel_center_level=intel_center_level,
    )
    flea_fee = (
        estimate_flea_fee(
            flea_gross,
            item.base_price,
            intel_center_level=intel_center_level,
        )
        if (flea_gross > 0 and item.base_price > 0)
        else 0
    )
    flea_net = max(0, flea_gross - flea_fee) if flea_gross > 0 else 0
    trader_price = max(0, int(item.trader_price_rub or 0))
    trader_name = (item.trader_name or "").strip() or "商人"

    # 若触发低流动性/亏税护栏（compute_best_price 已判定回退商人），推荐渠道同步遵循防虚标结论
    _fg, best_net, rec_src = compute_best_price(
        item.flea_avg24h,
        item.flea_last_low,
        item.trader_price_rub,
        strategy=strategy,
        base_price=item.base_price,
        last_offer_count=item.last_offer_count,
        deduct_fee=True,
        intel_center_level=intel_center_level,
    )
    slots = max(1, int(item.slots or 1))
    per_slot = int(round(best_net / float(slots))) if best_net > 0 else 0
    low_liq = 0 < int(item.last_offer_count) <= 3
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


def build_scan_history_entry(
    tags: list[OverlayTag],
    region_summaries: list[RegionValueSummary],
    *,
    mode: str,
    elapsed_ms: float,
    timestamp: str | None = None,
) -> ScanHistoryEntry | None:
    """将单次 F2 高精度扫描结果汇总为结构化战利品历史条目（去重武器检视子配件防重复计价）。"""
    valid = [
        t
        for t in tags
        if (not t.is_low_confidence)
        and (t.price > 0 or t.is_wishlist)
        and t.matched_via != "inspect_mod"
    ]
    if not valid:
        return None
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
        )
        for t in valid
    ]
    items.sort(key=lambda x: (x.is_wishlist, x.price, x.per_slot_price), reverse=True)
    total_price = sum(x.price for x in items)
    total_slots = sum(x.slots for x in items)
    wishlist_hits = sum(1 for x in items if x.is_wishlist)
    red_hits = sum(1 for x in items if x.tier == ValueTier.RED)
    ts = timestamp or datetime.now().strftime("%H:%M:%S")
    return ScanHistoryEntry(
        timestamp=ts,
        mode=mode.upper(),
        total_price=total_price,
        item_count=len(items),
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
    header = (
        f"[tkf-price {entry.mode}] {entry.timestamp} 估价总计 {format_price_zh(entry.total_price)}"
        f"（{entry.item_count}件 / {entry.total_slots}格 · 均{format_price_zh(avg_slot)}/格）"
    )
    lines = [header]
    if entry.region_labels:
        lines.append("分区汇总：" + " | ".join(entry.region_labels))
    for idx, it in enumerate(entry.items[: max(1, top_n)], 1):
        flags = "".join(
            f
            for cond, f in (
                (it.is_wishlist, "★"),
                (it.need_quest, "任"),
                (it.need_hideout, "藏"),
            )
            if cond
        )
        flag_str = f"[{flags}] " if flags else ""
        src_str = "市" if it.source == PriceSource.FLEA else ("商" if it.source == PriceSource.TRADER else "-")
        prefix = ">" if it.is_weapon_base_estimate else ""
        qty_str = f" ×{it.stack_count}" if it.stack_count > 1 else ""
        slot_str = f" ({format_price_zh(it.per_slot_price)}/格)" if it.slots > 1 and it.per_slot_price > 0 else ""
        lines.append(
            f"{idx:2d}. {flag_str}{it.name}{qty_str} — {prefix}{format_price_zh(it.price)} [{src_str}]{slot_str}"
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
    grid_tags = [
        t
        for t in tags
        if t.price > 0
        and (not t.is_low_confidence)
        and t.matched_via not in ("inspect_weapon", "inspect_mod", "inspect_item")
    ]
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
            label = f"总计 {total_txt} · {cnt}件 · 均{format_price_zh(avg_slot)}/格"
        else:
            label = f"总计 {total_txt} · {cnt}件"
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
