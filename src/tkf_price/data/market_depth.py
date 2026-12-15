"""只读取公开 PvE 挂单。单价按挂单笔数加权，禁止以堆叠件数代替。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import httpx

from tkf_price import __version__
from tkf_price.models import NO_SUPPLY, SupplyHistory

BASE_URL = "https://api.tarkov-stammtisch.de/api/fleaprice"
ITEM_ID = re.compile(r"[0-9a-f]{24}")
MIN_OFFERS = 20  # 满 20 单才可完整排除排序最前的一单
MAX_AGE = 24 * 3600
REFRESH_AFTER = 30 * 60
DAY = 86_400


def age_seconds(timestamp: str, now: datetime | None = None) -> float:
    try:
        dt = datetime.fromisoformat(timestamp)
        if dt.tzinfo is not None:
            return ((now or datetime.now(UTC)) - dt).total_seconds()
    except (ValueError, TypeError, OverflowError):
        pass
    return float("inf")


def format_local_time(value: str | None) -> str:
    try:
        return datetime.fromisoformat(value or "").astimezone().strftime("%m-%d %H:%M")
    except (TypeError, ValueError, OSError, OverflowError):
        return "未知"


def band_mean(levels: list, count: int) -> int:
    """把每笔等分成 20 份，截取 [N, 2N) 份。边界按比例计入，整数半入。"""
    if type(count) is not int or not 0 <= count <= 10**9 or not isinstance(levels, list):
        raise ValueError("挂单数量或价位列表无效")
    prices = []
    for level in levels:
        if not isinstance(level, dict):
            raise ValueError("价位数据结构错误")
        price, offers = level.get("price"), level.get("offers")
        if type(price) is not int or not 0 < price < 10**12:
            raise ValueError("无效单价")
        if type(offers) is not int or not 0 < offers <= count:
            raise ValueError("无效挂单数")
        prices.append((price, offers))
    start = weighted = 0
    for price, offers in sorted(prices):
        end = start + offers * 20
        overlap = max(0, min(end, count * 2) - max(start, count))
        weighted += price * overlap
        start = end
    if start != count * 20:
        raise ValueError("挂单分布与总笔数不一致")
    return (2 * weighted + count) // (2 * count) if count >= MIN_OFFERS else 0


def summarize_supply(rows: object, observed_at: datetime) -> SupplyHistory:
    """排除当前、未来及冲突记录。历史均价只供少单估算，不充当逐笔分布。"""
    if not isinstance(rows, list):
        return NO_SUPPLY
    samples: dict[float, tuple[int, int] | None] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        count = row.get("listingCount")
        age = age_seconds(row.get("timestamp"), observed_at)
        if not (0 < age <= 30 * DAY and type(count) is int and 0 <= count <= 10**9):
            continue
        avg = row.get("avgPrice")
        reliable = row.get("isLowConfidence", False) is False and row.get("isStale", False) is False
        point = (count, avg if reliable and type(avg) is int and 0 < avg < 10**12 else 0)
        samples[age] = point if samples.get(age, point) == point else None
    month = {age: point[0] for age, point in samples.items() if point is not None}
    if not month:
        return NO_SUPPLY
    week = {age: n for age, n in month.items() if age <= 7 * DAY}
    recent = {age: n for age, n in week.items() if age <= 2 * DAY}
    full7 = sum(n >= MIN_OFFERS for n in week.values())
    full30 = sum(n >= MIN_OFFERS for n in month.values())
    pattern = ""
    # 防止一小段密集采样冒充长期记录，或仅凭过早的记录推断眼下的变化。
    if recent:
        enough_week = len(week) >= 8 and max(week) - min(week) >= 2 * DAY
        enough_month = len(month) >= 14 and max(month) - min(month) >= 14 * DAY
        if enough_week and 5 * full7 >= 3 * len(week):
            pattern = "短时少单"
        elif enough_month and 10 * full30 <= len(month):
            pattern = "长期少单"
        elif enough_week and 0 < full7 < len(week):
            pattern = "供应不稳"
    prices = {
        age: point[1] for age, point in samples.items()
        if age in week and point and point[0] >= MIN_OFFERS and point[1]
    }
    ordered = sorted(prices.values())
    volatile = (
        len(ordered) >= 6 and max(prices) - min(prices) >= DAY
        and ordered[-2] >= ordered[1] * 2
    )
    thin_48h = len(recent) >= 8 and max(recent) >= DAY and max(recent.values()) < MIN_OFFERS
    # 按不同采样时刻等权，避免把持续挂牌的同一批物品按库存件数反复加权。
    eligible = {age: price for age, price in prices.items() if age <= 2 * DAY}
    estimate = sample_count = 0
    as_of = ""
    if (
        not volatile and len(eligible) >= 3 and min(eligible) <= DAY
        and max(eligible) - min(eligible) >= 3600
        and max(eligible.values()) * 2 <= min(eligible.values()) * 3
    ):
        sample_count = len(eligible)
        estimate = (2 * sum(eligible.values()) + sample_count) // (2 * sample_count)
        as_of = (observed_at - timedelta(seconds=min(eligible))).astimezone(UTC).isoformat()
    return SupplyHistory(
        len(week), full7, len(month), full30, pattern, volatile, thin_48h,
        estimate, sample_count, as_of,
    )


@dataclass(frozen=True, slots=True)
class MarketQuote:
    uid: str
    count: int
    band: int
    state: str
    as_of: str
    checked_at: str
    warning: str = ""
    supply: SupplyHistory = NO_SUPPLY
    history_ok: bool = False

    def status(self, now: datetime) -> str:
        if not -300 <= age_seconds(self.as_of, now) < MAX_AGE:
            return "expired"
        return self.state


def parse_depth(data: dict, uid: str, now: datetime | None = None) -> MarketQuote:
    now = now or datetime.now(UTC)
    if not isinstance(data, dict) or not ITEM_ID.fullmatch(uid) or data.get("tarkovId") != uid:
        raise ValueError("挂单物品不匹配")
    meta = data.get("meta")
    if not isinstance(meta, dict) or meta.get("game") != "pve":
        raise ValueError("挂单来源须为 PvE")
    price = data.get("price")
    if not isinstance(price, dict):
        raise ValueError("暂缺挂单快照")
    stamp = price.get("updatedAt")
    if not isinstance(stamp, str) or not -300 <= age_seconds(stamp, now) < float("inf"):
        raise ValueError("挂单快照时间无效")
    count = price.get("listingCount")
    if type(count) is not int or not 0 <= count <= 10**9:
        raise ValueError("挂单数量无效")
    state = "band"
    value = 0
    warning = ""
    if data.get("sellable") is not True:
        state = "unavailable"
    elif age_seconds(stamp, now) >= MAX_AGE or price.get("isStale") is not False:
        state = "expired"
    elif count < MIN_OFFERS:
        state = "thin" if count else "empty"
    else:
        try:
            value = band_mean(data.get("supplyPressure"), count)
        except ValueError:
            state = "incomplete"
    if price.get("isLowConfidence") is True:
        warning = "来源标记低置信"
    supply = summarize_supply(data.get("priceHistory"), datetime.fromisoformat(stamp))
    if state in ("thin", "empty") and supply.thin_48h:
        warning = " · ".join(filter(None, (warning, "近两天采样持续少单")))
    if age_seconds(stamp, now) >= 3600:
        warning = " · ".join(filter(None, (warning, "旧快照")))
    history_ok = state == "band" and price.get("isLowConfidence") is False
    return MarketQuote(uid, count, value, state, stamp, now.isoformat(), warning, supply, history_ok)


def fetch_depth(client: httpx.Client, uid: str) -> MarketQuote:
    if not ITEM_ID.fullmatch(uid):
        raise ValueError("无效物品 ID")
    response = client.get(
        f"{BASE_URL}/item/{uid}",
        params={"game": "pve"},
        headers={"User-Agent": f"tkf-price/{__version__}"},
        follow_redirects=False,
    )
    response.raise_for_status()
    return parse_depth(response.json(), uid)

