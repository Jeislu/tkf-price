"""tarkov.dev 远程数据源客户端。

主通道采用 tarkov.dev 官方静态 CDN JSON (`https://json.tarkov.dev/{gameMode}/items` + `items_zh`)：
- 原生区分真实 PvE 与 PvP 经济数据，含精确占格 width/height、noFlea 标记与各商人 priceRUB
- 支持 ETag (`If-None-Match`) 条件请求，数据未变时返回 304 Not Modified（零流量、零风控风险）
- 对 429 / 5xx 实施礼貌退避（Retry-After / 指数退避），并在主通道异常时降级至 GraphQL
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from tkf_price.config import DataConfig
from tkf_price.data.pricing import compute_best_price
from tkf_price.models import ItemRecord

logger = logging.getLogger(__name__)

JSON_CDN_BASE = "https://json.tarkov.dev"
GRAPHQL_ENDPOINT = "https://api.tarkov.dev/graphql"
ASSET_BASE_URL = "https://assets.tarkov.dev"

# 游戏内三类货币固定 UID：单价按 basePrice 卢布口径（卢布=1₽、美元≈122₽、欧元≈130₽），配合堆叠数量直出总价
CURRENCY_UIDS = {
    "5449016a4bdc2d6f028b456f",  # 卢布 RUB
    "5696686a4bdc2da3298b456a",  # 美元 USD
    "569668774bdc2da2298b4568",  # 欧元 EUR
}

# 常见商人 ID -> 中文/通用名兜底映射（用于日志与调试展示）
TRADER_NAMES: dict[str, str] = {
    "54cb50c76803fa8b248b4571": "Prapor",
    "54cb57776803fa99248b456e": "Therapist",
    "579dc571d53a0658a154fbec": "Fence",
    "58330581ace78e27b8b10cee": "Skier",
    "5935c25fb3acc3127c3d8cd9": "Peacekeeper",
    "5a7c2eca46aef81a7ca2145d": "Mechanic",
    "5ac3b934156ae10c4430e83c": "Ragman",
    "5c0647fdd443bc2504c2d371": "Jaeger",
    "6617beeaa9cfa777ca915b7c": "Ref",
}

GRAPHQL_ITEMS_QUERY = """
query ItemsQuery($lang: LanguageCode!, $gameMode: GameMode!) {
  items(lang: $lang, gameMode: $gameMode) {
    id
    name
    shortName
    types
    width
    height
    stackMaxSize
    basePrice
    avg24hPrice
    lastLowPrice
    iconLink
    gridImageLink
    baseImageLink
    updated
    sellFor {
      priceRUB
      price
      currency
      source
      vendor {
        name
      }
    }
  }
}
"""


@dataclass
class SyncPayload:
    items: list[ItemRecord]
    source_endpoint: str
    usd_to_rub: float
    eur_to_rub: float
    synced_at: str
    etag: str = ""
    not_modified: bool = False


class TarkovApiClient:
    """低频礼貌型 tarkov.dev 物价同步客户端（支持 ETag 304 与真 PvE/PvP 经济分流）。"""

    def __init__(self, data_cfg: DataConfig) -> None:
        self.cfg = data_cfg
        self._headers = {
            "User-Agent": "tkf-price-overlay/0.1 (polite-low-freq-client)",
            "Accept": "application/json",
        }

    def fetch_items(
        self,
        mode: str = "pve",
        lang: str = "zh",
        if_none_match: str | None = None,
    ) -> SyncPayload:
        """优先从静态 CDN `json.tarkov.dev` 拉取真实 PvE/PvP 数据，支持 304 跳过。"""
        synced_at = datetime.now(UTC).isoformat()
        with httpx.Client(
            headers=self._headers,
            timeout=self.cfg.request_timeout_sec,
            follow_redirects=True,
        ) as client:
            try:
                payload = self._fetch_via_json_cdn(
                    client,
                    mode=mode,
                    lang=lang,
                    if_none_match=if_none_match,
                    synced_at=synced_at,
                )
                if payload.not_modified:
                    logger.info("远端 %s 物价未变更 (HTTP 304)，继续使用本地缓存", mode.upper())
                else:
                    logger.info(
                        "通过 json.tarkov.dev 成功拉取 %d 条真实 %s 中文物价",
                        len(payload.items),
                        mode.upper(),
                    )
                return payload
            except Exception as exc:
                logger.warning("json.tarkov.dev 暂不可用，尝试降级至 GraphQL: %s", exc)

            items = self._fetch_via_graphql(client, mode=mode, lang=lang)
            logger.info("通过 GraphQL 降级拉取 %d 条物品 (%s)", len(items), mode.upper())
            return SyncPayload(
                items=items,
                source_endpoint="graphql",
                usd_to_rub=self.cfg.fallback_usd_to_rub,
                eur_to_rub=self.cfg.fallback_eur_to_rub,
                synced_at=synced_at,
            )

    def _get_with_polite_backoff(
        self,
        client: httpx.Client,
        url: str,
        extra_headers: dict[str, str] | None = None,
        max_attempts: int = 3,
    ) -> httpx.Response:
        """遇到 429/5xx 时尊重 Retry-After 或进行指数退避，绝不高频重试冲击接口。"""
        delay = 2.0
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                resp = client.get(url, headers=extra_headers)
                if resp.status_code in (429, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    wait_sec = float(retry_after) if (retry_after and retry_after.isdigit()) else delay
                    wait_sec = min(wait_sec, 30.0)
                    logger.warning(
                        "远端返回 HTTP %d，礼貌等待 %.1fs 后重试 (%d/%d)",
                        resp.status_code,
                        wait_sec,
                        attempt + 1,
                        max_attempts,
                    )
                    time.sleep(wait_sec)
                    delay *= 2.0
                    continue
                return resp
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    time.sleep(delay)
                    delay *= 2.0
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"请求失败（重试耗尽）: {url}")

    def _fetch_via_json_cdn(
        self,
        client: httpx.Client,
        mode: str,
        lang: str,
        if_none_match: str | None,
        synced_at: str,
    ) -> SyncPayload:
        game_mode = "pve" if mode.lower() == "pve" else "regular"
        items_url = f"{JSON_CDN_BASE}/{game_mode}/items"
        lang_url = f"{JSON_CDN_BASE}/{game_mode}/items_{lang}"

        cond_headers = {"If-None-Match": if_none_match} if if_none_match else None
        resp = self._get_with_polite_backoff(client, items_url, extra_headers=cond_headers)
        if resp.status_code == 304:
            return SyncPayload(
                items=[],
                source_endpoint=f"json_cdn:{game_mode}",
                usd_to_rub=self.cfg.fallback_usd_to_rub,
                eur_to_rub=self.cfg.fallback_eur_to_rub,
                synced_at=synced_at,
                etag=if_none_match or "",
                not_modified=True,
            )
        resp.raise_for_status()
        etag = resp.headers.get("etag", "")
        raw_root: dict[str, Any] = resp.json()

        # 拉取简体中文翻译字典 + 英文原生名称字典（解决简中客户端大量物品右上角保留英文简称的错位问题）
        zh_resp = self._get_with_polite_backoff(client, lang_url)
        zh_resp.raise_for_status()
        zh_map: dict[str, str] = zh_resp.json().get("data", {})

        en_map: dict[str, str] = {}
        en_ok = True
        if lang.lower() != "en":
            en_ok = False
            try:
                en_url = f"{JSON_CDN_BASE}/{game_mode}/items_en"
                en_resp = self._get_with_polite_backoff(client, en_url)
                if en_resp.status_code == 200:
                    en_map = en_resp.json().get("data", {})
                    en_ok = bool(en_map)
            except Exception as exc:
                logger.warning("拉取英文简称补充字典失败，继续仅使用中文词库: %s", exc)

        raw_items_dict: dict[str, dict[str, Any]] = raw_root.get("data", {}).get("items", {})
        records = self._parse_json_cdn_items(raw_items_dict, zh_map, en_map, lang=lang)
        # 若英文双语词库拉取失败则不落盘 ETag，避免后续同步永久 304 无法自愈英文简称
        effective_etag = etag if en_ok else ""
        usd_rate = self.cfg.fallback_usd_to_rub
        eur_rate = self.cfg.fallback_eur_to_rub
        for rec in records:
            if rec.uid == "5696686a4bdc2da3298b456a" and rec.best_price > 0:
                usd_rate = float(rec.best_price)
            elif rec.uid == "569668774bdc2da2298b4568" and rec.best_price > 0:
                eur_rate = float(rec.best_price)
        return SyncPayload(
            items=records,
            source_endpoint=f"json_cdn:{game_mode}",
            usd_to_rub=usd_rate,
            eur_to_rub=eur_rate,
            synced_at=synced_at,
            etag=effective_etag,
            not_modified=False,
        )

    def _parse_json_cdn_items(
        self,
        raw_items_dict: dict[str, dict[str, Any]],
        zh_map: dict[str, str],
        en_map: dict[str, str] | None = None,
        lang: str = "zh",
    ) -> list[ItemRecord]:
        en_dict = en_map or {}
        is_en_lang = lang.lower() == "en"
        records: list[ItemRecord] = []
        for uid_key, raw in raw_items_dict.items():
            uid = str(raw.get("id") or uid_key)
            if not uid:
                continue

            name_key = str(raw.get("name") or "")
            short_key = str(raw.get("shortName") or "")
            name = str(zh_map.get(name_key, name_key)).strip()
            short_name = str(zh_map.get(short_key, short_key)).strip()
            en_name = name if is_en_lang else str(en_dict.get(name_key, "")).strip()
            en_short_name = short_name if is_en_lang else str(en_dict.get(short_key, "")).strip()

            types = [str(t) for t in (raw.get("types") or [])]
            flea_allowed = "noFlea" not in types

            best_trader_rub = 0
            best_trader_name = ""
            for offer in raw.get("sellToTrader") or []:
                rub = int(offer.get("priceRUB") or 0)
                if rub > best_trader_rub:
                    best_trader_rub = rub
                    tid = str(offer.get("trader") or "")
                    best_trader_name = TRADER_NAMES.get(tid, tid)

            base_price = int(raw.get("basePrice") or 0)
            avg24h = int(raw.get("avg24hPrice") or 0) if flea_allowed else 0
            last_low = int(raw.get("lastLowPrice") or 0) if flea_allowed else 0
            if uid in CURRENCY_UIDS and best_trader_rub <= 0:
                best_trader_rub = max(1, base_price)
                best_trader_name = "货币"
            flea_price, best_price, best_source = compute_best_price(
                flea_avg24h=avg24h,
                flea_last_low=last_low,
                trader_price_rub=best_trader_rub,
                strategy=self.cfg.flea_price_strategy,
            )

            w = max(1, int(raw.get("width") or 1))
            h = max(1, int(raw.get("height") or 1))
            stack_max = max(1, int(raw.get("stackMaxSize") or 1))

            records.append(
                ItemRecord(
                    uid=uid,
                    name=name,
                    short_name=short_name,
                    en_name=en_name,
                    en_short_name=en_short_name,
                    tags=types,
                    slots=w * h,
                    width=w,
                    height=h,
                    stack_max_size=stack_max,
                    flea_avg24h=avg24h,
                    flea_last_low=last_low,
                    flea_price=flea_price,
                    trader_price_rub=best_trader_rub,
                    trader_name=best_trader_name,
                    base_price=base_price,
                    best_price=best_price,
                    best_source=best_source,
                    icon_url=str(raw.get("iconLink") or f"{ASSET_BASE_URL}/{uid}-icon.webp"),
                    grid_image_url=str(
                        raw.get("gridImageLink") or f"{ASSET_BASE_URL}/{uid}-grid-image.webp"
                    ),
                    base_image_url=str(
                        raw.get("baseImageLink") or f"{ASSET_BASE_URL}/{uid}-base-image.webp"
                    ),
                    updated_at=str(raw.get("updated") or ""),
                )
            )
        return records

    def _fetch_via_graphql(
        self,
        client: httpx.Client,
        mode: str,
        lang: str,
    ) -> list[ItemRecord]:
        game_mode = "pve" if mode.lower() == "pve" else "regular"
        delay = 2.0
        resp: httpx.Response | None = None
        for attempt in range(3):
            resp = client.post(
                GRAPHQL_ENDPOINT,
                json={
                    "query": GRAPHQL_ITEMS_QUERY,
                    "variables": {"lang": lang, "gameMode": game_mode},
                },
            )
            if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                retry_after = resp.headers.get("Retry-After")
                wait_sec = float(retry_after) if (retry_after and retry_after.isdigit()) else delay
                time.sleep(min(wait_sec, 30.0))
                delay *= 2.0
                continue
            break
        if resp is None or resp.status_code != 200:
            code = resp.status_code if resp is not None else -1
            snippet = resp.text[:200] if resp is not None else ""
            raise RuntimeError(f"GraphQL HTTP {code}: {snippet}")

        body = resp.json()
        if body.get("errors"):
            raise RuntimeError(f"GraphQL errors: {body['errors']}")

        raw_items: list[dict[str, Any]] = body.get("data", {}).get("items", [])
        records: list[ItemRecord] = []
        for raw in raw_items:
            uid = str(raw.get("id") or "")
            if not uid:
                continue
            sell_for = raw.get("sellFor") or []
            flea_allowed = False
            best_trader_rub = 0
            best_trader_name = ""
            for offer in sell_for:
                src = str(offer.get("source") or "")
                rub = int(offer.get("priceRUB") or 0)
                if src == "fleaMarket":
                    flea_allowed = True
                elif rub > best_trader_rub:
                    best_trader_rub = rub
                    vendor = offer.get("vendor") or {}
                    best_trader_name = str(vendor.get("name") or src)

            base_price = int(raw.get("basePrice") or 0)
            if uid in CURRENCY_UIDS and best_trader_rub <= 0:
                best_trader_rub = max(1, base_price)
                best_trader_name = "货币"
            avg24h = int(raw.get("avg24hPrice") or 0) if flea_allowed else 0
            last_low = int(raw.get("lastLowPrice") or 0) if flea_allowed else 0
            flea_price, best_price, best_source = compute_best_price(
                flea_avg24h=avg24h,
                flea_last_low=last_low,
                trader_price_rub=best_trader_rub,
                strategy=self.cfg.flea_price_strategy,
            )

            w = max(1, int(raw.get("width") or 1))
            h = max(1, int(raw.get("height") or 1))
            stack_max = max(1, int(raw.get("stackMaxSize") or 1))
            records.append(
                ItemRecord(
                    uid=uid,
                    name=str(raw.get("name") or "").strip(),
                    short_name=str(raw.get("shortName") or "").strip(),
                    tags=[str(t) for t in (raw.get("types") or [])],
                    slots=w * h,
                    width=w,
                    height=h,
                    stack_max_size=stack_max,
                    flea_avg24h=avg24h,
                    flea_last_low=last_low,
                    flea_price=flea_price,
                    trader_price_rub=best_trader_rub,
                    trader_name=best_trader_name,
                    base_price=base_price,
                    best_price=best_price,
                    best_source=best_source,
                    icon_url=str(raw.get("iconLink") or f"{ASSET_BASE_URL}/{uid}-icon.webp"),
                    grid_image_url=str(
                        raw.get("gridImageLink") or f"{ASSET_BASE_URL}/{uid}-grid-image.webp"
                    ),
                    base_image_url=str(
                        raw.get("baseImageLink") or f"{ASSET_BASE_URL}/{uid}-base-image.webp"
                    ),
                    updated_at=str(raw.get("updated") or ""),
                )
            )
        return records
