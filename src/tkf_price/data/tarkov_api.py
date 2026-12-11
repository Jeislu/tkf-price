"""tarkov.dev 远程数据源客户端。

主通道采用 tarkov.dev 官方静态 CDN JSON (`https://json.tarkov.dev/{gameMode}/items` + `items_zh`)：
- 原生区分真实 PvE 与 PvP 经济数据，含精确占格 width/height、noFlea 标记与各商人 priceRUB
- 支持 ETag (`If-None-Match`) 条件请求，数据未变时返回 304 Not Modified（零流量、零风控风险）
- 对 429 / 5xx 实施礼貌退避（Retry-After / 指数退避），并在主通道异常时降级至 GraphQL
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx

from tkf_price import __version__
from tkf_price.config import DataConfig
from tkf_price.data.pricing import compute_best_price
from tkf_price.models import ItemRecord, PriceSource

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
    containsItems {
      count
      item {
        id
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
    # weapon_or_preset_uid -> (recursive_legal_mod_uids, default_preset_mod_uids)
    weapon_legal_mods: dict[str, tuple[list[str], list[str]]] = field(default_factory=dict)
    ammo_box_unpacked: bool = False
    # uid -> (quest_fir_count, quest_total_count, hideout_fir_count, hideout_total_count)
    item_requirements: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    requirements_synced: bool = False


class TarkovApiClient:
    """低频礼貌型 tarkov.dev 物价同步客户端（支持 ETag 304 与真 PvE/PvP 经济分流）。"""

    def __init__(self, data_cfg: DataConfig) -> None:
        self.cfg = data_cfg
        self._headers = {
            "User-Agent": f"tkf-price-overlay/{__version__} (polite-low-freq-client)",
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
                ammo_box_unpacked=True,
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
        weapon_legal_mods = self._extract_weapon_mod_graph(raw_items_dict)
        item_reqs, reqs_ok = self._fetch_item_requirements(client, game_mode=game_mode)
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
            weapon_legal_mods=weapon_legal_mods,
            ammo_box_unpacked=True,
            item_requirements=item_reqs,
            requirements_synced=reqs_ok,
        )

    def fetch_item_requirements(self, mode: str = "pve") -> tuple[dict[str, tuple[int, int, int, int]], bool]:
        """独立从 json.tarkov.dev 静态 CDN 拉取任务与藏身处物品需求表（零 GraphQL 依赖）。"""
        game_mode = "pve" if mode.lower() == "pve" else "regular"
        with httpx.Client(
            headers=self._headers,
            timeout=self.cfg.request_timeout_sec,
            follow_redirects=True,
        ) as client:
            return self._fetch_item_requirements(client, game_mode=game_mode)

    def _fetch_item_requirements(
        self,
        client: httpx.Client,
        game_mode: str,
    ) -> tuple[dict[str, tuple[int, int, int, int]], bool]:
        """从静态 CDN `/{game_mode}/tasks` 与 `/{game_mode}/hideout` 汇总物品任务/藏身处需求（失败时静默降级）。"""
        tasks_data: dict[str, Any] = {}
        hideout_data: dict[str, Any] = {}
        tasks_ok = False
        hideout_ok = False

        try:
            t_resp = self._get_with_polite_backoff(client, f"{JSON_CDN_BASE}/{game_mode}/tasks")
            if t_resp.status_code == 200:
                raw_t = t_resp.json().get("data", {})
                if isinstance(raw_t, dict) and isinstance(raw_t.get("tasks"), dict):
                    tasks_data = raw_t["tasks"]
                    tasks_ok = True
        except Exception as exc:
            logger.warning("拉取任务需求表 (%s/tasks) 失败，跳过任务角标更新: %s", game_mode, exc)

        try:
            h_resp = self._get_with_polite_backoff(client, f"{JSON_CDN_BASE}/{game_mode}/hideout")
            if h_resp.status_code == 200:
                raw_h = h_resp.json().get("data", {})
                if isinstance(raw_h, dict):
                    hideout_data = raw_h
                    hideout_ok = True
        except Exception as exc:
            logger.warning("拉取藏身处需求表 (%s/hideout) 失败，跳过藏身处角标更新: %s", game_mode, exc)

        if not tasks_ok and not hideout_ok:
            return {}, False

        parsed = self._parse_item_requirements(tasks_data, hideout_data)
        logger.info(
            "已汇总 %s 任务/藏身处需求物品 %d 种 (tasks=%s, hideout=%s)",
            game_mode.upper(),
            len(parsed),
            "OK" if tasks_ok else "FAIL",
            "OK" if hideout_ok else "FAIL",
        )
        return parsed, (tasks_ok and hideout_ok)

    @staticmethod
    def _parse_item_requirements(
        tasks_raw: dict[str, Any],
        hideout_raw: dict[str, Any],
    ) -> dict[str, tuple[int, int, int, int]]:
        """解析静态任务与藏身处 JSON，返回 uid -> (quest_fir, quest_total, hideout_fir, hideout_total)。"""
        q_fir: dict[str, int] = {}
        q_total: dict[str, int] = {}
        h_fir: dict[str, int] = {}
        h_total: dict[str, int] = {}

        for task in (tasks_raw or {}).values():
            if not isinstance(task, dict):
                continue
            # 按单任务去重合并 giveItem 与 findItem，避免同任务成对的 findItem+giveItem 双倍重复计数
            task_give_fir: dict[str, int] = {}
            task_give_all: dict[str, int] = {}
            task_find_fir: dict[str, int] = {}
            for ob in task.get("objectives") or []:
                if not isinstance(ob, dict):
                    continue
                otype = str(ob.get("type") or "")
                if otype not in ("giveItem", "findItem"):
                    continue
                items = ob.get("items") or []
                # 跳过接受 >8 种宽泛替代品（如“任意食物/医疗品”）的通配目标，避免满屏无效角标
                if not isinstance(items, list) or not (1 <= len(items) <= 8):
                    continue
                cnt = max(1, int(ob.get("count") or 1))
                is_fir = bool(ob.get("foundInRaid"))
                for raw_uid in items:
                    uid = str(raw_uid or "")
                    if not uid or uid in CURRENCY_UIDS:
                        continue
                    if otype == "giveItem":
                        task_give_all[uid] = task_give_all.get(uid, 0) + cnt
                        if is_fir:
                            task_give_fir[uid] = task_give_fir.get(uid, 0) + cnt
                    elif otype == "findItem" and is_fir:
                        task_find_fir[uid] = task_find_fir.get(uid, 0) + cnt

            for uid in set(task_give_all) | set(task_find_fir):
                add_all = max(task_give_all.get(uid, 0), task_find_fir.get(uid, 0))
                add_fir = max(task_give_fir.get(uid, 0), task_find_fir.get(uid, 0))
                if add_all > 0:
                    q_total[uid] = q_total.get(uid, 0) + add_all
                if add_fir > 0:
                    q_fir[uid] = q_fir.get(uid, 0) + add_fir

        for station in (hideout_raw or {}).values():
            if not isinstance(station, dict):
                continue
            for lvl in station.get("levels") or []:
                if not isinstance(lvl, dict):
                    continue
                for req in lvl.get("itemRequirements") or []:
                    if not isinstance(req, dict):
                        continue
                    uid = str(req.get("item") or "")
                    if not uid or uid in CURRENCY_UIDS:
                        continue
                    cnt = max(1, int(req.get("count") or 1))
                    attrs = req.get("attributes")
                    is_fir = False
                    if isinstance(attrs, dict):
                        is_fir = bool(attrs.get("foundInRaid"))
                    elif isinstance(attrs, list):
                        is_fir = any(
                            isinstance(a, dict)
                            and a.get("name") == "foundInRaid"
                            and str(a.get("value", "")).lower() == "true"
                            for a in attrs
                        )
                    h_total[uid] = h_total.get(uid, 0) + cnt
                    if is_fir:
                        h_fir[uid] = h_fir.get(uid, 0) + cnt

        all_uids = set(q_total) | set(q_fir) | set(h_total) | set(h_fir)
        return {
            uid: (
                q_fir.get(uid, 0),
                q_total.get(uid, 0),
                h_fir.get(uid, 0),
                h_total.get(uid, 0),
            )
            for uid in all_uids
        }

    @staticmethod
    def _extract_weapon_mod_graph(
        raw_items_dict: dict[str, dict[str, Any]],
        max_depth: int = 6,
    ) -> dict[str, tuple[list[str], list[str]]]:
        """从已下载的 json.tarkov.dev 静态图谱递归计算每把武器的合法配件闭包与原厂默认配件集（零额外请求）。"""
        if not raw_items_dict:
            return {}

        graph: dict[str, tuple[list[str], list[str]]] = {}
        # 1) 对每把基础枪械（非 preset）做递归 BFS 展开 properties.slots[].filters.allowedItems
        for uid_key, raw in raw_items_dict.items():
            uid = str(raw.get("id") or uid_key)
            types = raw.get("types") or []
            if "gun" not in types or "preset" in types:
                continue

            # 收集该枪原厂默认配件（枪身 containsItems ∪ defaultPreset.containsItems，剔除自身）
            default_mods: set[str] = set()
            for ci in raw.get("containsItems") or []:
                muid = str(ci.get("item") or "")
                if muid and muid != uid:
                    default_mods.add(muid)
            props = raw.get("properties") or {}
            dp_uid = str(props.get("defaultPreset") or "")
            if dp_uid and dp_uid in raw_items_dict:
                for ci in (raw_items_dict[dp_uid].get("containsItems") or []):
                    muid = str(ci.get("item") or "")
                    if muid and muid != uid:
                        default_mods.add(muid)

            # 递归 BFS 展开所有槽位允许配件（含多级导轨/护木/转接器/镜座嵌套）
            seen: set[str] = {uid}
            legal: set[str] = set(default_mods)
            q: deque[tuple[str, int]] = deque([(uid, 0)])
            while q:
                cur_uid, depth = q.popleft()
                if depth >= max_depth:
                    continue
                cur_props = (raw_items_dict.get(cur_uid) or {}).get("properties") or {}
                for slot in cur_props.get("slots") or []:
                    filt = slot.get("filters") or {}
                    excl = set(filt.get("excludedItems") or ())
                    for allowed_uid in filt.get("allowedItems") or ():
                        if not allowed_uid or allowed_uid in excl or allowed_uid not in raw_items_dict:
                            continue
                        legal.add(allowed_uid)
                        if allowed_uid not in seen:
                            seen.add(allowed_uid)
                            q.append((allowed_uid, depth + 1))

            if legal:
                graph[uid] = (sorted(legal), sorted(default_mods))

        # 2) 将武器预设（preset）UID 也映射到对应底枪的合法配件闭包，兼容检视窗识别到预设 UID 的情况
        for uid_key, raw in raw_items_dict.items():
            uid = str(raw.get("id") or uid_key)
            types = raw.get("types") or []
            if "preset" not in types:
                continue
            base_uid = str((raw.get("properties") or {}).get("baseItem") or "")
            if base_uid and base_uid in graph and uid not in graph:
                base_legal, base_default = graph[base_uid]
                preset_mods = set(base_default)
                for ci in raw.get("containsItems") or []:
                    muid = str(ci.get("item") or "")
                    if muid and muid != base_uid and muid != uid:
                        preset_mods.add(muid)
                graph[uid] = (base_legal, sorted(preset_mods))

        return graph

    @staticmethod
    def _apply_unpacked_ammobox_prices(
        records: list[ItemRecord],
        contains_map: dict[str, list[tuple[str, int]]],
    ) -> int:
        """利用 containsItems 为禁售 (noFlea) 弹药包计算“包内发数 × 单发价”真实价值（替代 450₽ 纸盒商人价）。"""
        if not records or not contains_map:
            return 0
        by_uid = {r.uid: r for r in records}
        updated = 0
        for rec in records:
            if "ammoBox" not in rec.tags or "noFlea" not in rec.tags:
                continue
            children = contains_map.get(rec.uid)
            if not children:
                continue
            unpacked_best = 0
            unpacked_trader = 0
            unpacked_flea = 0
            for child_uid, qty in children:
                if qty <= 0:
                    continue
                child = by_uid.get(child_uid)
                if child is None or child.best_price <= 0:
                    continue
                unpacked_best += qty * child.best_price
                unpacked_trader += qty * child.trader_price_rub
                if child.best_source == PriceSource.FLEA:
                    unpacked_flea += qty * child.best_price
            if unpacked_best > rec.best_price:
                rec.best_price = unpacked_best
                rec.trader_price_rub = max(rec.trader_price_rub, unpacked_trader)
                rec.best_source = (
                    PriceSource.FLEA if unpacked_flea > unpacked_trader else PriceSource.TRADER
                )
                updated += 1
        return updated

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
        contains_map: dict[str, list[tuple[str, int]]] = {}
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
            if "ammoBox" in types and "noFlea" in types:
                raw_ci = raw.get("containsItems") or []
                parsed_ci = [
                    (str(ci.get("item") or ""), int(ci.get("count") or 0))
                    for ci in raw_ci
                    if ci.get("item") and int(ci.get("count") or 0) > 0
                ]
                if parsed_ci:
                    contains_map[uid] = parsed_ci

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
            raw_offers = raw.get("lastOfferCount")
            last_offer_count = int(raw_offers) if raw_offers is not None else -1
            bg_color = str(raw.get("backgroundColor") or "").strip().lower()
            if uid in CURRENCY_UIDS and best_trader_rub <= 0:
                best_trader_rub = max(1, base_price)
                best_trader_name = "货币"
            flea_price, best_price, best_source = compute_best_price(
                flea_avg24h=avg24h,
                flea_last_low=last_low,
                trader_price_rub=best_trader_rub,
                strategy=self.cfg.flea_price_strategy,
                base_price=base_price,
                last_offer_count=last_offer_count,
                is_mod=("mods" in types),
                deduct_fee=self.cfg.flea_deduct_fee,
                intel_center_level=self.cfg.intel_center_level,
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
                    background_color=bg_color,
                    last_offer_count=last_offer_count,
                )
            )
        self._apply_unpacked_ammobox_prices(records, contains_map)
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
        contains_map: dict[str, list[tuple[str, int]]] = {}
        for raw in raw_items:
            uid = str(raw.get("id") or "")
            if not uid:
                continue
            types = [str(t) for t in (raw.get("types") or [])]
            if "ammoBox" in types and "noFlea" in types:
                parsed_ci = [
                    (str((ci.get("item") or {}).get("id") or ""), int(ci.get("count") or 0))
                    for ci in (raw.get("containsItems") or [])
                    if isinstance(ci, dict)
                    and (ci.get("item") or {}).get("id")
                    and int(ci.get("count") or 0) > 0
                ]
                if parsed_ci:
                    contains_map[uid] = parsed_ci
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
                base_price=base_price,
                is_mod=("mods" in types),
                deduct_fee=self.cfg.flea_deduct_fee,
                intel_center_level=self.cfg.intel_center_level,
            )

            w = max(1, int(raw.get("width") or 1))
            h = max(1, int(raw.get("height") or 1))
            stack_max = max(1, int(raw.get("stackMaxSize") or 1))
            records.append(
                ItemRecord(
                    uid=uid,
                    name=str(raw.get("name") or "").strip(),
                    short_name=str(raw.get("shortName") or "").strip(),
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
        self._apply_unpacked_ammobox_prices(records, contains_map)
        return records
