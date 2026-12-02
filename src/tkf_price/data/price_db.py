"""本地 SQLite 物品与价格数据库 + 内存高速模糊检索索引。"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from rapidfuzz import fuzz, process

from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import ItemRecord, PriceSource

_NORM_RE = re.compile(r"[\s\-_·•/\\()（）【】\[\]\"'‘’“”.,，。:：]+")
# 塔科夫小字号数字/字母高发形近混淆映射（M4AI->M4A1 / 6845->6B45 / 28-1013->ZB-1013 / LSAWM->L5AWM / NaCi->NaCl）
_OCR_CONFUSABLE_TRANS = str.maketrans({"0": "o", "1": "l", "i": "l", "5": "s", "8": "b", "2": "z"})


def normalize_text(text: str) -> str:
    """归一化中英文物品名与简称，提升 OCR 容错匹配率。"""
    if not text:
        return ""
    return _NORM_RE.sub("", text).lower()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS item_dimensions (
    uid TEXT PRIMARY KEY,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS items (
    uid TEXT NOT NULL,
    mode TEXT NOT NULL,
    name TEXT NOT NULL,
    short_name TEXT NOT NULL,
    en_name TEXT NOT NULL DEFAULT '',
    en_short_name TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL,
    slots INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    stack_max_size INTEGER NOT NULL DEFAULT 1,
    flea_avg24h INTEGER NOT NULL,
    flea_last_low INTEGER NOT NULL,
    flea_price INTEGER NOT NULL,
    trader_price_rub INTEGER NOT NULL,
    trader_name TEXT NOT NULL,
    base_price INTEGER NOT NULL,
    best_price INTEGER NOT NULL,
    best_source TEXT NOT NULL,
    icon_url TEXT NOT NULL,
    grid_image_url TEXT NOT NULL,
    base_image_url TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (uid, mode)
);

CREATE INDEX IF NOT EXISTS idx_items_mode ON items(mode);
"""


class PriceDatabase:
    """本地 SQLite 物价库，并在内存维护极速查询结构（支持离线运行）。"""

    def __init__(self, db_path: Path, mode: str = "pve") -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.mode = mode.lower()

        self._by_uid: dict[str, ItemRecord] = {}
        self._by_dims: dict[tuple[int, int], list[ItemRecord]] = defaultdict(list)
        self._by_slots: dict[int, list[ItemRecord]] = defaultdict(list)
        self._norm_name_to_uids: dict[str, list[str]] = defaultdict(list)
        self._norm_short_to_uids: dict[str, list[str]] = defaultdict(list)
        self._all_norm_names: list[str] = []
        self._all_norm_shorts: list[str] = []

        self._init_schema()
        self.reload(self.mode)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # 兼容旧版本地库平滑迁移新增字段（stack_max_size / 英文双语简称）
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(items)")}
            if "stack_max_size" not in cols:
                conn.execute("ALTER TABLE items ADD COLUMN stack_max_size INTEGER NOT NULL DEFAULT 1")
            if "en_name" not in cols:
                conn.execute("ALTER TABLE items ADD COLUMN en_name TEXT NOT NULL DEFAULT ''")
            if "en_short_name" not in cols:
                conn.execute("ALTER TABLE items ADD COLUMN en_short_name TEXT NOT NULL DEFAULT ''")

    def save_sync_payload(self, payload: SyncPayload, mode: str | None = None) -> int:
        """批量写入远程同步结果；若为 304 Not Modified 则仅更新检查时间并复用本地缓存。"""
        target_mode = (mode or self.mode).lower()
        if payload.not_modified:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                    (f"last_synced_at:{target_mode}", payload.synced_at),
                )
            # 若外部 tkf-sync.exe 刚刚更新了 SQLite，此处 304 也需重新加载磁盘最新数据到内存
            if target_mode == self.mode:
                self.reload(self.mode)
            return self.item_count

        with self._connect() as conn:
            known_dims = {
                row["uid"]: (int(row["width"]), int(row["height"]))
                for row in conn.execute("SELECT uid, width, height FROM item_dimensions")
            }

            rows = []
            new_dims = []
            for it in payload.items:
                w, h = it.width, it.height
                if w > 0 and h > 0:
                    new_dims.append((it.uid, w, h))
                elif it.uid in known_dims:
                    w, h = known_dims[it.uid]
                rows.append(
                    (
                        it.uid,
                        target_mode,
                        it.name,
                        it.short_name,
                        it.en_name,
                        it.en_short_name,
                        json.dumps(it.tags, ensure_ascii=False),
                        it.slots,
                        w,
                        h,
                        max(1, it.stack_max_size),
                        it.flea_avg24h,
                        it.flea_last_low,
                        it.flea_price,
                        it.trader_price_rub,
                        it.trader_name,
                        it.base_price,
                        it.best_price,
                        it.best_source.value,
                        it.icon_url,
                        it.grid_image_url,
                        it.base_image_url,
                        it.updated_at,
                    )
                )

            conn.execute("DELETE FROM items WHERE mode = ?", (target_mode,))
            conn.executemany(
                """
                INSERT INTO items (
                    uid, mode, name, short_name, en_name, en_short_name,
                    tags_json, slots, width, height,
                    stack_max_size, flea_avg24h, flea_last_low, flea_price, trader_price_rub,
                    trader_name, base_price, best_price, best_source,
                    icon_url, grid_image_url, base_image_url, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            if new_dims:
                conn.executemany(
                    "INSERT OR REPLACE INTO item_dimensions(uid, width, height) VALUES (?, ?, ?)",
                    new_dims,
                )

            meta_rows = [
                (f"last_synced_at:{target_mode}", payload.synced_at),
                (f"source_endpoint:{target_mode}", payload.source_endpoint),
                (f"item_count:{target_mode}", str(len(rows))),
                (f"usd_to_rub:{target_mode}", str(payload.usd_to_rub)),
                (f"eur_to_rub:{target_mode}", str(payload.eur_to_rub)),
                (f"etag:{target_mode}", payload.etag),
            ]
            conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", meta_rows)

        if target_mode == self.mode:
            self.reload(self.mode)
        return len(rows)

    def update_dimensions(self, dims_map: dict[str, tuple[int, int]]) -> None:
        """从本地下载的透明网格图回填精确 (cols, rows) 尺寸并持久化。"""
        if not dims_map:
            return
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO item_dimensions(uid, width, height) VALUES (?, ?, ?)",
                [(uid, w, h) for uid, (w, h) in dims_map.items() if w > 0 and h > 0],
            )
            conn.executemany(
                "UPDATE items SET width = ?, height = ?, slots = ? WHERE uid = ?",
                [(w, h, w * h, uid) for uid, (w, h) in dims_map.items() if w > 0 and h > 0],
            )
        self.reload(self.mode)

    def reload(self, mode: str | None = None) -> int:
        """将指定模式（PvP / PvE）的全量物品原子构建并切换内存索引（线程安全无竞态）。"""
        target_mode = mode.lower() if mode is not None else self.mode

        by_uid: dict[str, ItemRecord] = {}
        by_dims: dict[tuple[int, int], list[ItemRecord]] = defaultdict(list)
        by_slots: dict[int, list[ItemRecord]] = defaultdict(list)
        norm_name_to_uids: dict[str, list[str]] = defaultdict(list)
        norm_short_to_uids: dict[str, list[str]] = defaultdict(list)

        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM items WHERE mode = ?", (target_mode,)).fetchall()

        row_keys = set(rows[0].keys()) if rows else set()
        has_en_cols = "en_name" in row_keys and "en_short_name" in row_keys
        for row in rows:
            item = ItemRecord(
                uid=row["uid"],
                name=row["name"],
                short_name=row["short_name"],
                en_name=row["en_name"] if has_en_cols else "",
                en_short_name=row["en_short_name"] if has_en_cols else "",
                tags=json.loads(row["tags_json"]),
                slots=int(row["slots"]),
                width=int(row["width"]),
                height=int(row["height"]),
                stack_max_size=int(row["stack_max_size"]),
                flea_avg24h=int(row["flea_avg24h"]),
                flea_last_low=int(row["flea_last_low"]),
                flea_price=int(row["flea_price"]),
                trader_price_rub=int(row["trader_price_rub"]),
                trader_name=row["trader_name"],
                base_price=int(row["base_price"]),
                best_price=int(row["best_price"]),
                best_source=PriceSource(row["best_source"]),
                icon_url=row["icon_url"],
                grid_image_url=row["grid_image_url"],
                base_image_url=row["base_image_url"],
                updated_at=row["updated_at"],
            )
            by_uid[item.uid] = item
            by_slots[item.slots].append(item)
            if item.width > 0 and item.height > 0:
                by_dims[(item.width, item.height)].append(item)

            for raw_n in (item.name, item.en_name):
                norm_name = normalize_text(raw_n)
                if norm_name and item.uid not in norm_name_to_uids[norm_name]:
                    norm_name_to_uids[norm_name].append(item.uid)
            for raw_s in (item.short_name, item.en_short_name):
                norm_short = normalize_text(raw_s)
                if norm_short and item.uid not in norm_short_to_uids[norm_short]:
                    norm_short_to_uids[norm_short].append(item.uid)

        all_norm_names = list(norm_name_to_uids.keys())
        all_norm_shorts = list(norm_short_to_uids.keys())

        # 原子替换整个索引引用，杜绝后台刷新/切换模式时 VisionWorker 遍历到被清空的字典
        self.mode = target_mode
        self._by_uid = by_uid
        self._by_dims = by_dims
        self._by_slots = by_slots
        self._norm_name_to_uids = norm_name_to_uids
        self._norm_short_to_uids = norm_short_to_uids
        self._all_norm_names = all_norm_names
        self._all_norm_shorts = all_norm_shorts
        return len(by_uid)

    @property
    def item_count(self) -> int:
        return len(self._by_uid)

    def get_meta(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def last_synced_at(self, mode: str | None = None) -> str | None:
        m = (mode or self.mode).lower()
        return self.get_meta(f"last_synced_at:{m}")

    def has_bilingual_names(self) -> bool:
        """检查当前已加载物价库是否包含英文双语简称（用于旧库升级后自动穿透 304 自愈）。"""
        return any(bool(it.en_short_name) for it in self._by_uid.values())

    def last_etag(self, mode: str | None = None) -> str | None:
        m = (mode or self.mode).lower()
        val = self.get_meta(f"etag:{m}")
        return val if val else None

    def is_cache_fresh(self, min_interval_minutes: int, mode: str | None = None) -> bool:
        """判断本地物价库是否仍在保鲜期内，避免频繁启动重复请求远端。"""
        if self.item_count == 0:
            return False
        ts_str = self.last_synced_at(mode)
        if not ts_str:
            return False
        try:
            synced_dt = datetime.fromisoformat(ts_str)
            if synced_dt.tzinfo is None:
                synced_dt = synced_dt.replace(tzinfo=UTC)
            age_min = (datetime.now(UTC) - synced_dt).total_seconds() / 60.0
            return age_min < max(0, min_interval_minutes)
        except ValueError:
            return False

    def all_items(self) -> list[ItemRecord]:
        return list(self._by_uid.values())

    def get(self, uid: str) -> ItemRecord | None:
        return self._by_uid.get(uid)

    def candidates_by_dims(self, cols: int, rows: int, include_rotated: bool = True) -> list[ItemRecord]:
        """按格子尺寸获取候选物品（默认同时包含旋转 90° 的对应尺寸）。"""
        result = list(self._by_dims.get((cols, rows), []))
        if include_rotated and cols != rows:
            result.extend(self._by_dims.get((rows, cols), []))
        if not result:
            # 尚未完成图标宽高回填时，退化为按总格数过滤
            result = list(self._by_slots.get(cols * rows, []))
        return result

    @staticmethod
    def _canonical_rank(item: ItemRecord) -> tuple[int, int, int]:
        """同名/同简称碰撞时优先标准可交易物品，避免 0₽ 活动克隆体（如 50+ 已密封武器箱）或 450₽ 禁售弹药包克隆体抢占首位。"""
        has_price = 1 if item.best_price > 0 else 0
        is_flea_allowed = 0 if "noFlea" in item.tags else 1
        return (has_price, is_flea_allowed, item.best_price)

    def match_full_name(
        self,
        ocr_text: str,
        limit: int = 5,
        min_score: float = 60.0,
    ) -> list[tuple[ItemRecord, float]]:
        """根据悬停 Tooltip OCR 的完整物品中文名进行高精度模糊匹配（返回 0~100 分）。"""
        query = normalize_text(ocr_text)
        by_uid = self._by_uid
        all_names = self._all_norm_names
        name_to_uids = self._norm_name_to_uids
        if not query or not all_names:
            return []

        # 精确命中优先（同类重名按标准可交易优先排序）
        if query in name_to_uids:
            hits = [by_uid[uid] for uid in name_to_uids[query] if uid in by_uid]
            hits.sort(key=self._canonical_rank, reverse=True)
            return [(it, 100.0) for it in hits[:limit]]

        matches = process.extract(
            query,
            all_names,
            scorer=fuzz.WRatio,
            limit=limit * 2,
            score_cutoff=min_score,
        )
        out: list[tuple[ItemRecord, float]] = []
        seen: set[str] = set()
        for norm_name, score, _ in matches:
            cands = [by_uid[uid] for uid in name_to_uids.get(norm_name, []) if uid in by_uid]
            cands.sort(key=self._canonical_rank, reverse=True)
            for item in cands:
                if item.uid in seen:
                    continue
                seen.add(item.uid)
                out.append((item, float(score)))
                if len(out) >= limit:
                    return out
        return out

    def match_short_name(
        self,
        ocr_text: str,
        candidate_uids: list[str] | None = None,
        limit: int = 5,
        min_score: float = 55.0,
    ) -> list[tuple[ItemRecord, float]]:
        """根据物品格右上角简称 OCR 进行消歧匹配（支持限定候选集以大幅提升精度）。"""
        query = normalize_text(ocr_text)
        if not query:
            return []

        if candidate_uids is not None:
            scored: list[tuple[ItemRecord, float]] = []
            by_uid = self._by_uid
            has_cjk_q = any("\u4e00" <= ch <= "\u9fff" for ch in query)
            conf_q = query.translate(_OCR_CONFUSABLE_TRANS) if (not has_cjk_q and len(query) >= 3) else ""
            for uid in candidate_uids:
                item = by_uid.get(uid)
                if item is None:
                    continue
                short_forms = [s for s in (normalize_text(item.short_name), normalize_text(item.en_short_name)) if s]
                full_forms = [f for f in (normalize_text(item.name), normalize_text(item.en_name)) if f]
                if not short_forms and not full_forms:
                    continue
                score = 0.0
                for sn in short_forms:
                    s_cur = 0.0
                    if query == sn:
                        s_cur = 100.0
                    elif conf_q and len(sn) == len(query) and conf_q == sn.translate(_OCR_CONFUSABLE_TRANS):
                        # 数字/字母形近混淆完全一致（如 6845==6B45 / LSAWM==L5AWM / NaCi==NaCl / 281013==ZB1013），
                        # 封顶 95.0 (< 96.0) 仍须过视觉佐证，兼顾高召回与零误报
                        s_cur = 95.0
                    elif len(sn) == 1:
                        # 单字简称（如 "P" / "T" / "药"）必须精确相等，绝不允许 WRatio 子串匹配污染 Humpback/Compass/CPU！
                        s_cur = 0.0
                    elif (
                        sn.startswith(query)
                        and ((has_cjk_q and len(query) >= 4) or (not has_cjk_q and len(query) >= 6))
                        and (len(query) / max(1, len(sn))) >= 0.72
                    ):
                        # 仅对真正被格子右缘截断的长简称给前缀高分（上限 93.5 必须过视觉核验，
                        # 彻底杜绝 Blac->Black 579万 / glock17->glock17viper / rpk16->rpk16drum / mp153->mp153660mm！）
                        s_cur = 89.5 + 4.0 * (len(query) / max(1, len(sn)))
                    elif len(sn) <= 4 or len(query) <= 4:
                        # 短词（含 3~4 字英文简称如 CST / BT / CPU / Blac）禁用 WRatio 的 partial_ratio，
                        # 彻底杜绝 "CST"->"STM缓冲管"(77.8万) 或 "LBT-1961A"->"BT" 的子串投毒！
                        s_cur = float(fuzz.ratio(query, sn))
                    elif len(query) >= 3 and query in sn:
                        s_cur = 86.0 * (min(len(query), len(sn)) / max(len(query), len(sn))) + 6.0
                    else:
                        s_cur = float(fuzz.WRatio(query, sn))
                    if s_cur > score:
                        score = s_cur
                # 兼容旧版汉化/英文简称/截断简称直接来自物品全名的情况（严禁 2~5 字符短 ASCII 前缀投毒，
                # 彻底杜绝 BL:->BloodSample 286万 / Bla->BlankRFID 53.4万 / .Tac->TacticalIdeas！）
                if full_forms and score < 92.0 and len(query) >= 2:
                    for fn in full_forms:
                        name_score = 0.0
                        if query == fn:
                            name_score = 94.0
                        elif (has_cjk_q and (fn.startswith(query) or query in fn)) or (
                            (not has_cjk_q) and len(query) >= 6 and fn.startswith(query)
                        ):
                            name_score = 84.0 + 8.0 * (len(query) / max(1, len(fn)))
                        elif (not has_cjk_q) and len(query) >= 6 and query in fn:
                            # 长英文型号子串（如 324x42 -> March Tactical 3-24x42）
                            name_score = 84.0 + 6.0 * (len(query) / max(1, len(fn)))
                        elif len(query) >= 4:
                            name_score = float(fuzz.ratio(query, fn)) * 0.88
                        if name_score > score:
                            score = name_score
                if score >= min_score:
                    scored.append((item, score))
            scored.sort(key=lambda x: (x[1], self._canonical_rank(x[0])), reverse=True)
            return scored[:limit]

        all_shorts = self._all_norm_shorts
        short_to_uids = self._norm_short_to_uids
        by_uid = self._by_uid
        if not all_shorts:
            return []
        if query in short_to_uids:
            hits = [by_uid[uid] for uid in short_to_uids[query] if uid in by_uid]
            hits.sort(key=self._canonical_rank, reverse=True)
            return [(it, 100.0) for it in hits[:limit]]

        scorer = fuzz.ratio if len(query) <= 4 else fuzz.WRatio
        matches = process.extract(
            query,
            all_shorts,
            scorer=scorer,
            limit=limit * 3,
            score_cutoff=min_score,
        )
        out: list[tuple[ItemRecord, float]] = []
        seen: set[str] = set()
        for norm_short, score, _ in matches:
            if len(norm_short) == 1 and norm_short != query:
                continue
            if len(norm_short) <= 2 and norm_short != query and scorer is fuzz.WRatio:
                continue
            cands = [by_uid[uid] for uid in short_to_uids.get(norm_short, []) if uid in by_uid]
            cands.sort(key=self._canonical_rank, reverse=True)
            for item in cands:
                if item.uid in seen:
                    continue
                seen.add(item.uid)
                out.append((item, float(score)))
                if len(out) >= limit:
                    return out
        return out
