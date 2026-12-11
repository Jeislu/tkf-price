"""本地 SQLite 物品与价格数据库 + 内存高速模糊检索索引。"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rapidfuzz import fuzz, process

from tkf_price.data.pricing import compute_best_price
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import ItemRecord, PriceSource

_NORM_RE = re.compile(r"[\s\-_·•/\\()（）【】\[\]\"'‘’“”.,，。:：]+")
# 俄文西里尔同形字母统一映射为拉丁字母（修复 tarkov.dev 中 '9х19 M9A3' / 'МP-155 Ultima' 导致 2K 简称前缀失配！）
_CYRILLIC_HOMOGLYPH_TRANS = str.maketrans(
    {
        "а": "a",
        "в": "b",
        "с": "c",
        "е": "e",
        "н": "h",
        "к": "k",
        "м": "m",
        "о": "o",
        "р": "p",
        "т": "t",
        "х": "x",
        "у": "y",
    }
)
# 塔科夫小字号数字/字母高发形近混淆映射（M4AI->M4A1 / 6845->6B45 / 28-1013->ZB-1013 / LSAWM->L5AWM / NaCi->NaCl）
_OCR_CONFUSABLE_TRANS = str.maketrans({"0": "o", "1": "l", "i": "l", "5": "s", "8": "b", "2": "z"})


def normalize_text(text: str) -> str:
    """归一化中英文物品名与简称（含西里尔同形字母与 PP-OCRv5 乘号 × 归一），提升 OCR 容错匹配率。"""
    if not text:
        return ""
    pre = text.replace("×", "x").replace("✕", "x")
    return _NORM_RE.sub("", pre).lower().translate(_CYRILLIC_HOMOGLYPH_TRANS)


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
    background_color TEXT NOT NULL DEFAULT '',
    last_offer_count INTEGER NOT NULL DEFAULT -1,
    PRIMARY KEY (uid, mode)
);

CREATE TABLE IF NOT EXISTS weapon_legal_mods (
    weapon_uid TEXT PRIMARY KEY,
    legal_mods_json TEXT NOT NULL,
    default_mods_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS item_requirements (
    uid TEXT NOT NULL,
    mode TEXT NOT NULL,
    quest_fir_count INTEGER NOT NULL DEFAULT 0,
    quest_total_count INTEGER NOT NULL DEFAULT 0,
    hideout_fir_count INTEGER NOT NULL DEFAULT 0,
    hideout_total_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (uid, mode)
);

CREATE INDEX IF NOT EXISTS idx_items_mode ON items(mode);
CREATE INDEX IF NOT EXISTS idx_item_reqs_mode ON item_requirements(mode);
"""


@dataclass
class _DbSnapshot:
    """不可变价格索引快照（reload 时单次引用替换，彻底消灭跨线程撕裂读与 PvP/PvE 缓存污染）。"""

    mode: str
    by_uid: dict[str, ItemRecord]
    by_dims: dict[tuple[int, int], list[ItemRecord]]
    by_slots: dict[int, list[ItemRecord]]
    norm_name_to_uids: dict[str, list[str]]
    norm_short_to_uids: dict[str, list[str]]
    conf_short_to_uids: dict[str, list[str]]
    uid_norm_forms: dict[str, tuple[tuple[tuple[str, str], ...], tuple[str, ...]]]
    dim_uids_by_key: dict[tuple[int, int], tuple[str, ...]]
    dim_key_by_id: dict[int, tuple[int, int]]
    dim_char_uids: dict[tuple[int, int], dict[str, set[str]]]
    dim_short_counts: dict[tuple[int, int, str], int]
    all_norm_names: list[str]
    all_norm_shorts: list[str]
    match_short_cache: dict[tuple[object, ...], list[tuple[ItemRecord, float]]]
    short_uid_score_cache: dict[tuple[str, bool], dict[str, float]]
    dim_full_score_cache: dict[tuple[tuple[int, int], str, bool], list[tuple[ItemRecord, float]]]
    armband_uids: tuple[str, ...]
    armband_short_norms: frozenset[str]
    mod_uids: tuple[str, ...]
    weapon_legal_mods: dict[str, frozenset[str]]
    weapon_default_mods: dict[str, frozenset[str]]


class PriceDatabase:
    """本地 SQLite 物价库，并在内存维护极速查询结构（支持离线运行）。"""

    def __init__(
        self,
        db_path: Path,
        mode: str = "pve",
        *,
        flea_price_strategy: str = "avg24h",
        flea_deduct_fee: bool = False,
        intel_center_level: int = 0,
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.mode = mode.lower()
        self.flea_price_strategy = flea_price_strategy
        self.flea_deduct_fee = bool(flea_deduct_fee)
        self.intel_center_level = int(intel_center_level)

        self._snap = _DbSnapshot(
            mode=self.mode,
            by_uid={},
            by_dims={},
            by_slots={},
            norm_name_to_uids={},
            norm_short_to_uids={},
            conf_short_to_uids={},
            uid_norm_forms={},
            dim_uids_by_key={},
            dim_key_by_id={},
            dim_char_uids={},
            dim_short_counts={},
            all_norm_names=[],
            all_norm_shorts=[],
            match_short_cache={},
            short_uid_score_cache={},
            dim_full_score_cache={},
            armband_uids=(),
            armband_short_norms=frozenset(),
            mod_uids=(),
            weapon_legal_mods={},
            weapon_default_mods={},
        )
        # 兼容外部直接读取旧属性名（单向镜像，主路径统一原子读取 self._snap）
        self._by_uid = self._snap.by_uid
        self._by_dims = self._snap.by_dims
        self._by_slots = self._snap.by_slots
        self._norm_name_to_uids = self._snap.norm_name_to_uids
        self._norm_short_to_uids = self._snap.norm_short_to_uids
        self._conf_short_to_uids = self._snap.conf_short_to_uids
        self._uid_norm_forms = self._snap.uid_norm_forms
        self._match_short_cache = self._snap.match_short_cache
        self._all_norm_names = self._snap.all_norm_names
        self._all_norm_shorts = self._snap.all_norm_shorts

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
            if "background_color" not in cols:
                conn.execute("ALTER TABLE items ADD COLUMN background_color TEXT NOT NULL DEFAULT ''")
            if "last_offer_count" not in cols:
                conn.execute("ALTER TABLE items ADD COLUMN last_offer_count INTEGER NOT NULL DEFAULT -1")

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
                        it.background_color,
                        int(it.last_offer_count),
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
                    icon_url, grid_image_url, base_image_url, updated_at,
                    background_color, last_offer_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            if payload.weapon_legal_mods:
                conn.execute("DELETE FROM weapon_legal_mods")
                conn.executemany(
                    "INSERT OR REPLACE INTO weapon_legal_mods(weapon_uid, legal_mods_json, default_mods_json) VALUES (?, ?, ?)",
                    [
                        (
                            wuid,
                            json.dumps(legal_list, separators=(",", ":")),
                            json.dumps(default_list, separators=(",", ":")),
                        )
                        for wuid, (legal_list, default_list) in payload.weapon_legal_mods.items()
                    ],
                )
            if new_dims:
                conn.executemany(
                    "INSERT OR REPLACE INTO item_dimensions(uid, width, height) VALUES (?, ?, ?)",
                    new_dims,
                )

            if payload.requirements_synced or payload.item_requirements:
                conn.execute("DELETE FROM item_requirements WHERE mode = ?", (target_mode,))
                if payload.item_requirements:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO item_requirements (
                            uid, mode, quest_fir_count, quest_total_count,
                            hideout_fir_count, hideout_total_count
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (uid, target_mode, int(qf), int(qt), int(hf), int(ht))
                            for uid, (qf, qt, hf, ht) in payload.item_requirements.items()
                        ],
                    )

            meta_rows = [
                (f"last_synced_at:{target_mode}", payload.synced_at),
                (f"source_endpoint:{target_mode}", payload.source_endpoint),
                (f"item_count:{target_mode}", str(len(rows))),
                (f"usd_to_rub:{target_mode}", str(payload.usd_to_rub)),
                (f"eur_to_rub:{target_mode}", str(payload.eur_to_rub)),
                (f"etag:{target_mode}", payload.etag),
            ]
            if payload.ammo_box_unpacked:
                meta_rows.append((f"ammo_box_unpacked_v1:{target_mode}", "1"))
            if payload.requirements_synced:
                meta_rows.append((f"item_requirements_v1:{target_mode}", "1"))
            conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", meta_rows)

        if target_mode == self.mode:
            self.reload(self.mode)
        return len(rows)

    def save_item_requirements(
        self,
        requirements: dict[str, tuple[int, int, int, int]],
        mode: str | None = None,
        *,
        mark_complete: bool = True,
    ) -> int:
        """单独持久化任务/藏身处物品需求表（用于旧库零重拉物价自动补全）。"""
        target_mode = (mode or self.mode).lower()
        with self._connect() as conn:
            conn.execute("DELETE FROM item_requirements WHERE mode = ?", (target_mode,))
            if requirements:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO item_requirements (
                        uid, mode, quest_fir_count, quest_total_count,
                        hideout_fir_count, hideout_total_count
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (uid, target_mode, int(qf), int(qt), int(hf), int(ht))
                        for uid, (qf, qt, hf, ht) in requirements.items()
                    ],
                )
            if mark_complete:
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                    (f"item_requirements_v1:{target_mode}", "1"),
                )
        if target_mode == self.mode:
            self.reload(self.mode)
        return len(requirements)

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
        conf_short_to_uids: dict[str, list[str]] = defaultdict(list)
        uid_norm_forms: dict[str, tuple[tuple[tuple[str, str], ...], tuple[str, ...]]] = {}

        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM items WHERE mode = ?", (target_mode,)).fetchall()
            mod_graph_rows = conn.execute(
                "SELECT weapon_uid, legal_mods_json, default_mods_json FROM weapon_legal_mods"
            ).fetchall()
            req_rows = conn.execute(
                """
                SELECT uid, quest_fir_count, quest_total_count,
                       hideout_fir_count, hideout_total_count
                FROM item_requirements WHERE mode = ?
                """,
                (target_mode,),
            ).fetchall()

        req_by_uid: dict[str, tuple[int, int, int, int]] = {
            str(r["uid"]): (
                int(r["quest_fir_count"]),
                int(r["quest_total_count"]),
                int(r["hideout_fir_count"]),
                int(r["hideout_total_count"]),
            )
            for r in req_rows
        }

        row_keys = set(rows[0].keys()) if rows else set()
        has_en_cols = "en_name" in row_keys and "en_short_name" in row_keys
        has_meta_cols = "background_color" in row_keys and "last_offer_count" in row_keys
        for row in rows:
            tags = json.loads(row["tags_json"])
            flea_avg24h = int(row["flea_avg24h"])
            flea_last_low = int(row["flea_last_low"])
            flea_price = int(row["flea_price"])
            trader_price_rub = int(row["trader_price_rub"])
            base_price = int(row["base_price"])
            best_price = int(row["best_price"])
            best_source = PriceSource(row["best_source"])
            last_offer_count = int(row["last_offer_count"]) if has_meta_cols else -1
            if "noFlea" not in tags and (flea_avg24h > 0 or flea_last_low > 0):
                flea_price, best_price, best_source = compute_best_price(
                    flea_avg24h=flea_avg24h,
                    flea_last_low=flea_last_low,
                    trader_price_rub=trader_price_rub,
                    strategy=self.flea_price_strategy,
                    base_price=base_price,
                    last_offer_count=last_offer_count,
                    is_mod=("mods" in tags),
                    deduct_fee=self.flea_deduct_fee,
                    intel_center_level=self.intel_center_level,
                )
            qf_cnt, qt_cnt, hf_cnt, ht_cnt = req_by_uid.get(row["uid"], (0, 0, 0, 0))
            item = ItemRecord(
                uid=row["uid"],
                name=row["name"],
                short_name=row["short_name"],
                en_name=row["en_name"] if has_en_cols else "",
                en_short_name=row["en_short_name"] if has_en_cols else "",
                tags=tags,
                slots=int(row["slots"]),
                width=int(row["width"]),
                height=int(row["height"]),
                stack_max_size=int(row["stack_max_size"]),
                flea_avg24h=flea_avg24h,
                flea_last_low=flea_last_low,
                flea_price=flea_price,
                trader_price_rub=trader_price_rub,
                trader_name=row["trader_name"],
                base_price=base_price,
                best_price=best_price,
                best_source=best_source,
                icon_url=row["icon_url"],
                grid_image_url=row["grid_image_url"],
                base_image_url=row["base_image_url"],
                updated_at=row["updated_at"],
                background_color=row["background_color"] if has_meta_cols else "",
                last_offer_count=last_offer_count,
                quest_fir_count=qf_cnt,
                quest_total_count=qt_cnt,
                hideout_fir_count=hf_cnt,
                hideout_total_count=ht_cnt,
            )
            by_uid[item.uid] = item
            by_slots[item.slots].append(item)
            if item.width > 0 and item.height > 0:
                by_dims[(item.width, item.height)].append(item)

            full_norms: list[str] = []
            for raw_n in (item.name, item.en_name):
                norm_name = normalize_text(raw_n)
                if norm_name:
                    if norm_name not in full_norms:
                        full_norms.append(norm_name)
                    if item.uid not in norm_name_to_uids[norm_name]:
                        norm_name_to_uids[norm_name].append(item.uid)
            short_pairs: list[tuple[str, str]] = []
            seen_sn: set[str] = set()
            for raw_s in (item.short_name, item.en_short_name):
                norm_short = normalize_text(raw_s)
                if norm_short:
                    if norm_short not in seen_sn:
                        seen_sn.add(norm_short)
                        short_pairs.append((norm_short, norm_short.translate(_OCR_CONFUSABLE_TRANS)))
                    if item.uid not in norm_short_to_uids[norm_short]:
                        norm_short_to_uids[norm_short].append(item.uid)
                if norm_short and len(norm_short) >= 3 and not any("\u4e00" <= ch <= "\u9fff" for ch in norm_short):
                    cs = norm_short.translate(_OCR_CONFUSABLE_TRANS)
                    if item.uid not in conf_short_to_uids[cs]:
                        conf_short_to_uids[cs].append(item.uid)
            uid_norm_forms[item.uid] = (tuple(short_pairs), tuple(full_norms))

        all_norm_names = list(norm_name_to_uids.keys())
        all_norm_shorts = list(norm_short_to_uids.keys())

        # 预构建不可变同尺寸 UID 元组（含旋转 90°），供 match_short_name 零碰撞 O(1) 缓存复用
        dim_uids_by_key: dict[tuple[int, int], tuple[str, ...]] = {}
        dim_key_by_id: dict[int, tuple[int, int]] = {}
        all_dim_keys = set(by_dims.keys()) | {(h, w) for (w, h) in by_dims.keys()}
        for cols, rows in all_dim_keys:
            items_d = list(by_dims.get((cols, rows), []))
            if cols != rows:
                items_d.extend(by_dims.get((rows, cols), []))
            if not items_d:
                items_d = list(by_slots.get(cols * rows, []))
            exact_uids = tuple(
                it.uid
                for it in items_d
                if it.width <= 0
                or it.height <= 0
                or (it.width, it.height) in {(cols, rows), (rows, cols)}
            )
            dim_uids_by_key[(cols, rows)] = exact_uids
            dim_key_by_id[id(exact_uids)] = (cols, rows)

        armband_uid_list: list[str] = []
        armband_sn_set: set[str] = set()
        mod_uid_list: list[str] = []
        _mod_tag_set = ("mods", "pistolGrip", "suppressor", "ammo")
        _mod_excl_set = ("ammoBox", "gun", "preset")
        for it in by_uid.values():
            if "臂带" in it.name or "armband" in it.en_name.lower():
                armband_uid_list.append(it.uid)
                for raw_sn in (it.short_name, it.en_short_name):
                    ns = normalize_text(raw_sn)
                    if ns:
                        armband_sn_set.add(ns)
            if any(t in _mod_tag_set for t in it.tags) and not any(t in _mod_excl_set for t in it.tags):
                mod_uid_list.append(it.uid)

        weapon_legal_mods: dict[str, frozenset[str]] = {}
        weapon_default_mods: dict[str, frozenset[str]] = {}
        for mrow in mod_graph_rows:
            wuid = str(mrow["weapon_uid"])
            try:
                weapon_legal_mods[wuid] = frozenset(json.loads(mrow["legal_mods_json"]))
                weapon_default_mods[wuid] = frozenset(json.loads(mrow["default_mods_json"]))
            except Exception:
                continue

        armband_uids_tup = tuple(armband_uid_list)
        mod_uids_tup = tuple(mod_uid_list)
        dim_key_by_id[id(armband_uids_tup)] = (-2, -2)
        dim_key_by_id[id(mod_uids_tup)] = (-1, -1)

        # 预构建不可变分桶级字符倒排索引（100% 数学无损：与 query 零共同字符的条目任意模糊分恒为 0.0 < 55.0），
        # 将中文/低频字符简称查询从全桶 O(2549) 压降至 O(30~150)，且严格保持与全量扫描逐分等价！
        dim_char_uids: dict[tuple[int, int], dict[str, set[str]]] = {}
        uid_chars_cache: dict[str, set[str]] = {}
        for uid_k, (s_pairs, f_forms) in uid_norm_forms.items():
            ch_set: set[str] = set()
            for sn_k, sn_c in s_pairs:
                ch_set.update(sn_k)
                ch_set.update(sn_c)
            for fn_k in f_forms:
                ch_set.update(fn_k)
            uid_chars_cache[uid_k] = ch_set

        for d_key, d_uids in (
            list(dim_uids_by_key.items())
            + [((-2, -2), armband_uids_tup), ((-1, -1), mod_uids_tup)]
        ):
            inv: dict[str, set[str]] = defaultdict(set)
            for u_k in d_uids:
                for ch in uid_chars_cache.get(u_k, ()):
                    inv[ch].add(u_k)
            dim_char_uids[d_key] = dict(inv)

        # 预构建 (cols, rows, norm_sn) -> 同尺寸有价条目数 O(1) 索引，消灭热点循环内 30 万次 normalize_text！
        dim_short_counts: dict[tuple[int, int, str], int] = defaultdict(int)
        for (dc, dr), d_uids in dim_uids_by_key.items():
            for u_k in d_uids:
                it_k = by_uid.get(u_k)
                if it_k is None or it_k.best_price <= 0:
                    continue
                s_pairs_k = uid_norm_forms.get(u_k, ((), ()))[0]
                for sn_norm_k, _ in s_pairs_k:
                    if sn_norm_k:
                        dim_short_counts[(dc, dr, sn_norm_k)] += 1

        snap = _DbSnapshot(
            mode=target_mode,
            by_uid=by_uid,
            by_dims=dict(by_dims),
            by_slots=dict(by_slots),
            norm_name_to_uids=dict(norm_name_to_uids),
            norm_short_to_uids=dict(norm_short_to_uids),
            conf_short_to_uids=dict(conf_short_to_uids),
            uid_norm_forms=uid_norm_forms,
            dim_uids_by_key=dim_uids_by_key,
            dim_key_by_id=dim_key_by_id,
            dim_char_uids=dim_char_uids,
            dim_short_counts=dict(dim_short_counts),
            all_norm_names=all_norm_names,
            all_norm_shorts=all_norm_shorts,
            match_short_cache={},
            short_uid_score_cache={},
            dim_full_score_cache={},
            armband_uids=armband_uids_tup,
            armband_short_norms=frozenset(armband_sn_set),
            mod_uids=mod_uids_tup,
            weapon_legal_mods=weapon_legal_mods,
            weapon_default_mods=weapon_default_mods,
        )

        # 单引用原子切换整个不可变快照（杜绝跨线程撕裂读与 PvP/PvE 切模式缓存投毒！）
        self._snap = snap
        self.mode = target_mode
        self._by_uid = snap.by_uid
        self._by_dims = snap.by_dims
        self._by_slots = snap.by_slots
        self._norm_name_to_uids = snap.norm_name_to_uids
        self._norm_short_to_uids = snap.norm_short_to_uids
        self._conf_short_to_uids = snap.conf_short_to_uids
        self._uid_norm_forms = snap.uid_norm_forms
        self._match_short_cache = snap.match_short_cache
        self._all_norm_names = snap.all_norm_names
        self._all_norm_shorts = snap.all_norm_shorts
        return len(by_uid)

    @property
    def item_count(self) -> int:
        return len(self._snap.by_uid)

    def get_meta(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def last_synced_at(self, mode: str | None = None) -> str | None:
        m = (mode or self.mode).lower()
        return self.get_meta(f"last_synced_at:{m}")

    def has_bilingual_names(self) -> bool:
        """检查当前已加载物价库是否包含英文双语简称（用于旧库升级后自动穿透 304 自愈）。"""
        return any(bool(it.en_short_name) for it in self._snap.by_uid.values())

    def has_weapon_mod_graph(self) -> bool:
        """检查本地库是否已落盘武器递归配件兼容图谱（用于旧库升级后自动穿透 304 补全）。"""
        return bool(self._snap.weapon_legal_mods)

    def has_unpacked_ammo_boxes(self, mode: str | None = None) -> bool:
        """检查本地库是否已完成禁售弹药包 containsItems 拆包估价（旧库升级自动穿透 304 补全）。"""
        m = (mode or self.mode).lower()
        return self.get_meta(f"ammo_box_unpacked_v1:{m}") == "1"

    def has_item_requirements(self, mode: str | None = None) -> bool:
        """检查本地库是否已落盘任务/藏身处物品需求表（旧库升级自动补全，免重拉全量物价）。"""
        m = (mode or self.mode).lower()
        return self.get_meta(f"item_requirements_v1:{m}") == "1"

    def configure_pricing(
        self,
        *,
        flea_price_strategy: str | None = None,
        flea_deduct_fee: bool | None = None,
        intel_center_level: int | None = None,
    ) -> bool:
        """在线更新比价/手续费配置，若发生变化则原子重载内存索引立刻生效。"""
        changed = False
        if flea_price_strategy is not None and flea_price_strategy != self.flea_price_strategy:
            self.flea_price_strategy = flea_price_strategy
            changed = True
        if flea_deduct_fee is not None and bool(flea_deduct_fee) != self.flea_deduct_fee:
            self.flea_deduct_fee = bool(flea_deduct_fee)
            changed = True
        if intel_center_level is not None and int(intel_center_level) != self.intel_center_level:
            self.intel_center_level = int(intel_center_level)
            changed = True
        if changed:
            self.reload(self.mode)
        return changed

    def legal_mods_for_weapon(self, weapon_uid: str) -> frozenset[str]:
        """返回指定武器（或武器预设）的递归合法配件 UID 集合；缺失时返回空集。"""
        return self._snap.weapon_legal_mods.get(weapon_uid, frozenset())

    def default_preset_mods_for_weapon(self, weapon_uid: str) -> frozenset[str]:
        """返回指定武器的原厂默认预设配件 UID 集合（用于同简称视觉孪生配件决胜先验）。"""
        return self._snap.weapon_default_mods.get(weapon_uid, frozenset())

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
        return list(self._snap.by_uid.values())

    def get(self, uid: str) -> ItemRecord | None:
        return self._snap.by_uid.get(uid)

    def candidates_by_dims(self, cols: int, rows: int, include_rotated: bool = True) -> list[ItemRecord]:
        """按格子尺寸获取候选物品（默认同时包含旋转 90° 的对应尺寸）。"""
        snap = self._snap
        result = list(snap.by_dims.get((cols, rows), []))
        if include_rotated and cols != rows:
            result.extend(snap.by_dims.get((rows, cols), []))
        if not result:
            # 尚未完成图标宽高回填时，退化为按总格数过滤
            result = list(snap.by_slots.get(cols * rows, []))
        return result

    def dim_candidate_uids(self, cols: int, rows: int) -> tuple[str, ...]:
        """返回预构建的不可变精确尺寸候选 UID 元组，供 match_short_name 零碰撞缓存使用。"""
        snap = self._snap
        cached = snap.dim_uids_by_key.get((cols, rows))
        if cached is not None:
            return cached
        items_d = self.candidates_by_dims(cols, rows, include_rotated=True)
        return tuple(
            it.uid
            for it in items_d
            if it.width <= 0
            or it.height <= 0
            or (it.width, it.height) in {(cols, rows), (rows, cols)}
        )

    def count_same_shortname_in_dim(self, short_name: str, cols: int, rows: int) -> int:
        """O(1) 返回同尺寸桶内共享相同标准化简称的有价条目数（随快照原子刷新，零正则开销）。"""
        norm_sn = normalize_text(short_name)
        if not norm_sn:
            return 1
        snap = self._snap
        cnt = snap.dim_short_counts.get((int(cols), int(rows), norm_sn))
        if cnt is not None:
            return cnt
        if (int(cols), int(rows)) in snap.dim_uids_by_key:
            return 0
        # 非常见尺寸回退实时统计
        total = 0
        for uid in self.dim_candidate_uids(cols, rows):
            it = snap.by_uid.get(uid)
            if it is None or it.best_price <= 0:
                continue
            s_pairs = snap.uid_norm_forms.get(uid, ((), ()))[0]
            if any(sn == norm_sn for sn, _ in s_pairs):
                total += 1
        return total

    def armband_uids(self) -> tuple[str, ...]:
        """返回库中全部臂带类物品的不可变 UID 元组（用于装备栏『臂带』槽位物理互斥约束）。"""
        return self._snap.armband_uids

    def armband_short_norms(self) -> frozenset[str]:
        """返回库中全部臂带类物品的归一化简称集合。"""
        return self._snap.armband_short_norms

    def mod_candidate_uids(self) -> tuple[str, ...]:
        """返回库中全部跨尺寸武器配件与单发弹药 UID 元组（供武器检视窗 1×1 配件槽检索，排除整枪/预设/弹药包）。"""
        return self._snap.mod_uids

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
        snap = self._snap
        by_uid = snap.by_uid
        all_names = snap.all_norm_names
        name_to_uids = snap.norm_name_to_uids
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

    @staticmethod
    def _score_candidate_short(
        item: ItemRecord,
        forms: tuple[tuple[tuple[str, str], ...], tuple[str, ...]] | None,
        query: str,
        q_len: int,
        has_cjk_q: bool,
        conf_q: str,
        allow_en_prefix: bool,
        allow_cjk_prefix: bool,
        min_prefix_ratio: float,
    ) -> float:
        """对单个候选物品计算简称/全名模糊分（纯函数，结果仅依赖 (uid, query, is_dotted_abbr)，100% 可缓存复用）。"""
        if forms is not None:
            short_pairs, full_forms = forms
        else:
            short_pairs = tuple(
                (s, s.translate(_OCR_CONFUSABLE_TRANS))
                for s in (normalize_text(item.short_name), normalize_text(item.en_short_name))
                if s
            )
            full_forms = tuple(
                f for f in (normalize_text(item.name), normalize_text(item.en_name)) if f
            )
        if not short_pairs and not full_forms:
            return -1.0
        fuzz_ratio = fuzz.ratio
        fuzz_wratio = fuzz.WRatio
        score = 0.0
        for sn, sn_conf in short_pairs:
            s_cur = 0.0
            sn_len = len(sn)
            if query == sn:
                s_cur = 100.0
            elif conf_q and sn_len == q_len and conf_q == sn_conf:
                s_cur = 95.0
            elif sn_len == 1:
                s_cur = 0.0
            elif q_len == 1:
                # 单字中文仅允许匹配 2 字简称的首字前缀（如右缘被裁的 '火'->'火柴'、'欧'->'欧元'），
                # 严禁尾字泛称（如白卡 '钥匙卡' 被切剩 '卡'）通过 fuzz.ratio=66.7 劫持高价彩色简称（'绿卡'/'黄卡'/'黑卡'）！
                s_cur = 66.7 if (has_cjk_q and sn_len == 2 and sn.startswith(query)) else 0.0
            elif (
                (allow_cjk_prefix or allow_en_prefix)
                and sn.startswith(query)
                and (q_len / max(1, sn_len)) >= min_prefix_ratio
            ):
                s_cur = 89.5 + 4.0 * (q_len / max(1, sn_len))
            elif has_cjk_q and q_len >= 2 and sn_len == q_len + 1 and sn.startswith(query):
                # 右侧视口裁掉最后 1 个汉字的短简称前缀（如 '检查' -> '检查站' 48.1万）优先于仅含子串的无关全名（如 X光检查室钥匙）
                s_cur = 91.5
            elif has_cjk_q and q_len >= 2 and sn_len == q_len + 1 and sn.endswith(query):
                # 左侧裁掉首字 1 个汉字的短简称后缀（如 '匙卡' -> '钥匙卡'），优先于全名含泛称子串的高价变体（如 '实验室钥匙卡·绿' 简称实为 '绿卡'！）
                s_cur = 89.0
            elif sn_len <= 4 or q_len <= 4:
                # 长度比数学剪枝 + RapidFuzz C++ score_cutoff=55.0 无损早退
                if (sn_len <= q_len * 3) and (q_len <= sn_len * 3):
                    s_cur = float(fuzz_ratio(query, sn, score_cutoff=55.0))
            elif q_len >= 3 and query in sn:
                s_cur = 86.0 * (min(q_len, sn_len) / max(q_len, sn_len)) + 6.0
            else:
                s_cur = float(fuzz_wratio(query, sn, score_cutoff=55.0))
            if s_cur > score:
                score = s_cur
        if full_forms and score < 92.0 and q_len >= 2:
            max_fn_ratio_len = int(q_len * 2.25) + 1
            min_fn_ratio_len = max(1, int(q_len / 2.25) - 1)
            for fn in full_forms:
                name_score = 0.0
                fn_len = len(fn)
                if query == fn:
                    name_score = 94.0
                elif (has_cjk_q and (fn.startswith(query) or (q_len >= 3 and query in fn))) or (
                    (not has_cjk_q) and q_len >= 6 and fn.startswith(query)
                ):
                    name_score = 84.0 + 8.0 * (q_len / max(1, fn_len))
                elif has_cjk_q and q_len == 2 and query in fn:
                    # 2 字中文仅作为全名中后部泛称子串（如 '匙卡' in '实验室钥匙卡绿'）时降权，严禁压过真实简称后缀匹配
                    name_score = 78.0 + 2.0 * (q_len / max(1, fn_len))
                elif (not has_cjk_q) and q_len >= 6 and query in fn:
                    name_score = 84.0 + 6.0 * (q_len / max(1, fn_len))
                elif q_len >= 4 and min_fn_ratio_len <= fn_len <= max_fn_ratio_len:
                    # 数学无损剪枝 + score_cutoff=62.5（62.5 * 0.88 = 55.0）
                    raw_fn_r = float(fuzz_ratio(query, fn, score_cutoff=62.5))
                    if raw_fn_r > 0.0:
                        name_score = raw_fn_r * 0.88
                if (
                    has_cjk_q
                    and q_len >= 4
                    and name_score < 92.5
                    and short_pairs
                ):
                    # 简中客户端复合简称（如 'M4A1上机匣'）：DB shortName='M4A1' 为前缀，且余下汉字后缀 '上机匣' 同时存在于全名
                    for sn, _ in short_pairs:
                        if len(sn) >= 3 and query.startswith(sn):
                            rem = query[len(sn) :]
                            if (
                                len(rem) >= 2
                                and any("\u4e00" <= ch <= "\u9fff" for ch in rem)
                                and sn in fn
                                and rem in fn
                            ):
                                name_score = max(name_score, 92.5)
                                break
                if name_score > score:
                    score = name_score
        return score

    def match_short_name(
        self,
        ocr_text: str,
        candidate_uids: list[str] | tuple[str, ...] | None = None,
        limit: int = 5,
        min_score: float = 55.0,
    ) -> list[tuple[ItemRecord, float]]:
        """根据物品格右上角简称 OCR 进行消歧匹配（支持限定候选集，整桶全分数缓存 + 单 query 按 UID 零重复复用）。"""
        query = normalize_text(ocr_text)
        if not query:
            return []
        is_dotted_abbr = ocr_text.strip().endswith(".")

        snap = self._snap
        cache = snap.match_short_cache
        by_uid = snap.by_uid
        uid_forms = snap.uid_norm_forms

        if candidate_uids is not None:
            q_key = (query, is_dotted_abbr)
            dim_key = (
                snap.dim_key_by_id.get(id(candidate_uids))
                if isinstance(candidate_uids, tuple)
                else None
            )

            # 快速路径 1：同尺寸/配件/臂带不可变桶整桶全分数缓存（对任意 min_score >= 55 与 limit 均 O(limit) 命中）
            if dim_key is not None and min_score >= 55.0:
                b_key = (dim_key, query, is_dotted_abbr)
                full_sorted = snap.dim_full_score_cache.get(b_key)
                if full_sorted is not None:
                    out_fast: list[tuple[ItemRecord, float]] = []
                    for it, sc in full_sorted:
                        if sc < min_score:
                            break
                        out_fast.append((it, sc))
                        if len(out_fast) >= limit:
                            break
                    return out_fast

            # 按 (query, is_dotted_abbr) 共享 UID 级分数字典，彻底消除动态 pool_uids 与多波次重复计算 RapidFuzz
            q_score_cache = snap.short_uid_score_cache
            q_scores = q_score_cache.get(q_key)
            if q_scores is None:
                if len(q_score_cache) >= 2048:
                    q_score_cache.clear()
                q_scores = {}
                q_score_cache[q_key] = q_scores

            q_len = len(query)
            has_cjk_q = any("\u4e00" <= ch <= "\u9fff" for ch in query)
            conf_q = query.translate(_OCR_CONFUSABLE_TRANS) if (not has_cjk_q and q_len >= 3) else ""
            allow_en_prefix = (not has_cjk_q) and (q_len >= 6 or (is_dotted_abbr and q_len >= 5))
            allow_cjk_prefix = has_cjk_q and q_len >= 4
            min_prefix_ratio = 0.54 if (is_dotted_abbr and q_len >= 5) else 0.72
            score_fn = self._score_candidate_short

            if dim_key is not None and min_score >= 55.0:
                inv_map = snap.dim_char_uids.get(dim_key)
                if inv_map is not None:
                    q_chars = set(query)
                    if conf_q:
                        q_chars.update(conf_q)
                    scan_uids_set: set[str] = set()
                    for ch in q_chars:
                        u_hit = inv_map.get(ch)
                        if u_hit:
                            scan_uids_set.update(u_hit)
                    scan_iter: tuple[str, ...] | set[str] = scan_uids_set
                else:
                    scan_iter = candidate_uids

                bucket_hits: list[tuple[ItemRecord, float]] = []
                for uid in scan_iter:
                    item = by_uid.get(uid)
                    if item is None:
                        continue
                    score = q_scores.get(uid)
                    if score is None:
                        score = score_fn(
                            item,
                            uid_forms.get(uid),
                            query,
                            q_len,
                            has_cjk_q,
                            conf_q,
                            allow_en_prefix,
                            allow_cjk_prefix,
                            min_prefix_ratio,
                        )
                        q_scores[uid] = score
                    if score >= 55.0:
                        bucket_hits.append((item, score))
                bucket_hits.sort(key=lambda x: (x[1], self._canonical_rank(x[0])), reverse=True)
                if len(snap.dim_full_score_cache) >= 2048:
                    snap.dim_full_score_cache.clear()
                snap.dim_full_score_cache[(dim_key, query, is_dotted_abbr)] = bucket_hits
                out_b: list[tuple[ItemRecord, float]] = []
                for it, sc in bucket_hits:
                    if sc < min_score:
                        break
                    out_b.append((it, sc))
                    if len(out_b) >= limit:
                        break
                return out_b

            scored: list[tuple[ItemRecord, float]] = []
            for uid in candidate_uids:
                item = by_uid.get(uid)
                if item is None:
                    continue
                score = q_scores.get(uid)
                if score is None:
                    score = score_fn(
                        item,
                        uid_forms.get(uid),
                        query,
                        q_len,
                        has_cjk_q,
                        conf_q,
                        allow_en_prefix,
                        allow_cjk_prefix,
                        min_prefix_ratio,
                    )
                    q_scores[uid] = score
                if score >= min_score:
                    scored.append((item, score))
            scored.sort(key=lambda x: (x[1], self._canonical_rank(x[0])), reverse=True)
            return scored[:limit]

        cache_key: tuple[object, ...] = (None, query, is_dotted_abbr, limit, min_score)
        cached = cache.get(cache_key)
        if cached is not None:
            return list(cached)

        def _store_cache(res: list[tuple[ItemRecord, float]]) -> list[tuple[ItemRecord, float]]:
            if len(cache) >= 4096:
                cache.clear()
            cache[cache_key] = list(res)
            return res

        all_shorts = snap.all_norm_shorts
        short_to_uids = snap.norm_short_to_uids
        if not all_shorts:
            return []
        if query in short_to_uids:
            hits = [by_uid[uid] for uid in short_to_uids[query] if uid in by_uid]
            hits.sort(key=self._canonical_rank, reverse=True)
            return _store_cache([(it, 100.0) for it in hits[:limit]])

        has_cjk_q = any("\u4e00" <= ch <= "\u9fff" for ch in query)
        if not has_cjk_q and len(query) >= 3 and min_score <= 95.0:
            conf_q = query.translate(_OCR_CONFUSABLE_TRANS)
            conf_map = snap.conf_short_to_uids
            if conf_q in conf_map:
                c_hits = [
                    by_uid[uid]
                    for uid in conf_map[conf_q]
                    if uid in by_uid
                    and any(len(sn) == len(query) for sn, _ in uid_forms.get(uid, ((), ()))[0])
                ]
                if c_hits:
                    c_hits.sort(key=self._canonical_rank, reverse=True)
                    return _store_cache([(it, 95.0) for it in c_hits[:limit]])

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
            if len(query) == 1 and norm_short != query:
                if not (has_cjk_q and len(norm_short) == 2 and norm_short.startswith(query)):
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
                    return _store_cache(out)
        return _store_cache(out)
