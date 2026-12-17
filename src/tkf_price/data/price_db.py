"""本地 SQLite 物品与价格数据库 + 内存高速模糊检索索引。"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

from tkf_price.data.market_depth import MAX_AGE, MIN_OFFERS, MarketQuote, age_seconds
from tkf_price.data.pricing import compute_best_price
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import NO_SUPPLY, ItemRecord, PriceSource, SupplyHistory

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


@lru_cache(maxsize=8192)
def _catalog_names(name: str, en_name: str, short: str, en_short: str):
    """只复用公开目录里相同的双语名称，不缓存屏幕 OCR 或用户输入。"""
    full = tuple(dict.fromkeys(filter(None, (normalize_text(name), normalize_text(en_name)))))
    forms = dict.fromkeys(filter(None, (normalize_text(short), normalize_text(en_short))))
    return tuple((sn, sn.translate(_OCR_CONFUSABLE_TRANS)) for sn in forms), full


def _read_supply(raw: str | None, as_of: str) -> SupplyHistory:
    if raw:
        try:
            data = SupplyHistory(**json.loads(raw))
            counts = (data.samples_7d, data.full_7d, data.samples_30d, data.full_30d)
            if (
                all(type(n) is int and n >= 0 for n in counts)
                and data.full_7d <= data.samples_7d <= data.samples_30d
                and data.full_7d <= data.full_30d <= data.samples_30d
                and data.full_30d - data.full_7d <= data.samples_30d - data.samples_7d
                and data.pattern in ("", "短时少单", "长期少单", "供应不稳")
                and type(data.volatile) is bool and type(data.thin_48h) is bool
                and type(data.estimate) is int and type(data.estimate_samples) is int
                and (
                    (data.estimate, data.estimate_samples, data.estimate_as_of) == (0, 0, "")
                    or (
                        not data.volatile and 0 < data.estimate < 10**12
                        and 3 <= data.estimate_samples <= data.full_7d
                        and 0 < age_seconds(data.estimate_as_of, datetime.fromisoformat(as_of)) <= 86400
                    )
                )
            ):
                return data
        except (ValueError, TypeError):
            pass
    return NO_SUPPLY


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

CREATE TABLE IF NOT EXISTS pve_market_depth (
    uid TEXT PRIMARY KEY,
    count INTEGER NOT NULL,
    band INTEGER NOT NULL,
    state TEXT NOT NULL,
    as_of TEXT NOT NULL,
    checked_at TEXT NOT NULL,
    warning TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pve_market_supply (
    uid TEXT PRIMARY KEY,
    as_of TEXT NOT NULL,
    summary TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pve_band_history (
    uid TEXT NOT NULL,
    observed TEXT NOT NULL,
    band INTEGER NOT NULL,
    PRIMARY KEY (uid, observed)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_pve_band_age ON pve_band_history(observed);

CREATE INDEX IF NOT EXISTS idx_items_mode ON items(mode);
CREATE INDEX IF NOT EXISTS idx_item_reqs_mode ON item_requirements(mode);
"""


@dataclass(frozen=True, slots=True)
class BandHistory:
    """本机采集的可靠税前区间价，不含公开历史估算。"""

    samples_7d: int = 0
    samples_30d: int = 0
    reference: int = 0
    observed: str = ""
    volatile: bool = False


@dataclass
class _DbSnapshot:
    """不可变 PvE 价格索引快照（reload 时单次引用替换，避免跨线程撕裂读）。"""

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
    pricing_token: object = field(default_factory=object)


class PriceDatabase:
    """本地 SQLite 物价库，并在内存维护极速查询结构（支持离线运行）。"""

    def __init__(
        self,
        db_path: Path,
        *,
        flea_deduct_fee: bool = True,
        intel_center_level: int = 0,
        hideout_management_level: int = 0,
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._publish_lock = threading.RLock()
        self.flea_deduct_fee = bool(flea_deduct_fee)
        self.intel_center_level = int(intel_center_level)
        self.hideout_management_level = max(0, min(50, int(hideout_management_level)))

        self._read_view: ContextVar[_DbSnapshot | None] = ContextVar("price_view", default=None)
        self._published = _DbSnapshot(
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
        self.reload()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @property
    def _snap(self) -> _DbSnapshot:
        return self._read_view.get() or self._published

    @contextmanager
    def read_snapshot(self) -> Iterator[None]:
        """让一次扫描的候选、价格和词表指向同一份索引，不阻塞后台发布和界面查价。"""
        token = self._read_view.set(self._snap)
        try:
            yield
        finally:
            self._read_view.reset(token)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            self._prune_history(conn, datetime.now(UTC))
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

    def save_sync_payload(self, payload: SyncPayload) -> int:
        """批量写入远程同步结果；若为 304 Not Modified 则仅更新检查时间并复用本地缓存。"""
        if payload.not_modified:
            with self._connect() as conn:
                if not conn.execute("SELECT 1 FROM items WHERE mode='pve' LIMIT 1").fetchone():
                    raise ValueError("304 但本地没有可用的 PvE 快照，请强制刷新")
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                    ("last_synced_at:pve", payload.synced_at),
                )
            # 若外部 tkf-sync.exe 刚刚更新了 SQLite，此处 304 也需重新加载磁盘最新数据到内存
            self.reload()
            return self.item_count

        if not payload.items or any(not it.uid.strip() or not it.name.strip() for it in payload.items):
            raise ValueError("物品清单为空或不完整，已保留旧缓存")
        if len({it.uid for it in payload.items}) != len(payload.items):
            raise ValueError("物品清单含重复编号，已保留旧缓存")
        with self._connect() as conn:
            # 大规模缺失通常是残缺的 200 响应。先核对再触碰 ETag 或现有数据。
            previous = conn.execute("SELECT COUNT(*) FROM items WHERE mode='pve'").fetchone()[0]
            if previous >= 100 and len(payload.items) * 2 < previous:
                raise ValueError("物品数量异常下降，已保留旧缓存")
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
                        "pve",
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

            conn.execute("DELETE FROM items WHERE mode = ?", ("pve",))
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

            complete = payload.requirements_synced and bool(payload.item_requirements)
            if not complete:
                conn.execute("DELETE FROM meta WHERE key='item_requirements_v1:pve'")
            else:
                conn.execute("DELETE FROM item_requirements WHERE mode = ?", ("pve",))
                if payload.item_requirements:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO item_requirements (
                            uid, mode, quest_fir_count, quest_total_count,
                            hideout_fir_count, hideout_total_count
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (uid, "pve", int(qf), int(qt), int(hf), int(ht))
                            for uid, (qf, qt, hf, ht) in payload.item_requirements.items()
                        ],
                    )

            meta_rows = [
                ("last_changed_at:pve", payload.synced_at),
                ("last_synced_at:pve", payload.synced_at),
                ("source_endpoint:pve", payload.source_endpoint),
                ("item_count:pve", str(len(rows))),
                ("usd_to_rub:pve", str(payload.usd_to_rub)),
                ("eur_to_rub:pve", str(payload.eur_to_rub)),
                ("etag:pve", payload.etag),
            ]
            if payload.ammo_box_unpacked:
                meta_rows.append(("ammo_box_unpacked_v1:pve", "1"))
            if complete:
                meta_rows.append(("item_requirements_v1:pve", "1"))
            conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", meta_rows)

        self.reload()
        return len(rows)

    def save_item_requirements(
        self,
        requirements: dict[str, tuple[int, int, int, int]],
        *,
        mark_complete: bool = True,
    ) -> int:
        """单独持久化任务/藏身处物品需求表（用于旧库零重拉物价自动补全）。"""
        with self._connect() as conn:
            if not mark_complete or not requirements:
                conn.execute("DELETE FROM meta WHERE key='item_requirements_v1:pve'")
                return 0
            conn.execute("DELETE FROM item_requirements WHERE mode = ?", ("pve",))
            if requirements:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO item_requirements (
                        uid, mode, quest_fir_count, quest_total_count,
                        hideout_fir_count, hideout_total_count
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (uid, "pve", int(qf), int(qt), int(hf), int(ht))
                        for uid, (qf, qt, hf, ht) in requirements.items()
                    ],
                )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                ("item_requirements_v1:pve", "1"),
            )
        self.reload()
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
                "UPDATE items SET width = ?, height = ?, slots = ? WHERE uid = ? AND mode = ?",
                [(w, h, w * h, uid, "pve") for uid, (w, h) in dims_map.items() if w > 0 and h > 0],
            )
        self.reload()

    def reload(self) -> int:
        """从 PvE 分区原子构建并切换全量物品内存索引（线程安全无竞态）。"""
        with self._publish_lock:
            return self._reload_locked()

    def _reload_locked(self) -> int:
        now = datetime.now(UTC)
        by_uid: dict[str, ItemRecord] = {}
        by_dims: dict[tuple[int, int], list[ItemRecord]] = defaultdict(list)
        by_slots: dict[int, list[ItemRecord]] = defaultdict(list)
        norm_name_to_uids: dict[str, list[str]] = defaultdict(list)
        norm_short_to_uids: dict[str, list[str]] = defaultdict(list)
        conf_short_to_uids: dict[str, list[str]] = defaultdict(list)
        uid_norm_forms: dict[str, tuple[tuple[tuple[str, str], ...], tuple[str, ...]]] = {}

        with self._connect() as conn:
            conn.execute("BEGIN")
            rows = conn.execute("SELECT * FROM items WHERE mode = ?", ("pve",)).fetchall()
            quotes = {}
            for row in conn.execute(
                """SELECT d.*, s.summary FROM pve_market_depth d
                   LEFT JOIN pve_market_supply s ON s.uid = d.uid AND s.as_of = d.as_of"""
            ):
                raw = dict(row)
                supply = _read_supply(raw.pop("summary"), row["as_of"])
                quotes[row["uid"]] = MarketQuote(**raw, supply=supply)
            bands = self._load_bands(conn, now)
            mod_graph_rows = conn.execute(
                "SELECT weapon_uid, legal_mods_json, default_mods_json FROM weapon_legal_mods"
            ).fetchall()
            req_rows = conn.execute(
                """
                SELECT uid, quest_fir_count, quest_total_count,
                       hideout_fir_count, hideout_total_count
                FROM item_requirements WHERE mode = ?
                """,
                ("pve",),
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
            last_offer_count = int(row["last_offer_count"]) if has_meta_cols else -1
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
                trader_price_rub=int(row["trader_price_rub"]),
                trader_name=row["trader_name"],
                base_price=int(row["base_price"]),
                icon_url=row["icon_url"],
                grid_image_url=row["grid_image_url"],
                base_image_url=row["base_image_url"],
                updated_at=row["updated_at"],
                background_color=row["background_color"] if has_meta_cols else "",
                last_offer_count=last_offer_count,
                catalog_offer_count=last_offer_count,
                quest_fir_count=qf_cnt,
                quest_total_count=qt_cnt,
                hideout_fir_count=hf_cnt,
                hideout_total_count=ht_cnt,
            )
            # 不读旧版 items.flea_price / best_price。只有独立的分布缓存可产生市价。
            item = self._price_item(item, quotes.get(item.uid), now, bands.get(item.uid, ()))
            by_uid[item.uid] = item
            by_slots[item.slots].append(item)
            if item.width > 0 and item.height > 0:
                by_dims[(item.width, item.height)].append(item)

            forms = _catalog_names(item.name, item.en_name, item.short_name, item.en_short_name)
            uid_norm_forms[item.uid] = forms
            short_pairs, full_norms = forms
            for norm_name in full_norms:
                norm_name_to_uids[norm_name].append(item.uid)
            for norm_short, cs in short_pairs:
                norm_short_to_uids[norm_short].append(item.uid)
                if len(norm_short) >= 3 and not any("\u4e00" <= ch <= "\u9fff" for ch in norm_short):
                    if item.uid not in conf_short_to_uids[cs]:
                        conf_short_to_uids[cs].append(item.uid)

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

        self._publish(snap)
        return len(by_uid)

    def _publish(self, snap: _DbSnapshot) -> None:
        # 单引用原子切换整个不可变快照，避免跨线程撕裂读。
        self._published = snap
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

    def _price_item(
        self, item: ItemRecord, quote: MarketQuote | None, now: datetime,
        local_bands: tuple[tuple[str, int], ...] = (),
    ) -> ItemRecord:
        band = 0
        item.supply = NO_SUPPLY
        item.local_bands = ()
        # 来源先按时间判定，再处理时效。两者过期后也不能把较新的少单证据换回旧分布。
        catalog_age = age_seconds(item.updated_at, now)
        sparse_catalog = 0 <= item.catalog_offer_count < MIN_OFFERS
        conflict = (
            quote is not None and sparse_catalog and quote.count >= MIN_OFFERS
            and -300 <= catalog_age <= age_seconds(quote.as_of, now) < float("inf")
        )
        if "noFlea" in item.tags:
            item.market_state = "unavailable"
        elif quote and not conflict:
            item.market_checked_at = quote.checked_at
            item.market_as_of = quote.as_of
            item.market_warning = quote.warning
            item.market_state = quote.status(now)
            if item.market_state in ("band", "thin", "empty"):
                item.supply = quote.supply
            item.last_offer_count = quote.count
            if item.market_state == "band":
                band = quote.band
        else:
            item.last_offer_count = item.catalog_offer_count
            item.market_state = "pending"
            item.market_checked_at = quote.checked_at if quote else ""
            item.market_as_of = ""
            item.market_warning = "两份快照不一致，已停用较早的分布" if conflict else ""
            if sparse_catalog:
                item.market_state = "thin" if item.last_offer_count else "empty"
        if item.market_state in ("thin", "empty"):
            item.local_bands = local_bands
            self._price_sparse(item, now)
            return self._age_quote(item, now)
        item.flea_price, item.best_price, item.best_source = compute_best_price(
            band, item.trader_price_rub, last_offer_count=item.last_offer_count,
            base_price=item.base_price, deduct_fee=self.flea_deduct_fee,
            intel_center_level=self.intel_center_level,
            hideout_management_level=self.hideout_management_level,
        )
        item.fee_deducted = bool(
            item.best_source == PriceSource.FLEA and item.flea_price
            and item.best_price < item.flea_price
        )
        if band and not item.flea_price:
            item.market_state = "cost"
        return self._age_quote(item, now)

    def _price_sparse(self, item: ItemRecord, now: datetime) -> None:
        history = self.band_history(item, now)
        amount, source = history.reference, PriceSource.HISTORY
        if not amount and not history.volatile and item.market_as_of:
            amount, source = item.supply.estimate, PriceSource.ESTIMATE
        item.flea_price, item.best_price, item.best_source = compute_best_price(
            0, item.trader_price_rub, last_offer_count=item.last_offer_count,
            base_price=item.base_price, deduct_fee=self.flea_deduct_fee,
            intel_center_level=self.intel_center_level, history_price=amount, history_source=source,
            hideout_management_level=self.hideout_management_level,
        )
        item.fee_deducted = item.best_source == source and item.best_price < amount

    @staticmethod
    def _age_quote(item: ItemRecord, now: datetime) -> ItemRecord:
        """少单和仅有商人价时也标明时效。已发布的记录只能替换，不能原位修改。"""
        if item.market_state == "unavailable":
            return item
        stamp = item.market_as_of or (item.updated_at if item.market_state in ("thin", "empty") else "")
        if not stamp:
            return item
        age = age_seconds(stamp, now)
        mark_old = age >= 3600 and "旧快照" not in item.market_warning
        expire = item.market_state != "expired" and not -300 <= age < MAX_AGE
        if not mark_old and not expire:
            return item
        item = replace(item)
        if mark_old:
            item.market_warning = " · ".join(filter(None, (item.market_warning, "旧快照")))
        if expire:
            item.market_state = "expired"
            item.supply = NO_SUPPLY
            item.local_bands = ()
            item.flea_price, item.best_price, item.best_source = compute_best_price(0, item.trader_price_rub)
            item.fee_deducted = False
        return item

    def refresh_market_age(self) -> int:
        """只重算跨过时限的记录，避免每次定时检查都重建离线识别库。"""
        with self._publish_lock:
            now = datetime.now(UTC)
            updates = {}
            for uid, old in self._published.by_uid.items():
                item = self._age_quote(old, now)
                if item.local_bands:
                    # 离线跨过七天边界时，撤下过期的本机参考，保留已记录的扫描快照。
                    item = replace(item)
                    self._price_sparse(item, now)
                if item is not old and item != old:
                    updates[uid] = item
            return self._publish_market_updates(updates)

    @staticmethod
    def _prune_history(conn: sqlite3.Connection, now: datetime) -> None:
        conn.execute("DELETE FROM pve_band_history WHERE observed < ?", ((now - timedelta(days=30)).isoformat(),))

    @staticmethod
    def _record_history(conn: sqlite3.Connection, item: ItemRecord, quote: MarketQuote) -> None:
        # 与分布在同一事务中写入。旧版缓存缺少置信证明，不追补成可靠历史。
        conn.execute("DELETE FROM pve_market_supply WHERE uid = ?", (item.uid,))
        if item.supply.samples_30d:
            conn.execute("INSERT INTO pve_market_supply VALUES (?, ?, ?)",
                         (item.uid, quote.as_of, json.dumps(asdict(item.supply))))
        observed = datetime.fromisoformat(quote.as_of).astimezone(UTC).isoformat()
        if (quote.history_ok and item.market_state == "band" and item.flea_price > 0
                and "低置信" not in item.market_warning and not item.supply.volatile):
            conn.execute("INSERT INTO pve_band_history VALUES (?, ?, ?)", (item.uid, observed, item.flea_price))

    @staticmethod
    def _load_bands(
        conn: sqlite3.Connection, now: datetime, uid: str | None = None,
    ) -> dict[str, tuple[tuple[str, int], ...]]:
        """启动时批量取少单物品的可靠记录，增量更新时只取当件。"""
        sql = """SELECT uid, observed, band FROM pve_band_history
                 WHERE observed >= ? AND typeof(band) = 'integer' AND band BETWEEN 1 AND 999999999999"""
        params: list[str | int] = [(now - timedelta(days=30)).isoformat()]
        if uid is not None:
            sql += " AND uid = ?"
            params.append(uid)
        else:
            sql += """ AND uid IN (
                SELECT uid FROM pve_market_depth WHERE state IN ('thin', 'empty')
                UNION SELECT uid FROM items WHERE mode='pve' AND last_offer_count >= 0 AND last_offer_count < ?
            )"""
            params.append(MIN_OFFERS)
        groups = defaultdict(list)
        for row in conn.execute(sql + " ORDER BY uid, observed DESC", params):
            groups[row["uid"]].append((row["observed"], row["band"]))
        return {key: tuple(rows) for key, rows in groups.items()}

    @staticmethod
    def band_history(item: ItemRecord, now: datetime | None = None) -> BandHistory:
        """按当前时间筛选本机记录。不能把同一时刻的现价算作历史。"""
        now = now or datetime.now(UTC)
        stamp = item.market_as_of or item.updated_at
        if ("noFlea" in item.tags or item.market_state not in ("thin", "empty")
                or not -300 <= age_seconds(stamp, now) < MAX_AGE):
            return BandHistory()
        end = datetime.fromisoformat(stamp).astimezone(UTC)
        rows = [(t, p) for t, p in item.local_bands if 0 <= age_seconds(t, now) <= 30 * 86400
                and age_seconds(t, end) > 0]
        week = [(t, p) for t, p in rows if age_seconds(t, now) <= 7 * 86400]
        values = [p for _, p in week]
        volatile = item.supply.volatile or (bool(values) and max(values) * 2 > min(values) * 3)
        if len(week) >= 2 and not volatile:
            latest, price = week[0]
            span = age_seconds(week[-1][0], datetime.fromisoformat(latest))
            if span >= 3600:
                return BandHistory(len(week), len(rows), price, latest)
        return BandHistory(len(week), len(rows), volatile=volatile)

    def save_market_quotes(self, quotes: list[MarketQuote]) -> int:
        """持久化验证过的 PvE 分布结果。仅替换改变的物品和索引桶。"""
        with self._publish_lock:
            snap = self._published
            updates: dict[str, ItemRecord] = {}
            now = datetime.now(UTC)
            with self._connect() as conn:
                self._prune_history(conn, now)
                for quote in quotes:
                    old = snap.by_uid.get(quote.uid)
                    if not old or "noFlea" in old.tags:
                        continue
                    # 清理历史时已取得事务写锁。SQLite julianday 会舍入亚毫秒时间戳。
                    age = age_seconds(quote.as_of, now)
                    if not -300 <= age < float("inf"):
                        continue
                    saved = conn.execute("SELECT as_of FROM pve_market_depth WHERE uid = ?", (quote.uid,)).fetchone()
                    if saved and age > age_seconds(saved["as_of"], now):
                        continue
                    conn.execute(
                        "INSERT OR REPLACE INTO pve_market_depth VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (quote.uid, quote.count, quote.band, quote.state, quote.as_of,
                         quote.checked_at, quote.warning),
                    )
                    # 同一时刻的更正先撤回旧金额，避免先读后删导致本轮估值与重启后不一致。
                    observed = datetime.fromisoformat(quote.as_of).astimezone(UTC).isoformat()
                    conn.execute("DELETE FROM pve_band_history WHERE uid = ? AND observed = ?", (old.uid, observed))
                    bands = ()
                    if quote.state in ("thin", "empty") or 0 <= old.catalog_offer_count < MIN_OFFERS:
                        bands = self._load_bands(conn, now, old.uid).get(old.uid, ())
                    item = self._price_item(replace(old), quote, now, bands)
                    self._record_history(conn, item, quote)
                    updates[item.uid] = item
            return self._publish_market_updates(updates)

    def _publish_market_updates(self, updates: dict[str, ItemRecord]) -> int:
        """调用方持有发布锁，旧价签与扫描历史继续引用原始快照。"""
        snap = self._published
        if not updates:
            return 0
        dims, slots = snap.by_dims.copy(), snap.by_slots.copy()
        for key in {(it.width, it.height) for it in updates.values()} & dims.keys():
            dims[key] = [updates.get(it.uid, it) for it in dims[key]]
        for size in {it.slots for it in updates.values()}:
            slots[size] = [updates.get(it.uid, it) for it in slots[size]]

        counts = snap.dim_short_counts
        pricing_token = snap.pricing_token
        for uid, item in updates.items():
            old = snap.by_uid[uid]
            if (item.best_price, item.flea_price) != (old.best_price, old.flea_price):
                pricing_token = object()
            delta = int(item.best_price > 0) - int(old.best_price > 0)
            if not delta:
                continue
            # 有价资格变化时只变更对应简称的正向和旋转计数；分桶成员与名称本身未变。
            if counts is snap.dim_short_counts:
                counts = counts.copy()
            for w, h in {(item.width, item.height), (item.height, item.width)}:
                if (w, h) not in snap.dim_uids_by_key:
                    continue
                for short, _ in snap.uid_norm_forms[uid][0]:
                    key = (w, h, short)
                    counts[key] = counts.get(key, 0) + delta
                    if not counts[key]:
                        del counts[key]
        self._publish(replace(
            snap, by_uid=snap.by_uid | updates, by_dims=dims, by_slots=slots,
            match_short_cache={}, dim_full_score_cache={}, dim_short_counts=counts,
            pricing_token=pricing_token,
        ))
        return len(updates)

    @property
    def recognition_token(self) -> object:
        """仅比较对象身份。更新单品报价时保留词表，重建识别索引时才更换。"""
        return self._snap.dim_short_counts

    @property
    def pricing_token(self) -> object:
        """价格会影响候选间的消歧，仅更新时间或供应说明不影响此判断。"""
        return self._snap.pricing_token

    @property
    def item_count(self) -> int:
        return len(self._snap.by_uid)

    def get_meta(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def last_synced_at(self) -> str | None:
        return self.get_meta("last_synced_at:pve")

    def has_bilingual_names(self) -> bool:
        """检查当前已加载物价库是否包含英文双语简称（用于旧库升级后自动穿透 304 自愈）。"""
        return any(bool(it.en_short_name) for it in self._snap.by_uid.values())

    def has_weapon_mod_graph(self) -> bool:
        """检查本地库是否已落盘武器递归配件兼容图谱（用于旧库升级后自动穿透 304 补全）。"""
        return bool(self._snap.weapon_legal_mods)

    def has_unpacked_ammo_boxes(self) -> bool:
        """检查本地库是否已完成禁售弹药包 containsItems 拆包估价（旧库升级自动穿透 304 补全）。"""
        return self.get_meta("ammo_box_unpacked_v1:pve") == "1"

    def has_item_requirements(self) -> bool:
        """检查本地库是否已落盘任务/藏身处物品需求表（旧库升级自动补全，免重拉全量物价）。"""
        return self.get_meta("item_requirements_v1:pve") == "1"

    def configure_pricing(
        self,
        *,
        flea_deduct_fee: bool | None = None,
        intel_center_level: int | None = None,
        hideout_management_level: int | None = None,
    ) -> bool:
        """在线更新比价/手续费配置，若发生变化则原子重载内存索引立刻生效。"""
        with self._publish_lock:
            fee = self.flea_deduct_fee if flea_deduct_fee is None else bool(flea_deduct_fee)
            level = self.intel_center_level if intel_center_level is None else int(intel_center_level)
            management = self.hideout_management_level if hideout_management_level is None else max(
                0, min(50, int(hideout_management_level)),
            )
            if (fee, level, management) == (self.flea_deduct_fee, self.intel_center_level, self.hideout_management_level):
                return False
            previous = self.flea_deduct_fee, self.intel_center_level, self.hideout_management_level
            self.flea_deduct_fee, self.intel_center_level, self.hideout_management_level = fee, level, management
            try:
                self._reload_locked()
            except Exception:
                self.flea_deduct_fee, self.intel_center_level, self.hideout_management_level = previous
                raise
            return True

    def legal_mods_for_weapon(self, weapon_uid: str) -> frozenset[str]:
        """返回指定武器（或武器预设）的递归合法配件 UID 集合；缺失时返回空集。"""
        return self._snap.weapon_legal_mods.get(weapon_uid, frozenset())

    def default_preset_mods_for_weapon(self, weapon_uid: str) -> frozenset[str]:
        """返回指定武器的原厂默认预设配件 UID 集合（用于同简称视觉孪生配件决胜先验）。"""
        return self._snap.weapon_default_mods.get(weapon_uid, frozenset())

    def last_etag(self) -> str | None:
        val = self.get_meta("etag:pve")
        return val if val else None

    def is_cache_fresh(self, min_interval_minutes: int) -> bool:
        """判断本地物价库是否仍在保鲜期内，避免频繁启动重复请求远端。"""
        if self.item_count == 0:
            return False
        ts_str = self.last_synced_at()
        if not ts_str:
            return False
        try:
            synced_dt = datetime.fromisoformat(ts_str)
            if synced_dt.tzinfo is None:
                synced_dt = synced_dt.replace(tzinfo=UTC)
            age_min = (datetime.now(UTC) - synced_dt).total_seconds() / 60.0
            return 0 <= age_min < max(0, min_interval_minutes)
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

    def default_weapon_preset(self, weapon: ItemRecord) -> ItemRecord | None:
        """按目录全名精确关联默认整枪。简称可能跨口径重名，模糊匹配也可能串型号。"""
        if "gun" not in weapon.tags:
            return None
        snap = self._snap
        for name, suffix in ((weapon.name, "默认"), (weapon.en_name, "Default")):
            if not name:
                continue
            key = normalize_text(f"{name} {suffix}")
            presets = [
                snap.by_uid[uid]
                for uid in snap.norm_name_to_uids.get(key, ())
                if "preset" in snap.by_uid[uid].tags
            ]
            if len(presets) == 1:
                return presets[0]
        return None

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
