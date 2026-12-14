"""本地启动条件。只读检查不能隐式创建数据库，也不触发下载。"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from tkf_price.data.icon_index import IconIndex
from tkf_price.data.model_registry import (
    RAPIDOCR_DET_V4_SPEC,
    RAPIDOCR_REC_V6_SMALL_SPEC,
    RTMDET_4CLS_SPEC,
    verify_model_file,
)


def cache_status(data_dir: Path) -> tuple[int, int]:
    path = data_dir / "tarkov_prices.db"
    if not path.is_file():
        return 0, 0
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            rows = conn.execute(
                "SELECT uid FROM items WHERE mode='pve' AND trim(name)<>'' AND trim(uid)<>''"
            )
            uids = {row[0] for row in rows}
    except sqlite3.Error:
        return 0, 0
    if not uids:
        return 0, 0
    index = IconIndex.load(data_dir / "icon_index.npz")
    indexed = {uid for b in index.buckets.values() for uid in b.uids if uid in uids}
    return len(uids), len(indexed)


def missing_models(data_dir: Path) -> list[str]:
    return [
        spec.key for spec in (RTMDET_4CLS_SPEC, RAPIDOCR_DET_V4_SPEC, RAPIDOCR_REC_V6_SMALL_SPEC)
        if not verify_model_file(data_dir / "models" / spec.filename, spec)
    ]

