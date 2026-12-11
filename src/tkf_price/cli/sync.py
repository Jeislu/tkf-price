"""命令行工具 `tkf-sync`：同步 tarkov.dev 中文物价库并构建本地视觉索引。"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from tkf_price import __version__
from tkf_price.config import load_config
from tkf_price.data.deep_embedder import DeepIndexBuilder
from tkf_price.data.icon_index import IconIndexBuilder
from tkf_price.data.model_registry import (
    ensure_dinov2_model,
    ensure_rapidocr_models,
    ensure_rtmdet_grid_model,
)
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import TarkovApiClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="同步逃离塔科夫中文物价库与物品视觉索引")
    p.add_argument("--config", type=str, default=None, help="自定义 config.yaml 路径")
    p.add_argument(
        "--mode",
        choices=["pve", "pvp", "both"],
        default="pve",
        help="同步的游戏模式（本期默认 pve）",
    )
    p.add_argument(
        "--prices-only",
        action="store_true",
        help="仅刷新价格，不下载图标与重建视觉索引（支持 ETag 304 零流量跳过）",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="忽略本地保鲜期与 ETag 缓存，强制拉取远端最新物价",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="仅构建前 N 个物品的图标索引（开发/快速测试用，0 表示全量）",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=0,
        help="图标并发下载数（默认使用配置中的温和并发 12）",
    )
    p.add_argument(
        "--no-deep",
        action="store_true",
        help="跳过 DINOv2-Small 深度视觉模型下载与向量索引构建（仅用轻量手工特征）",
    )
    p.add_argument("--version", action="version", version=f"tkf-sync {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    data_dir = cfg.data.resolved_data_dir()
    db_path = data_dir / "tarkov_prices.db"
    icons_dir = data_dir / "icons"
    index_path = data_dir / "icon_index.npz"

    api = TarkovApiClient(cfg.data)
    modes = ["pve", "pvp"] if args.mode == "both" else [args.mode]
    db = PriceDatabase(
        db_path=db_path,
        mode=modes[0],
        flea_price_strategy=cfg.data.flea_price_strategy,
        flea_deduct_fee=cfg.data.flea_deduct_fee,
        intel_center_level=cfg.data.intel_center_level,
    )

    for mode in modes:
        db.reload(mode)
        needs_meta_backfill = db.item_count > 0 and (
            (not db.has_bilingual_names())
            or (not db.has_weapon_mod_graph())
            or (not db.has_unpacked_ammo_boxes(mode))
            or (not db.has_item_requirements(mode))
        )
        if (
            not args.force
            and not needs_meta_backfill
            and db.is_cache_fresh(cfg.data.min_refresh_interval_minutes, mode=mode)
        ):
            logger.info(
                "本地 %s 物价库仍在 %d 分钟保鲜期内，跳过远端请求（可加 --force 强制刷新）",
                mode.upper(),
                cfg.data.min_refresh_interval_minutes,
            )
            continue

        etag = None if (args.force or needs_meta_backfill) else db.last_etag(mode)
        logger.info("正在同步 %s 模式简体中文物价...", mode.upper())
        payload = api.fetch_items(mode=mode, lang=cfg.game.lang, if_none_match=etag)
        count = db.save_sync_payload(payload, mode=mode)
        if payload.not_modified:
            logger.info("%s 物价无变化 (304)，本地保留 %d 条记录", mode.upper(), count)
        else:
            logger.info(
                "已保存 %s 物价共 %d 条（接口=%s）",
                mode.upper(),
                count,
                payload.source_endpoint,
            )

    if args.prices_only:
        return 0

    db.reload(modes[0])
    items = db.all_items()
    if args.limit > 0:
        # 测试模式优先选取高价值代表性物品
        items = sorted(items, key=lambda x: x.best_price, reverse=True)[: args.limit]
        logger.info("测试模式：仅下载与构建价值最高的 %d 件物品视觉索引", len(items))

    concurrency = args.concurrency if args.concurrency > 0 else cfg.data.icon_download_concurrency
    builder = IconIndexBuilder(
        icons_dir=icons_dir,
        index_path=index_path,
        concurrency=concurrency,
        timeout_sec=cfg.data.request_timeout_sec,
    )

    def on_progress(done: int, total: int) -> None:
        logger.info("图标下载进度: %d / %d (%.1f%%)", done, total, done * 100.0 / max(1, total))

    ok, fail = asyncio.run(builder.download_missing_icons(items, progress_cb=on_progress))
    logger.info("图标准备完成：可用 %d，缺失 %d", ok, fail)

    idx, dims_map = builder.build_index(items)
    db.update_dimensions(dims_map)
    db.reload(modes[0])

    models_dir = data_dir / "models"
    model_timeout = max(60.0, float(cfg.data.request_timeout_sec) * 4)
    ensure_rtmdet_grid_model(models_dir, timeout_sec=model_timeout)
    ensure_rapidocr_models(models_dir, timeout_sec=model_timeout)

    if not args.no_deep:
        model_path = ensure_dinov2_model(models_dir, timeout_sec=model_timeout)
        if model_path is not None:
            deep_builder = DeepIndexBuilder(
                icons_dir=icons_dir,
                index_path=data_dir / "deep_index.npz",
                model_path=model_path,
            )
            deep_builder.build_index(db.all_items() if args.limit <= 0 else items, dims_map=dims_map)

    logger.info(
        "全部完成！已索引 %d 件物品（%d 个占格分桶），精确宽高已回填至 %s",
        idx.total_indexed,
        len(idx.buckets),
        db_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
