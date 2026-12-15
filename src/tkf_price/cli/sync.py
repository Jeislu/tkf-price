"""命令行工具 `tkf-sync`：同步 tarkov.dev 中文物价库并构建本地视觉索引。"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import sys
import time

from tkf_price import __version__, _source_import_guard

with _source_import_guard():
    import httpx

    from tkf_price.config import load_config
    from tkf_price.data.deep_embedder import DeepIndexBuilder
    from tkf_price.data.icon_index import IconIndexBuilder
    from tkf_price.data.market_depth import (
        ITEM_ID,
        MIN_OFFERS,
        REFRESH_AFTER,
        age_seconds,
        fetch_depth,
    )
    from tkf_price.data.model_registry import (
        ensure_dinov2_model,
        ensure_rapidocr_models,
        ensure_rtmdet_grid_model,
    )
    from tkf_price.data.price_db import PriceDatabase
    from tkf_price.data.pricing import matches_wishlist
    from tkf_price.data.readiness import cache_status, missing_models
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
        choices=["pve"],
        default="pve",
        help=argparse.SUPPRESS,
    )
    p.add_argument("--check-cache", action="store_true", help="仅检查本地 PvE 库和图标，不联网")
    p.add_argument("--market-limit", type=int, default=8, help="预取挂单分布的物品数，0 关闭，最多 64")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--models-only", action="store_true", help="仅校验和修复识别模型")
    group.add_argument("--icons-only", action="store_true", help="从本地物品库修复图标索引")
    group.add_argument(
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
    # 打包后的 Windows 进程重定向到管道时可能使用系统代码页，无法输出中文帮助及诊断。
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and not stream.isatty() and stream.encoding.lower() != "utf-8":
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    data_dir = cfg.data.resolved_data_dir()
    db_path = data_dir / "tarkov_prices.db"
    icons_dir = data_dir / "icons"
    index_path = data_dir / "icon_index.npz"

    if args.check_cache:
        items, icons = cache_status(data_dir)
        logger.info("本地 PvE 库 %d 件 · 有效图标 %d 件", items, icons)
        if not items:
            logger.warning("物品库缺失或不可读，请重新同步")
            return 3
        if not icons:
            logger.warning("暂无可用图标，仍可在助手中查文字")
            return 2
        return 0
    if args.models_only:
        models = data_dir / "models"
        ensure_rtmdet_grid_model(models, timeout_sec=90)
        ensure_rapidocr_models(models, timeout_sec=90)
        return 1 if missing_models(data_dir) else 0

    api = TarkovApiClient(cfg.data)
    db = PriceDatabase(
        db_path=db_path,
        flea_deduct_fee=cfg.data.flea_deduct_fee,
        intel_center_level=cfg.data.intel_center_level,
        hideout_management_level=cfg.data.hideout_management_level,
    )

    needs_meta_backfill = db.item_count > 0 and (
        (not db.has_bilingual_names())
        or (not db.has_weapon_mod_graph())
        or (not db.has_unpacked_ammo_boxes())
        or (not db.has_item_requirements())
    )
    if args.icons_only:
        if not db.item_count:
            logger.error("请先同步 PvE 基础物品库")
            return 1
    elif (
        not args.force
        and not needs_meta_backfill
        and db.is_cache_fresh(cfg.data.min_refresh_interval_minutes)
    ):
        logger.info(
            "本地 PvE 物价库仍在 %d 分钟保鲜期内，跳过远端请求（可加 --force 强制刷新）",
            cfg.data.min_refresh_interval_minutes,
        )
    else:
        etag = None if (args.force or needs_meta_backfill) else db.last_etag()
        logger.info("正在同步 PvE 简体中文物价...")
        payload = api.fetch_items(lang=cfg.game.lang, if_none_match=etag)
        count = db.save_sync_payload(payload)
        if payload.not_modified:
            logger.info("PvE 物价无变化 (304)，本地保留 %d 条记录", count)
        else:
            logger.info(
                "已保存 PvE 物价共 %d 条（接口=%s）",
                count,
                payload.source_endpoint,
            )

    if not args.icons_only and cfg.data.market_depth_enabled and args.market_limit > 0:
        choices = [
            it for it in db.all_items()
            if ITEM_ID.fullmatch(it.uid) and "noFlea" not in it.tags
            and it.last_offer_count >= MIN_OFFERS
            and (args.force or not 0 <= age_seconds(it.market_checked_at) < REFRESH_AFTER)
        ]
        choices.sort(key=lambda it: (
            it.uid in cfg.display.goals or matches_wishlist(it, cfg.display.wishlist_items),
            it.trader_price_rub,
        ), reverse=True)
        quotes = []
        if choices:
            try:
                with httpx.Client(timeout=8) as client:
                    for it in choices[:min(args.market_limit, 64)]:
                        if quotes:
                            time.sleep(0.75)
                        quotes.append(fetch_depth(client, it.uid))
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("挂单预取暂不可用，已保留有效缓存 (%s)", type(exc).__name__)
            db.save_market_quotes(quotes)
            logger.info("预取 %d 项挂单分布，其他物品将在查阅时更新", len(quotes))

    if args.prices_only:
        return 0

    db.reload()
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
    db.reload()
    if not idx.total_indexed:
        logger.warning("索引仍为空，可以先查文字")
        return 2
    partial_icons = fail > 0 or len(dims_map) < len(items)
    if partial_icons:
        logger.warning("图标部分完成，可用索引 %d 项，其余可稍后重试", idx.total_indexed)
    if args.icons_only:
        return 4 if partial_icons else 0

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

        else:
            logger.warning("可选的深度视觉模型暂不可用，保留已有索引")

    missing = missing_models(data_dir)
    if missing:
        logger.warning("核心识别模型缺失或校验未通过 (%s)，可在检查与维护中修复", "、".join(missing))
    if partial_icons or missing:
        return 4
    logger.info(
        "基础同步完成，已索引 %d 件物品（%d 个占格分桶），精确宽高已回填至 %s",
        idx.total_indexed,
        len(idx.buckets),
        db_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
