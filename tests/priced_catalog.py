"""为识别测试预置合成的独立商人报价与足量挂单，不改变被测估价逻辑。"""

from dataclasses import replace
from datetime import UTC, datetime

from tkf_price.data.market_depth import MarketQuote
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import PriceSource


def save_priced_catalog(db: PriceDatabase, payload: SyncPayload) -> None:
    now = datetime.now(UTC).isoformat()
    catalog, quotes = [], []
    for item in payload.items:
        trader = item.trader_price_rub
        if item.best_source == PriceSource.TRADER:
            trader = item.best_price
        if item.best_source == PriceSource.FLEA and item.best_price > 0:
            quotes.append(MarketQuote(item.uid, 40, item.best_price, "band", now, now))
        catalog.append(replace(
            item, trader_price_rub=trader, flea_price=0, best_price=0, best_source=PriceSource.NONE,
        ))
    db.save_sync_payload(replace(payload, items=catalog))
    db.save_market_quotes(quotes)
