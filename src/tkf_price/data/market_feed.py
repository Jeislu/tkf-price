"""单路限速的 PvE 公开挂单刷新。只发送数据库中物品 ID 和模式。"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable

import httpx

from tkf_price.data.market_depth import ITEM_ID, REFRESH_AFTER, age_seconds, fetch_depth
from tkf_price.data.price_db import PriceDatabase

logger = logging.getLogger(__name__)


class MarketFeed:
    """在后台按需查价，优先明确选中的物品。禁止在视觉线程或 Qt 主线程请求网络。"""

    def __init__(
        self, db: PriceDatabase, on_result: Callable[[str, str], None], *, enabled: bool
    ) -> None:
        self.db = db
        self._on_result = on_result
        self._enabled = enabled
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._queue: OrderedDict[str, None] = OrderedDict()
        self._retry: dict[str, float] = {}
        self._active = ""
        self._backoff = 0.0
        self._running = False

    def configure(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = enabled
            if not enabled:
                self._queue.clear()

    def stop(self) -> None:
        self._stop.set()
        self.configure(False)

    def request(self, uids: Iterable[str], *, priority: bool = False) -> None:
        with self._lock:
            if not self._enabled or self._stop.is_set():
                return
            now = time.monotonic()
            for uid in uids:
                if uid == self._active or not ITEM_ID.fullmatch(uid) or now < self._retry.get(uid, 0):
                    continue
                item = self.db.get(uid)
                if not item or "noFlea" in item.tags:
                    continue
                if 0 <= age_seconds(item.market_checked_at) < REFRESH_AFTER:
                    continue
                if uid not in self._queue and len(self._queue) >= 128:
                    if not priority:
                        break
                    self._queue.popitem()
                self._queue[uid] = None
                if priority:
                    self._queue.move_to_end(uid, last=False)
            if self._queue and not self._running:
                self._running = True
                threading.Thread(target=self._run, name="pve-market", daemon=True).start()

    def _run(self) -> None:
        try:
            with httpx.Client(timeout=8, follow_redirects=False) as client:
                while not self._stop.is_set():
                    wait = max(0.0, self._backoff - time.monotonic())
                    if self._stop.wait(wait):
                        return
                    with self._lock:
                        if not self._enabled or not self._queue:
                            return
                        uid, _ = self._queue.popitem(last=False)
                        self._active = uid
                    note = ""
                    try:
                        quote = fetch_depth(client, uid)
                        if self._enabled and not self._stop.is_set():
                            if not self.db.save_market_quotes([quote]):
                                # 服务端倒退不更新已采纳报价的时间，也不能反复请求旧快照。
                                note = "来源未更新，保留缓存"
                                with self._lock:
                                    self._retry[uid] = time.monotonic() + REFRESH_AFTER
                    except Exception as exc:
                        # 404、坏数据仅隔离单品。限流或网络异常暂停整个队列。
                        retry = 120
                        note = "挂单暂不可用"
                        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                            header = exc.response.headers.get("Retry-After", "")
                            retry = max(60, int(header)) if header.isascii() and header.isdigit() and len(header) < 9 else 120
                            note = "挂单查询限流"
                            self._backoff = time.monotonic() + retry
                        elif isinstance(exc, httpx.RequestError) or (
                            isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500
                        ):
                            note = "离线缓存"
                            self._backoff = time.monotonic() + 30
                        with self._lock:
                            self._retry[uid] = time.monotonic() + retry
                        logger.warning("PvE 挂单更新失败，保留有效缓存 (%s)", type(exc).__name__)
                    if self._enabled and not self._stop.is_set():
                        self._on_result(uid, note)
                    with self._lock:
                        self._active = ""
                    self._backoff = max(self._backoff, time.monotonic() + 0.75)
        except Exception as exc:
            logger.warning("挂单客户端不可用 (%s)", type(exc).__name__)
            with self._lock:
                self._queue.clear()
        finally:
            with self._lock:
                self._active = ""
                self._running = False
                again = bool(self._queue)
            if again:
                self.request(())

