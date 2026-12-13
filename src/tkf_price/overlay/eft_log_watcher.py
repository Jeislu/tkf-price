"""塔科夫官方纯文本日志监听器（100% 合规，零读内存/零注入/零碰 %TEMP%）：实现「进局自动切图」。

原理（与 TarkovMonitor / TarkovPilot 完全一致）：
- 仅只读监听《逃离塔科夫》游戏安装目录下官方生成的纯文本日志 `Logs\\log_*\\application_*.log`；
- 解析游戏加载战局时写入的场景/地图标识（如 `bigmap` → 海关、`Sandbox` → 中心区、`TarkovStreets` → 塔科夫街区），
  自动通知 `F4` 战术地图切换到本局地图，并检测新战局开始以自动清空上一局残留足迹。
"""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from tkf_price.overlay.tactical_maps import TacticalMapSpec, get_tactical_map_by_log_name

logger = logging.getLogger(__name__)

# 匹配塔科夫官方 application_*.log 中的进图/场景加载行（兼容 PvP 与本地 PvE 战局格式）
_LOG_LOCATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Location:\s*([A-Za-z0-9_]+)", re.IGNORECASE),
    re.compile(r"scene\s+preset\s+path:\s*maps/([A-Za-z0-9_]+)_preset", re.IGNORECASE),
    re.compile(r"application\|(?:GamePrepared|LocationLoaded).*?\b(bigmap|Sandbox(?:_high)?|RezervBase|Woods|Shoreline|Interchange|Lighthouse|TarkovStreets|laboratory|factory4_(?:day|night))\b", re.IGNORECASE),
    re.compile(r"TRACE-NetworkGameCreate.*?\b(bigmap|Sandbox(?:_high)?|RezervBase|Woods|Shoreline|Interchange|Lighthouse|TarkovStreets|laboratory|factory4_(?:day|night))\b", re.IGNORECASE),
)

_COMMON_EFT_LOG_DIRS: tuple[str, ...] = (
    r"C:\Battlestate Games\EFT\Logs",
    r"C:\Battlestate Games\Escape from Tarkov\Logs",
    r"D:\Battlestate Games\EFT\Logs",
    r"D:\Battlestate Games\Escape from Tarkov\Logs",
    r"E:\Battlestate Games\EFT\Logs",
    r"F:\Battlestate Games\EFT\Logs",
    r"C:\Program Files (x86)\Steam\steamapps\common\Escape from Tarkov\build\logs",
)


@dataclass(frozen=True, slots=True)
class RaidMapEvent:
    """从官方纯文本日志解析出的进图切换事件。"""

    spec: TacticalMapSpec
    raw_token: str
    log_file: str


def _detect_eft_install_dir_from_registry() -> Path | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg

        subkeys = (
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\EscapeFromTarkov"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\EscapeFromTarkov"),
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\EscapeFromTarkov"),
        )
        for root, sub in subkeys:
            try:
                with winreg.OpenKey(root, sub) as key:
                    val, _ = winreg.QueryValueEx(key, "InstallLocation")
                    if val:
                        p = Path(str(val).strip().strip('"'))
                        if p.is_dir():
                            return p
            except OSError:
                continue
    except Exception:
        pass
    return None


def discover_eft_logs_dir(custom_dir: str = "") -> Path | None:
    """自动探测《逃离塔科夫》官方 Logs 目录（支持自定义路径、Windows 注册表安装路径及常见盘符）。"""
    raw = (custom_dir or "").strip()
    if raw:
        p = Path(raw).expanduser()
        return p if p.is_dir() else None

    inst = _detect_eft_install_dir_from_registry()
    if inst is not None:
        for cand in (inst / "Logs", inst / "build" / "logs", inst / "logs"):
            if cand.is_dir():
                return cand

    for cand_s in _COMMON_EFT_LOG_DIRS:
        p = Path(cand_s)
        if p.is_dir():
            return p
    return None


def parse_map_from_log_line(line: str) -> tuple[TacticalMapSpec, str] | None:
    """从单行 EFT application 日志中提取地图标识；非进图日志返回 None。"""
    if not line or len(line) < 12:
        return None
    for pat in _LOG_LOCATION_PATTERNS:
        m = pat.search(line)
        if m:
            tok = m.group(1).strip()
            spec = get_tactical_map_by_log_name(tok)
            if spec is not None:
                return spec, tok
    return None


def _find_latest_application_log(logs_root: Path) -> Path | None:
    """在 Logs/ 根目录及其最新时间戳子目录中定位最近写入的 application_*.log。"""
    if not logs_root.is_dir():
        return None
    best_path: Path | None = None
    best_mtime = -1.0
    try:
        # 先检查子目录（按 mtime 降序仅查最近 4 个会话目录，毫秒级开销）
        subdirs: list[tuple[float, Path]] = []
        for entry in os.scandir(logs_root):
            try:
                if entry.is_dir():
                    subdirs.append((entry.stat().st_mtime, Path(entry.path)))
                elif entry.is_file() and "application" in entry.name.lower() and entry.name.lower().endswith(".log"):
                    mt = entry.stat().st_mtime
                    if mt > best_mtime:
                        best_mtime = mt
                        best_path = Path(entry.path)
            except OSError:
                continue
        subdirs.sort(key=lambda r: r[0], reverse=True)
        for _mt, sd in subdirs[:4]:
            try:
                for sub_e in os.scandir(sd):
                    if sub_e.is_file() and "application" in sub_e.name.lower() and sub_e.name.lower().endswith(".log"):
                        mt = sub_e.stat().st_mtime
                        if mt > best_mtime:
                            best_mtime = mt
                            best_path = Path(sub_e.path)
            except OSError:
                continue
    except OSError:
        return None
    return best_path


class EftLogMapWatcher:
    """增量只读跟踪官方 application_*.log，进局时触发一次 RaidMapEvent。"""

    def __init__(self, custom_logs_dir: str = "") -> None:
        self._custom_logs_dir = custom_logs_dir
        self._logs_root: Path | None = None
        self._current_file: Path | None = None
        self._byte_offset: int = 0
        self._last_emitted_key: str = ""
        self._primed: bool = False

    def set_custom_logs_dir(self, custom_logs_dir: str) -> None:
        if custom_logs_dir != self._custom_logs_dir:
            self._custom_logs_dir = custom_logs_dir
            self._logs_root = None
            self._current_file = None
            self._byte_offset = 0
            self._primed = False

    def _ensure_logs_root(self) -> Path | None:
        if self._logs_root is not None and self._logs_root.is_dir():
            return self._logs_root
        self._logs_root = discover_eft_logs_dir(self._custom_logs_dir)
        return self._logs_root

    def prime(self) -> RaidMapEvent | None:
        """初始化读取当前最新日志尾部（最多最后 64KB），获取当前已在局内的地图，但不重复刷历史旧局。"""
        self._primed = True
        root = self._ensure_logs_root()
        if root is None:
            return None
        latest = _find_latest_application_log(root)
        if latest is None:
            return None
        self._current_file = latest
        try:
            size = latest.stat().st_size
            read_from = max(0, size - 65536)
            with latest.open("rb") as f:
                f.seek(read_from)
                chunk = f.read()
                self._byte_offset = f.tell()
            text = chunk.decode("utf-8", errors="ignore")
            last_hit: RaidMapEvent | None = None
            for line in text.splitlines():
                res = parse_map_from_log_line(line)
                if res is not None:
                    last_hit = RaidMapEvent(spec=res[0], raw_token=res[1], log_file=latest.name)
            if last_hit is not None:
                self._last_emitted_key = last_hit.spec.key
            return last_hit
        except OSError:
            return None

    def poll(self) -> RaidMapEvent | None:
        """增量读取最新追加日志行；若检测到进入新地图/新战局则返回 RaidMapEvent。"""
        if not self._primed:
            return self.prime()
        root = self._ensure_logs_root()
        if root is None:
            return None
        latest = _find_latest_application_log(root)
        if latest is None:
            return None

        if self._current_file != latest:
            self._current_file = latest
            self._byte_offset = 0

        try:
            size = latest.stat().st_size
            if size < self._byte_offset:
                self._byte_offset = 0
            if size == self._byte_offset:
                return None
            with latest.open("rb") as f:
                f.seek(self._byte_offset)
                chunk = f.read(262144)  # 单次最多读 256KB 防极端大文件卡顿
                self._byte_offset = f.tell()
        except OSError:
            return None

        text = chunk.decode("utf-8", errors="ignore")
        latest_event: RaidMapEvent | None = None
        for line in text.splitlines():
            res = parse_map_from_log_line(line)
            if res is not None:
                latest_event = RaidMapEvent(spec=res[0], raw_token=res[1], log_file=latest.name)
        if latest_event is not None:
            self._last_emitted_key = latest_event.spec.key
        return latest_event
