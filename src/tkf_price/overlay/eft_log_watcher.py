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
from datetime import datetime
from pathlib import Path
from time import monotonic

from tkf_price.overlay.tactical_maps import TacticalMapSpec, get_tactical_map_by_log_name

logger = logging.getLogger(__name__)

# 匹配塔科夫官方 application_*.log 中的进图/场景加载行（兼容 PvE 的不同战局日志格式）
_LOG_LOCATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bLocation[\"']?\s*:\s*[\"']?([A-Za-z0-9_]+)", re.IGNORECASE),
    re.compile(r"scene\s+preset\s+path:\s*maps/([A-Za-z0-9_]+)_preset", re.IGNORECASE),
    re.compile(r"application\|(?:GamePrepared|LocationLoaded).*?\b(bigmap|Sandbox(?:_high)?|RezervBase|Woods|Shoreline|Interchange|Lighthouse|TarkovStreets|laboratory|factory4_(?:day|night))\b", re.IGNORECASE),
    re.compile(r"TRACE-NetworkGameCreate.*?\b(bigmap|Sandbox(?:_high)?|RezervBase|Woods|Shoreline|Interchange|Lighthouse|TarkovStreets|laboratory|factory4_(?:day|night))\b", re.IGNORECASE),
)

_RAID_ID_PATTERN = re.compile(
    r"\braid[_ -]?id[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9_-]+)", re.IGNORECASE
)
_SHORT_ID_PATTERN = re.compile(r"\bshortId:\s*([A-Za-z0-9_-]+)", re.IGNORECASE)
_GAME_STARTED_PATTERN = re.compile(r"(?:^|\|)application\|GameStarted(?=$|[\s:|.])", re.IGNORECASE)
_RAID_END_PATTERNS = (
    re.compile(r"(?:^|\|)\s*(?:GameStopped|GameEnded|OnGameSessionEnd)(?:\(\))?(?=$|[\s:|.])", re.IGNORECASE),
    re.compile(r"(?:^|\|)\s*TRACE-NetworkGameStop\b", re.IGNORECASE),
    re.compile(r"(?:^|\|)\s*(?:Local)?GameWorld\s*[.:|]?\s*(?:\[[^\]\r\n]{0,80}\]\s*)?Dispose(?:d)?(?:\(\))?(?=$|[\s:|.])", re.IGNORECASE),
    re.compile(r"(?:^|\|)application\|Network game matching (?:aborted|cancelled)\b", re.IGNORECASE),
    re.compile(r"(?:^|\|)\s*(?:Select(?:ed)?Profile|PrepareSelectedProfileLocally)\s+ProfileId\s*:", re.IGNORECASE),
)
_AUX_LOG_PATTERN = re.compile(r"(?:^|[ _-])(output|notifications)(?:[_-].*)?\.log$", re.IGNORECASE)
_AUX_END_MARKERS = {
    "output": b"EFT.NetworkGame`1:GameStopping()",
    "notifications": b"Got notification | UserMatchOver",
}
_LOG_TIMESTAMP_PATTERN = re.compile(
    r"(?<!\d)(\d{4})[.-](\d{2})[.-](\d{2})[_ T](\d{2})[-:.](\d{2})[-:.](\d{2})(?!\d)"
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


def _application_log_order(path: Path) -> tuple[int, int, int, int, str]:
    """优先按日志会话时间与轮转编号排序，避免旧日志被触碰后抢回当前战局。"""
    stat = path.stat()
    session_match = _LOG_TIMESTAMP_PATTERN.search(path.parent.name)
    file_match = _LOG_TIMESTAMP_PATTERN.search(path.name)
    fallback = int(datetime.fromtimestamp(stat.st_mtime).strftime("%Y%m%d%H%M%S"))
    session_time = int("".join(session_match.groups())) if session_match else fallback
    file_time = int("".join(file_match.groups())) if file_match else session_time
    if session_match is None and file_match is not None:
        session_time = file_time
    rotation = re.search(r"application[_-](\d+)", path.name, re.IGNORECASE)
    return session_time, file_time, int(rotation.group(1)) if rotation else 0, stat.st_mtime_ns, str(path)


def _is_application_log(entry: os.DirEntry[str]) -> bool:
    name = entry.name.lower()
    return "application" in name and name.endswith(".log") and entry.is_file()


def _find_latest_application_log(logs_root: Path) -> Path | None:
    """兼容根目录与一层会话目录中的 application.log / application_*.log。"""
    if not logs_root.is_dir():
        return None
    best_path: Path | None = None
    best_order: tuple[int, int, int, int, str] | None = None
    try:
        subdirs: list[tuple[int, Path]] = []
        for entry in os.scandir(logs_root):
            try:
                if entry.is_dir():
                    stamp = _LOG_TIMESTAMP_PATTERN.search(entry.name)
                    order = int("".join(stamp.groups())) if stamp else int(datetime.fromtimestamp(entry.stat().st_mtime).strftime("%Y%m%d%H%M%S"))
                    subdirs.append((order, Path(entry.path)))
                elif _is_application_log(entry):
                    path = Path(entry.path)
                    order = _application_log_order(path)
                    if best_order is None or order > best_order:
                        best_order, best_path = order, path
            except OSError:
                continue
        for session_time, sd in sorted(subdirs, reverse=True):
            if best_order is not None and session_time < best_order[0]:
                break
            try:
                for sub_e in os.scandir(sd):
                    if _is_application_log(sub_e):
                        path = Path(sub_e.path)
                        order = _application_log_order(path)
                        if best_order is None or order > best_order:
                            best_order, best_path = order, path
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
        self._file_identity: tuple[int, int] | None = None
        self._file_order: tuple[int, int, int] | None = None
        self._byte_offset: int = 0
        self._line_buffer = b""
        self._historical_fragment = False
        self._observed_map = False
        self._primed: bool = False
        self._in_raid = False
        self._live_raid = False
        self._caught_up = True
        self._raid_serial = 0
        self._raid_id = ""
        self._raid_map_key = ""
        self._last_map: TacticalMapSpec | None = None
        self._pending_event: RaidMapEvent | None = None
        self._directory_signature: tuple[int, frozenset[str]] | None = None
        self._next_discovery = 0.0
        self._aux_directory: Path | None = None
        self._aux_tails: dict[Path, tuple[tuple[int, int], int, bytes]] = {}
        self._ignore_live_until = 0
        self._historical_rotation_end = 0
        self._last_event_timestamp: int | None = None

    @property
    def primed(self) -> bool:
        return self._primed

    @property
    def in_raid(self) -> bool:
        """最后解析到的战局状态，可来自历史日志；自动操作必须使用 live_raid。"""
        return self._in_raid

    @property
    def live_raid(self) -> bool:
        """有地图且亲眼见到新增 GameStarted，并追至所有相关日志末尾才允许自动操作。"""
        return self._in_raid and self._live_raid and self._caught_up

    @property
    def raid_serial(self) -> int:
        return self._raid_serial

    @property
    def last_map(self) -> TacticalMapSpec | None:
        return self._last_map

    def _end_raid(self) -> None:
        self._in_raid = False
        self._live_raid = False
        self._raid_id = ""
        self._raid_map_key = ""
        self._observed_map = False
        self._pending_event = None

    def set_custom_logs_dir(self, custom_logs_dir: str) -> None:
        if custom_logs_dir != self._custom_logs_dir:
            self._custom_logs_dir = custom_logs_dir
            self._logs_root = None
            self._current_file = None
            self._file_identity = None
            self._file_order = None
            self._byte_offset = 0
            self._line_buffer = b""
            self._historical_fragment = False
            self._primed = False
            self._caught_up = True
            self._last_map = None
            self._directory_signature = None
            self._next_discovery = 0.0
            self._aux_directory = None
            self._aux_tails.clear()
            self._ignore_live_until = 0
            self._historical_rotation_end = 0
            self._last_event_timestamp = None
            self._end_raid()

    def _ensure_logs_root(self) -> Path | None:
        if self._logs_root is not None and self._logs_root.is_dir():
            return self._logs_root
        self._logs_root = discover_eft_logs_dir(self._custom_logs_dir)
        return self._logs_root

    def _latest_log(self, root: Path) -> Path | None:
        # 短时间内轮转时，目录时间可能不变。每次只核对当前目录的日志名，
        # 目录变动或兜底时间到达时再搜索其他会话，避免沿用旧卷的局内状态。
        directory = self._current_file.parent if self._current_file is not None else root
        try:
            with os.scandir(directory) as entries:
                names = frozenset(entry.name for entry in entries if _is_application_log(entry))
        except FileNotFoundError:
            self._directory_signature = None
            return _find_latest_application_log(root)
        signature = root.stat().st_mtime_ns, names
        now = monotonic()
        if self._current_file is None or signature != self._directory_signature or now >= self._next_discovery:
            latest = _find_latest_application_log(root)
            self._directory_signature = signature
            self._next_discovery = now + 5.0
            return latest
        return self._current_file

    def _prime_aux(self, directory: Path, *, historical: bool) -> None:
        self._aux_directory = directory
        self._aux_tails.clear()
        for entry in os.scandir(directory):
            if entry.is_file() and _AUX_LOG_PATTERN.search(entry.name):
                stat = entry.stat()
                self._aux_tails[Path(entry.path)] = ((stat.st_dev, stat.st_ino), stat.st_size if historical else 0, b"")

    def _poll_aux(self) -> tuple[bool, list[str]]:
        """只读取新增完整行，结束事件与主日志按可用时间戳合并。"""
        if self._aux_directory is None:
            return True, []
        caught_up = True
        endings: list[str] = []
        for entry in os.scandir(self._aux_directory):
            match = _AUX_LOG_PATTERN.search(entry.name)
            if not entry.is_file() or match is None:
                continue
            path = Path(entry.path)
            stat = entry.stat()
            identity = stat.st_dev, stat.st_ino
            previous = self._aux_tails.get(path)
            offset, tail = (previous[1], previous[2]) if previous and previous[0] == identity else (0, b"")
            if stat.st_size < offset:
                offset, tail = 0, b""
            with path.open("rb") as stream:
                stream.seek(offset)
                chunk = stream.read(262144)
                offset = stream.tell()
            marker = _AUX_END_MARKERS[match.group(1).lower()]
            lines = (tail + chunk).split(b"\n")
            tail = lines.pop()
            endings.extend(raw.decode("utf-8", errors="replace").rstrip("\r") for raw in lines if marker in raw)
            self._aux_tails[path] = (identity, offset, tail[-65536:])
            caught_up = caught_up and offset >= stat.st_size
        return caught_up, endings

    @staticmethod
    def _line_timestamp(line: str) -> int | None:
        match = _LOG_TIMESTAMP_PATTERN.search(line)
        if match is None:
            return None
        fraction = re.match(r"[.,](\d{1,6})", line[match.end():])
        micros = int(fraction.group(1).ljust(6, "0")) if fraction else 0
        return int("".join(match.groups())) * 1_000_000 + micros

    def prime(self) -> RaidMapEvent | None:
        """历史尾部只提供选图线索；即使最后一局尚未结束也绝不设为 live_raid。"""
        if self._primed:
            return None
        self._primed = True
        root = self._ensure_logs_root()
        if root is None:
            return None
        try:
            latest = self._latest_log(root)
        except OSError:
            self._end_raid()
            return None
        if latest is None:
            return None
        return self._prime_file(latest)

    def _consume(self, chunk: bytes, *, live: bool, count_raids: bool = True, auxiliary: list[str] | None = None) -> None:
        lines = (self._line_buffer + chunk).split(b"\n")
        self._line_buffer = lines.pop()
        records: list[tuple[str, bool]] = []
        for raw_line in lines:
            records.append((raw_line.decode("utf-8", errors="replace").rstrip("\r"), live and not self._historical_fragment))
            self._historical_fragment = False
        records.extend((line, live) for line in auxiliary or [])
        # With no timestamp, the auxiliary end remains conservative and closes the
        # current raid. Timestamped sources can establish the actual event order.
        records.sort(key=lambda record: self._line_timestamp(record[0]) or 9999999999999999999999)
        for line, line_live in records:
            self._consume_line(line, live=line_live, count_raids=count_raids)

    def _consume_line(self, line: str, *, live: bool, count_raids: bool) -> None:
        line_live = live
        is_end = any(marker.decode() in line for marker in _AUX_END_MARKERS.values()) or any(
            pattern.search(line) for pattern in _RAID_END_PATTERNS
        )
        is_event = is_end or _GAME_STARTED_PATTERN.search(line) or any(pattern.search(line) for pattern in _LOG_LOCATION_PATTERNS)
        stamp = self._line_timestamp(line) if is_event else None
        if stamp is not None:
            if self._last_event_timestamp is not None and stamp < self._last_event_timestamp:
                return
            self._last_event_timestamp = stamp
        if is_end:
            self._end_raid()
            if stamp is None and any(marker.decode() in line for marker in _AUX_END_MARKERS.values()) and self._current_file is not None:
                self._ignore_live_until = self._current_file.stat().st_size
                self._line_buffer = b""
            return
        if _GAME_STARTED_PATTERN.search(line):
            if line_live and self._in_raid and self._raid_map_key:
                self._live_raid = True
            return
        parsed = parse_map_from_log_line(line)
        if parsed is None:
            if any(pattern.search(line) for pattern in _LOG_LOCATION_PATTERNS[:2]):
                # 新版本未知地图不能沿用上一张已知地图启动自动操作。
                self._end_raid()
            return
        spec, token = parsed
        raid_match = _RAID_ID_PATTERN.search(line)
        if raid_match is None and "TRACE-NetworkGameCreate" in line:
            raid_match = _SHORT_ID_PATTERN.search(line)
        raid_id = raid_match.group(1) if raid_match else ""
        if raid_id.lower() in {"null", "none"}:
            raid_id = ""
        new_raid = (
            not self._in_raid or self._raid_map_key != spec.key
            or bool(raid_id and self._raid_id and raid_id != self._raid_id)
        )
        first_observed_map = line_live and not self._observed_map
        if new_raid:
            if count_raids:
                self._raid_serial += 1
            self._raid_id = raid_id
            self._live_raid = False
        elif raid_id:
            self._raid_id = raid_id
        self._in_raid = True
        self._observed_map = self._observed_map or line_live
        self._raid_map_key = spec.key
        self._last_map = spec
        if new_raid or first_observed_map:
            assert self._current_file is not None
            self._pending_event = RaidMapEvent(spec=spec, raw_token=token, log_file=self._current_file.name)

    def _prime_file(self, latest: Path) -> RaidMapEvent | None:
        try:
            stat = latest.stat()
            order = _application_log_order(latest)[:3]
            size = stat.st_size
            read_from = max(0, size - 65536)
            with latest.open("rb") as f:
                f.seek(read_from)
                chunk = f.read()
                self._byte_offset = f.tell()
            self._prime_aux(latest.parent, historical=True)
        except OSError:
            return None
        self._current_file = latest
        self._file_identity = stat.st_dev, stat.st_ino
        self._file_order = order
        self._line_buffer = b""
        self._end_raid()
        self._last_event_timestamp = None
        if read_from:
            # 尾部采样可能落在一行中间，不把残片当成新事件。
            chunk = chunk.partition(b"\n")[2]
        self._consume(chunk, live=False, count_raids=False)
        self._historical_fragment = bool(self._line_buffer)
        if self._in_raid:
            self._raid_serial += 1
        event, self._pending_event = self._pending_event, None
        self._caught_up = True
        return event

    def poll(self) -> RaidMapEvent | None:
        """增量读取最新追加日志行；若检测到进入新地图/新战局则返回 RaidMapEvent。"""
        if not self._primed:
            return self.prime()
        root = self._ensure_logs_root()
        if root is None:
            self._end_raid()
            return None
        try:
            latest = self._latest_log(root)
        except OSError:
            self._end_raid()
            return None
        if latest is None:
            self._end_raid()
            return None
        if self._current_file is None:
            # 启动时目录/日志尚不存在：第一次找到的现存文件仍只作历史线索。
            return self._prime_file(latest)

        try:
            stat = latest.stat()
            size = stat.st_size
            identity = stat.st_dev, stat.st_ino
            order = _application_log_order(latest)[:3]
            if latest != self._current_file and self._file_order is not None and order < self._file_order:
                # 新会话被删除后也不回放较旧会话的进局记录。
                self._end_raid()
                return None
            changed_file = latest != self._current_file or identity != self._file_identity
            if changed_file or size < self._byte_offset:
                previous_file = self._current_file
                self._current_file = latest
                self._file_identity = identity
                self._file_order = order
                self._byte_offset = 0
                self._line_buffer = b""
                self._historical_fragment = False
                self._ignore_live_until = 0
                self._historical_rotation_end = 0
                previous_stamp = _LOG_TIMESTAMP_PATTERN.search(previous_file.name)
                latest_stamp = _LOG_TIMESTAMP_PATTERN.search(latest.name)
                directory_stamp = _LOG_TIMESTAMP_PATTERN.search(latest.parent.name)
                previous_rotation = re.search(r"application[_-](\d+)", previous_file.name, re.IGNORECASE)
                latest_rotation = re.search(r"application[_-](\d+)", latest.name, re.IGNORECASE)
                matching_file_start = bool(previous_stamp and latest_stamp and previous_stamp.groups() == latest_stamp.groups())
                matching_directory = bool(directory_stamp and self._aux_directory == latest.parent)
                conflicting_file_start = bool(previous_stamp and latest_stamp and previous_stamp.groups() != latest_stamp.groups())
                forward_rotation = bool(previous_rotation and latest_rotation
                                        and int(latest_rotation.group(1)) > int(previous_rotation.group(1)))
                same_session_rotation = (changed_file and latest.parent == previous_file.parent
                                         and latest != previous_file and forward_rotation
                                         and not conflicting_file_start
                                         and (matching_file_start or matching_directory))
                unknown_session = (changed_file and latest != previous_file
                                   and latest.parent == previous_file.parent
                                   and not directory_stamp and not matching_file_start
                                   and not (previous_stamp and latest_stamp))
                if same_session_rotation:
                    # Rotated prefixes can repeat old context, including starts.
                    self._historical_rotation_end = size
                else:
                    self._end_raid()
                    self._last_event_timestamp = None
                    if unknown_session:
                        self._historical_rotation_end = size
                if self._aux_directory != latest.parent:
                    self._prime_aux(latest.parent, historical=False)
            aux_caught_up, auxiliary = self._poll_aux()
            chunk = b""
            if size != self._byte_offset:
                previous_offset = self._byte_offset
                with latest.open("rb") as f:
                    f.seek(self._byte_offset)
                    chunk = f.read(262144)  # 单次最多读 256KB 防极端大文件卡顿
                    self._byte_offset = f.tell()
                if previous_offset < self._ignore_live_until:
                    skipped = min(len(chunk), self._ignore_live_until - previous_offset)
                    chunk = chunk[skipped:]
                    previous_offset += skipped
                    self._line_buffer = b""
                if previous_offset < self._historical_rotation_end:
                    historical_size = min(len(chunk), self._historical_rotation_end - previous_offset)
                    self._consume(chunk[:historical_size], live=False)
                    self._historical_fragment = bool(self._line_buffer)
                    chunk = chunk[historical_size:]
            if chunk or auxiliary:
                self._consume(chunk, live=True, auxiliary=auxiliary)
        except OSError:
            self._end_raid()
            return None
        self._caught_up = self._byte_offset >= size and aux_caught_up
        if not self._caught_up:
            return None
        event, self._pending_event = self._pending_event, None
        return event
