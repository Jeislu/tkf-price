"""配置加载与类型化配置模型。"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _bundle_root() -> Path:
    """打包版返回 PyInstaller 解压根目录 (_MEIPASS)，源码运行返回仓库根目录。"""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return Path(__file__).resolve().parents[2]


def _runtime_app_dir() -> Path:
    """打包版返回 exe 所在目录（避免快捷方式启动 cwd 漂移），源码运行返回当前工作目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd()


def resolve_documents_dir() -> Path:
    """解析当前系统真实的「我的文档」目录（Windows 优先读取 KnownFolder，兼容 D 盘迁移与 OneDrive）。"""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wintypes.DWORD),
                    ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

            # FOLDERID_Documents: {FDD39AD0-238F-46AF-ADB4-6C85480369C7}
            fid = _GUID(
                0xFDD39AD0,
                0x238F,
                0x46AF,
                (ctypes.c_ubyte * 8)(0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7),
            )
            shell32 = ctypes.windll.shell32
            ole32 = ctypes.windll.ole32
            shell32.SHGetKnownFolderPath.argtypes = [
                ctypes.POINTER(_GUID),
                wintypes.DWORD,
                wintypes.HANDLE,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            shell32.SHGetKnownFolderPath.restype = ctypes.c_long
            ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
            ole32.CoTaskMemFree.restype = None

            raw_ptr = ctypes.c_void_p()
            hr = int(
                shell32.SHGetKnownFolderPath(ctypes.byref(fid), 0, None, ctypes.byref(raw_ptr))
            )
            try:
                if hr == 0 and raw_ptr.value:
                    resolved = ctypes.wstring_at(raw_ptr.value)
                    if resolved:
                        return Path(resolved)
            finally:
                if raw_ptr.value:
                    ole32.CoTaskMemFree(raw_ptr)
        except Exception:
            pass
    return Path.home() / "Documents"


DEFAULT_CONFIG_PATH = _bundle_root() / "config.default.yaml"


@dataclass
class GameConfig:
    lang: str = "zh"
    window_title: str = "EscapeFromTarkov"
    # 分辨率适配预设: "auto" 自动识别，或显式指定 "1920x1080" / "2560x1440" / "3840x2160" / "3440x1440" 等
    resolution: str = "auto"
    # 可选精确单格像素覆写（0 表示按分辨率预设/自动检测；特殊拉伸或 DPI 缩放时可手动固定）
    cell_px_override: float = 0.0


@dataclass
class DataConfig:
    data_dir: str = "data"
    price_refresh_minutes: int = 60
    min_refresh_interval_minutes: int = 30
    manual_refresh_cooldown_sec: int = 120
    icon_download_concurrency: int = 12
    request_timeout_sec: int = 25
    market_depth_enabled: bool = True
    flea_deduct_fee: bool = True
    intel_center_level: int = 0
    hideout_management_level: int = 0
    fallback_usd_to_rub: float = 150.0
    fallback_eur_to_rub: float = 165.0

    def __post_init__(self) -> None:
        try:
            self.hideout_management_level = max(0, min(50, int(self.hideout_management_level)))
        except (TypeError, ValueError, OverflowError):
            self.hideout_management_level = 0

    def resolved_data_dir(self, base_dir: Path | None = None) -> Path:
        p = Path(self.data_dir)
        if p.is_absolute():
            return p
        root = base_dir or _runtime_app_dir()
        return (root / p).resolve()


@dataclass
class TierConfig:
    # PvE 价值四档默认阈值（白 < 3万 / 蓝 3万~10万 / 紫 10万~50万 / 大红 >= 50万）
    blue_min: int = 30_000
    purple_min: int = 100_000
    red_min: int = 500_000


@dataclass
class ColorConfig:
    white: str = "#E5E7EB"
    blue: str = "#4EA8FF"
    purple: str = "#C084FC"
    red: str = "#FF7886"
    low_confidence: str = "#9CA3AF"
    badge_flea_bg: str = "#78530A"
    badge_flea_fg: str = "#FDE68A"
    badge_trader_bg: str = "#164E63"
    badge_trader_fg: str = "#BAE6FD"
    badge_quest_bg: str = "#92400E"
    badge_quest_fg: str = "#FEF08A"
    badge_hideout_bg: str = "#065F46"
    badge_hideout_fg: str = "#A7F3D0"
    wishlist: str = "#FACC15"
    badge_wishlist_bg: str = "#854D0E"
    badge_wishlist_fg: str = "#FEF08A"
    pill_bg: str = "rgba(12, 14, 18, 210)"


@dataclass
class BadgeConfig:
    flea: str = "市"
    trader: str = "商"
    quest: str = "任"
    hideout: str = "藏"
    wishlist: str = "★"


@dataclass(frozen=True, slots=True)
class CollectionGoal:
    target: int = 1
    owned: int = 0
    origin: str = "自选"
    fir: bool = False

    @property
    def remaining(self) -> int:
        return max(0, self.target - self.owned)


def _load_goals(raw: object) -> dict[str, CollectionGoal]:
    goals: dict[str, CollectionGoal] = {}
    if isinstance(raw, dict):
        for uid, goal in raw.items():
            if not isinstance(uid, str) or not uid.strip() or not isinstance(goal, dict):
                continue
            target, owned = goal.get("target", 1), goal.get("owned", 0)
            if type(target) is not int or type(owned) is not int:
                continue
            origin = goal.get("origin")
            goals[uid] = CollectionGoal(
                max(1, min(target, 9999)), max(0, min(owned, 9999)),
                origin if origin in ("任务", "藏身处", "愿望单") else "自选",
                goal.get("fir") is True,
            )
    return goals


@dataclass
class DisplayConfig:
    tiers: TierConfig = field(default_factory=TierConfig)
    colors: ColorConfig = field(default_factory=ColorConfig)
    badges: BadgeConfig = field(default_factory=BadgeConfig)
    min_display_price: int = 1
    show_low_confidence_tags: bool = False
    show_low_confidence_hint: bool = True
    # 是否对完全未匹配到候选（无任何估算价格）的格子显示单独的 "?"（默认关闭以保持画面清爽，悬停精查依然生效）
    show_unknown_question_mark: bool = False
    base_font_size: int = 11
    # 价格显示口径: "total" (物品总价，默认) | "per_slot" (多格物品显示单格均价，如 3.2万/格)
    price_display_mode: str = "total"
    # 是否按单格价值（而非总价）划分四档稀有度颜色（大件垃圾不再误标蓝/紫）
    tier_by_per_slot: bool = False
    # 是否在每个检测到的容器/背包/仓库网格区域上方显示总价汇总条
    show_region_totals: bool = True
    # 是否显示任务/藏身处物品需求角标（左上角紧凑「任」「藏」）
    show_quest_badge: bool = True
    quest_fir_only: bool = True
    show_hideout_badge: bool = True
    hideout_fir_only: bool = False
    # 自定义愿望单高亮（命中后叠加金色外框与「★」微角标，支持中文名/简称/英文名关键字）
    wishlist_enabled: bool = True
    wishlist_items: list[str] = field(default_factory=list)
    goals: dict[str, CollectionGoal] = field(default_factory=dict)
    show_pickup_advice: bool = True


@dataclass
class VisionConfig:
    trigger_mode: str = "hotkey"
    scan_hotkey: str = "F2"
    clear_hotkey: str = "F3"
    scan_timeout_sec: float = 2.75
    idle_fps: float = 3.0
    active_fps: float = 8.0
    icon_high_confidence: float = 0.72
    fused_confidence: float = 0.62
    low_confidence_floor: float = 0.58
    hover_dwell_ms: int = 150
    stable_frames_required: int = 2
    max_ocr_per_frame: int = 8
    manual_scan_hotkey: str = "F2"


SCREENSHOT_HOTKEYS = (
    "PrtScr", *(f"F{i}" for i in range(1, 13)),
    "INSERT", "DELETE", "HOME", "END", "PAGEUP", "PAGEDOWN",
    *(f"NUMPAD{i}" for i in range(10)), *"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
)


def normalize_screenshot_hotkey(value: object) -> str:
    """仅接受单键。无效配置不能隐式触发默认按键。"""
    if not isinstance(value, str) or not value.isascii():
        return ""
    key = value.strip().upper()
    if key in ("PRTSCR", "PRTSC", "PRINTSCREEN", "PRINT SCREEN", "PRINT"):
        return "PrtScr"
    return key if key in SCREENSHOT_HOTKEYS else ""


@dataclass
class MapConfig:
    enabled: bool = True
    hotkey: str = "F4"
    maps_dir: str = "maps"
    opacity: float = 0.94
    exclude_from_capture: bool = True
    # 与游戏内置截图绑定一致的单键
    screenshot_hotkey: str = "PrtScr"
    # 局内截屏坐标定位目录（留空自动探测 我的文档/Escape from Tarkov/Screenshots）
    screenshots_dir: str = ""
    read_only: bool = False
    # 兼容旧配置，永不自动删除截图。
    auto_clean_screenshots: bool = False
    # 默认优先开启高颜值 2D 战术交互地图（tarkov.dev 卫星/矢量底图，零校准开箱自动定位，可一键切 3D/物资图）
    prefer_tactical_2d: bool = True
    # 是否默认自动监听游戏截屏坐标（2D 战术模式下无需手动点定位/校准，按游戏截图键直接标位）
    auto_track_screenshots: bool = True
    # 是否通过只读监听官方纯文本日志实现「进局自动切地图」（零读内存、零注入）
    auto_switch_from_logs: bool = True
    # 默认由地图快捷键开启；明确选用后才在新战局自动显示小地图。
    auto_show_hud: bool = False
    # 按官方截屏坐标的高度自动切换战术地图楼层
    auto_floor: bool = True
    # 小地图停靠位置：top_left / top_right / bottom_left / bottom_right
    hud_corner: str = "top_right"
    # 小地图宽度（280–520 px）与跟随玩家时的缩放倍率（1–5 倍）
    hud_size: int = 360
    hud_zoom: float = 2.5
    # 定时触发游戏截图的间隔（默认 5 秒；0=仅手动；启用时为 5–120 秒）
    # 仅在游戏前台的新战局小地图显示时触发；可能产生截图文件并改动系统剪贴板
    auto_screenshot_interval: int = 5
    # 选配自定义游戏 Logs 目录（留空自动从注册表/默认安装路径探测）
    logs_dir: str = ""

    def __post_init__(self) -> None:
        self.read_only = self.read_only is not False
        self.auto_show_hud = self.auto_show_hud is True
        self.auto_clean_screenshots = False
        try:
            opacity = float(self.opacity)
            self.opacity = max(0.30, min(1.0, opacity)) if math.isfinite(opacity) else 0.94
        except (ValueError, TypeError, OverflowError):
            self.opacity = 0.94
        if self.hud_corner not in ("top_left", "top_right", "bottom_left", "bottom_right"):
            self.hud_corner = "top_right"
        try:
            self.hud_size = max(280, min(520, int(self.hud_size)))
        except (TypeError, ValueError, OverflowError):
            self.hud_size = 360
        try:
            zoom = float(self.hud_zoom)
            self.hud_zoom = max(1.0, min(5.0, zoom)) if math.isfinite(zoom) else 2.5
        except (TypeError, ValueError, OverflowError):
            self.hud_zoom = 2.5
        # 定时输入必须是明确的合法整数；坏配置不能意外授权触发按键。
        self.screenshot_hotkey = normalize_screenshot_hotkey(self.screenshot_hotkey)
        if type(self.auto_screenshot_interval) is not int or not 5 <= self.auto_screenshot_interval <= 120:
            self.auto_screenshot_interval = 0

    def resolved_maps_dir(self, base_dir: Path | None = None) -> Path:
        p = Path(self.maps_dir)
        if p.is_absolute():
            return p
        root = base_dir or _runtime_app_dir()
        cand = (root / p).resolve()
        if cand.exists():
            return cand
        bundle_cand = (_bundle_root() / p).resolve()
        if bundle_cand.exists():
            return bundle_cand
        return cand

    def resolved_screenshots_dir(self) -> Path:
        raw = (self.screenshots_dir or "").strip()
        if raw:
            return Path(raw).expanduser()
        return resolve_documents_dir() / "Escape from Tarkov" / "Screenshots"


@dataclass
class AssistantConfig:
    enabled: bool = True
    hotkey: str = "F5"
    opacity: float = 0.94
    exclude_from_capture: bool = True
    max_history: int = 30

    def __post_init__(self) -> None:
        try:
            value = float(self.opacity)
            self.opacity = max(0.30, min(1.0, value)) if math.isfinite(value) else 0.94
        except (ValueError, TypeError, OverflowError):
            self.opacity = 0.94


@dataclass
class UpdateConfig:
    enabled: bool = True
    repo: str = "Jeislu/tkf-price"
    branch: str = "main"
    github_token: str = ""


@dataclass
class AppConfig:
    game: GameConfig = field(default_factory=GameConfig)
    data: DataConfig = field(default_factory=DataConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    maps: MapConfig = field(default_factory=MapConfig)
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    update: UpdateConfig = field(default_factory=UpdateConfig)


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """加载默认配置，并与用户自定义配置文件（若存在）深度合并。"""
    raw: dict[str, Any] = {}
    if DEFAULT_CONFIG_PATH.exists():
        raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}

    user_asst_has_hotkey = False
    if config_path is not None:
        user_path = Path(config_path)
        if user_path.exists():
            user_raw = yaml.safe_load(user_path.read_text(encoding="utf-8")) or {}
            if isinstance(user_raw, dict):
                ua = user_raw.get("assistant")
                user_asst_has_hotkey = isinstance(ua, dict) and "hotkey" in ua
            raw = _merge_dict(raw, user_raw)
    else:
        local_override = _runtime_app_dir() / "config.yaml"
        if local_override.exists():
            user_raw = yaml.safe_load(local_override.read_text(encoding="utf-8")) or {}
            if isinstance(user_raw, dict):
                ua = user_raw.get("assistant")
                user_asst_has_hotkey = isinstance(ua, dict) and "hotkey" in ua
            raw = _merge_dict(raw, user_raw)

    game_d = raw.get("game") or {}
    data_d = raw.get("data") or {}
    disp_d = raw.get("display") or {}
    vis_d = raw.get("vision") or {}
    maps_d = raw.get("maps") or {}
    asst_d = raw.get("assistant") or {}
    upd_d = raw.get("update") or {}
    if not isinstance(game_d, dict):
        game_d = {}
    if not isinstance(data_d, dict):
        data_d = {}
    if not isinstance(disp_d, dict):
        disp_d = {}
    if not isinstance(vis_d, dict):
        vis_d = {}
    if not isinstance(maps_d, dict):
        maps_d = {}
    if not isinstance(asst_d, dict):
        asst_d = {}
    if not isinstance(upd_d, dict):
        upd_d = {}
    tiers_d = disp_d.get("tiers") if isinstance(disp_d.get("tiers"), dict) else {}
    colors_d = disp_d.get("colors") if isinstance(disp_d.get("colors"), dict) else {}
    badges_d = disp_d.get("badges") if isinstance(disp_d.get("badges"), dict) else {}
    raw_wishlist = disp_d.get("wishlist_items")
    wishlist_items: list[str] = []
    if isinstance(raw_wishlist, list):
        seen_wl: set[str] = set()
        for entry in raw_wishlist:
            txt = str(entry or "").strip()
            low = txt.lower()
            if txt and low not in seen_wl:
                seen_wl.add(low)
                wishlist_items.append(txt)

    vis_cfg = VisionConfig(
        **{k: v for k, v in vis_d.items() if k in VisionConfig.__annotations__}
    )
    maps_cfg = MapConfig(
        **{k: v for k, v in maps_d.items() if k in MapConfig.__annotations__}
    )
    asst_cfg = AssistantConfig(
        **{k: v for k, v in asst_d.items() if k in AssistantConfig.__annotations__}
    )
    # 向下兼容老用户 config.yaml：若用户未显式配置 assistant.hotkey 但把旧地图/扫描键改成了 F5，自动顺延避冲突
    if (not user_asst_has_hotkey) and asst_cfg.hotkey:
        used_upper = {
            k.strip().upper()
            for k in (vis_cfg.scan_hotkey, vis_cfg.clear_hotkey, maps_cfg.hotkey if maps_cfg.enabled else "")
            if k and k.strip()
        }
        if asst_cfg.hotkey.strip().upper() in used_upper:
            for cand_hk in ("F6", "F7", "F8", "F9", "F10"):
                if cand_hk not in used_upper:
                    asst_cfg.hotkey = cand_hk
                    break

    return AppConfig(
        game=GameConfig(**{k: v for k, v in game_d.items() if k in GameConfig.__annotations__}),
        data=DataConfig(**{k: v for k, v in data_d.items() if k in DataConfig.__annotations__}),
        display=DisplayConfig(
            tiers=TierConfig(
                **{k: v for k, v in tiers_d.items() if k in TierConfig.__annotations__}
            ),
            colors=ColorConfig(
                **{k: v for k, v in colors_d.items() if k in ColorConfig.__annotations__}
            ),
            badges=BadgeConfig(
                **{k: v for k, v in badges_d.items() if k in BadgeConfig.__annotations__}
            ),
            min_display_price=disp_d.get("min_display_price", 1),
            show_low_confidence_tags=disp_d.get("show_low_confidence_tags", False),
            show_low_confidence_hint=disp_d.get("show_low_confidence_hint", True),
            show_unknown_question_mark=disp_d.get("show_unknown_question_mark", False),
            base_font_size=disp_d.get("base_font_size", 11),
            price_display_mode=str(disp_d.get("price_display_mode", "total") or "total"),
            tier_by_per_slot=bool(disp_d.get("tier_by_per_slot", False)),
            show_region_totals=bool(disp_d.get("show_region_totals", True)),
            show_quest_badge=bool(disp_d.get("show_quest_badge", True)),
            quest_fir_only=bool(disp_d.get("quest_fir_only", True)),
            show_hideout_badge=bool(disp_d.get("show_hideout_badge", True)),
            hideout_fir_only=bool(disp_d.get("hideout_fir_only", False)),
            wishlist_enabled=bool(disp_d.get("wishlist_enabled", True)),
            wishlist_items=wishlist_items,
            goals=_load_goals(disp_d.get("goals")),
            show_pickup_advice=disp_d.get("show_pickup_advice", True) is True,
        ),
        vision=vis_cfg,
        maps=maps_cfg,
        assistant=asst_cfg,
        update=UpdateConfig(
            **{k: v for k, v in upd_d.items() if k in UpdateConfig.__annotations__}
        ),
    )


def save_config(cfg: AppConfig, config_path: str | Path | None = None) -> Path:
    """将完整 AppConfig 原子写入用户 config.yaml（UTF-8），供图形化设置窗口持久化并热重载。"""
    target = Path(config_path) if config_path is not None else (_runtime_app_dir() / "config.yaml")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg)
    yaml_text = (
        "# 逃离塔科夫物品价值显示插件 - 用户自定义配置（可由托盘“设置”窗口自动保存并即时热重载）\n"
        + yaml.safe_dump(
            payload,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )
    )
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    tmp_path.write_text(yaml_text, encoding="utf-8")
    os.replace(tmp_path, target)
    return target
