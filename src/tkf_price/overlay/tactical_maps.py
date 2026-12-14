"""tarkov.dev 官方开源高颜值 2D 战术地图引擎（卫星航拍瓦片 + 暗色矢量 SVG + 零校准精确坐标 + 官方中文 POI）。

核心能力（100% 开源数据合规，零读内存/零注入）：
1. 内置 10 大塔科夫主图与 tarkov.dev 完全一致的官方 CRS 投影参数（`transform`、`coordinateRotation`、`bounds`、`tileSize`），
   无需手动 2 点校准，收到官方 `PrtScr` 坐标即可像素级精确落点并绘制真实朝向视野扇形；
2. 8 张主图（中心区/工厂/海关 0.16/森林 0.16/海岸线/立交桥/储备站/实验室 v4）自动拉取并拼接高清实景俯视航拍瓦片，
   支持多楼层叠加（地下/车库/隧道/2–5 层）；塔科夫街区与灯塔使用暗色高清矢量 SVG 渲染；
3. 战术底图和中文点位（含 BOSS 候选区、稀有散落物资和钥匙门）缓存在
   `data/maps_cache/tactical/`，点位缓存每 7 天刷新，离线时保留本地数据。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from tkf_price import __version__

logger = logging.getLogger(__name__)

TARKOV_DEV_PVE_MAPS_URL = "https://json.tarkov.dev/pve/maps"
TARKOV_DEV_PVE_MAPS_ZH_URL = "https://json.tarkov.dev/pve/maps_zh"
TARKOV_DEV_PVE_ITEMS_ZH_URL = "https://json.tarkov.dev/pve/items_zh"
POI_CACHE_VERSION = 2
_POI_CACHE_TTL_SEC = 7 * 24 * 3600  # 7 天本地缓存，离线永久兜底
_HTTP_HEADERS = {
    "User-Agent": f"tkf-price/{__version__} (+https://github.com/Jeislu/tkf-price)",
    "Accept": "*/*",
}


@dataclass(frozen=True, slots=True)
class TacticalFloorSpec:
    """单张战术地图的可切换楼层定义。"""

    key: str
    label_zh: str
    tile_path: str | None = None
    is_base: bool = False
    is_standalone: bool = False  # True=直接独立渲染（如实验室 2F/负一层、工厂隧道），False=暗化主层后叠加
    height_min: float = -10000.0
    height_max: float = 10000.0


@dataclass(frozen=True, slots=True)
class TacticalMapSpec:
    """单张官方 2D 交互地图的精确投影与资产配置（与 tarkov.dev Leaflet CRS 100% 同源）。"""

    key: str  # tarkov.dev normalizedName
    category_zh: str  # 与项目 maps/ 中文目录名严格一致
    display_name_zh: str
    log_aliases: tuple[str, ...]  # EFT application_*.log 内部地图名
    transform: tuple[float, float, float, float]  # (sx, mx, sy, my)
    coordinate_rotation: int  # 0 / 90 / 180 / 270
    bounds: tuple[tuple[float, float], tuple[float, float]]  # ((x0, z0), (x1, z1))
    tile_path: str | None = None
    svg_path: str | None = None
    tile_size: int = 256
    stitch_zoom: int = 3  # 默认 3 级瓦片 (~1800-2048px 清晰度，兼顾速度与内存)
    floors: tuple[TacticalFloorSpec, ...] = ()

    @property
    def is_tile_map(self) -> bool:
        return bool(self.tile_path)

    def project_crs(self, world_x: float, world_z: float) -> tuple[float, float]:
        """将塔科夫世界坐标 (x, z) 投影到 tarkov.dev CRS 平面空间。"""
        sx, mx, sy, my = self.transform
        rot = self.coordinate_rotation or 0
        if rot:
            rad = math.radians(rot)
            ca = math.cos(rad)
            sa = math.sin(rad)
            rx = world_x * ca - world_z * sa
            ry = world_x * sa + world_z * ca
        else:
            rx = world_x
            ry = world_z
        return sx * rx + mx, -sy * ry + my

    def crs_bounds(self) -> tuple[float, float, float, float]:
        """返回地图官方边界在 CRS 平面空间中的 (min_x, min_y, max_x, max_y)。"""
        p0 = self.project_crs(self.bounds[0][0], self.bounds[0][1])
        p1 = self.project_crs(self.bounds[1][0], self.bounds[1][1])
        return (
            min(p0[0], p1[0]),
            min(p0[1], p1[1]),
            max(p0[0], p1[0]),
            max(p0[1], p1[1]),
        )

    def world_to_uv(
        self,
        world_x: float,
        world_z: float,
        *,
        crop_crs: tuple[float, float, float, float] | None = None,
    ) -> tuple[float, float]:
        """将塔科夫世界坐标 (x, z) 精确映射为当前渲染底图的归一化 (u, v) ∈ [0, 1]。"""
        cx, cy = self.project_crs(world_x, world_z)
        min_x, min_y, max_x, max_y = crop_crs if crop_crs is not None else self.crs_bounds()
        span_x = max(1e-6, max_x - min_x)
        span_y = max(1e-6, max_y - min_y)
        return (cx - min_x) / span_x, (cy - min_y) / span_y

    def map_heading_deg(self, world_yaw_deg: float) -> float:
        """将罗盘朝向（0°=正北+Z，顺时针）精确转为当前地图画面顺时针绘制角度（0°=正上方）。"""
        add_rot = int(self.coordinate_rotation or 0)
        if add_rot in (90, 270):
            add_rot += 180
        return (float(world_yaw_deg) + float(add_rot)) % 360.0

    def north_arrow_deg(self) -> float:
        """返回正北 (+Z) 在当前地图图片上指向的顺时针角度（0°=正上，180°=正下）。"""
        return self.map_heading_deg(0.0)

    def detect_floor_key(self, world_y: float) -> str:
        """根据玩家海拔高度 Y 推断最匹配的楼层 key（用于辅助提示/自动切层）。"""
        for fl in self.floors:
            if not fl.is_base and fl.height_min <= world_y <= fl.height_max:
                return fl.key
        return "main"


@dataclass(frozen=True, slots=True)
class TacticalPoi:
    """来自地图数据的静态候选点。"""

    kind: str
    name: str
    x: float
    y: float
    z: float
    faction: str = ""  # "pmc" | "scav" | "shared"
    needs_switch: bool = False
    detail: str = ""


@dataclass(slots=True)
class TacticalMapBundle:
    """已落盘/渲染就绪的 2D 战术底图与精确投影包围盒。"""

    spec: TacticalMapSpec
    floor_key: str
    image_path: Path
    crop_crs: tuple[float, float, float, float]  # (min_x, min_y, max_x, max_y) in CRS space
    width: int
    height: int
    complete: bool = True


# 10 大主图官方精确投影参数（来自 the-hideout/tarkov-dev 开源 maps.json，实测像素级零误差）
TACTICAL_MAPS: tuple[TacticalMapSpec, ...] = (
    TacticalMapSpec(
        key="ground-zero",
        category_zh="中心区",
        display_name_zh="中心区 (Ground Zero)",
        log_aliases=("sandbox", "sandbox_high"),
        transform=(0.524, 167.3, 0.524, 65.1),
        coordinate_rotation=180,
        bounds=((249.0, -124.0), (-99.0, 364.0)),
        tile_path="https://assets.tarkov.dev/maps/groundzero/main_summer/{z}/{x}/{y}.png",
        svg_path="https://assets.tarkov.dev/maps/svg/GroundZero.svg",
        tile_size=256,
        stitch_zoom=3,
        floors=(
            TacticalFloorSpec("main", "地面主层", is_base=True, height_min=21.0, height_max=28.0),
            TacticalFloorSpec("2nd", "2 层", "https://assets.tarkov.dev/maps/groundzero/2nd/{z}/{x}/{y}.png", height_min=28.0, height_max=32.3),
            TacticalFloorSpec("3rd", "3 层", "https://assets.tarkov.dev/maps/groundzero/3rd/{z}/{x}/{y}.png", height_min=32.3, height_max=200.0),
            TacticalFloorSpec("garage", "地下车库", "https://assets.tarkov.dev/maps/groundzero/garage/{z}/{x}/{y}.png", height_min=-200.0, height_max=21.0),
        ),
    ),
    TacticalMapSpec(
        key="factory",
        category_zh="工厂",
        display_name_zh="工厂 (Factory)",
        log_aliases=("factory4_day", "factory4_night"),
        transform=(1.629, 119.9, 1.629, 139.3),
        coordinate_rotation=90,
        bounds=((77.0, -64.5), (-65.5, 67.4)),
        tile_path="https://assets.tarkov.dev/maps/factory/main/{z}/{x}/{y}.png",
        svg_path="https://assets.tarkov.dev/maps/svg/Factory.svg",
        tile_size=256,
        stitch_zoom=3,
        floors=(
            TacticalFloorSpec("main", "1 层主层", is_base=True, height_min=-1.0, height_max=3.0),
            TacticalFloorSpec("2nd", "2 层", "https://assets.tarkov.dev/maps/factory/2nd/{z}/{x}/{y}.png", height_min=3.0, height_max=6.0),
            TacticalFloorSpec("3rd", "3 层办公室", "https://assets.tarkov.dev/maps/factory/3rd/{z}/{x}/{y}.png", height_min=6.0, height_max=100.0),
            TacticalFloorSpec("tunnels", "地下隧道", "https://assets.tarkov.dev/maps/factory/tunnels/{z}/{x}/{y}.png", is_standalone=False, height_min=-100.0, height_max=-1.0),
        ),
    ),
    TacticalMapSpec(
        key="customs",
        category_zh="海关",
        display_name_zh="海关 (Customs 0.16)",
        log_aliases=("bigmap",),
        transform=(0.239, 168.65, 0.239, 136.35),
        coordinate_rotation=180,
        bounds=((698.0, -307.0), (-372.0, 237.0)),
        tile_path="https://assets.tarkov.dev/maps/customs_0.16/main/{z}/{x}/{y}.png",
        svg_path="https://assets.tarkov.dev/maps/svg/Customs.svg",
        tile_size=256,
        stitch_zoom=3,
        floors=(
            TacticalFloorSpec("main", "地面主层", is_base=True, height_min=0.5, height_max=3.9),
            TacticalFloorSpec("2nd", "2 层建筑", "https://assets.tarkov.dev/maps/customs_0.16/2nd/{z}/{x}/{y}.png", height_min=3.9, height_max=6.8),
            TacticalFloorSpec("3rd", "3 层宿舍/工业", "https://assets.tarkov.dev/maps/customs_0.16/3rd/{z}/{x}/{y}.png", height_min=6.8, height_max=11.2),
            TacticalFloorSpec("underground", "地下掩体", "https://assets.tarkov.dev/maps/customs_0.16/underground/{z}/{x}/{y}.png", height_min=-100.0, height_max=0.5),
        ),
    ),
    TacticalMapSpec(
        key="woods",
        category_zh="森林",
        display_name_zh="森林 (Woods 0.16)",
        log_aliases=("woods",),
        transform=(0.1855, 112.95, 0.1855, 167.85),
        coordinate_rotation=180,
        bounds=((646.0, -914.0), (-761.0, 442.0)),
        tile_path="https://assets.tarkov.dev/maps/woods/main_0.16/{z}/{x}/{y}.png",
        svg_path="https://assets.tarkov.dev/maps/svg/Woods.svg",
        tile_size=256,
        stitch_zoom=3,
        floors=(TacticalFloorSpec("main", "地面主层", is_base=True),),
    ),
    TacticalMapSpec(
        key="shoreline",
        category_zh="海岸线",
        display_name_zh="海岸线 (Shoreline)",
        log_aliases=("shoreline",),
        transform=(0.16, 83.2, 0.16, 111.1),
        coordinate_rotation=180,
        bounds=((504.0, -415.0), (-1056.0, 618.0)),
        tile_path="https://assets.tarkov.dev/maps/shoreline/main_summer/{z}/{x}/{y}.png",
        svg_path="https://assets.tarkov.dev/maps/svg/Shoreline.svg",
        tile_size=256,
        stitch_zoom=3,
        floors=(TacticalFloorSpec("main", "地面主层", is_base=True),),
    ),
    TacticalMapSpec(
        key="interchange",
        category_zh="立交桥",
        display_name_zh="立交桥 (Interchange)",
        log_aliases=("interchange",),
        transform=(0.265, 150.6, 0.265, 134.6),
        coordinate_rotation=180,
        bounds=((598.0, -442.0), (-433.0, 426.0)),
        tile_path="https://assets.tarkov.dev/maps/interchange/main/{z}/{x}/{y}.png",
        svg_path="https://assets.tarkov.dev/maps/svg/Interchange.svg",
        tile_size=256,
        stitch_zoom=3,
        floors=(TacticalFloorSpec("main", "地面主层", is_base=True),),
    ),
    TacticalMapSpec(
        key="reserve",
        category_zh="储备站",
        display_name_zh="储备站 (Reserve)",
        log_aliases=("rezervbase",),
        transform=(0.395, 122.0, 0.395, 137.65),
        coordinate_rotation=180,
        bounds=((289.0, -293.0), (-303.0, 244.0)),
        tile_path="https://assets.tarkov.dev/maps/reserve/main/{z}/{x}/{y}.png",
        svg_path="https://assets.tarkov.dev/maps/svg/Reserve.svg",
        tile_size=256,
        stitch_zoom=3,
        floors=(
            TacticalFloorSpec("main", "地面主层", is_base=True, height_min=-7.2, height_max=100.0),
            TacticalFloorSpec("bunkers", "地下地堡 / D-2", "https://assets.tarkov.dev/maps/reserve/bunkers/{z}/{x}/{y}.png", height_min=-100.0, height_max=-7.2),
            TacticalFloorSpec("2nd", "2 层", "https://assets.tarkov.dev/maps/reserve/2nd/{z}/{x}/{y}.png", height_min=-3.8, height_max=-0.6),
            TacticalFloorSpec("3rd", "3 层", "https://assets.tarkov.dev/maps/reserve/3rd/{z}/{x}/{y}.png", height_min=-0.6, height_max=2.2),
        ),
    ),
    TacticalMapSpec(
        key="lighthouse",
        category_zh="灯塔",
        display_name_zh="灯塔 (Lighthouse)",
        log_aliases=("lighthouse",),
        transform=(0.2, 0.0, 0.2, 0.0),
        coordinate_rotation=180,
        bounds=((515.0, -998.0), (-545.0, 725.0)),
        tile_path=None,
        svg_path="https://assets.tarkov.dev/maps/svg/Lighthouse.svg",
        tile_size=256,
        stitch_zoom=3,
        floors=(TacticalFloorSpec("main", "矢量战术主层", is_base=True),),
    ),
    TacticalMapSpec(
        key="the-lab",
        category_zh="实验室",
        display_name_zh="实验室 (The Lab v4)",
        log_aliases=("laboratory",),
        transform=(0.575, 281.2, 0.575, 193.7),
        coordinate_rotation=270,
        bounds=((-80.0, -477.0), (-287.0, -193.0)),
        tile_path="https://assets.tarkov.dev/maps/labs_v4/1st/{z}/{x}/{y}.png",
        svg_path=None,
        tile_size=175,
        stitch_zoom=3,
        floors=(
            TacticalFloorSpec("main", "1 层主层", is_base=True, height_min=-0.9, height_max=3.0),
            TacticalFloorSpec("2nd", "2 层办公区", "https://assets.tarkov.dev/maps/labs_v4/2nd/{z}/{x}/{y}.png", is_standalone=False, height_min=3.0, height_max=100.0),
            TacticalFloorSpec("technical", "负一层技术区", "https://assets.tarkov.dev/maps/labs_v4/technical/{z}/{x}/{y}.png", is_standalone=True, height_min=-100.0, height_max=-0.9),
        ),
    ),
    TacticalMapSpec(
        key="streets-of-tarkov",
        category_zh="塔科夫街区",
        display_name_zh="塔科夫街区 (Streets)",
        log_aliases=("tarkovstreets",),
        transform=(0.38, 0.0, 0.38, 0.0),
        coordinate_rotation=180,
        bounds=((323.0, -295.0), (-280.0, 532.0)),
        tile_path=None,
        svg_path="https://assets.tarkov.dev/maps/svg/StreetsOfTarkov.svg",
        tile_size=256,
        stitch_zoom=3,
        floors=(TacticalFloorSpec("main", "矢量战术主层", is_base=True),),
    ),
)

_BY_CATEGORY: dict[str, TacticalMapSpec] = {m.category_zh: m for m in TACTICAL_MAPS}
_BY_KEY: dict[str, TacticalMapSpec] = {m.key: m for m in TACTICAL_MAPS}
_BY_LOG_ALIAS: dict[str, TacticalMapSpec] = {
    alias.lower(): m for m in TACTICAL_MAPS for alias in m.log_aliases
}


def get_tactical_map_by_category(category_zh: str) -> TacticalMapSpec | None:
    return _BY_CATEGORY.get((category_zh or "").strip())


def get_tactical_map_by_key(key: str) -> TacticalMapSpec | None:
    return _BY_KEY.get((key or "").strip().lower())


def get_tactical_map_by_log_name(location_token: str) -> TacticalMapSpec | None:
    tok = (location_token or "").strip().lower()
    if not tok:
        return None
    if tok in _BY_LOG_ALIAS:
        return _BY_LOG_ALIAS[tok]
    for alias, spec in _BY_LOG_ALIAS.items():
        if tok.startswith(alias):
            return spec
    return None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _download_tile_grid(
    tpl: str,
    z: int,
    tx0: int,
    tx1: int,
    ty0: int,
    ty1: int,
    ts: int,
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    tile_cache: Path | None = None,
) -> tuple[Image.Image, int]:
    """并发拉取并拼接单个瓦片网格，返回 RGBA 图像及成功瓦片数。"""
    w = (tx1 - tx0 + 1) * ts
    h = (ty1 - ty0 + 1) * ts
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    coords = [(tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]
    total = len(coords)
    done = 0
    ok_cnt = 0
    missing: list[list[int]] = []
    if tile_cache is not None:
        tile_cache.mkdir(parents=True, exist_ok=True)

    def _fetch_one(tx: int, ty: int) -> tuple[int, int, bytes | None]:
        url = tpl.replace("{z}", str(z)).replace("{x}", str(tx)).replace("{y}", str(ty))
        cached = tile_cache / f"{tx}_{ty}.png" if tile_cache is not None else None
        try:
            if cached is not None and cached.exists():
                raw = cached.read_bytes()
                with Image.open(BytesIO(raw)) as image:
                    image.load()
                return tx, ty, raw
        except (OSError, ValueError):
            pass
        try:
            resp = client.get(url)
            if resp.status_code == 200 and resp.content:
                with Image.open(BytesIO(resp.content)) as image:
                    image.load()
                if cached is not None:
                    _atomic_write_bytes(cached, resp.content)
                return tx, ty, resp.content
        except Exception:
            pass
        return tx, ty, None

    with httpx.Client(headers=_HTTP_HEADERS, timeout=12.0, follow_redirects=True) as client:
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs = [pool.submit(_fetch_one, tx, ty) for tx, ty in coords]
            for fut in as_completed(futs):
                tx, ty, raw = fut.result()
                done += 1
                if raw is not None:
                    try:
                        tile = Image.open(BytesIO(raw)).convert("RGBA")
                        if tile.size != (ts, ts):
                            tile = tile.resize((ts, ts), Image.Resampling.LANCZOS)
                        canvas.alpha_composite(tile, ((tx - tx0) * ts, (ty - ty0) * ts))
                        ok_cnt += 1
                    except Exception:
                        raw = None
                if raw is None:
                    missing.append([tx, ty])
                if progress_cb is not None:
                    progress_cb(done, total)
    if tile_cache is not None:
        _atomic_write_bytes(tile_cache / "grid.json", json.dumps({
            "total": total, "complete": ok_cnt == total, "missing": sorted(missing),
        }).encode("utf-8"))
    return canvas, ok_cnt


def ensure_tactical_map_bundle(
    spec: TacticalMapSpec,
    cache_dir: Path,
    *,
    floor_key: str = "main",
    progress_cb: Callable[[str], None] | None = None,
) -> TacticalMapBundle:
    """加载或按需拉取并永久缓存高清 2D 战术底图（瓦片卫星图或 SVG 矢量图）。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    fl = next((f for f in spec.floors if f.key == floor_key), None)
    eff_floor = fl.key if fl is not None else "main"

    if spec.is_tile_map and spec.tile_path:
        z = spec.stitch_zoom
        ts = spec.tile_size
        img_path = cache_dir / f"{spec.key}_{eff_floor}_z{z}.png"
        meta_path = cache_dir / f"{spec.key}_{eff_floor}_z{z}.meta.json"
        if img_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                crop_crs = tuple(float(v) for v in meta["crop_crs"])
                if len(crop_crs) == 4 and meta.get("complete") is True:
                    return TacticalMapBundle(
                        spec=spec,
                        floor_key=eff_floor,
                        image_path=img_path,
                        crop_crs=crop_crs,  # type: ignore[arg-type]
                        width=int(meta["width"]),
                        height=int(meta["height"]),
                    )
            except Exception:
                pass

        # 计算精确地图有效边界对应的瓦片范围与紧裁像素框（消除四周大块空边！）
        scale = float(1 << z)
        max_tile = (1 << z) - 1
        min_cx, min_cy, max_cx, max_cy = spec.crs_bounds()
        pad_x = (max_cx - min_cx) * 0.08
        pad_y = (max_cy - min_cy) * 0.08
        c_min_x = max(0.0, min_cx - pad_x)
        c_min_y = max(0.0, min_cy - pad_y)
        c_max_x = min((max_tile + 1) * ts / scale, max_cx + pad_x)
        c_max_y = min((max_tile + 1) * ts / scale, max_cy + pad_y)

        tx0 = max(0, min(max_tile, int(math.floor(c_min_x * scale / ts))))
        tx1 = max(tx0, min(max_tile, int(math.floor(c_max_x * scale / ts))))
        ty0 = max(0, min(max_tile, int(math.floor(c_min_y * scale / ts))))
        ty1 = max(ty0, min(max_tile, int(math.floor(c_max_y * scale / ts))))

        total_tiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)

        def _tiles_cache(template: str) -> Path:
            digest = hashlib.sha256(template.encode("utf-8")).hexdigest()[:16]
            return cache_dir / "tiles" / f"{digest}_z{z}"

        need_base = (fl is None) or fl.is_base or (not fl.is_standalone)
        base_rgba: Image.Image | None = None
        if need_base:
            base_cache = cache_dir / f"{spec.key}_main_z{z}.png"
            base_meta = cache_dir / f"{spec.key}_main_z{z}.meta.json"
            base_complete = False
            if base_meta.exists():
                try:
                    base_complete = json.loads(base_meta.read_text(encoding="utf-8")).get("complete") is True
                except (OSError, ValueError):
                    pass
            if eff_floor != "main" and base_cache.exists() and base_complete:
                # 复用已缓存的主层底图再做暗化叠加，省掉一半下载量！
                base_rgba = Image.open(base_cache).convert("RGBA")
            else:
                def _cb_base(done: int, tot: int) -> None:
                    if progress_cb:
                        progress_cb(f"正在加载 {spec.category_zh} 高清 2D 卫星底图 ({done}/{tot})...")

                raw_base, ok_b = _download_tile_grid(
                    spec.tile_path, z, tx0, tx1, ty0, ty1, ts, progress_cb=_cb_base,
                    tile_cache=_tiles_cache(spec.tile_path),
                )
                if ok_b != total_tiles:
                    raise RuntimeError(f"{spec.category_zh} 底图缺 {total_tiles - ok_b}/{total_tiles} 块；已保留成功瓦片，重试只补缺块")
                # 按精确 CRS 边界像素框紧裁
                px0 = max(0, int(round(c_min_x * scale)) - tx0 * ts)
                py0 = max(0, int(round(c_min_y * scale)) - ty0 * ts)
                px1 = min(raw_base.width, int(round(c_max_x * scale)) - tx0 * ts)
                py1 = min(raw_base.height, int(round(c_max_y * scale)) - ty0 * ts)
                if px1 <= px0 + 32 or py1 <= py0 + 32:
                    px0, py0, px1, py1 = 0, 0, raw_base.width, raw_base.height
                cropped = raw_base.crop((px0, py0, px1, py1))
                actual_crop_crs = (
                    (tx0 * ts + px0) / scale,
                    (ty0 * ts + py0) / scale,
                    (tx0 * ts + px1) / scale,
                    (ty0 * ts + py1) / scale,
                )
                bg = Image.new("RGBA", cropped.size, (11, 15, 23, 255))
                bg.alpha_composite(cropped)
                buf = BytesIO()
                bg.convert("RGB").save(buf, format="PNG", optimize=True)
                _atomic_write_bytes(base_cache, buf.getvalue())
                _atomic_write_bytes(
                    base_meta,
                    json.dumps(
                        {"crop_crs": list(actual_crop_crs), "width": bg.width, "height": bg.height, "complete": True},
                        ensure_ascii=False,
                    ).encode("utf-8"),
                )
                if eff_floor == "main":
                    return TacticalMapBundle(
                        spec=spec,
                        floor_key="main",
                        image_path=base_cache,
                        crop_crs=actual_crop_crs,
                        width=bg.width,
                        height=bg.height,
                    )
                base_rgba = bg

        # 渲染非主层楼层瓦片
        assert fl is not None and fl.tile_path
        def _cb_fl(done: int, tot: int) -> None:
            if progress_cb:
                progress_cb(f"正在加载 {spec.category_zh} · {fl.label_zh} ({done}/{tot})...")

        raw_fl, ok_fl = _download_tile_grid(
            fl.tile_path, z, tx0, tx1, ty0, ty1, ts, progress_cb=_cb_fl,
            tile_cache=_tiles_cache(fl.tile_path),
        )
        if ok_fl != total_tiles:
            raise RuntimeError(f"{spec.category_zh} {fl.label_zh} 缺 {total_tiles - ok_fl}/{total_tiles} 块；重试只补缺块")

        px0 = max(0, int(round(c_min_x * scale)) - tx0 * ts)
        py0 = max(0, int(round(c_min_y * scale)) - ty0 * ts)
        px1 = min(raw_fl.width, int(round(c_max_x * scale)) - tx0 * ts)
        py1 = min(raw_fl.height, int(round(c_max_y * scale)) - ty0 * ts)
        if px1 <= px0 + 32 or py1 <= py0 + 32:
            px0, py0, px1, py1 = 0, 0, raw_fl.width, raw_fl.height
        fl_cropped = raw_fl.crop((px0, py0, px1, py1))
        actual_crop_crs = (
            (tx0 * ts + px0) / scale,
            (ty0 * ts + py0) / scale,
            (tx0 * ts + px1) / scale,
            (ty0 * ts + py1) / scale,
        )

        final_bg = Image.new("RGBA", fl_cropped.size, (11, 15, 23, 255))
        if (not fl.is_standalone) and base_rgba is not None:
            dimmed = base_rgba.resize(fl_cropped.size, Image.Resampling.BILINEAR)
            # 主层适度压暗至 38% 亮度，凸显当前楼层室内结构
            dark_mask = Image.new("RGBA", dimmed.size, (11, 15, 23, 158))
            dimmed = Image.alpha_composite(dimmed, dark_mask)
            final_bg.alpha_composite(dimmed)
        final_bg.alpha_composite(fl_cropped)

        buf2 = BytesIO()
        final_bg.convert("RGB").save(buf2, format="PNG", optimize=True)
        _atomic_write_bytes(img_path, buf2.getvalue())
        _atomic_write_bytes(
            meta_path,
            json.dumps(
                {"crop_crs": list(actual_crop_crs), "width": final_bg.width, "height": final_bg.height, "complete": True},
                ensure_ascii=False,
            ).encode("utf-8"),
        )
        return TacticalMapBundle(
            spec=spec,
            floor_key=eff_floor,
            image_path=img_path,
            crop_crs=actual_crop_crs,
            width=final_bg.width,
            height=final_bg.height,
        )

    # SVG 矢量底图（塔科夫街区 / 灯塔）：本地永久缓存 .svg，由调用方 QtSvg 无损光栅化为 2400px 高清图
    if not spec.svg_path:
        raise RuntimeError(f"{spec.category_zh} 缺少可用的 2D 地图资源地址")
    svg_cache = cache_dir / f"{spec.key}.svg"
    if not svg_cache.exists():
        if progress_cb:
            progress_cb(f"正在下载 {spec.category_zh} 高清 2D 战术矢量图...")
        with httpx.Client(headers=_HTTP_HEADERS, timeout=18.0, follow_redirects=True) as client:
            resp = client.get(spec.svg_path)
            resp.raise_for_status()
            _atomic_write_bytes(svg_cache, resp.content)
    return TacticalMapBundle(
        spec=spec,
        floor_key="main",
        image_path=svg_cache,
        crop_crs=spec.crs_bounds(),
        width=0,
        height=0,
    )


def _translate_switch_name(raw_name: str, zh_map: dict[str, str]) -> str:
    txt = str(zh_map.get(raw_name, raw_name) or raw_name).strip()
    repl = (
        ("Power Switch", "电源拉闸"),
        ("Elevator", "电梯"),
        ("Switch", "开关"),
        ("Main", "主"),
        ("Cargo", "货梯"),
        ("Medical", "医疗区"),
        ("Parking", "停车场"),
        ("Hangar", "机库"),
        ("Gate", "大门"),
        ("Alarm", "警报"),
        ("Hermetic", "地堡门"),
    )
    for en, cn in repl:
        txt = txt.replace(en, cn)
    return txt


# 按物品 ID 选择代表性的高价值散落物资，顺序决定同点位优先展示的物品。
_VALUABLE_LOOT = {
    "5c0530ee86f774697952d952": "LEDX",
    "59faff1d86f7746c51718c9c": "比特币",
    "57347ca924597744596b4e71": "显卡",
    "5c12613b86f7743bbe2c3f76": "情报文件夹",
    "5d03775b86f774203e7e0c4b": "AESA",
    "5c05308086f7746b2101e90b": "Virtex",
    "5c05300686f7746dce784e5d": "VPX",
    "5c052f6886f7746b1e3db148": "COFDM",
    "5c052e6986f7746b207bc3c9": "除颤器",
}


def _position(raw: Any) -> tuple[float, float, float] | None:
    if not isinstance(raw, dict):
        return None
    try:
        xyz = float(raw["x"]), float(raw["y"]), float(raw["z"])
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    return xyz if all(map(math.isfinite, xyz)) else None


def _raid_pois(md: dict, zh: dict, items_zh: dict) -> list[dict]:
    entries = []
    zones: dict[str, dict] = {}
    for boss in md.get("bosses") or []:
        mob = str(boss.get("mob") or "")
        if not mob.startswith("boss") or (boss.get("spawnChance") or 0) <= 0:
            continue
        for zone in boss.get("spawnLocations") or []:
            key = zone.get("name") or zone.get("spawnKey")
            if not key or (zone.get("chance") or 0) <= 0:
                continue
            points = [p for raw in zone.get("positions") or [] if (p := _position(raw))]
            if not points:
                continue
            name = zh.get(mob) or mob
            if key in zones:
                if name not in zones[key]["name"].split(" / "):
                    zones[key]["name"] += " / " + name
                continue
            # 选取最接近区域中心的真实采样点，避免把平均坐标画在不可达位置。
            cx = sum(p[0] for p in points) / len(points)
            cz = sum(p[2] for p in points) / len(points)
            x, y, z = min(points, key=lambda p: math.hypot(p[0] - cx, p[2] - cz))
            zones[key] = dict(kind="boss", name=name, x=x, y=y, z=z,
                              detail=f"{zh.get(key) or key} · 可能刷新")
    entries.extend(zones.values())

    for lock in md.get("locks") or []:
        key = lock.get("key")
        pos = _position(lock.get("position"))
        if lock.get("lockType") != "door" or not key or not pos:
            continue
        x, y, z = pos
        full = items_zh.get(f"{key} Name") or f"钥匙或门卡（{key}）"
        name = items_zh.get(f"{key} ShortName") or full
        power = bool(lock.get("needsPower"))
        entries.append(dict(kind="key_door", name=name, x=x, y=y, z=z, needs_switch=power,
                            detail=f"需要 {full}" + (" · 需通电" if power else "")))

    for loot in md.get("lootLoose") or []:
        ids = loot.get("items")
        if not isinstance(ids, list):
            continue
        names = [name for uid, name in _VALUABLE_LOOT.items() if uid in ids]
        pos = _position(loot.get("position"))
        if not names or not pos:
            continue
        x, y, z = pos
        title = names[0] if len(names) == 1 else f"{names[0]} +{len(names) - 1}"
        entries.append(dict(kind="valuable", name=title, x=x, y=y, z=z,
                            detail="可能刷新 " + "、".join(names)))
    return entries


def load_cached_tactical_pois(cache_dir: Path) -> tuple[dict[str, list[TacticalPoi]], bool]:
    """旧版和过期点位可先显示，但需要在后台刷新。"""
    try:
        raw = json.loads((cache_dir / "tactical_pois_zh.json").read_text(encoding="utf-8"))
        maps = _deserialize_pois(raw["maps"])
        age = time.time() - float(raw.get("saved_at", 0))
        fresh = raw.get("version") == POI_CACHE_VERSION and 0 <= age < _POI_CACHE_TTL_SEC
        return maps, bool(maps) and fresh
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return {}, False


def load_or_fetch_tactical_pois(
    cache_dir: Path,
    *,
    force_refresh: bool = False,
) -> dict[str, list[TacticalPoi]]:
    """获取战术图静态点位，失败时保留已有缓存。"""
    cache_file = cache_dir / "tactical_pois_zh.json"
    cached, fresh = load_cached_tactical_pois(cache_dir)
    if fresh and not force_refresh:
        return cached

    try:
        with httpx.Client(headers=_HTTP_HEADERS, timeout=18.0, follow_redirects=True) as client:
            maps_resp = client.get(TARKOV_DEV_PVE_MAPS_URL)
            maps_resp.raise_for_status()
            zh_resp = client.get(TARKOV_DEV_PVE_MAPS_ZH_URL)
            zh_resp.raise_for_status()
            try:
                items_resp = client.get(TARKOV_DEV_PVE_ITEMS_ZH_URL)
                items_resp.raise_for_status()
                items_zh = items_resp.json().get("data") or {}
            except (httpx.HTTPError, ValueError, AttributeError) as exc:
                logger.warning("暂时无法获取钥匙名称: %s", exc)
                items_zh = {}
        raw_maps = (maps_resp.json().get("data") or {}).get("maps") or {}
        zh_dict = zh_resp.json().get("data") or {}
        parsed: dict[str, list[dict[str, Any]]] = {}
        for md in raw_maps.values():
            nn = str(md.get("normalizedName") or "").strip().lower()
            if nn not in _BY_KEY:
                continue
            entries: list[dict[str, Any]] = []
            # 1) 撤离点（PMC / Scav / Shared）
            seen_ex: set[tuple[str, str, int, int]] = set()
            for ex in md.get("extracts") or []:
                pos = ex.get("position") or {}
                if "x" not in pos or "z" not in pos:
                    continue
                faction = str(ex.get("faction") or "pmc").lower()
                raw_nm = str(ex.get("name") or "")
                nm = str(zh_dict.get(raw_nm, raw_nm) or raw_nm).strip()
                if not nm:
                    continue
                x, y, z = float(pos["x"]), float(pos.get("y") or 0.0), float(pos["z"])
                dedup_k = (faction, nm, int(round(x)), int(round(z)))
                if dedup_k in seen_ex:
                    continue
                seen_ex.add(dedup_k)
                kind = "scav_extract" if faction == "scav" else "pmc_extract"
                has_sw = bool(ex.get("switches"))
                detail = "需先拉闸通电" if has_sw else ("PMC/Scav 共享撤离" if faction == "shared" else "")
                entries.append(
                    {
                        "kind": kind,
                        "name": nm,
                        "x": x,
                        "y": y,
                        "z": z,
                        "faction": faction,
                        "needs_switch": has_sw,
                        "detail": detail,
                    }
                )
            # 2) 拉闸 / 电源开关
            for sw in md.get("switches") or []:
                pos = sw.get("position") or {}
                if "x" not in pos or "z" not in pos:
                    continue
                raw_nm = str(sw.get("name") or "")
                nm = _translate_switch_name(raw_nm, zh_dict)
                entries.append(
                    {
                        "kind": "switch",
                        "name": nm or "电源拉闸",
                        "x": float(pos["x"]),
                        "y": float(pos.get("y") or 0.0),
                        "z": float(pos["z"]),
                        "faction": "",
                        "needs_switch": False,
                        "detail": "交互拉闸 / 供电开关",
                    }
                )
            # 3) BTR 装甲车停靠点
            for btr in md.get("btrStops") or []:
                if "x" not in btr or "z" not in btr:
                    continue
                raw_nm = str(btr.get("name") or "BTR 站点")
                nm = str(zh_dict.get(raw_nm, raw_nm) or raw_nm).strip()
                entries.append(
                    {
                        "kind": "btr",
                        "name": f"BTR·{nm}" if not nm.startswith("BTR") else nm,
                        "x": float(btr["x"]),
                        "y": float(btr.get("y") or 0.0),
                        "z": float(btr["z"]),
                        "faction": "",
                        "needs_switch": False,
                        "detail": "BTR 装甲车乘车/寄送物资停靠站",
                    }
                )
            # 4) 地图转场点
            for tr in md.get("transits") or []:
                pos = tr.get("position") or {}
                if "x" not in pos or "z" not in pos:
                    continue
                raw_desc = str(tr.get("description") or tr.get("conditions") or "")
                nm = str(zh_dict.get(raw_desc, raw_desc) or "").strip()
                if not nm:
                    to_id = str(tr.get("map") or "")
                    target_md = raw_maps.get(to_id) if isinstance(raw_maps, dict) else None
                    if isinstance(target_md, dict):
                        t_raw = str(target_md.get("name") or "")
                        nm = f"转场→{zh_dict.get(t_raw, t_raw)}"
                    else:
                        nm = "地图转场点"
                entries.append(
                    {
                        "kind": "transit",
                        "name": nm,
                        "x": float(pos["x"]),
                        "y": float(pos.get("y") or 0.0),
                        "z": float(pos["z"]),
                        "faction": "",
                        "needs_switch": False,
                        "detail": "局内跨图转场入口",
                    }
                )
            # 5) 雷区/狙击手警戒区（适度去重，防止灯塔 116 个密集雷点糊屏）
            kept_haz: list[tuple[float, float]] = []
            for hz in md.get("hazards") or []:
                pos = hz.get("position") or {}
                if "x" not in pos or "z" not in pos:
                    continue
                hx, hz_z = float(pos["x"]), float(pos["z"])
                if any(math.hypot(hx - kx, hz_z - kz) < 35.0 for kx, kz in kept_haz):
                    continue
                kept_haz.append((hx, hz_z))
                h_type = str(hz.get("hazardType") or "").lower()
                nm = "狙击手警戒" if "sniper" in h_type else ("地雷区" if "mine" in h_type else "危险区")
                entries.append(
                    {
                        "kind": "hazard",
                        "name": nm,
                        "x": hx,
                        "y": float(pos.get("y") or 0.0),
                        "z": hz_z,
                        "faction": "",
                        "needs_switch": False,
                        "detail": "靠近即触发致命狙击或地雷，切勿越界",
                    }
                )
            entries.extend(_raid_pois(md, zh_dict, items_zh))
            parsed[nn] = entries

        if not any(parsed.values()) or cached.keys() - parsed.keys():
            raise ValueError("地图数据不完整")
        if not items_zh and any(p.kind == "key_door" for ps in cached.values() for p in ps):
            return cached
        # 翻译缺失时保留点位供离线查看，下次打开仍可重试。
        payload = {"version": POI_CACHE_VERSION, "saved_at": time.time() if items_zh else 0, "maps": parsed}

        _atomic_write_bytes(
            cache_file,
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )
        return _deserialize_pois(parsed)
    except Exception as exc:
        logger.warning("拉取官方地图中文 POI 失败，使用本地缓存兜底: %s", exc)
        return cached


def _deserialize_pois(raw_maps: dict[str, Any]) -> dict[str, list[TacticalPoi]]:
    out: dict[str, list[TacticalPoi]] = {}
    for map_key, items in raw_maps.items():
        if not isinstance(items, list):
            continue
        lst: list[TacticalPoi] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            try:
                lst.append(
                    TacticalPoi(
                        kind=str(it.get("kind") or "pmc_extract"),
                        name=str(it.get("name") or ""),
                        x=float(it["x"]),
                        y=float(it.get("y") or 0.0),
                        z=float(it["z"]),
                        faction=str(it.get("faction") or ""),
                        needs_switch=bool(it.get("needs_switch", False)),
                        detail=str(it.get("detail") or ""),
                    )
                )
            except Exception:
                continue
        out[str(map_key)] = lst
    return out


def find_nearest_extract(
    pois: list[TacticalPoi],
    world_x: float,
    world_z: float,
    *,
    prefer_pmc: bool = True,
) -> tuple[TacticalPoi, float] | None:
    """计算玩家当前位置到最近撤离点的水平距离（米）。"""
    role_kind = "pmc_extract" if prefer_pmc else "scav_extract"
    cands = [p for p in pois if p.kind == role_kind or (
        p.faction == "shared" and p.kind in ("pmc_extract", "scav_extract"))]
    if not cands:
        return None
    best_p: TacticalPoi | None = None
    best_d = float("inf")
    for p in cands:
        d = math.hypot(p.x - world_x, p.z - world_z)
        if d < best_d:
            best_d = d
            best_p = p
    return (best_p, best_d) if best_p is not None else None
