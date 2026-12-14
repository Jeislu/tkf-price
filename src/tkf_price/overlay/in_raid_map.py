"""100% 纯视觉/官方截屏合规的局内战术地图数据与坐标定位引擎。

安全边界说明：
- 仅解析《逃离塔科夫》游戏内置 `PrintScreen` 截屏功能在 `Documents/Escape from Tarkov/Screenshots`
  自动生成的官方文件名坐标（与 tarkov.dev / TarkovPilot 同款 100% 官方合规机制）；
- 零读内存、零 DLL 注入、零抓包、零读取 `%TEMP%` 缓存目录；
- 提供 10 大主图中文撤离点速查表、交互战术标点数据结构，以及适用于任意社区中文地图的两点相似变换校准算法。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

# BSG 官方截屏文件名格式：
# 2026-12-11[15-10]_123.45, 12.34, -456.78_0.00, 0.71, 0.00, 0.71_15.00 (0).png
_EFT_SCREENSHOT_COORD_RE = re.compile(
    r"_(?P<x>-?\d+(?:\.\d+)?),\s*(?P<y>-?\d+(?:\.\d+)?),\s*(?P<z>-?\d+(?:\.\d+)?)"
    r"_(?P<qx>-?\d+(?:\.\d+)?),\s*(?P<qy>-?\d+(?:\.\d+)?),\s*(?P<qz>-?\d+(?:\.\d+)?),\s*(?P<qw>-?\d+(?:\.\d+)?)",
)


@dataclass(frozen=True, slots=True)
class ScreenshotCoord:
    """从官方 PrtScr 截屏文件名解析出的玩家 3D 世界坐标与水平朝向。"""

    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float
    yaw_deg: float  # 0°=正北(+Z)，90°=正东(+X)，180°=正南(-Z)，270°=正西(-X)
    filename: str = ""


@dataclass(slots=True)
class TacticalMarker:
    """地图画布上的归一化战术标点（u, v ∈ [0, 1]，缩放与切小地图自动精准贴合）。"""

    u: float
    v: float
    kind: str  # "self" | "extract" | "quest" | "danger"
    label: str = ""


MARKER_STYLES: dict[str, tuple[str, str, str]] = {
    "self": ("当前位置", "#22C55E", "●"),
    "extract": ("撤离点", "#38BDF8", "◆"),
    "quest": ("任务目标", "#FACC15", "★"),
    "danger": ("危险/BOSS", "#EF4444", "▲"),
}


def quaternion_to_yaw_deg(qx: float, qy: float, qz: float, qw: float) -> float:
    """将 Unity 左手 Y-Up 四元数转换为罗盘水平偏航角（0°=+Z 正北，顺时针增加）。"""
    # Unity 前向向量 (0, 0, 1) 经四元数旋转后的水平分量 (fx, fz)
    fx = 2.0 * (qx * qz + qw * qy)
    fz = 1.0 - 2.0 * (qx * qx + qy * qy)
    if abs(fx) < 1e-8 and abs(fz) < 1e-8:
        return 0.0
    deg = math.degrees(math.atan2(fx, fz))
    return deg % 360.0


def parse_tarkov_screenshot_coords(filename: str) -> ScreenshotCoord | None:
    """解析塔科夫官方 PrtScr 截屏文件名中的世界坐标与朝向；非坐标截图返回 None。"""
    stem = Path(filename).name
    m = _EFT_SCREENSHOT_COORD_RE.search(stem)
    if not m:
        return None
    try:
        x = float(m.group("x"))
        y = float(m.group("y"))
        z = float(m.group("z"))
        qx = float(m.group("qx"))
        qy = float(m.group("qy"))
        qz = float(m.group("qz"))
        qw = float(m.group("qw"))
    except ValueError:
        return None
    yaw = quaternion_to_yaw_deg(qx, qy, qz, qw)
    return ScreenshotCoord(
        x=x,
        y=y,
        z=z,
        qx=qx,
        qy=qy,
        qz=qz,
        qw=qw,
        yaw_deg=yaw,
        filename=stem,
    )


@dataclass(frozen=True, slots=True)
class MapCalibration:
    """基于两点相似变换的世界坐标 (x, z) -> 地图归一化像素 (u, v) 校准参数。

    原理：Unity 世界坐标 (+X 东, +Z 北) 与图片像素坐标 (+u 右, +v 下) 仅差一次 Z 翻转；
    在等距像素归一化空间 `(u * aspect, v)`（其中 `aspect = img_w / img_h`）求解相似变换，
    可彻底消除 16:9 / 2:1 等非正方形社区中文地图的纵横比位移畸变与朝向角偏斜。
    """

    x1: float
    z1: float
    u1: float
    v1: float
    x2: float
    z2: float
    u2: float
    v2: float
    aspect: float = 1.0

    def _safe_aspect(self) -> float:
        try:
            asp = float(self.aspect)
            return asp if (math.isfinite(asp) and asp > 1e-4) else 1.0
        except Exception:
            return 1.0

    def _solve(self) -> tuple[float, float, float] | None:
        values = (self.x1, self.z1, self.x2, self.z2, self.u1, self.v1, self.u2, self.v2)
        if not all(math.isfinite(v) for v in values):
            return None
        if not all(0 <= v <= 1 for v in (self.u1, self.v1, self.u2, self.v2)):
            return None
        dx = self.x2 - self.x1
        dy = self.z1 - self.z2  # (-z2) - (-z1)
        denom = dx * dx + dy * dy
        if denom < 1.0:
            return None
        asp = self._safe_aspect()
        du_iso = (self.u2 - self.u1) * asp
        dv_iso = self.v2 - self.v1
        if math.hypot(du_iso, dv_iso) < 0.005:
            return None
        a = (dx * du_iso + dy * dv_iso) / denom
        b = (dx * dv_iso - dy * du_iso) / denom
        return a, b, asp

    def is_valid(self) -> bool:
        return self._solve() is not None

    def world_to_uv(self, world_x: float, world_z: float) -> tuple[float, float] | None:
        solved = self._solve()
        if solved is None:
            return None
        a, b, asp = solved
        dx = world_x - self.x1
        dy = self.z1 - world_z
        u_iso = self.u1 * asp + a * dx - b * dy
        v = self.v1 + b * dx + a * dy
        return float(u_iso / asp), float(v)

    def map_heading_deg(self, world_yaw_deg: float) -> float:
        """将罗盘世界朝向角转换为当前地图图片上的顺时针绘制角度（0°=图片正上方）。"""
        solved = self._solve()
        if solved is None:
            return world_yaw_deg % 360.0
        a, b, _asp = solved
        map_rot_deg = math.degrees(math.atan2(b, a))
        return (world_yaw_deg + map_rot_deg) % 360.0

    def to_dict(self) -> dict[str, float]:
        return {
            "x1": self.x1,
            "z1": self.z1,
            "u1": self.u1,
            "v1": self.v1,
            "x2": self.x2,
            "z2": self.z2,
            "u2": self.u2,
            "v2": self.v2,
            "aspect": self._safe_aspect(),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> MapCalibration | None:
        try:
            cal = cls(
                x1=float(raw["x1"]),
                z1=float(raw["z1"]),
                u1=float(raw["u1"]),
                v1=float(raw["v1"]),
                x2=float(raw["x2"]),
                z2=float(raw["z2"]),
                u2=float(raw["u2"]),
                v2=float(raw["v2"]),
                aspect=float(raw.get("aspect", 1.0)),
            )
            return cal if cal.is_valid() else None
        except Exception:
            return None


@dataclass(frozen=True, slots=True)
class MapHomographyCalibration:
    """四点透视单应性校准（专为 3D 斜视角社区地图设计，消除近大远小与轴向斜切畸变）。"""

    world_pts: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
    uv_pts: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
    aspect: float = 1.0

    def _matrix(self):
        import cv2
        import numpy as np

        src = np.array([[p[0], -p[1]] for p in self.world_pts], dtype=np.float32)
        dst = np.array([[p[0], p[1]] for p in self.uv_pts], dtype=np.float32)
        if src.shape != (4, 2) or dst.shape != (4, 2):
            return None
        if not np.all(np.isfinite(src)) or not np.all(np.isfinite(dst)) or np.any((dst < 0) | (dst > 1)):
            return None
        # Every triple must span area; duplicate/near-collinear anchors are unstable.
        from itertools import combinations

        for points, min_distance in ((src, 1.0), (dst, 0.005)):
            span = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), min_distance)
            for a, b in combinations(points, 2):
                if float(np.linalg.norm(a - b)) < min_distance:
                    return None
            for a, b, c in combinations(points, 3):
                ab, ac = b - a, c - a
                if abs(float(ab[0] * ac[1] - ab[1] * ac[0])) / (span * span) < 1e-4:
                    return None
        mat = cv2.getPerspectiveTransform(src, dst)
        if not np.all(np.isfinite(mat)) or abs(float(np.linalg.det(mat))) < 1e-12:
            return None
        return mat

    def is_valid(self) -> bool:
        try:
            mat = self._matrix()
            if mat is None:
                return False
            # 确认 4 点映射回自身误差极小，排除共线退化点
            for (wx, wz), (eu, ev) in zip(self.world_pts, self.uv_pts, strict=True):
                uv = self.world_to_uv(wx, wz)
                if uv is None or math.hypot(uv[0] - eu, uv[1] - ev) > 0.02:
                    return False
            return True
        except Exception:
            return False

    def world_to_uv(self, world_x: float, world_z: float) -> tuple[float, float] | None:
        try:
            mat = self._matrix()
            if mat is None:
                return None
            wx, wy = float(world_x), -float(world_z)
            denom = float(mat[2, 0] * wx + mat[2, 1] * wy + mat[2, 2])
            if abs(denom) < 1e-8:
                return None
            u = float(mat[0, 0] * wx + mat[0, 1] * wy + mat[0, 2]) / denom
            v = float(mat[1, 0] * wx + mat[1, 1] * wy + mat[1, 2]) / denom
            if not (math.isfinite(u) and math.isfinite(v)):
                return None
            return u, v
        except Exception:
            return None

    def map_heading_deg(self, world_yaw_deg: float, *, at_world: tuple[float, float] | None = None) -> float:
        """基于单应性局部微步导数估算 3D 透视图中当前位置的朝向角。"""
        base = at_world if at_world is not None else self.world_pts[0]
        p0 = self.world_to_uv(base[0], base[1])
        rad = math.radians(world_yaw_deg)
        p1 = self.world_to_uv(base[0] + math.sin(rad) * 5.0, base[1] + math.cos(rad) * 5.0)
        if p0 is None or p1 is None:
            return world_yaw_deg % 360.0
        asp = self.aspect if (math.isfinite(self.aspect) and self.aspect > 1e-4) else 1.0
        dx = (p1[0] - p0[0]) * asp
        dy = p1[1] - p0[1]
        if math.hypot(dx, dy) < 1e-8:
            return world_yaw_deg % 360.0
        return math.degrees(math.atan2(dx, -dy)) % 360.0

    def to_dict(self) -> dict:
        return {
            "kind": "homography4",
            "world_pts": [list(p) for p in self.world_pts],
            "uv_pts": [list(p) for p in self.uv_pts],
            "aspect": float(self.aspect),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> MapHomographyCalibration | None:
        try:
            if raw.get("kind") != "homography4":
                return None
            wpts = tuple((float(p[0]), float(p[1])) for p in raw["world_pts"])
            upts = tuple((float(p[0]), float(p[1])) for p in raw["uv_pts"])
            if len(wpts) != 4 or len(upts) != 4:
                return None
            cal = cls(
                world_pts=wpts,  # type: ignore[arg-type]
                uv_pts=upts,  # type: ignore[arg-type]
                aspect=float(raw.get("aspect", 1.0)),
            )
            return cal if cal.is_valid() else None
        except Exception:
            return None


def default_eft_screenshots_dir() -> Path:
    """返回 Windows 默认的《逃离塔科夫》官方截屏输出目录（自动兼容文档目录重定向与 OneDrive）。"""
    from tkf_price.config import resolve_documents_dir

    return resolve_documents_dir() / "Escape from Tarkov" / "Screenshots"


@dataclass(frozen=True, slots=True)
class MapExtractGuide:
    """单张主图的中文撤离点与战术要点速查档案。"""

    map_name: str
    pmc_always: tuple[str, ...]
    pmc_conditional: tuple[str, ...]
    scav_extracts: tuple[str, ...]
    tips: str


MAP_EXTRACTS_ZH: dict[str, MapExtractGuide] = {
    "中心区": MapExtractGuide(
        map_name="中心区 (Ground Zero)",
        pmc_always=("纳卡尼地下室楼梯", "艾美莉亚检查点"),
        pmc_conditional=(
            "警车撤离（需 5000 卢布）",
            "米拉大街（需发射绿色信号弹）",
            "合作撤离：Scav 检查站（PMC+Scav）",
        ),
        scav_extracts=("艾美莉亚检查点", "纳卡尼地下室楼梯", "Scav 检查站"),
        tips="20 级以上房会刷柯隆泰 BOSS 与高甲玩家；米拉大街绿信号弹需走到提示区向天发射再冲过路障。",
    ),
    "工厂": MapExtractGuide(
        map_name="工厂 (Factory)",
        pmc_always=("3 号门（常驻，小心蹲点）",),
        pmc_conditional=(
            "0 号门（需工厂出口钥匙）",
            "地窖（需工厂出口钥匙）",
            "医疗帐篷门（需工厂出口钥匙）",
        ),
        scav_extracts=("3 号门", "摄像头掩体门", "办公室窗户"),
        tips="务必常备一把工厂出口钥匙防 3 号门老六；注意大锤 BOSS 塔吉拉高频刷新，室内优先穿甲/修脚弹。",
    ),
    "海关": MapExtractGuide(
        map_name="海关 (Customs)",
        pmc_always=("ZB-1011（东侧常驻）", "十字路口 / 拖车停车场（西侧常驻）"),
        pmc_conditional=(
            "宿舍车撤（需 5000 卢布，有车才亮）",
            "ZB-1012（亮灯可撤）",
            "旧加油站（冒绿烟可撤）",
            "走私者的小船（有篝火可撤）",
            "ZB-013（需工厂钥匙 + 工业区拉电闸）",
        ),
        scav_extracts=("旧路门", "工厂远角", "行政门", "军事基地检查点", "旧加油站"),
        tips="拉电闸开 ZB-013 位于仓库 4 号楼内；宿舍二/三楼高危交战区，注意雷萨拉男团与邪教徒（夜图）。",
    ),
    "森林": MapExtractGuide(
        map_name="森林 (Woods)",
        pmc_always=("边陲（东侧常驻）", "UN 路障（东侧）", "郊区（西侧常驻）"),
        pmc_conditional=(
            "桥头车撤（需 5000 卢布，东北角）",
            "北部 UN 路障 / RUAF 路障",
            "ZB-014（需 ZB-014 钥匙且冒绿烟）",
            "ZB-016（冒绿烟可撤）",
            "友谊工厂大门（PMC+Scav 合作）",
        ),
        scav_extracts=("边陲", "Scav 地堡", "Scav 桥", "东部岩石", "老车站", "山间秘藏"),
        tips="切勿越过红色雷区牌与狙击手边界线！可乘坐 BTR 装甲车花钱送物资回仓或安全转移。",
    ),
    "海岸线": MapExtractGuide(
        map_name="海岸线 (Shoreline)",
        pmc_always=("通往灯塔之路（西北常驻）", "隧道（西南常驻）", "通往海关之路（东南常驻）"),
        pmc_conditional=(
            "码头小船（无明显灯标，走到底看倒计时）",
            "铁路桥（东北）",
            "攀登者小径（需红叛军冰镐 + 伞绳 + 不穿护甲）",
            "北部围墙车撤（需 5000 卢布）",
        ),
        scav_extracts=("通往灯塔之路", "毁坏的公路", "灯塔", "行政地下室", "海关旧路"),
        tips="疗养院东/西楼为核心红卡与钥匙房区；注意萨尼塔男团在别墅、码头与疗养院刷新。",
    ),
    "立交桥": MapExtractGuide(
        map_name="立交桥 (Interchange)",
        pmc_always=("铁路撤离点（西北）", "艾美莉亚检查点（东南）"),
        pmc_conditional=(
            "发电站车撤（需 5000 卢布，东北角）",
            "安全屋撤离（需刷 11SR 钥匙卡 + 发电站拉闸）",
            "无背包孔洞（中部围墙，丢背包可撤）",
            "Scav 营地（PMC+Scav 合作）",
        ),
        scav_extracts=("铁路撤离点", "艾美莉亚检查点"),
        tips="艾美莉亚与铁路均为高危蹲点撤离区，建议提前排查草丛与货车；小心基拉在商场一二楼随机游走。",
    ),
    "储备站": MapExtractGuide(
        map_name="储备站 (Reserve)",
        pmc_always=(),
        pmc_conditional=(
            "悬崖下降（需红叛军冰镐 + 伞绳 + 不穿甲，最稳推荐！）",
            "D-2 地下撤离（需地下电源拉闸后开大门，警惕老六）",
            "下水道井盖（不带背包）",
            "隐士地堡门（需拉防空警报后限时撤离）",
            "装甲列车（战局中后期进站发车）",
            "Scav 领地（PMC+Scav 合作）",
        ),
        scav_extracts=("加热管", "围墙破洞", "CP 围栏", "装甲列车", "地堡门"),
        tips="PMC 几乎没有无条件白嫖撤离点！强烈建议带红叛军冰镐+伞绳走天文台悬崖下降，或拉电走 D-2。",
    ),
    "灯塔": MapExtractGuide(
        map_name="灯塔 (Lighthouse)",
        pmc_always=("南部公路（最南常驻）", "北部检查站（最北）", "通往海岸线之路（东北）"),
        pmc_conditional=(
            "北部公路车撤（需 5000 卢布，污水处理厂外）",
            "山间小道（需红叛军冰镐 + 伞绳 + 不穿甲）",
            "侧面隧道（PMC+Scav 合作）",
        ),
        scav_extracts=("工业区大门", "南部公路滑坡", "石窟藏身处", "通往海岸线之路"),
        tips="污水处理厂屋顶与机枪位驻守强力肉鸽（USEC 叛军），BEAR 阵营更易被远距离锁定，务必按清点路线推进。",
    ),
    "实验室": MapExtractGuide(
        map_name="实验室 (The Lab)",
        pmc_always=(),
        pmc_conditional=(
            "主电梯（拉总电源后按电梯按钮）",
            "医疗区电梯（拉闸后呼叫，极易刷 Raider）",
            "货物电梯（拉闸后呼叫）",
            "停车场大门 / 机库大门（按控台开关，高概率刷 Raider）",
            "污水管道（最隐蔽单人常用，拉阀排水后即可撤）",
            "通风井（不带背包）",
        ),
        scav_extracts=("实验室无玩家 Scav 入口",),
        tips="全图均为按钮触发撤离且会惊动 Raider 突击队；撤离前先清周边脚步，污水管道与医疗电梯最常用。",
    ),
    "塔科夫街区": MapExtractGuide(
        map_name="塔科夫街区 (Streets of Tarkov)",
        pmc_always=("受损的房屋", "崩溃的起重机", "庭院（冒绿烟）", "下水道河"),
        pmc_conditional=(
            "普里莫斯基大道出租车（需 5000 卢布）",
            "克里莫夫大街（需绿色信号弹防狙击手！）",
            "疏散区 / 电影院地下室",
            "松木酒店合作撤离（PMC+Scav）",
            "Expo 检查站",
        ),
        scav_extracts=("通风井", "地下室下降", "疏散区", "受损的房屋", "拱门"),
        tips="街区物资极富但地形复杂：雷克萨斯车行刷卡班 BOSS 与雷区，克里莫夫大街务必等绿信号弹升空再过马路！",
    ),
}


def get_extract_guide(category_name: str) -> MapExtractGuide | None:
    """按地图分类名返回中文撤离点速查指南。"""
    return MAP_EXTRACTS_ZH.get((category_name or "").strip())
