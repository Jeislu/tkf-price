"""物品图标异步下载、精确占格推导与分通道前景掩码 ZNCC 视觉特征索引 (v2)。

v2 特征设计（彻底修复旧版 Lab 通道混拼导致暗灰空格虚高问题）：
1. 亮度通道 L 独立前景加权 ZNCC（消除 L≈0.15 与 a,b≈0.50 直流偏置伪相关）
2. 边缘梯度 Sobel 独立轮廓加权 ZNCC（前景掩码外扩 1px 捕捉物体剪影，且透明图合成在塔科夫暗灰底色上）
3. 中性灰中心化色度 (a*, b*) 加权 RBF 相似度（精准区分金/银、红/蓝/绿卡、不同品牌香烟，且对空平格受结构分门控）
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

from tkf_price import __version__
from tkf_price.models import ItemRecord

logger = logging.getLogger(__name__)

# 每个网格单元归一化像素边长（1x1 -> 24x24, 2x1 -> 48x24）
CELL_NORM_PX = 24
MAX_NORM_SIDE = 144
# 塔科夫 1080p 标准格距（base-image.webp 尺寸严格符合 63*cols+1 x 63*rows+1）
TARKOV_BASE_CELL_PX = 63.0
# 塔科夫游戏内网格典型暗灰底色 (BGR)，用于透明图标合成以对齐实机边缘梯度
TARKOV_CELL_BG_BGR = np.array([36.0, 39.0, 42.0], dtype=np.float32)
# 同视觉外观家族判定阈值（仅标记外观几乎一模一样的真孪生体如钥匙/弹药/同模针剂）
VISUAL_TWIN_THRESHOLD = 0.935
VISIBLE_MIN_SCORE = 0.83
VISIBLE_MIN_MARGIN = 0.12


def infer_grid_dims_from_image(img_w: int, img_h: int, slots_hint: int = 0) -> tuple[int, int]:
    """根据 tarkov.dev 官方 base-image.webp 像素尺寸反推 (cols, rows)。"""
    cols = max(1, int(round((img_w - 1) / TARKOV_BASE_CELL_PX)))
    rows = max(1, int(round((img_h - 1) / TARKOV_BASE_CELL_PX)))
    if slots_hint > 0 and cols * rows != slots_hint:
        if slots_hint == 1 and img_w == img_h:
            return 1, 1
    return cols, rows


def normalized_size_for_grid(cols: int, rows: int) -> tuple[int, int]:
    """返回指定占格尺寸 (cols, rows) 对应的标准模板宽高 (tw, th)。"""
    tw = cols * CELL_NORM_PX
    th = rows * CELL_NORM_PX
    max_side = max(tw, th)
    if max_side > MAX_NORM_SIDE:
        scale = MAX_NORM_SIDE / max_side
        tw = max(12, int(round(tw * scale)))
        th = max(12, int(round(th * scale)))
    return tw, th


def build_corner_suppression_mask(tw: int, th: int) -> np.ndarray:
    """生成四角文字/角标降权掩码（避开右上角简称与右下角数量/耐久/对勾）。"""
    mask = np.ones((th, tw), dtype=np.float32)
    if th >= 8 and tw >= 8:
        mask[0, :] = 0.15
        mask[-1, :] = 0.15
        mask[:, 0] = 0.15
        mask[:, -1] = 0.15

    # 右上角简称区域降权
    tr_y = max(2, int(round(th * 0.26)))
    tr_x = max(2, int(round(tw * 0.56)))
    mask[:tr_y, tr_x:] *= 0.18

    # 右下角堆叠数量 / 耐久 / 带出勾区域降权
    br_y = max(2, int(round(th * 0.72)))
    br_x = max(2, int(round(tw * 0.60)))
    mask[br_y:, br_x:] *= 0.22

    # 左下角少量状态标微降权
    bl_y = max(2, int(round(th * 0.78)))
    bl_x = max(2, int(round(tw * 0.28)))
    mask[bl_y:, :bl_x] *= 0.60
    return mask


def extract_query_features(
    bgr_crop: np.ndarray,
    tw: int,
    th: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从游戏截图裁剪块提取正交三通道特征：(L_vec, ab_centered_vec, grad_vec)。"""
    resized = cv2.resize(bgr_crop, (tw, th), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    l_vec = lab[:, :, 0].reshape(-1)
    ab_vec = (lab[:, :, 1:3] - 0.5).reshape(-1)  # 0.0 表示纯中性灰

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_vec = cv2.magnitude(gx, gy).reshape(-1)
    return l_vec, ab_vec, grad_vec


def extract_fg_color_stats(
    bgr: np.ndarray,
    alpha: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, float] | None:
    """提取中心前景的绝对 (L, a, b, S, V_p90, fg_w_ratio) 统计量（下采样 <=48px，单次 <0.08ms）。"""
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    if h < 12 or w < 12:
        return None
    max_side = max(h, w)
    if max_side > 48:
        sc = 48.0 / float(max_side)
        nw = max(12, int(round(w * sc)))
        nh = max(12, int(round(h * sc)))
        bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, nw
    y0, y1 = int(round(h * 0.18)), max(int(round(h * 0.18)) + 4, int(round(h * 0.85)))
    x0, x1 = int(round(w * 0.10)), max(int(round(w * 0.10)) + 4, int(round(w * 0.88)))
    roi = bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    if alpha is not None:
        mask = alpha[y0:y1, x0:x1] > 40
    else:
        bg = np.array([36.0, 39.0, 42.0], dtype=np.float32)
        diff = np.linalg.norm(roi.astype(np.float32) - bg, axis=2)
        mask = diff > 14.0
    if int(np.count_nonzero(mask)) < 8:
        mask = np.ones(roi.shape[:2], dtype=bool)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(np.float32)
    fg_lab = lab[mask]
    fg_hsv = hsv[mask]
    _, xs = np.where(mask)
    fg_w_ratio = float(xs.max() - xs.min() + 1) / float(max(1, roi.shape[1])) if len(xs) else 1.0
    return (
        float(fg_lab[:, 0].mean()),
        float(fg_lab[:, 1].mean()),
        float(fg_lab[:, 2].mean()),
        float(fg_hsv[:, 1].mean()),
        float(np.percentile(fg_hsv[:, 2], 90)),
        fg_w_ratio,
    )


def _extract_icon_fg_stats_pair(rgba: np.ndarray) -> np.ndarray:
    """从透明 RGBA 官方图标预计算 (portrait=False, portrait=True) 两态前景绝对色度统计 (2, 6)。"""
    out = np.full((2, 6), np.nan, dtype=np.float32)
    if rgba is None or rgba.size == 0 or rgba.ndim != 3 or rgba.shape[2] < 4:
        return out
    ibgr = np.ascontiguousarray(rgba[:, :, :3][:, :, ::-1])
    ialpha = np.ascontiguousarray(rgba[:, :, 3])
    is_native_portrait = ibgr.shape[1] < ibgr.shape[0]
    for p_idx, portrait in enumerate((False, True)):
        cur_bgr, cur_alpha = ibgr, ialpha
        if portrait != is_native_portrait:
            cur_bgr = cv2.rotate(cur_bgr, cv2.ROTATE_90_CLOCKWISE)
            cur_alpha = cv2.rotate(cur_alpha, cv2.ROTATE_90_CLOCKWISE)
        st = extract_fg_color_stats(cur_bgr, cur_alpha)
        if st is not None:
            out[p_idx] = np.array(st, dtype=np.float32)
    return out


def _composite_rgba_on_tarkov_bg(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将透明 RGBA 物品图标合成到塔科夫暗灰格底色上，返回 (bgr_uint8, alpha_f32)。"""
    bgr_fg = rgba[:, :, :3][:, :, ::-1].astype(np.float32)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    a3 = alpha[:, :, None]
    comp = bgr_fg * a3 + TARKOV_CELL_BG_BGR[None, None, :] * (1.0 - a3)
    return np.clip(comp, 0.0, 255.0).astype(np.uint8), alpha


def _extract_template_from_rgba(
    rgba: np.ndarray,
    tw: int,
    th: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """从透明 RGBA 模板图计算三通道前景加权预归一化向量。

    返回 (a_l, p_l, w_ab, a_g, p_g, ab_norm2, raw_l, raw_ab, raw_g)。
    """
    comp_bgr, alpha = _composite_rgba_on_tarkov_bg(rgba)
    comp_r = cv2.resize(comp_bgr, (tw, th), interpolation=cv2.INTER_AREA)
    alpha_r = cv2.resize(alpha, (tw, th), interpolation=cv2.INTER_AREA)

    corner = build_corner_suppression_mask(tw, th)
    fg_bin = (alpha_r > 0.25).astype(np.float32)
    # 赋予透明留白区 0.15 的负空间权重（前景 6:1 占优），防止极小 15% 面积配件模板忽略满格物品的其余 85% 画面而刷出假高分！
    fg_interior = (0.15 + 0.85 * np.where(alpha_r > 0.25, alpha_r, 0.0)).astype(np.float32) * corner
    if float(fg_interior.sum()) < 4.0:
        fg_interior = corner.copy()

    # 轮廓通道外扩 1px，完整覆盖物体与格底之间的外轮廓梯度
    fg_dilated = cv2.dilate(fg_bin, np.ones((3, 3), dtype=np.uint8), iterations=1)
    fg_edge = np.maximum(fg_interior, fg_dilated * 0.85 * corner)
    if float(fg_edge.sum()) < 4.0:
        fg_edge = corner.copy()

    p_l = (fg_interior / float(fg_interior.sum())).reshape(-1).astype(np.float32)
    p_g = (fg_edge / float(fg_edge.sum())).reshape(-1).astype(np.float32)
    p_ab = np.repeat(p_l, 2).astype(np.float32)

    l_vec, ab_vec, grad_vec = extract_query_features(comp_r, tw, th)

    # 1. 亮度通道 L 预归一化
    mu_l = float(np.dot(p_l, l_vec))
    l_c = l_vec - mu_l
    std_l = float(np.sqrt(max(float(np.dot(p_l, l_c * l_c)), 2e-4)))
    a_l = (p_l * (l_c / std_l)).astype(np.float32)

    # 2. 边缘梯度通道预归一化
    mu_g = float(np.dot(p_g, grad_vec))
    g_c = grad_vec - mu_g
    std_g = float(np.sqrt(max(float(np.dot(p_g, g_c * g_c)), 2e-4)))
    a_g = (p_g * (g_c / std_g)).astype(np.float32)

    # 3. 中性灰中心化色度通道预计算（用于快速矩阵 L2 RBF 距离）
    w_ab = (p_ab * ab_vec).astype(np.float32)
    ab_norm2 = float(np.dot(p_ab, ab_vec * ab_vec))

    return a_l, p_l, w_ab, a_g, p_g, ab_norm2, l_vec, ab_vec, grad_vec


@dataclass
class VisualCandidate:
    uid: str
    score: float
    color_score: float
    edge_score: float
    rotated: bool
    has_visual_twin: bool
    twin_uids: list[str]


@dataclass
class BucketData:
    cols: int
    rows: int
    tw: int
    th: int
    uids: list[str]
    a_l: np.ndarray  # (N, D)
    p_l: np.ndarray  # (N, D)
    w_ab: np.ndarray  # (N, 2D)
    ab_norm2: np.ndarray  # (N,)
    a_g: np.ndarray  # (N, D)
    p_g: np.ndarray  # (N, D)
    has_twin: np.ndarray  # (N,) bool
    twin_map: dict[str, list[str]]
    fg_stats: np.ndarray | None = None  # 可选预计算前景绝对色度统计 (N, 2, 6) float32，向下兼容旧 .npz


def _visible_correlation(
    a: np.ndarray, p: np.ndarray, q: np.ndarray, pixels: np.ndarray,
) -> np.ndarray:
    """按可见区域重新计算模板和查询的加权零均值相关系数。"""
    weights = p[:, pixels]
    t = a[:, pixels] / np.maximum(weights, 1e-12)
    total = weights.sum(axis=1, keepdims=True)
    weights = weights / np.maximum(total, 1e-12)
    t -= (weights * t).sum(axis=1, keepdims=True)
    x = q[pixels] - (weights * q[pixels]).sum(axis=1, keepdims=True)
    vt = (weights * t * t).sum(axis=1)
    vx = (weights * x * x).sum(axis=1)
    cov = (weights * t * x).sum(axis=1)
    # 模板已按全图标准差缩放，只排除数值退化；可见纹理强度以原尺度的截图为准。
    valid = (vt > 1e-7) & (vx >= 0.0007)
    return np.where(valid, np.clip(cov / np.sqrt(np.maximum(vt * vx, 1e-12)), -1, 1), 0.0)


class IconIndex:
    """运行时加载的只读视觉索引，支持毫秒级三通道 BLAS SGEMM 前景匹配。"""

    def __init__(self, buckets: dict[tuple[int, int], BucketData]) -> None:
        self.buckets = buckets
        self._identical_icon_groups: dict[tuple[int, int], dict[str, tuple[str, ...]]] = {}
        self._fg_stats_by_uid: dict[str, np.ndarray] = {}
        for bucket in buckets.values():
            if bucket.fg_stats is None or bucket.fg_stats.shape[0] != len(bucket.uids):
                continue
            for idx, uid in enumerate(bucket.uids):
                if uid not in self._fg_stats_by_uid:
                    self._fg_stats_by_uid[uid] = bucket.fg_stats[idx]

    @property
    def total_indexed(self) -> int:
        return sum(len(b.uids) for b in self.buckets.values())

    @property
    def has_fg_color_stats(self) -> bool:
        return bool(self._fg_stats_by_uid)

    def get_fg_color_stats(
        self,
        uid: str,
        portrait: bool,
    ) -> tuple[float, float, float, float, float, float] | None:
        """O(1) 内存查询预计算前景绝对色度统计（零磁盘读 PNG/WebP，旧索引缺失时返回 None 由调用方平滑回退）。"""
        arr = self._fg_stats_by_uid.get(uid)
        if arr is None or arr.shape != (2, 6):
            return None
        row = arr[1 if portrait else 0]
        if not np.all(np.isfinite(row)):
            return None
        return (
            float(row[0]),
            float(row[1]),
            float(row[2]),
            float(row[3]),
            float(row[4]),
            float(row[5]),
        )

    @classmethod
    def load(cls, index_path: Path) -> IconIndex:
        if not index_path.exists():
            return cls({})

        try:
            with np.load(index_path, allow_pickle=False) as data:
                manifest = json.loads(str(data["manifest_json"].item()))
                version = int(manifest.get("version", 1))
                if version < 2:
                    logger.warning(
                        "检测到旧版视觉索引 v%d (%s)，请运行 `tkf-sync` 重建 v2 索引以启用高精度匹配",
                        version,
                        index_path,
                    )
                    return cls({})

                buckets: dict[tuple[int, int], BucketData] = {}
                for key_str, meta in manifest["buckets"].items():
                    cols = int(meta["cols"])
                    rows = int(meta["rows"])
                    tw = int(meta["tw"])
                    th = int(meta["th"])
                    uids = list(meta["uids"])
                    twin_map = {str(k): list(v) for k, v in meta.get("twin_map", {}).items()}
                    fg_key = f"{key_str}_fg_stats"
                    fg_stats_arr = (
                        np.array(data[fg_key], dtype=np.float32, copy=True)
                        if fg_key in data.files
                        else None
                    )
                    buckets[(cols, rows)] = BucketData(
                        cols=cols,
                        rows=rows,
                        tw=tw,
                        th=th,
                        uids=uids,
                        a_l=np.array(data[f"{key_str}_a_l"], dtype=np.float32, copy=True),
                        p_l=np.array(data[f"{key_str}_p_l"], dtype=np.float32, copy=True),
                        w_ab=np.array(data[f"{key_str}_w_ab"], dtype=np.float32, copy=True),
                        ab_norm2=np.array(data[f"{key_str}_ab_norm2"], dtype=np.float32, copy=True),
                        a_g=np.array(data[f"{key_str}_a_g"], dtype=np.float32, copy=True),
                        p_g=np.array(data[f"{key_str}_p_g"], dtype=np.float32, copy=True),
                        has_twin=np.array(data[f"{key_str}_has_twin"], dtype=bool, copy=True),
                        twin_map=twin_map,
                        fg_stats=fg_stats_arr,
                    )
                return cls(buckets)
        except Exception as exc:
            logger.warning("加载像素视觉索引失败 (%s)，将降级为空索引: %s", index_path, exc)
            return cls({})

    @staticmethod
    def _combine_scores(
        l_zncc: np.ndarray,
        g_zncc: np.ndarray,
        color_sim: np.ndarray,
    ) -> np.ndarray:
        """融合亮度结构、轮廓边缘与色度相似度（受结构分门控，杜绝纯色空格虚高）。"""
        struct = 0.52 * l_zncc + 0.48 * g_zncc
        gate = np.clip(struct + 0.22, 0.0, 1.0)
        return 0.78 * struct + 0.22 * (color_sim * gate)

    def _score_bucket_batch(
        self,
        bucket: BucketData,
        bgr_crops: list[np.ndarray],
        rotated: bool,
        top_k: int,
    ) -> list[list[VisualCandidate]]:
        """批量 BLAS SGEMM 三通道前景加权打分。"""
        if not bgr_crops:
            return []
        ls: list[np.ndarray] = []
        abs_list: list[np.ndarray] = []
        grads: list[np.ndarray] = []
        for crop in bgr_crops:
            l_q, ab_q, grad_q = extract_query_features(crop, bucket.tw, bucket.th)
            ls.append(l_q)
            abs_list.append(ab_q)
            grads.append(grad_q)

        q_l = np.stack(ls, axis=1).astype(np.float32)  # (D, B)
        q_ab = np.stack(abs_list, axis=1).astype(np.float32)  # (2D, B)
        q_g = np.stack(grads, axis=1).astype(np.float32)  # (D, B)

        # 1. 亮度通道 L 前景 ZNCC（方差下限 0.0020：平坦空格自动趋近 0）
        mu_q_l = bucket.p_l @ q_l
        std_q_l = np.sqrt(np.maximum(bucket.p_l @ (q_l * q_l) - mu_q_l * mu_q_l, 0.0020))
        l_zncc = np.clip((bucket.a_l @ q_l) / std_q_l, -1.0, 1.0)  # (N, B)

        # 2. 轮廓梯度通道 Sobel 前景 ZNCC
        mu_q_g = bucket.p_g @ q_g
        std_q_g = np.sqrt(np.maximum(bucket.p_g @ (q_g * q_g) - mu_q_g * mu_q_g, 0.0012))
        g_zncc = np.clip((bucket.a_g @ q_g) / std_q_g, -1.0, 1.0)  # (N, B)

        # 3. 色度 (a*, b*) 加权 L2 RBF 相似度
        q_ab_sq = q_ab[0::2, :] ** 2 + q_ab[1::2, :] ** 2  # (D, B)
        d_ab2 = bucket.ab_norm2[:, None] + (bucket.p_l @ q_ab_sq) - 2.0 * (bucket.w_ab @ q_ab)
        color_sim = np.exp(-32.0 * np.maximum(d_ab2, 0.0))  # (N, B)

        combined = self._combine_scores(l_zncc, g_zncc, color_sim)  # (N, B)
        n = len(bucket.uids)
        k = min(top_k, n)

        results: list[list[VisualCandidate]] = []
        for col_idx in range(len(bgr_crops)):
            scores = combined[:, col_idx]
            if k <= 0:
                results.append([])
                continue
            if k < n:
                idxs = np.argpartition(scores, -k)[-k:]
                idxs = idxs[np.argsort(scores[idxs])[::-1]]
            else:
                idxs = np.argsort(scores)[::-1]

            row_out: list[VisualCandidate] = []
            for idx in idxs:
                i = int(idx)
                uid = bucket.uids[i]
                row_out.append(
                    VisualCandidate(
                        uid=uid,
                        score=float(scores[i]),
                        color_score=float(color_sim[i, col_idx]),
                        edge_score=float(g_zncc[i, col_idx]),
                        rotated=rotated,
                        has_visual_twin=bool(bucket.has_twin[i]),
                        twin_uids=bucket.twin_map.get(uid, [uid]),
                    )
                )
            results.append(row_out)
        return results

    @staticmethod
    def _build_shifted_variants(bgr_crop: np.ndarray, cols: int, rows: int) -> list[np.ndarray]:
        """生成带内边距裁剪的 5 点微位移视图，对齐塔科夫格内留白并抵抗 ±3px 格线抖动。"""
        h, w = bgr_crop.shape[:2]
        if h < 16 or w < 16:
            return [bgr_crop]
        cell_w = w / max(1, cols)
        cell_h = h / max(1, rows)
        in_x = max(1, int(round(cell_w * 0.045)))
        in_y = max(1, int(round(cell_h * 0.045)))
        sx = max(1, int(round(cell_w * 0.045)))
        sy = max(1, int(round(cell_h * 0.045)))

        # 包含原始无裁剪视图（对齐满格箱子）+ 多点带留白微位移视图（含向下 2*sy 以兼容胸挂内缩子口袋）
        offsets = [(0, 0), (-sx, 0), (sx, 0), (0, -sy), (0, sy), (0, 2 * sy)]
        out: list[np.ndarray] = [bgr_crop]
        for ox, oy in offsets:
            x0 = max(0, min(w - 8, in_x + ox))
            y0 = max(0, min(h - 8, in_y + oy))
            x1 = max(x0 + 8, min(w, w - in_x + ox))
            y1 = max(y0 + 8, min(h, h - in_y + oy))
            out.append(bgr_crop[y0:y1, x0:x1])
        return out

    def match_batch(
        self,
        items: list[tuple[np.ndarray, int, int]],
        top_k: int = 8,
        check_rotation: bool = True,
        multi_shift: bool = True,
    ) -> list[list[VisualCandidate]]:
        """按 (cols, rows) 自动分批执行 BLAS SGEMM 匹配（含 5 点微位移对齐，方格跳过无效 90° 旋转）。"""
        if not items:
            return []
        merged_per_idx: list[dict[str, VisualCandidate]] = [{} for _ in items]

        groups: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = defaultdict(list)
        for idx, (crop, cols, rows) in enumerate(items):
            if multi_shift:
                for variant in self._build_shifted_variants(crop, cols, rows):
                    groups[(cols, rows)].append((idx, variant))
            else:
                groups[(cols, rows)].append((idx, crop))

        for (cols, rows), group in groups.items():
            idxs = [g[0] for g in group]
            crops = [g[1] for g in group]

            b_same = self.buckets.get((cols, rows))
            if b_same is not None:
                batch_cands = self._score_bucket_batch(b_same, crops, rotated=False, top_k=top_k)
                for orig_idx, cands in zip(idxs, batch_cands, strict=True):
                    d = merged_per_idx[orig_idx]
                    for c in cands:
                        prev = d.get(c.uid)
                        if prev is None or c.score > prev.score:
                            d[c.uid] = c

            # 塔科夫中只有非正方形物品 (cols != rows) 才能按 R 旋转 90°；跳过方格旋转可提速 2 倍并杜绝斜向物品误匹配
            if check_rotation and cols != rows:
                b_rot = self.buckets.get((rows, cols))
                if b_rot is not None:
                    rot_crops = [cv2.rotate(c, cv2.ROTATE_90_COUNTERCLOCKWISE) for c in crops]
                    batch_cands = self._score_bucket_batch(
                        b_rot, rot_crops, rotated=True, top_k=top_k
                    )
                    for orig_idx, cands in zip(idxs, batch_cands, strict=True):
                        d = merged_per_idx[orig_idx]
                        for c in cands:
                            prev = d.get(c.uid)
                            if prev is None or c.score > prev.score:
                                d[c.uid] = c

        return [
            sorted(d.values(), key=lambda x: x.score, reverse=True)[:top_k]
            for d in merged_per_idx
        ]

    def match(
        self,
        bgr_crop: np.ndarray,
        cols: int,
        rows: int,
        top_k: int = 8,
        check_rotation: bool = True,
    ) -> list[VisualCandidate]:
        """在对应占格分桶中检索最相似物品，自动处理塔科夫非方格 90° 旋转物品。"""
        return self.match_batch(
            [(bgr_crop, cols, rows)],
            top_k=top_k,
            check_rotation=check_rotation,
        )[0]

    def match_visible(
        self, visible: np.ndarray, cols: int, rows: int, full_height: int, *, clipped_top: bool,
    ) -> list[VisualCandidate]:
        """把可见部分放回原占格，按可见像素重新归一化模板与观测，避免将半格拉伸到整格。"""
        h, w = visible.shape[:2]
        if min(w, h) < 16 or not h < full_height <= 3 * w or cols < 1 or rows < 1:
            return []
        canvas = np.empty((full_height, w, 3), dtype=np.uint8)
        canvas[:] = TARKOV_CELL_BG_BGR
        start = full_height - h if clipped_top else 0
        canvas[start:start + h] = visible
        ranked: list[tuple[VisualCandidate, bool]] = []
        for rotated in (False, True):
            if rotated and rows == cols:
                continue
            bucket = self.buckets.get((rows, cols) if rotated else (cols, rows))
            if bucket is None or not bucket.uids:
                continue
            obs = cv2.rotate(canvas, cv2.ROTATE_90_COUNTERCLOCKWISE) if rotated else canvas
            luma, chroma, gradient = extract_query_features(obs, bucket.tw, bucket.th)
            # 避开截口两侧的缩放混色和 Sobel 边缘；旋转还原后，纵轴变为横轴。
            extent = bucket.tw if rotated else bucket.th
            axis = np.arange(extent)
            band = (axis >= int(np.ceil(start * extent / full_height)) + 1) & (
                axis < int((start + h) * extent / full_height) - 1
            )
            pixels = np.flatnonzero(np.broadcast_to(band if rotated else band[:, None], (bucket.th, bucket.tw)))
            if pixels.size < 64:
                continue
            # 索引中 a = p * (模板 - 全图均值) / 全图标准差。去权重后再求局部相关，
            # 全局仿射变换抵消，既不用重建索引，也不用在 F2 逐格读图标文件。
            l_score = _visible_correlation(bucket.a_l, bucket.p_l, luma, pixels)
            # 用所有可见亮度计算上界。即使轮廓和色度都是满分仍不能影响拒识的，
            # 才省去这两项；不按初筛名次截断，所有可能造成歧义的候选均参与复核。
            perfect = np.ones_like(l_score)
            upper = self._combine_scores(l_score, perfect, perfect)
            idx = np.flatnonzero(upper >= VISIBLE_MIN_SCORE - VISIBLE_MIN_MARGIN)
            if idx.size < 2:
                idx = np.argsort(upper)[-2:]
            g_score = _visible_correlation(bucket.a_g[idx], bucket.p_g[idx], gradient, pixels)
            p = bucket.p_l[idx][:, pixels, None]
            ab = bucket.w_ab[idx].reshape(len(idx), -1, 2)[:, pixels]
            diff = ab / np.maximum(p, 1e-12) - chroma.reshape(-1, 2)[pixels]
            support = p.sum(axis=(1, 2))
            dist = (diff * diff * p).sum(axis=(1, 2)) / np.maximum(support, 1e-12)
            color = np.exp(-32.0 * dist)
            scores = self._combine_scores(l_score[idx], g_score, color)
            # 最后保留每个方向的前两名。
            # 可见前景不足可以阻止第一名贴价，不能借此压低竞争者的分数、制造假领先。
            for j in np.argsort(scores)[-2:]:
                row = int(idx[j])
                uid = bucket.uids[row]
                candidate = VisualCandidate(
                    uid, float(scores[j]), float(color[j]), float(g_score[j]),
                    rotated, bool(bucket.has_twin[row]), bucket.twin_map.get(uid, [uid]),
                )
                enough = support[j] >= 0.30 and bucket.p_g[row, pixels].sum() >= 0.30
                ranked.append((candidate, bool(enough)))
        ranked.sort(key=lambda pair: pair[0].score, reverse=True)
        return [c for c, _ in ranked] if ranked and ranked[0][1] else []

    def score_specific_uids(
        self,
        bgr_crop: np.ndarray,
        cols: int,
        rows: int,
        uids: list[str],
    ) -> dict[str, float]:
        """针对简称 OCR 命中的特定 UID 列表，精确计算其微位移对齐后的三通道视觉得分。"""
        if not uids:
            return {}
        uid_set = set(uids)
        scores: dict[str, float] = {}
        variants = self._build_shifted_variants(bgr_crop, cols, rows)

        def _eval_bucket(bucket: BucketData | None, crops: list[np.ndarray]) -> None:
            if bucket is None or not crops:
                return
            hit_idxs = [i for i, u in enumerate(bucket.uids) if u in uid_set]
            if not hit_idxs:
                return
            a_l = bucket.a_l[hit_idxs]
            p_l = bucket.p_l[hit_idxs]
            w_ab = bucket.w_ab[hit_idxs]
            ab_n2 = bucket.ab_norm2[hit_idxs]
            a_g = bucket.a_g[hit_idxs]
            p_g = bucket.p_g[hit_idxs]

            ls, abs_l, gs = [], [], []
            for crop in crops:
                lq, abq, gq = extract_query_features(crop, bucket.tw, bucket.th)
                ls.append(lq)
                abs_l.append(abq)
                gs.append(gq)
            q_l = np.stack(ls, axis=1).astype(np.float32)
            q_ab = np.stack(abs_l, axis=1).astype(np.float32)
            q_g = np.stack(gs, axis=1).astype(np.float32)

            mu_l = p_l @ q_l
            std_l = np.sqrt(np.maximum(p_l @ (q_l * q_l) - mu_l * mu_l, 0.0020))
            l_sc = np.clip((a_l @ q_l) / std_l, -1.0, 1.0)

            mu_g = p_g @ q_g
            std_g = np.sqrt(np.maximum(p_g @ (q_g * q_g) - mu_g * mu_g, 0.0012))
            g_sc = np.clip((a_g @ q_g) / std_g, -1.0, 1.0)

            q_ab_sq = q_ab[0::2, :] ** 2 + q_ab[1::2, :] ** 2
            d_ab2 = ab_n2[:, None] + (p_l @ q_ab_sq) - 2.0 * (w_ab @ q_ab)
            c_sc = np.exp(-32.0 * np.maximum(d_ab2, 0.0))

            comb = np.max(self._combine_scores(l_sc, g_sc, c_sc), axis=1)
            for local_i, b_idx in enumerate(hit_idxs):
                u = bucket.uids[b_idx]
                val = float(comb[local_i])
                if u not in scores or val > scores[u]:
                    scores[u] = val

        _eval_bucket(self.buckets.get((cols, rows)), variants)
        if cols != rows:
            b_rot = self.buckets.get((rows, cols))
            if b_rot is not None:
                rot_ccw = [cv2.rotate(v, cv2.ROTATE_90_COUNTERCLOCKWISE) for v in variants]
                rot_cw = [cv2.rotate(v, cv2.ROTATE_90_CLOCKWISE) for v in variants]
                _eval_bucket(b_rot, rot_ccw + rot_cw)
        return scores

    def score_specific_uids_detailed(
        self,
        bgr_crop: np.ndarray,
        cols: int,
        rows: int,
        uids: list[str],
        any_bucket: bool = False,
    ) -> dict[str, tuple[float, float, float]]:
        """针对同名变体/穿戴装备槽精确计算三通道 (combined, color_sim, edge_zncc) 细粒度得分。

        当 any_bucket=True 时，跨尺寸检索每个 UID 自身所在分桶（如 2×2 穿戴槽里的 5×5 T20 / 4×3 LBT-1961A），
        彻底消除穿戴装备兜底盲选颜色/变体的 P0 缺陷！
        """
        if not uids:
            return {}
        uid_set = set(uids)
        detailed: dict[str, tuple[float, float, float]] = {}
        variants = self._build_shifted_variants(bgr_crop, cols, rows)

        def _eval_bucket_det(bucket: BucketData | None, crops: list[np.ndarray]) -> None:
            if bucket is None or not crops:
                return
            hit_idxs = [i for i, u in enumerate(bucket.uids) if u in uid_set]
            if not hit_idxs:
                return
            a_l = bucket.a_l[hit_idxs]
            p_l = bucket.p_l[hit_idxs]
            w_ab = bucket.w_ab[hit_idxs]
            ab_n2 = bucket.ab_norm2[hit_idxs]
            a_g = bucket.a_g[hit_idxs]
            p_g = bucket.p_g[hit_idxs]

            ls, abs_l, gs = [], [], []
            for crop in crops:
                lq, abq, gq = extract_query_features(crop, bucket.tw, bucket.th)
                ls.append(lq)
                abs_l.append(abq)
                gs.append(gq)
            q_l = np.stack(ls, axis=1).astype(np.float32)
            q_ab = np.stack(abs_l, axis=1).astype(np.float32)
            q_g = np.stack(gs, axis=1).astype(np.float32)

            mu_l = p_l @ q_l
            std_l = np.sqrt(np.maximum(p_l @ (q_l * q_l) - mu_l * mu_l, 0.0020))
            l_sc = np.clip((a_l @ q_l) / std_l, -1.0, 1.0)

            mu_g = p_g @ q_g
            std_g = np.sqrt(np.maximum(p_g @ (q_g * q_g) - mu_g * mu_g, 0.0012))
            g_sc = np.clip((a_g @ q_g) / std_g, -1.0, 1.0)

            q_ab_sq = q_ab[0::2, :] ** 2 + q_ab[1::2, :] ** 2
            d_ab2 = ab_n2[:, None] + (p_l @ q_ab_sq) - 2.0 * (w_ab @ q_ab)
            c_sc = np.exp(-32.0 * np.maximum(d_ab2, 0.0))

            comb_mat = self._combine_scores(l_sc, g_sc, c_sc)
            best_j = np.argmax(comb_mat, axis=1)
            for local_i, b_idx in enumerate(hit_idxs):
                u = bucket.uids[b_idx]
                j = int(best_j[local_i])
                tup = (float(comb_mat[local_i, j]), float(c_sc[local_i, j]), float(g_sc[local_i, j]))
                if u not in detailed or tup[0] > detailed[u][0]:
                    detailed[u] = tup

        if any_bucket:
            for bucket in self.buckets.values():
                if any(u in uid_set for u in bucket.uids):
                    _eval_bucket_det(bucket, variants)
        else:
            _eval_bucket_det(self.buckets.get((cols, rows)), variants)
            if cols != rows:
                b_rot = self.buckets.get((rows, cols))
                if b_rot is not None:
                    rot_ccw = [cv2.rotate(v, cv2.ROTATE_90_COUNTERCLOCKWISE) for v in variants]
                    rot_cw = [cv2.rotate(v, cv2.ROTATE_90_CLOCKWISE) for v in variants]
                    _eval_bucket_det(b_rot, rot_ccw + rot_cw)
        return detailed

    def get_twin_info(self, uid: str, cols: int, rows: int) -> tuple[bool, tuple[str, ...]]:
        """查询某 UID 在指定尺寸分桶（含旋转分桶）中是否属于视觉孪生家族。"""
        for dims in ((cols, rows), (rows, cols)) if cols != rows else ((cols, rows),):
            bucket = self.buckets.get(dims)
            if bucket is None:
                continue
            try:
                i = bucket.uids.index(uid)
            except ValueError:
                continue
            return bool(bucket.has_twin[i]), bucket.twin_map.get(uid, ())
        return False, ()

    def get_identical_icon_uids(self, uid: str, cols: int, rows: int) -> tuple[str, ...]:
        """查询同尺寸下模板及可用前景色统计完全相同的全部 UID，不受近似孪生 Top-K 截断影响。

        每个尺寸桶仅按需构建一次内存签名索引，后续查询为 O(1)；不读取图标文件或重新评分。
        """
        for dims in ((cols, rows), (rows, cols)) if cols != rows else ((cols, rows),):
            bucket = self.buckets.get(dims)
            if bucket is None:
                continue
            groups = self._identical_icon_groups.get(dims)
            if groups is None:
                by_signature: dict[bytes, list[str]] = defaultdict(list)
                channels = (bucket.a_l, bucket.p_l, bucket.w_ab, bucket.ab_norm2, bucket.a_g, bucket.p_g)
                if bucket.fg_stats is not None and bucket.fg_stats.shape[0] == len(bucket.uids):
                    channels += (bucket.fg_stats,)
                for idx, bucket_uid in enumerate(bucket.uids):
                    signature = hashlib.sha256()
                    for channel in channels:
                        signature.update(channel[idx].tobytes())
                    by_signature[signature.digest()].append(bucket_uid)
                groups = {}
                for members in by_signature.values():
                    group = tuple(members)
                    for member_uid in members:
                        groups[member_uid] = group
                self._identical_icon_groups[dims] = groups
            if uid in groups:
                return groups[uid]
        return ()


class IconIndexBuilder:
    """下载透明图标并构建压缩视觉索引 v2 (`icon_index.npz`)。"""

    def __init__(
        self,
        icons_dir: Path,
        index_path: Path,
        concurrency: int = 12,
        timeout_sec: float = 20.0,
    ) -> None:
        self.icons_dir = icons_dir
        self.index_path = index_path
        self.concurrency = concurrency
        self.timeout_sec = timeout_sec
        self.icons_dir.mkdir(parents=True, exist_ok=True)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

    async def _download_one(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        item: ItemRecord,
    ) -> tuple[str, bool]:
        dest = self.icons_dir / f"{item.uid}.webp"
        if dest.is_file():
            try:
                with Image.open(dest) as icon:
                    icon.verify()
                return item.uid, True
            except (OSError, ValueError, SyntaxError):
                logger.debug("本地图标损坏，尝试补齐 %s", item.uid)

        urls = [u for u in (item.base_image_url, item.grid_image_url, item.icon_url) if u]
        async with sem:
            for url in urls:
                for attempt in range(2):
                    try:
                        resp = await client.get(url)
                        if resp.status_code == 200 and resp.content:
                            with Image.open(BytesIO(resp.content)) as icon:
                                icon.load()
                            tmp = dest.with_suffix(".webp.part")
                            tmp.write_bytes(resp.content)
                            tmp.replace(dest)
                            return item.uid, True
                        if resp.status_code in (429, 502, 503, 504):
                            await asyncio.sleep(1.5 * (attempt + 1))
                            continue
                        break
                    except Exception:
                        await asyncio.sleep(0.5)
        return item.uid, False

    async def download_missing_icons(
        self,
        items: list[ItemRecord],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> tuple[int, int]:
        """并发补全缺失的本地透明物品图标，返回 (成功数, 失败数)。"""
        sem = asyncio.Semaphore(self.concurrency)
        headers = {"User-Agent": f"tkf-price-overlay/{__version__}"}
        ok = 0
        fail = 0
        total = len(items)

        async with httpx.AsyncClient(
            headers=headers,
            timeout=self.timeout_sec,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=self.concurrency + 4),
        ) as client:
            tasks = [
                asyncio.create_task(self._download_one(client, sem, it))
                for it in items
            ]
            done_count = 0
            for fut in asyncio.as_completed(tasks):
                _, success = await fut
                done_count += 1
                if success:
                    ok += 1
                else:
                    fail += 1
                if progress_cb and (done_count % 50 == 0 or done_count == total):
                    progress_cb(done_count, total)

        return ok, fail

    def build_index(
        self,
        items: list[ItemRecord],
    ) -> tuple[IconIndex, dict[str, tuple[int, int]]]:
        """从本地 icons_dir 构建三通道向量化视觉索引 v2，并输出每个物品精确 (width, height)。"""
        grouped: dict[tuple[int, int], list[tuple]] = defaultdict(list)
        dims_map: dict[str, tuple[int, int]] = {}
        templates: dict[tuple[int, int, tuple[int, ...], bytes], tuple] = {}

        # 标准可交易物品排前，且对完全同名的 0₽ 禁售克隆体（如 50+ 个"已密封的武器箱"）每组最多保留 1 个代表，
        # 彻底杜绝 0₽ 活动克隆体挤爆 Top-8 与 twin_uids[:40] 导致真实 300万 武器箱被淹没！
        ordered_items = sorted(
            items,
            key=lambda it: (
                1 if it.best_price > 0 else 0,
                0 if "noFlea" in it.tags else 1,
                it.best_price,
            ),
            reverse=True,
        )
        seen_zero_clones: set[tuple[int, int, str]] = set()

        for it in ordered_items:
            path = self.icons_dir / f"{it.uid}.webp"
            if not path.exists():
                continue
            try:
                with Image.open(path) as im:
                    rgba = np.array(im.convert("RGBA"))
            except Exception as exc:
                logger.debug("跳过损坏图标 %s: %s", path, exc)
                continue

            img_h, img_w = rgba.shape[:2]
            if it.width > 0 and it.height > 0:
                cols, rows = it.width, it.height
            else:
                cols, rows = infer_grid_dims_from_image(img_w, img_h, slots_hint=it.slots)
            dims_map[it.uid] = (cols, rows)

            if it.best_price == 0 and "noFlea" in it.tags and it.name:
                clone_key = (cols, rows, it.name)
                if clone_key in seen_zero_clones:
                    continue
                seen_zero_clones.add(clone_key)

            # 同图异价的物品必须有逐字节一致的特征，避免重复浮点计算的末位差异拆散同图分组。
            key = (cols, rows, rgba.shape, hashlib.sha256(rgba).digest())
            template = templates.get(key)
            if template is None:
                tw, th = normalized_size_for_grid(cols, rows)
                a_l, p_l, w_ab, a_g, p_g, ab_n2, raw_l, raw_ab, raw_g = _extract_template_from_rgba(
                    rgba, tw, th
                )
                fg_st_pair = _extract_icon_fg_stats_pair(rgba)
                template = (a_l, p_l, w_ab, ab_n2, a_g, p_g, raw_l, raw_ab, raw_g, fg_st_pair)
                templates[key] = template
            grouped[(cols, rows)].append((it.uid, *template))

        if not grouped:
            logger.warning("没有有效图标，保留已有索引")
            return IconIndex({}), {}

        save_dict: dict[str, np.ndarray] = {}
        manifest_buckets: dict[str, dict] = {}
        runtime_buckets: dict[tuple[int, int], BucketData] = {}

        for (cols, rows), entries in sorted(grouped.items()):
            tw, th = normalized_size_for_grid(cols, rows)
            key_str = f"b_{cols}x{rows}"
            uids = [e[0] for e in entries]
            a_l = np.stack([e[1] for e in entries], axis=0).astype(np.float32)
            p_l = np.stack([e[2] for e in entries], axis=0).astype(np.float32)
            w_ab = np.stack([e[3] for e in entries], axis=0).astype(np.float32)
            ab_norm2 = np.array([e[4] for e in entries], dtype=np.float32)
            a_g = np.stack([e[5] for e in entries], axis=0).astype(np.float32)
            p_g = np.stack([e[6] for e in entries], axis=0).astype(np.float32)
            raw_l = np.stack([e[7] for e in entries], axis=0).astype(np.float32)
            raw_ab = np.stack([e[8] for e in entries], axis=0).astype(np.float32)
            raw_g = np.stack([e[9] for e in entries], axis=0).astype(np.float32)
            fg_stats = np.stack([e[10] for e in entries], axis=0).astype(np.float32)

            has_twin, twin_map = self._detect_visual_twins(
                uids, a_l, p_l, w_ab, ab_norm2, a_g, p_g, raw_l, raw_ab, raw_g
            )

            save_dict[f"{key_str}_a_l"] = a_l.astype(np.float16)
            save_dict[f"{key_str}_p_l"] = p_l.astype(np.float16)
            save_dict[f"{key_str}_w_ab"] = w_ab.astype(np.float16)
            save_dict[f"{key_str}_ab_norm2"] = ab_norm2.astype(np.float32)
            save_dict[f"{key_str}_a_g"] = a_g.astype(np.float16)
            save_dict[f"{key_str}_p_g"] = p_g.astype(np.float16)
            save_dict[f"{key_str}_has_twin"] = has_twin
            save_dict[f"{key_str}_fg_stats"] = fg_stats

            manifest_buckets[key_str] = {
                "cols": cols,
                "rows": rows,
                "tw": tw,
                "th": th,
                "uids": uids,
                "twin_map": twin_map,
            }
            runtime_buckets[(cols, rows)] = BucketData(
                cols=cols,
                rows=rows,
                tw=tw,
                th=th,
                uids=uids,
                a_l=a_l,
                p_l=p_l,
                w_ab=w_ab,
                ab_norm2=ab_norm2,
                a_g=a_g,
                p_g=p_g,
                has_twin=has_twin,
                twin_map=twin_map,
                fg_stats=fg_stats,
            )

        save_dict["manifest_json"] = np.array(
            json.dumps({"version": 2, "buckets": manifest_buckets}, ensure_ascii=False)
        )
        # 原子写入临时文件再替换，避免后台 tkf-price 热加载时读到半截损坏的 ZIP/NPZ 文件
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.index_path.with_suffix(".npz.tmp")
        with tmp_path.open("wb") as fh:
            np.savez_compressed(fh, **save_dict)
        for attempt in range(5):
            try:
                tmp_path.replace(self.index_path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.12)
        logger.info(
            "视觉索引 v2 构建完成：%d 个分桶，共 %d 件物品 -> %s",
            len(runtime_buckets),
            sum(len(b.uids) for b in runtime_buckets.values()),
            self.index_path,
        )
        return IconIndex(runtime_buckets), dims_map

    @staticmethod
    def _detect_visual_twins(
        uids: list[str],
        a_l: np.ndarray,
        p_l: np.ndarray,
        w_ab: np.ndarray,
        ab_norm2: np.ndarray,
        a_g: np.ndarray,
        p_g: np.ndarray,
        raw_l: np.ndarray,
        raw_ab: np.ndarray,
        raw_g: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, list[str]]]:
        """利用三通道相似度检测外观高度重合的物品家族（如钥匙/弹药/同模针剂）。"""
        n = len(uids)
        has_twin = np.zeros(n, dtype=bool)
        twin_map: dict[str, list[str]] = {}
        if n <= 1:
            return has_twin, twin_map

        chunk = 256
        raw_l_sq = raw_l * raw_l
        raw_g_sq = raw_g * raw_g
        raw_ab_sq = raw_ab[:, 0::2] ** 2 + raw_ab[:, 1::2] ** 2

        for start in range(0, n, chunk):
            end = min(n, start + chunk)

            a_lb = a_l[start:end]
            p_lb = p_l[start:end]
            mu_l = p_lb @ raw_l.T
            std_l = np.sqrt(np.maximum(p_lb @ raw_l_sq.T - mu_l * mu_l, 0.0020))
            sim_l = np.clip((a_lb @ raw_l.T) / std_l, -1.0, 1.0)

            a_gb = a_g[start:end]
            p_gb = p_g[start:end]
            mu_g = p_gb @ raw_g.T
            std_g = np.sqrt(np.maximum(p_gb @ raw_g_sq.T - mu_g * mu_g, 0.0012))
            sim_g = np.clip((a_gb @ raw_g.T) / std_g, -1.0, 1.0)

            d_ab2 = (
                ab_norm2[start:end, None]
                + (p_lb @ raw_ab_sq.T)
                - 2.0 * (w_ab[start:end] @ raw_ab.T)
            )
            sim_c = np.exp(-32.0 * np.maximum(d_ab2, 0.0))

            sim = IconIndex._combine_scores(sim_l, sim_g, sim_c)

            for local_idx in range(end - start):
                global_idx = start + local_idx
                sim[local_idx, global_idx] = -1.0
                # 仅当亮度、轮廓、色度三通道全部高度重合时才视为真视觉孪生，避免把普通黑灰箱包/配件误标为孪生
                twin_mask = (
                    (sim[local_idx] >= VISUAL_TWIN_THRESHOLD)
                    & (sim_l[local_idx] >= 0.92)
                    & (sim_g[local_idx] >= 0.92)
                    & (sim_c[local_idx] >= 0.94)
                )
                twins = np.where(twin_mask)[0]
                if len(twins) > 0:
                    has_twin[global_idx] = True
                    order = twins[np.argsort(sim[local_idx, twins])[::-1]][:40]
                    twin_map[uids[global_idx]] = [uids[global_idx]] + [uids[int(j)] for j in order]

        return has_twin, twin_map
