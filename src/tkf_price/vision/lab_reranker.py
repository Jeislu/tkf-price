"""Step 4B-3 零训练对齐 CIE Lab 像素残差重排器（专攻同模异色变体与同简称弹药/配件精细区分）。

原理：
塔科夫物品图标均为官方精确 2D 渲染图。传统灰度 ZNCC 与冻结 DINOv2 对同模异色变体（如黑/沙军帽、
黑/白虎纹沙漠之鹰、黑/FDE 导轨盖板、黑/绿前握把、5.56/7.62/.338 同简称 FMJ 弹药）钝感，
而对齐前景 Alpha 掩码的逐像素 CIE Lab 残差：
1. 保留绝对明暗 `L*`（区分黑/灰/沙/白虎纹）与高灵敏色度 `(a*, b*)`（区分 FDE/绿/铜/黄/紫）；
2. 结合帧内中性白平衡校正抵抗 ReShade 色偏，并执行 ±1px 5 点微位移精对齐（约对应 1080p ±2px）；
3. 附加透明负空间轮廓泄漏检测（双向区分细长 5.56 子弹与粗大 .338 弹壳），零训练、零额外模型权重、单格 < 0.5ms。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(slots=True)
class _AlignedTemplate:
    tw: int
    th: int
    lab: np.ndarray  # (th, tw, 3) float32
    fg_mask: np.ndarray  # (th, tw) bool
    bg_mask: np.ndarray  # (th, tw) bool
    fg_count: int
    bg_count: int


@dataclass(slots=True)
class LabResidualScore:
    uid: str
    similarity: float  # exp(-total_de / 22.0) ∈ (0, 1]
    total_de: float
    fg_de: float
    bg_leak: float


class AlignedLabReranker:
    """面向 Top-K 同名/孪生/同模异色候选的零训练逐像素 CIE Lab 残差重排器。"""

    def __init__(
        self,
        icons_dir: Path,
        *,
        unit_px: int = 32,
        max_side: int = 128,
        max_cache_entries: int = 2048,
    ) -> None:
        self.icons_dir = icons_dir
        self.unit_px = max(16, int(unit_px))
        self.max_side = max(48, int(max_side))
        self.max_cache_entries = max(64, int(max_cache_entries))
        self._cache: OrderedDict[tuple[str, int, int, int], _AlignedTemplate] = OrderedDict()

    def clear_cache(self) -> None:
        """清空模板缓存（供模式切换、图库热更新与 pipeline.reset() 调用）。"""
        self._cache.clear()

    def _target_size(self, cols: int, rows: int) -> tuple[int, int]:
        tw = max(16, int(cols) * self.unit_px)
        th = max(16, int(rows) * self.unit_px)
        m = max(tw, th)
        if m > self.max_side:
            sc = self.max_side / float(m)
            tw = max(16, int(round(tw * sc)))
            th = max(16, int(round(th * sc)))
        return tw, th

    def _get_template(
        self,
        uid: str,
        cols: int,
        rows: int,
        rot_mode: int,
    ) -> _AlignedTemplate | None:
        """加载并缓存规范尺寸 RGBA 模板（rot_mode: 0=原向, 1=顺时针90°, 2=逆时针90°）。"""
        key = (uid, cols, rows, rot_mode)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        path: Path | None = None
        for ext in (".webp", ".png"):
            cand = self.icons_dir / f"{uid}{ext}"
            if cand.exists():
                path = cand
                break
        if path is None:
            return None

        try:
            raw_bytes = np.fromfile(str(path), dtype=np.uint8)
            bgra = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
            if bgra is None or bgra.ndim != 3 or bgra.shape[2] < 3:
                return None
            if bgra.shape[2] == 3:
                alpha_raw = np.full(bgra.shape[:2], 255, dtype=np.uint8)
                bgr_raw = bgra
            else:
                alpha_raw = bgra[:, :, 3]
                bgr_raw = bgra[:, :, :3]
            # 先按真实 Alpha 合成到塔科夫暗中性底 (26,28,30) 再做 INTER_AREA 缩放，既消除黑底渗黑又不把细轮廓拉亮！
            af = alpha_raw.astype(np.float32)[:, :, None] / 255.0
            bg_neutral = np.array([26.0, 28.0, 30.0], dtype=np.float32)
            comp_bgr = np.clip(
                bgr_raw.astype(np.float32) * af + bg_neutral * (1.0 - af), 0.0, 255.0
            ).astype(np.uint8)
            if rot_mode == 1:
                comp_bgr = cv2.rotate(comp_bgr, cv2.ROTATE_90_CLOCKWISE)
                alpha_raw = cv2.rotate(alpha_raw, cv2.ROTATE_90_CLOCKWISE)
            elif rot_mode == 2:
                comp_bgr = cv2.rotate(comp_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
                alpha_raw = cv2.rotate(alpha_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
            tw, th = self._target_size(cols, rows)
            bgr = cv2.resize(comp_bgr, (tw, th), interpolation=cv2.INTER_AREA)
            alpha = cv2.resize(alpha_raw, (tw, th), interpolation=cv2.INTER_AREA)
        except Exception:
            return None

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # 基础有效区屏蔽右上简称、右下堆叠/FIR 与 1px 外边框；左上热键/左下耐久/投保橙框改由 _build_obs_clean_mask 动态剔除，不误伤无叠层小配件前景！
        valid = np.ones((th, tw), dtype=bool)
        if th >= 10 and tw >= 10:
            valid[0, :] = False
            valid[-1, :] = False
            valid[:, 0] = False
            valid[:, -1] = False
        tr_y = max(3, int(round(th * (0.26 if rows == 1 else 0.19))))
        tr_x = max(2, int(round(tw * (0.12 if cols == 1 else 0.46))))
        valid[:tr_y, tr_x:] = False
        br_y = max(3, int(round(th * (0.72 if rows == 1 else 0.82))))
        br_x = max(2, int(round(tw * (0.56 if cols == 1 else 0.72))))
        valid[br_y:, br_x:] = False

        # 优先使用高不透明度前景（alpha >= 110）兼顾细轮廓面积与抗边缘混底，极细物件按需放宽
        fg_mask = (alpha >= 110) & valid
        if int(np.count_nonzero(fg_mask)) < 20:
            fg_mask = (alpha >= 64) & valid
        if int(np.count_nonzero(fg_mask)) < 12:
            fg_mask = alpha >= 48

        bg_valid = valid.copy()
        if th >= 14 and tw >= 14:
            bg_valid[:3, :] = False
            bg_valid[-3:, :] = False
            bg_valid[:, :3] = False
            bg_valid[:, -3:] = False
        bg_mask = (alpha <= 12) & bg_valid

        tmpl = _AlignedTemplate(
            tw=tw,
            th=th,
            lab=lab,
            fg_mask=fg_mask,
            bg_mask=bg_mask,
            fg_count=int(np.count_nonzero(fg_mask)),
            bg_count=int(np.count_nonzero(bg_mask)),
        )
        self._put_cache(key, tmpl)
        return tmpl

    def _put_cache(self, key: tuple[str, int, int, int], val: _AlignedTemplate) -> None:
        self._cache[key] = val
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_cache_entries:
            self._cache.popitem(last=False)

    @staticmethod
    def _estimate_obs_bg_lab(obs_lab: np.ndarray) -> np.ndarray:
        """从避开 3px 投保橙框、左上快捷键与左下耐久区的内侧暗像素估算当前格底 Lab。"""
        th, tw = obs_lab.shape[:2]
        y_lo = min(th - 1, max(3, int(round(th * 0.26))))
        y_hi = max(y_lo + 1, min(th - 3, int(round(th * 0.74))))
        x_l0 = min(tw - 2, 3)
        x_l1 = min(tw - 1, max(x_l0 + 1, 6))
        s1 = obs_lab[y_lo:y_hi, x_l0:x_l1].reshape(-1, 3)
        x_m0 = min(tw - 2, max(3, int(round(tw * 0.44))))
        x_m1 = min(tw - 1, max(x_m0 + 1, int(round(tw * 0.62))))
        y_b0 = max(3, th - 6)
        y_b1 = max(y_b0 + 1, th - 3)
        s2 = obs_lab[y_b0:y_b1, x_m0:x_m1].reshape(-1, 3)
        pix = np.vstack((s1, s2)) if (s1.size > 0 and s2.size > 0) else (s1 if s1.size > 0 else s2)
        if pix.shape[0] < 4:
            return np.array([32.0, 127.0, 127.0], dtype=np.float32)
        # 剔除投保橙框高饱和污染像素（a > 136 且 b > 142）
        non_insured = pix[~((pix[:, 1] > 136.0) & (pix[:, 2] > 142.0))]
        if non_insured.shape[0] >= 4:
            pix = non_insured
        cutoff = float(np.percentile(pix[:, 0], 55.0))
        dark = pix[pix[:, 0] <= cutoff]
        if dark.shape[0] < 2:
            dark = pix
        return np.median(dark, axis=0).astype(np.float32)

    @staticmethod
    def _build_obs_clean_mask(obs_lab: np.ndarray, cols: int, rows: int) -> np.ndarray:
        """动态识别并排除观测格上真实存在的 UI 叠层像素（2px 投保橙框、左上亮字热键、左下亮字耐久），不误伤无叠层小配件。"""
        th, tw = obs_lab.shape[:2]
        clean = np.ones((th, tw), dtype=bool)
        if th < 14 or tw < 14:
            return clean
        # 1) 仅当 2px 外缘出现高饱和投保橙色时才屏蔽该像素
        perim = np.zeros((th, tw), dtype=bool)
        perim[:2, :] = True
        perim[-2:, :] = True
        perim[:, :2] = True
        perim[:, -2:] = True
        insured_px = (obs_lab[:, :, 1] > 134.0) & (obs_lab[:, :, 2] > 140.0)
        clean[perim & insured_px] = False
        # 2) 左上热键区 & 左下耐久区仅屏蔽亮灰白文字/角标像素（保留暗/彩色真实物品前景）
        bright_neutral = (
            (obs_lab[:, :, 0] > 142.0)
            & (np.abs(obs_lab[:, :, 1] - 127.0) < 18.0)
            & (np.abs(obs_lab[:, :, 2] - 127.0) < 18.0)
        )
        tl_y = max(3, int(round(th * (0.24 if rows == 1 else 0.16))))
        tl_x = max(3, int(round(tw * (0.24 if cols == 1 else 0.16))))
        clean[:tl_y, :tl_x] &= ~bright_neutral[:tl_y, :tl_x]
        bl_y = min(th - 1, int(round(th * (0.76 if rows == 1 else 0.84))))
        bl_x = max(4, int(round(tw * (0.48 if cols == 1 else 0.30))))
        clean[bl_y:, :bl_x] &= ~bright_neutral[bl_y:, :bl_x]
        return clean

    @staticmethod
    def _eval_shifted_residual(
        obs_lab: np.ndarray,
        obs_bg_lab: np.ndarray,
        obs_clean_mask: np.ndarray,
        tmpl: _AlignedTemplate,
    ) -> tuple[float, float, float]:
        """对模板执行 5 点 ±1px 微位移对齐，返回最小 (total_de, fg_de, bg_leak)。"""
        th, tw = tmpl.th, tmpl.tw
        if tmpl.fg_count < 10:
            return 99.0, 99.0, 0.0

        best_total = 999.0
        best_fg = 999.0
        best_bg = 0.0

        # 5 点微位移：在 32px/格 尺度下 ±1px 约对应 1080p ±2px 格线抖动
        for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            oy0 = max(0, dy)
            oy1 = min(th, th + dy)
            ox0 = max(0, dx)
            ox1 = min(tw, tw + dx)

            ty0 = max(0, -dy)
            ty1 = ty0 + (oy1 - oy0)
            tx0 = max(0, -dx)
            tx1 = tx0 + (ox1 - ox0)

            o_sub = obs_lab[oy0:oy1, ox0:ox1]
            c_sub = obs_clean_mask[oy0:oy1, ox0:ox1]
            t_sub = tmpl.lab[ty0:ty1, tx0:tx1]
            f_raw = tmpl.fg_mask[ty0:ty1, tx0:tx1]
            f_sub = f_raw & c_sub
            if int(np.count_nonzero(f_sub)) < 8:
                f_sub = f_raw
            if not np.any(f_sub):
                continue

            o_fg = o_sub[f_sub]
            t_fg = t_sub[f_sub]
            # 实机游戏亮度略低于原始 PNG (~0.94×)，同时保留绝对明暗差异以区分黑/沙/白虎纹！
            dl = o_fg[:, 0] - (0.94 * t_fg[:, 0])
            da = o_fg[:, 1] - t_fg[:, 1]
            db = o_fg[:, 2] - t_fg[:, 2]
            fg_de = float(np.mean(np.sqrt(0.55 * (dl * dl) + 1.65 * (da * da + db * db))))

            bg_leak = 0.0
            if tmpl.bg_count >= 16:
                b_sub = tmpl.bg_mask[ty0:ty1, tx0:tx1] & c_sub
                if int(np.count_nonzero(b_sub)) >= 12:
                    o_bg = o_sub[b_sub]
                    diff_bg = o_bg - obs_bg_lab[None, :]
                    dist_bg = np.sqrt(
                        0.45 * (diff_bg[:, 0] ** 2)
                        + 1.20 * (diff_bg[:, 1] ** 2 + diff_bg[:, 2] ** 2)
                    )
                    bg_leak = float(np.mean(np.maximum(0.0, dist_bg - 11.0)))

            total_de = fg_de + 0.45 * bg_leak
            if total_de < best_total:
                best_total = total_de
                best_fg = fg_de
                best_bg = bg_leak

        return best_total, best_fg, best_bg

    def score_candidates(
        self,
        bgr_crop: np.ndarray,
        cols: int,
        rows: int,
        candidates: list[tuple[str, int, int]],
        *,
        wb_lab_offset: tuple[float, float] | tuple[float, float, float] = (0.0, 0.0),
    ) -> dict[str, LabResidualScore]:
        """对给定候选列表 `[(uid, item_w, item_h), ...]` 计算对齐 Lab 像素残差相似度。"""
        if bgr_crop is None or bgr_crop.size == 0 or not candidates:
            return {}
        tw, th = self._target_size(cols, rows)
        obs_bgr = cv2.resize(bgr_crop, (tw, th), interpolation=cv2.INTER_AREA)
        obs_lab = cv2.cvtColor(obs_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if len(wb_lab_offset) == 3:
            wb_dl, wb_da, wb_db = wb_lab_offset
        else:
            wb_dl = 0.0
            wb_da, wb_db = wb_lab_offset
        if wb_dl != 0.0:
            obs_lab[:, :, 0] = np.clip(obs_lab[:, :, 0] - 0.65 * wb_dl, 0.0, 255.0)
        if wb_da != 0.0 or wb_db != 0.0:
            obs_lab[:, :, 1] = np.clip(obs_lab[:, :, 1] - 0.75 * wb_da, 0.0, 255.0)
            obs_lab[:, :, 2] = np.clip(obs_lab[:, :, 2] - 0.75 * wb_db, 0.0, 255.0)
        obs_bg_lab = self._estimate_obs_bg_lab(obs_lab)
        obs_clean_mask = self._build_obs_clean_mask(obs_lab, cols, rows)

        out: dict[str, LabResidualScore] = {}
        for uid, iw, ih in candidates:
            rot_modes: tuple[int, ...]
            if iw == cols and ih == rows:
                rot_modes = (0,)
            elif iw == rows and ih == cols and iw != ih:
                # 塔科夫背包旋转仅支持顺时针 90°，省去逆时针冗余缓存与倒置误配
                rot_modes = (1,)
            else:
                rot_modes = (0,)

            best_tot = 999.0
            best_fg = 999.0
            best_bg = 0.0
            found = False
            for rm in rot_modes:
                tmpl = self._get_template(uid, cols, rows, rm)
                if tmpl is None:
                    continue
                tot, fg, bg = self._eval_shifted_residual(obs_lab, obs_bg_lab, obs_clean_mask, tmpl)
                if tot < best_tot:
                    best_tot, best_fg, best_bg = tot, fg, bg
                    found = True
            if found:
                sim = float(np.exp(-best_tot / 22.0))
                out[uid] = LabResidualScore(
                    uid=uid,
                    similarity=sim,
                    total_de=round(best_tot, 3),
                    fg_de=round(best_fg, 3),
                    bg_leak=round(best_bg, 3),
                )
        return out
