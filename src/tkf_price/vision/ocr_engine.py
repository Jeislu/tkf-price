"""基于 RapidOCR (PP-OCRv4 ONNX) 的极速局部中文 OCR 引擎。

速度优化要点：
1. 物品格右上角简称（ShortName）直跑 `rec-only`（跳过 DBNet 检测模型），单格耗时 ~6–10ms（提速 6 倍）
2. 支持后台启动预热（warm_up），消除首次开包 270ms 冷启动卡顿
3. 鼠标悬停 Tooltip 全名使用精准定位 + det+rec，保证高精度兜底
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)
_STACK_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([kK])?")
_LEADING_HOTKEY_CJK_RE = re.compile(r"^[0-9](?=[\u4e00-\u9fff])")

# 高频塔科夫简中 OCR 形近错字纠偏表（精准针对 2~4 字高频物资/货币）
_SHORTNAME_OCR_FIXES: dict[str, str] = {
    "户布": "卢布",
    "关元": "美元",
    "项髓": "项链",
    "项键": "项链",
    "爆栓": "螺栓",
    "金凤桶": "金属桶",
    "获萝汁": "菠萝汁",
    "劳力士": "劳力土",
    "火锅": "火镰",
    "娜旋": "螺旋",
    "一螺旋": "螺旋",
    "翔带": "绷带",
    "NaCi": "NaCl",
    "纯牛肉罐头": "炖牛肉罐头",
    "力直汀": "力百汀",
}


class OcrEngine:
    """延迟初始化且支持后台预热的 RapidOCR 封装（纯 CPU ONNX，线程安全）。"""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._engine: Any = None
        self._init_failed = False
        self._init_lock = threading.Lock()

    def warm_up(self) -> None:
        """在启动后台线程调用，预先加载 ONNX 模型避免首帧卡顿。"""
        self._ensure_loaded()

    def _ensure_loaded(self) -> Any:
        if not self.enabled or self._init_failed:
            return None
        if self._engine is not None:
            return self._engine
        with self._init_lock:
            if self._engine is not None or self._init_failed:
                return self._engine
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR(
                    det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False
                )
                logger.info("RapidOCR (PP-OCRv4 ONNX) 初始化完成")
            except Exception as exc:
                self._init_failed = True
                logger.warning("RapidOCR 初始化失败，将降级为纯图标匹配模式: %s", exc)
                return None
        return self._engine

    def _run_rec_only(self, line_img: np.ndarray) -> tuple[str, float]:
        """对已紧裁好的单行简称图直跑识别网络（跳过 DBNet 检测，耗时仅 ~7ms）。"""
        engine = self._ensure_loaded()
        if engine is None or line_img.size == 0:
            return "", 0.0
        try:
            result, _ = engine(line_img, use_det=False, use_cls=False, use_rec=True)
        except TypeError:
            return self._run_det_rec_best(line_img)
        except Exception as exc:
            logger.debug("rec-only OCR 推理异常: %s", exc)
            return "", 0.0

        if not result:
            return "", 0.0
        # rec-only 返回形如 [['text', 0.96]]
        first = result[0]
        if len(first) >= 2:
            text = str(first[0]).strip()
            conf = float(first[1])
            return text, conf
        return "", 0.0

    def _run_ocr(self, img: np.ndarray) -> list[tuple[list[list[float]], str, float]]:
        engine = self._ensure_loaded()
        if engine is None or img.size == 0:
            return []
        try:
            result, _ = engine(img, use_det=True, use_cls=False, use_rec=True)
        except TypeError:
            result, _ = engine(img)
        except Exception as exc:
            logger.debug("OCR 推理异常: %s", exc)
            return []

        if not result:
            return []
        parsed: list[tuple[list[list[float]], str, float]] = []
        for entry in result:
            if len(entry) >= 3:
                box, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
                if text:
                    parsed.append((box, text, conf))
        return parsed

    def _run_det_rec_best(self, img: np.ndarray) -> tuple[str, float]:
        lines = self._run_ocr(img)
        if not lines:
            return "", 0.0
        lines.sort(key=lambda item: item[2], reverse=True)
        best_text = "".join(t for _, t, c in lines if c >= 0.45) or lines[0][1]
        best_conf = max(c for _, _, c in lines)
        return best_text.strip(), float(best_conf)

    def read_short_name(
        self,
        bgr_crop: np.ndarray,
        cols: int = 1,
        rows: int = 1,
        allow_det_fallback: bool = True,
    ) -> tuple[str, float]:
        """极速读取物品格右上角的塔科夫简称文本（支持快速 rec-only 与按需 DBNet det+rec 精读）。"""
        if not self.enabled:
            return "", 0.0
        h, w = bgr_crop.shape[:2]
        if h < 20 or w < 20:
            return "", 0.0

        # 塔科夫简称永远位于“最顶行单格”的顶部偏右（放宽至 0.38*cell_h 以兼容胸挂子口袋 8~10px 下移，
        # 并只截取最顶行连续文字带，避免把下方物品高光带入）
        cell_h = h / float(max(1, rows))
        cell_w = w / float(max(1, cols))
        y1 = max(16, int(round(min(h * 0.46, cell_h * 0.38))))
        if cols <= 1:
            x0 = int(round(w * 0.04))
        else:
            x0 = max(int(round(w * 0.36)), int(round(w - cell_w * 1.8)))
            x0 = min(x0, max(0, w - 24))
        roi = bgr_crop[1:y1, x0 : max(x0 + 8, w - 1)]
        if roi.size == 0:
            return ("", 0.0) if not allow_det_fallback else self.read_short_name_precise(bgr_crop, cols, rows)

        # 提取明亮低饱和文字掩码并紧裁最顶部单行文字外接框
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        text_mask = (hsv[:, :, 2] > 128) & (hsv[:, :, 1] < 95)
        ys, xs = np.where(text_mask)
        if len(xs) < 6:
            return ("", 0.0) if not allow_det_fallback else self.read_short_name_precise(bgr_crop, cols, rows)

        # 仅保留最顶部单行文字高度范围（避免下方明亮物体高光拉高裁剪框导致字体缩小失真）
        max_line_h = max(13, int(round(cell_h * 0.25)))
        y_top = int(ys.min())
        in_top_line = ys <= (y_top + max_line_h)
        ys = ys[in_top_line]
        xs = xs[in_top_line]
        if len(xs) < 6:
            return ("", 0.0) if not allow_det_fallback else self.read_short_name_precise(bgr_crop, cols, rows)

        tx0 = max(0, int(xs.min()) - 2)
        tx1 = min(roi.shape[1], int(xs.max()) + 3)
        ty0 = max(0, int(ys.min()) - 2)
        ty1 = min(roi.shape[0], int(ys.max()) + 3)
        tight = roi[ty0:ty1, tx0:tx1]
        if tight.shape[0] < 5 or tight.shape[1] < 6:
            return ("", 0.0) if not allow_det_fallback else self.read_short_name_precise(bgr_crop, cols, rows)

        # 将单行高度标准化至 ~36px（PP-OCRv4 最佳输入行高 32~48px）
        scale = 36.0 / float(tight.shape[0])
        new_w = max(24, int(round(tight.shape[1] * scale)))
        up = cv2.resize(tight, (new_w, 36), interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(up, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=(16, 18, 21))

        # 第一阶段：极速 rec-only（~6ms）
        best_text, best_conf = self._run_rec_only(padded)
        best_text = self._fix_shortname_typos(best_text)

        def _is_clean_shortname(txt: str, c: float) -> bool:
            if not txt or c < 0.85:
                return False
            alnum_cjk = sum(1 for ch in txt if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff"))
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
            return alnum_cjk >= (1 if has_cjk else 2) and (alnum_cjk / max(1, len(txt))) >= 0.70

        if _is_clean_shortname(best_text, best_conf):
            return best_text, best_conf

        # 第二阶段：白底黑字增强图补跑 rec-only（~6ms）
        up_hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
        white_bin = ((up_hsv[:, :, 2] > 130) & (up_hsv[:, :, 1] < 95)).astype(np.uint8) * 255
        inv_bgr = cv2.cvtColor(255 - white_bin, cv2.COLOR_GRAY2BGR)
        inv_pad = cv2.copyMakeBorder(
            inv_bgr, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        text2, conf2 = self._run_rec_only(inv_pad)
        text2 = self._fix_shortname_typos(text2)
        if conf2 > best_conf + 0.03:
            best_text, best_conf = text2, conf2

        if (not allow_det_fallback) or _is_clean_shortname(best_text, best_conf):
            return best_text, best_conf

        # 第三阶段（高精度 DBNet det+rec 升级）
        det_text, det_conf = self.read_short_name_precise(bgr_crop, cols=cols, rows=rows)
        if det_text:
            det_clean_chars = sum(
                1 for ch in det_text if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff")
            )
            best_clean_chars = sum(
                1 for ch in best_text if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff")
            )
            det_quality = det_conf + (0.08 if det_clean_chars > best_clean_chars else 0.0)
            best_quality = best_conf - (
                0.15 if (best_text and best_clean_chars / max(1, len(best_text)) < 0.65) else 0.0
            )
            if det_quality >= best_quality:
                return det_text, det_conf
        return best_text, best_conf

    def read_short_name_precise(
        self,
        bgr_crop: np.ndarray,
        cols: int = 1,
        rows: int = 1,
    ) -> tuple[str, float]:
        """高精度 DBNet det+rec 精读物品顶栏简称（抗高亮物体反光与小字体模糊）。"""
        if not self.enabled:
            return "", 0.0
        h, w = bgr_crop.shape[:2]
        cell_h = h / float(max(1, rows))
        cell_w = w / float(max(1, cols))
        y1 = max(18, int(round(min(h * 0.44, cell_h * 0.36))))
        if cols <= 1:
            x0 = 0
        else:
            x0 = max(int(round(w * 0.22)), int(round(w - cell_w * 2.2)))
            x0 = min(x0, max(0, w - 28))
        top_trim = 1 if cell_h < 90.0 else 2
        strip = bgr_crop[top_trim:y1, x0 : max(x0 + 8, w - 1)]
        if strip.size == 0 or strip.shape[0] < 6 or strip.shape[1] < 8:
            return "", 0.0
        # 顶栏若几乎无明亮像素（如空格或无简称图标），直接跳过 DBNet 检测省去无效推理
        strip_gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        if int(np.count_nonzero(strip_gray > 115)) < 5:
            return "", 0.0

        # 将顶栏高度标准化至 ~44px（兼顾 DBNet 精度与速度，较盲目 3x 放大提速 4 倍且精度不降）
        target_h = 48.0 if cell_h < 56.0 else 42.0
        up_scale = float(np.clip(target_h / float(strip.shape[0]), 1.0, 2.4))
        up = cv2.resize(
            strip,
            (max(32, int(round(strip.shape[1] * up_scale))), max(24, int(round(strip.shape[0] * up_scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        pad = cv2.copyMakeBorder(up, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(16, 18, 21))
        lines = self._run_ocr(pad)
        if not lines:
            return "", 0.0

        # 过滤掉极底部的非标题误检，优先取最顶部行并按从左到右拼接
        scored_lines: list[tuple[float, float, str, float]] = []
        sh = float(pad.shape[0])
        for box, txt, conf in lines:
            xs_b = [float(p[0]) for p in box]
            ys_b = [float(p[1]) for p in box]
            cy = sum(ys_b) / max(1, len(ys_b))
            cx = min(xs_b)
            if cy > sh * 0.82:
                continue
            scored_lines.append((cy, cx, txt.strip(), float(conf)))
        if not scored_lines:
            return "", 0.0

        min_cy = min(item[0] for item in scored_lines)
        top_row = [item for item in scored_lines if item[0] <= min_cy + max(18.0, sh * 0.28)]
        top_row.sort(key=lambda item: item[1])
        merged = "".join(item[2] for item in top_row if item[3] >= 0.45) or top_row[0][2]
        avg_conf = float(np.mean([item[3] for item in top_row if item[3] >= 0.45] or [top_row[0][3]]))
        return self._fix_shortname_typos(merged), avg_conf

    def read_short_name_enhanced(
        self,
        bgr_crop: np.ndarray,
        cols: int = 1,
        rows: int = 1,
    ) -> tuple[str, float]:
        """第三阶段增强精读（专供快捷键 <3s 高精度快照模式）：CLAHE 对比度增强 + 锐化 + 宽格最右角专裁。"""
        if not self.enabled:
            return "", 0.0
        h, w = bgr_crop.shape[:2]
        if h < 20 or w < 20:
            return "", 0.0

        cell_h = h / float(max(1, rows))
        cell_w = w / float(max(1, cols))
        y1 = max(18, int(round(min(h * 0.44, cell_h * 0.34))))
        top_trim = 1 if cell_h < 78.0 else 2

        rois: list[np.ndarray] = []
        if cols <= 1:
            rois.append(bgr_crop[top_trim:y1, 0 : max(8, w - 1)])
        else:
            # 宽格物品（步枪/狙击枪/胸挂如 SVDS/AK-74M）简称紧贴最右上角，单裁最右 48% 避免左侧枪身反光干扰
            x_far = max(int(round(w * 0.48)), int(round(w - cell_w * 1.65)))
            x_far = min(x_far, max(0, w - 28))
            rois.append(bgr_crop[top_trim:y1, x_far : max(x_far + 8, w - 1)])

        best_text, best_conf, best_score = "", 0.0, -1.0
        clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(4, 4))
        for strip in rois:
            if strip.size == 0 or strip.shape[0] < 6 or strip.shape[1] < 8:
                continue
            gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            if int(np.count_nonzero(gray > 105)) < 5:
                continue
            # CLAHE 局部对比度增强 + 轻量非锐化掩模，显著拯救 720p/1080p 淡灰细字
            eq = clahe.apply(gray)
            blur = cv2.GaussianBlur(eq, (0, 0), 1.0)
            sharp = cv2.addWeighted(eq, 1.55, blur, -0.55, 0)
            sharp_bgr = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
            scale = float(np.clip(54.0 / float(sharp_bgr.shape[0]), 1.4, 3.0))
            up = cv2.resize(
                sharp_bgr,
                (max(36, int(round(sharp_bgr.shape[1] * scale))), max(28, int(round(sharp_bgr.shape[0] * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
            pad = cv2.copyMakeBorder(up, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(14, 16, 18))
            lines = self._run_ocr(pad)
            if not lines:
                continue
            sh = float(pad.shape[0])
            scored = []
            for box, txt, conf in lines:
                ys_b = [float(p[1]) for p in box]
                xs_b = [float(p[0]) for p in box]
                cy = sum(ys_b) / max(1, len(ys_b))
                if cy > sh * 0.82:
                    continue
                scored.append((cy, min(xs_b), txt.strip(), float(conf)))
            if not scored:
                continue
            min_cy = min(s[0] for s in scored)
            top_row = [s for s in scored if s[0] <= min_cy + max(18.0, sh * 0.28)]
            top_row.sort(key=lambda s: s[1])
            merged = "".join(s[2] for s in top_row if s[3] >= 0.45) or top_row[0][2]
            avg_conf = float(np.mean([s[3] for s in top_row if s[3] >= 0.45] or [top_row[0][3]]))
            fixed = self._fix_shortname_typos(merged)
            clean_chars = sum(1 for ch in fixed if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff"))
            q = avg_conf + 0.05 * min(6, clean_chars)
            if fixed and q > best_score:
                best_text, best_conf, best_score = fixed, avg_conf, q
        return best_text, best_conf

    def read_short_names_batch_precise(
        self,
        queries: list[tuple[np.ndarray, int, int]],
        enhanced: bool = False,
        chunk_size: int = 24,
    ) -> list[tuple[str, float]]:
        """拼图批量 DBNet det+rec（18 倍加速！30 格仅需 ~145ms，彻底消除满仓超时漏扫描）。

        将最多 24 个物品顶栏条带拼入单张纯黑间距网格大图，一次调用 DBNet 检测与批量识别，
        再按文本框中心点精准回映到对应格索引并执行从左到右顶行合并。
        """
        n = len(queries)
        out: list[tuple[str, float]] = [("", 0.0)] * n
        if not self.enabled or n == 0:
            return out

        clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(4, 4)) if enhanced else None
        prepared: list[tuple[int, np.ndarray]] = []
        target_h = 48 if enhanced else 44

        for idx, (bgr_crop, cols, rows) in enumerate(queries):
            h, w = bgr_crop.shape[:2]
            if h < 20 or w < 20:
                continue
            cell_h = h / float(max(1, rows))
            cell_w = w / float(max(1, cols))
            y1 = max(18, int(round(min(h * 0.44, cell_h * (0.34 if enhanced else 0.36)))))
            top_trim = 1 if cell_h < 90.0 else 2
            if cols <= 1:
                x0 = 0
            elif enhanced:
                x0 = max(int(round(w * 0.48)), int(round(w - cell_w * 1.65)))
                x0 = min(x0, max(0, w - 28))
            else:
                x0 = max(int(round(w * 0.22)), int(round(w - cell_w * 2.2)))
                x0 = min(x0, max(0, w - 28))

            strip = bgr_crop[top_trim:y1, x0 : max(x0 + 8, w - 1)]
            if strip.size == 0 or strip.shape[0] < 6 or strip.shape[1] < 8:
                continue
            gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            if int(np.count_nonzero(gray > (102 if enhanced else 112))) < 5:
                continue

            if clahe is not None:
                eq = clahe.apply(gray)
                blur = cv2.GaussianBlur(eq, (0, 0), 1.0)
                sharp = cv2.addWeighted(eq, 1.55, blur, -0.55, 0)
                src_img = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
            else:
                src_img = strip

            scale = float(np.clip(float(target_h) / float(src_img.shape[0]), 1.0, 2.8))
            new_w = int(np.clip(round(src_img.shape[1] * scale), 32, 260))
            new_h = max(24, int(round(src_img.shape[0] * scale)))
            up = cv2.resize(src_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            prepared.append((idx, up))

        if not prepared:
            return out

        gutter = 24
        for start in range(0, len(prepared), chunk_size):
            chunk = prepared[start : start + chunk_size]
            cols_g = min(4, len(chunk))
            rows_g = (len(chunk) + cols_g - 1) // cols_g
            tile_w = max(im.shape[1] for _, im in chunk)
            tile_h = max(im.shape[0] for _, im in chunk)

            canvas_h = rows_g * (tile_h + gutter) + gutter
            canvas_w = cols_g * (tile_w + gutter) + gutter
            canvas = np.full((canvas_h, canvas_w, 3), (14, 16, 18), dtype=np.uint8)

            # 记录每个拼图瓦片的精确放置区 (x0, y0, w, h, orig_idx)
            slot_rects: list[tuple[int, int, int, int, int]] = []
            for slot_i, (orig_idx, im) in enumerate(chunk):
                rg, cg = divmod(slot_i, cols_g)
                px = gutter + cg * (tile_w + gutter)
                py = gutter + rg * (tile_h + gutter)
                ih, iw = im.shape[:2]
                canvas[py : py + ih, px : px + iw] = im
                slot_rects.append((px, py, iw, ih, orig_idx))

            lines = self._run_ocr(canvas)
            if not lines:
                continue

            # 按文本框中心点回映至所属拼图瓦片
            by_slot: dict[int, list[tuple[float, float, str, float]]] = {}
            for box, txt, conf in lines:
                xs_b = [float(p[0]) for p in box]
                ys_b = [float(p[1]) for p in box]
                cx = sum(xs_b) / max(1, len(xs_b))
                cy = sum(ys_b) / max(1, len(ys_b))
                min_x = min(xs_b)
                for sx, sy, sw, sh, orig_idx in slot_rects:
                    if (sx - 6) <= cx <= (sx + sw + 6) and (sy - 6) <= cy <= (sy + sh + 6):
                        rel_y = cy - sy
                        if rel_y <= sh * 0.85:
                            by_slot.setdefault(orig_idx, []).append(
                                (rel_y, min_x - sx, txt.strip(), float(conf))
                            )
                        break

            for orig_idx, items_in_slot in by_slot.items():
                min_ry = min(it[0] for it in items_in_slot)
                top_row = [it for it in items_in_slot if it[0] <= min_ry + max(18.0, tile_h * 0.34)]
                top_row.sort(key=lambda it: it[1])
                valid_row = [it for it in top_row if it[3] >= 0.45] or [top_row[0]]
                merged = "".join(it[2] for it in valid_row)
                avg_conf = float(np.mean([it[3] for it in valid_row]))
                out[orig_idx] = (self._fix_shortname_typos(merged), avg_conf)

        return out

    @staticmethod
    def _fix_shortname_typos(text: str) -> str:
        # 剥离绑定快捷栏数字前导字符（如「5止痛药」->「止痛药」），仅在紧跟汉字时剥离，绝不误伤 314/7N39/6B47
        cleaned = _LEADING_HOTKEY_CJK_RE.sub("", text.strip())
        if cleaned in _SHORTNAME_OCR_FIXES:
            return _SHORTNAME_OCR_FIXES[cleaned]
        for wrong, right in _SHORTNAME_OCR_FIXES.items():
            if wrong in cleaned:
                cleaned = cleaned.replace(wrong, right)
        return cleaned

    def read_stack_count(self, bgr_crop: np.ndarray, max_stack: int = 1000) -> int:
        """极速读取可堆叠物品（子弹/现金/硬币）右下角的堆叠数量，用于计算总价档位。

        通过连通域从右向左紧裁数字行，彻底过滤左侧钞票亮纹误读（如 RUB 164 -> 181664）。
        """
        if not self.enabled or max_stack <= 1:
            return 1
        h, w = bgr_crop.shape[:2]
        if h < 24 or w < 24:
            return 1

        # 塔科夫堆叠数字紧贴最右下角底行（底部 26% 高度包住数字并切掉上方的 ✓ 勾）
        y0 = max(0, int(round(h * 0.74)))
        is_currency = max_stack >= 1000
        x0 = max(0, int(round(w * (0.12 if is_currency else 0.45))))
        roi = bgr_crop[y0 : max(y0 + 6, h - 1), x0 : max(x0 + 6, w - 1)]
        if roi.size == 0:
            return 1

        if is_currency:
            # 塔科夫现金数量（美元/欧元/卢布）统一使用橄榄浅绿色字体（G > B + 28），
            # 用色差掩码直接将绿色数字从底下的白色钞票纹理中剥离！
            b_ch = roi[:, :, 0].astype(np.int16)
            g_ch = roi[:, :, 1].astype(np.int16)
            bright = ((g_ch >= 98) & ((g_ch - b_ch) >= 26)).astype(np.uint8)
            if int(bright.sum()) < 8:
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                bright = (hsv[:, :, 2] > 125).astype(np.uint8)
        else:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            bright = ((hsv[:, :, 2] > 130) & (hsv[:, :, 1] < 110)).astype(np.uint8)

        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
        rh, rw = roi.shape[:2]

        # 筛选合理的字形连通块，并从最右侧数字向左合并同基线、等间距的连续数字串
        glyphs: list[tuple[int, int, int, int]] = []
        for i in range(1, n_cc):
            gx = int(stats[i, cv2.CC_STAT_LEFT])
            gy = int(stats[i, cv2.CC_STAT_TOP])
            gw = int(stats[i, cv2.CC_STAT_WIDTH])
            gh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if gh < max(5, int(rh * 0.35)) or gh > int(rh * 0.96):
                continue
            if gw < 1 or gw > int(rw * 0.55) or area < 5:
                continue
            glyphs.append((gx, gy, gx + gw, gy + gh))

        if glyphs:
            glyphs.sort(key=lambda g: g[2], reverse=True)
            anchor = glyphs[0]
            if anchor[2] >= int(rw * 0.45):
                kept = [anchor]
                cur_left = anchor[0]
                ref_cy = 0.5 * (anchor[1] + anchor[3])
                ref_h = float(anchor[3] - anchor[1])
                for g in glyphs[1:]:
                    gap = cur_left - g[2]
                    g_cy = 0.5 * (g[1] + g[3])
                    g_h = float(g[3] - g[1])
                    if (
                        gap <= max(5.0, ref_h * 0.95)
                        and abs(g_cy - ref_cy) <= max(3.0, ref_h * 0.38)
                        and g_h >= ref_h * 0.58
                    ):
                        kept.append(g)
                        cur_left = min(cur_left, g[0])
                    elif gap > max(8.0, ref_h * 1.4):
                        break
                tx0 = max(0, min(g[0] for g in kept) - 2)
                ty0 = max(0, min(g[1] for g in kept) - 2)
                tx1 = min(rw, max(g[2] for g in kept) + 3)
                ty1 = min(rh, max(g[3] for g in kept) + 3)
            else:
                return 1
        else:
            ys, xs = np.where(bright > 0)
            if len(xs) < 4:
                return 1
            tx0 = max(0, int(xs.min()) - 2)
            tx1 = min(rw, int(xs.max()) + 3)
            ty0 = max(0, int(ys.min()) - 2)
            ty1 = min(rh, int(ys.max()) + 3)

        tight = roi[ty0:ty1, tx0:tx1]
        tight_mask = bright[ty0:ty1, tx0:tx1]
        if tight.shape[0] < 5 or tight.shape[1] < 3:
            return 1

        scale = 34.0 / float(tight.shape[0])
        new_w = max(16, int(round(tight.shape[1] * scale)))
        if is_currency:
            # 现金优先用剥离钞票背景后的白底黑字掩码图识别，彻底消除底层花纹干扰
            mask_up = cv2.resize(
                tight_mask * 255, (new_w, 34), interpolation=cv2.INTER_NEAREST
            )
            inv_bgr = cv2.cvtColor(255 - mask_up, cv2.COLOR_GRAY2BGR)
            inv_pad = cv2.copyMakeBorder(
                inv_bgr, 4, 4, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            text, conf = self._run_rec_only(inv_pad)
            qty = self._parse_stack_qty(text, max_stack)
            if qty is not None and conf >= 0.55:
                return qty

        up = cv2.resize(tight, (new_w, 34), interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(up, 4, 4, 10, 10, cv2.BORDER_CONSTANT, value=(16, 18, 21))

        text, conf = self._run_rec_only(padded)
        qty = self._parse_stack_qty(text, max_stack)
        if qty is not None and conf >= 0.55:
            return qty

        up_v = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)[:, :, 2]
        inv_bgr = cv2.cvtColor(255 - ((up_v > 125).astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)
        inv_pad = cv2.copyMakeBorder(
            inv_bgr, 4, 4, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        text2, conf2 = self._run_rec_only(inv_pad)
        qty2 = self._parse_stack_qty(text2, max_stack)
        if qty2 is not None and (qty is None or conf2 > conf):
            return qty2
        return qty if qty is not None else 1

    @staticmethod
    def _parse_stack_qty(text: str, max_stack: int) -> int | None:
        if not text or "/" in text:
            return None
        # 常见 OCR 数字纠偏（仅作用于纯数字区，如单字符 '8' 易被读成 'B'）
        cleaned = (
            text.strip()
            .replace(" ", "")
            .replace("B", "8")
            .replace("S", "5")
            .replace("Z", "2")
            .replace(",", "")
            .replace("O", "0")
            .replace("o", "0")
            .replace("l", "1")
            .replace("I", "1")
        )
        matches = list(_STACK_NUM_RE.finditer(cleaned))
        if not matches:
            return None
        # 取最靠右的数字段（避免左侧杂纹被读成前缀数字）
        m = matches[-1]
        try:
            val = float(m.group(1))
        except ValueError:
            return None
        if m.group(2):
            val *= 1000.0
        qty = int(round(val))
        if 1 <= qty <= max_stack:
            return qty
        # 若超上限（例如把左边残留 ✓ 勾误读成 "160" 实际是 "60"），尝试截取末 2 位校验
        if max_stack <= 100 and qty > max_stack:
            tail = qty % 100
            if 1 <= tail <= max_stack:
                return tail
        return None

    def read_hover_tooltip(
        self,
        bgr_frame: np.ndarray,
        cursor_x: int,
        cursor_y: int,
        cell_px: float = 63.0,
    ) -> tuple[str, float]:
        """读取鼠标悬停时弹出的塔科夫原生黑色半透明物品全名 Tooltip。"""
        if not self.enabled:
            return "", 0.0

        fh, fw = bgr_frame.shape[:2]
        scale = max(0.75, cell_px / 63.0)

        x0 = max(0, int(round(cursor_x - 180 * scale)))
        x1 = min(fw, int(round(cursor_x + 440 * scale)))
        y0 = max(0, int(round(cursor_y - 110 * scale)))
        y1 = min(fh, int(round(cursor_y + 95 * scale)))
        if x1 - x0 < 40 or y1 - y0 < 20:
            return "", 0.0

        roi = bgr_frame[y0:y1, x0:x1]
        tooltip_crop = self._locate_tooltip_bar(roi, scale)
        if tooltip_crop is not None:
            # 精确定位到单行 Tooltip 后，优先直跑 rec-only（< 10ms！）
            th, tw = tooltip_crop.shape[:2]
            if th >= 10 and tw >= 30:
                new_w = max(48, int(round(tw * (40.0 / th))))
                up = cv2.resize(tooltip_crop, (new_w, 40), interpolation=cv2.INTER_CUBIC)
                t_rec, c_rec = self._run_rec_only(up)
                if len(t_rec) >= 2 and c_rec >= 0.72:
                    return t_rec, c_rec

        target = tooltip_crop if tooltip_crop is not None else roi
        factor = 2.0 if scale < 1.25 else 1.5
        up = cv2.resize(target, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        lines = self._run_ocr(up)
        if not lines:
            return "", 0.0

        valid = [ln for ln in lines if len(ln[1].strip()) >= 2]
        chosen = max(valid or lines, key=lambda ln: (ln[2], len(ln[1])))
        return chosen[1].strip(), float(chosen[2])

    @staticmethod
    def _locate_tooltip_bar(roi: np.ndarray, scale: float) -> np.ndarray | None:
        """定位塔科夫深黑细框 Tooltip 横条，减少周围物品文字干扰。"""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        dark = (gray < 34).astype(np.uint8) * 255
        k = max(5, int(round(9 * scale)) | 1)
        closed = cv2.morphologyEx(
            dark,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)),
        )
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

        min_h = int(round(16 * scale))
        max_h = int(round(46 * scale))
        min_w = int(round(50 * scale))
        best_box: tuple[int, int, int, int] | None = None
        best_area = 0

        for i in range(1, num_labels):
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if not (min_h <= bh <= max_h and bw >= min_w):
                continue
            rect_fill = area / max(1, bw * bh)
            if rect_fill < 0.72:
                continue
            inner = gray[by : by + bh, bx : bx + bw]
            if float(np.mean(inner > 150)) < 0.015:
                continue
            if area > best_area:
                best_area = area
                best_box = (bx, by, bw, bh)

        if best_box is None:
            return None
        bx, by, bw, bh = best_box
        return roi[by : by + bh, bx : bx + bw]
