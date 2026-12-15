"""基于 RapidOCR (PP-OCRv4 ONNX) 的极速局部中文 OCR 引擎。

速度优化要点：
1. 物品格右上角简称（ShortName）直跑 `rec-only`（跳过 DBNet 检测模型），单格耗时 ~6–10ms（提速 6 倍）
2. 支持后台启动预热（warm_up），消除首次开包 270ms 冷启动卡顿
3. 鼠标悬停 Tooltip 全名使用精准定位 + det+rec，保证高精度兜底
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)
_STACK_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([kK])?")
_LEADING_HOTKEY_CJK_RE = re.compile(r"^[0-9](?=[\u4e00-\u9fff])")
# 塔科夫可绑定快捷栏（4~9, 0）的英文简称医疗/针剂/手雷/补给白名单（绝不误伤 6B47/7N39/5.45/9x19/416）
_LEADING_HOTKEY_EN_RE = re.compile(
    r"^[4-90]\s*(?=(?:Salewa|IFAK|IFAI|AFAK|AI-?2|AI\b|Grizzly|CMS|Surv12|Propital|Zagustin|eTG|"
    r"SJ6|SJ1|M\.?U\.?L\.?E|Meldonin|Morphine|RGD|F-?1|VOG|M67|Calok|CAT|Esmarch|Alu|NRG|Water|MRE|Iskra|Splint|Bandage))",
    re.IGNORECASE,
)

# 高频塔科夫简中 OCR 形近错字纠偏表（精准针对 2~4 字高频物资/货币/旋转物品）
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
    "是卡": "显卡",
    "住时器": "注射器",
    "NRG饮": "NRG饮料",
    "NRC饮料": "NRG饮料",
    "上机屋": "上机匣",
    "拾南针": "指南针",
    "癌疫面罩": "瘟疫面罩",
    "弹药药箱": "弹药箱",
    "细带": "绷带",
    "微章": "徽章",
    "ComTacV1": "ComTac VI",
    "ComTacVl": "ComTac VI",
    "IFAI": "IFAK",
    "Aityn": "Altyn",
    "Salga": "Saiga",
    "laska": "Maska",
    "RGO-5": "RGD-5",
    "SV=98": "SV-98",
    "空日": "空白",
}


class OcrEngine:
    """延迟初始化且支持后台预热的 RapidOCR 封装（PP-OCRv6 Small 识别 + PP-OCRv4 Mobile 暗底检测，线程安全 CPUExecutionProvider）。"""

    def __init__(
        self,
        enabled: bool = True,
        rec_model_type: str = "small",
        models_dir: Path | str | None = None,
    ) -> None:
        self.enabled = enabled
        self.rec_model_type = rec_model_type
        self.models_dir: Path | None = Path(models_dir) if models_dir is not None else None
        self.active_rec_model: str = ""
        self._engine: Any = None
        self._is_v3_api: bool = False
        self._init_failed = False
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._tls = threading.local()

    def pop_last_rec_probs(self) -> np.ndarray | None:
        """取回并清空当前线程最近一次 `read_short_name` 产出的 `(T, V)` CTC post-softmax 矩阵。"""
        probs = getattr(self._tls, "last_rec_probs", None)
        self._tls.last_rec_probs = None
        return probs

    def warm_up(self) -> None:
        """在启动后台线程调用，预先加载并探活 RapidOCR ONNX 会话，避免首帧卡顿。"""
        self._ensure_loaded()

    @staticmethod
    def _probe_v3_engine(engine: Any) -> None:
        """主动触发 RapidOCR 3.x 的懒加载 text_rec 与 text_det 并验证 ONNX 会话真正可用。"""
        dummy = np.full((32, 96, 3), 24, dtype=np.uint8)
        engine(dummy, use_det=False, use_cls=False, use_rec=True)
        engine(dummy, use_det=True, use_cls=False, use_rec=True)
        if getattr(engine, "text_rec", None) is None or getattr(engine, "text_det", None) is None:
            raise RuntimeError("RapidOCR 3.x text_det/text_rec 懒加载失败")

    def _ensure_loaded(self) -> Any:
        if not self.enabled or self._init_failed:
            return None
        if self._engine is not None:
            return self._engine
        with self._init_lock:
            if self._engine is not None or self._init_failed:
                return self._engine
            n_threads = min(6, max(2, (os.cpu_count() or 4) // 2))
            try:
                from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

                req_rec = self.rec_model_type.strip().lower()
                # Tier S-4：实测 PP-OCRv6 Small Rec 比 PP-OCRv5 Mobile 快 29% 且 8–12px 塔科夫小字显著更准；
                # 严禁同步升级 Det 到 v5/v6（暗底拼图会漏检 43% 框），必须坚守 PP-OCRv4 Mobile Det！
                rec_candidates: list[tuple[Any, Any]] = []
                if req_rec == "tiny" and hasattr(OCRVersion, "PPOCRV6") and hasattr(ModelType, "TINY"):
                    rec_candidates.append((OCRVersion.PPOCRV6, ModelType.TINY))
                elif req_rec == "medium" and hasattr(OCRVersion, "PPOCRV6") and hasattr(ModelType, "MEDIUM"):
                    rec_candidates.append((OCRVersion.PPOCRV6, ModelType.MEDIUM))
                if (
                    req_rec in ("small", "auto", "v6", "", "tiny", "medium")
                    and hasattr(OCRVersion, "PPOCRV6")
                    and hasattr(ModelType, "SMALL")
                ):
                    rec_candidates.append((OCRVersion.PPOCRV6, ModelType.SMALL))
                if req_rec == "server":
                    rec_candidates.append((OCRVersion.PPOCRV5, ModelType.SERVER))
                rec_candidates.append((OCRVersion.PPOCRV5, ModelType.MOBILE))

                det_verified_path: Path | None = None
                rec_v6_small_path: Path | None = None
                if self.models_dir is not None:
                    try:
                        from tkf_price.data.model_registry import (
                            ensure_rapidocr_det_model,
                            ensure_rapidocr_rec_model,
                        )

                        det_verified_path = ensure_rapidocr_det_model(self.models_dir, timeout_sec=60.0)
                        if any(
                            getattr(rv, "value", str(rv)) == "PP-OCRv6"
                            and getattr(rm, "value", str(rm)) == "small"
                            for rv, rm in rec_candidates
                        ):
                            rec_v6_small_path = ensure_rapidocr_rec_model(self.models_dir, timeout_sec=90.0)
                    except Exception as reg_exc:
                        logger.warning("RapidOCR ModelRegistry 校验/预拉取异常，回退默认加载路径: %s", reg_exc)

                eng = None
                chosen_rec_ver = None
                chosen_rec_mt = None
                last_exc: Exception | None = None
                for rec_ver, rec_mt in rec_candidates:
                    try:
                        # RapidOCR 统一走零告警稳定 CPUExecutionProvider（避免 DML EP 配置兼容性回退与显存争用）。
                        # 关键提速：Det 采用 limit_type="max", limit_side_len=1280（防止默认 min=736 把宽扁 1000×96 拼图
                        # 暴力放大 7.7× 到 7680×736 烧掉 600–1000ms CPU；max=1280 在 1:1 保持 44–48px 最佳字高的同时提速 6×–15×！）
                        cpu_params: dict[str, Any] = {
                            "Global.use_cls": False,
                            "Global.log_level": "error",
                            "EngineConfig.onnxruntime.intra_op_num_threads": n_threads,
                            "EngineConfig.onnxruntime.use_dml": False,
                            "Det.engine_type": EngineType.ONNXRUNTIME,
                            "Det.model_type": ModelType.MOBILE,
                            "Det.ocr_version": OCRVersion.PPOCRV4,
                            "Det.limit_type": "max",
                            "Det.limit_side_len": 1280,
                            "Rec.engine_type": EngineType.ONNXRUNTIME,
                            "Rec.model_type": rec_mt,
                            "Rec.ocr_version": rec_ver,
                        }
                        if self.models_dir is not None:
                            cpu_params["Global.model_root_dir"] = str(self.models_dir)
                            if det_verified_path is not None:
                                cpu_params["Det.model_path"] = str(det_verified_path)
                            if (
                                rec_v6_small_path is not None
                                and getattr(rec_ver, "value", str(rec_ver)) == "PP-OCRv6"
                                and getattr(rec_mt, "value", str(rec_mt)) == "small"
                            ):
                                cpu_params["Rec.model_path"] = str(rec_v6_small_path)
                        cand_eng = RapidOCR(params=cpu_params)
                        self._probe_v3_engine(cand_eng)
                        eng = cand_eng
                        chosen_rec_ver = rec_ver
                        chosen_rec_mt = rec_mt
                        break
                    except Exception as exc:
                        last_exc = exc
                        logger.warning(
                            "RapidOCR Rec (%s %s) 初始化失败，尝试回退版本: %s",
                            getattr(rec_ver, "value", rec_ver),
                            getattr(rec_mt, "value", rec_mt),
                            exc,
                        )
                if eng is None or chosen_rec_ver is None or chosen_rec_mt is None:
                    raise last_exc or RuntimeError("RapidOCR 3.x 初始化失败")

                active_ep = "CPUExecutionProvider"
                self.active_rec_model = f"{chosen_rec_ver.value}_{chosen_rec_mt.value}"
                # 严格在发布 self._engine 前写入 _is_v3_api，消除并发 DCL 竞态
                self._is_v3_api = True
                self._engine = eng
                logger.info(
                    "RapidOCR 3.x (PP-OCRv4 Det + %s %s Rec ONNX, provider=%s) 初始化完成",
                    chosen_rec_ver.value,
                    chosen_rec_mt.value,
                    active_ep,
                )
            except ImportError:
                try:
                    from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR

                    self._engine = LegacyRapidOCR(
                        det_use_cuda=False,
                        cls_use_cuda=False,
                        rec_use_cuda=False,
                        intra_op_num_threads=n_threads,
                    )
                    self._is_v3_api = False
                    logger.info("RapidOCR legacy (PP-OCRv4 ONNX) 初始化完成")
                except Exception as exc:
                    self._init_failed = True
                    logger.warning("RapidOCR 初始化失败，将降级为纯图标匹配模式: %s", exc)
                    return None
            except Exception as exc:
                self._init_failed = True
                logger.warning("RapidOCR 初始化失败，将降级为纯图标匹配模式: %s", exc)
                return None
        return self._engine

    def get_rec_vocab(self) -> list[str]:
        """返回底层 CTC 识别模型的完整字符表（索引 0 为 blank）；未加载或旧版接口时返回空列表。"""
        engine = self._ensure_loaded()
        if engine is None or not self._is_v3_api:
            return []
        trec = getattr(engine, "text_rec", None)
        post = getattr(trec, "postprocess_op", None) if trec is not None else None
        chars = getattr(post, "character", None) if post is not None else None
        return list(chars) if chars else []

    def _run_rec_only_with_probs(self, line_img: np.ndarray) -> tuple[str, float, np.ndarray | None]:
        """单次前向同步返回贪心文本、置信度与 `(T, V)` post-softmax CTC 概率矩阵（零额外推理耗时）。"""
        engine = self._ensure_loaded()
        if engine is None or line_img.size == 0:
            return "", 0.0, None
        trec = getattr(engine, "text_rec", None) if self._is_v3_api else None
        if (
            trec is not None
            and hasattr(trec, "resize_norm_img")
            and hasattr(trec, "session")
            and hasattr(trec, "postprocess_op")
        ):
            try:
                img_h, img_w = line_img.shape[:2]
                wh_ratio = img_w / float(max(1, img_h))
                # 动态宽度：PP-OCRv6 Small Rec 原生支持动态宽，为短标签预留 0.40 右侧 CTC 空白余量并下限 2.5 (120px)，
                # 消除 2~4 字简称强行右补黑到 320px 造成的 2.5× 冗余卷积开销（字形缩放比例 100% 不变！）
                max_wh_ratio = max(2.5, wh_ratio + 0.40)
                norm_img = trec.resize_norm_img(line_img, max_wh_ratio)
                batch = norm_img[np.newaxis, :].astype(np.float32)
                with self._infer_lock:
                    preds = trec.session(batch)
                line_results, _ = trec.postprocess_op(
                    preds,
                    False,
                    wh_ratio_list=[wh_ratio],
                    max_wh_ratio=max_wh_ratio,
                )
                probs_2d = np.asarray(preds[0], dtype=np.float32) if preds is not None and len(preds) > 0 else None
                if line_results and len(line_results) > 0:
                    txt, sc = line_results[0]
                    return str(txt).strip(), float(sc), probs_2d
                return "", 0.0, probs_2d
            except Exception as exc:
                logger.debug("rec-only 概率提取回退标准路径: %s", exc)
        txt, conf = self._run_rec_only(line_img)
        return txt, conf, None

    def _run_rec_only(self, line_img: np.ndarray) -> tuple[str, float]:
        """对已紧裁好的单行简称图直跑识别网络（跳过 DBNet 检测，耗时仅 ~7ms，线程安全）。"""
        engine = self._ensure_loaded()
        if engine is None or line_img.size == 0:
            return "", 0.0
        try:
            with self._infer_lock:
                raw = engine(line_img, use_det=False, use_cls=False, use_rec=True)
        except TypeError:
            return self._run_det_rec_best(line_img)
        except Exception as exc:
            logger.debug("rec-only OCR 推理异常: %s", exc)
            return "", 0.0

        if self._is_v3_api:
            txts = getattr(raw, "txts", None)
            scores = getattr(raw, "scores", None)
            if txts and scores and len(txts) > 0 and len(scores) > 0:
                return str(txts[0]).strip(), float(scores[0])
            return "", 0.0

        result = raw[0] if isinstance(raw, tuple) else raw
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
            with self._infer_lock:
                raw = engine(img, use_det=True, use_cls=False, use_rec=True)
        except TypeError:
            with self._infer_lock:
                raw = engine(img)
        except Exception as exc:
            logger.debug("OCR 推理异常: %s", exc)
            return []

        if self._is_v3_api:
            boxes = getattr(raw, "boxes", None)
            txts = getattr(raw, "txts", None)
            scores = getattr(raw, "scores", None)
            if boxes is None or not txts or not scores:
                return []
            parsed_v3: list[tuple[list[list[float]], str, float]] = []
            for box, text, conf in zip(boxes, txts, scores, strict=False):
                t = str(text).strip()
                if t:
                    b_list = box.tolist() if hasattr(box, "tolist") else box
                    parsed_v3.append((b_list, t, float(conf)))
            return parsed_v3

        result = raw[0] if isinstance(raw, tuple) else raw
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

    @staticmethod
    def _mask_top_left_hotbar_badge(strip: np.ndarray, cell_w: float, cell_h: float, is_single_col: bool) -> np.ndarray:
        """检测并遮罩塔科夫物品左上角快捷栏白/灰数字方框（4~9, 0），避免 4Salewa/9Surv12/0NRG 污染 OCR。"""
        if not is_single_col or strip.size == 0:
            return strip
        sh, sw = strip.shape[:2]
        bw = min(sw // 2, max(10, int(round(cell_w * 0.28))))
        bh = min(sh, max(10, int(round(cell_h * 0.26))))
        if bw < 8 or bh < 8:
            return strip
        corner = strip[:bh, :bw]
        hsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
        # 快捷键方框是高亮度低饱和实心浅灰/白底块（面积占比 >= 35%）
        bright_box = (hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 55)
        if float(np.mean(bright_box)) >= 0.35:
            out = strip.copy()
            # 沿实际方框右缘扩 1px 抹平为塔科夫暗底色，保留右侧全部简称文字
            cols_bright = np.where(np.mean(bright_box, axis=0) >= 0.30)[0]
            cut_x = min(sw - 6, int(cols_bright[-1]) + 2) if cols_bright.size else bw
            out[:, :cut_x] = (14, 16, 18)
            return out
        return strip

    def read_short_name(
        self,
        bgr_crop: np.ndarray,
        cols: int = 1,
        rows: int = 1,
        allow_det_fallback: bool = True,
        allow_inv_pass: bool = True,
    ) -> tuple[str, float]:
        """极速读取物品格右上角的塔科夫简称文本（支持快速 rec-only 与按需 DBNet det+rec 精读）。"""
        txt, conf, probs = self.read_short_name_with_probs(
            bgr_crop,
            cols=cols,
            rows=rows,
            allow_det_fallback=allow_det_fallback,
            allow_inv_pass=allow_inv_pass,
        )
        self._tls.last_rec_probs = probs
        return txt, conf

    def read_short_name_with_probs(
        self,
        bgr_crop: np.ndarray,
        cols: int = 1,
        rows: int = 1,
        allow_det_fallback: bool = True,
        allow_inv_pass: bool = True,
    ) -> tuple[str, float, np.ndarray | None]:
        """极速读取物品格右上角简称，并附带同一次前向产出的 `(T, V)` CTC post-softmax 矩阵供闭集打分。"""
        if not self.enabled:
            return "", 0.0, None
        h, w = bgr_crop.shape[:2]
        if h < 20 or w < 20:
            return "", 0.0, None

        # 塔科夫简称永远位于“最顶行单格”的顶部偏右；用 cell_ref=max(cell_h, cell_w) 兼顾底边滚动半格 (如 63×39px) 不截字
        cell_h = h / float(max(1, rows))
        cell_w = w / float(max(1, cols))
        cell_ref = max(cell_h, cell_w)
        y1 = max(18, int(round(min(h * 0.56, cell_ref * 0.38))))
        if cols <= 1:
            x0 = int(round(w * 0.04))
        else:
            x0 = max(int(round(w * 0.36)), int(round(w - cell_w * 1.8)))
            x0 = min(x0, max(0, w - 24))
        roi = bgr_crop[1:y1, x0 : max(x0 + 8, w - 1)]
        if roi.size == 0:
            if not allow_det_fallback:
                return "", 0.0, None
            dt, dc = self.read_short_name_precise(bgr_crop, cols, rows)
            return dt, dc, None
        roi = self._mask_top_left_hotbar_badge(roi, cell_w, cell_ref, is_single_col=(cols <= 1))

        # 提取明亮低饱和文字掩码并紧裁最顶部单行文字外接框
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        text_mask = (hsv[:, :, 2] > 128) & (hsv[:, :, 1] < 95)
        ys, xs = np.where(text_mask)
        if len(xs) < 6:
            if not allow_det_fallback:
                return "", 0.0, None
            dt, dc = self.read_short_name_precise(bgr_crop, cols, rows)
            return dt, dc, None

        # 仅保留最顶部单行文字高度范围（避免下方明亮物体高光拉高裁剪框导致字体缩小失真）
        max_line_h = max(13, int(round(cell_ref * 0.25)))
        y_top = int(ys.min())
        in_top_line = ys <= (y_top + max_line_h)
        ys = ys[in_top_line]
        xs = xs[in_top_line]
        if len(xs) < 6:
            if not allow_det_fallback:
                return "", 0.0, None
            dt, dc = self.read_short_name_precise(bgr_crop, cols, rows)
            return dt, dc, None

        tx0 = max(0, int(xs.min()) - 2)
        tx1 = min(roi.shape[1], int(xs.max()) + 3)
        ty0 = max(0, int(ys.min()) - 2)
        ty1 = min(roi.shape[0], int(ys.max()) + 3)
        tight = roi[ty0:ty1, tx0:tx1]
        if tight.shape[0] < 5 or tight.shape[1] < 6:
            if not allow_det_fallback:
                return "", 0.0, None
            dt, dc = self.read_short_name_precise(bgr_crop, cols, rows)
            return dt, dc, None

        # 将单行高度标准化至 ~36px（兼顾 PP-OCRv6 小字体弹药/编号钥匙锐度与速度）
        scale = 36.0 / float(tight.shape[0])
        new_w = max(24, int(round(tight.shape[1] * scale)))
        up = cv2.resize(tight, (new_w, 36), interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(up, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=(16, 18, 21))

        # 第一阶段：极速 rec-only（同步取回 CTC post-softmax 矩阵，零额外推理！）
        best_text, best_conf, best_probs = self._run_rec_only_with_probs(padded)
        best_text = self._fix_shortname_typos(best_text)

        def _is_clean_shortname(txt: str, c: float, min_c: float = 0.85) -> bool:
            if not txt or c < min_c:
                return False
            alnum_cjk = sum(1 for ch in txt if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff"))
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
            return alnum_cjk >= (1 if has_cjk else 2) and (alnum_cjk / max(1, len(txt))) >= 0.70

        # Wave 1（allow_det_fallback=False）超短英文简称（<=3 字符如 SPP/PRS）需 >=0.82 才跳过反转二轮，
        # 其余保持 >=0.72（防止密集满仓在慢机 CPU 上触发冗余二轮推理拖垮 <3s 预算）！
        has_cjk_p1 = any("\u4e00" <= ch <= "\u9fff" for ch in best_text)
        if not allow_det_fallback:
            pass1_thr = 0.82 if (not has_cjk_p1 and len(best_text) <= 3) else 0.72
        else:
            pass1_thr = 0.85
        if _is_clean_shortname(best_text, best_conf, min_c=pass1_thr) or (
            (not allow_det_fallback) and (not allow_inv_pass)
        ):
            return best_text, best_conf, best_probs

        # 第二阶段：白底黑字增强图补跑 rec-only（~6ms）
        up_hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
        white_bin = ((up_hsv[:, :, 2] > 130) & (up_hsv[:, :, 1] < 95)).astype(np.uint8) * 255
        inv_bgr = cv2.cvtColor(255 - white_bin, cv2.COLOR_GRAY2BGR)
        inv_pad = cv2.copyMakeBorder(
            inv_bgr, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        text2, conf2, probs2 = self._run_rec_only_with_probs(inv_pad)
        text2 = self._fix_shortname_typos(text2)
        if conf2 > best_conf + 0.03:
            best_text, best_conf, best_probs = text2, conf2, probs2

        if (not allow_det_fallback) or _is_clean_shortname(best_text, best_conf):
            return best_text, best_conf, best_probs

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
                # Stage 3 DBNet 使用独立裁剪框与前向通道，严禁将 Stage 1 的旧 CTC 概率矩阵错配给 det_text！
                return det_text, det_conf, None
        return best_text, best_conf, best_probs

    @staticmethod
    def _crop_direct_shortname_tight(
        bgr_frame: np.ndarray,
        sn_box: tuple[int, int, int, int],
        cell_box: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray | None:
        """基于检测器 `shortname_text` 紧框提取父格内防切字、防右边框串味与防金边污染的紧凑裁剪图。"""
        fh, fw = bgr_frame.shape[:2]
        sx, sy, sw, sh = sn_box
        if sw < 5 or sh < 5:
            return None
        # 左侧留足 0.25*h (>=3px) 防首汉字偏旁切字，右侧紧贴父格内侧 [cx+1, cx+cw]（半开格 x+cw-1 保留末字，不碰外框线）；
        # 绝不向下钳制 y0 切掉检测框顶部的字头笔画（如 snapped 格顶偏下 1~2px 时保护 'F-1短' 顶部）！
        pad_left = max(3, int(round(sh * 0.25)))
        pad_right = max(2, int(round(sh * 0.16)))
        pad_y = max(1, int(round(sh * 0.14)))
        x0 = max(0, sx - pad_left)
        y0 = max(0, sy - pad_y)
        x1 = min(fw, sx + sw + pad_right)
        y1 = min(fh, sy + sh + pad_y)

        if cell_box is not None:
            cx, cy, cw, ch = cell_box
            if cw >= 12 and ch >= 12:
                if sx >= cx + 1:
                    x0 = max(x0, max(0, cx + 1))
                x1 = min(x1, min(fw, cx + cw))
                y1 = min(y1, min(fh, cy + ch - 1))
                # 单列窄格左扩时避开左上角快捷栏白/灰数字方框（4~9, 0）
                is_single_col = cw <= max(92, int(round(ch * 1.18)))
                if is_single_col and x0 < cx + int(round(cw * 0.28)):
                    bw = min(cw // 2, max(10, int(round(cw * 0.28))))
                    bh = min(ch, max(10, int(round(max(cw, ch) * 0.26))))
                    if bw >= 8 and bh >= 8:
                        corner = bgr_frame[
                            max(0, cy + 1) : min(fh, cy + 1 + bh),
                            max(0, cx + 1) : min(fw, cx + 1 + bw),
                        ]
                        if corner.size > 0:
                            hsv_c = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
                            bright_box = (hsv_c[:, :, 2] >= 145) & (hsv_c[:, :, 1] <= 55)
                            if float(np.mean(bright_box)) >= 0.35:
                                cols_b = np.where(np.mean(bright_box, axis=0) >= 0.30)[0]
                                cut_x = int(cols_b[-1]) + 3 if cols_b.size else bw + 1
                                x0 = max(x0, min(x1 - 6, cx + cut_x))

        if x1 - x0 < 6 or y1 - y0 < 5:
            return None
        tight = bgr_frame[y0:y1, x0:x1]
        if tight.size == 0:
            return None

        # 屏蔽紧贴左右 1~2px 的已投保橙金色内边框，避免在白字旁形成竖杠 `|`/`]` 噪符（白/灰字 R-B ≈ 0 不受影响）
        tw = tight.shape[1]
        if tw >= 10:
            rb_diff = tight[:, :, 2].astype(np.int16) - tight[:, :, 0].astype(np.int16)
            col_rb = rb_diff.mean(axis=0)
            need_copy = False
            mask_cols: list[int] = []
            for c_idx in (0, 1, tw - 2, tw - 1):
                if float(col_rb[c_idx]) > 65.0:
                    mask_cols.append(c_idx)
                    need_copy = True
            if need_copy:
                tight = tight.copy()
                for c_idx in mask_cols:
                    tight[:, c_idx] = (16, 18, 21)

        gray_t = cv2.cvtColor(tight, cv2.COLOR_BGR2GRAY)
        if int(np.count_nonzero(gray_t > 105)) < 4:
            return None
        return tight

    def read_short_name_from_box(
        self,
        bgr_frame: np.ndarray,
        sn_box: tuple[int, int, int, int],
        *,
        allow_inv_pass: bool = True,
        cell_box: tuple[int, int, int, int] | None = None,
    ) -> tuple[str, float]:
        """Step 4B-5：将检测器直接给出的 `shortname_text` 紧框直喂 rec-only（跳过 DBNet）。"""
        txt, conf, probs = self.read_short_name_from_box_with_probs(
            bgr_frame, sn_box, allow_inv_pass=allow_inv_pass, cell_box=cell_box
        )
        self._tls.last_rec_probs = probs
        return txt, conf

    def read_short_name_from_box_with_probs(
        self,
        bgr_frame: np.ndarray,
        sn_box: tuple[int, int, int, int],
        *,
        allow_inv_pass: bool = True,
        cell_box: tuple[int, int, int, int] | None = None,
    ) -> tuple[str, float, np.ndarray | None]:
        """Step 4B-5：对 `shortname_text` 紧框直跑 rec-only 并同步输出 `(T, V)` CTC 概率矩阵。"""
        if not self.enabled or bgr_frame is None or bgr_frame.size == 0:
            return "", 0.0, None
        tight = self._crop_direct_shortname_tight(bgr_frame, sn_box, cell_box=cell_box)
        if tight is None:
            return "", 0.0, None

        scale = 36.0 / float(tight.shape[0])
        new_w = max(24, min(320, int(round(tight.shape[1] * scale))))
        up = cv2.resize(tight, (new_w, 36), interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(up, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=(16, 18, 21))

        best_text, best_conf, best_probs = self._run_rec_only_with_probs(padded)
        best_text = self._fix_shortname_typos(best_text)

        def _is_clean(txt: str, c: float, min_c: float) -> bool:
            if not txt or c < min_c:
                return False
            alnum_cjk = sum(1 for ch in txt if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff"))
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
            return alnum_cjk >= (1 if has_cjk else 2) and (alnum_cjk / max(1, len(txt))) >= 0.70

        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in best_text)
        pass1_thr = 0.84 if (not has_cjk and len(best_text) <= 3) else 0.74
        if _is_clean(best_text, best_conf, pass1_thr) or (not allow_inv_pass):
            return best_text, best_conf, best_probs

        # 轻量化白底黑字增强二轮 rec-only（仍零 DBNet，同步返回对应 CTC 概率矩阵）
        up_hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
        white_bin = ((up_hsv[:, :, 2] > 125) & (up_hsv[:, :, 1] < 100)).astype(np.uint8) * 255
        inv_bgr = cv2.cvtColor(255 - white_bin, cv2.COLOR_GRAY2BGR)
        inv_pad = cv2.copyMakeBorder(
            inv_bgr, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        text2, conf2, probs2 = self._run_rec_only_with_probs(inv_pad)
        text2 = self._fix_shortname_typos(text2)
        if conf2 > best_conf + 0.03:
            best_text, best_conf, best_probs = text2, conf2, probs2
        return best_text, best_conf, best_probs

    def read_short_names_from_boxes_batch_with_probs(
        self,
        bgr_frame: np.ndarray,
        sn_boxes: list[tuple[int, int, int, int]],
        *,
        allow_inv_pass: bool = True,
        batch_size: int = 8,
        cell_boxes: list[tuple[int, int, int, int] | None] | None = None,
        deadline_ts: float | None = None,
    ) -> list[tuple[str, float, np.ndarray | None]]:
        """Step 4B-5：对整帧 `shortname_text` 紧框按宽高比分组批量跑 rec-only（提速 ~1.37×，零文本漂移，同步返回 CTC 矩阵与硬预算截止）。"""
        n = len(sn_boxes)
        if n == 0:
            return []
        if not self.enabled or bgr_frame is None or bgr_frame.size == 0:
            return [("", 0.0, None)] * n

        engine = self._ensure_loaded()
        trec = getattr(engine, "text_rec", None) if (engine is not None and self._is_v3_api) else None
        if (
            trec is None
            or not hasattr(trec, "resize_norm_img")
            or not hasattr(trec, "session")
            or not hasattr(trec, "postprocess_op")
        ):
            out_fb: list[tuple[str, float, np.ndarray | None]] = []
            for idx, box in enumerate(sn_boxes):
                if deadline_ts is not None and time.perf_counter() >= deadline_ts:
                    out_fb.extend([("", 0.0, None)] * (n - idx))
                    break
                cbox = cell_boxes[idx] if (cell_boxes is not None and idx < len(cell_boxes)) else None
                try:
                    out_fb.append(
                        self.read_short_name_from_box_with_probs(
                            bgr_frame, box, allow_inv_pass=allow_inv_pass, cell_box=cbox
                        )
                    )
                except TypeError:
                    out_fb.append(
                        self.read_short_name_from_box_with_probs(
                            bgr_frame, box, allow_inv_pass=allow_inv_pass
                        )
                    )
            return out_fb

        out: list[tuple[str, float, np.ndarray | None]] = [("", 0.0, None)] * n
        up_imgs: dict[int, np.ndarray] = {}
        padded_imgs: dict[int, np.ndarray] = {}
        for idx, snb in enumerate(sn_boxes):
            cbox = cell_boxes[idx] if (cell_boxes is not None and idx < len(cell_boxes)) else None
            tight = self._crop_direct_shortname_tight(bgr_frame, snb, cell_box=cbox)
            if tight is None:
                continue
            scale = 36.0 / float(tight.shape[0])
            new_w = max(24, min(320, int(round(tight.shape[1] * scale))))
            up = cv2.resize(tight, (new_w, 36), interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(up, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=(16, 18, 21))
            up_imgs[idx] = up
            padded_imgs[idx] = padded

        if not padded_imgs:
            return out

        bsz = max(1, int(batch_size))

        def _run_batch(imgs_map: dict[int, np.ndarray]) -> dict[int, tuple[str, float, np.ndarray | None]]:
            order = sorted(
                imgs_map.keys(),
                key=lambda k: imgs_map[k].shape[1] / float(max(1, imgs_map[k].shape[0])),
            )
            res_map: dict[int, tuple[str, float, np.ndarray | None]] = {}
            for start in range(0, len(order), bsz):
                if deadline_ts is not None and time.perf_counter() >= deadline_ts:
                    break
                chunk = order[start : start + bsz]
                whs = [
                    imgs_map[k].shape[1] / float(max(1, imgs_map[k].shape[0])) for k in chunk
                ]
                # 动态宽度下限 2.5 (120px) + 0.40 CTC 尾部空白余量：按宽高比排序分批后短标签批次提速 ~2.5× 且字形缩放 100% 无损
                max_wh = max(2.5, max(whs) + 0.40)
                batch = np.stack(
                    [trec.resize_norm_img(imgs_map[k], max_wh) for k in chunk], axis=0
                ).astype(np.float32)
                try:
                    with self._infer_lock:
                        preds = trec.session(batch)
                    line_results, _ = trec.postprocess_op(
                        preds,
                        False,
                        wh_ratio_list=whs,
                        max_wh_ratio=max_wh,
                    )
                    for j, k in enumerate(chunk):
                        probs_j = (
                            np.asarray(preds[j], dtype=np.float32)
                            if preds is not None and j < len(preds)
                            else None
                        )
                        if probs_j is not None:
                            # 这批推理的输出只供解码与本帧复核使用，各格共享同一批底层数组。
                            probs_j.setflags(write=False)
                        if line_results and j < len(line_results):
                            txt_j, sc_j = line_results[j]
                            res_map[k] = (
                                self._fix_shortname_typos(str(txt_j).strip()),
                                float(sc_j),
                                probs_j,
                            )
                        else:
                            res_map[k] = ("", 0.0, probs_j)
                except Exception as exc:
                    logger.debug("批量 rec-only 推理回退单条路径: %s", exc)
                    for k in chunk:
                        t_s, c_s, p_s = self._run_rec_only_with_probs(imgs_map[k])
                        res_map[k] = (self._fix_shortname_typos(t_s), c_s, p_s)
            return res_map

        def _is_clean(txt: str, c: float, min_c: float) -> bool:
            if not txt or c < min_c:
                return False
            alnum_cjk = sum(1 for ch in txt if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff"))
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
            return alnum_cjk >= (1 if has_cjk else 2) and (alnum_cjk / max(1, len(txt))) >= 0.70

        pass1 = _run_batch(padded_imgs)
        inv_imgs: dict[int, np.ndarray] = {}
        for idx, (txt, conf, probs) in pass1.items():
            out[idx] = (txt, conf, probs)
            if not allow_inv_pass:
                continue
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
            pass1_thr = 0.84 if (not has_cjk and len(txt) <= 3) else 0.74
            if not _is_clean(txt, conf, pass1_thr):
                up = up_imgs[idx]
                up_hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
                white_bin = (
                    ((up_hsv[:, :, 2] > 125) & (up_hsv[:, :, 1] < 100)).astype(np.uint8) * 255
                )
                inv_bgr = cv2.cvtColor(255 - white_bin, cv2.COLOR_GRAY2BGR)
                inv_imgs[idx] = cv2.copyMakeBorder(
                    inv_bgr, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                )

        if inv_imgs and (deadline_ts is None or time.perf_counter() < deadline_ts):
            pass2 = _run_batch(inv_imgs)
            for idx, (txt2, conf2, probs2) in pass2.items():
                if conf2 > out[idx][1] + 0.03:
                    out[idx] = (txt2, conf2, probs2)
        return out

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
        cell_ref = max(cell_h, cell_w)
        y1 = max(18, int(round(min(h * 0.56, cell_ref * 0.36))))
        if cols <= 1:
            x0 = 0
        else:
            x0 = max(int(round(w * 0.22)), int(round(w - cell_w * 2.2)))
            x0 = min(x0, max(0, w - 28))
        top_trim = 1 if cell_ref < 90.0 else 2
        strip = bgr_crop[top_trim:y1, x0 : max(x0 + 8, w - 1)]
        if strip.size == 0 or strip.shape[0] < 6 or strip.shape[1] < 8:
            return "", 0.0
        strip = self._mask_top_left_hotbar_badge(strip, cell_w, cell_ref, is_single_col=(cols <= 1))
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
        prepared: list[tuple[int, np.ndarray, int]] = []
        target_h = 48 if enhanced else 44
        max_scale = 2.8
        eff_chunk = chunk_size

        for idx, (bgr_crop, cols, rows) in enumerate(queries):
            h, w = bgr_crop.shape[:2]
            if h < 20 or w < 20:
                continue
            cell_h = h / float(max(1, rows))
            cell_w = w / float(max(1, cols))
            cell_ref = max(cell_h, cell_w)
            y1 = max(18, int(round(min(h * 0.56, cell_ref * (0.34 if enhanced else 0.36)))))
            top_trim = 1 if cell_ref < 90.0 else 2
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
            strip = self._mask_top_left_hotbar_badge(strip, cell_w, cell_ref, is_single_col=(cols <= 1))
            gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            bright_thr = 102 if enhanced else 112
            if int(np.count_nonzero(gray > bright_thr)) < 5:
                continue

            if clahe is not None:
                eq = clahe.apply(gray)
                blur = cv2.GaussianBlur(eq, (0, 0), 1.0)
                sharp = cv2.addWeighted(eq, 1.55, blur, -0.55, 0)
                src_img = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
            else:
                src_img = strip

            scale = float(np.clip(float(target_h) / float(src_img.shape[0]), 1.0, max_scale))
            new_w = int(np.clip(round(src_img.shape[1] * scale), 32, 280))
            new_h = max(24, int(round(src_img.shape[0] * scale)))
            up = cv2.resize(src_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            prepared.append((idx, up, cols))

        if not prepared:
            return out

        gutter = 24
        for start in range(0, len(prepared), eff_chunk):
            chunk = prepared[start : start + eff_chunk]
            tile_w = max(im.shape[1] for _, im, _ in chunk)
            tile_h = max(im.shape[0] for _, im, _ in chunk)
            # 紧凑方阵排布：兼顾 1:1 不超 1280px 宽且避免 4×1 扁长条，显著压低 DBNet 卷积像素量
            max_cols_fit = max(1, min(4, (1240 - gutter) // max(1, tile_w + gutter)))
            n_ch = len(chunk)
            if n_ch <= 2:
                cols_g = n_ch
            elif n_ch <= 4:
                cols_g = min(2, max_cols_fit)
            elif n_ch <= 9:
                cols_g = min(3, max_cols_fit)
            else:
                cols_g = max_cols_fit
            cols_g = max(1, min(cols_g, n_ch))
            rows_g = (n_ch + cols_g - 1) // cols_g

            canvas_h = rows_g * (tile_h + gutter) + gutter
            canvas_w = cols_g * (tile_w + gutter) + gutter
            canvas = np.full((canvas_h, canvas_w, 3), (14, 16, 18), dtype=np.uint8)

            # 记录每个拼图瓦片的精确放置区 (x0, y0, w, h, orig_idx, item_cols)
            slot_rects: list[tuple[int, int, int, int, int, int]] = []
            for slot_i, (orig_idx, im, it_cols) in enumerate(chunk):
                rg, cg = divmod(slot_i, cols_g)
                px = gutter + cg * (tile_w + gutter)
                py = gutter + rg * (tile_h + gutter)
                ih, iw = im.shape[:2]
                canvas[py : py + ih, px : px + iw] = im
                slot_rects.append((px, py, iw, ih, orig_idx, it_cols))

            lines = self._run_ocr(canvas)
            if not lines:
                continue

            # 按文本框中心点回映至所属拼图瓦片（同时记录 max_x 以便多格容器剔除左上角玩家自定义彩色标签如 BOXES/储备站/建筑材料）
            by_slot: dict[int, list[tuple[float, float, float, str, float, int, int]]] = {}
            for box, txt, conf in lines:
                xs_b = [float(p[0]) for p in box]
                ys_b = [float(p[1]) for p in box]
                cx = sum(xs_b) / max(1, len(xs_b))
                cy = sum(ys_b) / max(1, len(ys_b))
                min_x = min(xs_b)
                max_x = max(xs_b)
                for sx, sy, sw, sh, orig_idx, it_cols in slot_rects:
                    if (sx - 6) <= cx <= (sx + sw + 6) and (sy - 6) <= cy <= (sy + sh + 6):
                        rel_y = cy - sy
                        if rel_y <= sh * 0.85:
                            by_slot.setdefault(orig_idx, []).append(
                                (rel_y, min_x - sx, max_x - sx, txt.strip(), float(conf), sw, it_cols)
                            )
                        break

            for orig_idx, items_in_slot in by_slot.items():
                min_ry = min(it[0] for it in items_in_slot)
                top_row = [it for it in items_in_slot if it[0] <= min_ry + max(18.0, tile_h * 0.34)]
                top_row.sort(key=lambda it: it[1])
                # 多格容器（cols >= 2）左侧常带玩家自定义标签条（如 BOXES / SP-6 / 储备站 / 建筑材料 / 易燃物品），
                # 当右侧已有清晰靠右简称时（右缘 >= 0.72*sw）丢弃远离它的最左独立标签块！
                if len(top_row) >= 2 and top_row[0][6] >= 2:
                    sw_tile = max(1, top_row[0][5])
                    if top_row[-1][2] >= sw_tile * 0.72:
                        right_group = [top_row[-1]]
                        for cand_it in reversed(top_row[:-1]):
                            gap = right_group[0][1] - cand_it[2]
                            if gap <= sw_tile * 0.14:
                                right_group.insert(0, cand_it)
                            else:
                                break
                        top_row = right_group
                valid_row = [it for it in top_row if it[4] >= 0.45] or [top_row[0]]
                merged = "".join(it[3] for it in valid_row)
                avg_conf = float(np.mean([it[4] for it in valid_row]))
                out[orig_idx] = (self._fix_shortname_typos(merged), avg_conf)

        return out

    @staticmethod
    def _fix_shortname_typos(text: str) -> str:
        # 剥离绑定快捷栏数字前导字符（如「5止痛药」->「止痛药」、「4Salewa」->「Salewa」、「9Surv12」->「Surv12」），
        # 仅在紧跟汉字或白名单可绑快捷栏医疗/投掷物英文简称时剥离，绝不误伤 314/7N39/6B47/416
        cleaned = _LEADING_HOTKEY_CJK_RE.sub("", text.strip())
        cleaned = _LEADING_HOTKEY_EN_RE.sub("", cleaned).strip()
        if cleaned in _SHORTNAME_OCR_FIXES:
            return _SHORTNAME_OCR_FIXES[cleaned]
        for wrong, right in _SHORTNAME_OCR_FIXES.items():
            # 严禁重复替换已包含正确全串的文本（如 "NRG饮料" 绝不能因 "NRG饮" 变成 "NRG饮料料"！）
            if wrong in cleaned and right not in cleaned:
                cleaned = cleaned.replace(wrong, right)
        return cleaned

    def detect_negative_ui_screen(self, bgr_frame: np.ndarray) -> str | None:
        """极速单行 rec-only 扫描顶栏 0.5%..4.8% 标签条（~10ms，零 DBNet 开销），拦截商人交易/跳蚤市场/武器构建界面。"""
        if not self.enabled or bgr_frame is None or bgr_frame.size == 0:
            return None
        h, w = bgr_frame.shape[:2]
        if h < 360 or w < 640:
            return None
        y0 = max(0, int(round(h * 0.005)))
        y1 = max(y0 + 20, int(round(h * 0.048)))

        def _scan_strip(sx0: int, sx1: int) -> tuple[str, float]:
            strip = bgr_frame[y0:y1, sx0:sx1]
            if strip.size == 0:
                return "", 0.0
            scale_h = 40.0 / float(max(1, strip.shape[0]))
            new_w = max(64, min(720, int(round(strip.shape[1] * scale_h))))
            resized = cv2.resize(strip, (new_w, 40), interpolation=cv2.INTER_CUBIC)
            return self._run_rec_only(resized)

        # 同时扫描左顶栏 (0..42%，含角色/背包主标签与商人买卖) 与居中顶栏 (28%..72%，含“商人|跳蚤市场|拍卖”与“武器构建”)
        from tkf_price.vision.grid_detector import compute_ui_horizontal_bounds

        ui_x0, ui_w = compute_ui_horizontal_bounds(w, h)
        left_text, left_conf = _scan_strip(ui_x0, min(w, ui_x0 + max(120, int(round(ui_w * 0.42)))))
        if left_text and left_conf >= 0.45:
            # 若已明确包含背包主栏关键字（总览/装备/健康/技能/地图），绝不因主播顶栏滚动文字误杀真实背包！
            if any(k in left_text for k in ("总览", "装备", "装各", "健康", "技能", "character", "gear", "health")):
                return None
            # 中文商人页的购买、出售按钮在面板内部。只认同一条左上导航中的连续页签。
            if "交易任务服务" in re.sub(r"[\W_]+", "", left_text):
                return "trader_screen"
        mid_x0 = ui_x0 + int(round(ui_w * 0.28))
        mid_x1 = min(w, max(mid_x0 + 120, ui_x0 + int(round(ui_w * 0.72))))
        mid_text, mid_conf = _scan_strip(mid_x0, mid_x1)

        parts: list[str] = []
        if left_text and left_conf >= 0.45:
            parts.append(left_text)
        if mid_text and mid_conf >= 0.45:
            parts.append(mid_text)
        if not parts:
            return None
        text = " ".join(parts)
        low = text.lower()
        compact_low = low.replace(" ", "")
        # 1) 商人交易顶栏（BUY+SELL / TASKS+SERVICES / 购买+出售）
        if (
            ("buy" in low and "sell" in low)
            or ("tasks" in low and "services" in low)
            or ("购买" in text and "出售" in text)
        ):
            return "trader_screen"
        # 2) 跳蚤市场顶栏（含居中“商人|跳蚤市场|拍卖”/“DEALERS|FLEA MARKET|AUCTIONS”）
        if (
            any(k in text for k in ("跳蚤市场", "新报价单", "我的报价", "去除交换品"))
            or ("市场" in text and "拍卖" in text)
            or "fleamarket" in compact_low
            or "addoffer" in compact_low
            or ("dealers" in compact_low and "auctions" in compact_low)
        ):
            return "flea_market"
        # 3) 武器构建 / 改装顶栏
        if any(k in text for k in ("武器构建", "武器改装", "预设名称", "页设名称", "基础部件")) or (
            "editpreset" in compact_low or "weaponbuild" in compact_low or "weaponmodding" in compact_low
        ):
            return "weapon_modding"
        return None

    def read_slot_header(
        self,
        bgr_frame: np.ndarray,
        x: int,
        y: int,
        w: int,
        cell_px: float,
    ) -> str:
        """极速读取装备栏单格正上方的标题栏文字（如『臂带>』『眼部装备>』，~5ms rec-only），用于装备槽物理品类约束。"""
        if not self.enabled or bgr_frame is None or bgr_frame.size == 0 or cell_px < 36.0:
            return ""
        fh, fw = bgr_frame.shape[:2]
        hy0 = max(0, y - int(round(cell_px * 0.48)))
        hy1 = min(fh, max(hy0 + 8, y + 3))
        # 当 1×1 臂带框居中于 2×1 外槽时，外槽左对齐标题『臂带』位于框左侧约 0.5~0.75 格处
        pad_left = int(round(cell_px * 0.75)) if w < int(round(cell_px * 1.45)) else 6
        hx0 = max(0, x - pad_left)
        hx1 = min(fw, x + max(w, int(round(cell_px * 1.6))))
        if hy1 - hy0 < 8 or hx1 - hx0 < 24:
            return ""
        strip = bgr_frame[hy0:hy1, hx0:hx1]
        scale_h = 36.0 / float(max(1, strip.shape[0]))
        new_w = max(32, min(320, int(round(strip.shape[1] * scale_h))))
        resized = cv2.resize(strip, (new_w, 36), interpolation=cv2.INTER_CUBIC)
        text, conf = self._run_rec_only(resized)
        return text if (text and conf >= 0.45) else ""

    def is_active_gear_screen(self, bgr_frame: np.ndarray) -> bool:
        """极速校验顶栏是否为激活态的塔科夫『装备』页（~6ms rec-only），兜底拯救暗夜/重弹窗被 Canny 误拒的真实背包。

        严守负样本零放行：
        1) 左顶栏必须同时包含『装备』与至少 1 个同排角色标签（总览/健康/技能/地图/任务）；
        2) 顶栏最亮激活标签高亮峰必须位于第 2 栏『装备』区 (x_center ∈ [0.055, 0.165]) 且明显高于其余暗标签，
           从而彻底排除『总览』(Tab #1, <0.05) 与『任务』(Tab #6, >0.24) 等非背包角色页！
        """
        if not self.enabled or bgr_frame is None or bgr_frame.size == 0:
            return False
        h, w = bgr_frame.shape[:2]
        if h < 640 or w < 1000:
            return False
        from tkf_price.vision.grid_detector import compute_ui_horizontal_bounds

        ui_x0, ui_w = compute_ui_horizontal_bounds(w, h)
        y0 = max(0, int(round(h * 0.004)))
        y1 = max(y0 + 18, int(round(h * 0.044)))
        x1 = min(w, ui_x0 + max(240, int(round(ui_w * 0.42))))
        strip = bgr_frame[y0:y1, ui_x0:x1]
        if strip.size == 0:
            return False

        # 1) 激活标签亮条水平峰值定位（< 0.3ms，相对 16:9 主 UI 宽度计算兼容 21:9 带鱼屏）
        v_col = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)[:, :, 2].mean(axis=0)
        win = max(20, int(round(ui_w * 0.042)))
        if v_col.size <= win:
            return False
        sm = np.convolve(v_col, np.ones(win, dtype=np.float32) / float(win), mode="valid")
        peak_i = int(np.argmax(sm))
        peak_xc = (peak_i + win * 0.5) / float(max(1, ui_w))
        peak_v = float(sm[peak_i])
        med_v = float(np.median(sm))
        if not (0.055 <= peak_xc <= 0.165 and peak_v >= med_v + 18.0 and peak_v >= 115.0):
            return False

        # 2) 单行 rec-only 核验顶栏确实为角色『装备』导航条
        scale_h = 40.0 / float(max(1, strip.shape[0]))
        new_w = max(64, min(720, int(round(strip.shape[1] * scale_h))))
        resized = cv2.resize(strip, (new_w, 40), interpolation=cv2.INTER_CUBIC)
        text, conf = self._run_rec_only(resized)
        if not text or conf < 0.55:
            return False
        low = text.lower()
        has_gear = ("装备" in text) or ("装各" in text) or ("gear" in low)
        has_sibling = any(
            k in text for k in ("总览", "健康", "技能", "地图", "任务")
        ) or any(k in low for k in ("overall", "health", "skills", "tasks"))
        return bool(has_gear and has_sibling)

    @staticmethod
    def _repeated_digit_span(ink: np.ndarray, cell_h: int, digits: str) -> tuple[int, int, int] | None:
        """窄字体相邻数字粘连时，通过最右两字的笔画相似度寻找字距。"""
        cols = np.flatnonzero(ink.sum(axis=0) >= 80)
        if not cols.size or cols[-1] < .87 * ink.shape[1]:
            return None
        end = int(cols[-1]) + 1
        best, pitch = 0.0, 0
        for step in range(max(3, round(.055 * cell_h)), round(.132 * cell_h) + 1):
            if 2 * step > end:
                break
            last = ink[:, end - step:end]
            if np.count_nonzero(last > 30) < 4:
                continue
            prior = ink[:, end - 2 * step:end - step]
            score = float(cv2.matchTemplate(last, prior, cv2.TM_CCORR_NORMED)[0, 0])
            if score > best:
                best, pitch = score, step
        if best < .85:
            return None
        last = ink[:, end - pitch:end]
        left = end - 2 * pitch
        while left >= pitch:
            other = ink[:, left - pitch:left]
            if cv2.matchTemplate(last, other, cv2.TM_CCORR_NORMED)[0, 0] < .82:
                break
            left -= pitch
        prefix = digits.rstrip(digits[-1])
        count = len(prefix) + (end - left) // pitch
        return count, left - len(prefix) * pitch, end

    def _check_currency_digits(self, crop: np.ndarray, raw: str, qty: int, limit: int) -> int:
        """仅在数字轮廓与整行读数的位数冲突时，复核连续相同的数字。"""
        digits = str(qty)
        if len(digits) < 2 or raw.strip() != digits:
            return qty

        h, w = crop.shape[:2]
        strip = crop[round(h * .74):-1, 1:-1]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        value = hsv[:, :, 2]
        dark = cv2.erode(value, np.ones((4, 4), np.uint8), anchor=(1, 1))
        strokes = (hsv[:, :, 1] < 90) & (value >= 87)
        contrast = value - dark
        # 字体粗细和抗锯齿会让相邻字相连，或让较暗的笔画消失。保留最完整的对齐行。
        tight = None
        count = 0
        for level in (115, 95, 135, 155, 175, 75):
            mask = (strokes & (contrast >= level)).astype(np.uint8)
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            row = sorted(
                (x, y, x + a, y + b) for x, y, a, b, area in stats[1:].tolist()
                if area >= 4 and h * .06 <= b <= h * .18 and a <= h * .14
                and y + b >= len(strip) - h * .12
            )
            if not max(2, count + 1) <= len(row) <= len(str(limit)):
                continue
            left, right = row[0][0], row[-1][2]
            top, bottom = min(g[1] for g in row), max(g[3] for g in row)
            if left == 0 or not .88 * w <= right < w - 2 or top == 0:
                continue
            if not .085 * h <= bottom - top <= .18 * h:
                continue
            centers = [(x0 + x1) / 2 for x0, _, x1, _ in row]
            gaps = [b - a for a, b in zip(centers, centers[1:], strict=False)]
            if min(gaps) < .05 * h or max(gaps) > min(.14 * h, 1.55 * min(gaps)):
                continue
            if any(b - t < .65 * (bottom - top) for _, t, _, b in row):
                continue
            count = len(row)
            tight = strip[top - 1:bottom + 1, max(0, left - 2):right + 2]
        if count == len(digits):
            return qty
        # 字距只能为连续的尾数提供证据，不能据此补其他位置，或缩短已有的金额。
        tail_only = False
        if count < len(digits):
            ink = np.maximum(contrast.astype(np.float32) - 50, 0) * (hsv[:, :, 1] < 95)
            ink[:round(h * .78) - round(h * .74)] = 0
            span = self._repeated_digit_span(ink, h, digits)
            if span is not None:
                length, x0, x1 = span
                if len(digits) < length <= len(str(limit)) and x0 > 0:
                    ys = np.flatnonzero(ink[:, x0:x1].sum(axis=1) >= 80)
                    if ys.size and .08 * h <= ys[-1] - ys[0] + 1 <= .19 * h:
                        count = length
                        tight = strip[max(0, ys[0] - 1):ys[-1] + 2, x0 - 1:x1 + 2]
                        tail_only = True
        if tight is None:
            return qty

        scale = 38.0 / len(tight)
        up = cv2.resize(tight, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(up, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        text, conf = self._run_rec_only(padded)
        text = text.strip()
        if not .95 <= conf <= 1.0 or len(text) != count or not text.isascii() or not text.isdigit():
            return qty
        # 缩短金额只允许减少末位的重复次数。紧裁若只保留了后缀，可能丢了暗淡的首位。
        if tail_only:
            if text != digits + digits[-1] * (count - len(digits)):
                return qty
        elif count < len(digits):
            if (
                digits.endswith(text) or text[-1] != digits[-1]
                or digits.rstrip(digits[-1]) != text.rstrip(text[-1])
            ):
                return qty
        # 数字增加时，新增的每一位必须是同一段重复数字。
        elif not any(
            text == digits[:i] + digit * (count - len(digits)) + digits[i:]
            for i, digit in enumerate(digits)
        ):
            return qty
        return self._parse_stack_qty(text, limit) or qty

    def read_stack_count(self, bgr_crop: np.ndarray, max_stack: int = 1000) -> int:
        """从右下角读取堆叠数。游戏币保留完整底行，避免截掉长金额的首位。"""
        if not self.enabled or max_stack <= 1:
            return 1
        h, w = bgr_crop.shape[:2]
        if h < 24 or w < 24:
            return 1

        is_currency = max_stack >= 1000
        if is_currency:
            def _has_leading_zero(raw_t: str) -> bool:
                s = raw_t.strip().rsplit("/", 1)[-1].strip()
                return len(s) >= 2 and s[0] == "0" and s[1].isdigit()

            y0 = max(0, int(round(h * 0.66)))
            x0 = max(0, int(round(w * 0.02)))
            roi_c = bgr_crop[y0 : max(y0 + 6, h - 1), x0:w]
            if roi_c.size == 0:
                return 1
            scale_c = max(3.0, 48.0 / float(max(1, roi_c.shape[0])))
            lum = np.maximum(roi_c[:, :, 1], roi_c[:, :, 2])
            up_l = cv2.resize(lum, None, fx=scale_c, fy=scale_c, interpolation=cv2.INTER_CUBIC)
            pad_l = cv2.copyMakeBorder(
                cv2.cvtColor(up_l, cv2.COLOR_GRAY2BGR),
                6, 6, 12, 12, cv2.BORDER_CONSTANT, value=(15, 15, 15),
            )
            t1, c1 = self._run_rec_only(pad_l)
            q1 = self._parse_stack_qty(t1, max_stack)
            # 若读出前导 '0'（如 '037' 实为被裁掉首位 '1' 的 '1037'），绝不提前返回！
            if q1 is not None and c1 >= 0.86 and not _has_leading_zero(t1):
                return self._check_currency_digits(bgr_crop, t1, q1, max_stack)

            up_bgr = cv2.resize(roi_c, None, fx=scale_c, fy=scale_c, interpolation=cv2.INTER_CUBIC)
            pad_bgr = cv2.copyMakeBorder(
                up_bgr, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=(15, 15, 15)
            )
            t2, c2 = self._run_rec_only(pad_bgr)
            q2 = self._parse_stack_qty(t2, max_stack)

            inv = 255 - cv2.normalize(up_l, None, 0, 255, cv2.NORM_MINMAX)
            pad_inv = cv2.copyMakeBorder(
                cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR),
                8, 8, 14, 14, cv2.BORDER_CONSTANT, value=(245, 245, 245),
            )
            t3, c3 = self._run_rec_only(pad_inv)
            q3 = self._parse_stack_qty(t3, max_stack)

            raw_trials: list[tuple[str, int | None, float]] = [
                (t1, q1, c1),
                (t2, q2, c2),
                (t3, q3, c3),
            ]
            # 补查 1：右 75% BGR 避开左下角带出对勾 ✓/钞票边（救回 extra_13 1149₽、scale_06 76$！）
            roi_r = bgr_crop[max(0, int(round(h * 0.68))) : h - 1, max(0, int(round(w * 0.25))) : w - 1]
            if roi_r.size > 0 and roi_r.shape[0] >= 5 and roi_r.shape[1] >= 8:
                up_r = cv2.resize(roi_r, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                pad_r = cv2.copyMakeBorder(up_r, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(20, 20, 20))
                tr, cr = self._run_rec_only(pad_r)
                raw_trials.append((tr, self._parse_stack_qty(tr, max_stack), cr))

            # 补查 2：若任一通道出现前导 '0'（如 '037'），放宽至全宽 x=0, y=0.64 补抓被截的首位数字（救回 beg_04 1037€！）
            if any(_has_leading_zero(rt) for rt, _, _ in raw_trials):
                roi_w = bgr_crop[max(0, int(round(h * 0.64))) : h - 1, 0 : max(1, w - 1)]
                if roi_w.size > 0 and roi_w.shape[0] >= 5 and roi_w.shape[1] >= 8:
                    up_w = cv2.resize(roi_w, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                    pad_w = cv2.copyMakeBorder(up_w, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(20, 20, 20))
                    tw, cw = self._run_rec_only(pad_w)
                    raw_trials.append((tw, self._parse_stack_qty(tw, max_stack), cw))

            cands = [
                (rt, q_v, c_v, _has_leading_zero(rt))
                for rt, q_v, c_v in raw_trials
                if q_v is not None and c_v >= 0.45
            ]
            # 补查 3：若 rec-only 通道均未达高置信 (>=0.70，如 PP-OCRv5 对带暗边现金框返回空或 scale_03/06 美元 75/76、cn_07 欧元 68），
            # 切至底 35% 右 70% (x=0.30, y=0.65) 3.5× 走 DBNet det+rec 精定位数字框（仅对极少数现金格生效，单格 <6ms，置信 98%~99.5%！）
            if (not cands) or max(c_v for _, _, c_v, _ in cands) < 0.70:
                roi_r70 = bgr_crop[max(0, int(round(h * 0.65))) : h - 1, max(0, int(round(w * 0.30))) : w - 1]
                if roi_r70.size > 0 and roi_r70.shape[0] >= 5 and roi_r70.shape[1] >= 8:
                    up_r70 = cv2.resize(roi_r70, None, fx=3.5, fy=3.5, interpolation=cv2.INTER_CUBIC)
                    pad_r70 = cv2.copyMakeBorder(up_r70, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(18, 18, 18))
                    det_lines = self._run_ocr(pad_r70)
                    # 按文本框右缘降序取最靠右有效现金数字，彻底避开左下角 ✓ 对勾干扰
                    det_parsed: list[tuple[float, str, int, float]] = []
                    for box_d, txt_d, conf_d in det_lines:
                        q_d = self._parse_stack_qty(txt_d, max_stack)
                        if q_d is not None and conf_d >= 0.65:
                            max_xd = max(float(p[0]) for p in box_d)
                            det_parsed.append((max_xd, txt_d, q_d, float(conf_d)))
                    if det_parsed:
                        det_parsed.sort(key=lambda item_d: (-item_d[0], -item_d[3]))
                        _, td_best, qd_best, cd_best = det_parsed[0]
                        cands.append((td_best, qd_best, cd_best, _has_leading_zero(td_best)))
            if cands:
                # 若存在无前导零的完整长数字精确包尾前导零截断数字（如 '1037' 包尾 '037'），直接采用完整数！
                lz_tails = {
                    rt.strip().rsplit("/", 1)[-1].strip()
                    for rt, _, _, is_lz in cands
                    if is_lz
                }
                if lz_tails:
                    full_non_lz = [
                        (c_v, q_v)
                        for rt, q_v, c_v, is_lz in cands
                        if not is_lz
                        and any(str(q_v).endswith(tail) and len(str(q_v)) > len(tail) for tail in lz_tails)
                    ]
                    if full_non_lz:
                        return max(full_non_lz)[1]

                # 优先完整且高置信的更长数字（如 '1149' conf=0.874 严格包尾 '149' conf=0.727）
                non_lz_cands = [(q_v, c_v) for _, q_v, c_v, is_lz in cands if not is_lz]
                use_cands = non_lz_cands if non_lz_cands else [(q_v, c_v) for _, q_v, c_v, _ in cands]
                best_conf_by_q: dict[int, float] = {}
                for q_v, c_v in use_cands:
                    best_conf_by_q[q_v] = max(best_conf_by_q.get(q_v, 0.0), c_v)
                for q_long, c_long in sorted(best_conf_by_q.items(), key=lambda kv: (-len(str(kv[0])), -kv[1])):
                    s_long = str(q_long)
                    if c_long >= 0.85 and any(
                        q_sh != q_long
                        and s_long.endswith(str(q_sh))
                        and c_long > best_conf_by_q[q_sh]
                        for q_sh in best_conf_by_q
                    ):
                        return q_long

                counts: dict[int, float] = {}
                for q_v, c_v in use_cands:
                    counts[q_v] = counts.get(q_v, 0.0) + c_v
                best_q = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
                best_text = max((c, rt) for rt, q, c, _ in cands if q == best_q)[1]
                return self._check_currency_digits(bgr_crop, best_text, best_q, max_stack)
            return 1

        # 1080p+ 可堆叠弹药底行取底 28%
        y0 = max(0, int(round(h * 0.72)))
        x0 = max(0, int(round(w * 0.42)))
        roi = bgr_crop[y0 : max(y0 + 6, h - 1), x0:w]
        if roi.size == 0:
            return 1

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        value = hsv[:, :, 2]
        neutral = hsv[:, :, 1] < 115
        bright = ((value > 122) & neutral).astype(np.uint8)
        # 暗底上的模糊数字有时只剩几处笔尖超过亮度门槛。保留原有的亮笔画
        # 作为锚点，只用较暗的中性笔画扩展定位框；OCR 继续读取未改色的原图。
        if cv2.countNonZero(bright) >= 4 and int(value[bright != 0].max()) < 180:
            background = float(np.median(value))
            if background < 65:
                expanded = ((value > max(65.0, background + 35.0)) & neutral).astype(np.uint8)
                if cv2.countNonZero(expanded) <= 0.30 * expanded.size:
                    count, labels = cv2.connectedComponents(expanded, connectivity=8)
                    anchored = np.zeros(count, dtype=np.uint8)
                    anchored[labels[bright != 0]] = 1
                    bright = anchored[labels]

        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
        rh, rw = roi.shape[:2]

        glyphs: list[tuple[int, int, int, int]] = []
        components: list[tuple[int, int, int, int]] = []
        for i in range(1, n_cc):
            gx = int(stats[i, cv2.CC_STAT_LEFT])
            gy = int(stats[i, cv2.CC_STAT_TOP])
            gw = int(stats[i, cv2.CC_STAT_WIDTH])
            gh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            components.append((gx, gy, gx + gw, gy + gh))
            if gh < max(4, int(rh * 0.28)) or gh > int(rh * 0.98):
                continue
            if gw < 1 or gw > int(rw * 0.72) or area < 4:
                continue
            glyphs.append((gx, gy, gx + gw, gy + gh))

        if glyphs:
            glyphs.sort(key=lambda g: g[2], reverse=True)
            anchor = glyphs[0]
            if anchor[2] >= int(rw * 0.40):
                kept = [anchor]
                cur_left = anchor[0]
                ref_cy = 0.5 * (anchor[1] + anchor[3])
                ref_h = float(anchor[3] - anchor[1])
                for g in glyphs[1:]:
                    gap = cur_left - g[2]
                    g_cy = 0.5 * (g[1] + g[3])
                    g_h = float(g[3] - g[1])
                    # 放宽瘦高数字 '1' 与宽间距（1.25*ref_h）的容忍度，杜绝 181664 -> 1664 截断！
                    if (
                        gap <= max(6.0, ref_h * 1.25)
                        and abs(g_cy - ref_cy) <= max(3.5, ref_h * 0.45)
                        and g_h >= ref_h * 0.42
                    ):
                        kept.append(g)
                        cur_left = min(cur_left, g[0])
                    elif gap > max(10.0, ref_h * 1.8):
                        break
                tx0 = max(0, min(g[0] for g in kept) - 3)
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
        if tight.shape[0] < 5 or tight.shape[1] < 3:
            return 1

        # 小标点或暗笔画若被紧裁排除，单独数字的高置信不能证实整行是数量。
        context_risk = False
        if glyphs:
            kept_set = set(kept)
            text_left = min(g[0] for g in kept)
            text_right = max(g[2] for g in kept)
            text_top = min(g[1] for g in kept)
            text_bottom = max(g[3] for g in kept)
            reach = max(10, int(ref_h * 1.8))
            nearby_left = max(0, text_left - reach)
            nearby_right = min(rw, text_right + reach)
            context_risk = any(
                g not in kept_set and g[0] < nearby_right and g[2] > nearby_left
                and g[1] < text_bottom and g[3] > text_top
                for g in components
            )
            # 只把高于局部背景的中性笔画作为暗部证据，均匀灰底不触发补读。
            nearby_v = hsv[ty0:ty1, nearby_left:nearby_right, 2]
            outside = np.ones(nearby_v.shape, dtype=bool)
            outside[:, max(0, tx0 - nearby_left):max(0, tx1 - nearby_left)] = False
            if np.any(outside):
                background_v = float(np.median(nearby_v[outside]))
                soft = outside & (nearby_v > max(55.0, background_v)) & (
                    hsv[ty0:ty1, nearby_left:nearby_right, 1] < 115
                )
                context_risk = context_risk or bool(np.any(soft))

        context_trial: tuple[str, float] | None = None

        def finish_count(quantity: int) -> int:
            if quantity <= 1 or not context_risk:
                return quantity
            # 只对可疑紧裁的多件结果补读已取出的宽底行，不改写合法数字候选。
            if context_trial is not None:
                context_text, context_conf = context_trial
            else:
                context_up = cv2.resize(roi, None, fx=3.5, fy=3.5, interpolation=cv2.INTER_CUBIC)
                context_pad = cv2.copyMakeBorder(
                    context_up, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(18, 18, 18)
                )
                context_text, context_conf = self._run_rec_only(context_pad)
            invalid_number = re.fullmatch(
                r"(?:[+\-−]\s*\d+|\d+\s*[./]\s*\d+)", context_text.strip()
            )
            if context_conf >= 0.55 and invalid_number is not None:
                return 1
            return quantity

        target_sh = 36
        scale = float(target_sh) / float(tight.shape[0])
        new_w = max(18, int(round(tight.shape[1] * scale)))

        up = cv2.resize(tight, (new_w, target_sh), interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(up, 5, 5, 10, 10, cv2.BORDER_CONSTANT, value=(16, 18, 21))

        text, conf = self._run_rec_only(padded)
        qty = self._parse_stack_qty(text, max_stack)
        if qty is not None and conf >= 0.55:
            return finish_count(qty)

        up_v = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)[:, :, 2]
        v_max = max(140.0, float(np.percentile(up_v, 98)))
        v_soft = np.clip(((up_v.astype(np.float32) - 55.0) / max(30.0, v_max - 55.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
        inv_bgr = cv2.cvtColor(255 - v_soft, cv2.COLOR_GRAY2BGR)
        inv_pad = cv2.copyMakeBorder(
            inv_bgr, 5, 5, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        text2, conf2 = self._run_rec_only(inv_pad)
        qty2 = self._parse_stack_qty(text2, max_stack)
        best_qty, best_conf = (qty2, conf2) if (qty2 is not None and (qty is None or conf2 > conf)) else (qty, conf)
        # 若连通域紧裁双通道均低置信 (<0.55，如左下角 ✓ 勾被截成低置信 '7' 0.364)，
        # 启用右下角 55% 彩色 3.5× 补读（救回 extra_05 7N1 30发 0.998），且绝不放行 <0.50 低置信单数字幻觉！
        if best_qty is None or best_conf < 0.55:
            roi_fb = bgr_crop[max(0, int(round(h * 0.70))) : h - 1, max(0, int(round(w * 0.45))) : w - 1]
            if roi_fb.size > 0 and roi_fb.shape[0] >= 5 and roi_fb.shape[1] >= 8:
                up_fb = cv2.resize(roi_fb, None, fx=3.5, fy=3.5, interpolation=cv2.INTER_CUBIC)
                pad_fb = cv2.copyMakeBorder(up_fb, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(18, 18, 18))
                tfb, cfb = self._run_rec_only(pad_fb)
                context_trial = (tfb, cfb)
                qfb = self._parse_stack_qty(tfb, max_stack)
                if qfb is not None and cfb >= 0.55 and (best_qty is None or cfb > best_conf):
                    return finish_count(qfb)
        if best_qty is not None and best_conf >= 0.50:
            return finish_count(best_qty)
        return 1

    @staticmethod
    def _parse_stack_qty(text: str, max_stack: int) -> int | None:
        if not text:
            return None
        raw = text.strip()
        if "/" in raw:
            # 资源比值不是堆叠数；仅保留货币左侧独立笔画的既有兼容格式。
            if max_stack < 1000 or re.fullmatch(r"0?\s*/\s*[^/]+", raw) is None:
                return None
            raw = raw.split("/", 1)[1].strip()
        if max_stack >= 1000:
            raw = raw.lstrip("✓✔").strip()
            if raw[:1] in ("₽", "$", "€"):
                raw = raw[1:].strip()
            elif raw[-1:] in ("₽", "$", "€"):
                raw = raw[:-1].strip()
        # 形近字符可作为数字，但整段文本必须满足数量格式，不能从标签中提取数字子串。
        cleaned = (
            raw
            .replace("B", "8")
            .replace("S", "5")
            .replace("Z", "2")
            .replace("O", "0")
            .replace("o", "0")
            .replace("l", "1")
            .replace("I", "1")
        )
        if max_stack >= 1000:
            suffix = cleaned[-1:] if cleaned[-1:] in ("k", "K") else ""
            number = cleaned[:-1].strip() if suffix else cleaned
            if re.fullmatch(r"\d{1,3}(?:,\d{3})+", number):
                number = number.replace(",", "")
            elif re.fullmatch(r"\d{1,3}(?:\s+\d{3})+", number):
                number = re.sub(r"\s+", "", number)
            elif not suffix:
                # 保留一个独立左侧噪声字形加短金额；不合并成更大的金额。
                left_noise = re.fullmatch(r"\d\s+(\d{1,2})", number)
                if left_noise is not None:
                    number = left_noise.group(1)
            cleaned = number + suffix
        m = _STACK_NUM_RE.fullmatch(cleaned)
        if m is None:
            return None
        whole, _, fraction = m.group(1).partition(".")
        if (fraction or m.group(2)) and (max_stack < 1000 or not m.group(2)):
            return None
        fraction = fraction.rstrip("0")
        if len(fraction) > 3:
            return None
        try:
            qty = int(whole)
            if m.group(2):
                qty = qty * 1000 + int(fraction.ljust(3, "0") or "0")
        except ValueError:
            return None
        if 1 <= qty <= max_stack:
            return qty
        return None

    def read_hover_tooltip(
        self,
        bgr_frame: np.ndarray,
        cursor_x: int,
        cursor_y: int,
        cell_px: float = 63.0,
    ) -> tuple[str, float]:
        """读取鼠标悬停时弹出的塔科夫原生纯黑细框物品全名 Tooltip（绝不回退扫描相邻仓库格）。"""
        if not self.enabled or bgr_frame is None or bgr_frame.size == 0:
            return "", 0.0

        fh, fw = bgr_frame.shape[:2]
        scale = max(0.75, cell_px / 63.0)

        # 塔科夫 Tooltip 在屏幕右侧会自动左翻，左右对称搜索并留足上方/下方余量
        x0 = max(0, int(round(cursor_x - 480 * scale)))
        x1 = min(fw, int(round(cursor_x + 480 * scale)))
        y0 = max(0, int(round(cursor_y - 160 * scale)))
        y1 = min(fh, int(round(cursor_y + 120 * scale)))
        if x1 - x0 < 40 or y1 - y0 < 20:
            return "", 0.0

        roi = bgr_frame[y0:y1, x0:x1]
        rel_cx = float(cursor_x - x0)
        rel_cy = float(cursor_y - y0)
        tooltip_crop = self._locate_tooltip_bar(roi, scale, rel_cursor=(rel_cx, rel_cy))
        if tooltip_crop is None or tooltip_crop.size == 0:
            # 未定位到真实纯黑灰框 Tooltip 时立即返回空，严禁回退扫描周围仓库格把邻格 "40/40" 误读成物品全名！
            return "", 0.0

        # 精确定位到单行 Tooltip 后，优先直跑 rec-only（< 10ms！）
        th, tw = tooltip_crop.shape[:2]
        if th >= 10 and tw >= 30:
            new_w = max(48, min(960, int(round(tw * (40.0 / th)))))
            up = cv2.resize(tooltip_crop, (new_w, 40), interpolation=cv2.INTER_CUBIC)
            t_rec, c_rec = self._run_rec_only(up)
            t_clean = t_rec.strip()
            if len(t_clean) >= 2 and c_rec >= 0.72:
                return t_clean, float(c_rec)

        factor = 2.0 if scale < 1.25 else 1.5
        up = cv2.resize(tooltip_crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        lines = self._run_ocr(up)
        if not lines:
            return "", 0.0

        valid = [ln for ln in lines if len(ln[1].strip()) >= 2]
        chosen = max(valid or lines, key=lambda ln: (ln[2], len(ln[1])))
        return chosen[1].strip(), float(chosen[2])

    @staticmethod
    def _locate_tooltip_bar(
        roi: np.ndarray,
        scale: float,
        rel_cursor: tuple[float, float] | None = None,
    ) -> np.ndarray | None:
        """定位塔科夫纯黑细灰框 Tooltip 横条（RETR_EXTERNAL 纯黑轮廓 + 四边灰框校验，彻底防止与暗色仓库底粘连）。"""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        rh, rw = gray.shape[:2]
        min_h = max(14, int(round(18 * scale)))
        max_h = max(min_h + 12, int(round(62 * scale)))
        min_w = max(44, int(round(52 * scale)))

        best_box: tuple[int, int, int, int] | None = None
        best_rank: tuple[int, float, int] = (-1, -1e9, 0)

        for dark_thr in (12, 20):
            dark = (gray <= dark_thr).astype(np.uint8) * 255
            contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if not (min_h <= bh <= max_h and bw >= min_w):
                    continue
                if bw < bh * 1.4:
                    continue
                inner = gray[by : by + bh, bx : bx + bw]
                if inner.size == 0:
                    continue
                dark_ratio = float(np.mean(inner <= dark_thr + 4))
                if dark_ratio < 0.55:
                    continue
                # 塔科夫中文 Tooltip 灰白字亮度常见于 105..160，使用 >=95 兼顾所有清晰度
                text_ratio = float(np.mean(inner >= 95))
                if text_ratio < 0.012 or text_ratio > 0.45:
                    continue
                # 校验上下细灰边框（塔科夫原生 Tooltip 外框亮度约 60..115），彻底排除普通纯黑背景洞
                top_strip = gray[max(0, by - 2) : by, bx : bx + bw] if by >= 1 else np.empty((0,), dtype=np.uint8)
                bot_strip = (
                    gray[by + bh : min(rh, by + bh + 2), bx : bx + bw]
                    if (by + bh + 1) <= rh
                    else np.empty((0,), dtype=np.uint8)
                )
                top_b = float(np.percentile(top_strip, 70)) if top_strip.size > 0 else 0.0
                bot_b = float(np.percentile(bot_strip, 70)) if bot_strip.size > 0 else 0.0
                if top_b < 42.0 or bot_b < 42.0:
                    continue

                # 优先选择紧邻光标的真实 Tooltip 框（若未传光标则按面积优先）
                if rel_cursor is not None:
                    rcx, rcy = rel_cursor
                    box_cx = bx + bw * 0.5
                    box_cy = by + bh * 0.5
                    dist = abs(box_cx - rcx) * 0.5 + abs(box_cy - rcy)
                    rank = (1 if dark_thr == 12 else 0, -dist, bw * bh)
                else:
                    rank = (1 if dark_thr == 12 else 0, 0.0, bw * bh)
                if rank > best_rank:
                    best_rank = rank
                    best_box = (bx, by, bw, bh)
            if best_box is not None:
                break

        if best_box is None:
            return None
        bx, by, bw, bh = best_box
        return roi[by : by + bh, bx : bx + bw]

    @staticmethod
    def _tight_trim_title_bar(bgr_crop: np.ndarray) -> np.ndarray | None:
        """紧裁检视窗标题单行条，剔除右侧大片纯黑空白；若无亮字像素直接返回 None（0.05ms 快速拒杀假标题栏）。"""
        h, w = bgr_crop.shape[:2]
        gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
        bright_mask = gray > 100
        if float(np.mean(bright_mask)) < 0.002:
            return None
        col_has = np.any(bright_mask, axis=0)
        xs = np.flatnonzero(col_has)
        if xs.size < 4:
            return None
        pad_x = max(6, int(round(h * 0.35)))
        x0 = max(0, int(xs[0]) - pad_x)
        x1 = min(w, int(xs[-1]) + 1 + pad_x)
        row_has = np.any(bright_mask[:, x0:x1], axis=1)
        ys = np.flatnonzero(row_has)
        if ys.size < 4:
            return None
        pad_y = max(2, int(round(h * 0.14)))
        y0 = max(0, int(ys[0]) - pad_y)
        y1 = min(h, int(ys[-1]) + 1 + pad_y)
        return bgr_crop[y0:y1, x0:x1]

    def read_inspect_title(self, bgr_crop: np.ndarray) -> tuple[str, float]:
        """读取物品/武器检视窗标题栏或子分类行文本（Tier S-2：先 ~4ms 紧裁 rec-only，低置信再回退 DBNet，省 400–850ms）。"""
        if not self.enabled or bgr_crop is None or bgr_crop.size == 0:
            return "", 0.0
        h, w = bgr_crop.shape[:2]
        if h < 8 or w < 24:
            return "", 0.0

        trimmed = self._tight_trim_title_bar(bgr_crop)
        if trimmed is None or trimmed.size == 0:
            return "", 0.0

        th, tw = trimmed.shape[:2]
        # 1) 极速单行 rec-only（~4ms）：绝大多数检视窗标题栏与子分类行是标准单行，直接命中可跳过 150-190ms DBNet
        target_h = 40
        new_w = max(48, min(960, int(round(tw * (float(target_h) / max(1, th))))))
        up_line = cv2.resize(trimmed, (new_w, target_h), interpolation=cv2.INTER_CUBIC)
        t_rec_raw, c_rec_raw = self._run_rec_only(up_line)
        t_rec = t_rec_raw.strip()
        c_rec = float(c_rec_raw)
        if len(t_rec) >= 2 and c_rec >= 0.72:
            return t_rec, c_rec

        # 2) 低置信 / 空结果时再回退 DBNet（同样在紧裁条上跑，比整条黑栏快 2–3×）
        scale = 2.0 if th < 34 else 1.5
        up = cv2.resize(trimmed, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        lines = self._run_ocr(up)
        if lines:
            valid = [ln for ln in lines if ln[1].strip() and float(ln[2]) >= 0.45]
            if valid:
                valid.sort(key=lambda ln: min(p[0] for p in ln[0]) if ln[0] else 0.0)
                text = " ".join(ln[1].strip() for ln in valid).strip()
                conf = float(sum(float(ln[2]) for ln in valid) / len(valid))
                if len(text) >= 2 and (conf >= c_rec or len(t_rec) < 2):
                    return text, conf
        return (t_rec, c_rec) if len(t_rec) >= 2 else ("", 0.0)

    def read_mag_capacity(self, bgr_crop: np.ndarray) -> int:
        """读取武器检视窗弹匣槽右下角 '16/20'、'0/50'、'7/30' 文本中的弹匣最大容量（如 20/30/50），失败返回 0。"""
        if not self.enabled or bgr_crop is None or bgr_crop.size == 0:
            return 0
        h, w = bgr_crop.shape[:2]
        if h < 32 or w < 32:
            return 0
        corner = bgr_crop[int(h * 0.64) : h - 1, int(w * 0.25) : w - 1]
        if corner.size == 0:
            return 0
        gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray > 145)) < 0.012:
            return 0
        up = cv2.resize(corner, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        t_rec, c_rec = self._run_rec_only(up)
        if c_rec >= 0.55 and "/" in t_rec:
            m = re.search(r"/\s*(\d{1,3})", t_rec)
            if m:
                cap = int(m.group(1))
                if 4 <= cap <= 120:
                    return cap
        lines = self._run_ocr(up)
        for _, txt, cf in lines:
            if cf >= 0.50 and "/" in txt:
                m = re.search(r"/\s*(\d{1,3})", txt)
                if m:
                    cap = int(m.group(1))
                    if 4 <= cap <= 120:
                        return cap
        return 0
