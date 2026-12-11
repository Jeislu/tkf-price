"""Step 4B-5 纯 ONNX Runtime Apache-2.0 RTMDet-tiny 四类检测器（零 PyTorch / 零 AGPL 依赖）。

单次 CPU 前向（1024×640 纵横比匹配，~25–31ms）同步输出 4 类塔科夫 UI 框：
  0: item_box        — 已占物品格（含 1080p/2K、滚动截半、旋转长枪、多层弹窗内部与角色装备槽）
  1: popup_window    — 浮动容器弹窗
  2: inspect_window  — 武器/单品检视弹窗
  3: shortname_text  — 物品右上角紧凑简称文本框（直喂 rec-only，结构性取代 Wave 2/3 拼图 DBNet）

全部遵循 CPUExecutionProvider 零告警稳定路径，彻底清除维护期 DirectML 死代码。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from tkf_price.models import GridCellBox

logger = logging.getLogger(__name__)

RTMDET_MODEL_FILENAME = "rtmdet_tiny_tarkov_4cls.onnx"
RTMDET_INPUT_W = 1024
RTMDET_INPUT_H = 640
RTMDET_MIN_BYTES = 2_000_000

CLS_ITEM_BOX = 0
CLS_POPUP_WINDOW = 1
CLS_INSPECT_WINDOW = 2
CLS_SHORTNAME_TEXT = 3


@dataclass(slots=True)
class DetBox:
    """单条检测框（原图像素坐标系，与历史 YoloBox 字段完全兼容）。"""

    x: int
    y: int
    w: int
    h: int
    conf: float
    cls_id: int


@dataclass
class RtmDetDetectionResult:
    """单帧四类检测输出：物品格 / 容器弹窗 / 检视弹窗 / 右上角紧凑简称框。"""

    items: list[DetBox] = field(default_factory=list)
    popups: list[DetBox] = field(default_factory=list)
    inspects: list[DetBox] = field(default_factory=list)
    shortnames: list[DetBox] = field(default_factory=list)
    elapsed_ms: float = 0.0


def match_shortnames_to_cells(
    cells: list[GridCellBox],
    shortnames: list[DetBox],
    min_containment: float = 0.72,
) -> dict[tuple[int, int, int, int], DetBox]:
    """将检测器输出的 `shortname_text` 紧框精确关联到所属物品格的右上角顶部区域（1-to-1 排他归属）。

    塔科夫物品简称恒位于物品格最顶行顶部靠右区域（`y <= cell.y + top_limit`）；
    对 `cols >= 2` 多列容器/枪械强制校验右缘锚定，杜绝玩家左上角自定义箱体标签或快捷键方框劫持 `direct_sn` OCR；
    对多行大件限制在最顶行，杜绝右下角堆叠数字或下方相邻格文字串味。
    """
    if not cells or not shortnames:
        return {}
    matched: dict[tuple[int, int, int, int], DetBox] = {}
    used_sb: set[int] = set()
    for cell in cells:
        cx0, cy0 = cell.x, cell.y
        cx1, cy1 = cell.x + cell.w, cell.y + cell.h
        cell_w_est = cell.w / float(max(1, cell.cols))
        cell_h_est = cell.h / float(max(1, cell.rows))
        # 底边滚动截半格高度可能仅 35–45px，故使用 max(cell_w, cell_h) 作为参考格距
        ref_px = max(cell_w_est, cell_h_est)
        top_y_lim = cy0 + min(cell.h, max(24.0, ref_px * 0.48))

        best_sb_idx = -1
        best_sb: DetBox | None = None
        best_rank: tuple[float, float] = (-1.0, -1.0)
        for s_idx, sb in enumerate(shortnames):
            if s_idx in used_sb:
                continue
            sx0, sy0 = sb.x, sb.y
            sx1, sy1 = sb.x + sb.w, sb.y + sb.h
            sb_cy = sy0 + sb.h * 0.5
            # 严格防止上一行物品格底部的堆叠/弹匣数（如 20/20）跨格串味到下方物品格顶边
            if sy0 < cy0 - 2 or sb_cy < cy0 + 1 or sb_cy > top_y_lim:
                continue
            # 多列容器/大件（cols >= 2）强制要求简称框锚定在右半区且贴近右缘，拦截玩家左上角自定义箱体标签
            if cell.cols >= 2:
                if sx1 < cx0 + cell.w * 0.55:
                    continue
                if sx1 < cx1 - max(18.0, cell_w_est * 0.65):
                    continue
            ix0 = max(cx0, sx0)
            iy0 = max(cy0, sy0)
            ix1 = min(cx1, sx1)
            iy1 = min(cy1, sy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = float((ix1 - ix0) * (iy1 - iy0))
            sb_area = float(max(1, sb.w * sb.h))
            contain = inter / sb_area
            if contain < min_containment:
                continue
            # 宽度明显越出物品格（如跨格粘连误检）予以剔除
            if sb.w > cell.w + 8:
                continue
            # 优先高置信且靠右上方的紧框（提高 right_bias 权重以压制偏左干扰）
            right_bias = (sx1 - cx0) / float(max(1, cell.w))
            rank = (sb.conf + 0.25 * right_bias, contain)
            if rank > best_rank:
                best_rank = rank
                best_sb = sb
                best_sb_idx = s_idx
        if best_sb is not None and best_sb_idx >= 0:
            used_sb.add(best_sb_idx)
            matched[(cell.x, cell.y, cell.w, cell.h)] = best_sb
    return matched


class RtmDetGridDetector:
    """线程安全的纯 ONNX Runtime Apache-2.0 RTMDet-tiny 4 类检测器（Windows CPU EP 默认）。"""

    def __init__(self, model_path: Path, num_threads: int = 0) -> None:
        self.model_path = Path(model_path)
        default_threads = min(6, max(2, (os.cpu_count() or 4) // 2))
        self.num_threads = max(1, int(num_threads)) if num_threads > 0 else default_threads
        self._session = None
        self._input_name: str = ""
        self._input_w: int = RTMDET_INPUT_W
        self._input_h: int = RTMDET_INPUT_H
        self._init_failed = False
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        try:
            st = self.model_path.stat()
            self._file_valid = st.st_size >= RTMDET_MIN_BYTES
            self._model_mtime = st.st_mtime
        except OSError:
            self._file_valid = False
            self._model_mtime = 0.0

    @property
    def available(self) -> bool:
        return self._session is not None or (not self._init_failed and self._file_valid)

    @property
    def init_failed(self) -> bool:
        return self._init_failed

    @property
    def model_mtime(self) -> float:
        return self._model_mtime

    def warm_up(self) -> bool:
        return self._ensure_loaded() is not None

    def _ensure_loaded(self):
        if self._init_failed:
            return None
        if self._session is not None:
            return self._session
        if not self._file_valid:
            self._init_failed = True
            return None
        with self._lock:
            if self._session is not None or self._init_failed:
                return self._session
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.num_threads
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                sess = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                inp = sess.get_inputs()[0]
                self._input_name = inp.name
                shape = inp.shape
                if (
                    len(shape) == 4
                    and isinstance(shape[2], int)
                    and isinstance(shape[3], int)
                    and shape[2] > 0
                    and shape[3] > 0
                ):
                    self._input_h = int(shape[2])
                    self._input_w = int(shape[3])
                self._session = sess
                logger.info(
                    "RTMDet-tiny Apache-2.0 四类 ONNX 检测器加载完成 (%s, %dx%d, provider=CPUExecutionProvider)",
                    self.model_path.name,
                    self._input_w,
                    self._input_h,
                )
            except Exception as exc:
                self._init_failed = True
                logger.warning("RTMDet-tiny ONNX 加载失败，回退备用网格路径: %s", exc)
                return None
        return self._session

    @staticmethod
    def _letterbox_bgr(
        bgr_frame: np.ndarray,
        target_w: int,
        target_h: int,
    ) -> tuple[np.ndarray, float, int, int]:
        """BGR 原生 Letterbox（免通道翻转），匹配 RTMDet-tiny 内部 BGR 归一化。"""
        fh, fw = bgr_frame.shape[:2]
        scale = min(float(target_w) / max(1, fw), float(target_h) / max(1, fh))
        nw = max(1, int(round(fw * scale)))
        nh = max(1, int(round(fh * scale)))
        pad_x = (target_w - nw) // 2
        pad_y = (target_h - nh) // 2

        resized = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        tensor = np.ascontiguousarray(
            np.transpose(canvas, (2, 0, 1))[None, ...].astype(np.float32) * (1.0 / 255.0)
        )
        return tensor, scale, pad_x, pad_y

    def detect(
        self,
        bgr_frame: np.ndarray,
        item_conf: float = 0.38,
        popup_conf: float = 0.48,
        inspect_conf: float = 0.50,
        shortname_conf: float = 0.34,
        iou_thresh: float = 0.48,
    ) -> RtmDetDetectionResult:
        """执行单帧纯 ONNX 4 类推理并按类别矢量 NMS，返回原图坐标框。"""
        t0 = time.perf_counter()
        if bgr_frame is None or bgr_frame.size == 0 or bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
            return RtmDetDetectionResult()
        sess = self._ensure_loaded()
        if sess is None:
            return RtmDetDetectionResult()

        fh, fw = bgr_frame.shape[:2]
        if fh < 200 or fw < 320:
            return RtmDetDetectionResult()

        # 21:9 / 32:9 超宽带鱼屏适配：塔科夫仓库/角色 UI 原生居中于 16:9 画幅内，
        # 裁取居中 UI 区（左右额外留 ±10% 高度余量兼容拖出侧边的弹窗）再送入 1024×640，
        # 保持与 16:9 训练尺度 1:1 一致，彻底避免 1×1 小格因额外 25% 横向压缩而漏检！
        crop_x0 = 0
        det_img = bgr_frame
        if (fw / float(max(1, fh))) > 1.88:
            ui_w = min(fw, max(1, int(round(fh * 16.0 / 9.0))))
            ui_x0 = max(0, (fw - ui_w) // 2)
            pad_side = int(round(fh * 0.10))
            crop_x0 = max(0, ui_x0 - pad_side)
            crop_x1 = min(fw, ui_x0 + ui_w + pad_side)
            if crop_x1 - crop_x0 >= 320:
                det_img = bgr_frame[:, crop_x0:crop_x1]

        crop_w = det_img.shape[1]
        tensor, scale, pad_x, pad_y = self._letterbox_bgr(
            det_img, self._input_w, self._input_h
        )
        try:
            with self._infer_lock:
                raw_out = sess.run(None, {self._input_name: tensor})[0]
        except Exception as exc:
            logger.warning("RTMDet-tiny ONNX 推理失败: %s", exc)
            return RtmDetDetectionResult(elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        if raw_out is None or raw_out.ndim < 3 or raw_out.shape[0] == 0:
            return RtmDetDetectionResult(elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        pred = raw_out[0]  # (4 + C, N)
        if pred.ndim != 2 or pred.shape[0] < 7:
            return RtmDetDetectionResult(elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        num_cls = pred.shape[0] - 4
        cls_scores = pred[4:, :]
        cls_ids = np.argmax(cls_scores, axis=0)
        confs = cls_scores[cls_ids, np.arange(cls_scores.shape[1])]
        min_conf = min(item_conf, popup_conf, inspect_conf, shortname_conf)
        keep = confs >= min_conf
        if not np.any(keep):
            return RtmDetDetectionResult(elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        boxes_xywh = pred[:4, keep]
        k_cls = cls_ids[keep]
        k_conf = confs[keep]

        cx = (boxes_xywh[0] - pad_x) / scale
        cy = (boxes_xywh[1] - pad_y) / scale
        bw = boxes_xywh[2] / scale
        bh = boxes_xywh[3] / scale

        x0 = np.clip(cx - bw * 0.5, 0.0, float(crop_w - 1)) + float(crop_x0)
        y0 = np.clip(cy - bh * 0.5, 0.0, float(fh - 1))
        x1 = np.clip(cx + bw * 0.5, 1.0, float(crop_w)) + float(crop_x0)
        y1 = np.clip(cy + bh * 0.5, 1.0, float(fh))
        rw = np.maximum(1.0, x1 - x0)
        rh = np.maximum(1.0, y1 - y0)

        out = RtmDetDetectionResult()
        cls_specs: list[tuple[int, float, float, list[DetBox]]] = [
            (CLS_ITEM_BOX, item_conf, iou_thresh, out.items),
            (CLS_POPUP_WINDOW, popup_conf, 0.55, out.popups),
            (CLS_INSPECT_WINDOW, inspect_conf, 0.55, out.inspects),
        ]
        if num_cls >= 4:
            cls_specs.append((CLS_SHORTNAME_TEXT, shortname_conf, 0.45, out.shortnames))

        for cid, c_thr, c_iou, dest in cls_specs:
            sel = np.where((k_cls == cid) & (k_conf >= c_thr))[0]
            if sel.size == 0:
                continue
            rects = [
                [int(round(x0[i])), int(round(y0[i])), int(round(rw[i])), int(round(rh[i]))]
                for i in sel
            ]
            scores = [float(k_conf[i]) for i in sel]
            kept_idx = cv2.dnn.NMSBoxes(rects, scores, score_threshold=c_thr, nms_threshold=c_iou)
            if len(kept_idx) == 0:
                continue
            flat_idx = sorted(
                np.asarray(kept_idx).reshape(-1).tolist(),
                key=lambda idx: scores[int(idx)],
                reverse=True,
            )
            for idx in flat_idx:
                rx, ry, rw_i, rh_i = rects[int(idx)]
                dest.append(
                    DetBox(
                        x=rx,
                        y=ry,
                        w=rw_i,
                        h=rh_i,
                        conf=scores[int(idx)],
                        cls_id=cid,
                    )
                )
        out.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out
