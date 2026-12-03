"""轻量级纯 ONNX Runtime YOLO11n 塔科夫物品格/弹窗/检视窗检测器（零 PyTorch 依赖，支持 Windows DirectML + 自动 CPU 降级）。"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

YOLO_MODEL_FILENAME = "yolo11n_tarkov_grid.onnx"
YOLO_INPUT_SIZE = 1024
YOLO_MIN_BYTES = 1_000_000

CLS_ITEM_BOX = 0
CLS_POPUP_WINDOW = 1
CLS_INSPECT_WINDOW = 2


@dataclass(slots=True)
class YoloBox:
    """单条 YOLO 检测框（原图像素坐标系）。"""

    x: int
    y: int
    w: int
    h: int
    conf: float
    cls_id: int


@dataclass
class YoloDetectionResult:
    """单帧 YOLO11n 检测输出：物品格 / 容器弹窗 / 物品或武器检视窗。"""

    items: list[YoloBox] = field(default_factory=list)
    popups: list[YoloBox] = field(default_factory=list)
    inspects: list[YoloBox] = field(default_factory=list)
    elapsed_ms: float = 0.0


class YoloGridDetector:
    """线程安全的纯 ONNX Runtime YOLO11n 检测器（1080p / 2K 合成数据零泄露训练，支持 DirectML 安全降级 CPU）。"""

    def __init__(self, model_path: Path, num_threads: int = 0) -> None:
        self.model_path = Path(model_path)
        default_threads = min(6, max(2, (os.cpu_count() or 4) // 2))
        self.num_threads = max(1, int(num_threads)) if num_threads > 0 else default_threads
        self._session = None
        self._input_name: str = ""
        self._init_failed = False
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        try:
            st = self.model_path.stat()
            self._file_valid = st.st_size >= YOLO_MIN_BYTES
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
        """后台预加载并探活 ONNX 会话（含 DirectML -> CPU 自动降级）。"""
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

                cpu_opts = ort.SessionOptions()
                cpu_opts.intra_op_num_threads = self.num_threads
                cpu_opts.inter_op_num_threads = 1
                cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                avail = ort.get_available_providers()
                sess = None
                if "DmlExecutionProvider" in avail:
                    # Microsoft ORT-DirectML 必须禁用内存复用模式并使用顺序执行，同时跑一次 1×3×1024×1024 哑输入端到端探活
                    dml_opts = ort.SessionOptions()
                    dml_opts.intra_op_num_threads = self.num_threads
                    dml_opts.inter_op_num_threads = 1
                    dml_opts.enable_mem_pattern = False
                    dml_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    dml_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    try:
                        cand = ort.InferenceSession(
                            str(self.model_path),
                            sess_options=dml_opts,
                            providers=[("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
                        )
                        probe_in = cand.get_inputs()[0].name
                        cand.run(
                            None,
                            {probe_in: np.zeros((1, 3, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), dtype=np.float32)},
                        )
                        sess = cand
                    except Exception as dml_exc:
                        logger.warning(
                            "YOLO11n DirectML 初始化/探活失败，自动降级至 CPUExecutionProvider: %s",
                            dml_exc,
                        )
                        sess = None

                if sess is None:
                    sess = ort.InferenceSession(
                        str(self.model_path),
                        sess_options=cpu_opts,
                        providers=["CPUExecutionProvider"],
                    )

                self._input_name = sess.get_inputs()[0].name
                self._session = sess
                active_ep = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
                logger.info(
                    "YOLO11n ONNX 物品格检测器加载完成 (%s, provider=%s)",
                    self.model_path.name,
                    active_ep,
                )
            except Exception as exc:
                self._init_failed = True
                logger.warning("YOLO11n ONNX 加载失败，回退经典网格检测器: %s", exc)
                return None
        return self._session

    @staticmethod
    def _letterbox(
        bgr_frame: np.ndarray,
        target_size: int = YOLO_INPUT_SIZE,
    ) -> tuple[np.ndarray, float, int, int]:
        """保持纵横比的 Ultralytics 标准 Letterbox 缩放与 (114,114,114) 填充。"""
        fh, fw = bgr_frame.shape[:2]
        scale = min(float(target_size) / max(1, fh), float(target_size) / max(1, fw))
        nw = max(1, int(round(fw * scale)))
        nh = max(1, int(round(fh * scale)))
        pad_x = (target_size - nw) // 2
        pad_y = (target_size - nh) // 2

        resized = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        rgb = canvas[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
        tensor = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
        return tensor, scale, pad_x, pad_y

    def detect(
        self,
        bgr_frame: np.ndarray,
        item_conf: float = 0.40,
        popup_conf: float = 0.48,
        inspect_conf: float = 0.52,
        iou_thresh: float = 0.48,
    ) -> YoloDetectionResult:
        """执行单帧纯 ONNX 推理并按类别做矢量 NMS，返回原图坐标框。"""
        t0 = time.perf_counter()
        if bgr_frame is None or bgr_frame.size == 0:
            return YoloDetectionResult()
        sess = self._ensure_loaded()
        if sess is None:
            return YoloDetectionResult()

        fh, fw = bgr_frame.shape[:2]
        if fh < 200 or fw < 320:
            return YoloDetectionResult()

        tensor, scale, pad_x, pad_y = self._letterbox(bgr_frame, YOLO_INPUT_SIZE)
        try:
            with self._infer_lock:
                raw_out = sess.run(None, {self._input_name: tensor})[0]
        except Exception as exc:
            logger.warning("YOLO11n ONNX 推理失败: %s", exc)
            return YoloDetectionResult(elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        # 输出张量形状 (1, 4 + num_classes, N)，如 (1, 7, 21504)
        pred = raw_out[0]
        if pred.ndim != 2 or pred.shape[0] < 5:
            return YoloDetectionResult(elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        cls_scores = pred[4:, :]  # (C, N)
        cls_ids = np.argmax(cls_scores, axis=0)
        confs = cls_scores[cls_ids, np.arange(cls_scores.shape[1])]
        min_conf = min(item_conf, popup_conf, inspect_conf)
        keep_mask = confs >= min_conf
        if not np.any(keep_mask):
            return YoloDetectionResult(elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        boxes_xywh = pred[:4, keep_mask]  # (4, K): cx, cy, w, h in letterbox px
        k_cls = cls_ids[keep_mask]
        k_conf = confs[keep_mask]

        cx = (boxes_xywh[0] - pad_x) / scale
        cy = (boxes_xywh[1] - pad_y) / scale
        bw = boxes_xywh[2] / scale
        bh = boxes_xywh[3] / scale

        x0 = np.clip(cx - bw * 0.5, 0.0, float(fw - 1))
        y0 = np.clip(cy - bh * 0.5, 0.0, float(fh - 1))
        x1 = np.clip(cx + bw * 0.5, 1.0, float(fw))
        y1 = np.clip(cy + bh * 0.5, 1.0, float(fh))
        rw = np.maximum(1.0, x1 - x0)
        rh = np.maximum(1.0, y1 - y0)

        out = YoloDetectionResult()
        cls_specs = (
            (CLS_ITEM_BOX, item_conf, iou_thresh, out.items),
            (CLS_POPUP_WINDOW, popup_conf, 0.55, out.popups),
            (CLS_INSPECT_WINDOW, inspect_conf, 0.55, out.inspects),
        )
        for cid, c_thr, c_iou, dest in cls_specs:
            sel = np.where((k_cls == cid) & (k_conf >= c_thr))[0]
            if sel.size == 0:
                continue
            rects = [[int(round(x0[i])), int(round(y0[i])), int(round(rw[i])), int(round(rh[i]))] for i in sel]
            scores = [float(k_conf[i]) for i in sel]
            kept_idx = cv2.dnn.NMSBoxes(rects, scores, score_threshold=c_thr, nms_threshold=c_iou)
            if len(kept_idx) == 0:
                continue
            flat_idx = np.asarray(kept_idx).reshape(-1)
            # 按置信度降序输出，便于上层融合优先采信高置信框
            flat_idx = sorted(flat_idx, key=lambda idx: scores[int(idx)], reverse=True)
            for idx in flat_idx:
                rx, ry, rw_i, rh_i = rects[int(idx)]
                dest.append(
                    YoloBox(
                        x=rx,
                        y=ry,
                        w=rw_i,
                        h=rh_i,
                        conf=round(scores[int(idx)], 4),
                        cls_id=cid,
                    )
                )

        out.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out
