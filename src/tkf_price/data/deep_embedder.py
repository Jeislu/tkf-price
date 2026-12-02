"""基于轻量级 DINOv2-Small (INT8 ONNX) 的深度学习视觉特征索引 (v3)。

设计目标：
- 纯 CPU `onnxruntime` 推理（无需 PyTorch / CUDA），模型仅 24.4MB，国内 hf-mirror + 官方 HF 双源自动下载
- 动态 140×140 等比信箱缩放 + 空间降权池化（压低右上角简称文字与右下角数字对 ViT Patch 的干扰）
- 预计算全量物品（含 90° 旋转版 + 2×2 装备栏穿戴专用桶）384 维单位向量，支持增量构建与原子落盘
- 推理速度约 5ms/格，且与静态格缓存配合后稳态 0ms，大幅提升 720p 压缩、网格微偏、改枪、穿戴装备与暗底物品的识别准确率
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

from tkf_price.data.icon_index import TARKOV_CELL_BG_BGR, _composite_rgba_on_tarkov_bg
from tkf_price.models import ItemRecord

logger = logging.getLogger(__name__)

DINOV2_INPUT_SIZE = 140  # 10×10 patches of 14×14 -> CPU ~5.3ms/crop，精度与速度最佳甜点
DINOV2_EMBED_DIM = 384
DINOV2_MODEL_FILENAME = "dinov2_small_q8.onnx"
DINOV2_MIN_BYTES = 10 * 1024 * 1024
DINOV2_DOWNLOAD_URLS: tuple[str, ...] = (
    "https://hf-mirror.com/onnx-community/dinov2-small-ONNX/resolve/main/onnx/model_quantized.onnx",
    "https://huggingface.co/onnx-community/dinov2-small-ONNX/resolve/main/onnx/model_quantized.onnx",
)

# 穿戴到角色装备栏（固定 2×2 槽位）时与仓库占格不同的大类标签
# 严禁放入 container（避免 Gamma 变注射器盒）和长枪（width>=3 步枪/冲锋枪不会出现在 2×2 槽位！）
EQUIP_SLOT_TAGS = frozenset(
    {"rig", "backpack", "armor", "helmet", "glasses", "headphones", "wearable"}
)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _build_patch_weights(grid_side: int = 10) -> np.ndarray:
    """构建 10×10 ViT Patch 空间权重：降权右上角简称文字区与右下角数量/耐久/对勾区。"""
    w = np.ones((grid_side, grid_side), dtype=np.float32)
    # 边缘一圈轻微降权防边框干扰
    w[0, :] = 0.65
    w[-1, :] = 0.65
    w[:, 0] = 0.65
    w[:, -1] = 0.65
    # 右上角简称文字区（顶 2 行、右 4 列）
    w[:2, -4:] = 0.18
    # 右下角堆叠数 / 耐久 / 带出勾区（底 2 行、右 4 列）
    w[-2:, -4:] = 0.22
    flat = w.reshape(-1)
    return (flat / float(flat.sum())).astype(np.float32)


_PATCH_WEIGHTS = _build_patch_weights(DINOV2_INPUT_SIZE // 14)


def ensure_dinov2_model(models_dir: Path, timeout_sec: float = 120.0) -> Path | None:
    """确保本地存在 DINOv2-Small INT8 ONNX 模型；若缺失则自动按镜像优先级下载。"""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / DINOV2_MODEL_FILENAME
    if model_path.exists() and model_path.stat().st_size >= DINOV2_MIN_BYTES:
        return model_path

    tmp_path = model_path.with_suffix(".onnx.tmp")
    headers = {"User-Agent": "tkf-price-overlay/0.2"}
    for url in DINOV2_DOWNLOAD_URLS:
        try:
            logger.info("正在下载轻量级视觉模型 DINOv2-Small INT8 (~24MB): %s", url)
            with httpx.Client(headers=headers, follow_redirects=True, timeout=timeout_sec) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=131072):
                            if chunk:
                                fh.write(chunk)
            if tmp_path.exists() and tmp_path.stat().st_size >= DINOV2_MIN_BYTES:
                tmp_path.replace(model_path)
                logger.info(
                    "DINOv2-Small 模型下载完成 (%.1f MB) -> %s",
                    model_path.stat().st_size / 1e6,
                    model_path,
                )
                return model_path
        except Exception as exc:
            logger.warning("从 %s 下载 DINOv2 模型失败，尝试下一镜像: %s", url, exc)
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    logger.warning("未能下载 DINOv2 模型，将自动降级为纯手工视觉索引 + OCR 模式")
    return None


def _letterbox_bgr_to_square(bgr: np.ndarray, size: int = DINOV2_INPUT_SIZE) -> np.ndarray:
    """保持物品原始纵横比等比缩放到 size×size 并填充塔科夫暗灰底色，返回 RGB uint8。"""
    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((size, size, 3), 38, dtype=np.uint8)
    scale = min(size / float(w), size / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)

    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:, :, 0] = int(TARKOV_CELL_BG_BGR[0])
    canvas[:, :, 1] = int(TARKOV_CELL_BG_BGR[1])
    canvas[:, :, 2] = int(TARKOV_CELL_BG_BGR[2])
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


class DeepVisualEmbedder:
    """线程安全的 DINOv2-Small ONNX 批量特征提取器（延迟加载）。"""

    def __init__(self, model_path: Path, num_threads: int = 4) -> None:
        self.model_path = model_path
        self.num_threads = max(1, int(num_threads))
        self._session = None
        self._input_name: str = ""
        self._init_failed = False
        self._lock = threading.Lock()
        try:
            st = model_path.stat()
            self._file_valid = st.st_size >= DINOV2_MIN_BYTES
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
        if not self.available:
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
                avail = ort.get_available_providers()
                sess = None
                if "DmlExecutionProvider" in avail:
                    # Microsoft ORT-DirectML 动态 batch (1..32) 必须禁用内存复用模式并使用顺序执行，失败时无缝降级 CPU
                    dml_opts = ort.SessionOptions()
                    dml_opts.intra_op_num_threads = self.num_threads
                    dml_opts.inter_op_num_threads = 1
                    dml_opts.enable_mem_pattern = False
                    dml_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    dml_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    try:
                        cand_sess = ort.InferenceSession(
                            str(self.model_path),
                            sess_options=dml_opts,
                            providers=[("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
                        )
                        # 1 张哑输入端到端探活，提前捕获部分 DX12 驱动对 INT8 算子在首次 run() 抛错的风险
                        probe_in = cand_sess.get_inputs()[0].name
                        cand_sess.run(None, {probe_in: np.zeros((1, 3, DINOV2_INPUT_SIZE, DINOV2_INPUT_SIZE), dtype=np.float32)})
                        sess = cand_sess
                    except Exception as dml_exc:
                        logger.warning(
                            "DINOv2 DirectML 初始化/探活失败，自动降级至 CPUExecutionProvider: %s",
                            dml_exc,
                        )
                        sess = None
                if sess is None:
                    sess = ort.InferenceSession(
                        str(self.model_path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                self._input_name = sess.get_inputs()[0].name
                self._session = sess
                active_ep = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
                logger.info(
                    "DINOv2-Small ONNX 视觉编码器加载完成 (%s, provider=%s)",
                    self.model_path.name,
                    active_ep,
                )
            except Exception as exc:
                self._init_failed = True
                logger.warning("DINOv2-Small ONNX 加载失败，降级运行: %s", exc)
                return None
        return self._session

    def embed_bgr_batch(self, bgr_images: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """将一组 BGR 图像裁剪块编码为 L2 归一化的 (N, 384) float32 向量。"""
        if not bgr_images:
            return np.zeros((0, DINOV2_EMBED_DIM), dtype=np.float32)
        sess = self._ensure_loaded()
        if sess is None:
            return np.zeros((len(bgr_images), DINOV2_EMBED_DIM), dtype=np.float32)

        n = len(bgr_images)
        out_vecs = np.zeros((n, DINOV2_EMBED_DIM), dtype=np.float32)
        for start in range(0, n, batch_size):
            chunk = bgr_images[start : start + batch_size]
            batch_rgb = np.stack(
                [_letterbox_bgr_to_square(im, DINOV2_INPUT_SIZE) for im in chunk], axis=0
            )
            x = batch_rgb.astype(np.float32) / 255.0
            x = np.transpose(x, (0, 3, 1, 2))  # NCHW
            x = (x - _IMAGENET_MEAN) / _IMAGENET_STD

            hidden = sess.run(None, {self._input_name: x})[0]  # (B, 101, 384)
            cls_tok = hidden[:, 0, :].astype(np.float32)
            patches = hidden[:, 1:, :].astype(np.float32)
            if patches.shape[1] == len(_PATCH_WEIGHTS):
                patch_pool = np.tensordot(patches, _PATCH_WEIGHTS, axes=([1], [0]))
            else:
                patch_pool = patches.mean(axis=1)

            cls_norm = cls_tok / np.maximum(np.linalg.norm(cls_tok, axis=1, keepdims=True), 1e-6)
            patch_norm = patch_pool / np.maximum(
                np.linalg.norm(patch_pool, axis=1, keepdims=True), 1e-6
            )
            combined = 0.55 * cls_norm + 0.45 * patch_norm
            combined /= np.maximum(np.linalg.norm(combined, axis=1, keepdims=True), 1e-6)
            out_vecs[start : start + len(chunk)] = combined
        return out_vecs


@dataclass
class DeepBucket:
    """按占格尺寸（或 2×2 穿戴槽）分桶的 DINOv2 单位向量矩阵。"""

    uids: list[str]
    embeddings: np.ndarray  # (N, 384) float32 L2-normalized
    uid_to_idx: dict[str, int]


class DeepVisualIndex:
    """运行期 DINOv2 向量检索索引（支持同尺寸分桶 + 2×2 穿戴槽跨尺寸检索）。"""

    def __init__(
        self,
        buckets: dict[tuple[int, int], DeepBucket],
        equip_bucket: DeepBucket | None,
        embedder: DeepVisualEmbedder | None,
    ) -> None:
        self.buckets = buckets
        self.equip_bucket = equip_bucket
        self.embedder = embedder
        self._uid_vec_cache: dict[str, np.ndarray] | None = None
        self._uid_vec_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return (
            self.embedder is not None
            and self.embedder.available
            and bool(self.buckets)
        )

    @property
    def total_indexed(self) -> int:
        return sum(len(b.uids) for b in self.buckets.values())

    def warm_up(self) -> None:
        if self.embedder is not None:
            self.embedder.warm_up()

    @classmethod
    def load(
        cls,
        index_path: Path,
        model_path: Path,
        reuse_embedder: DeepVisualEmbedder | None = None,
    ) -> DeepVisualIndex:
        if (
            reuse_embedder is not None
            and reuse_embedder.model_path == model_path
            and not reuse_embedder.init_failed
        ):
            embedder: DeepVisualEmbedder | None = reuse_embedder
        else:
            embedder = DeepVisualEmbedder(model_path) if model_path.exists() else None
        if not index_path.exists() or embedder is None or not embedder.available:
            return cls({}, None, embedder)
        try:
            with np.load(index_path, allow_pickle=False) as data:
                manifest = json.loads(str(data["manifest_json"].item()))
                buckets: dict[tuple[int, int], DeepBucket] = {}
                for entry in manifest.get("buckets", []):
                    key = entry["key"]
                    cols, rows = int(entry["cols"]), int(entry["rows"])
                    uids = [str(u) for u in data[f"{key}_uids"].tolist()]
                    embs = np.array(data[f"{key}_emb"], dtype=np.float32, copy=True)
                    if embs.ndim != 2 or embs.shape[0] != len(uids) or embs.shape[1] != DINOV2_EMBED_DIM:
                        continue
                    buckets[(cols, rows)] = DeepBucket(
                        uids=uids,
                        embeddings=embs,
                        uid_to_idx={u: i for i, u in enumerate(uids)},
                    )

                equip_bucket: DeepBucket | None = None
                if "equip_uids" in data and "equip_emb" in data:
                    euids = [str(u) for u in data["equip_uids"].tolist()]
                    eembs = np.array(data["equip_emb"], dtype=np.float32, copy=True)
                    if eembs.ndim == 2 and eembs.shape[0] == len(euids) and eembs.shape[1] == DINOV2_EMBED_DIM:
                        equip_bucket = DeepBucket(
                            uids=euids,
                            embeddings=eembs,
                            uid_to_idx={u: i for i, u in enumerate(euids)},
                        )
        except Exception as exc:
            logger.warning("加载 DINOv2 视觉索引失败 (%s)，已安全降级: %s", index_path, exc)
            return cls({}, None, embedder)

        logger.info(
            "已加载 DINOv2 深度视觉索引：%d 个尺寸分桶 (%d 条) + 穿戴槽桶 (%d 条)",
            len(buckets),
            sum(len(b.uids) for b in buckets.values()),
            len(equip_bucket.uids) if equip_bucket else 0,
        )
        return cls(buckets=buckets, equip_bucket=equip_bucket, embedder=embedder)

    def match_batch(
        self,
        queries: list[tuple[np.ndarray, int, int]],
        top_k: int = 12,
        check_rotation: bool = True,
        allow_equip_flags: list[bool] | None = None,
    ) -> list[dict[str, tuple[float, bool]]]:
        """批量计算每个裁剪块在对应尺寸分桶（及 2×2 穿戴槽桶）中的 DINOv2 余弦相似度。"""
        results, _ = self.match_batch_with_embeddings(
            queries,
            top_k=top_k,
            check_rotation=check_rotation,
            allow_equip_flags=allow_equip_flags,
        )
        return results

    def match_batch_with_embeddings(
        self,
        queries: list[tuple[np.ndarray, int, int]],
        top_k: int = 12,
        check_rotation: bool = True,
        allow_equip_flags: list[bool] | None = None,
    ) -> tuple[list[dict[str, tuple[float, bool]]], list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]]:
        """批量计算 DINOv2 相似度并返回可复用的查询向量 (q_norm, q_cw, q_ccw)，彻底消除后续重复推理！"""
        n = len(queries)
        if n == 0 or not self.enabled or self.embedder is None:
            return [{} for _ in range(n)], []
        # 若 ONNX 模型损坏导致会话加载失败，立刻返回空结果，绝不输出全 0 向量的垃圾候选！
        if self.embedder._ensure_loaded() is None:
            return [{} for _ in range(n)], []

        # 阶段 1：先一次性批量编码全部正向图（避免盲目对每个长方形都做 3 倍旋转编码）
        norm_imgs = [bgr_crop for bgr_crop, _, _ in queries]
        norm_embs = self.embedder.embed_bgr_batch(norm_imgs, batch_size=32)

        results: list[dict[str, tuple[float, bool]]] = []
        need_rot_qis: list[int] = []

        for qi, (_, cols, rows) in enumerate(queries):
            q_vec = norm_embs[qi]
            best_map: dict[str, tuple[float, bool]] = {}
            max_sim = 0.0

            bucket = self.buckets.get((cols, rows))
            if bucket is not None and len(bucket.uids) > 0:
                sims = bucket.embeddings @ q_vec
                k = min(top_k, len(sims))
                top_idx = np.argpartition(sims, -k)[-k:]
                for bi in top_idx:
                    uid = bucket.uids[int(bi)]
                    sc = float(sims[int(bi)])
                    if sc > max_sim:
                        max_sim = sc
                    prev = best_map.get(uid)
                    if prev is None or sc > prev[0]:
                        best_map[uid] = (sc, False)

            # 仅对位于角色/装备区的 2×2 槽位检索穿戴专用桶（绝不污染右侧仓库的 2×2 头盔/普通物品！）
            use_equip = True if allow_equip_flags is None else bool(allow_equip_flags[qi])
            if (
                use_equip
                and cols == 2
                and rows == 2
                and self.equip_bucket is not None
                and len(self.equip_bucket.uids) > 0
            ):
                esims = self.equip_bucket.embeddings @ q_vec
                k = min(top_k, len(esims))
                top_idx = np.argpartition(esims, -k)[-k:]
                for bi in top_idx:
                    uid = self.equip_bucket.uids[int(bi)]
                    sc = float(esims[int(bi)])
                    prev = best_map.get(uid)
                    if prev is None or sc > prev[0]:
                        best_map[uid] = (sc, False)

            results.append(best_map)
            # 仅当正向高分不足 (<0.74) 且存在旋转分桶时，才补跑 90° 旋转批量编码（节省约 60% ONNX 计算！）
            if check_rotation and cols != rows and max_sim < 0.74 and (rows, cols) in self.buckets:
                need_rot_qis.append(qi)

        rot_embs_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if need_rot_qis:
            rot_imgs: list[np.ndarray] = []
            for qi in need_rot_qis:
                bgr_crop = queries[qi][0]
                rot_imgs.append(cv2.rotate(bgr_crop, cv2.ROTATE_90_CLOCKWISE))
                rot_imgs.append(cv2.rotate(bgr_crop, cv2.ROTATE_90_COUNTERCLOCKWISE))
            rot_embs = self.embedder.embed_bgr_batch(rot_imgs, batch_size=32)
            for idx_r, qi in enumerate(need_rot_qis):
                q_cw = rot_embs[idx_r * 2]
                q_ccw = rot_embs[idx_r * 2 + 1]
                rot_embs_map[qi] = (q_cw, q_ccw)
                _, cols, rows = queries[qi]
                rb = self.buckets.get((rows, cols))
                if rb is not None and len(rb.uids) > 0:
                    sims_rot = np.maximum(rb.embeddings @ q_cw, rb.embeddings @ q_ccw)
                    k = min(top_k, len(sims_rot))
                    top_idx = np.argpartition(sims_rot, -k)[-k:]
                    best_map = results[qi]
                    for bi in top_idx:
                        uid = rb.uids[int(bi)]
                        sc = float(sims_rot[int(bi)])
                        prev = best_map.get(uid)
                        if prev is None or sc > prev[0]:
                            best_map[uid] = (sc, True)

        q_emb_tuples: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = [
            (norm_embs[qi], rot_embs_map[qi][0], rot_embs_map[qi][1])
            if qi in rot_embs_map
            else (norm_embs[qi], None, None)
            for qi in range(n)
        ]
        return results, q_emb_tuples

    def score_specific_uids_from_emb(
        self,
        q_embs: tuple[np.ndarray, np.ndarray | None, np.ndarray | None],
        cols: int,
        rows: int,
        uids: list[str],
    ) -> dict[str, float]:
        """复用已算好的查询向量做纯内存 0.01ms 点积，彻底避免重复 ONNX 推理！"""
        if not uids or not self.enabled:
            return {}
        q_norm, q_cw, q_ccw = q_embs
        b_norm = self.buckets.get((cols, rows))
        b_rot = self.buckets.get((rows, cols)) if (cols != rows and q_cw is not None and q_ccw is not None) else None
        out: dict[str, float] = {}
        for uid in uids:
            best = -1.0
            if b_norm is not None and uid in b_norm.uid_to_idx:
                best = max(best, float(b_norm.embeddings[b_norm.uid_to_idx[uid]] @ q_norm))
            if b_rot is not None and uid in b_rot.uid_to_idx and q_cw is not None and q_ccw is not None:
                v = b_rot.embeddings[b_rot.uid_to_idx[uid]]
                best = max(best, float(v @ q_cw), float(v @ q_ccw))
            if cols == 2 and rows == 2 and self.equip_bucket is not None and uid in self.equip_bucket.uid_to_idx:
                best = max(best, float(self.equip_bucket.embeddings[self.equip_bucket.uid_to_idx[uid]] @ q_norm))
            if best >= 0.0:
                out[uid] = best
        return out

    def score_specific_uids(
        self,
        bgr_crop: np.ndarray,
        cols: int,
        rows: int,
        uids: list[str],
    ) -> dict[str, float]:
        """按指定 UID 列表计算精确 DINOv2 余弦相似度（用于 OCR 召回候选的深度核验）。"""
        if not uids or not self.enabled or self.embedder is None:
            return {}
        imgs = [bgr_crop]
        has_rot = cols != rows and (rows, cols) in self.buckets
        if has_rot:
            imgs.append(cv2.rotate(bgr_crop, cv2.ROTATE_90_CLOCKWISE))
            imgs.append(cv2.rotate(bgr_crop, cv2.ROTATE_90_COUNTERCLOCKWISE))
        embs = self.embedder.embed_bgr_batch(imgs, batch_size=4)
        q_norm = embs[0]
        q_cw = embs[1] if has_rot else None
        q_ccw = embs[2] if has_rot else None

        b_norm = self.buckets.get((cols, rows))
        b_rot = self.buckets.get((rows, cols)) if has_rot else None
        out: dict[str, float] = {}
        for uid in uids:
            best = -1.0
            if b_norm is not None and uid in b_norm.uid_to_idx:
                best = max(best, float(b_norm.embeddings[b_norm.uid_to_idx[uid]] @ q_norm))
            if b_rot is not None and uid in b_rot.uid_to_idx and q_cw is not None and q_ccw is not None:
                v = b_rot.embeddings[b_rot.uid_to_idx[uid]]
                best = max(best, float(v @ q_cw), float(v @ q_ccw))
            if cols == 2 and rows == 2 and self.equip_bucket is not None and uid in self.equip_bucket.uid_to_idx:
                best = max(best, float(self.equip_bucket.embeddings[self.equip_bucket.uid_to_idx[uid]] @ q_norm))
            if best >= 0.0:
                out[uid] = best
        return out

    def _get_uid_vec_map(self) -> dict[str, np.ndarray]:
        """线程安全懒构建跨尺寸 UID -> DINOv2 向量映射（供武器检视窗 1×1 等比缩放配件槽复用）。"""
        cached = self._uid_vec_cache
        if cached is not None:
            return cached
        with self._uid_vec_lock:
            if self._uid_vec_cache is not None:
                return self._uid_vec_cache
            vec_map: dict[str, np.ndarray] = {}
            for bucket in self.buckets.values():
                for i, uid in enumerate(bucket.uids):
                    if uid not in vec_map:
                        vec_map[uid] = bucket.embeddings[i]
            if self.equip_bucket is not None:
                for i, uid in enumerate(self.equip_bucket.uids):
                    if uid not in vec_map:
                        vec_map[uid] = self.equip_bucket.embeddings[i]
            self._uid_vec_cache = vec_map
            return vec_map

    def embed_bgr_crops(self, bgr_crops: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """批量编码任意一组 BGR 裁剪块为 L2 归一化 DINOv2 向量。"""
        if not bgr_crops or not self.enabled or self.embedder is None:
            return np.zeros((len(bgr_crops), DINOV2_EMBED_DIM), dtype=np.float32)
        if self.embedder._ensure_loaded() is None:
            return np.zeros((len(bgr_crops), DINOV2_EMBED_DIM), dtype=np.float32)
        return self.embedder.embed_bgr_batch(bgr_crops, batch_size=batch_size)

    def score_any_uids_from_vec(
        self,
        q_vec: np.ndarray | None,
        uids: list[str],
    ) -> dict[str, float]:
        """跨尺寸纯内存 0.01ms 点积：比较 1×1 配件槽查询向量与任意占格物品的等比信箱 DINOv2 向量。"""
        if q_vec is None or not uids or not self.enabled:
            return {}
        if float(np.linalg.norm(q_vec)) < 1e-6:
            return {}
        vec_map = self._get_uid_vec_map()
        out: dict[str, float] = {}
        for uid in uids:
            v = vec_map.get(uid)
            if v is not None:
                sc = float(v @ q_vec)
                if sc >= 0.0:
                    out[uid] = sc
        return out


class DeepIndexBuilder:
    """离线构建/增量更新 DINOv2 深度视觉特征索引（`data/deep_index.npz`）。"""

    def __init__(self, icons_dir: Path, index_path: Path, model_path: Path) -> None:
        self.icons_dir = icons_dir
        self.index_path = index_path
        self.model_path = model_path

    def build_index(
        self,
        items: list[ItemRecord],
        dims_map: dict[str, tuple[int, int]] | None = None,
        batch_size: int = 32,
    ) -> DeepVisualIndex:
        embedder = DeepVisualEmbedder(self.model_path)
        if not embedder.available or not embedder.warm_up():
            logger.warning("DINOv2 模型不可用，跳过深度视觉索引构建")
            return DeepVisualIndex({}, None, None)

        # 读取已有缓存向量实现秒级增量更新（严格用 with 关闭句柄，避免 Windows 上 replace 报 WinError 5/32！）
        cached_embs: dict[str, np.ndarray] = {}
        if self.index_path.exists():
            try:
                with np.load(self.index_path, allow_pickle=False) as old:
                    old_manifest = json.loads(str(old["manifest_json"].item()))
                    if (
                        int(old_manifest.get("version", 0)) == 1
                        and old_manifest.get("model") == DINOV2_MODEL_FILENAME
                    ):
                        for entry in old_manifest.get("buckets", []):
                            k = entry["key"]
                            emb_arr = np.array(old[f"{k}_emb"], dtype=np.float32, copy=True)
                            if emb_arr.ndim != 2 or emb_arr.shape[1] != DINOV2_EMBED_DIM:
                                continue
                            for u, v in zip(old[f"{k}_uids"].tolist(), emb_arr, strict=True):
                                cached_embs[str(u)] = v
            except Exception:
                cached_embs = {}

        # 与 IconIndexBuilder 保持一致的规范排序（标准可交易物品优先，并去重 300+ 冗余 0₽ noFlea 活动克隆体！）
        ordered_items = sorted(
            items,
            key=lambda it: (1 if it.best_price > 0 else 0, 0 if "noFlea" in it.tags else 1, it.best_price),
            reverse=True,
        )

        to_encode_uids: list[str] = []
        to_encode_bgrs: list[np.ndarray] = []
        uid_dims: dict[str, tuple[int, int]] = {}
        uid_is_equip: dict[str, bool] = {}
        seen_zero_clones: set[tuple[str, int, int]] = set()

        for it in ordered_items:
            icon_file = self.icons_dir / f"{it.uid}.webp"
            if not icon_file.exists():
                continue
            if dims_map and it.uid in dims_map:
                cols, rows = dims_map[it.uid]
            elif it.width > 0 and it.height > 0:
                cols, rows = it.width, it.height
            else:
                cols, rows = 1, 1
            if it.best_price <= 0 and "noFlea" in it.tags:
                clone_key = ((it.short_name or it.name).strip().lower(), cols, rows)
                if clone_key in seen_zero_clones:
                    continue
                seen_zero_clones.add(clone_key)
            uid_dims[it.uid] = (cols, rows)
            is_small_sidearm = ("gun" in it.tags or "preset" in it.tags) and cols <= 2 and rows <= 2
            uid_is_equip[it.uid] = bool(
                (any(t in EQUIP_SLOT_TAGS for t in it.tags) or is_small_sidearm)
                and (cols != 2 or rows != 2)
                and it.best_price > 0
                and "barter" not in it.tags
                and "container" not in it.tags
            )
            if it.uid in cached_embs:
                continue
            try:
                with Image.open(icon_file) as im:
                    rgba = np.array(im.convert("RGBA"))
                comp_bgr, _ = _composite_rgba_on_tarkov_bg(rgba)
                to_encode_uids.append(it.uid)
                to_encode_bgrs.append(comp_bgr)
            except Exception:
                continue

        if to_encode_bgrs:
            logger.info(
                "正在使用 DINOv2-Small 增量编码 %d 个物品图标（复用已缓存 %d 个）...",
                len(to_encode_bgrs),
                len(cached_embs),
            )
            new_vecs = embedder.embed_bgr_batch(to_encode_bgrs, batch_size=batch_size)
            for uid, vec in zip(to_encode_uids, new_vecs, strict=True):
                cached_embs[uid] = vec

        grouped: dict[tuple[int, int], list[tuple[str, np.ndarray]]] = defaultdict(list)
        equip_entries: list[tuple[str, np.ndarray]] = []
        seen_uids: set[str] = set()
        for it in ordered_items:
            uid = it.uid
            if uid in seen_uids or uid not in cached_embs or uid not in uid_dims:
                continue
            seen_uids.add(uid)
            vec = cached_embs[uid]
            grouped[uid_dims[uid]].append((uid, vec))
            if uid_is_equip.get(uid, False):
                equip_entries.append((uid, vec))

        save_dict: dict[str, np.ndarray] = {}
        manifest_buckets: list[dict[str, object]] = []
        runtime_buckets: dict[tuple[int, int], DeepBucket] = {}

        for (cols, rows), entries in sorted(grouped.items()):
            key = f"b_{cols}x{rows}"
            uids = [u for u, _ in entries]
            embs = np.stack([v for _, v in entries], axis=0).astype(np.float32)
            save_dict[f"{key}_uids"] = np.array(uids, dtype=str)
            save_dict[f"{key}_emb"] = embs.astype(np.float16)
            manifest_buckets.append({"key": key, "cols": cols, "rows": rows, "count": len(uids)})
            runtime_buckets[(cols, rows)] = DeepBucket(
                uids=uids,
                embeddings=embs,
                uid_to_idx={u: i for i, u in enumerate(uids)},
            )

        equip_bucket: DeepBucket | None = None
        if equip_entries:
            euids = [u for u, _ in equip_entries]
            eembs = np.stack([v for _, v in equip_entries], axis=0).astype(np.float32)
            save_dict["equip_uids"] = np.array(euids, dtype=str)
            save_dict["equip_emb"] = eembs.astype(np.float16)
            equip_bucket = DeepBucket(
                uids=euids,
                embeddings=eembs,
                uid_to_idx={u: i for i, u in enumerate(euids)},
            )

        save_dict["manifest_json"] = np.array(
            json.dumps({"version": 1, "model": DINOV2_MODEL_FILENAME, "buckets": manifest_buckets}, ensure_ascii=False)
        )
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
            "DINOv2 深度视觉索引构建完成：%d 个尺寸分桶 (%d 条) + 穿戴槽桶 (%d 条) -> %s (%.1f MB)",
            len(runtime_buckets),
            sum(len(b.uids) for b in runtime_buckets.values()),
            len(equip_bucket.uids) if equip_bucket else 0,
            self.index_path,
            self.index_path.stat().st_size / 1e6,
        )
        return DeepVisualIndex(buckets=runtime_buckets, equip_bucket=equip_bucket, embedder=embedder)
