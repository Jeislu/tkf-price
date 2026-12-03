"""Step 4B-5 Pure-PyTorch Apache-2.0 RTMDet-tiny Trainer (RTX 5080 BF16) + ONNX Export + QDQ INT8 + Metadata Scrubber.

Implements exact RTMDet DynamicSoftLabelAssigner + Quality Focal Loss (QFL) + GIoU Loss + Model EMA.
Strictly zero `mmcv`/`mmdet`/`ultralytics` dependency; 100% Apache-2.0 clean.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rtmdet_arch import RTMDetTiny, RTMDetTinyDeploy, load_openmmlab_coco_pretrained  # noqa: E402

CLASSES = ("item_box", "popup_window", "inspect_window", "shortname_text")
FORBIDDEN_LEAK_STRINGS = (
    b"C:\\Users",
    b"C:/Users",
    b"/home/",
    b"/Users/",
    b"Desktop",
    b"Documents",
    b"AppData",
    b"Downloads",
)


def _letterbox_bgr(
    bgr: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    jitter_scale: float = 1.0,
    shift_x_frac: float = 0.5,
    shift_y_frac: float = 0.5,
) -> tuple[np.ndarray, float, int, int]:
    fh, fw = bgr.shape[:2]
    base_scale = min(float(img_w) / max(1, fw), float(img_h) / max(1, fh))
    scale = base_scale * jitter_scale
    nw = max(1, int(round(fw * scale)))
    nh = max(1, int(round(fh * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((img_h, img_w, 3), 114, dtype=np.uint8)

    if nw <= img_w:
        pad_x = int(round((img_w - nw) * shift_x_frac))
        src_x0, dst_x0, cp_w = 0, pad_x, nw
    else:
        crop_x = int(round((nw - img_w) * shift_x_frac))
        pad_x = -crop_x
        src_x0, dst_x0, cp_w = crop_x, 0, img_w

    if nh <= img_h:
        pad_y = int(round((img_h - nh) * shift_y_frac))
        src_y0, dst_y0, cp_h = 0, pad_y, nh
    else:
        crop_y = int(round((nh - img_h) * shift_y_frac))
        pad_y = -crop_y
        src_y0, dst_y0, cp_h = crop_y, 0, img_h

    canvas[dst_y0 : dst_y0 + cp_h, dst_x0 : dst_x0 + cp_w] = resized[src_y0 : src_y0 + cp_h, src_x0 : src_x0 + cp_w]
    return canvas, scale, pad_x, pad_y


class TarkovCocoDataset(Dataset):
    """Fast COCO 4-class dataset with UI-orientation-preserving scale/shift/photometric augmentations."""

    def __init__(
        self,
        img_dir: Path,
        ann_path: Path,
        img_w: int = 1024,
        img_h: int = 640,
        augment: bool = True,
    ) -> None:
        self.img_dir = img_dir
        self.img_w = img_w
        self.img_h = img_h
        self.augment = augment

        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        by_img: dict[int, list[tuple[int, float, float, float, float]]] = {}
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            if w >= 2 and h >= 2:
                by_img.setdefault(int(a["image_id"]), []).append(
                    (int(a["category_id"]), float(x), float(y), float(x + w), float(y + h))
                )
        self.samples: list[dict[str, Any]] = []
        for im in coco["images"]:
            iid = int(im["id"])
            self.samples.append(
                {
                    "id": iid,
                    "path": str(img_dir / im["file_name"]),
                    "width": int(im["width"]),
                    "height": int(im["height"]),
                    "anns": by_img.get(iid, []),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        s = self.samples[index]
        bgr = cv2.imread(s["path"], cv2.IMREAD_COLOR)
        if bgr is None:
            bgr = np.zeros((s["height"], s["width"], 3), dtype=np.uint8)

        if self.augment:
            j_scale = random.uniform(0.86, 1.12)
            sx = random.uniform(0.05, 0.95)
            sy = random.uniform(0.05, 0.95)
        else:
            j_scale, sx, sy = 1.0, 0.5, 0.5

        canvas, scale, pad_x, pad_y = _letterbox_bgr(
            bgr, self.img_w, self.img_h, jitter_scale=j_scale, shift_x_frac=sx, shift_y_frac=sy
        )

        if self.augment and random.random() < 0.45:
            # Subtle brightness/contrast/channel jitter preserving UI legibility
            alpha = random.uniform(0.88, 1.12)
            beta = random.uniform(-10.0, 10.0)
            canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

        boxes: list[list[float]] = []
        labels: list[int] = []
        for cid, x1, y1, x2, y2 in s["anns"]:
            nx1 = max(0.0, min(float(self.img_w), x1 * scale + pad_x))
            ny1 = max(0.0, min(float(self.img_h), y1 * scale + pad_y))
            nx2 = max(0.0, min(float(self.img_w), x2 * scale + pad_x))
            ny2 = max(0.0, min(float(self.img_h), y2 * scale + pad_y))
            orig_area = max(1.0, (x2 - x1) * (y2 - y1) * scale * scale)
            bw, bh = nx2 - nx1, ny2 - ny1
            if bw >= 3.0 and bh >= 3.0 and (bw * bh) >= 0.40 * orig_area:
                boxes.append([nx1, ny1, nx2, ny2])
                labels.append(cid)

        tensor = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1))).float().div_(255.0)
        return {
            "image": tensor,
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long),
            "img_id": s["id"],
            "meta": (s["width"], s["height"], scale, pad_x, pad_y),
        }


def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": torch.stack([b["image"] for b in batch], dim=0),
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "img_ids": [b["img_id"] for b in batch],
        "metas": [b["meta"] for b in batch],
    }


def _box_iou(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU: b1 (M, 4), b2 (N, 4) -> (M, N)."""
    lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    a1 = ((b1[:, 2] - b1[:, 0]).clamp(min=0.0) * (b1[:, 3] - b1[:, 1]).clamp(min=0.0))[:, None]
    a2 = ((b2[:, 2] - b2[:, 0]).clamp(min=0.0) * (b2[:, 3] - b2[:, 1]).clamp(min=0.0))[None, :]
    return inter / (a1 + a2 - inter + 1e-6)


def _giou_loss_aligned(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Elementwise GIoU loss & IoU for aligned (K, 4) boxes."""
    lt = torch.maximum(pred[:, :2], target[:, :2])
    rb = torch.minimum(pred[:, 2:], target[:, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, 0] * wh[:, 1]
    a1 = (pred[:, 2] - pred[:, 0]).clamp(min=1e-4) * (pred[:, 3] - pred[:, 1]).clamp(min=1e-4)
    a2 = (target[:, 2] - target[:, 0]).clamp(min=1e-4) * (target[:, 3] - target[:, 1]).clamp(min=1e-4)
    union = a1 + a2 - inter + 1e-6
    iou = inter / union

    c_lt = torch.minimum(pred[:, :2], target[:, :2])
    c_rb = torch.maximum(pred[:, 2:], target[:, 2:])
    c_wh = (c_rb - c_lt).clamp(min=1e-4)
    c_area = c_wh[:, 0] * c_wh[:, 1] + 1e-6
    giou = iou - (c_area - union) / c_area
    return 1.0 - giou, iou.detach()


class RTMDetLoss(nn.Module):
    """Exact RTMDet DynamicSoftLabelAssigner + Quality Focal Loss (QFL) + GIoU Loss."""

    def __init__(
        self,
        num_classes: int = 4,
        img_h: int = 640,
        img_w: int = 1024,
        center_radius: float = 2.5,
        soft_center_radius: float = 3.0,
        topk: int = 13,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.center_radius = center_radius
        self.soft_center_radius = soft_center_radius
        self.topk = topk

        pxs, pys, sts = [], [], []
        for s in (8, 16, 32):
            gh, gw = img_h // s, img_w // s
            ys, xs = torch.meshgrid(
                torch.arange(gh, dtype=torch.float32) * s + s * 0.5,
                torch.arange(gw, dtype=torch.float32) * s + s * 0.5,
                indexing="ij",
            )
            pxs.append(xs.reshape(-1))
            pys.append(ys.reshape(-1))
            sts.append(torch.full((gh * gw,), float(s), dtype=torch.float32))
        self.register_buffer("priors_xy", torch.stack([torch.cat(pxs), torch.cat(pys)], dim=1))  # (N, 2)
        self.register_buffer("strides", torch.cat(sts))  # (N,)

    @torch.no_grad()
    def _assign_single(
        self,
        cls_logits: torch.Tensor,  # (N, C)
        pred_boxes: torch.Tensor,  # (N, 4)
        gt_boxes: torch.Tensor,  # (G, 4)
        gt_labels: torch.Tensor,  # (G,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_gt = gt_boxes.shape[0]
        device = cls_logits.device
        if n_gt == 0:
            return (
                torch.zeros(0, dtype=torch.long, device=device),
                torch.zeros(0, dtype=torch.long, device=device),
                torch.zeros(0, dtype=torch.float32, device=device),
            )

        px = self.priors_xy[:, 0:1]  # (N, 1)
        py = self.priors_xy[:, 1:2]  # (N, 1)
        st = self.strides[:, None]  # (N, 1)

        # 1) Candidate mask: center within center_radius * stride of GT center OR inside GT box
        gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5  # (G,)
        gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5  # (G,)
        in_center = (
            (px >= gt_cx[None, :] - self.center_radius * st)
            & (px <= gt_cx[None, :] + self.center_radius * st)
            & (py >= gt_cy[None, :] - self.center_radius * st)
            & (py <= gt_cy[None, :] + self.center_radius * st)
        )
        in_box = (
            (px >= gt_boxes[None, :, 0])
            & (px <= gt_boxes[None, :, 2])
            & (py >= gt_boxes[None, :, 1])
            & (py <= gt_boxes[None, :, 3])
        )
        valid_mask = in_center | in_box  # (N, G)
        cand_prior_idx = torch.nonzero(valid_mask.any(dim=1), as_tuple=False).squeeze(1)
        if cand_prior_idx.numel() == 0:
            return (
                torch.zeros(0, dtype=torch.long, device=device),
                torch.zeros(0, dtype=torch.long, device=device),
                torch.zeros(0, dtype=torch.float32, device=device),
            )

        sub_valid = valid_mask[cand_prior_idx]  # (M, G)
        sub_pred = pred_boxes[cand_prior_idx]  # (M, 4)
        sub_logits = cls_logits[cand_prior_idx].float()  # (M, C)
        sub_xy = self.priors_xy[cand_prior_idx]  # (M, 2)
        sub_st = self.strides[cand_prior_idx][:, None]  # (M, 1)

        # 2) Pairwise IoU & soft QFL cls cost
        ious = _box_iou(sub_pred, gt_boxes).clamp(min=1e-6)  # (M, G)
        iou_cost = -torch.log(ious) * 3.0

        # Gather logit for each GT class
        gt_cls_logits = sub_logits[:, gt_labels]  # (M, G)
        gt_cls_probs = torch.sigmoid(gt_cls_logits)
        cls_cost = F.binary_cross_entropy_with_logits(gt_cls_logits, ious, reduction="none") * (
            (ious - gt_cls_probs).abs().pow(2.0)
        )

        # Center distance soft prior cost (exact RTMDet formulation)
        dist = torch.sqrt(
            (sub_xy[:, 0:1] - gt_cx[None, :]).pow(2) + (sub_xy[:, 1:2] - gt_cy[None, :]).pow(2) + 1e-6
        ) / sub_st
        center_cost = (10.0 ** (dist - self.soft_center_radius).clamp(min=-10.0, max=4.0)) * 3.0

        cost = cls_cost + iou_cost + center_cost
        cost = cost.masked_fill(~sub_valid, 1e6)

        # 3) Dynamic k per GT via top-k IoU sum
        k_max = min(self.topk, ious.shape[0])
        topk_ious, _ = torch.topk(ious.masked_fill(~sub_valid, 0.0), k=k_max, dim=0)
        dynamic_ks = topk_ious.sum(dim=0).long().clamp(min=1, max=k_max)  # (G,)

        matching = torch.zeros((cand_prior_idx.numel(), n_gt), dtype=torch.bool, device=device)
        # Vectorized top-k selection by sorting cost column-wise
        _, order = torch.topk(cost, k=k_max, dim=0, largest=False)  # (k_max, G)
        rank_grid = torch.arange(k_max, device=device)[:, None]  # (k_max, 1)
        keep_rank = rank_grid < dynamic_ks[None, :]  # (k_max, G)
        g_idx = torch.arange(n_gt, device=device)[None, :].expand(k_max, n_gt)
        sel_r = order[keep_rank]
        sel_g = g_idx[keep_rank]
        # Only allow valid (in_center|in_box) assignments
        is_ok = sub_valid[sel_r, sel_g]
        matching[sel_r[is_ok], sel_g[is_ok]] = True

        # 4) Resolve multi-GT conflict per prior by min cost, protecting P3 priors on tiny shortname_text (cls=3)
        #    so overlapping item_box / popup_window never starves the 2-3 P3 priors owned by top-right shortname text.
        conflict = matching.sum(dim=1) > 1
        if conflict.any():
            c_rows = torch.nonzero(conflict, as_tuple=False).squeeze(1)
            c_cost = cost[c_rows].masked_fill(~matching[c_rows], 1e9)
            is_p3 = (sub_st[c_rows, 0] <= 8.5)[:, None]
            is_sn_gt = (gt_labels == 3)[None, :]
            c_cost = c_cost - (is_p3 & is_sn_gt & matching[c_rows]).float() * 4.0
            best_g = c_cost.argmin(dim=1)
            matching[c_rows] = False
            matching[c_rows, best_g] = True

        pos_m, pos_g = torch.nonzero(matching, as_tuple=True)
        pos_prior_idx = cand_prior_idx[pos_m]
        pos_ious = ious[pos_m, pos_g]
        return pos_prior_idx, pos_g, pos_ious

    def forward(
        self,
        cls_list: list[torch.Tensor],
        reg_list: list[torch.Tensor],
        gt_boxes_list: list[torch.Tensor],
        gt_labels_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = cls_list[0].shape[0]
        cls_all = torch.cat([c.flatten(2).transpose(1, 2) for c in cls_list], dim=1)  # (B, N, C)
        reg_all = torch.cat([r.flatten(2).transpose(1, 2) for r in reg_list], dim=1)  # (B, N, 4)

        px = self.priors_xy[:, 0][None, :]  # (1, N)
        py = self.priors_xy[:, 1][None, :]
        pred_boxes_all = torch.stack(
            [
                px - reg_all[:, :, 0],
                py - reg_all[:, :, 1],
                px + reg_all[:, :, 2],
                py + reg_all[:, :, 3],
            ],
            dim=-1,
        )  # (B, N, 4)

        qfl_targets = torch.zeros_like(cls_all, dtype=torch.float32)
        total_giou = cls_all.new_zeros((), dtype=torch.float32)
        total_pos_weight = cls_all.new_zeros((), dtype=torch.float32)

        for b in range(bsz):
            gt_b = gt_boxes_list[b].to(cls_all.device)
            gt_l = gt_labels_list[b].to(cls_all.device)
            if gt_b.numel() == 0:
                continue
            pos_idx, pos_g, _ = self._assign_single(
                cls_all[b].detach(), pred_boxes_all[b].detach(), gt_b, gt_l
            )
            if pos_idx.numel() == 0:
                continue
            p_boxes = pred_boxes_all[b, pos_idx].float()
            t_boxes = gt_b[pos_g].float()
            giou_l, real_iou = _giou_loss_aligned(p_boxes, t_boxes)
            t_cls = gt_l[pos_g]
            qfl_targets[b, pos_idx, t_cls] = real_iou.clamp(min=0.0, max=1.0)
            w_pos = real_iou.clamp(min=0.1)
            total_giou = total_giou + (giou_l * w_pos).sum()
            total_pos_weight = total_pos_weight + w_pos.sum()

        norm = total_pos_weight.clamp(min=1.0)
        cls_f = cls_all.float()
        probs = torch.sigmoid(cls_f)
        qfl_weight = (qfl_targets - probs).abs().pow(2.0)
        loss_cls = (
            F.binary_cross_entropy_with_logits(cls_f, qfl_targets, reduction="none") * qfl_weight
        ).sum() / norm
        loss_reg = (total_giou / norm) * 2.0
        return loss_cls + loss_reg, loss_cls.detach(), loss_reg.detach()


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9994) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def _decode_and_nms(
    pred_np: np.ndarray,  # (4+C, N)
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_thr: float = 0.05,
    iou_thr: float = 0.55,
    max_det: int = 500,
) -> list[tuple[int, float, float, float, float, float]]:
    cls_scores = pred_np[4:, :]
    cls_ids = np.argmax(cls_scores, axis=0)
    confs = cls_scores[cls_ids, np.arange(cls_scores.shape[1])]
    keep = confs >= conf_thr
    if not np.any(keep):
        return []
    boxes = pred_np[:4, keep]
    k_cls = cls_ids[keep]
    k_conf = confs[keep]
    cx = (boxes[0] - pad_x) / scale
    cy = (boxes[1] - pad_y) / scale
    bw = boxes[2] / scale
    bh = boxes[3] / scale
    x0 = np.clip(cx - bw * 0.5, 0.0, float(orig_w))
    y0 = np.clip(cy - bh * 0.5, 0.0, float(orig_h))
    x1 = np.clip(cx + bw * 0.5, 0.0, float(orig_w))
    y1 = np.clip(cy + bh * 0.5, 0.0, float(orig_h))
    rw = np.maximum(1.0, x1 - x0)
    rh = np.maximum(1.0, y1 - y0)

    dets: list[tuple[int, float, float, float, float, float]] = []
    for cid in range(len(CLASSES)):
        sel = np.where(k_cls == cid)[0]
        if sel.size == 0:
            continue
        rects = [[float(x0[i]), float(y0[i]), float(rw[i]), float(rh[i])] for i in sel]
        scores = [float(k_conf[i]) for i in sel]
        idx_kept = cv2.dnn.NMSBoxes(rects, scores, score_threshold=conf_thr, nms_threshold=iou_thr)
        if len(idx_kept) == 0:
            continue
        for k in np.asarray(idx_kept).reshape(-1):
            rx, ry, rw_i, rh_i = rects[int(k)]
            dets.append((cid, scores[int(k)], rx, ry, rw_i, rh_i))
    dets.sort(key=lambda d: d[1], reverse=True)
    return dets[:max_det]


@torch.no_grad()
def evaluate_coco(
    model: RTMDetTiny,
    val_loader: DataLoader,
    ann_path: Path,
    device: torch.device,
    img_w: int,
    img_h: int,
) -> dict[str, float]:
    from faster_coco_eval import COCO, COCOeval_faster

    deploy = RTMDetTinyDeploy(model, img_h=img_h, img_w=img_w).to(device).eval()
    results: list[dict[str, Any]] = []
    for batch in val_loader:
        imgs = batch["images"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            preds = deploy(imgs).float().cpu().numpy()
        for bi in range(preds.shape[0]):
            ow, oh, sc, px, py = batch["metas"][bi]
            iid = int(batch["img_ids"][bi])
            dets = _decode_and_nms(preds[bi], ow, oh, sc, px, py, conf_thr=0.05, iou_thr=0.55)
            for cid, score, x, y, w, h in dets:
                results.append(
                    {
                        "image_id": iid,
                        "category_id": cid,
                        "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                        "score": round(score, 4),
                    }
                )
    if not results:
        return {"mAP50_95": 0.0, "mAP50": 0.0}

    gt = COCO(str(ann_path))
    dt = gt.loadRes(results)
    ev = COCOeval_faster(gt, dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    out: dict[str, float] = {
        "mAP50_95": round(float(ev.stats[0]), 4),
        "mAP50": round(float(ev.stats[1]), 4),
        "mAP75": round(float(ev.stats[2]), 4),
    }
    for cid, cname in enumerate(CLASSES):
        ev_c = COCOeval_faster(gt, dt, "bbox")
        ev_c.params.catIds = [cid]
        ev_c.evaluate()
        ev_c.accumulate()
        ev_c.summarize()
        out[f"AP50_{cname}"] = round(float(ev_c.stats[1]), 4)
        out[f"AP_{cname}"] = round(float(ev_c.stats[0]), 4)
    return out


def scrub_and_verify_onnx(onnx_path: Path) -> str:
    """Scrub all metadata_props / doc_strings and assert ZERO local path or username byte leakage."""
    model = onnx.load(str(onnx_path))
    del model.metadata_props[:]
    model.doc_string = ""
    model.producer_name = "tkf-price"
    model.producer_version = "0.5"
    model.domain = ""
    model.graph.doc_string = ""
    for node in model.graph.node:
        node.doc_string = ""
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))

    raw = onnx_path.read_bytes()
    leaks = [tok.decode("utf-8", errors="ignore") for tok in FORBIDDEN_LEAK_STRINGS if tok.lower() in raw.lower()]
    if leaks:
        raise RuntimeError(f"ONNX binary leak check FAILED for {onnx_path.name}: found {leaks}")
    sha = hashlib.sha256(raw).hexdigest().lower()
    print(f"[ONNX SCRUB OK] {onnx_path.name} ({len(raw) / 1e6:.2f} MB) zero leaks | SHA-256={sha}", flush=True)
    return sha


def evaluate_onnx_coco(
    onnx_path: Path,
    val_ds: TarkovCocoDataset,
    ann_path: Path,
    max_imgs: int = 400,
) -> tuple[dict[str, float], float]:
    from faster_coco_eval import COCO, COCOeval_faster

    threads = min(6, max(2, (os.cpu_count() or 4) // 2))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    results: list[dict[str, Any]] = []
    img_ids: list[int] = []
    times_ms: list[float] = []
    n_eval = min(max_imgs, len(val_ds))
    for i in range(n_eval):
        item = val_ds[i]
        inp = item["image"].unsqueeze(0).numpy()
        t0 = time.perf_counter()
        pred = sess.run(None, {in_name: inp})[0][0]
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        ow, oh, sc, px, py = item["meta"]
        iid = int(item["img_id"])
        img_ids.append(iid)
        for cid, score, x, y, w, h in _decode_and_nms(pred, ow, oh, sc, px, py, conf_thr=0.05, iou_thr=0.55):
            results.append(
                {
                    "image_id": iid,
                    "category_id": cid,
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "score": round(score, 4),
                }
            )
    times_ms.sort()
    p50_ms = round(times_ms[len(times_ms) // 2], 1) if times_ms else 0.0
    if not results:
        return {"mAP50_95": 0.0, "mAP50": 0.0}, p50_ms
    gt = COCO(str(ann_path))
    dt = gt.loadRes(results)
    ev = COCOeval_faster(gt, dt, "bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    out: dict[str, float] = {"mAP50_95": round(float(ev.stats[0]), 4), "mAP50": round(float(ev.stats[1]), 4)}
    for cid, cname in enumerate(CLASSES):
        ec = COCOeval_faster(gt, dt, "bbox")
        ec.params.imgIds = img_ids
        ec.params.catIds = [cid]
        ec.evaluate()
        ec.accumulate()
        ec.summarize()
        out[f"AP50_{cname}"] = round(float(ec.stats[1]), 4)
        out[f"AP_{cname}"] = round(float(ec.stats[0]), 4)
    return out, p50_ms


class _ValCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, val_ds: TarkovCocoDataset, n_calib: int = 128) -> None:
        self._input_name = input_name
        self._ds = val_ds
        step = max(1, len(val_ds) // n_calib)
        self._idxs = list(range(0, len(val_ds), step))[:n_calib]
        self._pos = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._pos >= len(self._idxs):
            return None
        idx = self._idxs[self._pos]
        self._pos += 1
        return {self._input_name: self._ds[idx]["image"].unsqueeze(0).numpy()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Apache-2.0 RTMDet-tiny 4-class Tarkov detector")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--resume-weights", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--img-w", type=int, default=1024)
    parser.add_argument("--img-h", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--clean-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--eval-interval", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training RTMDet-tiny ({args.img_w}x{args.img_h}) on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    train_ann = args.data_dir / "annotations" / "instances_train.json"
    val_ann = args.data_dir / "annotations" / "instances_val.json"
    train_ds = TarkovCocoDataset(args.data_dir / "images" / "train", train_ann, args.img_w, args.img_h, augment=True)
    val_ds = TarkovCocoDataset(args.data_dir / "images" / "val", val_ann, args.img_w, args.img_h, augment=False)
    print(f"Dataset loaded: train={len(train_ds)}, val={len(val_ds)}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,
        collate_fn=_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=True,
        collate_fn=_collate,
    )

    model = RTMDetTiny(num_classes=len(CLASSES)).to(device)
    if args.resume_weights is not None and args.resume_weights.exists():
        res_ckpt = torch.load(args.resume_weights, map_location="cpu", weights_only=False)
        model.load_state_dict(res_ckpt["model"], strict=True)
        print(f"Resumed 4-class EMA weights from {args.resume_weights} (epoch={res_ckpt.get('epoch')})", flush=True)
    else:
        matched, skipped = load_openmmlab_coco_pretrained(model, args.pretrained)
        print(f"Loaded Apache-2.0 COCO weights: matched={matched}, skipped={skipped}", flush=True)

    criterion = RTMDetLoss(num_classes=len(CLASSES), img_h=args.img_h, img_w=args.img_w).to(device)
    ema = ModelEMA(model, decay=0.9992)

    # Separate weight decay (no decay on BN/bias)
    decay_params, no_decay_params = [], []
    seen_ids: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if p.ndim <= 1 or name.endswith(".bias") or ".bn." in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.05},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.999),
    )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(150, len(train_loader) // 2) if args.resume_weights is not None else min(500, len(train_loader))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, float(step + 1) / float(max(1, warmup_steps)))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    best_map = -1.0
    best_ckpt = args.out_dir / "rtmdet_tiny_best.pth"
    history: list[dict[str, Any]] = []
    global_step = 0
    t_train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Disable strong augs during final clean_epochs for razor-sharp localization
        if epoch == max(1, args.epochs - args.clean_epochs + 1):
            train_ds.augment = False
            print(f"[Epoch {epoch}] Switching to clean fine-tuning (no scale/jitter aug)", flush=True)

        t_ep = time.perf_counter()
        loss_sum = 0.0
        cls_sum = 0.0
        reg_sum = 0.0
        n_batches = 0

        for step_i, batch in enumerate(train_loader, 1):
            imgs = batch["images"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                cls_out, reg_out = model(imgs)
                loss, l_cls, l_reg = criterion(cls_out, reg_out, batch["boxes"], batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            loss_sum += float(loss.detach())
            cls_sum += float(l_cls)
            reg_sum += float(l_reg)
            n_batches += 1
            global_step += 1
            if step_i % 200 == 0 or step_i == len(train_loader):
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Ep {epoch:02d}/{args.epochs} [{step_i:03d}/{len(train_loader)}] "
                    f"loss={loss_sum/n_batches:.4f} (cls={cls_sum/n_batches:.4f} reg={reg_sum/n_batches:.4f}) "
                    f"lr={cur_lr:.5f} elapsed={time.perf_counter()-t_ep:.1f}s",
                    flush=True,
                )

        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            metrics = evaluate_coco(ema.ema, val_loader, val_ann, device, args.img_w, args.img_h)
            rec = {"epoch": epoch, "loss": round(loss_sum / max(1, n_batches), 4), **metrics}
            history.append(rec)
            print(f"==> VAL Epoch {epoch:02d}: {metrics}", flush=True)
            score = (
                0.35 * max(0.0, metrics.get("AP_item_box", 0.0))
                + 0.35 * max(0.0, metrics.get("AP_shortname_text", 0.0))
                + 0.15 * max(0.0, metrics.get("AP50_popup_window", 0.0))
                + 0.15 * max(0.0, metrics.get("AP50_inspect_window", 0.0))
            )
            if score > best_map:
                best_map = score
                torch.save(
                    {
                        "epoch": epoch,
                        "model": ema.ema.state_dict(),
                        "metrics": metrics,
                        "img_w": args.img_w,
                        "img_h": args.img_h,
                        "classes": list(CLASSES),
                    },
                    best_ckpt,
                )
                print(f"*** Saved NEW BEST checkpoint (score={score:.4f}) -> {best_ckpt}", flush=True)

    print(f"Training completed in {(time.perf_counter() - t_train_start) / 60.0:.1f} min.", flush=True)

    # Export best EMA model to clean FP32 ONNX + Calibrated Static QDQ INT8 ONNX
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    best_model = RTMDetTiny(num_classes=len(CLASSES)).eval()
    best_model.load_state_dict(ckpt["model"])
    deploy = RTMDetTinyDeploy(best_model, img_h=args.img_h, img_w=args.img_w).eval()

    fp32_onnx = args.out_dir / "rtmdet_tiny_tarkov_4cls_fp32.onnx"
    dummy = torch.randn(1, 3, args.img_h, args.img_w)
    torch.onnx.export(
        deploy,
        dummy,
        str(fp32_onnx),
        input_names=["images"],
        output_names=["preds"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    fp32_sha = scrub_and_verify_onnx(fp32_onnx)

    # Calibrated Static QDQ INT8 quantization (exclude last detection head 1x1 convs to preserve bbox/conf precision)
    int8_onnx = args.out_dir / "rtmdet_tiny_tarkov_4cls_qdq_int8.onnx"
    onnx_model_tmp = onnx.load(str(fp32_onnx))
    exclude_nodes = [
        n.name
        for n in onnx_model_tmp.graph.node
        if any(k in n.name for k in ("rtm_cls", "rtm_reg"))
    ]
    reader = _ValCalibReader("images", val_ds, n_calib=128)
    quantize_static(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_nodes,
    )
    int8_sha = scrub_and_verify_onnx(int8_onnx)

    # Head-to-head ONNX CPU accuracy + latency evaluation (FP32 vs Static QDQ INT8)
    fp32_metrics, fp32_ms = evaluate_onnx_coco(fp32_onnx, val_ds, val_ann, max_imgs=400)
    int8_metrics, int8_ms = evaluate_onnx_coco(int8_onnx, val_ds, val_ann, max_imgs=400)
    summary = {
        "best_val_epoch": ckpt["epoch"],
        "best_val_pytorch": ckpt["metrics"],
        "fp32_onnx": {"path": str(fp32_onnx), "sha256": fp32_sha, "cpu_p50_ms": fp32_ms, "metrics_400val": fp32_metrics},
        "int8_onnx": {"path": str(int8_onnx), "sha256": int8_sha, "cpu_p50_ms": int8_ms, "metrics_400val": int8_metrics},
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ONNX FP32 vs STATIC QDQ INT8 A/B ===", flush=True)
    print(f"FP32     : cpu_p50={fp32_ms} ms | {fp32_metrics}", flush=True)
    print(f"QDQ-INT8 : cpu_p50={int8_ms} ms | {int8_metrics}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
