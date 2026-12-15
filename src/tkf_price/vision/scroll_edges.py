"""滚动容器边缘的可见格，坐标始终限制在当前截图。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator

import numpy as np

from tkf_price.models import GridCellBox


def _truncated_height(frame: np.ndarray, x: int, y: int, pitch: int, width: int) -> int:
    """下缘漏框必须有左右两条连续格线、共同的截口，且整格处分隔线消失。"""
    limit = 2 * pitch
    if min(x, y) < 1 or x + width + 2 > frame.shape[1] or y + limit > frame.shape[0]:
        return 0
    roi = frame[y:y + limit, x - 1:x + width + 2]
    sides = np.stack((roi[:, :3], roi[:, -3:]), axis=1).astype(np.int16)
    gray = sides.mean(axis=-1)
    neutral = (gray >= 50) & (gray < 155) & (np.ptp(sides, axis=-1) <= 24)
    covered = neutral.any(axis=2).all(axis=1)
    if covered[:pitch].mean() < 0.85:
        return 0
    # 若是两个单格，不能跨内部横线合成一个物品。
    middle = roi[pitch - 2:pitch + 3, 4:-4].astype(np.int16)
    ridge = (middle[2] - (middle[0] + middle[4]) * 0.5).mean(axis=1)
    if ((ridge > 4) & (np.ptp(middle[2], axis=1) <= 24)).mean() > 0.60:
        return 0
    gap = max(4, round(0.08 * pitch))
    gaps = np.convolve((~covered[pitch:]).astype(np.int32), np.ones(gap, dtype=np.int32), mode="valid")
    ends = np.flatnonzero(gaps == gap)
    if not ends.size:
        return 0
    height = pitch + int(ends[0])
    return height if pitch * 1.25 <= height <= pitch * 1.82 and covered[:height].mean() >= 0.85 else 0


def visible_edges(
    frame: np.ndarray,
    cells: list[GridCellBox],
    regions: list[tuple[int, int, int, int, int, int]],
    pitch: int,
) -> Iterator[tuple[int | None, GridCellBox, bool]]:
    """返回已有格索引（漏框为 None）、可见框和是否顶端截断。仅处理连续大网格边缘。"""
    if pitch < 32:
        return
    checked: set[tuple[int, int]] = set()
    emitted: set[int] = set()
    for rx, ry, rw, rh, cols, rows in regions:
        if rows < 6 or cols < 3:
            continue
        members = [
            (i, c) for i, c in enumerate(cells)
            if rx - 3 <= c.x and c.x + c.w <= rx + rw + 3 and ry - 3 <= c.y and c.y + c.h <= ry + rh + 3
        ]
        if len(members) < 6:
            continue
        clipped = []
        for i, c in members:
            if c.is_searching or c.cols != 1 or abs(c.w - pitch) > 0.08 * pitch:
                continue
            top = c.y - ry <= 0.20 * pitch
            if not top and ry + rh - (c.y + c.h) > 0.18 * pitch:
                continue
            if 0.40 <= c.h / pitch <= 0.77 or 1.27 <= c.h / pitch <= 1.84:
                clipped.append((i, c, top))
        if len(clipped) < 2:
            continue
        for i, c, top in clipped:
            if i not in emitted:
                emitted.add(i)
                yield i, c, top
        # 从已知上边界向下找两行高的物品。至少两个框底边一致时才允许向空列外推。
        ends = [
            c for _, c in members if not c.is_searching
            and 0.60 * pitch < ry + rh - (c.y + c.h) < 1.85 * pitch
        ]
        anchors = [(c.x + j * pitch, c.y + c.h) for c in ends for j in range(c.cols)]
        for y, count in Counter(c.y + c.h for c in ends).most_common(1):
            if count >= 2 and abs(rw - cols * pitch) <= 3:
                anchors.extend((rx + j * pitch, y) for j in range(cols))
        for x, y in anchors:
            if (x, y) in checked or x + pitch > rx + rw + 3:
                continue
            checked.add((x, y))
            overlap = [
                i for i, b in enumerate(cells)
                if x + 3 < b.x + b.w and x + pitch - 3 > b.x and y + 3 < b.y + b.h and y + 2 * pitch > b.y
            ]
            if len(overlap) > 1:
                continue
            index = overlap[0] if overlap else None
            width = pitch
            if index is not None:
                # 检测器有时只框住最下面一截。只能扩展这个框，不得吞并别的物品。
                b = cells[index]
                if (
                    b.is_searching or b.cols not in (1, 2) or abs(x - b.x) > 3
                    or abs(b.w - b.cols * pitch) > 3 or not 0.20 * pitch < b.y - y < 0.85 * pitch
                ):
                    continue
                width = b.cols * pitch
                if b.cols > 1 and any(
                    i != index and x + pitch + 3 < other.x + other.w and x + width - 3 > other.x
                    and y + 3 < other.y + other.h and y + 2 * pitch > other.y
                    for i, other in enumerate(cells)
                ):
                    continue
            height = _truncated_height(frame, x, y, pitch, width)
            if not height:
                continue
            if index is not None and abs(cells[index].y + cells[index].h - y - height) > 0.17 * pitch:
                continue
            yield index, GridCellBox(x, y, width, height, width // pitch, 2), False
