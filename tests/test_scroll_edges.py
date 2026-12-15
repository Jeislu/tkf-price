"""滚动边缘。用已知的合成前景和真实视觉索引，独立构造遮挡及否定对照。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tkf_price.config import AppConfig
from tkf_price.data.icon_index import IconIndexBuilder
from tkf_price.models import GridCellBox, ItemRecord, RecognitionResult
from tkf_price.vision.pipeline import HybridVisionPipeline
from tkf_price.vision.scroll_edges import visible_edges

P = 63
X, Y = 32, 24
BOTTOM = Y + 5 * P
H = 95
REGION = (X, Y, 4 * P, 5 * P + H, 4, 7)


def _catalog(tmp_path, cols=1, *, rotated=False, twin=False):
    icons = tmp_path / "icons"
    icons.mkdir()
    width, height = (2, cols) if rotated else (cols, 2)
    items = {}
    rng = np.random.default_rng(32)
    for uid in ("tea", "milk"):
        item = ItemRecord(uid, uid, uid, tags=["provisions"], width=width, height=height,
                          slots=width * height, best_price=14_000)
        items[uid] = item
        # 不对称纹理能分辨转向和遮挡方向，也不需从产品函数反推正确分数。
        pattern = rng.integers(15, 235, (11 * height, 11 * width, 3), dtype=np.uint8)
        icon = Image.fromarray(pattern).resize((1 + width * P, 1 + height * P), Image.Resampling.BILINEAR)
        if uid == "tea":
            original = icon
        (original if twin else icon).save(icons / f"{uid}.webp", lossless=True)

    index, _ = IconIndexBuilder(icons, tmp_path / "idx.npz").build_index(list(items.values()))
    bgr = np.array(original)[:, :, ::-1]
    return index, items, np.rot90(bgr, -1).copy() if rotated else bgr.copy()


def _grid(cols=1):
    frame = np.full((540, 360, 3), 16, dtype=np.uint8)
    # 上方有两个残格，中间有四个底边对齐的完整格。
    cells = [
        GridCellBox(X, Y, P, H, 1, 1),
        GridCellBox(X + 2 * P, Y, P, 32, 1, 1),
        *(GridCellBox(X + j * P, BOTTOM - P, P, P, 1, 1) for j in range(4)),
    ]
    frame[BOTTOM:BOTTOM + H, [X, X + cols * P]] = 92
    return frame, cells


@pytest.mark.parametrize("top", [True, False])
@pytest.mark.parametrize(("cols", "rotated"), [(1, False), (1, True), (2, False)])
def test_visible_texture_keeps_location_and_orientation(tmp_path, top, cols, rotated):
    index, _, bgr = _catalog(tmp_path, cols, rotated=rotated)
    crop = bgr[-H:] if top else bgr[:H]
    before = crop.copy()
    hits = index.match_visible(crop, cols, 2, 2 * P + 1, clipped_top=top)
    wrong_end = index.match_visible(crop, cols, 2, 2 * P + 1, clipped_top=not top)
    assert hits[0].uid == "tea" and hits[0].rotated == rotated
    assert hits[0].score > 0.95 and hits[0].score - hits[1].score > 0.25
    assert not wrong_end or wrong_end[0].score < hits[0].score - 0.20
    np.testing.assert_array_equal(crop, before)


def test_visible_empty_or_invalid_is_never_a_strong_match(tmp_path):
    index, _, _ = _catalog(tmp_path)
    flat = np.full((H, P + 1, 3), 74, np.uint8)
    assert all(np.isfinite(c.score) and c.score < 0.3
               for c in index.match_visible(flat, 1, 2, 2 * P + 1, clipped_top=False))
    assert not index.match_visible(flat[:2], 1, 2, 2 * P + 1, clipped_top=False)
    assert not index.match_visible(flat, 1, 2, H, clipped_top=True)
    assert not index.match_visible(flat, 2, 3, 3 * P + 1, clipped_top=False)


@pytest.mark.parametrize("distractors", [0, 16])
def test_matching_visible_halves_remain_ambiguous_even_with_many_other_icons(tmp_path, distractors):
    icons = tmp_path / "icons"
    icons.mkdir()
    items = {}
    rng = np.random.default_rng(419)
    visible = rng.integers(60, 205, (8, 16, 3), dtype=np.uint8)
    visible = np.array(Image.fromarray(visible).resize((64, 32), Image.Resampling.BILINEAR))
    for i in range(distractors + 2):
        uid = f"pack-{i}"
        items[uid] = ItemRecord(uid, uid, uid, tags=["barter"], width=1, height=1, best_price=(i + 1) * 3000)
        rgb = np.full((64, 64, 3), (42, 39, 36), dtype=np.uint8)
        rgb[32:] = visible
        if i == 1:
            # 第二件只有屏幕以外的区域和第一件不同。
            rgb[:32] = (244, 239, 248)
        elif i >= 2:
            # 其余候选的遮挡部分恰好接近背景，但露出来的物体不同。
            rgb[32:] = np.roll(visible, 2 + i % 3, axis=1)
            rgb[40:47] = rng.integers(65, 200, (7, 64, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(icons / f"{uid}.webp", lossless=True)
    index, _ = IconIndexBuilder(icons, tmp_path / "idx.npz").build_index(list(items.values()))
    assert not index.get_twin_info("pack-0", 1, 1)[0]
    crop = visible[:, :, ::-1].copy()
    hits = index.match_visible(crop, 1, 1, 64, clipped_top=True)
    assert {c.uid for c in hits[:2]} == {"pack-0", "pack-1"}
    assert hits[0].score > .95 and abs(hits[0].score - hits[1].score) < .02
    frame, cells = _grid()
    frame[Y:Y + 32, X + 2 * P:X + 2 * P + 64] = crop
    results = [RecognitionResult(c, None, 0, True, "unknown") for c in cells]
    _pipe(tmp_path, index, items)._recover_visible_edges(frame, results, index, float("inf"))
    assert not any(r.item for r in results)


def test_expanding_a_wide_fragment_cannot_consume_an_item_in_the_other_column():
    frame, cells = _grid(2)
    cells.append(GridCellBox(X, BOTTOM + 31, 2 * P, 64, 2, 1))
    assert any(not top for _, _, top in visible_edges(frame, cells, [REGION], P))
    cells.append(GridCellBox(X + P, BOTTOM, P, 30, 1, 1))
    assert not any(not top for _, _, top in visible_edges(frame, cells, [REGION], P))


@pytest.mark.parametrize(("width", "height", "rotated"), [(1, 1, False), (2, 1, True), (2, 2, False)])
def test_pruning_keeps_both_plausible_prices_at_the_right_indices(tmp_path, width, height, rotated):
    icons = tmp_path / "icons"
    icons.mkdir()
    rng = np.random.default_rng(851)
    items = []
    templates = []
    for i in range(23):
        uid = f"parcel-{i:02d}"
        items.append(ItemRecord(uid, uid, uid, tags=["barter"], width=width, height=height,
                                slots=width * height, best_price=(i + 1) * 3100))
        pattern = rng.integers(45, 200, (12 * height, 12 * width, 3), dtype=np.uint8)
        if i == 21:
            pattern = (templates[9] * .86 + pattern * .14).astype(np.uint8)
        templates.append(pattern)
        image = Image.fromarray(pattern).resize((1 + width * P, 1 + height * P), Image.Resampling.BILINEAR)
        image.save(icons / f"{uid}.webp", lossless=True)
        if i == 9:
            bgr = np.array(image)[:, :, ::-1]
            source = np.rot90(bgr, -1) if rotated else bgr

    index, _ = IconIndexBuilder(icons, tmp_path / "idx.npz").build_index(items)
    cols, rows = (height, width) if rotated else (width, height)
    for top in (True, False):
        cut = len(source) // 3
        visible = source[cut:] if top else source[:-cut]
        hits = index.match_visible(visible.copy(), cols, rows, len(source), clipped_top=top)
        assert [c.uid for c in hits[:2]] == ["parcel-09", "parcel-21"]
        assert all(c.rotated == rotated and c.score > .90 for c in hits[:2])
        assert hits[0].score - hits[1].score < .12


def test_hidden_alpha_cannot_turn_indistinguishable_prices_into_a_confident_match(tmp_path):
    """同一可见前景在两张原图里占比不同，不能借不可见部分排除竞争者。"""
    folder = tmp_path / "icons"
    folder.mkdir()
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[32:, 22:32] = (200, 120, 65, 255)
    rgba[36:42, 22:32] = (65, 210, 140, 255)
    rgba[49:55, 22:32] = (230, 220, 120, 255)
    items = {}
    for i, uid in enumerate(("thin", "wide")):
        items[uid] = ItemRecord(uid, uid, uid, tags=["barter"], width=1, height=1,
                                best_price=8_000 if i == 0 else 67_000)
        if i:
            rgba[:32] = (162, 41, 197, 255)
        Image.fromarray(rgba).save(folder / f"{uid}.webp", lossless=True)
    index, _ = IconIndexBuilder(folder, tmp_path / "idx.npz").build_index(list(items.values()))
    bucket = index.buckets[(1, 1)]
    visible_weight = bucket.p_l.reshape(2, bucket.th, bucket.tw)[:, bucket.th // 2 + 1:-1].sum((1, 2))
    assert min(visible_weight) < .30 < max(visible_weight)
    assert not any(bucket.has_twin)
    crop = np.where(rgba[32:, :, 3:] > 0, rgba[32:, :, 2::-1], np.uint8([36, 39, 42]))
    hits = index.match_visible(crop, 1, 1, 64, clipped_top=True)
    assert not hits or (len(hits) == 2 and abs(hits[0].score - hits[1].score) < .02)
    frame, cells = _grid()
    frame[Y:Y + 32, X + 2 * P:X + 2 * P + 64] = crop
    results = [RecognitionResult(c, None, 0, True, "unknown") for c in cells]
    _pipe(tmp_path, index, items)._recover_visible_edges(frame, results, index, float("inf"))
    assert not any(r.item for r in results)


@pytest.mark.parametrize("defect", ["missing_side", "internal_line", "occupied", "searching", "no_cut", "small"])
def test_edge_geometry_rejects_unsafe_extensions(defect):
    frame, cells = _grid()
    region = REGION
    if defect == "missing_side":
        frame[BOTTOM:, X] = 16
    elif defect == "internal_line":
        frame[BOTTOM + P, X:X + P] = 120
    elif defect == "occupied":
        cells.append(GridCellBox(X, BOTTOM, P, P, 1, 1))
    elif defect == "searching":
        cells.append(GridCellBox(X, BOTTOM + 31, P, 64, 1, 1, is_searching=True))
    elif defect == "no_cut":
        frame[BOTTOM:, [X, X + P]] = 92
    else:
        region = (*REGION[:-1], 4)
    assert not any(not top for _, _, top in visible_edges(frame, cells, [region], P))


def _pipe(tmp_path, index, items):
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    pipeline = HybridVisionPipeline(
        cfg=cfg, db=SimpleNamespace(get=items.get), icon_index=index, ocr=SimpleNamespace(enabled=False),
        skip_state_gate=True, enable_ctc=False, enable_lab_reranker=False,
    )
    pipeline._active_cell_px = P
    pipeline._active_grid_regions = [REGION, REGION]  # 重叠区域不能重复贴签
    return pipeline


@pytest.mark.parametrize(("cols", "partial"), [(1, False), (1, True), (2, True)])
def test_recover_top_and_missing_or_truncated_lower_box_once(tmp_path, cols, partial):
    index, items, bgr = _catalog(tmp_path, cols)
    pipe = _pipe(tmp_path, index, items)
    frame, cells = _grid(cols)
    if cols == 1:
        frame[Y:Y + H, X:X + P + 1] = bgr[-H:]
    frame[BOTTOM:BOTTOM + H, X:X + cols * P + 1] = bgr[:H]
    frame[BOTTOM:BOTTOM + H, [X, X + cols * P]] = 92
    if partial:
        cells.append(GridCellBox(X, BOTTOM + 31, cols * P, 64, cols, 1))
    results = [RecognitionResult(c, None, 0, True, "unknown") for c in cells]
    pipe._recover_visible_edges(frame, results, index, float("inf"))
    assert len(results) == 7
    expected = [Y, BOTTOM] if cols == 1 else [BOTTOM]
    assert [r.cell.y for r in results if r.item] == expected
    for r in results:
        if r.item:
            assert r.item.uid == "tea" and r.matched_via == "icon_visible" and not r.is_low_confidence
            assert r.cell == GridCellBox(X, r.cell.y, P * cols, H, cols, 2)
    if partial:
        assert cells[-1].h == 64  # 原检测器框不允许被污染


@pytest.mark.parametrize("guard", ["expired", "twin", "stack", "no_price", "key", "tagged", "ocr", "reject", "count"])
def test_edge_recovery_leaves_unsafe_existing_results_alone(tmp_path, guard):
    index, items, bgr = _catalog(tmp_path, twin=guard == "twin")
    pipe = _pipe(tmp_path, index, items)
    frame, cells = _grid()
    frame[Y:Y + H, X:X + P + 1] = bgr[-H:]
    results = [RecognitionResult(c, None, 0, True, "unknown") for c in cells]
    if guard == "stack":
        items["tea"].stack_max_size = 20
    elif guard == "no_price":
        items["tea"].best_price = 0
    elif guard == "key":
        items["tea"].tags = ["keys"]
    elif guard == "tagged":
        results[0] = RecognitionResult(cells[0], items["milk"], 0.99, False, "icon+ocr")
    elif guard == "ocr":
        results[0] = replace(results[0], ocr_text="milk", ocr_conf=0.99)
    elif guard == "reject":
        results[0].matched_via = "price_ambiguous"
    elif guard == "count":
        results[0].stack_count = 15
    before = [replace(r, cell=replace(r.cell)) for r in results]
    pipe._recover_visible_edges(frame, results, index, 0 if guard == "expired" else float("inf"))
    assert results == before
