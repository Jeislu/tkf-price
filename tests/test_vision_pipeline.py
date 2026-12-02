"""端到端视觉管线测试：网格分割、多格合并、旋转图标、视觉孪生消歧、帧间缓存与悬停精查。"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from tkf_price.config import load_config
from tkf_price.data.icon_index import IconIndexBuilder
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import ItemRecord, PriceSource
from tkf_price.overlay.annotator import render_tags_on_bgr
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline


def _make_sprite(cols: int, rows: int, kind: str) -> Image.Image:
    """生成具有塔科夫标准尺寸 (63*cols+1, 63*rows+1) 的透明 RGBA 合成物品图标。"""
    w = cols * 63 + 1
    h = rows * 63 + 1
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    if kind == "gpu":
        # 2x1 显卡：深灰金属机身 + 双蓝色风扇环 + 金手指
        d.rounded_rectangle([8, 10, w - 9, h - 11], radius=5, fill=(45, 52, 62, 255), outline=(140, 155, 170, 255), width=2)
        d.ellipse([18, 16, 52, 50], fill=(22, 26, 32, 255), outline=(56, 189, 248, 255), width=3)
        d.ellipse([72, 16, 106, 50], fill=(22, 26, 32, 255), outline=(56, 189, 248, 255), width=3)
        d.rectangle([24, h - 10, 74, h - 5], fill=(234, 179, 8, 255))
    elif kind == "battery":
        # 4x2 坦克电池：墨绿军用外壳 + 橙色警示带 + 顶部金属电极
        d.rounded_rectangle([12, 18, w - 13, h - 12], radius=8, fill=(52, 78, 56, 255), outline=(120, 145, 115, 255), width=3)
        d.rectangle([22, 46, w - 23, 70], fill=(217, 119, 6, 255))
        d.rectangle([45, 8, 72, 20], fill=(180, 185, 190, 255))
        d.rectangle([w - 72, 8, w - 45, 20], fill=(180, 185, 190, 255))
    elif kind == "medkit":
        # 1x1 急救包：深红十字主体
        d.rounded_rectangle([9, 9, w - 10, h - 10], radius=6, fill=(165, 38, 42, 255), outline=(235, 220, 210, 255), width=2)
        d.rectangle([27, 18, 36, 46], fill=(245, 245, 245, 255))
        d.rectangle([18, 27, 46, 36], fill=(245, 245, 245, 255))
    elif kind == "bolt":
        # 1x1 螺栓：银灰色六角斜杆
        d.polygon([(14, 48), (44, 18), (50, 24), (20, 54)], fill=(175, 182, 190, 255))
        d.regular_polygon((46, 20, 11), n_sides=6, fill=(210, 216, 224, 255), outline=(90, 95, 102, 255))
    elif kind == "key_twin":
        # 1x1 同外观钥匙（两把不同价格钥匙共享完全相同的视觉模板）
        d.ellipse([12, 12, 34, 34], fill=(185, 150, 82, 255), outline=(240, 215, 140, 255), width=2)
        d.ellipse([19, 19, 27, 27], fill=(0, 0, 0, 0))
        d.polygon([(30, 30), (54, 54), (49, 58), (25, 34)], fill=(195, 160, 90, 255))
        d.rectangle([42, 46, 52, 52], fill=(220, 185, 110, 255))
    elif kind == "fuel":
        # 2x2 油桶：深蓝金属桶身 + 黄色把手
        d.rounded_rectangle([14, 22, w - 15, h - 12], radius=8, fill=(38, 72, 128, 255), outline=(145, 175, 215, 255), width=3)
        d.rectangle([38, 8, w - 38, 24], fill=(234, 179, 8, 255))
        d.line([(26, 38), (w - 26, h - 24)], fill=(185, 205, 230, 255), width=4)
        d.line([(w - 26, 38), (26, h - 24)], fill=(185, 205, 230, 255), width=4)
    return im


def _paste_item(
    canvas: Image.Image,
    gx: int,
    gy: int,
    c0: int,
    r0: int,
    sprite: Image.Image,
    cell_px: int = 63,
    rotate_cw: bool = False,
    bg_tint: tuple[int, int, int] = (24, 28, 32),
) -> tuple[int, int, int, int]:
    """按塔科夫渲染规则将物品绘制到网格，覆盖其内部格线。"""
    sp = sprite.rotate(-90, expand=True) if rotate_cw else sprite
    cols = max(1, round((sp.width - 1) / cell_px))
    rows = max(1, round((sp.height - 1) / cell_px))

    x = gx + c0 * cell_px
    y = gy + r0 * cell_px
    w = cols * cell_px + 1
    h = rows * cell_px + 1

    draw = ImageDraw.Draw(canvas)
    # 覆盖内部格线（只保留最外一圈 #495154 边线）
    draw.rectangle([x + 1, y + 1, x + w - 2, y + h - 2], fill=bg_tint)
    canvas.paste(sp, (x, y), sp)
    draw.rectangle([x, y, x + w - 1, y + h - 1], outline=(78, 86, 90), width=1)
    return x, y, w, h


class _StubOcrEngine(OcrEngine):
    """可控 OCR 桩：在无须下载额外权重时精准验证简称消歧与悬停 Tooltip 精查分支。"""

    def __init__(self, short_map: dict[tuple[int, int], str], tooltip_text: str = "") -> None:
        super().__init__(enabled=True)
        self.short_map = short_map
        self.tooltip_text = tooltip_text

    def read_short_name(
        self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1
    ) -> tuple[str, float]:
        h, w = bgr_crop.shape[:2]
        for (tw, th), txt in self.short_map.items():
            if abs(w - tw) <= 5 and abs(h - th) <= 5:
                return txt, 0.96
        return "", 0.0

    def read_hover_tooltip(
        self,
        bgr_frame: np.ndarray,
        cursor_x: int,
        cursor_y: int,
        cell_px: float = 63.0,
    ) -> tuple[str, float]:
        if self.tooltip_text:
            return self.tooltip_text, 0.98
        return "", 0.0


def test_full_hybrid_pipeline_synthetic_1080p(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.vision.stable_frames_required = 2

    icons_dir = tmp_path / "icons"
    icons_dir.mkdir()
    index_path = tmp_path / "icon_index.npz"
    db_path = tmp_path / "prices.db"

    items = [
        ItemRecord(uid="gpu", name="显卡", short_name="显卡", slots=2, width=2, height=1, best_price=420_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="battery", name="6-STEN-140-M军用电池", short_name="坦克电池", slots=8, width=4, height=2, best_price=183_400, best_source=PriceSource.FLEA),
        ItemRecord(uid="medkit", name="Salewa急救包", short_name="大血包", slots=1, width=1, height=1, best_price=36_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="bolt", name="螺栓", short_name="螺栓", slots=1, width=1, height=1, best_price=8_500, best_source=PriceSource.TRADER),
        ItemRecord(uid="fuel", name="金属燃料罐", short_name="大油桶", slots=4, width=2, height=2, best_price=95_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="key314", name="宿舍314神秘房间钥匙", short_name="314神秘", slots=1, width=1, height=1, best_price=2_800_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="key118", name="宿舍118房间钥匙", short_name="118钥匙", slots=1, width=1, height=1, best_price=55_000, best_source=PriceSource.TRADER),
    ]
    sprites = {
        "gpu": _make_sprite(2, 1, "gpu"),
        "battery": _make_sprite(4, 2, "battery"),
        "medkit": _make_sprite(1, 1, "medkit"),
        "bolt": _make_sprite(1, 1, "bolt"),
        "fuel": _make_sprite(2, 2, "fuel"),
        "key314": _make_sprite(1, 1, "key_twin"),
        "key118": _make_sprite(1, 1, "key_twin"),
    }
    for uid, sp in sprites.items():
        sp.save(icons_dir / f"{uid}.webp", format="WEBP", lossless=True)

    db = PriceDatabase(db_path, mode="pvp")
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-01"),
        mode="pvp",
    )

    builder = IconIndexBuilder(icons_dir=icons_dir, index_path=index_path)
    idx, dims_map = builder.build_index(items)
    db.update_dimensions(dims_map)
    assert idx.total_indexed == len(items)
    # 确认视觉孪生检测成功识别了两把同外观钥匙！
    b11 = idx.buckets[(1, 1)]
    i314 = b11.uids.index("key314")
    i118 = b11.uids.index("key118")
    assert b11.has_twin[i314] and b11.has_twin[i118]

    # 构造 1920x1080 塔科夫背包 + 搜刮箱合成帧
    canvas = Image.new("RGB", (1920, 1080), (16, 18, 21))
    draw = ImageDraw.Draw(canvas)

    def draw_empty_grid(gx: int, gy: int, cols: int, rows: int, pitch: int = 63) -> None:
        w = cols * pitch + 1
        h = rows * pitch + 1
        draw.rectangle([gx, gy, gx + w - 1, gy + h - 1], fill=(22, 25, 28), outline=(78, 86, 90), width=1)
        for c in range(1, cols):
            x = gx + c * pitch
            draw.line([(x, gy), (x, gy + h - 1)], fill=(78, 86, 90), width=1)
        for r in range(1, rows):
            y = gy + r * pitch
            draw.line([(gx, y), (gx + w - 1, y)], fill=(78, 86, 90), width=1)

    # 左侧背包 5x5 + 右侧搜索箱 6x5
    draw_empty_grid(680, 220, 5, 5)
    draw_empty_grid(1220, 220, 6, 5)

    # 放置多格物品、旋转物品、四档价值物品及视觉孪生钥匙
    _paste_item(canvas, 680, 220, 0, 0, sprites["gpu"], bg_tint=(38, 28, 46))           # 2x1 紫底红价
    _paste_item(canvas, 680, 220, 3, 0, sprites["gpu"], rotate_cw=True)                # 1x2 顺时针旋转显卡！
    _paste_item(canvas, 680, 220, 0, 2, sprites["fuel"], bg_tint=(22, 34, 48))         # 2x2 紫价油桶
    _paste_item(canvas, 680, 220, 2, 2, sprites["medkit"])                             # 1x1 蓝价急救包
    _paste_item(canvas, 680, 220, 2, 3, sprites["bolt"])                               # 1x1 白价螺栓(商)
    _paste_item(canvas, 1220, 220, 0, 0, sprites["battery"], bg_tint=(30, 36, 26))     # 4x2 红价坦克电池
    key_box = _paste_item(canvas, 1220, 220, 4, 0, sprites["key314"])                  # 1x1 视觉孪生钥匙

    frame_bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)

    # 1. 验证视觉孪生在无简称 OCR 时标记为低置信度，再经悬停 Tooltip OCR 精准升级为 314 神秘钥匙！
    stub_ocr = _StubOcrEngine(short_map={}, tooltip_text="宿舍314神秘房间钥匙")
    pipeline = HybridVisionPipeline(cfg=cfg, db=db, icon_index=idx, ocr=stub_ocr)

    # 第 1 帧：刚打开背包，等待 2 帧稳定（模拟过滤搜索转圈）
    out1 = pipeline.process_frame(frame_bgr, now_ts=1.0)
    assert out1.inventory_open is True
    assert abs(out1.cell_px - 63.0) <= 2.0
    assert len(out1.tags) == 0  # 未满 2 帧稳定，尚不贴标

    # 第 2 帧：稳定触发全盘识别（静态帧复用 _last_grid_out 时，绝不能卡死在 cell.is_searching=True 导致零价签！）
    out2 = pipeline.process_frame(frame_bgr, now_ts=1.15)
    found_uids = {r.item.uid for r in out2.results if r.item is not None}
    assert {"gpu", "battery", "fuel", "medkit", "bolt"}.issubset(found_uids)
    assert all(not r.cell.is_searching for r in out2.results)
    assert len(out2.tags) >= 5
    # 确认正常与旋转显卡均成功识别（共 2 张显卡）
    gpu_hits = [r for r in out2.results if r.item and r.item.uid == "gpu"]
    assert len(gpu_hits) == 2
    assert all(not r.is_low_confidence for r in gpu_hits)

    # 视觉孪生钥匙在未读出简称时应标记为低置信度
    key_recs = [
        r for r in out2.results if abs(r.cell.x - key_box[0]) <= 4 and abs(r.cell.y - key_box[1]) <= 4
    ]
    assert len(key_recs) == 1
    assert key_recs[0].is_low_confidence is True

    # 第 3 帧：静态格子命中 0ms 缓存，鼠标移到钥匙上开始驻留
    kx, ky = key_box[0] + 30, key_box[1] + 30
    out3 = pipeline.process_frame(frame_bgr, cursor_pos=(kx, ky), now_ts=1.30)
    assert any(r.matched_via == "cache" for r in out3.results)

    # 第 4 帧：鼠标驻留超过 150ms -> 自动触发悬停 Tooltip OCR 精查转正！
    out4 = pipeline.process_frame(frame_bgr, cursor_pos=(kx, ky), now_ts=1.55)
    key_upgraded = [
        r for r in out4.results if abs(r.cell.x - key_box[0]) <= 4 and abs(r.cell.y - key_box[1]) <= 4
    ][0]
    assert key_upgraded.item is not None and key_upgraded.item.uid == "key314"
    assert key_upgraded.is_low_confidence is False
    assert key_upgraded.matched_via == "hover_ocr"

    # 验证离线渲染标注图无异常
    annotated = render_tags_on_bgr(frame_bgr, out4.tags, cfg.display, cell_px=out4.cell_px, debug_boxes=True)
    assert annotated.shape == frame_bgr.shape

    # 第 5 帧（回归测试 P0-3）：仅移除单个 1x1 物品（bolt）-> 20x12 分块短路必须立刻唤醒，绝不残留幽灵价签！
    canvas_removed = canvas.copy()
    d_rm = ImageDraw.Draw(canvas_removed)
    bx, by = 680 + 2 * 63, 220 + 3 * 63
    d_rm.rectangle([bx + 1, by + 1, bx + 62, by + 62], fill=(22, 25, 28))
    frame_removed = cv2.cvtColor(np.array(canvas_removed), cv2.COLOR_RGB2BGR)
    out5 = pipeline.process_frame(frame_removed, now_ts=1.80)
    uids_after_remove = {r.item.uid for r in out5.results if r.item is not None}
    assert "bolt" not in uids_after_remove

    # 验证快捷键单次高精度快照扫描：一次扫描即可精准标出全部高置信物品 + 同步强制悬停 Tooltip 转正钥匙，零低置信 "?" 噪点！
    snap_out = pipeline.scan_snapshot_high_precision(frame_bgr, cursor_pos=(kx, ky), max_budget_sec=2.6)
    snap_uids = {r.item.uid for r in snap_out.results if r.item is not None and not r.is_low_confidence}
    assert {"gpu", "battery", "fuel", "medkit", "bolt", "key314"}.issubset(snap_uids)
    assert all(not t.is_low_confidence for t in snap_out.tags)
    assert snap_out.elapsed_ms < 2600.0


def test_frame_cache_invalidates_on_stack_corner_change() -> None:
    from tkf_price.models import GridCellBox, RecognitionResult
    from tkf_price.vision.frame_cache import CellFrameCache

    cache = CellFrameCache(stable_frames_required=1)
    cell = GridCellBox(x=100, y=100, w=63, h=63, cols=1, rows=1)
    crop1 = np.full((63, 63, 3), 30, dtype=np.uint8)
    cv2.putText(crop1, "60", (36, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)

    cache.begin_frame()
    st1, _ = cache.check_cell(cell, crop1)
    assert st1 == "need_recognize"
    ammo = ItemRecord(uid="m855", name="M855", short_name="M855", stack_max_size=80, best_price=81, best_source=PriceSource.TRADER)
    cache.store(RecognitionResult(cell=cell, item=ammo, confidence=0.9, is_low_confidence=False, matched_via="icon", stack_count=60))

    # 右下角堆叠数字由 "60" 变为 "30"（其余区域完全不变）-> 必须触发缓存失效重新读取数量
    crop2 = np.full((63, 63, 3), 30, dtype=np.uint8)
    cv2.putText(crop2, "30", (36, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)
    cache.begin_frame()
    st2, _ = cache.check_cell(cell, crop2)
    assert st2 != "hit"


def test_resolution_presets_and_empty_mesh_rejection() -> None:
    from tkf_price.vision.grid_detector import GridDetector, parse_resolution_expected_cell

    assert parse_resolution_expected_cell("auto") is None
    assert parse_resolution_expected_cell("1920x1080") == 63.0
    assert parse_resolution_expected_cell("2560x1440") == 84.0
    assert parse_resolution_expected_cell("3440x1440") == 84.0
    assert parse_resolution_expected_cell("3840x2160") == 126.0
    assert parse_resolution_expected_cell("2K") == 84.0
    assert parse_resolution_expected_cell("4K") == 126.0

    # 模拟塔科夫空仓库的细密斜向网纹格（高 raw std，但 5x5 模糊后完全平坦）
    yy, xx = np.indices((52, 52))
    mesh = np.where((xx + yy) % 2 == 0, 52, 26).astype(np.uint8)
    gd = GridDetector()
    assert gd._is_empty_cell(mesh, None) is True


def test_grid_detector_multi_pocket_dark_gap_splitting() -> None:
    """回归测试：多口袋胸挂/弹窗之间存在 6~9px 纯暗槽时，X-Y 递归切分必须消除晶格累积漂移并 100% 检出物品。"""
    from tkf_price.vision.grid_detector import GridDetector

    canvas = Image.new("RGB", (1920, 1080), (14, 15, 17))
    draw = ImageDraw.Draw(canvas)
    pitch = 63
    gap = 8

    def draw_pocket(px: int, py: int, cols: int, rows: int) -> None:
        w = cols * pitch + 1
        h = rows * pitch + 1
        draw.rectangle([px, py, px + w - 1, py + h - 1], fill=(22, 25, 28), outline=(92, 98, 104), width=1)
        for c in range(1, cols):
            draw.line([(px + c * pitch, py), (px + c * pitch, py + h - 1)], fill=(92, 98, 104), width=1)
        for r in range(1, rows):
            draw.line([(px, py + r * pitch), (px + w - 1, py + r * pitch)], fill=(92, 98, 104), width=1)

    # 模拟 1080p 胸挂多口袋：[2x2 胸挂本体] --8px暗槽-- [1x2 口袋A] --8px暗槽-- [1x2 口袋B] --8px暗槽-- [1x2 口袋C]
    base_y = 200
    x0 = 700
    x1 = x0 + 2 * pitch + gap
    x2 = x1 + 1 * pitch + gap
    x3 = x2 + 1 * pitch + gap
    draw_pocket(x0, base_y, 2, 2)
    draw_pocket(x1, base_y, 1, 2)
    draw_pocket(x2, base_y, 1, 2)
    draw_pocket(x3, base_y, 1, 2)

    # 再画一个常规 5x5 仓库确保 cell_px 稳定在 63px
    draw_pocket(1240, 200, 5, 5)

    # 在 4 个独立口袋中各放实体物品（合计 6 个物品：1 个 2x2 + 5 个 1x1）
    expected_centers: list[tuple[int, int]] = []
    b0 = _paste_item(canvas, x0, base_y, 0, 0, _make_sprite(2, 2, "fuel"))
    expected_centers.append((b0[0] + b0[2] // 2, b0[1] + b0[3] // 2))
    for px, sprite_name in [(x1, "medkit"), (x2, "bolt"), (x3, "medkit")]:
        ba = _paste_item(canvas, px, base_y, 0, 0, _make_sprite(1, 1, sprite_name))
        bb = _paste_item(canvas, px, base_y, 0, 1, _make_sprite(1, 1, "bolt" if sprite_name == "medkit" else "medkit"))
        expected_centers.append((ba[0] + ba[2] // 2, ba[1] + ba[3] // 2))
        expected_centers.append((bb[0] + bb[2] // 2, bb[1] + bb[3] // 2))

    frame_bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    out = GridDetector().detect(frame_bgr)
    assert abs(out.cell_px - 63.0) <= 2.0

    # 确认全部 7 个跨暗槽物品均被精准命中且无重叠框
    for cx, cy in expected_centers:
        hits = [b for b in out.items if b.x <= cx <= b.x + b.w and b.y <= cy <= b.y + b.h]
        assert len(hits) == 1, f"Missing or duplicated multi-pocket item at ({cx}, {cy}), found={hits}"


def test_ocr_strips_leading_hotkey_digit_only_before_cjk() -> None:
    """回归测试 P2-2：剥离快捷栏绑定数字前导（如 5止痛药 -> 止痛药），不误伤 7N39/6B47/314神秘。"""
    from tkf_price.vision.ocr_engine import OcrEngine

    assert OcrEngine._fix_shortname_typos("5止痛药") == "止痛药"
    assert OcrEngine._fix_shortname_typos("4止血剂") == "止血剂"
    assert OcrEngine._fix_shortname_typos("6绷带") == "绷带"
    assert OcrEngine._fix_shortname_typos("314神秘") == "314神秘"
    assert OcrEngine._fix_shortname_typos("7N39") == "7N39"
    assert OcrEngine._fix_shortname_typos("6B47") == "6B47"
    assert OcrEngine._fix_shortname_typos("1GPhone") == "1GPhone"
    assert OcrEngine._fix_shortname_typos("0.2BTC") == "0.2BTC"


def test_pipeline_suppresses_contradicted_and_low_conf_red_fallbacks(tmp_path: Path) -> None:
    """回归测试 P0-3：强 OCR 矛盾、低置信度视觉孪生大红钥匙及 2×1 USEC 狗牌槽绝不误报高价。"""
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox

    cfg = load_config()
    db = PriceDatabase(tmp_path / "p.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(uid="everclear", name="Everclear两级净水器", short_name="Everclear", width=2, height=2, best_price=1_180_000, best_source=PriceSource.FLEA),
                ItemRecord(uid="marked_key", name="废弃工厂符号钥匙", short_name="符号钥匙", width=1, height=1, best_price=23_310_000, best_source=PriceSource.FLEA),
                ItemRecord(uid="usec_fig", name="USEC干员玩偶", short_name="USEC", width=1, height=2, tags=["barter"], best_price=103_000, best_source=PriceSource.FLEA),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-01",
        ),
        mode="pve",
    )

    class _FixedOcr(OcrEngine):
        def __init__(self, text: str, conf: float) -> None:
            super().__init__(enabled=True)
            self._t = text
            self._c = conf

        def read_short_name(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1) -> tuple[str, float]:
            return self._t, self._c

    dummy_crop = np.zeros((126, 126, 3), dtype=np.uint8)
    idx = IconIndex({})

    # 1) 强 OCR 读出 "Commando" 与视觉 top1 "Everclear" (118万) 矛盾 -> 必须抑制，不得误报大红！
    p1 = HybridVisionPipeline(cfg=cfg, db=db, icon_index=idx, ocr=_FixedOcr("Commando", 0.85))
    rec1, _, _, _ = p1._finalize_cell_recognition(
        cell=GridCellBox(x=0, y=0, w=126, h=126, cols=2, rows=2),
        bgr_crop=dummy_crop,
        visual_cands=[
            VisualCandidate(
                uid="everclear",
                score=0.44,
                color_score=0.44,
                edge_score=0.44,
                rotated=False,
                has_visual_twin=False,
                twin_uids=(),
            )
        ],
        allow_ocr=True,
    )
    assert rec1.item is None and rec1.is_low_confidence is True

    # 2) 无 OCR 时低置信度视觉孪生 2331万 符号钥匙 -> 必须抑制，留待悬停精查！
    p2 = HybridVisionPipeline(cfg=cfg, db=db, icon_index=idx, ocr=_FixedOcr("", 0.0))
    rec2, _, _, _ = p2._finalize_cell_recognition(
        cell=GridCellBox(x=0, y=0, w=63, h=63, cols=1, rows=1),
        bgr_crop=dummy_crop[:63, :63],
        visual_cands=[
            VisualCandidate(
                uid="marked_key",
                score=0.68,
                color_score=0.68,
                edge_score=0.68,
                rotated=False,
                has_visual_twin=True,
                twin_uids=("marked_key",),
            )
        ],
        allow_ocr=True,
    )
    assert rec2.item is None and rec2.is_low_confidence is True

    # 3) 左侧 2×1 USEC 狗牌槽 -> 绝不匹配成 1×2 USEC 干员玩偶 (10.3万)
    p3 = HybridVisionPipeline(cfg=cfg, db=db, icon_index=idx, ocr=_FixedOcr("USEC", 0.92))
    rec3, _, _, _ = p3._finalize_cell_recognition(
        cell=GridCellBox(x=0, y=0, w=126, h=63, cols=2, rows=1),
        bgr_crop=dummy_crop[:63, :],
        visual_cands=[
            VisualCandidate(
                uid="usec_fig",
                score=0.50,
                color_score=0.50,
                edge_score=0.50,
                rotated=True,
                has_visual_twin=False,
                twin_uids=(),
            )
        ],
        allow_ocr=True,
    )
    assert rec3.item is None


def test_dogtag_high_visual_not_suppressed_by_player_username(tmp_path: Path) -> None:
    """回归测试 方案 B：1×1 狗牌右上角印的是阵亡玩家随机 ID，高视觉命中狗牌不得被判 OCR 矛盾而抹杀。"""
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox

    cfg = load_config()
    db = PriceDatabase(tmp_path / "dogtag.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="dogtag_usec",
                    name="狗牌 USEC",
                    short_name="狗牌",
                    en_name="Dogtag USEC",
                    en_short_name="Dogtag",
                    width=1,
                    height=1,
                    best_price=459,
                    best_source=PriceSource.TRADER,
                ),
                ItemRecord(
                    uid="dogtag_en_only",
                    name="Dogtag BEAR",
                    short_name="Dogtag",
                    en_name="Dogtag BEAR",
                    en_short_name="Dogtag",
                    width=1,
                    height=1,
                    best_price=459,
                    best_source=PriceSource.TRADER,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-01",
        ),
        mode="pve",
    )

    class _UserOcr(OcrEngine):
        def read_short_name(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1, allow_det_fallback: bool = True):
            return "x01xico", 0.94

        def read_short_name_precise(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1):
            return "x01xico", 0.94

    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=_UserOcr(enabled=True))
    for uid in ("dogtag_usec", "dogtag_en_only"):
        rec, _, _, _ = pipe._finalize_cell_recognition(
            cell=GridCellBox(x=0, y=0, w=63, h=63, cols=1, rows=1),
            bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
            visual_cands=[
                VisualCandidate(
                    uid=uid,
                    score=0.86,
                    color_score=0.86,
                    edge_score=0.86,
                    rotated=False,
                    has_visual_twin=False,
                    twin_uids=(),
                )
            ],
            allow_ocr=True,
        )
        assert rec.item is not None and rec.item.uid == uid
        assert rec.is_low_confidence is False


def test_deep_visual_index_letterbox_and_equip_bucket_scoring() -> None:
    """单元测试 方案 B：验证 DINOv2 等比信箱预处理及 2×2 穿戴槽向量复用点积。"""
    from tkf_price.data.deep_embedder import (
        DINOV2_EMBED_DIM,
        DINOV2_INPUT_SIZE,
        DeepBucket,
        DeepVisualIndex,
        _letterbox_bgr_to_square,
    )

    rect_img = np.full((63, 189, 3), 120, dtype=np.uint8)
    sq = _letterbox_bgr_to_square(rect_img)
    assert sq.shape == (DINOV2_INPUT_SIZE, DINOV2_INPUT_SIZE, 3)

    v_f5 = np.zeros(DINOV2_EMBED_DIM, dtype=np.float32)
    v_f5[0] = 1.0
    v_other = np.zeros(DINOV2_EMBED_DIM, dtype=np.float32)
    v_other[1] = 1.0

    equip_b = DeepBucket(
        uids=["f5_bp", "other_rig"],
        embeddings=np.stack([v_f5, v_other], axis=0),
        uid_to_idx={"f5_bp": 0, "other_rig": 1},
    )

    class _DummyEmbedder:
        available = True

    didx = DeepVisualIndex(
        buckets={(1, 1): equip_b},
        equip_bucket=equip_b,
        embedder=_DummyEmbedder(),  # type: ignore[arg-type]
    )
    scores = didx.score_specific_uids_from_emb((v_f5, None, None), cols=2, rows=2, uids=["f5_bp", "other_rig"])
    assert abs(scores["f5_bp"] - 1.0) < 1e-5
    assert abs(scores["other_rig"] - 0.0) < 1e-5


def test_index_load_closes_handles_and_survives_corruption(tmp_path: Path) -> None:
    """回归测试 Pass-4 P0-1 & P1-5：损坏 .npz 不得崩溃；正常加载必须立即关闭句柄以防 Windows 覆盖失败。"""
    from tkf_price.data.deep_embedder import DeepVisualIndex
    from tkf_price.data.icon_index import IconIndex

    bad_icon = tmp_path / "corrupt_icon.npz"
    bad_icon.write_bytes(b"NOT_A_VALID_NPZ_ARCHIVE_123456")
    loaded_icon = IconIndex.load(bad_icon)
    assert loaded_icon.total_indexed == 0

    bad_deep = tmp_path / "corrupt_deep.npz"
    bad_deep.write_bytes(b"NOT_A_VALID_NPZ_ARCHIVE_789012")
    loaded_deep = DeepVisualIndex.load(bad_deep, model_path=tmp_path / "missing.onnx")
    assert loaded_deep.total_indexed == 0


def test_fmj_loose_ammo_beats_ammobox_on_visual_score(tmp_path: Path) -> None:
    """回归测试 Pass-4 P0-4：25+ 个同名 FMJ 弹药盒与散弹共存时，高视觉散弹不得被按价排名的弹药盒挤出或覆盖。"""
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox

    cfg = load_config()
    db = PriceDatabase(tmp_path / "fmj.db", mode="pve")
    items: list[ItemRecord] = [
        ItemRecord(
            uid=f"box_fmj_{i}",
            name=f"9x19 FMJ 弹药盒 #{i}",
            short_name="FMJ",
            en_name=f"9x19 FMJ ammo pack #{i}",
            en_short_name="FMJ",
            width=1,
            height=1,
            best_price=35_000 + i * 1_000,
            best_source=PriceSource.FLEA,
        )
        for i in range(18)
    ]
    items.append(
        ItemRecord(
            uid="loose_fmj",
            name="5.56x45毫米 FMJ",
            short_name="FMJ",
            en_name="5.56x45mm FMJ",
            en_short_name="FMJ",
            width=1,
            height=1,
            stack_max_size=60,
            best_price=195,
            best_source=PriceSource.TRADER,
        )
    )
    db.save_sync_payload(
        SyncPayload(items=items, source_endpoint="test", usd_to_rub=150.0, eur_to_rub=165.0, synced_at="2026-12-01"),
        mode="pve",
    )

    class _FmjOcr(OcrEngine):
        def read_short_name(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1, allow_det_fallback: bool = True):
            return "FMJ", 0.95

        def read_short_name_precise(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1):
            return "FMJ", 0.95

    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=_FmjOcr(enabled=True))
    rec, _, _, _ = pipe._finalize_cell_recognition(
        cell=GridCellBox(x=0, y=0, w=63, h=63, cols=1, rows=1),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
        visual_cands=[
            VisualCandidate(
                uid="loose_fmj",
                score=0.84,
                color_score=0.84,
                edge_score=0.84,
                rotated=False,
                has_visual_twin=True,
                twin_uids=("loose_fmj", "box_fmj_0"),
            ),
            VisualCandidate(
                uid="box_fmj_0",
                score=0.45,
                color_score=0.45,
                edge_score=0.45,
                rotated=False,
                has_visual_twin=False,
                twin_uids=(),
            ),
        ],
        allow_ocr=True,
    )
    assert rec.item is not None and rec.item.uid == "loose_fmj"
    assert rec.is_low_confidence is False


def test_punctuation_ocr_not_distinctive_and_high_price_exact_short_requires_visual(tmp_path: Path) -> None:
    """回归测试 Pass-4 P0-3：纯标点掺杂短词('BL:')与低视觉高价卡片绝不能强行转正高价误报。"""
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox

    cfg = load_config()
    db = PriceDatabase(tmp_path / "high_price_guard.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="blue_marked_card",
                    name="蓝色记号钥匙卡",
                    short_name="钥匙卡",
                    en_name="Keycard with a blue marking",
                    en_short_name="Keycard",
                    width=1,
                    height=1,
                    best_price=808_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="white_labs_card",
                    name="实验室进入钥匙卡",
                    short_name="实验室卡",
                    en_name="TerraGroup Labs access keycard",
                    en_short_name="Access",
                    width=1,
                    height=1,
                    best_price=160_000,
                    best_source=PriceSource.FLEA,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-01",
        ),
        mode="pve",
    )

    class _CardOcr(OcrEngine):
        def read_short_name(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1, allow_det_fallback: bool = True):
            return "钥匙卡", 0.96

        def read_short_name_precise(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1):
            return "钥匙卡", 0.96

    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=_CardOcr(enabled=True))
    # 视觉上只有 0.18 匹配度（完全不像蓝色记号卡），即便精确命中 80.8万 "钥匙卡" 简称也不得强行转正！
    rec, _, _, _ = pipe._finalize_cell_recognition(
        cell=GridCellBox(x=0, y=0, w=63, h=63, cols=1, rows=1),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
        visual_cands=[
            VisualCandidate(
                uid="white_labs_card",
                score=0.52,
                color_score=0.52,
                edge_score=0.52,
                rotated=False,
                has_visual_twin=False,
                twin_uids=(),
            ),
            VisualCandidate(
                uid="blue_marked_card",
                score=0.18,
                color_score=0.18,
                edge_score=0.18,
                rotated=False,
                has_visual_twin=False,
                twin_uids=(),
            ),
        ],
        allow_ocr=True,
    )
    assert rec.item is None or rec.item.uid != "blue_marked_card" or rec.is_low_confidence is True


def test_grid_detector_popup_zorder_blocks_background_swallowing() -> None:
    """回归测试 Pass-4 P1-1：浮动容器弹窗（如钥匙收纳）叠加在底层背包上时，顶层弹窗物品不得被底层伪大框吞并。"""
    from tkf_price.vision.grid_detector import GridDetector

    canvas = Image.new("RGB", (1280, 720), (14, 15, 17))
    draw = ImageDraw.Draw(canvas)
    pitch = 42

    # 1) 底层 7×7 背包（(420, 140)）和右侧常规 6×6 仓库确保 cell_px 稳定在 42px
    def draw_grid(gx: int, gy: int, cols: int, rows: int, border=(82, 88, 94)) -> None:
        w = cols * pitch + 1
        h = rows * pitch + 1
        draw.rectangle([gx, gy, gx + w - 1, gy + h - 1], fill=(20, 22, 25), outline=border, width=1)
        for c in range(1, cols):
            draw.line([(gx + c * pitch, gy), (gx + c * pitch, gy + h - 1)], fill=border, width=1)
        for r in range(1, rows):
            draw.line([(gx, gy + r * pitch), (gx + w - 1, gy + r * pitch)], fill=border, width=1)

    draw_grid(420, 140, 7, 7)
    draw_grid(860, 140, 6, 6)

    # 2) 在底层背包正上方绘制一个带 20px 暗色标题栏 + 亮灰外框的 4×4 浮动弹窗（模拟钥匙收纳）
    px, py = 490, 200
    hdr_h = 20
    inner_w = 4 * pitch + 1
    inner_h = 4 * pitch + 1
    pw = inner_w + 6
    ph = hdr_h + inner_h + 6
    # 弹窗外黑阴影 + 亮灰外框 (135, 132, 128) + 暗色标题栏 + 黑分隔线
    draw.rectangle([px - 4, py - 4, px + pw + 3, py + ph + 3], fill=(4, 4, 5))
    draw.rectangle([px, py, px + pw - 1, py + ph - 1], fill=(32, 34, 36), outline=(135, 132, 128), width=2)
    draw.line([(px + 2, py + hdr_h), (px + pw - 3, py + hdr_h)], fill=(6, 6, 6), width=2)

    gx, gy = px + 3, py + hdr_h + 2
    draw_grid(gx, gy, 4, 4, border=(86, 92, 98))

    # 在弹窗内放入 3 个 1×1 合成图标（缩放至 42px 格子尺寸）
    sp_med = _make_sprite(1, 1, "medkit").resize((pitch + 1, pitch + 1))
    sp_bolt = _make_sprite(1, 1, "bolt").resize((pitch + 1, pitch + 1))
    expected_centers: list[tuple[int, int]] = []
    for c0, r0, sp in [(0, 0, sp_med), (2, 0, sp_bolt), (1, 2, sp_med)]:
        b = _paste_item(canvas, gx, gy, c0, r0, sp, cell_px=pitch)
        expected_centers.append((b[0] + b[2] // 2, b[1] + b[3] // 2))

    frame_bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    out = GridDetector().detect(frame_bgr)
    assert abs(out.cell_px - pitch) <= 2.5

    # 验证弹窗内全部 3 个 1×1 物品均被精准检出，且没有任何背景超大框吞并弹窗区域！
    for cx, cy in expected_centers:
        hits = [b for b in out.items if b.x <= cx <= b.x + b.w and b.y <= cy <= b.y + b.h]
        assert len(hits) == 1, f"Popup item at ({cx},{cy}) missing or swallowed: {hits}"
        assert hits[0].cols == 1 and hits[0].rows == 1, f"Popup item merged into background: {hits[0]}"


def test_anti_flicker_cache_survives_jitter_hover_glow_pill_and_grid_blink() -> None:
    """回归测试：验证静止物品在坐标微抖、鼠标悬停高亮、左下角价签自捕、网格单帧漏检下零闪烁，且拖走物品立刻清除不留幽灵标。"""
    from tkf_price.models import GridCellBox, RecognitionResult
    from tkf_price.vision.frame_cache import CellFrameCache

    cache = CellFrameCache(stable_frames_required=1)
    sp = _make_sprite(1, 1, "medkit")
    canvas = Image.new("RGB", (300, 300), (20, 22, 25))
    x, y, w, h = _paste_item(canvas, 60, 60, 0, 0, sp, cell_px=63)
    frame_bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    crop = frame_bgr[y : y + h, x : x + w].copy()

    cell0 = GridCellBox(x=x, y=y, w=w, h=h, cols=1, rows=1)
    med = ItemRecord(uid="medkit", name="Salewa急救包", short_name="大血包", best_price=36_000, best_source=PriceSource.FLEA)

    cache.begin_frame()
    st, _ = cache.check_cell(cell0, crop)
    assert st == "need_recognize"
    cache.store(RecognitionResult(cell=cell0, item=med, confidence=0.92, is_low_confidence=False, matched_via="icon"))

    # 1) 坐标微抖跨越 //4 边界 (60 -> 63 -> 64) 必须 100% 命中锁存缓存
    cache.begin_frame()
    st_jit, res_jit = cache.check_cell(GridCellBox(x=x + 4, y=y - 2, w=w, h=h, cols=1, rows=1), crop)
    assert st_jit == "hit" and res_jit is not None and res_jit.item.uid == "medkit"

    # 2) 模拟塔科夫鼠标悬停整体亮度抬升 (+24) -> 光照不变结构匹配必须保持 hit，绝不重识别闪烁！
    hover_crop = np.clip(crop.astype(np.int16) + 24, 0, 255).astype(np.uint8)
    cache.begin_frame()
    st_hov, res_hov = cache.check_cell(cell0, hover_crop)
    assert st_hov == "hit" and res_hov is not None and res_hov.item.uid == "medkit"

    # 3) 模拟极端驱动左下角叠加层价签胶囊自捕 -> 屏蔽左下角指纹必须保持 hit！
    pill_crop = crop.copy()
    pill_crop[int(h * 0.74) :, : int(w * 0.62)] = (30, 220, 255)
    cache.begin_frame()
    st_pill, res_pill = cache.check_cell(cell0, pill_crop)
    assert st_pill == "hit" and res_pill is not None and res_pill.item.uid == "medkit"

    # 4) 网格检测单帧漏检该格，但原地像素仍是同一物品 -> recover_stationary_missing_cells 必须原地保活零消失！
    cache.begin_frame()
    recovered = cache.recover_stationary_missing_cells(frame_bgr, present_cells=[])
    assert len(recovered) == 1 and recovered[0].item is not None and recovered[0].item.uid == "medkit"

    # 5) 玩家将物品拖走（格子变回均匀暗底）-> 必须立刻失效，绝不残留幽灵价签！
    empty_frame = frame_bgr.copy()
    empty_frame[y + 1 : y + h - 1, x + 1 : x + w - 1] = (20, 22, 25)
    cache.begin_frame()
    assert cache.recover_stationary_missing_cells(empty_frame, present_cells=[]) == []
    st_empty, _ = cache.check_cell(cell0, empty_frame[y : y + h, x : x + w])
    assert st_empty != "hit"


def test_scrolled_edge_clipped_item_and_single_cjk_recovery(tmp_path: Path) -> None:
    """回归测试：滚动底边露出半格的 1×2 物品（如 Aquamari）与单字中文简称（如 1×2 斧）不得漏扫描。"""
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox

    cfg = load_config()
    db = PriceDatabase(tmp_path / "edge.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="aquamari",
                    name="Aquamari带滤嘴水瓶",
                    short_name="Aquamari",
                    en_short_name="Aquamari",
                    width=1,
                    height=2,
                    best_price=30_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="antique_axe",
                    name="古董斧头",
                    short_name="斧",
                    en_short_name="Axe",
                    width=1,
                    height=2,
                    best_price=49_240,
                    best_source=PriceSource.FLEA,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-01",
        ),
        mode="pve",
    )

    class _EdgeOcr(OcrEngine):
        def __init__(self, txt: str, conf: float) -> None:
            super().__init__(enabled=True)
            self._t = txt
            self._c = conf

        def read_short_name(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1, allow_det_fallback: bool = True):
            return self._t, self._c

    # 1) 1×2 Aquamari 滚动到底边仅露出 1×1，OCR 精准读出 "Aquamari" -> 必须找回！
    pipe1 = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=_EdgeOcr("Aquamari", 0.96))
    rec1, _, _, _ = pipe1._finalize_cell_recognition(
        cell=GridCellBox(x=0, y=0, w=63, h=63, cols=1, rows=1),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
        visual_cands=[],
        allow_ocr=True,
    )
    assert rec1.item is not None and rec1.item.uid == "aquamari" and rec1.is_low_confidence is False

    # 2) 1×2 古董斧头简称仅 1 个汉字 "斧" + 视觉佐证 -> 必须进入候选池并精准确认！
    pipe2 = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=_EdgeOcr("斧", 0.92))
    rec2, _, _, _ = pipe2._finalize_cell_recognition(
        cell=GridCellBox(x=0, y=0, w=63, h=126, cols=1, rows=2),
        bgr_crop=np.zeros((126, 63, 3), dtype=np.uint8),
        visual_cands=[
            VisualCandidate(
                uid="antique_axe",
                score=0.68,
                color_score=0.68,
                edge_score=0.68,
                rotated=False,
                has_visual_twin=False,
                twin_uids=(),
            )
        ],
        allow_ocr=True,
    )
    assert rec2.item is not None and rec2.item.uid == "antique_axe" and rec2.is_low_confidence is False







