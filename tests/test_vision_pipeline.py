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
    assert parse_resolution_expected_cell("2K") == 84.0
    # 专注 1080p 与 2K：超界预设安全钳位至 [56, 96]，不报错崩溃
    assert parse_resolution_expected_cell("3840x2160") == 96.0
    assert parse_resolution_expected_cell("4K") is None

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

    canvas = Image.new("RGB", (1920, 1080), (14, 15, 17))
    draw = ImageDraw.Draw(canvas)
    pitch = 63

    # 1) 底层 7×7 背包（(630, 210)）和右侧常规 6×6 仓库确保 cell_px 稳定在 63px (1080p)
    def draw_grid(gx: int, gy: int, cols: int, rows: int, border=(82, 88, 94)) -> None:
        w = cols * pitch + 1
        h = rows * pitch + 1
        draw.rectangle([gx, gy, gx + w - 1, gy + h - 1], fill=(20, 22, 25), outline=border, width=1)
        for c in range(1, cols):
            draw.line([(gx + c * pitch, gy), (gx + c * pitch, gy + h - 1)], fill=border, width=1)
        for r in range(1, rows):
            draw.line([(gx, gy + r * pitch), (gx + w - 1, gy + r * pitch)], fill=border, width=1)

    draw_grid(630, 210, 7, 7)
    draw_grid(1260, 210, 6, 6)

    # 2) 在底层背包正上方绘制一个带 26px 暗色标题栏 + 亮灰外框的 4×4 浮动弹窗（模拟钥匙收纳）
    px, py = 735, 300
    hdr_h = 26
    inner_w = 4 * pitch + 1
    inner_h = 4 * pitch + 1
    pw = inner_w + 6
    ph = hdr_h + inner_h + 6
    # 弹窗外黑阴影 + 亮灰外框 (135, 132, 128) + 暗色标题栏 + 右上角纯白 '×' 关闭按钮 + 黑分隔线
    draw.rectangle([px - 4, py - 4, px + pw + 3, py + ph + 3], fill=(4, 4, 5))
    draw.rectangle([px, py, px + pw - 1, py + ph - 1], fill=(32, 34, 36), outline=(135, 132, 128), width=2)
    draw.line([(px + pw - 16, py + 7), (px + pw - 7, py + 16)], fill=(230, 230, 230), width=2)
    draw.line([(px + pw - 7, py + 7), (px + pw - 16, py + 16)], fill=(230, 230, 230), width=2)
    draw.line([(px + 2, py + hdr_h), (px + pw - 3, py + hdr_h)], fill=(6, 6, 6), width=2)

    gx, gy = px + 3, py + hdr_h + 2
    draw_grid(gx, gy, 4, 4, border=(86, 92, 98))

    # 在弹窗内放入 3 个 1×1 合成图标（63px 格子尺寸）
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


def test_p0_adversarial_precision_and_badge_guardrails(tmp_path: Path) -> None:
    """回归测试（来自 3-AI 对抗性审计 P0 清单）：
    1. 严禁价格偏置决胜（白卡 9.5万 视觉略优时绝不能被 93.4万 蓝记号卡反客为主）；
    2. 个人配给口/军粮 映射为 Iskra 而非 MRE；
    3. 快捷栏英文医疗/投掷物角标数字剥离（4Salewa/9Surv12/0NRG），绝不误伤 6B47/7N39；
    4. 全局检索支持形近字符混淆（M4AI -> M4A1）；
    5. 单字母 'T' 严禁命中弹药盒（防止 BT gs 120发盒 误标成 450₽ T弹药盒）；
    6. 精确简称并列（Fast MT）绝不输给模糊子串保底（Tac-Kek 仿制品）。
    """
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox

    # 3) 快捷栏英文/中文前缀剥离 + 防误伤
    assert OcrEngine._fix_shortname_typos("4Salewa") == "Salewa"
    assert OcrEngine._fix_shortname_typos("9Surv12") == "Surv12"
    assert OcrEngine._fix_shortname_typos("6IFAI") == "IFAK"
    assert OcrEngine._fix_shortname_typos("0NRG饮") == "NRG饮料"
    assert OcrEngine._fix_shortname_typos("5止痛药") == "止痛药"
    assert OcrEngine._fix_shortname_typos("是卡") == "显卡"
    assert OcrEngine._fix_shortname_typos("6B47") == "6B47"
    assert OcrEngine._fix_shortname_typos("7N39") == "7N39"

    cfg = load_config()
    db = PriceDatabase(tmp_path / "p0_reg.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="labs_card",
                    name="TerraGroup实验室访问钥匙卡",
                    short_name="钥匙卡",
                    en_short_name="Keycard",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=95_000,
                    best_source=PriceSource.TRADER,
                ),
                ItemRecord(
                    uid="blue_marked",
                    name="蓝色记号钥匙卡",
                    short_name="钥匙卡",
                    en_short_name="Keycard",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=934_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="iskra",
                    name="Iskra（“火花”）单兵口粮",
                    short_name="Iskra",
                    en_short_name="Iskra",
                    tags=["provisions"],
                    slots=2,
                    width=1,
                    height=2,
                    best_price=50_549,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="mre",
                    name="MRE个人即食口粮",
                    short_name="MRE",
                    en_short_name="MRE",
                    tags=["provisions"],
                    slots=2,
                    width=1,
                    height=2,
                    best_price=50_176,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="m4a1",
                    name="柯尔特 M4A1 5.56x45 突击步枪",
                    short_name="M4A1",
                    en_short_name="M4A1",
                    tags=["gun"],
                    slots=10,
                    width=5,
                    height=2,
                    best_price=90_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="t_box",
                    name="5.45x39mm T弹药包（120发装）",
                    short_name="T",
                    en_short_name="T",
                    tags=["ammoBox"],
                    slots=2,
                    width=1,
                    height=2,
                    best_price=450,
                    best_source=PriceSource.TRADER,
                ),
                ItemRecord(
                    uid="fast_mt_blk",
                    name="Ops-Core FAST MT 超级高切头盔（黑色）",
                    short_name="Fast MT",
                    en_short_name="Fast MT",
                    tags=["helmet"],
                    slots=4,
                    width=2,
                    height=2,
                    best_price=53_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="fast_mt_tan",
                    name="Ops-Core FAST MT 超级高切头盔（沙色）",
                    short_name="Fast MT",
                    en_short_name="Fast MT",
                    tags=["helmet"],
                    slots=4,
                    width=2,
                    height=2,
                    best_price=55_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="tackek",
                    name="Tac-Kek Fast MT 头盔（不防弹的仿制品）",
                    short_name="TK Fast MT",
                    en_short_name="TK Fast MT",
                    tags=["helmet"],
                    slots=4,
                    width=2,
                    height=2,
                    best_price=72_000,
                    best_source=PriceSource.FLEA,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-02",
        ),
        mode="pve",
    )

    # 4) 全局混淆匹配 M4AI -> M4A1
    m4_hits = db.match_short_name("M4AI", candidate_uids=None, limit=5, min_score=94.0)
    assert m4_hits and m4_hits[0][0].uid == "m4a1" and m4_hits[0][1] == 95.0

    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))

    # 1) 严禁价格偏置决胜：白卡视觉 0.72 vs 蓝记号 0.69，绝不能反选 93.4万 蓝记号！
    res_card = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 63, 63, 1, 1),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
        visual_cands=[
            VisualCandidate("labs_card", 0.72, 0.80, 0.70, False, True, ("labs_card", "blue_marked")),
            VisualCandidate("blue_marked", 0.69, 0.50, 0.68, False, True, ("labs_card", "blue_marked")),
        ],
        ocr_text="Keycard",
        ocr_conf=0.95,
    )
    assert res_card is not None and res_card.item is not None and res_card.item.uid == "labs_card"

    # 2) 个人配给口 -> Iskra（而非 MRE）
    res_iskra = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 63, 126, 1, 2),
        bgr_crop=np.zeros((126, 63, 3), dtype=np.uint8),
        visual_cands=[VisualCandidate("iskra", 0.75, 0.75, 0.75, False, False, ())],
        ocr_text="个人配给口",
        ocr_conf=0.92,
    )
    assert res_iskra is not None and res_iskra.item is not None and res_iskra.item.uid == "iskra"

    # 5) 单字母 'T' 严禁命中弹药盒
    res_tbox = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 63, 126, 1, 2),
        bgr_crop=np.zeros((126, 63, 3), dtype=np.uint8),
        visual_cands=[VisualCandidate("t_box", 0.70, 0.70, 0.70, False, False, ())],
        ocr_text="T",
        ocr_conf=0.90,
    )
    assert res_tbox is None

    # 6) 精确简称并列（Fast MT）胜过模糊子串保底（Tac-Kek）
    res_mt = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 126, 126, 2, 2),
        bgr_crop=np.zeros((126, 126, 3), dtype=np.uint8),
        visual_cands=[
            VisualCandidate("fast_mt_blk", 0.42, 0.60, 0.50, False, False, ()),
            VisualCandidate("fast_mt_tan", 0.35, 0.40, 0.45, False, False, ()),
            VisualCandidate("tackek", 0.38, 0.45, 0.42, False, False, ()),
        ],
        ocr_text="FastMT",
        ocr_conf=0.90,
    )
    assert res_mt is not None and res_mt.item is not None and res_mt.item.uid == "fast_mt_blk"


def test_wave2_adversarial_p0_and_speed_regressions(tmp_path: Path) -> None:
    """回归测试（来自第二轮 3-AI 对抗性审计 P0 清单）：
    1. 'NRG饮料' 绝不被 'NRG饮' 重复替换成 'NRG饮料料'；
    2. 带点缩写 'Flech.' 在限定候选集路径能命中 Flechette；
    3. 现金堆叠解析支持前置带出勾误识 '/'（如 '/ 185' -> 185），弹药 '30/30' 仍被拒绝；
    4. 1×1 狗牌高视觉 (>=0.72) 绝不被玩家名模糊匹配成实验室臂带；
    5. 41.3万 钥匙收纳器（唯一 4 字精确简称）不被 1027₽ 机械钥匙截胡；
    6. 高视觉 0.98 .300 CBJ 绝不被 'CB3' 模糊劫持成 Zenit B-3；
    7. 1×1 切角 'MBSS' 绝不被模糊劫持成 M855 弹药包。
    """
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox

    assert OcrEngine._fix_shortname_typos("NRG饮料") == "NRG饮料"
    assert OcrEngine._fix_shortname_typos("0NRG饮料") == "NRG饮料"
    assert OcrEngine._fix_shortname_typos("0NRG饮") == "NRG饮料"
    assert OcrEngine._fix_shortname_typos("Aityn") == "Altyn"
    assert OcrEngine._fix_shortname_typos("Salga") == "Saiga"

    assert OcrEngine._parse_stack_qty("/ 185", 50000) == 185
    assert OcrEngine._parse_stack_qty("0/ 185", 50000) == 185
    assert OcrEngine._parse_stack_qty("30/30", 60) is None

    cfg = load_config()
    db = PriceDatabase(tmp_path / "w2_reg.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="flechette",
                    name="12/70 箭形弹",
                    short_name="箭形弹",
                    en_short_name="Flechette",
                    tags=["ammo"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=150,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="keytool",
                    name="钥匙收纳器",
                    short_name="钥匙收纳",
                    en_short_name="Key tool",
                    tags=["container"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=412_501,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="machinery_key",
                    name="机械钥匙",
                    short_name="钥匙",
                    en_short_name="Machinery",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=1027,
                    best_source=PriceSource.TRADER,
                ),
                ItemRecord(
                    uid="bear_dogtag",
                    name="BEAR 狗牌",
                    short_name="BEAR",
                    en_short_name="BEAR",
                    tags=["dogtag"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=459,
                    best_source=PriceSource.TRADER,
                ),
                ItemRecord(
                    uid="labs_armband",
                    name="实验室雇员臂带",
                    short_name="Labs",
                    en_short_name="Labs",
                    tags=["wearable"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=19_034,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="cbj_ammo",
                    name=".300 Blackout CBJ",
                    short_name="CBJ",
                    en_short_name="CBJ",
                    tags=["ammo"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=346,
                    best_source=PriceSource.TRADER,
                ),
                ItemRecord(
                    uid="zenit_b3",
                    name="Zenit B-3 VSS/VAL 基座组合",
                    short_name="B-3组合",
                    en_short_name="B-3",
                    tags=["mod"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=8559,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="mbss_bag",
                    name="Flyye MBSS 背包",
                    short_name="MBSS",
                    en_short_name="MBSS",
                    tags=["backpack"],
                    slots=16,
                    width=4,
                    height=4,
                    best_price=28_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="m855_box",
                    name="5.56x45mm M855 弹药包（100发装）",
                    short_name="M855",
                    en_short_name="M855",
                    tags=["ammoBox"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=84_000,
                    best_source=PriceSource.FLEA,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-02",
        ),
        mode="pve",
    )

    dim_1x1 = [it.uid for it in db.candidates_by_dims(1, 1)]
    fl_hits = db.match_short_name("Flech.", candidate_uids=dim_1x1, limit=5, min_score=75.0)
    assert fl_hits and fl_hits[0][0].uid == "flechette"

    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))

    # 狗牌玩家名 Lacbs- 绝不劫持成 Labs 臂带
    res_dt = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 63, 63, 1, 1),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
        visual_cands=[
            VisualCandidate("bear_dogtag", 0.89, 0.98, 0.81, False, False, ()),
            VisualCandidate("labs_armband", 0.30, 0.50, 0.25, False, False, ()),
        ],
        ocr_text="Lacbs-",
        ocr_conf=0.83,
    )
    assert res_dt is None

    # 钥匙收纳器 (comb=0.326) 不得被 1027₽ 机械钥匙截胡
    res_kt = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 63, 63, 1, 1),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
        visual_cands=[
            VisualCandidate("machinery_key", 0.44, 0.86, 0.41, False, False, ()),
            VisualCandidate("keytool", 0.326, 0.92, 0.24, False, False, ()),
        ],
        ocr_text="钥匙收纳",
        ocr_conf=0.997,
    )
    assert res_kt is not None and res_kt.item is not None and res_kt.item.uid == "keytool"

    # 0.982 视觉 .300 CBJ 绝不被 'CB3' 劫持成 Zenit B-3
    res_cbj = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 63, 63, 1, 1),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
        visual_cands=[
            VisualCandidate("cbj_ammo", 0.982, 0.985, 0.976, False, False, ()),
            VisualCandidate("zenit_b3", 0.635, 0.938, 0.545, False, False, ()),
        ],
        ocr_text="CB3",
        ocr_conf=0.88,
    )
    assert res_cbj is None or (res_cbj.item is not None and res_cbj.item.uid == "cbj_ammo")

    # 1×1 切角 'MBSS' 绝不被模糊劫持成 M855 弹药包
    res_mbss = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 63, 63, 1, 1),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
        visual_cands=[VisualCandidate("m855_box", 0.45, 0.70, 0.40, False, False, ())],
        ocr_text="MBSS",
        ocr_conf=0.95,
    )
    assert res_mbss is None


def test_wave3_systems_and_p0_regressions(tmp_path: Path) -> None:
    """回归测试（来自第三轮 3-AI 对抗性审计 P0 清单）：
    1. PriceDatabase 动态 pool_uids 绝不发生缓存键碰撞，且 reload 切换模式后快照原子隔离；
    2. Windows 中文路径下 _get_icon_fg_stats 通过 np.fromfile+imdecode 正常加载图标；
    3. GridDetector 对塞满 5×2/4×3/3×3 大件的 10×10 真实仓库不得整盘漏检；
    4. 2×2 穿戴槽 SV-98 绝不落入 edge_valid 变成 2×1 脚架；
    5. 视觉确认的 1×1 M67 绝不被 3×3 手榴弹箱 (short_name='手榴弹') 误杀；
    6. Killa Maska (22.4万) 绝不被同名默认预设 (8万) 触发 force_low_conf 隐藏；
    7. 2 字符英文模糊 OCR 'BA' 绝不误标成 SBA3 臂箍。
    """
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox
    from tkf_price.vision.grid_detector import GridDetector

    cfg = load_config()
    db = PriceDatabase(tmp_path / "w3_reg.db", mode="pve")
    filler = [
        ItemRecord(
            uid=f"item_{i:02d}",
            name=f"杂物{i}",
            short_name=f"ITEM{i:02d}",
            en_short_name=f"ITEM{i:02d}",
            tags=["barter"],
            slots=1,
            width=1,
            height=1,
            best_price=5000 + i,
            best_source=PriceSource.FLEA,
        )
        for i in range(40)
    ]
    special = [
        ItemRecord(
            uid="m4a1_gun",
            name="柯尔特 M4A1 5.56x45 突击步枪",
            short_name="M4A1",
            en_short_name="M4A1",
            tags=["gun"],
            slots=10,
            width=5,
            height=2,
            best_price=90_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="sv98_gun",
            name="SV-98 7.62x54R 栓动狙击步枪",
            short_name="SV-98",
            en_short_name="SV-98",
            tags=["gun"],
            slots=10,
            width=5,
            height=2,
            best_price=49_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="sv98_bipod",
            name="SV-98 脚架",
            short_name="SV-98",
            en_short_name="SV-98",
            tags=["mod"],
            slots=2,
            width=2,
            height=1,
            best_price=5_388,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="grenade_case",
            name="手榴弹箱",
            short_name="手榴弹",
            en_short_name="GCase",
            tags=["container"],
            slots=9,
            width=3,
            height=3,
            best_price=320_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="m67_grenade",
            name="M67手榴弹",
            short_name="M67",
            en_short_name="M67",
            tags=["ammo"],
            slots=1,
            width=1,
            height=1,
            best_price=33_373,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="maska_killa",
            name="Maska-1SCh 防弹头盔（Killa 版）",
            short_name="Maska-1SCh KE",
            en_short_name="Maska-1SCh KE",
            tags=["helmet"],
            slots=4,
            width=2,
            height=2,
            best_price=224_439,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="maska_killa_def",
            name="Maska-1SCh 防弹头盔（Killa 版）",
            short_name="Maska-1SCh KE 默认",
            en_short_name="Maska-1SCh KE Default",
            tags=["helmet", "preset"],
            slots=4,
            width=2,
            height=2,
            best_price=79_793,
            best_source=PriceSource.TRADER,
        ),
        ItemRecord(
            uid="sba3_brace",
            name="SB Tactical SBA3 AR-15 臂箍",
            short_name="SBA3",
            en_short_name="SBA3",
            tags=["mod"],
            slots=2,
            width=2,
            height=1,
            best_price=15_553,
            best_source=PriceSource.FLEA,
        ),
    ]
    db.save_sync_payload(
        SyncPayload(
            items=filler + special,
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-02",
        ),
        mode="pve",
    )

    # 1) 动态 pool_uids 零缓存键碰撞
    list_a = ["item_00", "m4a1_gun"] + [f"item_{i:02d}" for i in range(2, 32)]
    list_b = ["item_00", "item_01"] + [f"item_{i:02d}" for i in range(2, 32)]
    assert len(list_a) == len(list_b) == 32
    hits_a = db.match_short_name("M4A1", candidate_uids=list_a, limit=5, min_score=80.0)
    hits_b = db.match_short_name("M4A1", candidate_uids=list_b, limit=5, min_score=80.0)
    assert hits_a and hits_a[0][0].uid == "m4a1_gun"
    assert all(it.uid != "m4a1_gun" for it, _ in hits_b)

    # 2) Windows 中文路径 _get_icon_fg_stats 加载验证
    cn_icons = tmp_path / "塔科夫中文目录" / "icons"
    cn_icons.mkdir(parents=True, exist_ok=True)
    icon_img = np.full((64, 64, 4), (40, 60, 210, 255), dtype=np.uint8)
    ok_enc, buf = cv2.imencode(".png", icon_img)
    assert ok_enc
    (cn_icons / "m67_grenade.png").write_bytes(buf.tobytes())
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))
    pipe._icons_dir = cn_icons
    fg_st = pipe._get_icon_fg_stats("m67_grenade", portrait=False)
    assert fg_st is not None and fg_st[1] > 140.0

    # 3) 塞满 5×2 / 4×3 / 3×3 大件的真实 10×10 仓库绝不整盘漏检
    pitch = 63
    canvas = Image.new("RGB", (1920, 1080), (14, 15, 17))
    draw = ImageDraw.Draw(canvas)
    gx, gy = 1100, 120
    gw, gh = 10 * pitch + 1, 10 * pitch + 1
    draw.rectangle([gx, gy, gx + gw - 1, gy + gh - 1], fill=(20, 22, 25), outline=(88, 92, 96), width=1)
    for c in range(1, 10):
        draw.line([(gx + c * pitch, gy), (gx + c * pitch, gy + gh - 1)], fill=(78, 82, 86), width=1)
    for r in range(1, 10):
        draw.line([(gx, gy + r * pitch), (gx + gw - 1, gy + r * pitch)], fill=(78, 82, 86), width=1)
    # 铺满多格大件，覆盖大量内部 1×1 格线
    large_rects = [
        (0, 0, 5, 2), (5, 0, 5, 2),
        (0, 2, 5, 2), (5, 2, 5, 2),
        (0, 4, 3, 3), (3, 4, 3, 3), (6, 4, 4, 3),
        (0, 7, 4, 3), (4, 7, 3, 3), (7, 7, 3, 3),
    ]
    for ci, ri, cs, rs in large_rects:
        x0, y0 = gx + ci * pitch, gy + ri * pitch
        x1, y1 = gx + (ci + cs) * pitch, gy + (ri + rs) * pitch
        draw.rectangle([x0, y0, x1, y1], fill=(34, 38, 42), outline=(92, 96, 100), width=1)
        draw.rectangle([x0 + 12, y0 + 14, x1 - 12, y1 - 14], fill=(95, 105, 88))
    gd_out = GridDetector().detect(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
    assert len(gd_out.regions) >= 1 and len(gd_out.items) >= 6

    # 4) 2×2 穿戴槽 SV-98 必须走 equip_hits 命中整枪，绝不掉入 edge_valid 变成 2×1 脚架
    res_sv98 = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(100, 300, 126, 126, 2, 2),
        bgr_crop=np.zeros((126, 126, 3), dtype=np.uint8),
        visual_cands=[],
        ocr_text="SV-98",
        ocr_conf=0.95,
    )
    assert res_sv98 is not None and res_sv98.item is not None and res_sv98.item.uid == "sv98_gun"

    # 5) 视觉确认的 1×1 M67 绝不被 3×3 手榴弹箱 (short_name='手榴弹') 误杀
    res_m67 = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(500, 500, 63, 63, 1, 1),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
        visual_cands=[VisualCandidate("m67_grenade", 0.68, 0.70, 0.66, False, False, ())],
        ocr_text="手榴弹",
        ocr_conf=0.94,
    )
    assert res_m67 is not None and res_m67.item is not None and res_m67.item.uid == "m67_grenade"

    # 6) Killa Maska (22.4万) 绝不被同名默认预设 (8万) 触发 force_low_conf 隐藏
    res_killa = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(267, 139, 126, 126, 2, 2),
        bgr_crop=np.zeros((126, 126, 3), dtype=np.uint8),
        visual_cands=[
            VisualCandidate("maska_killa", 0.62, 0.62, 0.60, False, False, ()),
            VisualCandidate("maska_killa_def", 0.61, 0.61, 0.59, False, False, ()),
        ],
        ocr_text="Maska-1SCh KE",
        ocr_conf=0.95,
    )
    assert res_killa is not None and res_killa.item is not None and not res_killa.is_low_confidence

    # 7) 2 字符英文模糊 OCR 'BA' 绝不误标成 SBA3 臂箍
    res_ba = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(1484, 768, 126, 63, 2, 1),
        bgr_crop=np.zeros((63, 126, 3), dtype=np.uint8),
        visual_cands=[VisualCandidate("sba3_brace", 0.38, 0.50, 0.30, False, False, ())],
        ocr_text="BA",
        ocr_conf=0.96,
    )
    assert res_ba is None


def test_wave4_micro_patch_regressions(tmp_path: Path) -> None:
    """回归测试（来自第四轮 3-AI 对抗性审计 P0/P1 清单）：
    1. 自定义改枪预设后缀（AK-12 AK-12Foregrips / SR-25 DG25 / M4A1 M4A101）可正常剥离命中整枪，
       同时官方高价预设 M4A1 S0PM0D II (31.7万, 95.0) 仍受保护绝不被削成裸枪；
    2. 3×1 / 1×3 单排轻错并格（黄卡 / 炼乳）正常触发 edge_valid 兜底，而 2×2 穿戴枪槽绝不误落入配件；
    3. auto 模式下 Stash -> Trader (全屏大切换) 立即触发顶栏负面 UI 拦截关闭，
       且 Stash -> 静态跳蚤 (_negative_streak > 0) 绝不会因像素静止永久卡死在打开态。
    """
    from tkf_price.data.icon_index import IconIndex
    from tkf_price.models import GridCellBox
    from tkf_price.vision.pipeline import FrameOutput

    cfg = load_config()
    db = PriceDatabase(tmp_path / "w4_reg.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="ak12_def",
                    name="卡拉什尼科夫 AK-12 5.45x39 突击步枪 默认",
                    short_name="AK-12",
                    en_short_name="AK-12",
                    tags=["gun", "preset"],
                    slots=10,
                    width=5,
                    height=2,
                    best_price=140_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="m4_bare",
                    name="柯尔特 M4A1 5.56x45 卡宾枪",
                    short_name="M4A1",
                    en_short_name="M4A1",
                    tags=["gun"],
                    slots=8,
                    width=4,
                    height=2,
                    best_price=42_811,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="m4_sopmod",
                    name="柯尔特 M4A1 5.56x45 卡宾枪 SOPMOD II",
                    short_name="M4A1 SOPMOD II",
                    en_short_name="M4A1 SOPMOD II",
                    tags=["gun", "preset"],
                    slots=10,
                    width=5,
                    height=2,
                    best_price=316_666,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="yellow_card",
                    name="实验室钥匙卡·黄",
                    short_name="黄卡",
                    en_short_name="Yellow",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=297_542,
                    best_source=PriceSource.FLEA,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-02",
        ),
        mode="pve",
    )

    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))

    # 1) 自定义改枪预设 AK-12 AK-12Foregrips 剥离成功；官方预设 M4A1 S0PM0D II 保持 31.7万
    res_ak12 = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 378, 126, 6, 2),
        bgr_crop=np.zeros((126, 378, 3), dtype=np.uint8),
        visual_cands=[],
        ocr_text="AK-12 AK-12Foregrips",
        ocr_conf=0.95,
    )
    assert res_ak12 is not None and res_ak12.item is not None and res_ak12.item.uid == "ak12_def"

    res_sopmod = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(0, 0, 441, 126, 7, 2),
        bgr_crop=np.zeros((126, 441, 3), dtype=np.uint8),
        visual_cands=[],
        ocr_text="M4A1 S0PM0D II",
        ocr_conf=0.95,
    )
    assert res_sopmod is not None and res_sopmod.item is not None and res_sopmod.item.uid == "m4_sopmod"

    # 2) 3×1 单排合并格 '黄卡' 走 edge_valid 正常命中黄卡（供 2.5 节紧缩为 1×1）
    res_yellow = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(801, 423, 192, 64, 3, 1),
        bgr_crop=np.zeros((64, 192, 3), dtype=np.uint8),
        visual_cands=[],
        ocr_text="黄卡",
        ocr_conf=0.95,
    )
    assert res_yellow is not None and res_yellow.item is not None and res_yellow.item.uid == "yellow_card"

    # 3) auto 模式 Stash -> Trader (全屏切屏) & Stash -> 静态负面页 (_negative_streak > 0 不卡死)
    class _FakeNegOcr:
        enabled = True
        neg_flag: str | None = None

        def detect_negative_ui_screen(self, _bgr: np.ndarray) -> str | None:
            return self.neg_flag

    fake_ocr = _FakeNegOcr()
    pipe_auto = HybridVisionPipeline(
        cfg=cfg, db=db, icon_index=IconIndex({}), ocr=fake_ocr, skip_state_gate=False  # type: ignore[arg-type]
    )
    # 模拟已处于 Stash 打开态
    stash_frame = np.full((720, 1280, 3), 25, dtype=np.uint8)
    pipe_auto.state_detector._active = True
    pipe_auto.state_detector._negative_streak = 0
    assert pipe_auto.state_detector.is_active
    pipe_auto._last_frame_thumb = cv2.resize(stash_frame, (160, 96), interpolation=cv2.INTER_AREA).astype(np.int16)
    pipe_auto._last_output = FrameOutput(inventory_open=True, cell_px=63.0, tags=[], results=[], elapsed_ms=1.0)

    # 3a) Stash -> 静态暗帧（状态检测器返回 False 连续 4 帧），即使第 2~5 帧像素完全静止，也必须关闭！
    dark_flea = np.full((720, 1280, 3), 180, dtype=np.uint8)
    closed_at = None
    for frame_idx in range(1, 7):
        out = pipe_auto.process_frame(dark_flea)
        if not out.inventory_open:
            closed_at = frame_idx
            break
    assert closed_at is not None and closed_at >= 2, (
        f"auto 模式切到静态负面界面时 _negative_streak 异常（closed_at={closed_at}）！"
    )

    # 3b) Stash -> Trader (大面积切换 + state_detector 仍 True + 顶栏命中商人): 必须单帧立即关闭！
    pipe_auto.state_detector._active = True
    pipe_auto.state_detector._negative_streak = 0
    assert pipe_auto.state_detector.is_active
    pipe_auto.state_detector.update = lambda _f: True  # type: ignore[method-assign]
    pipe_auto._last_frame_thumb = cv2.resize(stash_frame, (160, 96), interpolation=cv2.INTER_AREA).astype(np.int16)
    pipe_auto._last_output = FrameOutput(inventory_open=True, cell_px=63.0, tags=[], results=[], elapsed_ms=1.0)
    fake_ocr.neg_flag = "trader"
    trader_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    out_trader = pipe_auto.process_frame(trader_frame)
    assert not out_trader.inventory_open, "auto 模式 Stash -> Trader 未触发全屏切换负面 UI 拦截！"


def test_wave5_1080p_ga_fixes(tmp_path: Path) -> None:
    """回归测试（1080p+ GA 优化波次）：
    1. 明确仅支持 1080p+（MIN_CELL_PX==50，移除 720p 预设）；
    2. 'NRC饮料' -> 'NRG饮料' 纠偏生效；
    3. 弹窗遮挡露出的 1×5 细条（ocr='xpack'/'Scav背包'）绝不误命中 4×5 大背包；
    4. 滚动底边裁切 1×1 半格 (63×41px) 精确匹配 3 字母唯一简称 MRE，裁切 1×1 狗牌 (109×127px) 正常放行；
    5. 中性灰悬停高亮阶跃边 (35 -> 92) 触发 _measure_vertical_seam 的 has_tint_step=True。
    """
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox
    from tkf_price.vision.grid_detector import (
        MAX_CELL_PX,
        MIN_CELL_PX,
        RESOLUTION_PRESETS,
        GridDetector,
    )

    assert MIN_CELL_PX == 56 and MAX_CELL_PX == 96
    assert "720p" not in RESOLUTION_PRESETS and "1280x720" not in RESOLUTION_PRESETS and "4k" not in RESOLUTION_PRESETS
    assert "1080p" in RESOLUTION_PRESETS and "2k" in RESOLUTION_PRESETS and "1440p" in RESOLUTION_PRESETS
    assert OcrEngine._fix_shortname_typos("NRC饮料") == "NRG饮料"
    # 西里尔同形字母归一（9х19 M9A3 -> 9x19m9a3）
    from tkf_price.data.price_db import normalize_text
    assert normalize_text("9х19 M9A3") == "9x19m9a3"
    assert normalize_text("МP-155 Ultima") == "mp155ultima"

    cfg = load_config()
    db = PriceDatabase(tmp_path / "w5_ga.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="scav_bp",
                    name="Scav背包",
                    short_name="Scav背包",
                    en_name="Scav Backpack",
                    en_short_name="ScavBP",
                    tags=["backpack"],
                    slots=20,
                    width=4,
                    height=5,
                    best_price=28_592,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="mre_ration",
                    name="MRE野战口粮",
                    short_name="MRE",
                    en_name="MRE ration pack",
                    en_short_name="MRE",
                    tags=["provisions"],
                    slots=2,
                    width=1,
                    height=2,
                    best_price=35_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="usec_dogtag",
                    name="USEC 狗牌",
                    short_name="USEC",
                    en_short_name="USEC",
                    tags=["dogtag"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=459,
                    best_source=PriceSource.TRADER,
                ),
                ItemRecord(
                    uid="weapon_case",
                    name="武器箱",
                    short_name="武器箱",
                    en_short_name="Weapon case",
                    tags=["container"],
                    slots=10,
                    width=5,
                    height=2,
                    best_price=2_992_615,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="checkpoint_key",
                    name="军事基地检查站钥匙",
                    short_name="检查站",
                    en_short_name="Checkpoint",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=481_432,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="xray_key",
                    name="X光检查室钥匙",
                    short_name="X光",
                    en_short_name="X-ray",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=86_223,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="m4a1_upper",
                    name="柯尔特M4A1 5.56x45突击步枪上机匣",
                    short_name="M4A1",
                    en_short_name="M4A1",
                    tags=["mods"],
                    slots=2,
                    width=2,
                    height=1,
                    best_price=19_199,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="mk18_upper",
                    name="Sword Int. Mk-18 mod 1上机匣",
                    short_name="Mk-18上机匣",
                    en_short_name="Mk-18 upper",
                    tags=["mods"],
                    slots=2,
                    width=2,
                    height=1,
                    best_price=15_000,
                    best_source=PriceSource.FLEA,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-02",
        ),
        mode="pve",
    )
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))

    # 3) 1×5 遮挡细条绝不命中 4×5 Scav背包（无论是中文简称还是英文残串 'xpack'）
    for txt in ("Scav背包", "xpack"):
        res_sliver = pipe._fuse_visual_and_shortname(
            cell=GridCellBox(1168, 330, 64, 315, 1, 5),
            bgr_crop=np.zeros((315, 64, 3), dtype=np.uint8),
            visual_cands=[],
            ocr_text=txt,
            ocr_conf=0.95,
        )
        assert res_sliver is None or res_sliver.item is None or res_sliver.item.uid != "scav_bp"

    # 4a) 底部滚动裁切 63×41px 半格唯一 3 字母简称 MRE 正常命中
    res_mre = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(1391, 898, 63, 41, 1, 1),
        bgr_crop=np.zeros((41, 63, 3), dtype=np.uint8),
        visual_cands=[],
        ocr_text="MRE",
        ocr_conf=0.96,
    )
    assert res_mre is not None and res_mre.item is not None and res_mre.item.uid == "mre_ration"

    # 4b) 右侧裁切 109×127px 狗牌（视觉 0.62）正常放行
    res_dt = pipe._fallback_visual_decision(
        cell=GridCellBox(3346, 156, 109, 127, 1, 1),
        visual_cands=[VisualCandidate("usec_dogtag", 0.62, 0.65, 0.55, False, False, ())],
        ocr_text="AslanPow",
        ocr_conf=0.90,
    )
    assert not res_dt.is_low_confidence and res_dt.item is not None and res_dt.item.uid == "usec_dogtag"

    # 5) 中性灰悬停阶跃边 (35 -> 92) 必须触发 has_tint_step=True
    syn = np.full((80, 120, 3), 34, dtype=np.uint8)
    syn[:, 60:] = 92
    syn[:, 59] = 72
    g = cv2.cvtColor(syn, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rv_v = np.zeros_like(g)
    rv_v[:, 59] = 4.0
    _, _, _, has_step = GridDetector._measure_vertical_seam(rv_v, g, syn, 60, 10, 70, cell_px=63.0)
    assert has_step is True

    # 6) 底边水平裁切 5×1 武器箱必须正常保留（不因 1×5 竖条屏蔽规则被误杀！）
    res_wc = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(818, 843, 315, 63, 5, 1),
        bgr_crop=np.zeros((63, 315, 3), dtype=np.uint8),
        visual_cands=[],
        ocr_text="武器箱",
        ocr_conf=0.99,
    )
    assert res_wc is not None and res_wc.item is not None and res_wc.item.uid == "weapon_case"

    # 7) 右侧截断 1 汉字简称前缀 '检查' -> '检查站' (91.5) 严格优先于全名子串 'X光检查室钥匙'
    chk_hits = db.match_short_name("检查", candidate_uids=db.dim_candidate_uids(1, 1), limit=5, min_score=60.0)
    assert chk_hits and chk_hits[0][0].uid == "checkpoint_key"
    assert OcrEngine._fix_shortname_typos("M4A1上机屋") == "M4A1上机匣"
    # 8) 复合简称 'M4A1上机匣' 严格优先命中柯尔特 M4A1 上机匣而非 Mk-18 上机匣；现金 '7 75' 绝不误连成 775
    rec_hits = db.match_short_name("M4A1上机匣", candidate_uids=db.dim_candidate_uids(2, 1), limit=5, min_score=60.0)
    assert rec_hits and rec_hits[0][0].uid == "m4a1_upper" and rec_hits[0][1] >= 92.0
    assert OcrEngine._parse_stack_qty("7 75", 50_000) == 75
    assert OcrEngine._parse_stack_qty("1 149", 50_000) == 1149
    assert OcrEngine._parse_stack_qty("10 000", 500_000) == 10_000


def test_phase1_directml_fallback_and_half_area_guard(tmp_path: Path, monkeypatch) -> None:
    """Phase 1.1 系统级回归测试：
    1. Windows DirectML 失败注入时，OcrEngine 与 DeepVisualEmbedder 必须自动安全降级至 CPUExecutionProvider（零静默瘫痪）；
    2. PP-OCRv5 乘号 '×' 正确归一为 'x'（SVD 7.62×5 -> svd762x5）；
    3. 通用半面积跨桶保护：3×2 格子读出低视觉支持模糊词 '1Tac2' 时，绝不被面积仅一半的 3×1 Glock 17 Tac 2 劫持。
    """
    import onnxruntime as ort

    from tkf_price.data.deep_embedder import DeepVisualEmbedder
    from tkf_price.data.icon_index import IconIndex
    from tkf_price.data.price_db import normalize_text
    from tkf_price.data.pricing import build_overlay_tag
    from tkf_price.models import GridCellBox, RecognitionResult

    assert normalize_text("SVD 7.62×5") == "svd762x5"

    # 1a) OcrEngine 避开 RapidOCR 3.10.0 DictConfig DML 缺陷，始终安全走 CPUExecutionProvider 并主动探活 text_det/text_rec
    import rapidocr

    calls: list[dict] = []

    class _FakeRapidOCR:
        def __init__(self, params=None):
            p = dict(params or {})
            calls.append(p)
            self.use_dml = bool(p.get("EngineConfig.onnxruntime.use_dml", False))
            self.text_rec = None
            self.text_det = None
            assert p.get("Global.log_level") == "error"

        def __call__(self, img, use_det=True, use_cls=False, use_rec=True):
            self.text_rec = object()
            self.text_det = object()
            return type("Res", (), {"txts": (), "scores": (), "boxes": None})()

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(rapidocr, "RapidOCR", _FakeRapidOCR)
    ocr_dml = OcrEngine(enabled=True)
    ocr_dml.warm_up()
    assert ocr_dml._init_failed is False
    assert ocr_dml._is_v3_api is True
    assert ocr_dml._engine is not None and ocr_dml._engine.use_dml is False
    assert len(calls) == 1 and calls[0]["EngineConfig.onnxruntime.use_dml"] is False

    # 1b) DeepVisualEmbedder DirectML 探活 run() 失败注入 -> 必须设 enable_mem_pattern=False + ORT_SEQUENTIAL，失败后无缝回落 CPU
    fake_model = tmp_path / "dinov2_small.onnx"
    fake_model.write_bytes(b"fake")
    monkeypatch.setattr(DeepVisualEmbedder, "available", property(lambda self: True))
    ort_calls: list[tuple[object, object]] = []

    class _FakeSession:
        def __init__(self, fail_run: bool = False):
            self._fail_run = fail_run

        def get_inputs(self):
            return [type("Inp", (), {"name": "x"})()]

        def get_providers(self):
            return ["DmlExecutionProvider"] if self._fail_run else ["CPUExecutionProvider"]

        def run(self, out_names, feed):
            if self._fail_run:
                raise RuntimeError("Simulated DX12 INT8 op failure on first run()")
            return [np.zeros((1, 384), dtype=np.float32)]

    def _fake_infer_session(path, sess_options=None, providers=None):
        ort_calls.append((sess_options, providers))
        if providers and any("DmlExecutionProvider" in str(p) for p in providers):
            assert sess_options.enable_mem_pattern is False
            assert sess_options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
            return _FakeSession(fail_run=True)
        return _FakeSession(fail_run=False)

    monkeypatch.setattr(ort, "InferenceSession", _fake_infer_session)
    emb = DeepVisualEmbedder(model_path=fake_model)
    assert emb.warm_up() is True
    assert emb._init_failed is False and emb._session is not None
    assert len(ort_calls) == 2 and ort_calls[1][1] == ["CPUExecutionProvider"]

    # 1c) "Gunsight" 头盔预设绝不因 'gun' 子串被误判为枪械保底估价 (>价格)
    helmet_preset = ItemRecord(
        uid="gunsight_helmet",
        name="Fast MT Gunsight Preset",
        short_name="Gunsight",
        tags=["preset", "helmet"],
        slots=4,
        width=2,
        height=2,
        best_price=180_000,
        best_source=PriceSource.FLEA,
    )
    tag_h = build_overlay_tag(
        RecognitionResult(
            cell=GridCellBox(x=0, y=0, w=126, h=126, cols=2, rows=2),
            item=helmet_preset,
            confidence=0.95,
            is_low_confidence=False,
            matched_via="icon+ocr",
        ),
        load_config().display,
    )
    assert tag_h is not None and tag_h.is_weapon_base_estimate is False and not tag_h.price_text.startswith(">")

    # 2) 通用半面积跨桶保护：3×2 格子 + ocr='1Tac2'（无视觉支持）严禁命中 3×1 Glock 17 Tac 2
    cfg = load_config()
    db = PriceDatabase(tmp_path / "half_area.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="glock_tac2",
                    name="Glock 17 9x19 手枪 Tac 2",
                    short_name="GLOCK17 Tac 2",
                    en_name="Glock 17 9x19 pistol Tac 2",
                    en_short_name="GLOCK17 Tac 2",
                    tags=["preset"],
                    slots=3,
                    width=3,
                    height=1,
                    best_price=55_555,
                    best_source=PriceSource.FLEA,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=120.0,
            eur_to_rub=130.0,
            synced_at=1_700_000_000.0,
        )
    )
    pipe = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=IconIndex({}),
        ocr=OcrEngine(enabled=False),
        skip_state_gate=True,
    )
    res_block = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(96, 138, 189, 125, 3, 2),
        bgr_crop=np.zeros((125, 189, 3), dtype=np.uint8),
        visual_cands=[],
        ocr_text="1Tac2",
        ocr_conf=0.91,
    )
    assert res_block is None, f"3×2 格不应被半面积 3×1 手枪劫持: {res_block}"


def test_phase1_single_cjk_keycard_and_armband_slot_guards(tmp_path: Path, monkeypatch) -> None:
    """Phase 1.3 通用系统级回归测试：
    1. 单字截断 OCR（如白卡 '钥匙卡' 被切剩 '卡'）严禁通过 fuzz.ratio 模糊匹配 2 字高价彩色黑/红/绿/黄卡；
    2. 装备栏 2×1『臂带』槽位读出 'Rivals' / 'UNTAR' 时，通过格顶标题栏物理互斥约束锁定对应 1×1 臂带，绝不退化成眼镜/半面巾/圆帽/头盔。
    """
    from tkf_price.data.icon_index import IconIndex
    from tkf_price.models import GridCellBox

    cfg = load_config()
    db = PriceDatabase(tmp_path / "p0_guards.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="green_card",
                    name="实验室钥匙卡·绿",
                    short_name="绿卡",
                    en_name="TerraGroup Labs keycard (Green)",
                    en_short_name="Green",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=930_049,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="yellow_card",
                    name="实验室钥匙卡·黄",
                    short_name="黄卡",
                    en_name="TerraGroup Labs keycard (Yellow)",
                    en_short_name="Yellow",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=297_542,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="rivals_armband",
                    name="Rivals 2020 臂带",
                    short_name="Rivals",
                    en_name="Armband (Rivals 2020)",
                    en_short_name="Rivals",
                    tags=["wearable"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=351_403,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="rivals_glasses",
                    name="Twitch Rivals 2020 眼镜",
                    short_name="Rivals",
                    en_name="Twitch Rivals 2020 glasses",
                    en_short_name="Rivals",
                    tags=["glasses", "wearable"],
                    slots=2,
                    width=2,
                    height=1,
                    best_price=12_800,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="rivals_beanie",
                    name="Rivals 2020 圆帽",
                    short_name="Rivals",
                    en_name="Rivals 2020 beanie",
                    en_short_name="Rivals",
                    tags=["wearable"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=628,
                    best_source=PriceSource.FLEA,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=120.0,
            eur_to_rub=130.0,
            synced_at=1_700_000_000.0,
        )
    )

    # 1) 单字 '卡' 绝不能模糊命中 '绿卡'/'黄卡'
    assert db.match_short_name("卡", candidate_uids=["green_card", "yellow_card"], min_score=60.0) == []

    # 2) 装备栏 2×1『臂带』槽位读出 'Rivals' -> 锁定 Rivals 2020 臂带 (35.1万)，绝不命中 2×1 眼镜 (1.3万) 或 1×1 圆帽 (628)
    ocr_mock = OcrEngine(enabled=False)
    monkeypatch.setattr(ocr_mock, "read_slot_header", lambda frame, x, y, w, cpx: "臂带>")
    pipe = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=IconIndex({}),
        ocr=ocr_mock,
        skip_state_gate=True,
    )
    pipe._active_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    pipe._active_cell_px = 63.0
    pipe._active_slot_hdr_cache = {}
    res_arm = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(80, 334, 128, 66, 2, 1),
        bgr_crop=np.zeros((66, 128, 3), dtype=np.uint8),
        visual_cands=[],
        ocr_text="Rivals",
        ocr_conf=0.92,
    )
    assert res_arm is not None and res_arm.item is not None
    assert res_arm.item.uid == "rivals_armband"
    assert not res_arm.is_low_confidence


def test_phase2_yolo_directml_fallback_and_hybrid_fusion(tmp_path: Path, monkeypatch) -> None:
    """Phase 2 回归测试：
    1. YoloGridDetector 在 Windows DirectML 首次 run() 抛错时必须设 enable_mem_pattern=False + ORT_SEQUENTIAL 并无缝降级 CPU；
    2. GridDetector.fuse_with_yolo 正确完成：经典合并框反拆 (MERGE)、切片修复 (SLICE)、漏检补框 (NO_BOX)、空格与检视窗内部屏蔽。
    """
    import onnxruntime as ort

    from tkf_price.models import GridCellBox
    from tkf_price.vision.grid_detector import GridDetectionOutput, GridDetector
    from tkf_price.vision.yolo_detector import (
        CLS_INSPECT_WINDOW,
        CLS_ITEM_BOX,
        YoloBox,
        YoloDetectionResult,
        YoloGridDetector,
    )

    # 1) YoloGridDetector DirectML 探活 run() 失败注入 -> 无缝降级 CPUExecutionProvider
    fake_onnx = tmp_path / "yolo11n_tarkov_grid.onnx"
    fake_onnx.write_bytes(b"x" * 1_100_000)
    ort_calls: list[tuple[object, object]] = []

    class _FakeYoloSess:
        def __init__(self, fail_run: bool = False):
            self._fail_run = fail_run

        def get_inputs(self):
            return [type("Inp", (), {"name": "images"})()]

        def get_providers(self):
            return ["DmlExecutionProvider"] if self._fail_run else ["CPUExecutionProvider"]

        def run(self, out_names, feed):
            if self._fail_run:
                raise RuntimeError("Simulated DirectML DX12 YOLO11n probe error")
            return [np.zeros((1, 7, 10), dtype=np.float32)]

    def _fake_sess(path, sess_options=None, providers=None):
        ort_calls.append((sess_options, providers))
        if providers and any("DmlExecutionProvider" in str(p) for p in providers):
            assert sess_options.enable_mem_pattern is False
            assert sess_options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
            return _FakeYoloSess(fail_run=True)
        return _FakeYoloSess(fail_run=False)

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", _fake_sess)
    yd = YoloGridDetector(fake_onnx)
    assert yd.warm_up() is True
    assert yd.init_failed is False
    assert len(ort_calls) == 2 and ort_calls[1][1] == ["CPUExecutionProvider"]

    # 2) Hybrid Fusion 几何与空槽/检视窗门控测试
    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    rng = np.random.default_rng(7)

    def _paint_item(x: int, y: int, w: int, h: int) -> None:
        frame[y + 4 : y + h - 4, x + 4 : x + w - 4] = rng.integers(60, 220, size=(h - 8, w - 8, 3), dtype=np.uint8)
        frame[y + 3 : y + 12, x + w - 26 : x + w - 3] = (230, 230, 230)

    # MERGE: 经典误并 2×1 (100,200,126,63)，YOLO 精确拆为两个 1×1
    _paint_item(100, 200, 63, 63)
    _paint_item(163, 200, 63, 63)
    # SLICE: 经典误切两个 1×1 (400,200) & (463,200)，YOLO 完整识别为 2×1
    _paint_item(400, 200, 126, 63)
    # NO_BOX: 经典完全漏检 (700,200,126,126 2×2)，YOLO 补回
    _paint_item(700, 200, 126, 126)
    # EMPTY: (1000,200,63,63) 保持暗底空格，YOLO 误报必须被空槽门控剔除
    # INSPECT: (1100,150,420,420) 检视窗内部的 (1150,460,63,63) 必须被屏蔽
    _paint_item(1150, 460, 63, 63)

    classical = GridDetectionOutput(
        cell_px=63.0,
        regions=[],
        items=[
            GridCellBox(100, 200, 126, 63, 2, 1),  # MERGE
            GridCellBox(400, 200, 63, 63, 1, 1),   # SLICE A
            GridCellBox(463, 200, 63, 63, 1, 1),   # SLICE B
        ],
    )
    yolo_out = YoloDetectionResult(
        items=[
            YoloBox(100, 200, 63, 63, 0.88, CLS_ITEM_BOX),
            YoloBox(163, 200, 63, 63, 0.87, CLS_ITEM_BOX),
            YoloBox(400, 200, 126, 63, 0.86, CLS_ITEM_BOX),
            YoloBox(700, 200, 126, 126, 0.85, CLS_ITEM_BOX),
            YoloBox(1000, 200, 63, 63, 0.90, CLS_ITEM_BOX),   # empty -> rejected
            YoloBox(1150, 460, 63, 63, 0.90, CLS_ITEM_BOX),   # inside inspect -> rejected
        ],
        inspects=[YoloBox(1100, 150, 420, 420, 0.82, CLS_INSPECT_WINDOW)],
    )
    gd = GridDetector()
    fused = gd.fuse_with_yolo(frame, classical, yolo_out)
    coords = sorted((b.x, b.y, b.cols, b.rows) for b in fused.items)
    assert coords == [
        (100, 200, 1, 1),
        (163, 200, 1, 1),
        (400, 200, 2, 1),
        (700, 200, 2, 2),
    ], f"Hybrid fusion mismatch: {coords}"


def test_phase2_1_inspect_straddle_and_ambiguous_twin_guards(tmp_path: Path) -> None:
    """Phase 2.1 精修护栏回归测试：
    1) 检视窗边界跨骑 >= 15% 面积重叠的格子（即使中心点在窗外或 yolo_out.items 为空）必须剔除；
    2) 同规范简称 + 视觉/色度完全不可区分 + >=3.0× 高价差 (>=2.5万) 双胞胎无论高低价谁排第一均须抑制为 ambiguous_twin；
    3) 含数字房间号钥匙低置信 OCR (<0.68) 严禁直接放行。
    """
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox
    from tkf_price.vision.grid_detector import GridDetectionOutput, GridDetector
    from tkf_price.vision.yolo_detector import (
        CLS_INSPECT_WINDOW,
        CLS_ITEM_BOX,
        YoloBox,
        YoloDetectionResult,
    )

    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    rng = np.random.default_rng(11)
    # 检视窗 (500, 200, 600×500) 右边界 x2=1100；
    # 跨骑框 (1075, 300, 60×60) 左侧 25px (41.7%) 落入检视窗，中心点 cx=1105 在窗外 -> 必须被剔除！
    # 紧邻不重叠框 (1105, 300, 63×63) 重叠 0% -> 必须保留！
    for x, y, w, h in ((1075, 300, 60, 60), (1105, 300, 63, 63)):
        frame[y + 4 : y + h - 4, x + 4 : x + w - 4] = rng.integers(
            70, 220, size=(h - 8, w - 8, 3), dtype=np.uint8
        )
    gd = GridDetector()
    inspect_box = YoloBox(500, 200, 600, 500, 0.90, CLS_INSPECT_WINDOW)

    # A) YOLO 提议跨骑框 + 正常框
    fused_a = gd.fuse_with_yolo(
        frame,
        GridDetectionOutput(cell_px=63.0, regions=[], items=[]),
        YoloDetectionResult(
            items=[
                YoloBox(1075, 300, 60, 60, 0.85, CLS_ITEM_BOX),
                YoloBox(1105, 300, 63, 63, 0.85, CLS_ITEM_BOX),
            ],
            inspects=[inspect_box],
        ),
    )
    assert [(b.x, b.y) for b in fused_a.items] == [(1105, 300)]

    # B) 即使 yolo_out.items 为空，仍须剔除跨骑检视窗的经典框
    fused_b = gd.fuse_with_yolo(
        frame,
        GridDetectionOutput(
            cell_px=63.0,
            regions=[],
            items=[
                GridCellBox(1075, 300, 60, 60, 1, 1),
                GridCellBox(1105, 300, 63, 63, 1, 1),
            ],
        ),
        YoloDetectionResult(items=[], inspects=[inspect_box]),
    )
    assert [(b.x, b.y) for b in fused_b.items] == [(1105, 300)]

    # C) 同简称 + 视觉不可区分双胞胎（如 6 把 '保险箱' 钥匙 7,000 vs 51,111）对称硬拦截
    cfg = load_config()
    db = PriceDatabase(tmp_path / "p21_twin.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="safe_shop",
                    name="商店保险箱钥匙",
                    short_name="保险箱",
                    en_short_name="Safe",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=7_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="safe_cottage",
                    name="别墅保险箱钥匙",
                    short_name="保险箱",
                    en_short_name="Safe",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=51_111,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="san_308",
                    name="疗养院东楼 308 房间钥匙",
                    short_name="东308",
                    en_short_name="E308",
                    tags=["keys"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=94_000,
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
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))
    cell = GridCellBox(x=0, y=0, w=63, h=63, cols=1, rows=1)
    crop = np.zeros((63, 63, 3), dtype=np.uint8)

    # 无论低价在前还是高价在前，只要视觉分不可区分均须返回 ambiguous_twin
    for v_shop, v_cot in ((0.72, 0.72), (0.725, 0.72), (0.72, 0.725)):
        res = pipe._fuse_visual_and_shortname(
            cell=cell,
            bgr_crop=crop,
            visual_cands=[
                VisualCandidate("safe_shop", v_shop, v_shop, v_shop, False, True, ("safe_cottage",)),
                VisualCandidate("safe_cottage", v_cot, v_cot, v_cot, False, True, ("safe_shop",)),
            ],
            ocr_text="保险箱",
            ocr_conf=0.92,
        )
        assert res is not None and res.item is None and res.is_low_confidence is True
        assert res.matched_via == "ambiguous_twin"

    # 即使高价双胞胎因 top_k=10 被截断出 visual_cands，只要 det_vis_map 证实视觉同分且模糊 OCR 命中同简称家族，仍须拦截！
    class _TwinDetIconIndex(IconIndex):
        def score_specific_uids_detailed(self, bgr_crop, cols, rows, uids, any_bucket=False):
            return {u: (0.72, 0.72, 0.72) for u in uids if u in ("safe_shop", "safe_cottage")}

    pipe_trunc = HybridVisionPipeline(
        cfg=cfg, db=db, icon_index=_TwinDetIconIndex({}), ocr=OcrEngine(enabled=False)
    )
    res_trunc = pipe_trunc._fuse_visual_and_shortname(
        cell=cell,
        bgr_crop=crop,
        visual_cands=[
            VisualCandidate("safe_shop", 0.72, 0.72, 0.72, False, True, ("safe_cottage",)),
        ],
        ocr_text="保险航",
        ocr_conf=0.80,
    )
    assert res_trunc is not None and res_trunc.item is None and res_trunc.is_low_confidence is True
    assert res_trunc.matched_via == "ambiguous_twin"

    # 若视觉显著区分 (>0.05)，则合法放行
    res_dist = pipe._fuse_visual_and_shortname(
        cell=cell,
        bgr_crop=crop,
        visual_cands=[
            VisualCandidate("safe_cottage", 0.85, 0.85, 0.85, False, False, ()),
            VisualCandidate("safe_shop", 0.60, 0.60, 0.60, False, False, ()),
        ],
        ocr_text="保险箱",
        ocr_conf=0.92,
    )
    assert res_dist is not None and res_dist.item is not None and res_dist.item.uid == "safe_cottage"

    # D) 数字房间号钥匙低置信 OCR (0.62 < 0.68) 严禁高分直通
    res_key_low = pipe._fuse_visual_and_shortname(
        cell=cell,
        bgr_crop=crop,
        visual_cands=[
            VisualCandidate("san_308", 0.55, 0.55, 0.55, False, True, ()),
        ],
        ocr_text="东308",
        ocr_conf=0.62,
    )
    assert res_key_low is None or res_key_low.is_low_confidence is True


def test_phase3_weapon_inspector_pricing_caliber_mag_and_rendering(tmp_path: Path) -> None:
    """Phase 3 武器检视窗完整改配估价与单品检视精查回归测试：
    1) matched_via=='inspect_weapon' 展示精确改配总价（无 '>' 前缀）并按改配总价重新划分 RPG 价值档位；
    2) 维修弹窗 ('修复: ...') 与超短乱码标题 ('fb') 必须拦截，空槽占位标签 ('基座'/'战术配件'/'???') 必须剔除；
    3) 口径一致性 (.366TKM vs 7.62x39)、尺寸数字一致性 (5" vs 6")、弹匣容量读取 (/20 vs /25) 与膛内单发弹跳过均须精准生效；
    4) 渲染器 annotator 渲染双行整枪改配汇总卡片零异常。
    """
    from tkf_price.data.pricing import build_overlay_tag
    from tkf_price.models import GridCellBox, RecognitionResult, ValueTier
    from tkf_price.overlay.annotator import render_tags_on_bgr
    from tkf_price.vision.weapon_inspector import WeaponInspector

    cfg = load_config()
    db = PriceDatabase(tmp_path / "p3_winsp.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="vec45_gun",
                    name="TDI KRISS Vector Gen.2 .45 ACP 冲锋枪",
                    short_name="Vector .45",
                    en_name="TDI KRISS Vector Gen.2 .45 ACP submachine gun",
                    en_short_name="Vector .45",
                    tags=["gun", "wearable"],
                    slots=4,
                    width=2,
                    height=2,
                    flea_price=61_671,
                    trader_price_rub=14_242,
                    base_price=31_650,
                    best_price=61_671,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="vec45_5in",
                    name="5 英寸 KRISS Vector 枪管 .45 ACP",
                    short_name='Vector .45 5"',
                    en_name="KRISS Vector .45 ACP 5 inch barrel",
                    en_short_name='Vector .45 5"',
                    tags=["mods"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=11_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="vec45_6in",
                    name="6 英寸 KRISS Vector 枪管 .45 ACP",
                    short_name='Vector .45 6"',
                    en_name="KRISS Vector .45 ACP 6 inch barrel",
                    en_short_name='Vector .45 6"',
                    tags=["mods"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=59_871,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="l7awm_20",
                    name="Lancer L7AWM 7.62x51 AR-10 20发弹匣",
                    short_name="L7AWM",
                    en_name="AR-10 7.62x51 Lancer L7AWM 20-round magazine",
                    en_short_name="L7AWM",
                    tags=["mods"],
                    slots=2,
                    width=1,
                    height=2,
                    best_price=7_080,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="l7awm_25",
                    name="Lancer L7AWM 7.62x51 AR-10 25发弹匣",
                    short_name="L7AWM",
                    en_name="AR-10 7.62x51 Lancer L7AWM 25-round magazine",
                    en_short_name="L7AWM",
                    tags=["mods"],
                    slots=2,
                    width=1,
                    height=2,
                    best_price=41_479,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="r43_366",
                    name="Rotor 43 .366TKM 消音器",
                    short_name="Rotor43 .366TKM",
                    en_short_name="R43 .366TKM",
                    tags=["mods", "suppressor"],
                    slots=2,
                    width=2,
                    height=1,
                    best_price=17_560,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="r43_762",
                    name="Rotor 43 7.62x39 消音器",
                    short_name="Rotor43 7.62x39",
                    en_short_name="R43 7.62x39",
                    tags=["mods", "suppressor"],
                    slots=2,
                    width=2,
                    height=1,
                    best_price=117_639,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="fmj_round",
                    name="6.8x51mm SIG FMJ",
                    short_name="FMJ",
                    en_short_name="FMJ",
                    tags=["ammo"],
                    slots=1,
                    width=1,
                    height=1,
                    stack_max_size=60,
                    best_price=1_200,
                    best_source=PriceSource.TRADER,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-02",
        ),
        mode="pve",
    )

    class _FakeMagOcr(OcrEngine):
        def __init__(self) -> None:
            super().__init__(enabled=True)

        def read_mag_capacity(self, bgr_crop: np.ndarray) -> int:
            return 20

    wi = WeaponInspector(db=db, ocr=_FakeMagOcr(), deep_index=None)
    # 1) 标题匹配与拦截：中文/英文/前缀/后缀有效；短乱码 'fb' 必须拦截
    it_vec, sc_vec = wi._match_inspect_title("TDI KRISS Vector Gen.2 .45 ACP submachinegun vt1", prefer_weapon=True)
    assert it_vec is not None and it_vec.uid == "vec45_gun" and sc_vec >= 80.0
    it_bad, sc_bad = wi._match_inspect_title("fb", prefer_weapon=False)
    assert it_bad is None and sc_bad == 0.0

    # 2) 空槽占位标签过滤
    bright_slot = np.full((64, 64, 3), 90, dtype=np.uint8)
    for empty_lbl in ("基座", "战术配件", "枪膛", "瞄准镜", "???", "Mount"):
        assert wi._is_candidate_populated_slot(empty_lbl, bright_slot) is False
    assert wi._is_candidate_populated_slot("SLX68", bright_slot) is True

    # 3) 尺寸数字一致性 (5" vs 6")、口径一致性 (.366TKM vs 7.62x39)、弹匣容量 (/20 vs /25) 与单发弹跳过
    mod_uids = db.mod_candidate_uids()
    mod_items = [it for u in mod_uids if (it := db.get(u)) is not None]
    m_barrel = wi._match_single_mod_slot(
        0, 0, 64, 64, bright_slot, 'Vector5"', 0.95, None, mod_uids, mod_items, {".45"}, {"vector"}
    )
    assert m_barrel is not None and m_barrel.item.uid == "vec45_5in" and m_barrel.price == 11_000

    m_sup = wi._match_single_mod_slot(
        0, 0, 64, 64, bright_slot, "Rotor43.3", 0.95, None, mod_uids, mod_items, {".366"}, {"vpo"}
    )
    assert m_sup is not None and m_sup.item.uid == "r43_366" and m_sup.price == 17_560

    m_mag = wi._match_single_mod_slot(
        0, 0, 64, 64, bright_slot, "LFAWM", 0.96, None, mod_uids, mod_items, {"6.8x51"}, {"spear"}
    )
    assert m_mag is not None and m_mag.item.uid == "l7awm_20" and m_mag.price == 7_080

    m_ammo = wi._match_single_mod_slot(
        0, 0, 64, 64, bright_slot, "FMJ", 0.97, None, mod_uids, mod_items, {"6.8x51"}, {"spear"}
    )
    assert m_ammo is None

    # 4) inspect_weapon 精确总价（无 '>'）与双行汇总卡片渲染验证
    gun_item = db.get("vec45_gun")
    assert gun_item is not None
    rec_grid = RecognitionResult(
        cell=GridCellBox(100, 100, 126, 126, 2, 2),
        item=gun_item,
        confidence=0.95,
        is_low_confidence=False,
        matched_via="icon+ocr",
    )
    tag_grid = build_overlay_tag(rec_grid, cfg.display)
    assert tag_grid is not None and tag_grid.is_weapon_base_estimate is True and tag_grid.price_text.startswith(">")

    rec_winsp = RecognitionResult(
        cell=GridCellBox(200, 120, 560, 200, 6, 3),
        item=gun_item,
        confidence=0.97,
        is_low_confidence=False,
        matched_via="inspect_weapon",
        override_price=259_017,
        detail_text="含13配件: Shift 4.2万 · Omega 45k 3.2万",
    )
    tag_winsp = build_overlay_tag(rec_winsp, cfg.display)
    assert tag_winsp is not None
    assert tag_winsp.is_weapon_base_estimate is False
    assert tag_winsp.price_text == "25.9万"
    assert tag_winsp.tier == ValueTier.PURPLE
    assert tag_winsp.detail_text.startswith("含13配件")

    canvas = np.full((720, 1280, 3), 24, dtype=np.uint8)
    rendered = render_tags_on_bgr(canvas, [tag_grid, tag_winsp], cfg.display, cell_px=63.0, debug_boxes=True)
    assert rendered.shape == canvas.shape

    # 5) 检视窗 UI 特征门控：无重量/无分类面包屑/无检视前缀的容器弹窗 ('医疗箱') 必须被拒绝，防误吞仓库格
    from tkf_price.vision.weapon_inspector import DetectedInspectWindow

    class _ContainerOcr(OcrEngine):
        def __init__(self) -> None:
            super().__init__(enabled=True)
            self._calls = 0

        def read_inspect_title(self, bgr_crop: np.ndarray) -> tuple[str, float]:
            self._calls += 1
            return ("医疗箱", 0.98) if self._calls == 1 else ("", 0.0)

    wi_cont = WeaponInspector(db=db, ocr=_ContainerOcr(), deep_index=None)
    s_none, r_none = wi_cont._inspect_single_window(
        canvas, DetectedInspectWindow(100, 100, 640, 500, 24, "classical", 0.8), cpx=63.0
    )
    assert s_none is None and r_none == []

    # 6) Phase 3.1 护栏：
    # (a) 相对画面高度格距约束（防 720p 下漂移格距 71.0 漏槽，同时 1080p/2K 实测格距原样保留）
    assert WeaponInspector.resolve_inspect_cpx(71.0, 720) == 42.0
    assert WeaponInspector.resolve_inspect_cpx(63.5, 1080) == 63.5
    assert WeaponInspector.resolve_inspect_cpx(85.5, 1440) == 85.5

    # (b) len(mods) < 2 必须走 inspect_weapon_base 保留 '>' 前缀与空副标题，绝不展示矛盾 '整枪改配'
    rec_base_only = RecognitionResult(
        cell=GridCellBox(200, 120, 560, 200, 6, 3),
        item=gun_item,
        confidence=0.95,
        is_low_confidence=False,
        matched_via="inspect_weapon_base",
        override_price=61_671,
        detail_text="",
    )
    tag_base_only = build_overlay_tag(rec_base_only, cfg.display)
    assert tag_base_only is not None
    assert tag_base_only.is_weapon_base_estimate is True
    assert tag_base_only.price_text == ">6.2万"
    assert tag_base_only.detail_text == ""

    # (c) token_set_ratio 短候选长度折算：'MCX/MPX' 绝不可高分误配短简称 'MCX' 握把！
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="mcx_grip",
                    name="MCX 手枪式握把",
                    short_name="MCX",
                    en_short_name="MCX",
                    tags=["mods", "pistolGrip"],
                    slots=1,
                    width=1,
                    height=1,
                    best_price=3_500,
                    best_source=PriceSource.TRADER,
                )
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-02",
        ),
        mode="pve",
    )
    mcx_uids = db.mod_candidate_uids()
    mcx_items = [it for u in mcx_uids if (it := db.get(u)) is not None]
    m_mcx = wi._match_single_mod_slot(
        0, 0, 64, 64, bright_slot, "MCX/MPX", 0.96, None, mcx_uids, mcx_items, {"6.8x51"}, {"spear"}
    )
    assert m_mcx is None


def test_step4b1_locked_snapshot_invalidation_and_tray_quit_signature() -> None:
    """Step 4B-1 P0 回归：F2 锁屏在滚动/移物/下格收走时立即失效，悬停高亮不误清；托盘退出信号不误覆 quit_app。"""
    import inspect

    from tkf_price.main import (
        TarkovPriceApp,
        build_locked_snapshot,
        has_locked_frame_changed,
    )
    from tkf_price.models import GridCellBox, OverlayTag, RecognitionResult, ValueTier
    from tkf_price.vision.pipeline import FrameOutput

    # 1) 托盘退出 P0 回归：shutdown 的 quit_app 必须为 keyword-only，防止 QAction.triggered(False) 误关 quit_app
    sig = inspect.signature(TarkovPriceApp.shutdown)
    assert sig.parameters["quit_app"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["quit_app"].default is True

    # 2) 构造含多个物品格的 1080p 仓库帧
    canvas = Image.new("RGB", (1920, 1080), (18, 20, 23))
    draw = ImageDraw.Draw(canvas)
    pitch = 63
    gx, gy = 1100, 160
    cols, rows = 8, 10
    draw.rectangle(
        [gx, gy, gx + cols * pitch, gy + rows * pitch],
        fill=(22, 25, 28),
        outline=(78, 86, 90),
        width=1,
    )
    sp_gpu = _make_sprite(2, 1, "gpu")
    sp_med = _make_sprite(1, 1, "medkit")
    sp_bolt = _make_sprite(1, 1, "bolt")
    sp_fuel = _make_sprite(2, 2, "fuel")
    boxes = [
        _paste_item(canvas, gx, gy, 0, 0, sp_gpu),
        _paste_item(canvas, gx, gy, 3, 0, sp_med),
        _paste_item(canvas, gx, gy, 5, 2, sp_bolt),
        _paste_item(canvas, gx, gy, 1, 4, sp_fuel),
    ]
    frame_base = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)

    tags = [
        OverlayTag(
            x=bx,
            y=by,
            w=bw,
            h=bh,
            price=50_000,
            price_text="5万",
            tier=ValueTier.BLUE,
            source=PriceSource.FLEA,
            badge_text="市",
            is_low_confidence=False,
        )
        for bx, by, bw, bh in boxes
    ]
    results = [
        RecognitionResult(
            cell=GridCellBox(x=bx, y=by, w=bw, h=bh, cols=max(1, bw // pitch), rows=max(1, bh // pitch)),
            item=None,
            confidence=0.9,
            is_low_confidence=False,
            matched_via="icon",
        )
        for bx, by, bw, bh in boxes
    ]
    out = FrameOutput(inventory_open=True, cell_px=63.0, tags=tags, results=results, elapsed_ms=100.0)
    snap = build_locked_snapshot(frame_base, out)

    # 2a) 完全静止帧 -> 保持锁屏
    changed, _ = has_locked_frame_changed(snap, frame_base.copy(), cursor_pos=(400, 400))
    assert changed is False

    # 2b) 悬停高亮（单格均匀提亮 +9 灰度）+ 邻近区域出现 Tooltip -> 仍保持锁屏不误清
    frame_hover = frame_base.copy()
    bx0, by0, bw0, bh0 = boxes[0]
    frame_hover[by0 : by0 + bh0, bx0 : bx0 + bw0] = np.clip(
        frame_hover[by0 : by0 + bh0, bx0 : bx0 + bw0].astype(np.int16) + 9, 0, 255
    ).astype(np.uint8)
    # 在鼠标右侧画一个模拟 Tooltip 框
    cx, cy = bx0 + 20, by0 + 20
    cv2.rectangle(frame_hover, (cx + 16, cy + 10), (cx + 220, cy + 80), (15, 16, 18), -1)
    changed_hover, _ = has_locked_frame_changed(snap, frame_hover, cursor_pos=(cx, cy))
    assert changed_hover is False

    # 2c) 仓库垂直滚动 1 行 -> 必须立即失效
    frame_scroll = frame_base.copy()
    frame_scroll[gy : gy + rows * pitch - pitch, gx : gx + cols * pitch] = frame_base[
        gy + pitch : gy + rows * pitch, gx : gx + cols * pitch
    ]
    changed_scroll, reason_scroll = has_locked_frame_changed(snap, frame_scroll, cursor_pos=(400, 400))
    assert changed_scroll is True and reason_scroll

    # 2d) 单个已标物品被挪走（光标已离开）-> 必须立即失效
    frame_moved = frame_base.copy()
    mx, my, mw, mh = boxes[2]
    frame_moved[my + 1 : my + mh - 1, mx + 1 : mx + mw - 1] = (28, 25, 22)
    changed_move, reason_move = has_locked_frame_changed(snap, frame_moved, cursor_pos=(200, 200))
    assert changed_move is True and "item_moved" in reason_move

    # 2e) 光标正下方物品被 Ctrl+点击收走变为空格 -> 即使在光标框内也必须立即失效
    changed_under, reason_under = has_locked_frame_changed(
        snap, frame_moved, cursor_pos=(mx + mw // 2, my + mh // 2)
    )
    assert changed_under is True and "item_removed_under_cursor" in reason_under


def test_step4b1_icon_index_precomputed_fg_stats_and_legacy_compat(tmp_path: Path) -> None:
    """Step 4B-1 热点回归：fg_color_stats 预计算入 icon_index.npz（零磁盘读图），且向下兼容不含该键的旧 .npz。"""
    from tkf_price.data.icon_index import IconIndex

    icons_dir = tmp_path / "icons"
    icons_dir.mkdir()
    index_path = tmp_path / "icon_index.npz"
    items = [
        ItemRecord(uid="gpu", name="显卡", short_name="显卡", slots=2, width=2, height=1, best_price=420_000, best_source=PriceSource.FLEA),
        ItemRecord(uid="medkit", name="大血包", short_name="大血包", slots=1, width=1, height=1, best_price=36_000, best_source=PriceSource.FLEA),
    ]
    _make_sprite(2, 1, "gpu").save(icons_dir / "gpu.webp", format="WEBP", lossless=True)
    _make_sprite(1, 1, "medkit").save(icons_dir / "medkit.webp", format="WEBP", lossless=True)

    builder = IconIndexBuilder(icons_dir=icons_dir, index_path=index_path)
    built_idx, _ = builder.build_index(items)
    assert built_idx.has_fg_color_stats is True

    reloaded = IconIndex.load(index_path)
    assert reloaded.has_fg_color_stats is True
    st_gpu_land = reloaded.get_fg_color_stats("gpu", portrait=False)
    st_gpu_port = reloaded.get_fg_color_stats("gpu", portrait=True)
    assert st_gpu_land is not None and st_gpu_port is not None

    # 删除磁盘图标后，pipeline._get_icon_fg_stats 仍能零磁盘读取直接命中预计算统计
    (icons_dir / "gpu.webp").unlink()
    cfg = load_config()
    cfg.data.data_dir = str(tmp_path)
    db = PriceDatabase(tmp_path / "p.db", mode="pve")
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=reloaded, ocr=OcrEngine(enabled=False))
    assert pipe._get_icon_fg_stats("gpu", portrait=False) == st_gpu_land
    assert pipe._get_icon_fg_stats("gpu", portrait=True) == st_gpu_port

    # 构造剥离 *_fg_stats 键的旧版 v2 .npz，验证 IconIndex.load 100% 向下兼容
    legacy_path = tmp_path / "legacy_icon_index.npz"
    with np.load(index_path, allow_pickle=False) as old_npz:
        legacy_dict = {k: old_npz[k] for k in old_npz.files if not k.endswith("_fg_stats")}
    np.savez_compressed(legacy_path, **legacy_dict)
    legacy_idx = IconIndex.load(legacy_path)
    assert legacy_idx.total_indexed == 2
    assert legacy_idx.has_fg_color_stats is False
    assert legacy_idx.get_fg_color_stats("medkit", portrait=False) is None


def test_step4b1_weapon_inspect_full_slot_coverage_and_low_conf_gate(tmp_path: Path) -> None:
    """Step 4B-1 P1 回归：武器检视仅在全部已占用非弹药槽均高置信核实时才去掉 '>'，且不再写死 is_low_confidence=False。"""
    from tkf_price.data.pricing import build_overlay_tag
    from tkf_price.vision.weapon_inspector import DetectedInspectWindow, WeaponInspector

    cfg = load_config()
    db = PriceDatabase(tmp_path / "wi_gate.db", mode="pve")
    db.save_sync_payload(
        SyncPayload(
            items=[
                ItemRecord(
                    uid="m4_gun",
                    name="柯尔特 M4A1 5.56x45 卡宾枪",
                    short_name="M4A1",
                    en_name="Colt M4A1 5.56x45 carbine",
                    en_short_name="M4A1",
                    tags=["gun"],
                    slots=10,
                    width=5,
                    height=2,
                    base_price=50_000,
                    trader_price_rub=25_000,
                    best_price=45_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="mod_a",
                    name="测试护木 Alpha",
                    short_name="ModAlpha",
                    en_short_name="ModAlpha",
                    tags=["mods"],
                    best_price=30_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="mod_b",
                    name="测试枪托 Beta",
                    short_name="ModBeta",
                    en_short_name="ModBeta",
                    tags=["mods"],
                    best_price=40_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="mod_c",
                    name="测试消音 Gamma",
                    short_name="ModGamma",
                    en_short_name="ModGamma",
                    tags=["mods"],
                    best_price=60_000,
                    best_source=PriceSource.FLEA,
                ),
                ItemRecord(
                    uid="ammo_556",
                    name="5.56x45毫米 M855A1",
                    short_name="M855A1",
                    en_short_name="M855A1",
                    tags=["ammo"],
                    stack_max_size=60,
                    best_price=800,
                    best_source=PriceSource.TRADER,
                ),
            ],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03",
        ),
        mode="pve",
    )

    class _MockInspectOcr(OcrEngine):
        def __init__(self, slot_txts: list[tuple[str, float]], title_conf: float = 0.96) -> None:
            super().__init__(enabled=True)
            self._slot_txts = slot_txts
            self._title_conf = title_conf
            self._title_call = 0

        def read_inspect_title(self, bgr_crop: np.ndarray) -> tuple[str, float]:
            self._title_call += 1
            if self._title_call == 1:
                return "柯尔特 M4A1 5.56x45 卡宾枪", self._title_conf
            if self._title_call == 2:
                return "武器 > 突击步枪", 0.95
            return "3.450千克", 0.95

        def read_short_names_batch_precise(
            self, crops: list[tuple[np.ndarray, int, int]], enhanced: bool = False, chunk_size: int = 24
        ) -> list[tuple[str, float]]:
            return list(self._slot_txts[: len(crops)])

    canvas = np.full((1080, 1920, 3), 90, dtype=np.uint8)
    win = DetectedInspectWindow(100, 100, 660, 720, 26, "classical", 0.9)
    fake_slots = [(120 + i * 70, 560, 63, 63) for i in range(4)]

    # 场景 1：3 个已占用非弹药槽中仅 2 个识别成功（第 3 个乱码未识别）-> 仍须走 inspect_weapon_base 保留 '>'！
    wi_partial = WeaponInspector(
        db=db,
        ocr=_MockInspectOcr([("ModAlpha", 0.96), ("ModBeta", 0.96), ("UnreadableXYZ", 0.90), ("基座", 0.95)]),
        deep_index=None,
        fused_confidence=0.62,
    )
    wi_partial._detect_mod_slots = lambda *_a, **_kw: fake_slots  # type: ignore[method-assign]
    sum_p, recs_p = wi_partial._inspect_single_window(canvas, win, cpx=63.0)
    assert sum_p is not None and len(sum_p.mods) == 2
    assert recs_p[0].matched_via == "inspect_weapon_base"
    tag_p = build_overlay_tag(recs_p[0], cfg.display)
    assert tag_p is not None and tag_p.price_text.startswith(">")

    # 场景 2：3/3 全部已占用非弹药槽均高置信识别，第 4 槽为膛内单发弹（安静跳过不计漏识）-> 去掉 '>' 输出精确总价！
    wi_full = WeaponInspector(
        db=db,
        ocr=_MockInspectOcr([("ModAlpha", 0.96), ("ModBeta", 0.96), ("ModGamma", 0.96), ("M855A1", 0.96)]),
        deep_index=None,
        fused_confidence=0.62,
    )
    wi_full._detect_mod_slots = lambda *_a, **_kw: fake_slots  # type: ignore[method-assign]
    sum_f, recs_f = wi_full._inspect_single_window(canvas, win, cpx=63.0)
    assert sum_f is not None and len(sum_f.mods) == 3
    assert recs_f[0].matched_via == "inspect_weapon"
    assert recs_f[0].is_low_confidence is False
    assert sum_f.total_price == 25_000 + 30_000 + 40_000 + 60_000
    tag_f = build_overlay_tag(recs_f[0], cfg.display)
    assert tag_f is not None and not tag_f.price_text.startswith(">")

    # 场景 3：低置信度标题/配件接入 is_low_confidence 门控，不再写死 False
    wi_low = WeaponInspector(
        db=db,
        ocr=_MockInspectOcr([("ModAlpha", 0.96), ("ModBeta", 0.96)], title_conf=0.80),
        deep_index=None,
        fused_confidence=0.85,
    )
    wi_low._detect_mod_slots = lambda *_a, **_kw: fake_slots[:2]  # type: ignore[method-assign]
    _, recs_low = wi_low._inspect_single_window(canvas, win, cpx=63.0)
    assert recs_low[0].is_low_confidence is True
    assert recs_low[0].matched_via == "inspect_weapon_base"


def test_step4b1_noflea_ammobox_still_prefers_flea_sibling(tmp_path: Path) -> None:
    """Step 4B-1 回归：禁售弹药包拆包估值 (>1000₽) 后，存在同名可上跳蚤兄弟项时仍优先映射到跳蚤价，无兄弟项保留拆包价。"""
    from tkf_price.data.icon_index import IconIndex
    from tkf_price.models import GridCellBox

    cfg = load_config()
    db = PriceDatabase(tmp_path / "ammosib.db", mode="pve")
    bt_noflea = ItemRecord(
        uid="bt_noflea",
        name="5.45x39mm BT弹药包（120发装）",
        short_name="BT",
        tags=["ammoBox", "noFlea"],
        width=2,
        height=1,
        best_price=29_160,
        best_source=PriceSource.TRADER,
    )
    bt_flea = ItemRecord(
        uid="bt_flea",
        name="5.45x39mm BT弹药包（120发装）",
        short_name="BT",
        tags=["ammoBox"],
        width=2,
        height=1,
        best_price=116_951,
        best_source=PriceSource.FLEA,
    )
    bs_only_noflea = ItemRecord(
        uid="bs_noflea",
        name="5.45x39mm BS弹药包（120发装）",
        short_name="BS",
        tags=["ammoBox", "noFlea"],
        width=2,
        height=1,
        best_price=70_320,
        best_source=PriceSource.TRADER,
    )
    db.save_sync_payload(
        SyncPayload(
            items=[bt_noflea, bt_flea, bs_only_noflea],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03",
        ),
        mode="pve",
    )
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))
    cell = GridCellBox(0, 0, 126, 63, 2, 1)
    assert pipe._prefer_weapon_preset(bt_noflea, cell).uid == "bt_flea"
    assert pipe._prefer_weapon_preset(bs_only_noflea, cell).uid == "bs_noflea"
    assert pipe._prefer_weapon_preset(bs_only_noflea, cell).best_price == 70_320


def test_step4b2_scroll_clipped_bottom_edge_recovery(tmp_path: Path) -> None:
    """Step 4B-2：贴近可滚动容器下边界的截半格在同尺寸无严格精确简称时，恢复纵向扩展精确命中或主动抑制防 P0 错价。"""
    from tkf_price.data.icon_index import IconIndex
    from tkf_price.models import GridCellBox

    cfg = load_config()
    db = PriceDatabase(tmp_path / "clipped_4b2.db", mode="pve")
    items = [
        ItemRecord(
            uid="rpk_mb_1x1",
            name="RPK-16 5.45x39 膛口制退器",
            short_name="RPK-16 MB",
            tags=["mods"],
            width=1,
            height=1,
            best_price=427,
            best_source=PriceSource.TRADER,
            background_color="blue",
        ),
        ItemRecord(
            uid="rpk_hg_2x1",
            name="RPK-16 护木",
            short_name="RPK-16",
            tags=["mods"],
            width=2,
            height=1,
            best_price=200_000,
            best_source=PriceSource.FLEA,
            background_color="blue",
        ),
    ]
    db.save_sync_payload(
        SyncPayload(
            items=items,
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03",
        ),
        mode="pve",
    )
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))
    pipe._active_cell_px = 63.0
    # 10×13 仓库滚动区域：y ∈ [77, 896]
    pipe._active_grid_regions = [(1262, 77, 631, 820, 10, 13)]

    crop = np.full((63, 63, 3), (41, 34, 23), dtype=np.uint8)
    # 1) 位于仓库底行（y+h=870，距下边界 27px <= 37px）：精确恢复 2×1 RPK-16 护木，绝不落入 1×1 前缀 RPK-16 MB！
    bot_cell = GridCellBox(1640, 807, 63, 63, 1, 1)
    res_bot = pipe._fuse_visual_and_shortname(
        cell=bot_cell,
        bgr_crop=crop,
        visual_cands=[],
        ocr_text="RPK-16",
        ocr_conf=0.99,
    )
    assert res_bot is not None and res_bot.item is not None
    assert res_bot.item.uid == "rpk_hg_2x1"
    assert not res_bot.is_low_confidence

    # 2) 非底行中间格：严禁触发滚动截半跨尺寸恢复
    mid_cell = GridCellBox(1640, 400, 63, 63, 1, 1)
    assert pipe._is_scroll_clipped_bottom(mid_cell) is False


def test_step4b2_bg_color_soft_feature_never_hard_filters(tmp_path: Path) -> None:
    """Step 4B-2：`background_color` 仅作融合层轻微软加权（打破平局），绝不硬过滤压过强视觉优势。"""
    from tkf_price.data.icon_index import IconIndex, VisualCandidate
    from tkf_price.models import GridCellBox

    cfg = load_config()
    db = PriceDatabase(tmp_path / "bg_soft_4b2.db", mode="pve")
    items = [
        ItemRecord(
            uid="item_violet",
            name="测试组件（紫底）",
            short_name="TCOMP",
            tags=["mods"],
            width=1,
            height=1,
            best_price=80_000,
            best_source=PriceSource.FLEA,
            background_color="violet",
        ),
        ItemRecord(
            uid="item_blue",
            name="测试组件（蓝底）",
            short_name="TCOMP",
            tags=["mods"],
            width=1,
            height=1,
            best_price=75_000,
            best_source=PriceSource.FLEA,
            background_color="blue",
        ),
    ]
    db.save_sync_payload(
        SyncPayload(
            items=items,
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03",
        ),
        mode="pve",
    )
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))
    # 实机紫底 BGR=(40, 25, 36)
    violet_crop = np.full((63, 63, 3), (40, 25, 36), dtype=np.uint8)
    cell = GridCellBox(100, 100, 63, 63, 1, 1)

    # 1) 视觉与文本全平局 -> 紫底软加权打破平局选中 item_violet
    res_tie = pipe._fuse_visual_and_shortname(
        cell=cell,
        bgr_crop=violet_crop,
        visual_cands=[
            VisualCandidate("item_blue", 0.72, 0.70, 0.70, False, False, ()),
            VisualCandidate("item_violet", 0.72, 0.70, 0.70, False, False, ()),
        ],
        ocr_text="TCOMP",
        ocr_conf=0.96,
    )
    assert res_tie is not None and res_tie.item is not None
    assert res_tie.item.uid == "item_violet"

    # 2) 当蓝底物品视觉显著领先（0.92 vs 0.45）-> 绝不硬过滤，仍正确选择 item_blue！
    res_vis = pipe._fuse_visual_and_shortname(
        cell=cell,
        bgr_crop=violet_crop,
        visual_cands=[
            VisualCandidate("item_blue", 0.92, 0.90, 0.90, False, False, ()),
            VisualCandidate("item_violet", 0.45, 0.45, 0.45, False, False, ()),
        ],
        ocr_text="TCOMP",
        ocr_conf=0.96,
    )
    assert res_vis is not None and res_vis.item is not None
    assert res_vis.item.uid == "item_blue"


def test_step4b2_weapon_inspect_default_preset_alias_and_shared_shortname(tmp_path: Path) -> None:
    """Step 4B-2：检视窗针对旧译名碰撞通过 `defaultPreset` 召回原厂合法配件，且同简称碰撞由 DINOv2 原始视觉分决胜。"""
    from tkf_price.vision.weapon_inspector import WeaponInspector

    db = PriceDatabase(tmp_path / "inspect_4b2.db", mode="pve")
    sig_lsha = ItemRecord(
        uid="sig_lsha",
        name="SIG Sauer 枪托锁定铰链套件",
        short_name="SIG LSHA",
        en_name="SIG Sauer Stock Locking Hinge Assembly",
        en_short_name="SIG LSHA",
        tags=["mods"],
        width=1,
        height=1,
        best_price=30_000,
        best_source=PriceSource.FLEA,
    )
    mpx_grip = ItemRecord(
        uid="mpx_grip",
        name="SIG MPX手枪式握把",
        short_name="MPX手枪式握把",
        en_name="SIG MPX pistol grip",
        en_short_name="MPX grip",
        tags=["mods"],
        width=1,
        height=1,
        best_price=12_000,
        best_source=PriceSource.FLEA,
    )
    svds_mb = ItemRecord(
        uid="svds_mb",
        name="SVDS 7.62x54R膛口制退器",
        short_name="SVDS",
        tags=["mods"],
        width=1,
        height=1,
        best_price=270,
        best_source=PriceSource.TRADER,
    )
    svds_hg = ItemRecord(
        uid="svds_hg",
        name="SVDS聚合物护木",
        short_name="SVDS",
        tags=["mods"],
        width=1,
        height=1,
        best_price=20_000,
        best_source=PriceSource.FLEA,
    )
    db.save_sync_payload(
        SyncPayload(
            items=[sig_lsha, mpx_grip, svds_mb, svds_hg],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03",
        ),
        mode="pve",
    )

    class _FakeDeep:
        enabled = True

        def __init__(self, scores: dict[str, float]) -> None:
            self._scores = scores

        def score_any_uids_from_vec(self, q_vec: np.ndarray, uids: list[str]) -> dict[str, float]:
            return {u: self._scores.get(u, 0.15) for u in uids}

    wi = WeaponInspector(db=db, ocr=OcrEngine(enabled=False))
    crop = np.full((63, 63, 3), 80, dtype=np.uint8)
    q_vec = np.ones((16,), dtype=np.float32)

    # 1) 旧译名 "MCX/MPX" -> 通过 default_mod_set 召回 SIG LSHA 并由 DINOv2 (0.84) 核验胜出
    entry1, is_ammo1 = wi._match_single_mod_slot_ex(
        sx=0, sy=0, sw=63, sh=63, crop=crop,
        ocr_text="MCX/MPX", ocr_conf=0.95, q_vec=q_vec,
        mod_uids=("sig_lsha", "mpx_grip"),
        mod_items_all=[sig_lsha, mpx_grip],
        weapon_calibers={"9x19"},
        weapon_tokens={"mpx", "sig"},
        deep_index=_FakeDeep({"sig_lsha": 0.84, "mpx_grip": 0.20}),  # type: ignore[arg-type]
        default_mod_set=frozenset({"sig_lsha"}),
    )
    assert not is_ammo1 and entry1 is not None and entry1.item.uid == "sig_lsha"

    # 2) 同简称 "SVDS" 碰撞：即使两个配件视觉分都不高（0.38 vs 0.18），不钳制 0.40 下限确保正确选中 svds_hg
    entry2, is_ammo2 = wi._match_single_mod_slot_ex(
        sx=0, sy=0, sw=63, sh=63, crop=crop,
        ocr_text="SVDS", ocr_conf=0.98, q_vec=q_vec,
        mod_uids=("svds_mb", "svds_hg"),
        mod_items_all=[svds_mb, svds_hg],
        weapon_calibers={"7.62x54"},
        weapon_tokens={"svds"},
        deep_index=_FakeDeep({"svds_mb": 0.18, "svds_hg": 0.38}),  # type: ignore[arg-type]
        default_mod_set=frozenset({"svds_mb", "svds_hg"}),
    )
    assert not is_ammo2 and entry2 is not None and entry2.item.uid == "svds_hg"









