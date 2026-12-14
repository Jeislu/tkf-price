"""Step 4B-3 混合闭集 CTC 似然打分器与零训练对齐 Lab 像素残差重排单元测试。"""

from __future__ import annotations

import itertools
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image
from priced_catalog import save_priced_catalog

from tkf_price.config import load_config
from tkf_price.data.icon_index import IconIndex, VisualCandidate
from tkf_price.data.market_depth import MarketQuote
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import GridCellBox, ItemRecord, PriceSource
from tkf_price.vision.ctc_scorer import (
    HybridCtcScorer,
    exact_ctc_forward_logp,
    exact_ctc_forward_logp_batch,
)
from tkf_price.vision.lab_reranker import AlignedLabReranker
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline


def _brute_force_ctc_prob(probs: np.ndarray, target: tuple[int, ...]) -> float:
    """暴力枚举全部长度为 T 的对齐路径计算精确 CTC 概率（用作解析真值校验）。"""
    t_steps, vocab_n = probs.shape
    total = 0.0
    for path in itertools.product(range(vocab_n), repeat=t_steps):
        collapsed: list[int] = []
        prev = -1
        for tok in path:
            if tok != prev and tok != 0:
                collapsed.append(tok)
            prev = tok
        if tuple(collapsed) == target:
            p = 1.0
            for t, tok in enumerate(path):
                p *= float(probs[t, tok])
            total += p
    return total


def test_exact_ctc_forward_matches_brute_force_including_repeats() -> None:
    """验证精确 CTC Forward 对数似然（含重复相同字符如 'PP' 强制 blank 间隔）与暴力枚举 1e-6 一致。"""
    rng = np.random.default_rng(12345)
    logits = rng.normal(size=(5, 4))
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (exp_l / exp_l.sum(axis=1, keepdims=True)).astype(np.float32)
    log_probs = np.log(probs)

    seqs = [(1,), (1, 2), (1, 1), (2, 1, 2), (1, 1, 3)]
    batch_got = exact_ctc_forward_logp_batch(log_probs, seqs)
    for idx, seq in enumerate(seqs):
        got = exact_ctc_forward_logp(log_probs, seq)
        expected = math.log(_brute_force_ctc_prob(probs, seq))
        assert abs(got - expected) < 1e-5, f"seq={seq}: got={got}, expected={expected}"
        assert abs(float(batch_got[idx]) - expected) < 1e-5, f"batch seq={seq}: got={batch_got[idx]}, expected={expected}"


def test_hybrid_ctc_scorer_slice_margin_and_ambiguity(tmp_path: Path) -> None:
    """验证混合闭集 CTC 切片词表、Trie 召回及编号钥匙 306 vs 308 精确似然差与低 margin 告警。"""
    db = PriceDatabase(tmp_path / "ctc_test.db")
    items = [
        ItemRecord(
            uid="key_306",
            name="疗养院东楼306房间钥匙",
            short_name="东306",
            en_short_name="E306",
            tags=["keys"],
            width=1,
            height=1,
            best_price=18_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="key_308",
            name="疗养院东楼308房间钥匙",
            short_name="东308",
            en_short_name="E308",
            tags=["keys"],
            width=1,
            height=1,
            best_price=420_000,
            best_source=PriceSource.FLEA,
        ),
    ]
    save_priced_catalog(
        db,
        SyncPayload(
            items=items,
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03",
        ),
    )
    vocab = ["blank", "a", "b", "E", "0", "3", "6", "8", "东", "西"] + [f"x{i}" for i in range(100)]
    scorer = HybridCtcScorer(db=db, ocr_vocab=vocab)
    assert scorer.vocab_slice_size < len(vocab)

    def _make_probs(p6: float, p8: float) -> np.ndarray:
        probs = np.full((8, len(vocab)), 1e-5, dtype=np.float32)
        probs[:, 0] = 0.05
        # t=0: blank, t=1: '东', t=2: '3', t=3: '0', t=4: '6' vs '8', t=5..7: blank
        probs[0, 0] = 0.98
        probs[1, vocab.index("东")] = 0.96
        probs[2, vocab.index("3")] = 0.96
        probs[3, vocab.index("0")] = 0.96
        probs[4, vocab.index("6")] = p6
        probs[4, vocab.index("8")] = p8
        probs[5:, 0] = 0.98
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    # 1) 清晰 '东308'（p8=0.95 vs p6=0.01）-> 准确选中 '东308' 且 margin > 3.0
    res_clear = scorer.score_cell(_make_probs(p6=0.01, p8=0.95), cols=1, rows=1)
    assert res_clear is not None
    assert res_clear.best_short_name == "东308"
    assert res_clear.margin > 3.0

    # 2) 模糊 '6' vs '8'（p8=0.52 vs p6=0.42）-> 暴露低 margin < 0.5，供管线主动抑制高价差 P0 风险！
    res_ambig = scorer.score_cell(_make_probs(p6=0.42, p8=0.52), cols=1, rows=1)
    assert res_ambig is not None
    assert res_ambig.best_short_name == "东308"
    assert res_ambig.second_short_name == "东306"
    assert 0.0 < res_ambig.margin < 0.5


def test_aligned_lab_reranker_color_variants_and_shift_invariance(tmp_path: Path) -> None:
    """验证零训练对齐 Lab 像素残差重排器能 100% 区分同形状异色变体并抵抗 ±2px 偏移。"""
    icons_dir = tmp_path / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)

    # 构造两个外形 100% 相同但颜色不同的 1×1 透明图标（深黑 vs 沙色 FDE）
    for uid, rgb in (("cap_black", (28, 30, 32, 255)), ("cap_tan", (175, 148, 102, 255))):
        im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        for y in range(16, 52):
            for x in range(14, 50):
                im.putpixel((x, y), rgb)
        im.save(icons_dir / f"{uid}.webp", format="WEBP")

    # 观测格：渲染沙色图标并人为右移 +2px、下移 +2px，模拟 1080p 格线微偏
    obs = np.full((64, 64, 3), (30, 27, 24), dtype=np.uint8)
    obs[18:54, 16:52] = (100, 145, 170)  # BGR ≈ tan

    reranker = AlignedLabReranker(icons_dir=icons_dir)
    scores = reranker.score_candidates(
        obs, cols=1, rows=1, candidates=[("cap_black", 1, 1), ("cap_tan", 1, 1)]
    )
    assert "cap_black" in scores and "cap_tan" in scores
    assert scores["cap_tan"].similarity > scores["cap_black"].similarity + 0.30
    assert scores["cap_tan"].total_de < scores["cap_black"].total_de * 0.4


def test_pipeline_ctc_low_margin_suppresses_high_value_key_misread(tmp_path: Path) -> None:
    """端到端回归：当编号钥匙 CTC margin < 0.95 且候选价差 >= 2.5× 时，即使贪心置信高也强制抑制防 P0。"""
    cfg = load_config()
    db = PriceDatabase(tmp_path / "ctc_guard.db")
    items = [
        ItemRecord(
            uid="key_306",
            name="疗养院东楼306房间钥匙",
            short_name="东306",
            tags=["keys"],
            width=1,
            height=1,
            best_price=18_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="key_308",
            name="疗养院东楼308房间钥匙",
            short_name="东308",
            tags=["keys"],
            width=1,
            height=1,
            best_price=420_000,
            best_source=PriceSource.FLEA,
        ),
    ]
    save_priced_catalog(
        db,
        SyncPayload(
            items=items,
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at="2026-12-03",
        ),
    )
    vocab = ["blank", "0", "3", "6", "8", "东"]
    ocr_mock = OcrEngine(enabled=True)
    ocr_mock.get_rec_vocab = lambda: vocab
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=ocr_mock)
    pipe._ctc_scorer = HybridCtcScorer(db=db, ocr_vocab=vocab)
    pipe._ctc_init_attempted = True

    probs = np.full((7, len(vocab)), 1e-4, dtype=np.float32)
    probs[0, 0] = 0.98
    probs[1, vocab.index("东")] = 0.96
    probs[2, vocab.index("3")] = 0.96
    probs[3, vocab.index("0")] = 0.96
    probs[4, vocab.index("8")] = 0.52
    probs[4, vocab.index("6")] = 0.43
    probs[5:, 0] = 0.98
    probs /= probs.sum(axis=1, keepdims=True)

    res = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(100, 100, 63, 63, 1, 1),
        bgr_crop=np.full((63, 63, 3), 30, dtype=np.uint8),
        visual_cands=[
            VisualCandidate("key_308", 0.85, 0.80, 0.80, False, True, ["key_308", "key_306"]),
            VisualCandidate("key_306", 0.85, 0.80, 0.80, False, True, ["key_308", "key_306"]),
        ],
        ocr_text="东308",
        ocr_conf=0.95,
        rec_probs=probs,
    )
    assert res is not None and res.is_low_confidence is True
    assert res.matched_via == "ctc_ambiguous"


def test_scan_snapshot_preserves_ctc_suppression_across_post_deep_and_wave2(tmp_path: Path) -> None:
    """全管线证伪测试（Finding 1）：Wave 1 CTC 抑制绝不能在 Post-Deep 复融合或 Wave 2 无 probs DBNet 中被覆盖解禁！"""
    from tkf_price.vision.grid_detector import GridDetectionOutput

    cfg = load_config()
    db = PriceDatabase(tmp_path / "ctc_e2e.db")
    items = [
        ItemRecord(
            uid="key_306",
            name="疗养院东楼306房间钥匙",
            short_name="东306",
            tags=["keys"],
            width=1,
            height=1,
            best_price=18_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="key_308",
            name="疗养院东楼308房间钥匙",
            short_name="东308",
            tags=["keys"],
            width=1,
            height=1,
            best_price=420_000,
            best_source=PriceSource.FLEA,
        ),
    ]
    save_priced_catalog(
        db,
        SyncPayload(
            items=items,
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at=1_700_000_000.0,
        ),
    )
    vocab = ["blank", "0", "3", "6", "8", "东"]
    ambig_probs = np.full((7, len(vocab)), 1e-4, dtype=np.float32)
    ambig_probs[0, 0] = 0.98
    ambig_probs[1, vocab.index("东")] = 0.96
    ambig_probs[2, vocab.index("3")] = 0.96
    ambig_probs[3, vocab.index("0")] = 0.96
    ambig_probs[4, vocab.index("8")] = 0.52
    ambig_probs[4, vocab.index("6")] = 0.43
    ambig_probs[5:, 0] = 0.98
    ambig_probs /= ambig_probs.sum(axis=1, keepdims=True)

    class _StubOcr(OcrEngine):
        def __init__(self) -> None:
            super().__init__(enabled=True)

        def get_rec_vocab(self) -> list[str]:
            return list(vocab)

        def read_short_name(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1, **_kw: object) -> tuple[str, float]:
            self._tls.last_rec_probs = ambig_probs
            return "东308", 0.95

        def read_short_names_batch_precise(
            self, crops: list[tuple[np.ndarray, int, int]], **_kw: object
        ) -> list[tuple[str, float]]:
            return [("东308", 0.96) for _ in crops]

        def read_short_name_precise(self, bgr_crop: np.ndarray, cols: int = 1, rows: int = 1) -> tuple[str, float]:
            return "东308", 0.96

    class _StubIconIdx(IconIndex):
        def __init__(self) -> None:
            super().__init__({})

        def match_batch(self, queries: list[tuple[np.ndarray, int, int]], **_kw: object) -> list[list[VisualCandidate]]:
            return [
                [
                    VisualCandidate("key_308", 0.85, 0.80, 0.80, False, True, ["key_308", "key_306"]),
                    VisualCandidate("key_306", 0.85, 0.80, 0.80, False, True, ["key_308", "key_306"]),
                ]
                for _ in queries
            ]

    pipe = HybridVisionPipeline(
        cfg=cfg,
        db=db,
        icon_index=_StubIconIdx(),
        ocr=_StubOcr(),
        skip_state_gate=True,
    )
    pipe.yolo_detector = None
    cell = GridCellBox(100, 100, 63, 63, 1, 1)
    pipe.grid_detector.detect = lambda _bgr: GridDetectionOutput(  # type: ignore[method-assign]
        cell_px=63.0, items=[cell], regions=[]
    )
    frame = np.full((300, 300, 3), 30, dtype=np.uint8)
    out = pipe.scan_snapshot_high_precision(frame, max_budget_sec=2.75)
    assert len(out.tags) == 0, f"CTC suppression was overwritten! tags={out.tags}"
    assert len(out.results) == 1 and out.results[0].matched_via == "ctc_ambiguous"


def test_ctc_1char_rescue_case_folding_dim_filter_and_single_candidate(tmp_path: Path) -> None:
    """证伪测试（Finding 3 & 9）：1 字符误读须能升级已有 matches 候选、ASCII 大小写无关、跨尺寸不污染、单候选不伪造 margin=10。"""
    cfg = load_config()
    db = PriceDatabase(tmp_path / "ctc_rescue.db")
    items = [
        ItemRecord(
            uid="key_306",
            name="疗养院东楼306房间钥匙",
            short_name="东306",
            en_short_name="San.306",
            tags=["keys"],
            width=1,
            height=1,
            best_price=18_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="key_308",
            name="疗养院东楼308房间钥匙",
            short_name="东308",
            en_short_name="San.308",
            tags=["keys"],
            width=1,
            height=1,
            best_price=420_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="wide_2x1",
            name="双格配件",
            short_name="TwoByOne",
            tags=["mods"],
            width=2,
            height=1,
            best_price=50_000,
            best_source=PriceSource.FLEA,
        ),
    ]
    save_priced_catalog(
        db,
        SyncPayload(
            items=items,
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at=1_700_000_000.0,
        ),
    )
    vocab = [
        "blank", "0", "3", "6", "8", "东", ".",
        "s", "a", "n", "S", "A", "N",
        "t", "w", "o", "b", "y", "e", "T", "B", "O",
    ]
    scorer = HybridCtcScorer(db=db, ocr_vocab=vocab)

    # 1) ASCII 大小写边缘化：DB 存 "San.308"，OCR 输出全大写 "SAN.308" 仍获极高对数似然 (> -2.0)
    p_upper = np.full((10, len(vocab)), 1e-5, dtype=np.float32)
    p_upper[:, 0] = 0.05
    p_upper[0, 0] = 0.98
    for t_i, ch in enumerate("SAN.308", start=1):
        p_upper[t_i, vocab.index(ch)] = 0.95
    p_upper[8:, 0] = 0.98
    p_upper /= p_upper.sum(axis=1, keepdims=True)
    res_up = scorer.score_cell(p_upper, cols=1, rows=1, extra_shortnames=["TwoByOne"])
    assert res_up is not None
    assert res_up.best_short_name == "San.308"
    assert res_up.best_logp > -2.0
    assert all(sn != "TwoByOne" for sn, _ in res_up.ranked_shortnames)

    # 2) 单候选尺寸桶（2×1 仅 1 个物品）绝不伪造 margin=10.0
    p_wide = np.full((10, len(vocab)), 1e-4, dtype=np.float32)
    p_wide[:, 0] = 0.95
    p_wide /= p_wide.sum(axis=1, keepdims=True)
    res_single = scorer.score_cell(p_wide, cols=2, rows=1, extra_shortnames=["TwoByOne"])
    assert res_single is not None
    assert res_single.has_runner_up is False
    assert res_single.margin == 0.0

    # 3) 贪心 OCR 误读成 "东306"（且 key_308 已在 fuzzy matches 中），而 CTC 矩阵强指向 "东308" -> 必须救回 key_308 或抑制，绝不误报高置信 key_306！
    p_308 = np.full((7, len(vocab)), 1e-5, dtype=np.float32)
    p_308[0, 0] = 0.98
    p_308[1, vocab.index("东")] = 0.96
    p_308[2, vocab.index("3")] = 0.96
    p_308[3, vocab.index("0")] = 0.96
    p_308[4, vocab.index("8")] = 0.95
    p_308[4, vocab.index("6")] = 0.02
    p_308[5:, 0] = 0.98
    p_308 /= p_308.sum(axis=1, keepdims=True)

    ocr_mock = OcrEngine(enabled=True)
    ocr_mock.get_rec_vocab = lambda: vocab
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=ocr_mock)
    pipe._ctc_scorer = scorer
    pipe._ctc_init_attempted = True
    res_rescue = pipe._fuse_visual_and_shortname(
        cell=GridCellBox(100, 100, 63, 63, 1, 1),
        bgr_crop=np.full((63, 63, 3), 30, dtype=np.uint8),
        visual_cands=[
            VisualCandidate("key_306", 0.85, 0.80, 0.80, False, True, ["key_306", "key_308"]),
            VisualCandidate("key_308", 0.85, 0.80, 0.80, False, True, ["key_306", "key_308"]),
        ],
        ocr_text="东306",
        ocr_conf=0.90,
        rec_probs=p_308,
    )
    assert res_rescue is not None
    assert not (res_rescue.item is not None and res_rescue.item.uid == "key_306" and not res_rescue.is_low_confidence)
    if not res_rescue.is_low_confidence:
        assert res_rescue.item is not None and res_rescue.item.uid == "key_308"


def test_ocr_stage3_dbnet_clears_stale_probs_and_thread_local() -> None:
    """证伪测试（Finding 5）：Stage 3 DBNet 升级必须清空旧 Stage 1 probs，且线程本地存储不串格。"""
    import threading

    ocr = OcrEngine(enabled=True)
    fake_probs = np.ones((4, 10), dtype=np.float32) * 0.1
    ocr._run_rec_only_with_probs = lambda _im: ("11", 0.50, fake_probs)  # type: ignore[method-assign]
    ocr.read_short_name_precise = lambda _im, **_kw: ("东308", 0.96)  # type: ignore[method-assign]

    crop = np.full((63, 63, 3), 24, dtype=np.uint8)
    crop[4:14, 20:56] = 220  # 触发 text_mask
    txt, conf, probs = ocr.read_short_name_with_probs(crop, cols=1, rows=1, allow_det_fallback=True)
    assert txt == "东308" and conf >= 0.95
    assert probs is None

    # 线程本地存储隔离验证
    ocr._tls.last_rec_probs = fake_probs
    seen_in_other: list[np.ndarray | None] = []

    def _worker() -> None:
        seen_in_other.append(ocr.pop_last_rec_probs())

    t = threading.Thread(target=_worker)
    t.start()
    t.join()
    assert seen_in_other == [None]
    assert ocr.pop_last_rec_probs() is fake_probs


def test_lab_reranker_thin_sprite_overlays_postfx_wb_and_reset_invalidation(tmp_path: Path) -> None:
    """证伪测试（Finding 6 & 7）：细轮廓防渗黑 + 投保橙框/耐久/热键抗扰 + 强 PostFX 白平衡恢复 + reset 清负缓存。"""
    import cv2

    cfg = load_config()
    icons_dir = tmp_path / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)
    db = PriceDatabase(tmp_path / "lab_reset.db")
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))
    pipe.lab_reranker = AlignedLabReranker(icons_dir=icons_dir)

    # 先查询缺失图标 -> 绝不可永久负缓存
    missing_res = pipe.lab_reranker.score_candidates(
        np.full((64, 64, 3), 30, dtype=np.uint8), 1, 1, [("thin_tan", 1, 1)]
    )
    assert missing_res == {}

    # 随后写入 8px 细轮廓透明图标（黑 vs 沙色）并调用 reset()
    for uid, rgb in (("thin_black", (26, 28, 30, 255)), ("thin_tan", (190, 160, 108, 255))):
        im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        for y in range(18, 46):
            for x in range(28, 36):
                im.putpixel((x, y), rgb)
        im.save(icons_dir / f"{uid}.webp", format="WEBP")
    pipe.reset()

    # 构造 10 格带 +9 Lab-b 暖色 PostFX 与 +16 L* 提亮的整帧，测试 _estimate_frame_bg_wb 不坍塌为 (0,0)
    frame_lab = np.full((140, 700, 3), (66, 127, 137), dtype=np.uint8)
    frame_bgr = cv2.cvtColor(frame_lab, cv2.COLOR_LAB2BGR)
    cells = [GridCellBox(10 + i * 64, 20, 63, 63, 1, 1) for i in range(10)]
    wb_dl, wb_da, wb_db = pipe._estimate_frame_bg_wb(frame_bgr, cells)
    assert wb_db > 5.0 and wb_dl > 8.0, f"PostFX WB collapsed: {(wb_dl, wb_da, wb_db)}"

    # 在观测格上叠加 2px 投保橙框、左上快捷键 '4'、左下白字耐久 '40/40' 以及相同暖色 PostFX 偏移
    obs = np.full((64, 64, 3), (34, 36, 38), dtype=np.uint8)
    obs[18:46, 28:36] = (108, 160, 190)  # BGR tan
    obs_lab = cv2.cvtColor(obs, cv2.COLOR_BGR2LAB).astype(np.float32)
    obs_lab[:, :, 0] = np.clip(obs_lab[:, :, 0] + 15.0, 0.0, 255.0)
    obs_lab[:, :, 2] = np.clip(obs_lab[:, :, 2] + 9.0, 0.0, 255.0)
    obs = cv2.cvtColor(obs_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    # 2px 投保橙框 + 左上热键 + 左下耐久白字
    cv2.rectangle(obs, (0, 0), (63, 63), (30, 140, 235), 2)
    cv2.rectangle(obs, (2, 2), (14, 14), (220, 220, 220), -1)
    cv2.rectangle(obs, (3, 50), (28, 61), (235, 235, 235), -1)

    scores = pipe.lab_reranker.score_candidates(
        obs,
        1,
        1,
        [("thin_black", 1, 1), ("thin_tan", 1, 1)],
        wb_lab_offset=(wb_dl, wb_da, wb_db),
    )
    assert "thin_tan" in scores and "thin_black" in scores
    assert scores["thin_tan"].similarity > scores["thin_black"].similarity + 0.12


def test_price_db_reload_recomputes_when_toggling_fee_back_to_default(tmp_path: Path) -> None:
    """证伪测试（Finding 11）：flea_deduct_fee 从 True 切回 False 时 reload() 必须重算，绝不冻结旧扣费价！"""
    db = PriceDatabase(
        tmp_path / "fee_toggle.db",
        flea_deduct_fee=True,
    )
    it = ItemRecord(
        uid="test_fee_item",
        name="测试高价物",
        short_name="测试物",
        tags=["barter"],
        width=1,
        height=1,
        base_price=5_000,
        flea_avg24h=50_000,
        flea_last_low=48_000,
        flea_price=42_000,  # 模拟同步时写入的扣费净价
        trader_price_rub=10_000,
        best_price=42_000,
        best_source=PriceSource.FLEA,
    )
    db.save_sync_payload(
        SyncPayload(
            items=[it],
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at=1_700_000_000.0,
        ),
    )
    assert db.get("test_fee_item").best_price == 10_000
    now = datetime.now(UTC).isoformat()
    db.save_market_quotes([MarketQuote(it.uid, 40, 50_000, "band", now, now)])
    assert 10_000 < db.get("test_fee_item").best_price < 50_000  # type: ignore[union-attr]

    db.configure_pricing(flea_deduct_fee=False)
    reloaded = db.get("test_fee_item")
    assert reloaded is not None and reloaded.best_price == 50_000


def test_scroll_clipped_does_not_suppress_intact_bottom_row_1x1_strong_visual(tmp_path: Path) -> None:
    """证伪测试（Finding 8）：底行完整 1×1 格若视觉高度锁定 (0.88)，即使 OCR 误读成 2×1 简称也不得被 ambiguous_clipped 抹杀。"""
    cfg = load_config()
    db = PriceDatabase(tmp_path / "clip_safe.db")
    items = [
        ItemRecord(
            uid="rpk_mb_1x1",
            name="RPK-16 制退器",
            short_name="RPK-16 MB",
            tags=["mods"],
            width=1,
            height=1,
            best_price=15_000,
            best_source=PriceSource.FLEA,
        ),
        ItemRecord(
            uid="rpk_hg_2x1",
            name="RPK-16 护木",
            short_name="RPK-16",
            tags=["mods"],
            width=2,
            height=1,
            best_price=180_000,
            best_source=PriceSource.FLEA,
        ),
    ]
    db.save_sync_payload(
        SyncPayload(
            items=items,
            source_endpoint="test",
            usd_to_rub=150.0,
            eur_to_rub=165.0,
            synced_at=1_700_000_000.0,
        ),
    )
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=IconIndex({}), ocr=OcrEngine(enabled=False))
    pipe._active_cell_px = 63.0
    pipe._active_grid_regions = [(100, 100, 630, 630, 10, 10)]

    class _DummyDeep:
        enabled = True

        def embed_bgr_crops(self, crops: list[np.ndarray]) -> np.ndarray:
            return np.ones((len(crops), 4), dtype=np.float32)

        def score_any_uids_from_vec(self, _vec: np.ndarray, uids: list[str]) -> dict[str, float]:
            return {u: 0.15 for u in uids}

    res = pipe._try_recover_scroll_clipped_cell(
        cell=GridCellBox(100, 667, 63, 63, 1, 1),
        bgr_crop=np.full((63, 63, 3), 30, dtype=np.uint8),
        clean_ocr="RPK-16",
        norm_ocr_raw="rpk16",
        ocr_text="RPK-16",
        ocr_conf=0.90,
        has_cjk=False,
        matches=[(items[0], 85.0)],
        visual_score_map={"rpk_mb_1x1": 0.88},
        q_embs=None,
        d_idx=_DummyDeep(),  # type: ignore[arg-type]
    )
    assert res is None
