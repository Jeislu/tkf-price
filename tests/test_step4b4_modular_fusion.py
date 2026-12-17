"""Step 4B-4 独立模块单测与红队证伪回归测试：
precision_guards / inspect_graph / fusion_matcher / 价格感知拒识 / 配置热重载 / 并发锁 / 排列无关 AURC。
"""

from __future__ import annotations

import importlib.util
import random
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tkf_price.config import TierConfig, VisionConfig, load_config
from tkf_price.data.icon_index import IconIndex, VisualCandidate
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import GridCellBox, ItemRecord, PriceSource
from tkf_price.vision.ctc_scorer import CtcScoreResult, HybridCtcScorer
from tkf_price.vision.fusion_matcher import (
    CALIBRATION_FEATURE_NAMES,
    DEFAULT_CALIBRATED_WEIGHTS,
    FusionMatcher,
)
from tkf_price.vision.inspect_graph import (
    compute_mod_graph_bonus,
    expand_compatible_calibers,
    extract_calibers,
    recall_mod_candidates,
    resolve_weapon_mod_scope,
)
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline
from tkf_price.vision.precision_guards import (
    build_clone_filter_sets,
    fails_hard_candidate_guard,
    is_armband_slot_header,
    is_dead_clone_candidate,
    is_dogtag_1x1_player_id_guard,
    is_dogtag_2x1_slot_ocr,
    is_pure_visual_high_value_blocked,
    is_top_edge_short_english_clipped,
    normalize_legacy_shortname,
)


def _mk_vc(
    uid: str,
    score: float,
    *,
    has_twin: bool = False,
    twin_uids: tuple[str, ...] = (),
) -> VisualCandidate:
    return VisualCandidate(
        uid=uid,
        score=score,
        color_score=score,
        edge_score=score,
        rotated=False,
        has_visual_twin=has_twin,
        twin_uids=twin_uids,
    )


def _mk_payload(
    items: list[ItemRecord],
    *,
    weapon_legal_mods: dict[str, tuple[list[str], list[str]]] | None = None,
) -> SyncPayload:
    return SyncPayload(
        items=items,
        source_endpoint="unit-test",
        usd_to_rub=150.0,
        eur_to_rub=165.0,
        synced_at="2026-12-03T00:00:00Z",
        weapon_legal_mods=weapon_legal_mods or {},
    )


def _mk_item(
    uid: str,
    name: str,
    short_name: str,
    price: int,
    *,
    tags: list[str] | None = None,
    width: int = 1,
    height: int = 1,
    flea_price: int | None = None,
    en_name: str = "",
    en_short_name: str = "",
) -> ItemRecord:
    fp = price if flea_price is None else flea_price
    return ItemRecord(
        uid=uid,
        name=name,
        short_name=short_name,
        en_name=en_name or name,
        en_short_name=en_short_name or short_name,
        tags=list(tags) if tags is not None else ["barter"],
        slots=width * height,
        width=width,
        height=height,
        flea_price=fp,
        trader_price_rub=max(0, price // 2),
        base_price=max(0, price // 3),
        best_price=price,
        best_source=PriceSource.FLEA if fp > 0 else PriceSource.TRADER,
    )


def test_precision_guards_single_cjk_noise_ocr_high_value_and_1char_ammo(tmp_path: Path) -> None:
    """验证单字中文拦截、标点/单字/矛盾 OCR 无法绕过纯视觉高价护栏，且 'P' 规范单字母弹药不被误杀。"""
    green_card = _mk_item("gc", "实验室钥匙卡（绿）", "绿卡", 899_999, tags=["keys"])
    water = _mk_item("wat", "瓶装水", "水", 18_000, tags=["provisions"])
    ammo_p = _mk_item("p_ammo", "9x18mm PM P gzh", "P", 120, tags=["ammo"])

    # 单字「卡」严禁子串命中 90 万「绿卡」
    assert fails_hard_candidate_guard(
        item=green_card,
        text_score=100.0,
        area_cells=1,
        norm_ocr_raw="卡",
        has_cjk=True,
        observed_ammo_stack=0,
        global_exact_major=[],
        v_score=0.92,
        det_comb=0.92,
        abs_c=0.80,
        has_abs_c=True,
        has_exact_in_matches=True,
        is_promoted_prefix=False,
        visual_cands=[],
    )
    # 真正完整单字简称「水」（1.8万）允许放行
    assert not fails_hard_candidate_guard(
        item=water,
        text_score=100.0,
        area_cells=1,
        norm_ocr_raw="水",
        has_cjk=True,
        observed_ammo_stack=0,
        global_exact_major=[],
        v_score=0.85,
        det_comb=0.85,
        abs_c=0.80,
        has_abs_c=True,
        has_exact_in_matches=True,
        is_promoted_prefix=False,
        visual_cands=[],
    )
    # 规范单字母弹药 "9 p gzh" -> "P" 精确匹配 (text_score=100.0) 不被误杀
    db = PriceDatabase(tmp_path / "pg.db")
    db.save_sync_payload(_mk_payload([ammo_p]))
    norm_p = normalize_legacy_shortname(
        cell=GridCellBox(0, 0, 63, 63, 1, 1),
        raw_stripped="9 p gzh",
        top_visual_item=ammo_p,
        top_visual_score=0.80,
        db=db,
        icon_index=IconIndex({}),
        bgr_crop=np.zeros((63, 63, 3), dtype=np.uint8),
    )
    assert norm_p == "P"
    assert not fails_hard_candidate_guard(
        item=ammo_p,
        text_score=100.0,
        area_cells=1,
        norm_ocr_raw="p",
        has_cjk=False,
        observed_ammo_stack=0,
        global_exact_major=[],
        v_score=0.80,
        det_comb=0.80,
        abs_c=0.5,
        has_abs_c=False,
        has_exact_in_matches=True,
        is_promoted_prefix=False,
        visual_cands=[],
    )

    # 红队证伪：空文本、标点 ">"、单字噪点 "t"、失败矛盾文本 "M4A1" 均不可绕过高价枪管护栏！
    barrel_hi = _mk_item("m870_b", "M870 508mm 枪管", "M870 508", 110_000, tags=["mods"], width=3, height=1)
    top1 = _mk_vc("m870_b", 0.894)
    for bad_ocr in ("", ">", "t", "M4A1", "..."):
        assert is_pure_visual_high_value_blocked(barrel_hi, top1, margin=0.14, ocr_text=bad_ocr)
    # 真正匹配简称子串 "M870" 时允许放行
    assert not is_pure_visual_high_value_blocked(barrel_hi, top1, margin=0.14, ocr_text="M870")

    # 非易混大件（25万杂物）不被误杀
    gpu = _mk_item("gpu", "显卡", "显卡", 250_000, tags=["barter"], width=2, height=1)
    assert not is_pure_visual_high_value_blocked(gpu, top1, margin=0.14, ocr_text="")


def test_precision_guards_dead_clones_and_slot_rules() -> None:
    """无标签活动克隆与 <=1000₽ 过时弹药盒重复项必须被确定性淘汰，槽位护栏独立生效。"""
    u_real = _mk_item("u_real", "加密U盘", "U盘", 24_662, tags=["barter"])
    u_clone = _mk_item("u_clone", "加密U盘", "U盘", 100_000, tags=[])
    ammo_real = _mk_item("ab_real", "5.45x39mm US弹药包", "US", 9_893, tags=["ammoBox"], flea_price=9_893)
    ammo_dead = _mk_item("ab_dead", "5.45x39mm US弹药包", "US", 450, tags=["ammoBox"], flea_price=0)

    sets = build_clone_filter_sets(
        [(u_real, 100.0), (u_clone, 100.0), (ammo_real, 100.0), (ammo_dead, 100.0)]
    )
    assert is_dead_clone_candidate(u_clone, tradable_names=sets[0], tagged_canonical_names=sets[1], tradable_en_shorts=sets[2], valued_ammo_box_names=sets[3])
    assert not is_dead_clone_candidate(u_real, tradable_names=sets[0], tagged_canonical_names=sets[1], tradable_en_shorts=sets[2], valued_ammo_box_names=sets[3])
    assert is_dead_clone_candidate(ammo_dead, tradable_names=sets[0], tagged_canonical_names=sets[1], tradable_en_shorts=sets[2], valued_ammo_box_names=sets[3])
    assert not is_dead_clone_candidate(ammo_real, tradable_names=sets[0], tagged_canonical_names=sets[1], tradable_en_shorts=sets[2], valued_ammo_box_names=sets[3])

    assert is_dogtag_2x1_slot_ocr(GridCellBox(0, 0, 126, 63, 2, 1), "usec")
    dogtag = _mk_item("dt", "USEC狗牌", "狗牌", 15_000, tags=["barter"], en_name="USEC Dogtag")
    assert is_dogtag_1x1_player_id_guard(GridCellBox(0, 0, 63, 63, 1, 1), "player99", dogtag, 0.80)
    assert is_armband_slot_header("臂带")
    assert not is_armband_slot_header("背包")
    assert is_top_edge_short_english_clipped(GridCellBox(100, 12, 126, 63, 2, 1), 1080, "BA")


def test_inspect_graph_scope_caliber_and_default_preset_prior(tmp_path: Path) -> None:
    """inspect_graph 口径兼容扩展、武器合法配件图谱与 defaultPreset 原厂先验独立可测。"""
    cals = extract_calibers("SIG MCX .300 Blackout 突击步枪")
    assert ".300" in cals
    assert "5.56x45" in expand_compatible_calibers(cals, is_magazine=True)

    gun = _mk_item("mcx_gun", "SIG MCX .300 Blackout 步枪", "MCX", 70_000, tags=["gun"], width=4, height=2)
    mod_factory = _mk_item("mod_sig_lsha", "MCX SIG LSHA 护木 .300", "LSHA", 22_000, tags=["mods"])
    mod_other = _mk_item("mod_mpx_lsha", "MPX 9x19 护木", "LSHA", 48_000, tags=["mods"])
    mod_illegal = _mk_item("mod_ak", "AK 7.62x39 枪托", "LSHA", 35_000, tags=["mods"])

    db = PriceDatabase(tmp_path / "ig.db")
    db.save_sync_payload(
        _mk_payload(
            [gun, mod_factory, mod_other, mod_illegal],
            weapon_legal_mods={gun.uid: ([mod_factory.uid, mod_other.uid], [mod_factory.uid])},
        )
    )
    all_mod_uids = (mod_factory.uid, mod_other.uid, mod_illegal.uid)
    scoped_uids, scoped_items, default_set = resolve_weapon_mod_scope(db, gun, all_mod_uids)
    assert set(scoped_uids) == {mod_factory.uid, mod_other.uid}
    assert mod_illegal.uid not in scoped_uids
    assert default_set == frozenset({mod_factory.uid})

    shortlist, _ = recall_mod_candidates(
        db=db,
        ocr_text="LSHA",
        mod_uids=scoped_uids,
        mod_items_all=scoped_items,
        weapon_tokens={"mcx", "sig"},
        has_q_vec=True,
        default_mod_set=default_set,
    )
    assert any(it.uid == mod_factory.uid for it, _ in shortlist)

    b_factory = compute_mod_graph_bonus(
        item=mod_factory,
        ocr_text="LSHA",
        weapon_calibers=cals,
        weapon_tokens={"mcx", "sig"},
        default_mod_set=default_set,
        exact_short_count=2,
    )
    b_other = compute_mod_graph_bonus(
        item=mod_other,
        ocr_text="LSHA",
        weapon_calibers=cals,
        weapon_tokens={"mcx", "sig"},
        default_mod_set=default_set,
        exact_short_count=2,
    )
    assert b_factory > b_other


def test_fusion_matcher_calibration_probes_and_all_three_rejection_modes(tmp_path: Path) -> None:
    """红队加强单测：
    1) 校验校准探针（weak<0.62、zero_margin_tie<0.86、log_price_risk 负权）；
    2) 分别精确验证 price_consistent_safe、ambiguous_twin、ctc_ambiguous、price_ambiguous（含高档 2.0x 跨档）；
    3) 验证中文枪管尺寸矛盾惩罚生效。
    """
    price_idx = CALIBRATION_FEATURE_NAMES.index("log_price_risk")
    assert DEFAULT_CALIBRATED_WEIGHTS.weights[price_idx] < 0.0

    p_weak = DEFAULT_CALIBRATED_WEIGHTS.predict_proba(
        (0.55, 0.05, 0.55, 0.05, 0.78, 0.78, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    )
    p_zero_tie = DEFAULT_CALIBRATED_WEIGHTS.predict_proba(
        (0.70, 0.0, 0.70, 0.0, 0.90, 0.90, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    )
    p_clean = DEFAULT_CALIBRATED_WEIGHTS.predict_proba(
        (0.90, 0.30, 0.84, 0.20, 0.98, 0.98, 1.0, 1.0, 0.05, 0.85, 0.0, 0.5)
    )
    assert 0.005 <= p_weak < 0.62
    assert p_zero_tie < 0.86
    assert 0.95 <= p_clean <= 0.995

    v_blue_a = _mk_item("ba", "战术握把（黑）", "RVG", 45_000, tags=["mods"])
    v_blue_b = _mk_item("bb", "战术握把（沙）", "RVG", 48_000, tags=["mods"])
    twin_hi = _mk_item("th", "海岸线保险箱钥匙A", "保险箱", 90_000, tags=["keys"])
    twin_lo = _mk_item("tl", "海岸线保险箱钥匙B", "保险箱", 10_000, tags=["keys"])
    k306 = _mk_item("k306", "疗养院东楼306钥匙", "东306", 25_000, tags=["keys"])
    k308 = _mk_item("k308", "疗养院东楼308钥匙", "东308", 280_000, tags=["keys"])
    red_a = _mk_item("ra", "高档配件A", "XMOD", 800_000, tags=["mods"])
    purp_b = _mk_item("pb", "高档配件B", "XMODB", 400_000, tags=["mods"])
    barrel_18 = _mk_item("b18", "18 英寸 AR-10 枪管", "AR-10 18", 40_000, tags=["mods"], en_name="18 inch AR-10 barrel")

    db = PriceDatabase(tmp_path / "fm.db")
    db.save_sync_payload(
        _mk_payload([v_blue_a, v_blue_b, twin_hi, twin_lo, k306, k308, red_a, purp_b, barrel_18])
    )
    matcher = FusionMatcher(db=db, vision_cfg=VisionConfig(), tier_cfg=TierConfig())
    cell = GridCellBox(100, 100, 63, 63, 1, 1)

    # 1) ±10% 同档安全放行
    matches_a = [(v_blue_a, 100.0), (v_blue_b, 100.0)]
    scored_a = matcher.score_candidates(
        cell=cell, matches=matches_a, visual_cands=[_mk_vc("ba", 0.84), _mk_vc("bb", 0.835)],
        visual_score_map={"ba": 0.84, "bb": 0.835},
        det_vis_map={"ba": (0.84, 0.84, 0.84), "bb": (0.835, 0.835, 0.835)},
        abs_col_map={"ba": 0.80, "bb": 0.795}, bg_bonus_map={}, ctc_bonus_map={},
        lab_res_map={}, lab_bonus_map={}, promoted_prefix_uids=set(), ctc_boosted_uids=set(),
        clean_ocr="RVG", raw_stripped="RVG", norm_ocr_raw="rvg", ocr_conf=0.96, has_cjk=False,
        observed_ammo_stack=0, global_exact_major=[], exact_tie_count=2, has_exact_in_matches=True,
    )
    dec_a = matcher.evaluate_price_aware_decision(
        cell=cell, scored_cands=scored_a, matches=matches_a, visual_cands=[],
        visual_score_map={"ba": 0.84, "bb": 0.835},
        det_vis_map={"ba": (0.84, 0.84, 0.84), "bb": (0.835, 0.835, 0.835)},
        abs_col_map={"ba": 0.80, "bb": 0.795}, lab_res_map={}, promoted_prefix_uids=set(),
        ctc_res=None, dim_uids=["ba", "bb"], raw_stripped="RVG", ocr_conf=0.96, exact_tie_count=2,
    )
    assert dec_a is not None and dec_a.price_consistent_safe is True and dec_a.matched_via == "icon+ocr"
    assert not dec_a.variant_uncertain
    wearables = [replace(c, item=replace(c.item, tags=["wearable"])) for c in scored_a]
    gear = matcher.evaluate_price_aware_decision(
        cell=cell, scored_cands=wearables, matches=[(c.item, 100.0) for c in wearables], visual_cands=[],
        visual_score_map={"ba": 0.84, "bb": 0.835}, det_vis_map={}, abs_col_map={}, lab_res_map={},
        promoted_prefix_uids=set(), ctc_res=None, dim_uids=["ba", "bb"], raw_stripped="RVG",
        ocr_conf=0.96, exact_tie_count=2,
    )
    assert gear is not None and gear.variant_uncertain and gear.item is not None

    # 2) 精确验证 ambiguous_twin（同简称视觉不可分，9× 价差）
    matches_t = [(twin_hi, 100.0), (twin_lo, 100.0)]
    scored_t = matcher.score_candidates(
        cell=cell, matches=matches_t, visual_cands=[_mk_vc("th", 0.85, has_twin=True, twin_uids=("th", "tl"))],
        visual_score_map={"th": 0.85, "tl": 0.85},
        det_vis_map={"th": (0.85, 0.85, 0.85), "tl": (0.85, 0.85, 0.85)},
        abs_col_map={"th": 0.80, "tl": 0.80}, bg_bonus_map={}, ctc_bonus_map={},
        lab_res_map={}, lab_bonus_map={}, promoted_prefix_uids=set(), ctc_boosted_uids=set(),
        clean_ocr="保险箱", raw_stripped="保险箱", norm_ocr_raw="保险箱", ocr_conf=0.96, has_cjk=True,
        observed_ammo_stack=0, global_exact_major=[], exact_tie_count=2, has_exact_in_matches=True,
    )
    dec_t = matcher.evaluate_price_aware_decision(
        cell=cell, scored_cands=scored_t, matches=matches_t, visual_cands=[],
        visual_score_map={"th": 0.85, "tl": 0.85},
        det_vis_map={"th": (0.85, 0.85, 0.85), "tl": (0.85, 0.85, 0.85)},
        abs_col_map={"th": 0.80, "tl": 0.80}, lab_res_map={}, promoted_prefix_uids=set(),
        ctc_res=None, dim_uids=["th", "tl"], raw_stripped="保险箱", ocr_conf=0.96, exact_tie_count=2,
    )
    assert dec_t is not None and dec_t.item is None and dec_t.matched_via == "ambiguous_twin"

    # 3) 精确验证 ctc_ambiguous（同模孪生编号钥匙 东306 vs 东308，CTC margin < 0.95）
    ctc_amb = CtcScoreResult(
        best_short_name="东306", best_logp=-1.2, second_short_name="东308",
        second_logp=-1.7, margin=0.5, has_runner_up=True,
        uid_logp={"k306": -1.2, "k308": -1.7},
    )
    scored_k = matcher.score_candidates(
        cell=cell, matches=[(k306, 100.0)],
        visual_cands=[_mk_vc("k306", 0.90, has_twin=True, twin_uids=("k306", "k308"))],
        visual_score_map={"k306": 0.90, "k308": 0.90}, det_vis_map={}, abs_col_map={},
        bg_bonus_map={}, ctc_bonus_map={}, lab_res_map={}, lab_bonus_map={},
        promoted_prefix_uids=set(), ctc_boosted_uids=set(),
        clean_ocr="东306", raw_stripped="东306", norm_ocr_raw="东306", ocr_conf=0.92, has_cjk=True,
        observed_ammo_stack=0, global_exact_major=[], exact_tie_count=1, has_exact_in_matches=True,
    )
    dec_k = matcher.evaluate_price_aware_decision(
        cell=cell, scored_cands=scored_k, matches=[(k306, 100.0)],
        visual_cands=[_mk_vc("k306", 0.90, has_twin=True, twin_uids=("k306", "k308"))],
        visual_score_map={"k306": 0.90, "k308": 0.90}, det_vis_map={}, abs_col_map={},
        lab_res_map={}, promoted_prefix_uids=set(), ctc_res=ctc_amb,
        dim_uids=["k306", "k308"], raw_stripped="东306", ocr_conf=0.92, exact_tie_count=1,
    )
    assert dec_k is not None and dec_k.item is None and dec_k.matched_via == "ctc_ambiguous"

    # 4) 精确验证对称 price_ambiguous（高档 80万红 vs 40万紫 = 2.0× 跨档，双向均拦截！）
    for first_it, second_it in ((red_a, purp_b), (purp_b, red_a)):
        m_p = [(first_it, 100.0), (second_it, 98.0)]
        vmap = {first_it.uid: 0.80, second_it.uid: 0.79}
        dmap = {first_it.uid: (0.80, 0.80, 0.80), second_it.uid: (0.79, 0.79, 0.79)}
        sc_p = matcher.score_candidates(
            cell=cell, matches=m_p, visual_cands=[_mk_vc(first_it.uid, 0.80), _mk_vc(second_it.uid, 0.79)],
            visual_score_map=vmap, det_vis_map=dmap, abs_col_map={first_it.uid: 0.78, second_it.uid: 0.77},
            bg_bonus_map={}, ctc_bonus_map={}, lab_res_map={}, lab_bonus_map={},
            promoted_prefix_uids=set(), ctc_boosted_uids=set(),
            clean_ocr="XMOD", raw_stripped="XMOD", norm_ocr_raw="xmod", ocr_conf=0.95, has_cjk=False,
            observed_ammo_stack=0, global_exact_major=[], exact_tie_count=2, has_exact_in_matches=True,
        )
        dec_p = matcher.evaluate_price_aware_decision(
            cell=cell, scored_cands=sc_p, matches=m_p, visual_cands=[],
            visual_score_map=vmap, det_vis_map=dmap, abs_col_map={first_it.uid: 0.78, second_it.uid: 0.77},
            lab_res_map={}, promoted_prefix_uids=set(), ctc_res=None,
            dim_uids=[red_a.uid, purp_b.uid], raw_stripped="XMOD", ocr_conf=0.95, exact_tie_count=2,
        )
        assert dec_p is not None and dec_p.item is None and dec_p.matched_via == "price_ambiguous"

    # 5) 中文枪管尺寸数字矛盾惩罚生效（不再是死代码）
    sc_b = matcher.score_candidates(
        cell=cell, matches=[(barrel_18, 86.0)], visual_cands=[_mk_vc("b18", 0.75)],
        visual_score_map={"b18": 0.75}, det_vis_map={}, abs_col_map={},
        bg_bonus_map={}, ctc_bonus_map={}, lab_res_map={}, lab_bonus_map={},
        promoted_prefix_uids=set(), ctc_boosted_uids=set(),
        clean_ocr="AR 10.3", raw_stripped="AR 10.3", norm_ocr_raw="ar103",
        ocr_conf=0.88, has_cjk=False, observed_ammo_stack=0, global_exact_major=[],
        exact_tie_count=0, has_exact_in_matches=False,
    )
    assert len(sc_b) == 1 and sc_b[0].features.num_penalty == 0.16


def test_config_hot_reload_sync_floor_and_ctc_thread_safety(tmp_path: Path) -> None:
    """验证热重载配置原子同步到 FusionMatcher/WeaponInspector、low_confidence_floor 真实生效及 CTC 并发安全。"""
    it = _mk_item("med1", "AI-2 急救包", "AI-2", 14_000, tags=["meds"])
    db = PriceDatabase(tmp_path / "cfg_eff.db")
    db.save_sync_payload(_mk_payload([it]))
    idx = IconIndex({})
    cell = GridCellBox(50, 50, 63, 63, 1, 1)

    cfg = load_config()
    pipe = HybridVisionPipeline(cfg=cfg, db=db, icon_index=idx, ocr=OcrEngine(enabled=False))

    # 热重载替换 pipeline.cfg -> 必须原子同步 fusion_matcher 与 weapon_inspector
    new_cfg = load_config()
    new_cfg.vision.fused_confidence = 0.92
    new_cfg.vision.low_confidence_floor = 0.85
    new_cfg.display.tiers.purple_min = 250_000
    pipe.cfg = new_cfg
    assert pipe.fusion_matcher.vision_cfg is new_cfg.vision
    assert pipe.fusion_matcher.tier_cfg is new_cfg.display.tiers
    assert pipe.weapon_inspector.fused_confidence == 0.92
    assert pipe.weapon_inspector.low_confidence_floor == 0.85

    # 纯视觉 0.82 低于新 fused_confidence=0.92 -> 必须标记低置信度
    rec = pipe._fallback_visual_decision(cell, [_mk_vc("med1", 0.82)], "", 0.0)
    assert rec.is_low_confidence is True

    # FusionMatcher 在 calibrated_conf < low_confidence_floor=0.85 时必须返回 None（不再被 exact_short 0.76 绕过！）
    sc = pipe.fusion_matcher.score_candidates(
        cell=cell, matches=[(it, 100.0)], visual_cands=[_mk_vc("med1", 0.40), _mk_vc("other", 0.40)],
        visual_score_map={"med1": 0.40}, det_vis_map={}, abs_col_map={},
        bg_bonus_map={}, ctc_bonus_map={}, lab_res_map={}, lab_bonus_map={},
        promoted_prefix_uids=set(), ctc_boosted_uids=set(),
        clean_ocr="AI-2", raw_stripped="AI-2", norm_ocr_raw="ai2", ocr_conf=0.72, has_cjk=False,
        observed_ammo_stack=0, global_exact_major=[], exact_tie_count=2, has_exact_in_matches=True,
    )
    dec_drop = pipe.fusion_matcher.evaluate_price_aware_decision(
        cell=cell, scored_cands=sc, matches=[(it, 100.0)],
        visual_cands=[_mk_vc("med1", 0.40), _mk_vc("other", 0.40)],
        visual_score_map={"med1": 0.40}, det_vis_map={}, abs_col_map={},
        lab_res_map={}, promoted_prefix_uids=set(), ctc_res=None,
        dim_uids=["med1"], raw_stripped="AI-2", ocr_conf=0.72, exact_tie_count=2,
    )
    assert dec_drop is None

    # 多线程并发调用 _get_ctc_scorer 绝不可在慢构造期间返回 None
    class _FakeOcr:
        enabled = True

        def get_rec_vocab(self) -> list[str]:
            return ["blank", "A", "I", "-", "2"]

    class _SlowCtc(HybridCtcScorer):
        def __init__(self, db: PriceDatabase, ocr_vocab: list[str]) -> None:
            time.sleep(0.05)
            super().__init__(db, ocr_vocab)

    pipe_ctc = HybridVisionPipeline(cfg=load_config(), db=db, icon_index=idx, ocr=_FakeOcr())  # type: ignore[arg-type]
    out_scorers: list[object] = []

    def _worker() -> None:
        out_scorers.append(pipe_ctc._get_ctc_scorer())

    with patch("tkf_price.vision.pipeline.HybridCtcScorer", _SlowCtc):
        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        time.sleep(0.01)
        t2.start()
        t1.join()
        t2.join()
    assert len(out_scorers) == 2
    assert out_scorers[0] is not None and out_scorers[0] is out_scorers[1]
    assert isinstance(out_scorers[0], HybridCtcScorer)
    assert out_scorers[0].ocr_vocab == ("blank", "A", "I", "-", "2")


def test_risk_coverage_tie_permutation_invariance() -> None:
    """验证 compute_risk_coverage 在大量 0.995 同分样本下严格排列无关（50 次随机洗牌 std==0）。"""
    scorer_path = Path(__file__).resolve().parents[1] / "scripts" / "auto_gt_scorer.py"
    spec = importlib.util.spec_from_file_location("auto_gt_scorer_mod", scorer_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    compute_risk_coverage = mod.compute_risk_coverage

    pairs = [(0.995, False)] * 40 + [(0.995, True)] * 3 + [(0.85, False)] * 15 + [(0.70, True)] * 2
    aurcs = []
    rng = random.Random(42)
    for _ in range(50):
        shuf = list(pairs)
        rng.shuffle(shuf)
        aurcs.append(compute_risk_coverage(shuf)["aurc"])
    assert max(aurcs) == min(aurcs)
