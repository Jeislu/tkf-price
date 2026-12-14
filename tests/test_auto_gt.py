"""Step 4B-0 自动化真值集生成、价格导向评分器与回归门禁单元测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import ItemRecord, PriceSource

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from auto_gt_scorer import (  # noqa: E402
    bbox_iou,
    compare_reports,
    compute_risk_coverage,
    greedy_iou_match,
    score_report,
    wilson_ci,
)
from auto_gt_synth import SyntheticTarkovGenerator  # noqa: E402


def _make_dummy_db_and_icons(tmp_path: Path) -> tuple[PriceDatabase, Path]:
    icons_dir = tmp_path / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)
    items = [
        ItemRecord(
            uid="item_red_1",
            name="LEDX皮肤透照仪",
            short_name="LEDX",
            en_name="LEDX Skin Transilluminator",
            en_short_name="LEDX",
            tags=["barter"],
            slots=1,
            width=1,
            height=1,
            trader_price_rub=950_000,
            best_price=950_000,
            best_source=PriceSource.FLEA,
            background_color="violet",
        ),
        ItemRecord(
            uid="item_mag_tall",
            name="G36 5.56x45 30发弹匣",
            short_name="G36",
            en_name="HK G36 5.56x45 30-round magazine",
            en_short_name="G36",
            tags=["mods"],
            slots=2,
            width=1,
            height=2,
            trader_price_rub=24_000,
            best_price=24_000,
            best_source=PriceSource.FLEA,
            background_color="blue",
        ),
        ItemRecord(
            uid="item_ammo_1",
            name="5.45x39毫米 BS gs",
            short_name="BS",
            en_name="5.45x39mm BS gs",
            en_short_name="BS",
            tags=["ammo"],
            slots=1,
            width=1,
            height=1,
            stack_max_size=60,
            trader_price_rub=1_800,
            best_price=1_800,
            best_source=PriceSource.FLEA,
            background_color="yellow",
        ),
        ItemRecord(
            uid="item_cheap_1",
            name="螺栓",
            short_name="螺栓",
            en_name="Screw nuts",
            en_short_name="螺栓",
            tags=["barter"],
            slots=1,
            width=1,
            height=1,
            trader_price_rub=12_000,
            best_price=12_000,
            best_source=PriceSource.FLEA,
            background_color="default",
        ),
    ]
    colors = [
        (220, 60, 60, 255),
        (70, 90, 120, 255),
        (190, 160, 70, 255),
        (130, 130, 130, 255),
    ]
    for it, col in zip(items, colors, strict=True):
        im = Image.new("RGBA", (it.width * 64, it.height * 64), (0, 0, 0, 0))
        for y in range(8, im.height - 8):
            for x in range(8, im.width - 8):
                im.putpixel((x, y), col)
        im.save(icons_dir / f"{it.uid}.webp", format="WEBP")

    db = PriceDatabase(tmp_path / "synth_test.db")
    db.save_sync_payload(
        SyncPayload(
            items=items,
            source_endpoint="test",
            usd_to_rub=120.0,
            eur_to_rub=130.0,
            synced_at=1_700_000_000.0,
        )
    )
    return db, icons_dir


def test_synthetic_gt_generator_positive_clipped_and_negative(tmp_path: Path) -> None:
    """验证合成真值集生成器的正向格、紧致 shortname_bbox、滚动截半标记与负样本帧。"""
    db, icons_dir = _make_dummy_db_and_icons(tmp_path)
    gen = SyntheticTarkovGenerator(db=db, icons_dir=icons_dir, icon_index=None)

    pos_img = tmp_path / "pos.png"
    pos_gt = tmp_path / "pos.json"
    gt = gen.generate_case("pos.png", "1080p_core_stash", "dev", 42, pos_img, pos_gt)
    assert pos_img.exists() and pos_gt.exists()
    assert gt["is_negative"] is False
    assert gt["resolution"] == [1920, 1080]
    assert len(gt["items"]) > 10
    for item in gt["items"]:
        bx, by, bw, bh = item["bbox"]
        assert bw > 0 and bh > 0
        sb = item["shortname_bbox"]
        if sb is not None:
            sx, sy, sw, sh = sb
            assert sx >= bx and sy >= by
            assert sx + sw <= bx + bw and sy + sh <= by + bh

    clip_img = tmp_path / "clip.png"
    clip_gt = tmp_path / "clip.json"
    gt_clip = gen.generate_case("clip.png", "scroll_clipped_edges", "dev", 99, clip_img, clip_gt)
    assert any(it["clipped_edge"] in ("top", "bottom") for it in gt_clip["items"])

    neg_img = tmp_path / "neg.png"
    neg_gt = tmp_path / "neg.json"
    gt_neg = gen.generate_case(
        "neg.png", "negative_non_inventory", "dev", 77, neg_img, neg_gt, subkind_override="flea_market"
    )
    assert gt_neg["is_negative"] is True
    assert gt_neg["items"] == []
    assert json.loads(neg_gt.read_text(encoding="utf-8"))["subkind"] == "flea_market"


def test_price_scorer_p0_wilson_aurc_and_regression_gate() -> None:
    """验证价格导向评分器对精确匹配、P0 5×灾难错价、高价幽灵、负样本误报、真双胞胎抑制与 CI 门禁的数学正确性。"""
    assert abs(bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0) < 1e-6
    assert bbox_iou([0, 0, 10, 10], [20, 20, 10, 10]) == 0.0
    lo, hi = wilson_ci(0, 100)
    assert lo == 0.0 and 0.02 < hi < 0.05

    matches, un_p, un_g = greedy_iou_match(
        [{"x": 0, "y": 0, "w": 63, "h": 63}, {"x": 200, "y": 200, "w": 63, "h": 63}],
        [{"bbox": [1, 1, 63, 63]}],
        iou_thresh=0.45,
    )
    assert len(matches) == 1 and un_p == [1] and un_g == []

    # Risk-Coverage：高置信正确、低置信错误 -> AURC 显著低于总错误率
    rc = compute_risk_coverage([(0.95, False), (0.90, False), (0.85, False), (0.55, True)])
    assert rc["risk_at_coverage"]["50%"] == 0.0
    assert rc["risk_at_coverage"]["100%"] == 0.25
    assert rc["aurc"] < 0.10

    gt_by_case = {
        "case_pos.png": {
            "case_name": "case_pos.png",
            "scenario": "1080p_core_stash",
            "resolution": [1920, 1080],
            "is_negative": False,
            "items": [
                {
                    "bbox": [100, 100, 63, 63],
                    "cols": 1,
                    "rows": 1,
                    "uid": "ledx",
                    "name": "LEDX",
                    "short_name": "LEDX",
                    "stack": 1,
                    "unit_price": 900_000,
                    "total_price": 900_000,
                    "tier": "red",
                    "acceptable_price_uids": ["ledx"],
                    "acceptable_unit_price_range": [810_000, 990_000],
                    "acceptable_total_price_range": [810_000, 990_000],
                    "occluded_frac": 0.0,
                    "clipped_edge": "none",
                    "is_ambiguous_twin": False,
                },
                {
                    "bbox": [200, 100, 63, 63],
                    "cols": 1,
                    "rows": 1,
                    "uid": "cheap_key",
                    "name": "廉价钥匙",
                    "short_name": "钥匙A",
                    "stack": 1,
                    "unit_price": 10_000,
                    "total_price": 10_000,
                    "tier": "white",
                    "acceptable_price_uids": ["cheap_key"],
                    "acceptable_unit_price_range": [9_000, 11_000],
                    "acceptable_total_price_range": [9_000, 11_000],
                    "occluded_frac": 0.0,
                    "clipped_edge": "none",
                    "is_ambiguous_twin": False,
                },
                {
                    "bbox": [300, 100, 63, 63],
                    "cols": 1,
                    "rows": 1,
                    "uid": "twin_key",
                    "name": "双胞胎钥匙",
                    "short_name": "保险箱",
                    "stack": 1,
                    "unit_price": 300_000,
                    "total_price": 300_000,
                    "tier": "red",
                    "acceptable_price_uids": ["twin_key"],
                    "acceptable_unit_price_range": [270_000, 330_000],
                    "acceptable_total_price_range": [270_000, 330_000],
                    "occluded_frac": 0.0,
                    "clipped_edge": "none",
                    "is_ambiguous_twin": True,
                },
            ],
        },
        "case_neg.png": {
            "case_name": "case_neg.png",
            "scenario": "negative_non_inventory",
            "resolution": [1920, 1080],
            "is_negative": True,
            "items": [],
        },
    }

    # 基线：LEDX 正确 + 廉价钥匙正确 + 真双胞胎干净抑制 + 负样本 0 误报
    base_eval = {
        "cases": {
            "case_pos.png": {
                "state_det": [True, True],
                "elapsed_ms": 1200.0,
                "stage_ms": {"yolo": 40.0},
                "circuit_breakers": {},
                "items_e2e": [
                    {
                        "x": 100, "y": 100, "w": 63, "h": 63, "cols": 1, "rows": 1,
                        "uid": "ledx", "short_name": "LEDX", "unit_price": 900_000,
                        "total_price": 900_000, "stack": 1, "tier": "red", "conf": 0.96, "tagged": True,
                    },
                    {
                        "x": 200, "y": 100, "w": 63, "h": 63, "cols": 1, "rows": 1,
                        "uid": "cheap_key", "short_name": "钥匙A", "unit_price": 10_000,
                        "total_price": 10_000, "stack": 1, "tier": "white", "conf": 0.92, "tagged": True,
                    },
                ],
                "items": [],
            },
            "case_neg.png": {"state_det": [False, False], "items_e2e": [], "items": []},
        }
    }
    base_score = score_report(base_eval, gt_by_case, use_e2e_predictions=True)
    assert base_score["primary"]["displayed_price_error_rate"] == 0.0
    assert base_score["primary"]["p0_error_count"] == 0
    assert base_score["primary"]["coverage"] == 1.0  # 真双胞胎抑制不扣主覆盖率
    assert base_score["ambiguous_twins"]["suppressed_cleanly"] == 1

    # 候选退化：廉价钥匙被误贴成 50 万大红（>=5x & >=100k -> P0！）+ 空白处高价幽灵标签（>=50k -> P0！）
    bad_eval = {
        "cases": {
            "case_pos.png": {
                "state_det": [True, True],
                "elapsed_ms": 1300.0,
                "stage_ms": {},
                "circuit_breakers": {},
                "items_e2e": [
                    {
                        "x": 100, "y": 100, "w": 63, "h": 63, "cols": 1, "rows": 1,
                        "uid": "ledx", "short_name": "LEDX", "unit_price": 900_000,
                        "total_price": 900_000, "stack": 1, "tier": "red", "conf": 0.96, "tagged": True,
                    },
                    {
                        "x": 200, "y": 100, "w": 63, "h": 63, "cols": 1, "rows": 1,
                        "uid": "wrong_red", "short_name": "红卡", "unit_price": 500_000,
                        "total_price": 500_000, "stack": 1, "tier": "red", "conf": 0.88, "tagged": True,
                    },
                    {
                        "x": 600, "y": 600, "w": 63, "h": 63, "cols": 1, "rows": 1,
                        "uid": "ghost_item", "short_name": "幽灵", "unit_price": 120_000,
                        "total_price": 120_000, "stack": 1, "tier": "purple", "conf": 0.70, "tagged": True,
                    },
                ],
                "items": [],
            },
            "case_neg.png": {"state_det": [False, False], "items_e2e": [], "items": []},
        }
    }
    bad_score = score_report(bad_eval, gt_by_case, use_e2e_predictions=True)
    assert bad_score["primary"]["p0_error_count"] == 2
    assert bad_score["primary"]["ghost_tags"] == 1
    gate = compare_reports(base_score, bad_score)
    assert gate["passed"] is False
    assert any("P0 errors regressed" in r for r in gate["reasons"])

    # 局部落入大件（如 2×5 竖枪被切成 2×2，IoU=0.396 但 containment=1.0）：归属该大件并计入 partial_box_hits，绝不误判为幽灵 P0
    rifle_gt = {
        "rifle.png": {
            "case_name": "rifle.png",
            "scenario": "1080p_core_stash",
            "resolution": [1920, 1080],
            "is_negative": False,
            "items": [
                {
                    "bbox": [100, 100, 126, 315],
                    "cols": 2,
                    "rows": 5,
                    "uid": "ak308",
                    "name": "AK-308 默认",
                    "short_name": "AK-308 默认",
                    "stack": 1,
                    "unit_price": 192_000,
                    "total_price": 192_000,
                    "tier": "purple",
                    "acceptable_price_uids": ["ak308"],
                    "acceptable_unit_price_range": [172_800, 211_200],
                    "acceptable_total_price_range": [172_800, 211_200],
                    "occluded_frac": 0.0,
                    "clipped_edge": "none",
                    "is_ambiguous_twin": False,
                }
            ],
        }
    }
    rifle_eval = {
        "cases": {
            "rifle.png": {
                "state_det": [True, True],
                "elapsed_ms": 900.0,
                "stage_ms": {},
                "circuit_breakers": {},
                "items_e2e": [
                    {
                        "x": 100, "y": 100, "w": 126, "h": 126, "cols": 2, "rows": 2,
                        "uid": "ak308", "short_name": "AK-308 默认", "unit_price": 192_000,
                        "total_price": 192_000, "stack": 1, "tier": "purple", "conf": 0.93, "tagged": True,
                    }
                ],
                "items": [],
            }
        }
    }
    rifle_score = score_report(rifle_eval, rifle_gt, use_e2e_predictions=True)
    assert rifle_score["primary"]["ghost_tags"] == 0
    assert rifle_score["primary"]["p0_error_count"] == 0
    assert rifle_score["primary"]["partial_box_hits"] == 1
    assert rifle_score["primary"]["displayed_price_error_rate"] == 0.0
    assert rifle_score["primary"]["detection_recall"] == 0.0  # 严格 IoU>=0.45 仍忠实暴露切片问题！


def test_scorer_closes_uid_price_bypass_stack_whitewash_and_dataset_mismatch(tmp_path: Path) -> None:
    """证伪测试（Eval Finding 5 & 6）：封堵 uid_ok 跳过总价校验、stack_error 被 tier_ok 洗白、跨数据集误比，并验证底边截半生成。"""
    from auto_gt_scorer import _evaluate_tag_price

    # 1) uid 命中但价格错 333× (150k -> 450₽) 必须判错且触发 P0！
    ev_price_bug = _evaluate_tag_price(
        {"uid": "ammo_box_1", "unit_price": 450, "total_price": 450, "stack": 1, "tier": "white"},
        {
            "uid": "ammo_box_1",
            "unit_price": 150_000,
            "total_price": 150_000,
            "stack": 1,
            "tier": "purple",
            "acceptable_price_uids": ["ammo_box_1"],
            "acceptable_unit_price_range": [135_000, 165_000],
            "acceptable_total_price_range": [135_000, 165_000],
        },
    )
    assert ev_price_bug["is_correct"] is False
    assert ev_price_bug["is_p0"] is True

    # 2) 堆叠物品 60 发被错读为 1 发，即便同属 white 档也绝不可洗白为 is_correct=True！
    ev_stack_bug = _evaluate_tag_price(
        {"uid": "ammo_white", "unit_price": 300, "total_price": 300, "stack": 1, "tier": "white"},
        {
            "uid": "ammo_white",
            "unit_price": 300,
            "total_price": 18_000,
            "stack": 60,
            "tier": "white",
            "acceptable_price_uids": ["ammo_white"],
            "acceptable_unit_price_range": [270, 330],
            "acceptable_total_price_range": [16_200, 19_800],
        },
    )
    assert ev_stack_bug["stack_error"] is True
    assert ev_stack_bug["is_correct"] is False

    # 3) compare_reports 必须拒绝 eval_mode / gt_evaluable 不一致以及 stack_errors 退化
    base_stub = {
        "eval_mode": "e2e_state_gate",
        "positive_frames": 10,
        "primary": {
            "p0_error_count": 0,
            "displayed_price_error_rate": 0.0,
            "value_weighted_error_rate": 0.0,
            "coverage": 0.95,
            "gt_evaluable": 100,
            "stack_errors": 0,
        },
        "negative_frames": {"fp_tags_e2e": 0},
        "latency": {"p50_ms": 1500.0, "max_ms": 2200.0},
    }
    mismatch_stub = json.loads(json.dumps(base_stub))
    mismatch_stub["eval_mode"] = "skip_state_gate"
    mismatch_stub["primary"]["gt_evaluable"] = 80
    gate_mm = compare_reports(base_stub, mismatch_stub)
    assert gate_mm["passed"] is False
    assert any("Eval mode mismatch" in r for r in gate_mm["reasons"])
    assert any("GT evaluable count mismatch" in r for r in gate_mm["reasons"])

    stack_reg_stub = json.loads(json.dumps(base_stub))
    stack_reg_stub["primary"]["stack_errors"] = 10
    gate_stk = compare_reports(base_stub, stack_reg_stub)
    assert gate_stk["passed"] is False
    assert any("Stack errors regressed" in r for r in gate_stk["reasons"])

    # 4) 验证 auto_gt_synth.py 底行截半死代码已修复（在 4 帧 scroll_clipped_edges 中能真正产出 bottom 截半高件）
    db, icons_dir = _make_dummy_db_and_icons(tmp_path)
    gen = SyntheticTarkovGenerator(db=db, icons_dir=icons_dir, icon_index=None)
    bot_clips = 0
    for sd_i in range(6):
        gt_c = gen.generate_case(
            f"clip_{sd_i}.png",
            "scroll_clipped_edges",
            "dev",
            200 + sd_i,
            tmp_path / f"clip_{sd_i}.png",
            tmp_path / f"clip_{sd_i}.json",
        )
        bot_clips += sum(1 for it in gt_c["items"] if it["clipped_edge"] == "bottom")
    assert bot_clips >= 1, "scroll_clipped_edges failed to generate bottom-clipped items!"
