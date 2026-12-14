"""Exercise offline score denominators, tag serialization and repeatability checks."""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
for directory in (REPO / "scripts", REPO / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from auto_gt_scorer import compare_reports, score_report  # noqa: E402
from auto_gt_synth import SyntheticTarkovGenerator  # noqa: E402

from tkf_price.models import ItemRecord  # noqa: E402


def _inputs(*, stack=1, unit=1000, expected_text="1000"):
    truth = {
        "bbox": [0, 0, 64, 64], "cols": 1, "rows": 1, "uid": "supply-a",
        "name": "普通物资A", "short_name": "物资A", "stack": stack,
        "unit_price": unit, "total_price": unit * stack, "tier": "white",
        "expected_price_text": expected_text, "acceptable_price_uids": ["supply-a"],
        "acceptable_unit_price_range": [int(unit * .9), int(unit * 1.1)],
        "acceptable_total_price_range": [int(unit * stack * .9), int(unit * stack * 1.1)],
    }
    pred = {
        "x": 0, "y": 0, "w": 64, "h": 64, "cols": 1, "rows": 1,
        "uid": "supply-a", "stack": stack, "unit_price": unit,
        "total_price": unit * stack, "tier": "white", "price_text": expected_text,
        "tagged": True, "conf": .95,
    }
    gt = {
        "positive.png": {"is_negative": False, "scenario": "ordinary", "items": [truth]},
        "negative.png": {"is_negative": True, "items": []},
    }
    report = {
        "run_kind": "regression", "state_gate_mode": "both",
        "image_identity_version": "shape-dtype-pixels-v1",
        "dataset_image_sha256": {"positive.png": "a" * 64, "negative.png": "b" * 64},
        "cases": {
            name: {"items": [], "items_e2e": [], "state_det": [False, False],
                   "shape": [1920, 1080], "e2e_inventory_open": False,
                   "elapsed_ms": 1, "e2e_elapsed_ms": 1}
            for name in gt
        },
    }
    report["cases"]["positive.png"].update(
        items=[copy.deepcopy(pred)], items_e2e=[pred], state_det=[True, True],
        e2e_inventory_open=True,
    )
    return report, gt, pred, truth


def _score(report, gt):
    return score_report(report, gt, use_e2e_predictions=True)


def _accuracy(score):
    return score["recognition_accuracy"]


def test_m01_exact_positive_and_clean_negative_keep_price_gate():
    report, gt, _, _ = _inputs()
    score = _score(report, gt)
    assert score["primary"]["price_errors"] == 0
    assert compare_reports(score, score)["passed"]
    accuracy = _accuracy(score)
    assert accuracy["matched_displayed_tags"] == 1
    for dimension in ("uid", "quantity", "same_uid_text"):
        assert accuracy[f"{dimension}_evaluable"] == 1
        assert accuracy[f"{dimension}_correct"] == 1
        assert accuracy[f"{dimension}_errors"] == 0
        assert accuracy[f"{dimension}_accuracy"] == 1
    assert accuracy["stacked_quantity_evaluable"] == 0


def test_m02_acceptable_same_price_uid_is_not_exact_identity():
    report, gt, pred, truth = _inputs()
    truth["acceptable_price_uids"].append("supply-b")
    pred.update(uid="supply-b", price_text="另一合法候选文案")
    score = _score(report, gt)
    assert score["primary"]["price_errors"] == 0
    assert _accuracy(score)["uid_errors"] == 1
    assert _accuracy(score)["quantity_correct"] == 1
    assert _accuracy(score)["same_uid_text_evaluable"] == 0


@pytest.mark.parametrize("numeric_wrong", [False, True])
def test_m03_text_diagnostic_cannot_replace_numeric_price_or_p0(numeric_wrong):
    report, gt, pred, _ = _inputs()
    clean = _score(report, gt)
    pred["price_text"] = "999万"
    if numeric_wrong:
        pred.update(unit_price=100_000, total_price=100_000)
    score = _score(report, gt)
    assert _accuracy(score)["same_uid_text_errors"] == 1
    assert score["primary"]["price_errors"] == int(numeric_wrong)
    assert score["primary"]["p0_error_count"] == int(numeric_wrong)
    if numeric_wrong:
        assert not compare_reports(clean, score)["passed"]


@pytest.mark.parametrize(("true_stack", "unit", "pred_stack", "pred_unit", "pred_total"), [
    (20, 100, 19, 100, 1900),
    (1, 1000, 2, 550, 1100),
])
def test_m04_quantity_exact_is_separate_from_price_tolerance(
    true_stack, unit, pred_stack, pred_unit, pred_total,
):
    report, gt, pred, _ = _inputs(stack=true_stack, unit=unit)
    pred.update(stack=pred_stack, unit_price=pred_unit, total_price=pred_total)
    score = _score(report, gt)
    assert score["primary"]["price_errors"] == 0
    assert score["primary"]["stack_errors"] == 0
    accuracy = _accuracy(score)
    assert accuracy["quantity_evaluable"] == 1
    assert accuracy["quantity_errors"] == 1
    assert accuracy["quantity_accuracy"] == 0
    assert accuracy["stacked_quantity_evaluable"] == int(true_stack > 1)
    assert accuracy["stacked_quantity_errors"] == int(true_stack > 1)


@pytest.mark.parametrize(("expected", "actual", "same_uid", "denominator", "errors"), [
    ("1000", "", True, 1, 1),
    ("1000", None, True, 1, 1),
    (None, "1000", True, 0, 0),
    ("", "1000", True, 0, 0),
    ("1000", "other", False, 0, 0),
])
def test_m05_text_scope_requires_expected_and_exact_uid(
    expected, actual, same_uid, denominator, errors,
):
    report, gt, pred, truth = _inputs()
    if expected is None:
        truth.pop("expected_price_text")
    else:
        truth["expected_price_text"] = expected
    if actual is None:
        pred.pop("price_text")
    else:
        pred["price_text"] = actual
    if not same_uid:
        pred["uid"] = "supply-b"
    accuracy = _accuracy(_score(report, gt))
    assert accuracy["same_uid_text_evaluable"] == denominator
    assert accuracy["same_uid_text_errors"] == errors


@pytest.mark.parametrize(("stack", "unit", "text"), [(20, 100, "100"), (1, 1000, "250/格")])
def test_m06_legitimate_display_modes_are_not_compared_to_total_string(stack, unit, text):
    report, gt, pred, truth = _inputs(stack=stack, unit=unit, expected_text=text)
    if text.endswith("/格"):
        truth.update(cols=2, rows=2, bbox=[0, 0, 128, 128])
        pred.update(cols=2, rows=2, w=128, h=128)
    score = _score(report, gt)
    assert score["primary"]["price_errors"] == 0
    assert _accuracy(score)["same_uid_text_correct"] == 1


def _rec(uid="supply-a", stack=1):
    return NS(
        cell=NS(x=0, y=0, w=64, h=64, cols=1, rows=1),
        item=NS(uid=uid, name=uid, short_name=uid, best_price=1000),
        stack_count=stack, override_price=0, is_low_confidence=False,
        confidence=.95, matched_via="icon", ocr_text="物资", ocr_conf=.9,
    )


def _tag(uid="supply-a", stack=1, price=1000):
    return NS(
        x=0, y=0, w=64, h=64, cols=1, rows=1, uid=uid, stack_count=stack,
        unit_price=1000, price=price, price_text=str(price),
        tier=NS(value="white"), is_weapon_base_estimate=False,
        item_name=uid, matched_via="icon", is_low_confidence=False,
        confidence=.95, slots=1,
    )


def test_m07_dump_uses_final_display_uid_and_quantity():
    import eval_all_cases

    out = NS(results=[_rec()], tags=[_tag(uid="supply-b", stack=3, price=3000)])
    displayed = [p for p in eval_all_cases._dump_items(out) if p["tagged"]]
    assert len(displayed) == 1
    assert (displayed[0]["uid"], displayed[0]["stack"]) == ("supply-b", 3)
    assert (displayed[0]["unit_price"], displayed[0]["total_price"]) == (1000, 3000)
    assert displayed[0]["price_text"] == "3000"


@pytest.mark.parametrize(("records", "prices", "untagged"), [
    (0, [1000], 0), (1, [1000, 2000], 0), (2, [1000], 1),
])
def test_m08_dump_preserves_each_tag_exactly_once(records, prices, untagged):
    import eval_all_cases

    out = NS(results=[_rec() for _ in range(records)],
             tags=[_tag(price=p, stack=p // 1000) for p in prices])
    dumped = eval_all_cases._dump_items(out)
    displayed = [p for p in dumped if p["tagged"]]
    assert len(displayed) == len(out.tags)
    assert sorted(p["total_price"] for p in displayed) == prices
    assert sum(not p["tagged"] for p in dumped) == untagged


def test_m09_orphan_negative_tag_is_counted_and_primary_scope_is_explicit():
    import eval_all_cases

    report, gt, _, _ = _inputs()
    clean = _score(report, gt)
    dumped = eval_all_cases._dump_items(NS(results=[], tags=[_tag()]))
    report["cases"]["negative.png"]["items_e2e"] = dumped
    score = _score(report, gt)
    assert score["negative_frames"]["fp_tags_e2e"] == 1
    assert score["primary"]["p0_error_count"] == 1
    assert not compare_reports(clean, score)["passed"]
    assert score["primary"]["displayed_tags"] == 1
    assert score["primary"]["price_errors"] == 0
    assert score["metric_scope"]["primary_price"] == "positive_frames"


@pytest.mark.parametrize(("field", "invalid_value"), [
    ("e2e_tagged_count", 0), ("tagged_count", 0),
    ("e2e_tagged_count", -1), ("e2e_tagged_count", True),
])
def test_m10_declared_tag_counts_must_match_source_but_legacy_absence_is_valid(field, invalid_value):
    report, gt, _, _ = _inputs()
    legacy = _score(report, gt)
    assert compare_reports(legacy, legacy)["passed"]
    case = report["cases"]["positive.png"]
    case.update(tagged_count=1, e2e_tagged_count=1)
    complete = _score(report, gt)
    assert compare_reports(complete, complete)["passed"]
    case[field] = invalid_value
    conflict = _score(report, gt)
    assert conflict["dataset"]["source_validation_errors"]
    assert not compare_reports(complete, conflict)["passed"]


def test_m11_displayed_ambiguity_keeps_error_buckets_and_quantity_diagnostics():
    report, gt, pred, truth = _inputs(stack=20, unit=10_000, expected_text="1万")
    truth.update(is_ambiguous_twin=True, tier="purple", cols=2, rows=1,
                 bbox=[0, 0, 128, 64], clipped_edge="bottom")
    pred.update(stack=10, total_price=100_000, tier="purple", cols=2, w=128)
    score = _score(report, gt)
    assert score["primary"]["gt_evaluable"] == 0
    assert score["primary"]["price_errors"] == 1
    assert score["primary"]["stack_errors"] == 1
    assert _accuracy(score)["quantity_errors"] == 1
    for group, key in (("by_tier", "purple"), ("by_size", "1x2"),
                       ("by_clipped", "clipped"), ("by_clipped", "clipped_bottom")):
        bucket = score[group][key]
        assert bucket["displayed_tags"] == 1
        assert bucket["price_errors"] == 1
        assert bucket["gt_evaluable"] == 0
    report["cases"]["positive.png"]["items_e2e"] = []
    suppressed = _score(report, gt)
    assert suppressed["ambiguous_twins"]["suppressed_cleanly"] == 1
    assert suppressed["primary"]["price_errors"] == 0
    assert _accuracy(suppressed)["matched_displayed_tags"] == 0


def _fake_evaluation(tmp_path, monkeypatch, *, e2e_visible=False, change_second_repeat=False):
    import eval_all_cases as evaluator
    import numpy as np

    empty = NS(inventory_open=False, cell_px=64., results=[], tags=[], stage_ms={}, circuit_breakers={})
    visible = NS(inventory_open=True, cell_px=64., results=[_rec(uid="recognition-context")],
                 tags=[_tag(uid="ungated")],
                 stage_ms={}, circuit_breakers={})

    class Pipeline:
        def __init__(self, **kwargs):
            self.skip = kwargs["skip_state_gate"]
            self.calls = 0
            self.state_detector = NS(reset=lambda: None)

        def scan_snapshot_high_precision(self, image, **kwargs):
            self.calls += 1
            if self.skip:
                return visible
            if not e2e_visible:
                return empty
            # E2E call 1 warms up, call 2 is the main frame, calls 3–5 repeat it.
            uid = "display-b" if change_second_repeat and self.calls == 4 else "display-a"
            return NS(inventory_open=True, cell_px=64., results=[_rec(uid="recognition-context")],
                      tags=[_tag(uid=uid, stack=self.calls, price=self.calls * 1000)],
                      stage_ms={"wave2": 10.0 * self.calls}, circuit_breakers={"w2_budget_cut": self.calls})

    class Ocr:
        def __init__(self, **kwargs):
            pass

        def warm_up(self):
            pass

    cfg = NS(vision=NS(scan_timeout_sec=2.75), data=NS(resolved_data_dir=lambda **kwargs: tmp_path))
    monkeypatch.setattr(evaluator, "load_config", lambda: cfg)
    monkeypatch.setattr(evaluator, "PriceDatabase", lambda *args: object())
    monkeypatch.setattr(evaluator, "IconIndex", NS(load=lambda *args: NS(total_indexed=12)))
    monkeypatch.setattr(evaluator, "DeepVisualIndex", NS(load=lambda *args: NS(total_indexed=11, enabled=True)))
    monkeypatch.setattr(evaluator, "OcrEngine", Ocr)
    monkeypatch.setattr(evaluator, "HybridVisionPipeline", Pipeline)
    monkeypatch.setattr(evaluator, "InventoryStateDetector", lambda: NS(detect_raw=lambda *args, **kwargs: False))
    monkeypatch.setattr(evaluator, "load_gt_map", lambda **kwargs: {})
    monkeypatch.setattr(evaluator.cv2, "imread", lambda *args: np.ones((64, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(evaluator.subprocess, "check_output", lambda *args, **kwargs: "fixture")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"name": "ordinary.png", "path": "unused.png", "tier": "ordinary"}]))
    output = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", [
        "eval", "--manifest", str(manifest), "--out-dir", str(output),
        "--local-run", "--detector", "classical", "--disable-ctc", "--no-renders",
    ])
    assert evaluator.main() == 0
    summary = json.loads((output / "all_cases_report.json").read_text())
    assert summary["provenance"]["icon_indexed"] == 12
    assert summary["provenance"]["deep_indexed"] == 11
    assert summary["provenance"]["deep_enabled"] is True
    return summary


def test_m12_repeat_uses_first_e2e_items_when_skip_output_differs(tmp_path, monkeypatch):
    summary = _fake_evaluation(tmp_path, monkeypatch)
    assert [item["uid"] for item in summary["cases"]["ordinary.png"]["items"]] == ["ungated"]
    repeated = summary["repeatability"]["ordinary.png"]
    assert repeated["main_tag"] == 0
    assert len(repeated["runs"]) == 3
    assert [run["tag"] for run in repeated["runs"]] == [0, 0, 0]
    assert all(run["displayed"] == [] for run in repeated["runs"])
    assert repeated["max_uid_diff_vs_main"] == 0


def _example(x, uid, *, stack=1, unit=1000, text="1000"):
    _, _, pred, truth = _inputs(stack=stack, unit=unit, expected_text=text)
    truth.update(uid=uid, bbox=[x, 0, 64, 64], acceptable_price_uids=[uid])
    pred.update(uid=uid, x=x)
    return pred, truth


def test_b1_multiple_tags_and_frames_accumulate_exact_counts_and_fractional_rates():
    report, gt, _, _ = _inputs()
    a, ga = _example(0, "a")
    b, gb = _example(128, "b", stack=20, unit=100, text="100")
    b.update(stack=19, total_price=1900, price_text="bad")
    c, gc = _example(256, "c")
    c["uid"] = "same-price-other"
    missed, gm = _example(384, "missed")
    missed["tagged"] = False
    occluded, go = _example(512, "occluded")
    go["occluded_frac"] = .6
    ignored, _ = _example(640, "unlabeled")
    ghost, _ = _example(768, "ghost")
    gt["positive.png"].update(
        items=[ga, gb, gc, gm, go], is_partial_gt=True, ignore_regions=[[640, 0, 64, 64]],
    )
    report["cases"]["positive.png"]["items_e2e"] = [a, b, c, missed, occluded, ignored, ghost]
    d, gd = _example(0, "d", stack=2)
    e, ge = _example(128, "e", stack=3, text=None)
    e.update(stack=2, total_price=2000)
    gt["second.png"] = {"is_negative": False, "scenario": "ordinary", "items": [gd, ge]}
    report["cases"]["second.png"] = dict(report["cases"]["positive.png"], items_e2e=[d, e])
    report["dataset_image_sha256"]["second.png"] = "c" * 64

    score = _score(report, gt)
    accuracy = _accuracy(score)
    assert accuracy["matched_displayed_tags"] == 5
    for dimension, evaluable, correct, rate in (
        ("uid", 5, 4, .8), ("quantity", 5, 3, .6),
        ("stacked_quantity", 3, 1, .33333), ("same_uid_text", 3, 2, .66667),
    ):
        assert type(accuracy[f"{dimension}_evaluable"]) is int
        assert type(accuracy[f"{dimension}_correct"]) is int
        assert type(accuracy[f"{dimension}_errors"]) is int
        assert accuracy[f"{dimension}_evaluable"] == evaluable
        assert accuracy[f"{dimension}_correct"] == correct
        assert accuracy[f"{dimension}_errors"] == evaluable - correct
        assert accuracy[f"{dimension}_accuracy"] == rate
    assert score["primary"]["gt_evaluable"] == 6
    assert score["primary"]["coverage"] == .83333
    assert score["primary"]["displayed_tags"] == 6
    assert score["primary"]["ghost_tags"] == 1
    assert score["primary"]["ignored_unlabeled_tags"] == 1
    assert score["primary"]["price_errors"] == 2


@pytest.mark.parametrize("detected_only", [False, True])
def test_b1_empty_matching_denominators_do_not_hide_missing_coverage(detected_only):
    report, gt, pred, _ = _inputs()
    baseline = _score(report, gt)
    pred["tagged"] = False
    if not detected_only:
        report["cases"]["positive.png"]["items_e2e"] = []
    score = _score(report, gt)
    accuracy = _accuracy(score)
    assert accuracy["matched_displayed_tags"] == 0
    for dimension in ("uid", "quantity", "stacked_quantity", "same_uid_text"):
        assert accuracy[f"{dimension}_evaluable"] == 0
        assert accuracy[f"{dimension}_correct"] == 0
        assert accuracy[f"{dimension}_errors"] == 0
        assert accuracy[f"{dimension}_accuracy"] == 0
        assert type(accuracy[f"{dimension}_evaluable"]) is int
    assert score["primary"]["price_errors"] == 0
    assert score["primary"]["coverage"] == 0
    assert score["primary"]["detection_recall"] == int(detected_only)
    assert not compare_reports(baseline, score)["passed"]


def test_b1_missing_truth_uid_has_no_exact_uid_or_text_denominator():
    report, gt, _, truth = _inputs()
    truth.pop("uid")
    accuracy = _accuracy(_score(report, gt))
    for dimension in ("uid", "stacked_quantity", "same_uid_text"):
        assert [accuracy[f"{dimension}_{key}"] for key in ("evaluable", "correct", "errors", "accuracy")] == [0, 0, 0, 0]
    assert accuracy["quantity_evaluable"] == accuracy["quantity_correct"] == 1


def test_b2_ambiguous_catastrophic_display_shares_value_and_tier_denominators():
    report, gt, _, _ = _inputs()
    normal, normal_gt = _example(0, "normal", unit=100_000, text="10万")
    ambiguous, ambiguous_gt = _example(128, "ambiguous", unit=150_000, text="15万")
    normal_gt["tier"] = ambiguous_gt["tier"] = "purple"
    normal["tier"] = "purple"
    ambiguous_gt["is_ambiguous_twin"] = True
    ambiguous.update(unit_price=30_000, total_price=30_000, tier="white", price_text="3万")
    gt["positive.png"]["items"] = [normal_gt, ambiguous_gt]
    report["cases"]["positive.png"]["items_e2e"] = [normal, ambiguous]
    score = _score(report, gt)
    primary = score["primary"]
    assert primary["gt_evaluable"] == 1 and primary["coverage"] == 1
    assert primary["displayed_tags"] == 2 and primary["price_errors"] == 1
    assert primary["p0_error_count"] == 1
    assert primary["p0_breakdown"]["catastrophic_5x_100k"] == 1
    # Wrong display has 150k weight, correct display 100k: 150 / (150 + 100).
    assert primary["value_weighted_error_rate"] == .6
    assert primary["tier_accuracy"] == .5
    assert _accuracy(score)["matched_displayed_tags"] == 2
    for group, key in (("by_tier", "purple"), ("by_size", "1x1"),
                       ("by_clipped", "unclipped"), ("by_scenario", "ordinary"),
                       ("by_resolution", "1920x1080")):
        bucket = score[group][key]
        assert bucket["gt_evaluable"] == bucket["gt_tagged"] == 1
        assert bucket["displayed_tags"] == bucket["tier_evaluable"] == 2
        assert bucket["price_errors"] == bucket["p0_errors"] == 1
        assert bucket["value_weighted_error_rate"] == .6
        assert bucket["tier_accuracy"] == .5
    assert not compare_reports(score, score)["passed"]


@pytest.mark.parametrize("change_second_repeat", [False, True])
def test_b3_nonempty_repeat_reads_display_uid_and_detects_real_change(
    tmp_path, monkeypatch, change_second_repeat,
):
    summary = _fake_evaluation(tmp_path, monkeypatch, e2e_visible=True,
                               change_second_repeat=change_second_repeat)
    main = summary["cases"]["ordinary.png"]["items_e2e"]
    assert [item["uid"] for item in main if item["tagged"]] == ["display-a"]
    raw = summary["cases"]["ordinary.png"]["items"]
    assert [item["uid"] for item in raw if item["tagged"]] == ["ungated"]
    repeated = summary["repeatability"]["ordinary.png"]
    assert repeated["main_tag"] == 1
    assert [run["tag"] for run in repeated["runs"]] == [1, 1, 1]
    assert repeated["max_uid_diff_vs_main"] == (2 if change_second_repeat else 0)
    for i, run in enumerate(repeated["runs"], start=3):
        item, = run["displayed"]
        assert item["uid"] == ("display-b" if change_second_repeat and i == 4 else "display-a")
        assert (item["unit_price"], item["stack"], item["total_price"]) == (1000, i, i * 1000)
        assert run["stage_ms"]["wave2"] == i * 10
        assert run["circuit_breakers"]["w2_budget_cut"] == i


def _key_generator(tmp_path, **changes):
    key = ItemRecord(uid="a", name="一号钥匙", short_name="金库", width=1, height=1,
                     tags=["keys"], best_price=2_000, background_color="blue")
    items = [key, replace(key, uid="b", name="二号钥匙", best_price=3_000),
             replace(key, uid="c", name="三号钥匙", best_price=4_000)]
    pixel = changes.pop("pixel", None)
    items[-1] = replace(items[-1], **changes)
    for item in items:
        sprite = Image.new("RGBA", (48, 48), (20, 50, 80, 255))
        if item.uid == "c" and pixel:
            sprite.putpixel((3, 3), pixel)
        sprite.save(tmp_path / f"{item.uid}.webp", lossless=True)
    return SyntheticTarkovGenerator(NS(all_items=lambda: items), tmp_path)


def test_exact_keys_share_unobservable_status_without_broadening_price_truth(tmp_path):
    generator = _key_generator(tmp_path)
    assert generator.exact_price_twins == {"a", "b", "c"}
    doc = generator.generate_case("sample", "1080p_core_stash", "dev", 42,
                                  tmp_path / "sample.png", tmp_path / "sample.json")
    assert {item["uid"] for item in doc["items"]} == {"a", "b", "c"}
    for truth in doc["items"]:
        assert truth["is_ambiguous_twin"] and truth["is_exact_price_twin"]
        assert truth["acceptable_price_uids"] == [truth["uid"]]
        price = truth["unit_price"]
        assert truth["acceptable_unit_price_range"] == [price * 9 // 10, price * 11 // 10]


@pytest.mark.parametrize("change", [
    {"pixel": (20, 50, 81, 255)}, {"pixel": (20, 50, 80, 254)},
    {"best_price": 3_999}, {"background_color": "red"}, {"tags": ["food"]},
    {"short_name": "金-库"}, {"stack_max_size": 2}, {"height": 2},
    {"tags": ["key"]}, {"tags": ["keys", "meds"]},
])
def test_any_discriminating_signal_or_smaller_price_gap_keeps_normal_gt(tmp_path, change):
    assert _key_generator(tmp_path, **change).exact_price_twins == set()


def test_all_visible_counts_and_strict_gate_for_identical_keys():
    report, gt, _, _ = _inputs()
    normal, normal_gt = _example(0, "ordinary")
    key, key_gt = _example(128, "key", unit=2000, text="2000")
    key_gt.update(is_exact_price_twin=True, is_ambiguous_twin=True)
    gt["positive.png"]["items"] = [normal_gt, key_gt]
    frame = report["cases"]["positive.png"]
    frame["items_e2e"] = [normal, key]
    guessed = _score(report, gt)
    assert guessed["all_visible"] == {
        "total": 2, "tagged": 2, "coverage": 1, "exact_price_twins": 1, "exact_price_twins_tagged": 1,
    }
    assert guessed["primary"]["price_errors"] == 0
    frame["items_e2e"] = [normal]
    suppressed = _score(report, gt)
    assert suppressed["all_visible"] == {
        "total": 2, "tagged": 1, "coverage": .5, "exact_price_twins": 1, "exact_price_twins_tagged": 0,
    }
    assert suppressed["primary"]["coverage"] == guessed["primary"]["coverage"] == 1
    assert compare_reports(guessed, suppressed)["passed"]
    # Even a lucky correct guess on a visually indistinguishable group is unsafe.
    gate = compare_reports(suppressed, guessed)
    assert not gate["passed"] and any("identical keys" in r for r in gate["reasons"])
    key.update(uid="other", total_price=4000, unit_price=4000)
    frame["items_e2e"] = [normal, key]
    wrong = _score(report, gt)
    assert wrong["primary"]["price_errors"] == wrong["ambiguous_twins"]["tagged_wrongly"] == 1
    assert wrong["all_visible"]["coverage"] == 1
    # Dropping a genuinely distinguishable item must still fail the coverage check.
    frame["items_e2e"] = []
    gate = compare_reports(suppressed, _score(report, gt))
    assert not gate["passed"] and any("Coverage dropped" in r for r in gate["reasons"])
