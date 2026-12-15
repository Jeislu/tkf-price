"""Adversarial contracts for the offline quantity diagnostic, without model inference."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from eval_stack_counts import (  # noqa: E402
    case_inventory,
    load_manifest,
    paired_changes,
    quantity_metrics,
)


def _row(expected: int, actual: int, *, name: str = "sample") -> dict:
    return {"id": name, "image_sha256": "same-rendered-pixels", "actual": actual,
            "truth": {"quantity": expected, "unit_price": 1000,
                      "total_price": expected * 1000, "price_text": "1000"},
            "f2": {"quantity": actual, "history_quantity": actual, "unit_price": 1000,
                   "total_price": actual * 1000, "region_total": actual * 1000,
                   "history_total": actual * 1000, "price_text": "1000",
                   "reminder": f"×{actual}" if actual > 1 else ""}}


def test_stack_manifest_has_fixed_balanced_coverage() -> None:
    manifest = load_manifest(_ROOT / "benchmarks/stack_counts/manifest.json")
    assert len(manifest["cases"]) == 30
    assert len(case_inventory(manifest)) == len(set(case_inventory(manifest))) == 360
    assert sum(case["quantity"] > 1 for case in manifest["cases"]) == 15
    assert sum(case["maximum"] >= 1000 for case in manifest["cases"]) == 15
    assert sum(case.get("dim_leading", False) for case in manifest["cases"]) == 4


def test_additional_quantities_cover_new_scales_and_both_branches() -> None:
    manifest = load_manifest(_ROOT / "benchmarks/stack_counts/additional.json")
    cases = manifest["cases"]
    assert len(cases) == 30
    assert set(manifest["scales"].values()) == {1.125, 1.5, 1.75, 2.25}
    assert manifest["styles"] == ["clean", "dim_blur"]
    ids = case_inventory(manifest)
    assert len(ids) == len(set(ids)) == 480
    for currency, positives, negatives in [(False, 15, 11), (True, 2, 2)]:
        subset = [case for case in cases if (case["maximum"] >= 1000) == currency]
        assert sum(case["quantity"] > 1 for case in subset) == positives
        assert sum(case["quantity"] == 1 for case in subset) == negatives


def test_always_one_cannot_pass_as_multi_quantity_accuracy() -> None:
    metrics = quantity_metrics([_row(20, 1), _row(1, 1, name="negative")])
    assert (metrics["cases"], metrics["exact"], metrics["multi_cases"],
            metrics["multi_exact"], metrics["missed_multi_as_one"]) == (2, 1, 1, 0, 1)
    assert metrics["f2_errors"] == 1 and metrics["at_least_5x_quantity_error"] == 1


def test_false_stack_and_money_errors_are_not_hidden_by_unit_price_text() -> None:
    row = _row(1, 20)
    assert row["f2"]["price_text"] == row["truth"]["price_text"]
    metrics = quantity_metrics([row])
    assert metrics["false_stack"] == metrics["f2_errors"] == 1
    broken_money = _row(20, 20)
    broken_money["f2"]["history_total"] = 1000
    metrics = quantity_metrics([broken_money])
    assert metrics["exact"] == 1 and metrics["f2_errors"] == 1


def test_comparison_catches_wrong_to_more_wrong_and_money_only_regression() -> None:
    result = paired_changes([_row(20, 10)], [_row(20, 2)])
    assert result["regressions"] == []
    assert result["worsened_quantity_errors"] == ["sample"]
    assert result["paired_nonregression_gate"] == "fail"
    before = _row(20, 20)
    after = copy.deepcopy(before)
    after["f2"]["region_total"] = 1000
    result = paired_changes([before], [after])
    assert result["regressions"] == ["sample"]
    assert result["paired_nonregression_gate"] == "fail"


def test_comparison_rejects_truth_or_image_changes() -> None:
    before = _row(20, 20)
    after = copy.deepcopy(before)
    after["truth"]["quantity"] = 10
    with pytest.raises(ValueError, match="truth changed"):
        paired_changes([before], [after])
    after = copy.deepcopy(before)
    after["image_sha256"] = "different-pixels"
    with pytest.raises(ValueError, match="truth changed"):
        paired_changes([before], [after])


def test_nonregression_is_distinct_from_an_accuracy_improvement() -> None:
    unchanged_failure = _row(20, 1)
    result = paired_changes([unchanged_failure], [copy.deepcopy(unchanged_failure)])
    assert result["paired_nonregression_gate"] == "pass"
    assert result["improvements"] == []
    assert quantity_metrics([unchanged_failure])["multi_exact"] == 0
