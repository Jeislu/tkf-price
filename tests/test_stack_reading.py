"""Offline quantity-format and confidence-policy tests; no real OCR or network calls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tkf_price.config import DisplayConfig
from tkf_price.data.pricing import (
    build_overlay_tag,
    build_scan_history_entry,
    compute_region_summaries,
    tag_reminder,
)
from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult
from tkf_price.vision.ocr_engine import OcrEngine

_STACK_CASES = json.loads(
    (Path(__file__).resolve().parents[1] / "benchmarks/stack_counts/manifest.json")
    .read_text(encoding="utf-8")
)["cases"]


@pytest.mark.parametrize(
    ("text", "maximum", "expected"),
    [
        ("1", 20, 1),
        ("2", 20, 2),
        ("20", 20, 20),
        ("100", 100, 100),
        (" 20 ", 20, 20),
        ("B", 100, 8),
        ("SO", 100, 50),
        ("I0", 100, 10),
        ("500000", 500_000, 500_000),
        ("1 149", 50_000, 1149),
        ("10 000", 500_000, 10_000),
        ("1,000", 500_000, 1000),
        ("1\u202f000", 500_000, 1000),
        ("1 000 000", 2_000_000, 1_000_000),
        ("1.5K", 500_000, 1500),
        ("0.005k", 500_000, 5),
        ("1.5000K", 500_000, 1500),
        ("1,000K", 2_000_000, 1_000_000),
        ("500000₽", 500_000, 500_000),
        ("$ 75", 50_000, 75),
        ("1037 €", 50_000, 1037),
        ("/ 185", 50_000, 185),
        ("0/ 185", 50_000, 185),
        ("✓ 185", 50_000, 185),
        ("7 75", 50_000, 75),
    ],
)
def test_complete_quantity_formats(text: str, maximum: int, expected: int) -> None:
    assert OcrEngine._parse_stack_qty(text, maximum) == expected


@pytest.mark.parametrize(
    ("text", "maximum"),
    [
        ("", 100),
        (" ", 100),
        ("0", 100),
        ("21", 20),
        ("120", 20),
        ("999", 100),
        ("500001", 500_000),
        ("-5", 100),
        ("+5", 100),
        ("2.4", 100),
        ("20.0", 100),
        ("1.0", 50_000),
        ("0.005k", 100),
        ("1.0001K", 50_000),
        ("20/40", 100),
        ("20/40", 50_000),
        ("20 / 40", 50_000),
        ("//185", 50_000),
        ("/", 50_000),
        ("A20", 100),
        ("20A", 100),
        ("BOLT", 100),
        ("A20", 50_000),
        ("x20", 50_000),
        ("qty 20", 50_000),
        ("2 0", 100),
        ("20 40", 50_000),
        ("1,00", 50_000),
        ("1,,000", 50_000),
        ("1,000 000", 2_000_000),
        ("$20€", 50_000),
        ("20₽", 100),
    ],
)
def test_rejects_entire_invalid_quantity(text: str, maximum: int) -> None:
    assert OcrEngine._parse_stack_qty(text, maximum) is None


@pytest.fixture
def quantity_reader(monkeypatch: pytest.MonkeyPatch):
    """Keep crop/parse/selection logic real; replace only the external OCR inference."""
    engine = OcrEngine(enabled=True)

    def unexpected_load():
        raise AssertionError("Policy unit tests must not load models or download assets")

    monkeypatch.setattr(engine, "_ensure_loaded", unexpected_load)
    image = np.full((64, 64, 3), 24, dtype=np.uint8)
    # A generic bright component reaches ordinary quantity-crop preprocessing.
    image[51:60, 47:54] = 220

    def read(outputs: list[tuple[str, float]], maximum: int = 100) -> int:
        iterator = iter(outputs)
        monkeypatch.setattr(engine, "_run_rec_only", lambda _: next(iterator, ("", 0.0)))
        monkeypatch.setattr(engine, "_run_ocr", lambda _: [])
        return engine.read_stack_count(image, max_stack=maximum)

    return read


@pytest.mark.parametrize("text", ["2", "20", "99"])
def test_low_confidence_does_not_gain_trust_from_digit_count(quantity_reader, text: str) -> None:
    assert quantity_reader([(text, 0.10), (text, 0.20), ("", 0.0)]) == 1


@pytest.mark.parametrize("confidence", [0.0, 0.49])
def test_multi_digit_count_below_existing_floor_is_rejected(quantity_reader, confidence: float) -> None:
    assert quantity_reader([("20", confidence), ("", 0.0), ("", 0.0)]) == 1


@pytest.mark.parametrize("confidence", [0.50, 0.54, 0.55, 0.99])
def test_valid_counts_at_existing_confidence_floors_still_pass(quantity_reader, confidence: float) -> None:
    assert quantity_reader([("20", confidence), ("", 0.0), ("", 0.0)]) == 20


def test_inverted_channel_can_recover_valid_quantity(quantity_reader) -> None:
    assert quantity_reader([("", 0.0), ("20", 0.80)]) == 20


def test_fallback_channel_can_recover_valid_quantity(quantity_reader) -> None:
    assert quantity_reader([("", 0.0), ("", 0.0), ("20", 0.55)]) == 20


def test_fallback_channel_retains_its_confidence_requirement(quantity_reader) -> None:
    assert quantity_reader([("", 0.0), ("", 0.0), ("20", 0.54)]) == 1


@pytest.mark.parametrize("text", ["A20", "20/40", "120", "-5", "2.4"])
def test_high_ocr_confidence_cannot_make_invalid_format_a_multiplier(quantity_reader, text: str) -> None:
    assert quantity_reader([(text, 0.99)] * 3, maximum=20) == 1


def test_currency_path_still_accepts_complete_high_confidence_amount(quantity_reader) -> None:
    assert quantity_reader([("500000₽", 0.99)], maximum=500_000) == 500_000


def test_blank_ocr_does_not_create_a_stack(quantity_reader) -> None:
    assert quantity_reader([]) == 1


def _supply_tag(quantity: int, maximum: int, unit_price: int, cfg: DisplayConfig,
                *, x: int = 0, cols: int = 1):
    item = ItemRecord(uid=f"ordinary-supply-{x}", name="普通物资", short_name="物资",
                      stack_max_size=maximum, best_price=unit_price,
                      best_source=PriceSource.TRADER, tags=["noFlea"])
    result = RecognitionResult(GridCellBox(x, 0, 63 * cols, 63, cols, 1),
                               item, .99, False, "icon", stack_count=quantity)
    tag = build_overlay_tag(result, cfg)
    assert tag is not None
    return tag


@pytest.mark.parametrize("case", _STACK_CASES, ids=lambda case: case["id"])
def test_quantity_ocr_contract_reaches_f2_tag_and_totals(quantity_reader, case) -> None:
    """Mock inference only; independently fixed GT checks real parsing and F2 amounts."""
    quantity = quantity_reader([(case["text"], .99)] * 6, maximum=case["maximum"])
    assert quantity == case["quantity"]
    cfg = DisplayConfig(show_pickup_advice=False)
    tag = _supply_tag(quantity, case["maximum"], case["unit_price"], cfg)
    assert (tag.stack_count, tag.unit_price, tag.price, tag.price_text) == (
        case["quantity"], case["unit_price"], case["total_price"], case["price_text"])
    assert tag_reminder(tag) == (f"×{case['quantity']}" if case["quantity"] > 1 else "")
    regions = compute_region_summaries([tag], [(0, 0, 126, 126, 2, 2)], cfg, min_items=1)
    assert len(regions) == 1 and regions[0].total_price == case["total_price"]
    history = build_scan_history_entry([tag], regions, elapsed_ms=0, timestamp="00:00:00")
    assert history is not None and history.total_price == case["total_price"]
    assert len(history.items) == 1
    assert (history.items[0].stack_count, history.items[0].price) == (
        case["quantity"], case["total_price"])


def test_f2_two_ordinary_stacks_sum_their_totals_once(quantity_reader) -> None:
    cfg = DisplayConfig(show_pickup_advice=False)
    ordinary = quantity_reader([("20", .99)], maximum=20)
    currency = quantity_reader([("1037", .99)], maximum=500_000)
    tags = [_supply_tag(ordinary, 20, 1000, cfg),
            _supply_tag(currency, 500_000, 1, cfg, x=63)]
    regions = compute_region_summaries(tags, [(0, 0, 126, 126, 2, 2)], cfg)
    assert len(regions) == 1
    assert (regions[0].total_price, regions[0].item_count) == (21_037, 2)
    history = build_scan_history_entry(tags, regions, elapsed_ms=0, timestamp="00:00:00")
    assert history is not None
    assert (history.total_price, history.item_count) == (21_037, 2)
    assert sorted((item.stack_count, item.price) for item in history.items) == [
        (20, 20_000), (1037, 1037)]


def test_f2_per_slot_display_keeps_stack_total_and_tier(quantity_reader) -> None:
    cfg = DisplayConfig(price_display_mode="per_slot", show_pickup_advice=False)
    quantity = quantity_reader([("20", .99)], maximum=20)
    tag = _supply_tag(quantity, 20, 10_000, cfg, cols=2)
    assert (tag.stack_count, tag.unit_price, tag.price, tag.per_slot_price) == (
        20, 10_000, 200_000, 100_000)
    assert tag.price_text == "10万/格"
    assert tag.tier.value == "purple"
    regions = compute_region_summaries([tag], [(0, 0, 126, 126, 2, 2)], cfg, min_items=1)
    history = build_scan_history_entry([tag], regions, elapsed_ms=0, timestamp="00:00:00")
    assert regions[0].total_price == 200_000
    assert history is not None and history.total_price == 200_000


@pytest.fixture
def context_quantity_reader(monkeypatch: pytest.MonkeyPatch):
    """Real geometry and selection; controlled model text exposes context-loss behavior."""
    engine = OcrEngine(enabled=True)

    def unexpected_load():
        raise AssertionError("Context policy unit tests must not load or download models")

    monkeypatch.setattr(engine, "_ensure_loaded", unexpected_load)

    def read(outputs: list[tuple[str, float]], *, marker: int = 220,
             maximum: int = 100, background: int = 24) -> tuple[int, int]:
        image = np.full((64, 64, 3), background, dtype=np.uint8)
        image[51:60, 47:54] = 220
        if marker:
            # A short neutral stroke is excluded from the digit-height component filter.
            image[55:57, 39:44] = marker
        iterator = iter(outputs)
        inputs = []

        def inference(crop):
            inputs.append(crop.shape)
            return next(iterator, ("", 0.0))

        monkeypatch.setattr(engine, "_run_rec_only", inference)
        monkeypatch.setattr(engine, "_run_ocr", lambda _: [])
        return engine.read_stack_count(image, max_stack=maximum), len(inputs)

    return read


@pytest.mark.parametrize(("tight", "context"), [
    ("5", "-5"), ("5", "+5"), ("5", "−5"),
    ("4", "2.4"), ("40", "20/40"), ("40", "20 / 40"),
])
def test_adjacent_mark_review_rejects_explicit_nonquantity_context(
    context_quantity_reader, tight, context,
) -> None:
    assert context_quantity_reader([(tight, .99), (context, .99)]) == (1, 2)


def test_dim_adjacent_stroke_can_trigger_context_review(context_quantity_reader) -> None:
    assert context_quantity_reader([("4", .99), ("2.4", .99)], marker=90) == (1, 2)


@pytest.mark.parametrize(("context", "confidence"), [
    ("", 0.0), ("-5", .54), ("5", .99), ("20", .99),
    ("A5", .99), ("5kg", .99), ("unrelated / 5", .99),
])
def test_context_review_does_not_guess_or_override_a_valid_number(
    context_quantity_reader, context, confidence,
) -> None:
    assert context_quantity_reader([("5", .99), (context, confidence)]) == (5, 2)


def test_clean_number_does_not_consume_context_ocr_budget(context_quantity_reader) -> None:
    assert context_quantity_reader([("5", .99), ("-5", .99)], marker=0) == (5, 1)


def test_uniform_gray_background_does_not_consume_context_budget(context_quantity_reader) -> None:
    assert context_quantity_reader([("5", .99), ("-5", .99)], marker=0, background=90) == (5, 1)


def test_weak_stroke_above_gray_background_still_checks_context(context_quantity_reader) -> None:
    assert context_quantity_reader([("4", .99), ("2.4", .99)], marker=110, background=90) == (1, 2)


def test_default_single_quantity_does_not_consume_context_budget(context_quantity_reader) -> None:
    assert context_quantity_reader([("1", .99), ("-5", .99)]) == (1, 1)


def test_existing_wide_fallback_context_is_reused_for_rejection(context_quantity_reader) -> None:
    assert context_quantity_reader([("5", .49), ("5", .50), ("-5", .99)]) == (1, 3)


def test_valid_wide_fallback_is_not_repeated_for_context(context_quantity_reader) -> None:
    assert context_quantity_reader([("", 0), ("", 0), ("5", .80)]) == (5, 3)


def test_inverted_digit_selection_still_checks_risky_context(context_quantity_reader) -> None:
    assert context_quantity_reader([("5", .49), ("5", .80), ("-5", .99)]) == (1, 3)


def test_context_review_retains_existing_point_55_confidence_floor(context_quantity_reader) -> None:
    assert context_quantity_reader([("5", .99), ("-5", .55)]) == (1, 2)


def test_currency_does_not_enter_ordinary_context_policy(context_quantity_reader) -> None:
    assert context_quantity_reader([("500000", .99), ("-5", .99)], maximum=500_000) == (500_000, 1)


@pytest.fixture
def currency_row(monkeypatch):
    """Feed only model text. Keep real crop selection, grouping, parsing and amount limits."""
    engine = OcrEngine(enabled=True)
    monkeypatch.setattr(engine, "_ensure_loaded", lambda: pytest.fail("Unexpected model load"))

    def read(first, second, *, width=4, confidence=.99, limit=50_000, shift=0, faint=False,
             fallback=False):
        crop = np.full((64, 64, 3), 25, dtype=np.uint8)
        for i in range(width):
            x = 55 - i * 6 - shift
            crop[52:60, x:x + 4] = 121 if faint and i == 0 else 215
        original = crop.copy()
        outputs = ([(first, .75)] * 4 if fallback else [(first, .99)]) + [(second, confidence)]
        calls = []

        def infer(image):
            calls.append(image.shape)
            return outputs.pop(0)

        monkeypatch.setattr(engine, "_run_rec_only", infer)
        result = engine.read_stack_count(crop, max_stack=limit)
        np.testing.assert_array_equal(crop, original)
        return result, len(calls)

    return read


@pytest.mark.parametrize(("first", "review", "expected"), [
    ("30000", "3000", 3000),
    ("60", "6000", 6000),
    ("711", "7711", 7711),
    ("111", "1111", 1111),
    ("10000", "1001", 10000),  # Digits changed beyond the length of the last run.
    ("33333", "3333", 33333),  # Could be a truncated leading digit.
    ("11450", "1450", 11450),
    ("30", "3300", 30),  # Two separate runs would have to change.
    ("45000", "450", 45000),  # The second read disagrees with the four visible glyphs.
    ("200", "0200", 200),
    ("120", "1.2K", 120),
    ("120", "1/20", 120),
    ("120", "12OO", 120),
    ("120", "", 120),
])
def test_currency_row_must_confirm_a_single_repeated_run(currency_row, first, review, expected):
    assert currency_row(first, review) == (expected, 2)


def test_currency_recheck_boundaries_and_fallback(currency_row):
    assert currency_row("300", "3000", confidence=.95, faint=True) == (3000, 2)
    assert currency_row("900", "9000", limit=8000) == (900, 2)
    assert currency_row("320", "3200", fallback=True) == (3200, 5)


@pytest.mark.parametrize("confidence", [.949, float("nan"), float("inf"), -float("inf"), 1.01])
def test_currency_rejects_invalid_or_weak_recheck_scores(currency_row, confidence):
    assert currency_row("300", "3000", confidence=confidence) == (300, 2)


@pytest.mark.parametrize(("raw", "qty"), [
    ("2K", 2000), ("3,000", 3000), ("1 000", 1000), ("€ 34", 34), ("8", 8), ("2468", 2468)
])
def test_currency_preserves_formatted_or_matching_amount_without_extra_ocr(currency_row, raw, qty):
    assert currency_row(raw, "2222") == (qty, 1)


def test_currency_needs_a_right_aligned_row(currency_row):
    assert currency_row("300", "3000", shift=15) == (300, 1)
    assert currency_row("300", "3000", width=1) == (300, 1)


@pytest.mark.parametrize(("review", "expected"), [
    ("2000", 2000), ("2220", 20), ("200", 20), ("20000", 20), ("2800", 20), ("", 20)
])
def test_merged_currency_glyphs_only_support_confirmed_repeated_tail(monkeypatch, review, expected):
    engine = OcrEngine(enabled=True)
    monkeypatch.setattr(engine, "_ensure_loaded", lambda: pytest.fail("Unexpected model load"))
    crop = np.full((64, 64, 3), 25, dtype=np.uint8)
    crop[52:60, 37] = 215
    for x in (43, 49, 55):
        crop[52:60, x:x+4] = 215
    crop[55, 43:59] = 215  # Touching strokes, so there are no three distinct components.
    outputs = iter([("20", .99), (review, .99)])
    monkeypatch.setattr(engine, "_run_rec_only", lambda _: next(outputs))
    assert engine.read_stack_count(crop, max_stack=50_000) == expected


@pytest.mark.parametrize("side", ["left", "right"])
def test_dim_digit_strokes_keep_the_entire_row_for_ocr(monkeypatch, side):
    engine = OcrEngine(enabled=True)
    calls = []
    monkeypatch.setattr(engine, "_run_rec_only", lambda crop: calls.append(crop.copy()) or ("24", .99))
    image = np.full((64, 64, 3), 25, np.uint8)
    x = 39 if side == "left" else 53
    y = 53 if side == "left" else 39
    image[51:60, x:x + 5] = 145
    image[51:60, y:y + 5] = 93
    # The full strokes are below the ordinary brightness cutoff except for two tiny islands.
    image[51:53, y:y + 2] = 135
    image[58:60, y + 2:y + 4] = 135
    unaltered = image.copy()
    assert engine.read_stack_count(image, max_stack=100) == 24
    assert len(calls) == 1
    # Full span: 19 px plus crop margins scaled to 36 px. A single digit would be <55.
    assert calls[0].shape[1] >= 75
    np.testing.assert_array_equal(image, unaltered)


@pytest.mark.parametrize("mode", ["neighbor", "no_anchor", "specks", "saturated", "gray", "texture", "daylight"])
def test_dim_extension_does_not_turn_visual_noise_into_a_number(monkeypatch, mode):
    engine = OcrEngine(enabled=True)
    cuts = []
    monkeypatch.setattr(engine, "_run_rec_only", lambda crop: cuts.append(crop.copy()) or ("1", .99))
    a = np.full((64, 64, 3), 88 if mode == "gray" else 24, np.uint8)
    a[51:60, 37:42] = [100, 15, 12] if mode == "saturated" else 103
    if mode == "specks":
        a[52, 50:53] = 146
    elif mode == "texture":
        a[47:61, 30:48] = 90
    if mode not in ("no_anchor", "specks"):
        a[51:60, 53:58] = 220 if mode == "daylight" else 146
    assert engine.read_stack_count(a, max_stack=100) == 1
    if mode in ("no_anchor", "specks"):
        assert not cuts
    else:
        assert len(cuts) == 1 and cuts[0].shape[1] < 60
