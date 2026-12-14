"""Offline quantity-format and confidence-policy tests; no real OCR or network calls."""

from __future__ import annotations

import numpy as np
import pytest

from tkf_price.vision.ocr_engine import OcrEngine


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
