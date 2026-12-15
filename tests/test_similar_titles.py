"""Ordinary key/title confirmation with real guards, CTC, fusion and icon matching.

One index test simulates floating-point drift after real template extraction.
These tests do not load OCR models, use screenshots or require a network connection.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw
from priced_catalog import save_priced_catalog

from tkf_price.config import AppConfig
from tkf_price.data import icon_index
from tkf_price.data.icon_index import IconIndex, IconIndexBuilder, VisualCandidate
from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import build_overlay_tag
from tkf_price.data.tarkov_api import SyncPayload
from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult
from tkf_price.vision.ctc_scorer import HybridCtcScorer
from tkf_price.vision.grid_detector import GridDetectionOutput
from tkf_price.vision.ocr_engine import OcrEngine
from tkf_price.vision.pipeline import HybridVisionPipeline
from tkf_price.vision.precision_guards import key_number_evidence, partial_key_prefix


def _key(uid: str, number: str) -> ItemRecord:
    return ItemRecord(
        uid=uid, name=f"旅舍{number}号房间钥匙", short_name=f"Room{number}",
        en_short_name=f"Room{number}", tags=["keys"], width=1, height=1,
        best_price=8_000, best_source=PriceSource.TRADER,
    )


def _sprite(cols: int, rows: int, folder: bool = False) -> Image.Image:
    w, h = cols * 63 + 1, rows * 63 + 1
    image = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(image)
    if folder:
        draw.rectangle((8, 19, w - 9, h - 9), fill=(70, 115, 180, 255))
        draw.rectangle((12, 10, w // 2, 24), fill=(100, 160, 215, 255))
        draw.line((15, 30, w - 15, h - 18), fill=(230, 220, 190, 255), width=4)
    else:
        draw.ellipse((9, 15, 38, 45), fill=(220, 165, 45, 255))
        draw.ellipse((18, 24, 29, 36), fill=(0, 0, 0, 0))
        draw.rectangle((30, 27, w - 9, 34), fill=(240, 190, 65, 255))
        draw.rectangle((w - 24, 33, w - 17, 45), fill=(240, 190, 65, 255))
    return image


def _crop(sprite: Image.Image, rotate: bool = False) -> np.ndarray:
    if rotate:
        sprite = sprite.rotate(-90, expand=True)
    image = Image.new("RGB", sprite.size, (42, 39, 36))
    image.paste(sprite, (0, 0), sprite)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _posterior(text: str, vocab: list[str], *, lookalike: bool = False) -> np.ndarray:
    probs = np.full((len(text) * 2 + 1, len(vocab)), 1e-7, dtype=np.float32)
    probs[:, 0] = .99
    for pos, char in enumerate(text):
        row = pos * 2 + 1
        probs[row, 0] = .01
        probs[row, vocab.index(char)] = .98
        if lookalike and char == "I":
            probs[row, vocab.index("I")] = .60
            probs[row, vocab.index("1")] = .38
    return probs / probs.sum(axis=1, keepdims=True)


class _ReadOcr:
    enabled = True

    def __init__(self, vocab: list[str], replies: list[tuple[str, float, np.ndarray | None]]) -> None:
        self.vocab = vocab
        self.replies = list(replies)
        self.calls: list[dict[str, object]] = []
        self.last_probs = None
        self.on_read = None

    def get_rec_vocab(self):
        return self.vocab

    def read_short_name_with_probs(self, crop, **kwargs):
        self.calls.append({"crop": crop, **kwargs})
        if self.on_read is not None:
            self.on_read()
        if not self.replies:
            raise AssertionError("unexpected additional OCR inference")
        return self.replies.pop(0)

    def read_short_name(self, crop, **kwargs):
        text, conf, self.last_probs = self.read_short_name_with_probs(crop, **kwargs)
        return text, conf

    def pop_last_rec_probs(self):
        probs, self.last_probs = self.last_probs, None
        return probs


class _ObservedPipeline(HybridVisionPipeline):
    """Record entry only; both confirmation implementations still execute intact."""

    def _confirm_key_evidence(self, *args, **kwargs):
        self.confirmation_entries.append("confirm")
        return super()._confirm_key_evidence(*args, **kwargs)

    def _try_recover_key_title(self, *args, **kwargs):
        self.confirmation_entries.append("recover")
        return super()._try_recover_key_title(*args, **kwargs)


def _rig(tmp_path: Path, *, rotated: bool = False, initial_number: str = "22", risk: str = ""):
    if rotated:
        correct = ItemRecord(
            uid="travel_key", name="旅行收纳柜密钥", short_name="旅行密钥",
            en_short_name="Travel key", tags=["barter"], width=2, height=1,
            best_price=12_000, best_source=PriceSource.TRADER,
        )
        wrong = ItemRecord(
            uid="folder", name="旅行文件夹", short_name="文件夹", en_short_name="Folder",
            tags=["barter"], width=2, height=1, best_price=18_000,
            best_source=PriceSource.TRADER,
        )
        sprites = {correct.uid: _sprite(2, 1), wrong.uid: _sprite(2, 1, folder=True)}
        cell = GridCellBox(100, 100, 64, 127, 1, 2)
        text, via, old_text = correct.short_name, "icon", ""
    else:
        correct, wrong = _key("room_a", "11"), _key("room_b", initial_number)
        if risk == "numbers":
            correct, wrong = _key("room_a", "311"), _key("room_b", "322")
        elif risk == "single_digit":
            correct = _key("room_a", "3" if initial_number == "1" else "1")
            wrong = _key("room_b", initial_number)
        elif risk == "district":
            correct = replace(_key("room_a", "311"), short_name="311号")
            wrong = _key("room_b", "311")
        sprites = {correct.uid: _sprite(1, 1), wrong.uid: _sprite(1, 1)}
        cell = GridCellBox(100, 100, 64, 64, 1, 1)
        text, via, old_text = "RoomI1", "icon+ocr", "RoomI"
        if risk:
            correct = replace(correct, best_price=180_000)
            if risk == "prefix":
                wrong = _key("room_b", "")
                sprites[wrong.uid] = _sprite(1, 1, folder=True)
            elif risk in ("graphic", "graphic_peers"):
                sprites[wrong.uid] = _sprite(1, 1, folder=True)
            elif risk == "letters":
                correct = replace(correct, short_name="RoomAB", en_short_name="RoomAB")
                wrong = replace(wrong, short_name="RoomCD", en_short_name="RoomCD")
            elif risk == "palette":
                correct = replace(correct, background_color="blue")
                wrong = replace(
                    wrong, short_name=correct.short_name, en_short_name=correct.en_short_name, background_color="violet",
                )
            text, old_text = correct.short_name, wrong.short_name if risk == "prefix" else "?"
    items = [correct, wrong]
    if risk == "graphic_peers":
        twin = replace(_key("room_c", "33"), best_price=40_000)
        items.append(twin)
        sprites[twin.uid] = sprites[correct.uid]
    icons = tmp_path / "icons"
    icons.mkdir()
    for uid, sprite in sprites.items():
        sprite.save(icons / f"{uid}.webp", format="WEBP", lossless=True)
    db = PriceDatabase(tmp_path / "prices.db")
    save_priced_catalog(db, SyncPayload(items=items, source_endpoint="synthetic", usd_to_rub=150, eur_to_rub=165, synced_at="2026-01-01"))
    index, _ = IconIndexBuilder(icons_dir=icons, index_path=tmp_path / "index.npz").build_index(items)
    chars = set("RoomI12")
    for item in items:
        chars.update(item.short_name + item.en_short_name)
    vocab = ["blank", *sorted(chars)]
    probs = _posterior(text, vocab, lookalike=not rotated)
    ocr = _ReadOcr(vocab, [(text, .97, probs)])
    cfg = AppConfig()
    cfg.data.data_dir = str(tmp_path)
    pipe = _ObservedPipeline(
        cfg=cfg, db=db, icon_index=index, ocr=ocr, skip_state_gate=True,
        enable_ctc=True, enable_lab_reranker=False,
    )
    pipe.confirmation_entries = []
    current = RecognitionResult(cell, db.get(wrong.uid), .75, False, via, ocr_text=old_text, ocr_conf=.99)
    if risk:
        ocr.read_short_name_from_box_with_probs = Mock(return_value=(text, .97, probs))
        if risk == "palette":
            current.ocr_text = correct.short_name
            current.confidence = .96
        elif risk != "prefix":
            current.ocr_conf = .35
    candidates = []
    for item, score in ((wrong, .92), (correct, .83)):
        twin, uids = index.get_twin_info(item.uid, cell.cols, cell.rows)
        candidates.append(VisualCandidate(item.uid, score, .95, .85, rotated, twin, list(uids)))
    crop = _crop(sprites[correct.uid], rotate=rotated)
    return SimpleNamespace(pipe=pipe, index=index, ocr=ocr, current=current, candidates=candidates, crop=crop, correct=correct, wrong=wrong, probs=probs)


def _confirm(rig):
    return rig.pipe._confirm_key_evidence(
        rig.current, rig.crop, rig.candidates, icon_index=rig.index,
        deep_index=None, q_embs=None,
    )


def _review(rig, count=1):
    rows = [replace(rig.current, cell=replace(rig.current.cell, x=64 * i)) for i in range(count)]
    rig.pipe._review_key_titles(rows, [(row.cell, rig.crop) for row in rows], rig.index, None, {})
    return rows


@pytest.mark.parametrize("channel", ["gradient", "foreground"])
def test_duplicate_key_icons_survive_float_roundoff_and_still_suppress_unconfirmed_price(tmp_path, monkeypatch, channel):
    method = "_extract_template_from_rgba" if channel == "gradient" else "_extract_icon_fg_stats_pair"
    extract = getattr(icon_index, method)
    calls = 0

    def with_roundoff(*args):
        nonlocal calls
        result = extract(*args)
        calls += 1
        if calls % 2 == 0:
            values = result[3] if channel == "gradient" else result
            values.flat[0] = np.nextafter(values.flat[0], np.float32(-1.0))
        return result

    monkeypatch.setattr(icon_index, method, with_roundoff)
    rig = _rig(tmp_path, risk="letters")
    rig.current = replace(rig.current, ocr_text="Xy", ocr_conf=.94, confidence=.82)
    rig.ocr.read_short_name_from_box_with_probs.return_value = "", 0.0, None
    for index in (rig.index, IconIndex.load(tmp_path / "index.npz")):
        assert set(index.get_identical_icon_uids("room_a", 1, 1)) == {"room_a", "room_b"}
        rig.index = rig.pipe.icon_index = index
        result, = _review(rig)
        assert result.item is None and result.matched_via == "price_ambiguous"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is None


def test_template_reuse_distinguishes_pixels_shape_grid_and_later_rebuild(tmp_path):
    key = _sprite(1, 1)
    changed = key.copy()
    changed.putpixel((32, 30), (20, 40, 210, 255))
    reshaped = Image.frombytes("RGBA", (32, 128), key.tobytes())
    sprites = {"first": key, "pixel": changed, "shape": reshaped, "wide": key, "last": key}
    items = [replace(_key(uid, str(i)), width=2 if uid == "wide" else 1) for i, uid in enumerate(sprites)]
    for uid, sprite in sprites.items():
        sprite.save(tmp_path / f"{uid}.webp", format="WEBP", lossless=True)
    path = tmp_path / "index.npz"
    builder = IconIndexBuilder(icons_dir=tmp_path, index_path=path)
    built, _ = builder.build_index(items)
    for index in (built, IconIndex.load(path)):
        assert set(index.get_identical_icon_uids("first", 1, 1)) == {"first", "last"}
        for uid in ("pixel", "shape"):
            assert index.get_identical_icon_uids(uid, 1, 1) == (uid,)
        wide = index.buckets[(2, 1)]
        assert wide.uids == ["wide"] and wide.a_l.shape == (1, wide.tw * wide.th)
    changed.save(tmp_path / "last.webp", format="WEBP", lossless=True)
    rebuilt, _ = builder.build_index(items)
    assert rebuilt.get_identical_icon_uids("first", 1, 1) == ("first",)
    assert set(rebuilt.get_identical_icon_uids("last", 1, 1)) == {"last", "pixel"}


@pytest.mark.parametrize("risk", ["prefix", "twins"])
def test_unsafe_key_price_requires_complete_title_and_fusion(tmp_path, risk):
    rig = _rig(tmp_path, risk=risk)
    result, = _review(rig)
    assert result.item is not None and result.item.uid == rig.correct.uid
    assert result.ocr_text == "Room11" and result.ocr_conf == .97
    assert not result.is_low_confidence and result.matched_via == "icon+ocr"
    assert result.item.best_price == 180_000 and rig.current.item.best_price == 8_000
    assert build_overlay_tag(result, rig.pipe.cfg.display) is not None
    rig.ocr.read_short_name_from_box_with_probs.assert_called_once()


@pytest.mark.parametrize("reason", ["weak", "prefix", "wrong_title", "no_probs", "nan", "disabled", "budget"])
def test_conflicting_prefix_cannot_retain_wrong_price_without_proof(tmp_path, reason):
    rig = _rig(tmp_path, risk="prefix")
    if reason == "disabled":
        rig.ocr.enabled = False
    elif reason == "budget":
        rig.pipe._active_budget_deadline_ts = 0.01
    else:
        word = {"prefix": "Room", "wrong_title": "Room22"}.get(reason, "Room11")
        conf = {"weak": .84, "nan": float("nan")}.get(reason, .99)
        probs = None if reason == "no_probs" else _posterior(word, rig.ocr.vocab)
        rig.ocr.read_short_name_from_box_with_probs.return_value = word, conf, probs
    result, = _review(rig)
    assert result.is_low_confidence and result.item is None and result.matched_via == "price_ambiguous"
    assert build_overlay_tag(result, rig.pipe.cfg.display) is None
    assert rig.ocr.read_short_name_from_box_with_probs.call_count == int(reason not in {"disabled", "budget"})


def test_existing_short_title_with_its_own_graphic_is_valid(tmp_path):
    rig = _rig(tmp_path, risk="prefix")
    rig.crop = _crop(_sprite(1, 1, folder=True))
    result, = _review(rig)
    assert result.item.uid == rig.wrong.uid and result.ocr_text == "Room"
    rig.ocr.read_short_name_from_box_with_probs.assert_not_called()


@pytest.mark.parametrize("proof", ["complete", "truncated", "budget"])
def test_strong_fuzzy_title_cannot_override_a_far_more_valuable_graphic(tmp_path, proof):
    rig = _rig(tmp_path, risk="prefix")
    current = replace(rig.current, ocr_text="Roox", ocr_conf=.66, confidence=.93)
    box = current.cell
    # 单格图标按原坐标复用，另一个格子的图标不能混进复核。
    visual = {
        (0, 0, box.w, box.h): rig.index.match(_crop(_sprite(1, 1, folder=True)), 1, 1),
        (box.x, box.y, box.w, box.h): rig.index.match(rig.crop, 1, 1),
    }
    if proof == "budget":
        rig.pipe._active_budget_deadline_ts = .01
    elif proof == "truncated":
        rig.ocr.read_short_name_from_box_with_probs.return_value = "Room", .98, _posterior("Room", rig.ocr.vocab)
    rows = [current]
    rig.pipe._review_key_titles(rows, [(box, rig.crop)], rig.index, None, visual)
    result, = rows
    if proof == "complete":
        assert result.item.uid == rig.correct.uid and result.item.best_price == 180_000
        assert build_overlay_tag(result, rig.pipe.cfg.display) is not None
    else:
        assert result.item is None and result.matched_via == "price_ambiguous"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is None
    assert rig.ocr.read_short_name_from_box_with_probs.call_count == int(proof != "budget")


@pytest.mark.parametrize(("price", "check"), [(39_999, False), (40_000, True)])
def test_partial_title_review_uses_price_ratio_in_both_directions(tmp_path, price, check):
    rig = _rig(tmp_path, risk="prefix")
    # 当前价签比图标指向的实际物品更贵，只有达到 5 倍才触发这项保护。
    rig.current = replace(
        rig.current, item=replace(rig.current.item, best_price=price),
        ocr_text="Roox", ocr_conf=.66, confidence=.93,
    )
    rig.pipe.db.get(rig.correct.uid).best_price = 8_000
    rig.ocr.read_short_name_from_box_with_probs.return_value = "", 0.0, None
    result, = _review(rig)
    assert rig.ocr.read_short_name_from_box_with_probs.call_count == int(check)
    if check:
        assert result.item is None and result.matched_via == "price_ambiguous"
    else:
        assert result.item.uid == rig.wrong.uid


def test_single_letter_is_not_enough_to_resolve_twins_at_moderate_ocr_confidence(tmp_path):
    rig = _rig(tmp_path, risk="twins")
    rig.current = replace(rig.current, ocr_text="I", ocr_conf=.67, confidence=.84)
    rig.ocr.read_short_name_from_box_with_probs.return_value = "I", .99, _posterior("I", rig.ocr.vocab)
    result, = _review(rig)
    assert result.item is None and result.matched_via == "price_ambiguous"
    rig.ocr.read_short_name_from_box_with_probs.assert_called_once()


@pytest.mark.parametrize("read,confidence,check", [
    ("Xy", .82, True), ("RoXQ", .84, True), ("RooQ", .84, False), ("Xy", .85, False),
])
def test_same_graphic_and_poorly_matching_words_need_a_full_second_read(tmp_path, read, confidence, check):
    rig = _rig(tmp_path, risk="letters")
    rig.current = replace(rig.current, ocr_text=read, ocr_conf=.94, confidence=confidence)
    rig.ocr.read_short_name_from_box_with_probs.return_value = "", 0.0, None
    result, = _review(rig)
    assert rig.ocr.read_short_name_from_box_with_probs.call_count == int(check)
    if check:
        assert result.item is None and result.matched_via == "price_ambiguous"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is None
    else:
        assert result.item.uid == rig.wrong.uid


@pytest.mark.parametrize("title,peer,read,confidence,ocr_conf,check", [
    ("保管员钥匙", "值班室", "保管", .81, .90, False),
    ("保管员钥匙", "值班室", "保管", .81, .899, True),
    ("AB宿舍楼", "值班室", "AB", .81, .95, True),
    ("A区宿舍楼", "值班室", "A区", .81, .95, True),
    ("保管员钥匙", "保管室", "保管", .81, .95, True),
    ("保管员钥匙", "小保管室", "保管", .81, .95, True),
    ("保管员钥匙", "值班室", "保管", .81, .74, True),
    ("保管员钥匙", "值班室", "管员", .81, .95, True),
    ("保管员钥匙", "值班室", "保", .81, .95, True),
    ("Apt 7", "保管室", "保管", .92, .95, True),
    ("Apt 7", "保管室", "保", .92, .95, False),
    ("Apt 7", "保管室", "库房", .92, .95, False),
    ("保管处7", "保管室", "保管", .92, .95, False),
    ("Apt 7", "保管室", "保管室", .92, .95, True),
])
def test_key_cjk_prefix_must_unambiguously_support_the_selected_title(
    tmp_path, title, peer, read, confidence, ocr_conf, check,
):
    rig = _rig(tmp_path, risk="letters")
    rig.pipe.db.get(rig.wrong.uid).short_name = title
    rig.pipe.db.get(rig.correct.uid).short_name = peer
    rig.current = replace(rig.current, ocr_text=read, ocr_conf=ocr_conf, confidence=confidence)
    rig.ocr.read_short_name_from_box_with_probs.return_value = "", 0.0, None
    result, = _review(rig)
    assert rig.ocr.read_short_name_from_box_with_probs.call_count == int(check)
    if check:
        assert result.item is None and result.matched_via == "price_ambiguous"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is None
    else:
        assert result.matched_via == "icon+ocr" and result.item.uid == rig.wrong.uid
        assert build_overlay_tag(result, rig.pipe.cfg.display) is not None


@pytest.mark.parametrize("title,read,ocr_conf,check", [
    ("保管室", "QX", .99, True),
    ("保管室", "QX", .90, True),
    ("保管室", "QX", .899, False),
    ("保管室", "Q", .99, False),
    ("保管室", "Q2", .99, False),
    ("保管室", "RoomCD", .99, False),
    ("Q区保管室", "QX", .99, False),
    ("保管室7", "QX", .99, False),
])
def test_key_confident_latin_read_cannot_support_unrelated_cjk_title(
    tmp_path, title, read, ocr_conf, check,
):
    rig = _rig(tmp_path, risk="letters")
    rig.pipe.db.get(rig.wrong.uid).short_name = title
    rig.current = replace(rig.current, ocr_text=read, ocr_conf=ocr_conf, confidence=.97)
    rig.ocr.read_short_name_from_box_with_probs.return_value = read, .99, rig.probs
    result, = _review(rig)
    assert rig.ocr.read_short_name_from_box_with_probs.call_count == int(check)
    if check:
        assert result.item is None and result.matched_via == "price_ambiguous"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is None
    else:
        assert result.item.uid == rig.wrong.uid and result.matched_via == "icon+ocr"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is not None


def test_key_confident_latin_read_with_same_price_does_not_need_another_read(tmp_path):
    rig = _rig(tmp_path, risk="letters")
    rig.pipe.db.get(rig.wrong.uid).short_name = "保管室"
    rig.pipe.db.get(rig.correct.uid).best_price = rig.current.item.best_price
    rig.current = replace(rig.current, ocr_text="QX", ocr_conf=.98, confidence=.97)
    result, = _review(rig)
    rig.ocr.read_short_name_from_box_with_probs.assert_not_called()
    assert result.item.uid == rig.wrong.uid and result.matched_via == "icon+ocr"
    assert build_overlay_tag(result, rig.pipe.cfg.display) is not None


@pytest.mark.parametrize("ocr_conf,conflict,proof", [
    (.74, True, "complete"), (.74, True, "weak"), (.75, True, "keep"), (.74, False, "keep"),
])
def test_exact_text_with_weak_ocr_needs_independent_graphic_conflict(tmp_path, ocr_conf, conflict, proof):
    rig = _rig(tmp_path, risk="graphic")
    rig.current = replace(rig.current, ocr_text=rig.wrong.short_name, ocr_conf=ocr_conf, confidence=.91)
    if not conflict:
        rig.crop = _crop(_sprite(1, 1, folder=True))
    if proof == "weak":
        rig.ocr.read_short_name_from_box_with_probs.return_value = rig.correct.short_name, .84, rig.probs
    result, = _review(rig)
    if proof == "keep":
        assert result.item.uid == rig.wrong.uid
        rig.ocr.read_short_name_from_box_with_probs.assert_not_called()
    elif proof == "complete":
        assert result.item.uid == rig.correct.uid and result.item.best_price == 180_000
        assert build_overlay_tag(result, rig.pipe.cfg.display) is not None
        rig.ocr.read_short_name_from_box_with_probs.assert_called_once()
    else:
        assert result.item is None and result.matched_via == "price_ambiguous"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is None
        rig.ocr.read_short_name_from_box_with_probs.assert_called_once()


@pytest.mark.parametrize("own_score,own_color,rival_price,mode,keep", [
    (.76, .95, 16_000, "graphic", True), (.76, .25, 16_000, "graphic", False),
    (.50, .95, 16_000, "graphic", False), (.76, .95, 39_999, "graphic", True),
    (.76, .95, 40_000, "graphic", False), (.76, float("nan"), 16_000, "graphic", False),
    (.72, .88, 16_000, "graphic", True), (.719, .95, 16_000, "graphic", False),
    (.76, .879, 16_000, "graphic", False), (.76, .95, 16_000, "graphic_peers", False),
    (.76, .95, 16_000, "prefix", False), (.76, .95, 16_000, "incomplete", False),
])
def test_complete_title_and_similar_color_preserve_plausible_key_match(
    tmp_path, monkeypatch, own_score, own_color, rival_price, mode, keep,
):
    rig = _rig(tmp_path, risk="graphic" if mode == "incomplete" else mode)
    title = "Room2" if mode == "incomplete" else rig.wrong.short_name
    rig.current = replace(rig.current, ocr_text=title, ocr_conf=.71, confidence=.74)
    rig.pipe.db.get(rig.correct.uid).best_price = rival_price
    if mode == "graphic_peers":
        assert "room_c" in rig.index.get_identical_icon_uids(rig.correct.uid, 1, 1)
    # 控制两个分数只核对原价签能否保留。真实裁片的错认与漏识别另作逐格对比。
    scores = {rig.wrong.uid: (own_score, own_color, .56), rig.correct.uid: (.96, .97, .94)}
    monkeypatch.setattr(rig.index, "score_specific_uids_detailed", lambda *_: scores)
    box = rig.current.cell
    visual = {(box.x, box.y, box.w, box.h): [replace(rig.candidates[1], score=.96)]}
    rig.ocr.read_short_name_from_box_with_probs.return_value = "", 0, None
    results = [rig.current]
    rig.pipe._review_key_titles(results, [(box, rig.crop)], rig.index, None, visual)
    if keep:
        assert results[0] is rig.current and build_overlay_tag(results[0], rig.pipe.cfg.display) is not None
        rig.ocr.read_short_name_from_box_with_probs.assert_not_called()
    else:
        assert results[0].item is None and results[0].matched_via == "price_ambiguous"
        assert build_overlay_tag(results[0], rig.pipe.cfg.display) is None
        rig.ocr.read_short_name_from_box_with_probs.assert_called_once()


@pytest.mark.parametrize("title,observed,prefix", [
    ("room311", "room3", "room3"), ("房311", "311号", "311"), ("房311", "311", "311"),
    ("room311", "room31", ""), ("room311", "room311", ""), ("room311", "room32", ""),
    ("room311", "3", ""), ("311", "311号", ""), ("room", "ro", ""),
])
def test_number_fragment_only_supplies_a_prefix_for_a_possible_rival(title, observed, prefix):
    assert partial_key_prefix(title, observed) == prefix


@pytest.mark.parametrize("observed", ["RoomT", "RoomI", "RoomL"])
@pytest.mark.parametrize("proof", ["full", "letter", "weak", "cut"])
def test_letter_does_not_resolve_a_conflicting_single_key_digit(tmp_path, observed, proof):
    rig = _rig(tmp_path, initial_number="2", risk="single_digit")
    rig.current = replace(rig.current, ocr_text=observed, ocr_conf=.96, confidence=.97 if observed == "RoomT" else .82)
    if proof == "letter":
        rig.ocr.read_short_name_from_box_with_probs.return_value = observed, .99, rig.probs
    elif proof == "weak":
        rig.ocr.read_short_name_from_box_with_probs.return_value = "Room1", .84, rig.probs
    elif proof == "cut":
        rig.pipe._active_budget_deadline_ts = .01
    result, = _review(rig)
    assert rig.ocr.read_short_name_from_box_with_probs.call_count == int(proof != "cut")
    if proof == "full":
        assert result.item.uid == rig.correct.uid and result.ocr_text == "Room1"
        assert result.matched_via == "icon+ocr" and not result.is_low_confidence
        assert build_overlay_tag(result, rig.pipe.cfg.display) is not None
    else:
        assert result.item is None and result.matched_via == "price_ambiguous"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is None


@pytest.mark.parametrize("decision", ["same_price", "rejected", "other_uid"])
def test_single_key_digit_does_not_bypass_price_or_fusion(tmp_path, monkeypatch, decision):
    rig = _rig(tmp_path, initial_number="2", risk="single_digit")
    rig.current = replace(rig.current, ocr_text="RoomT", ocr_conf=.99, confidence=.98)
    if decision == "same_price":
        rig.pipe.db.get(rig.correct.uid).best_price = rig.current.item.best_price
    else:
        # 隔离复核最后一步，分别提供被拒的完整标题和与重读不同的物品。
        fusion = replace(rig.current, item=rig.pipe.db.get(rig.correct.uid), is_low_confidence=True)
        if decision == "other_uid":
            fusion = rig.current
        monkeypatch.setattr(rig.pipe, "_fuse_visual_and_shortname", lambda **_: fusion)
    result, = _review(rig)
    if decision == "same_price":
        rig.ocr.read_short_name_from_box_with_probs.assert_not_called()
        assert result.item.uid == rig.wrong.uid and not result.is_low_confidence
        assert build_overlay_tag(result, rig.pipe.cfg.display) is not None
    else:
        rig.ocr.read_short_name_from_box_with_probs.assert_called_once()
        assert result.item is None and result.matched_via == "price_ambiguous"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is None


@pytest.mark.parametrize("number,observed,peer", [
    ("1", "RoomT", "Room3"), ("2", "Room2", "Room1"), ("2", "RoomZ", "Room1"),
    ("22", "RoomT", "Room1"), ("2", "Room", "Room1"), ("2", "OtherT", "Room1"),
    ("2", "RoomT1", "Room1"), ("2", "RoomT", "Room4"),
])
def test_single_key_digit_review_needs_an_actual_conflict(tmp_path, number, observed, peer):
    rig = _rig(tmp_path, initial_number=number, risk="single_digit")
    rig.pipe.db.get(rig.correct.uid).short_name = peer
    rig.current = replace(rig.current, ocr_text=observed, ocr_conf=.96, confidence=.82)
    result, = _review(rig)
    rig.ocr.read_short_name_from_box_with_probs.assert_not_called()
    assert result.item.uid == rig.wrong.uid and not result.is_low_confidence
    assert build_overlay_tag(result, rig.pipe.cfg.display) is not None


@pytest.mark.parametrize("risk,partial", [("numbers", "Room3"), ("district", "311x")])
@pytest.mark.parametrize("evidence", ["complete", "ambiguous", "unrelated"])
def test_partial_room_number_needs_evidence_only_for_a_plausible_rival(tmp_path, risk, partial, evidence):
    rig = _rig(tmp_path, risk=risk)
    rig.current = replace(rig.current, ocr_text=partial, ocr_conf=.88, confidence=.81)
    if evidence == "unrelated":
        rig.current.ocr_text = "Room9" if risk == "numbers" else "411x"
    if evidence == "ambiguous":
        rig.ocr.read_short_name_from_box_with_probs.return_value = partial, .98, rig.probs
    result, = _review(rig)
    if evidence == "unrelated":
        assert result.item.uid == rig.wrong.uid
        rig.ocr.read_short_name_from_box_with_probs.assert_not_called()
    elif evidence == "ambiguous":
        assert result.item is None and result.matched_via == "price_ambiguous"
        assert build_overlay_tag(result, rig.pipe.cfg.display) is None
    else:
        assert result.item.uid == rig.correct.uid and result.item.best_price == 180_000
        assert result.ocr_text == rig.correct.short_name
        assert build_overlay_tag(result, rig.pipe.cfg.display) is not None


@pytest.mark.parametrize("gap,ocr_text,price,check", [
    (.02, "Roomx", 180_000, False), (.04, "Roomx", 180_000, True),
    (.04, "Room", 180_000, True), (.02, "Room", 180_000, False),
    (.04, "Room", 16_000, False), (.09, "Room", 16_000, True),
    (.04, "Room", 39_999, False), (.04, "Room", 40_000, True),
])
def test_close_icon_scores_can_veto_a_cut_or_noisy_prefix(tmp_path, monkeypatch, gap, ocr_text, price, check):
    rig = _rig(tmp_path, risk="prefix")
    rig.current = replace(rig.current, ocr_text=ocr_text, ocr_conf=.92, confidence=.95)
    rig.pipe.db.get(rig.correct.uid).best_price = price
    # 固定图标模型的两个分数，单独检验冲突判据。真实图标和融合另测。
    scores = {rig.wrong.uid: (.83, .83, .83), rig.correct.uid: (.83 + gap, .85, .85)}
    monkeypatch.setattr(rig.index, "score_specific_uids_detailed", lambda *_: scores)
    candidates = [replace(rig.candidates[1], score=.83 + gap), replace(rig.candidates[0], score=.83)]
    box = rig.current.cell
    rig.ocr.read_short_name_from_box_with_probs.return_value = "", 0, None
    rows = [rig.current]
    rig.pipe._review_key_titles(
        rows, [(box, rig.crop)], rig.index, None, {(box.x, box.y, box.w, box.h): candidates},
    )
    assert rig.ocr.read_short_name_from_box_with_probs.call_count == int(check)
    assert (rows[0].matched_via == "price_ambiguous" and rows[0].item is None) == check
    if not check:
        assert rows[0] is rig.current


def test_title_review_read_limit_cannot_restore_wrong_prices(tmp_path):
    rig = _rig(tmp_path, risk="twins")
    results = _review(rig, count=6)
    assert [r.item.uid if r.item else None for r in results] == [rig.correct.uid] * 4 + [None, None]
    assert rig.ocr.read_short_name_from_box_with_probs.call_count == 4


@pytest.mark.parametrize(
    "case,distances,reject",
    [
        ("conflict", None, True), ("consistent", None, False), ("too_few", None, False),
        ("one_source", None, False), ("noisy", None, False), ("weak", None, False), ("unrelated", None, False),
        ("nan", None, False), ("infinite", None, False),
        ("relative", (4.0, 10.0), True), ("relative", (6.0, 12.0), True),
        ("relative", (5.1, 10.0), False), ("relative", (6.1, 14.0), False),
        ("relative", (2.0, 7.9), False),
    ],
)
def test_same_icon_and_name_can_only_be_vetoed_by_reliable_same_frame_colors(tmp_path, case, distances, reject):
    rig = _rig(tmp_path, risk="palette")
    bgr = {"blue": (46, 34, 24), "violet": (48, 26, 42)}
    rows = [rig.current]
    target_color = "violet" if case == "consistent" else "blue"
    crops = [(rig.current.cell, np.full_like(rig.crop, bgr[target_color]))]
    for color in bgr:
        for i in range(2 if case == "too_few" else 3):
            uid = f"{color}-{0 if case == 'one_source' else i}"
            item = replace(_key(uid, str(100 + i)), background_color=color)
            cell = replace(rig.current.cell, x=len(rows) * 64, y=0)
            score = float("inf") if case == "infinite" else .95
            rows.append(RecognitionResult(
                cell, item, score, False, "icon+ocr", ocr_conf={"weak": .60, "nan": float("nan")}.get(case, .98),
                ocr_text="missing" if case == "unrelated" else item.short_name,
            ))
            pixel = bgr[color] if case != "noisy" else [(40, 40, 80), bgr[color], (30, 85, 30)][i]
            crops.append((cell, np.full_like(rig.crop, pixel)))
    if distances:
        # 只在临界值用已采样的 Lab 输入，避免 uint8 量化跨过比较边界。
        for j, row in enumerate(rows):
            cell = row.cell
            delta = 0.0 if j == 0 else -distances[0] if row.item.background_color == "blue" else distances[1]
            rig.pipe._active_crop_bg_cache[cell.x, cell.y, cell.w, cell.h] = (30.0, 128.0 + delta, 128.0)
    rig.pipe._review_key_titles(rows, crops, rig.index, None, {})
    if reject:
        assert rows[0].item is None and rows[0].matched_via == "price_ambiguous"
        assert build_overlay_tag(rows[0], rig.pipe.cfg.display) is None
    else:
        assert rows[0] is rig.current
    rig.ocr.read_short_name_from_box_with_probs.assert_not_called()


@pytest.mark.parametrize("mode", ["price_ambiguous", "ambiguous_twin", "ctc_ambiguous", "hover_ocr", "inspect_item"])
def test_review_never_overrides_protected_decisions_or_full_name_matches(tmp_path, mode):
    rig = _rig(tmp_path, risk="twins")
    rig.current.matched_via = mode
    if mode.endswith("ambiguous") or mode == "ambiguous_twin":
        rig.current.item = None
        rig.current.is_low_confidence = True
    result, = _review(rig)
    assert result.matched_via == mode and result.item is rig.current.item
    rig.ocr.read_short_name_from_box_with_probs.assert_not_called()


@pytest.mark.parametrize(
    "text,expected",
    [("RoomI", 0), ("RoomII", 0), ("RoomI1", 1), ("Room1I", 1), ("Room11", 2),
     ("ROOM-11", 2), ("Room1", None), ("Room2", None), ("Room12", None),
     ("Room2I", None), ("RoomI2", None), ("Room111", None), ("Other11", None), ("", None)],
)
def test_number_evidence_never_turns_a_conflicting_or_partial_digit_into_confirmation(text, expected):
    assert key_number_evidence(_key("a", "11"), text) == expected


def test_plain_supplies_do_not_gain_numbered_key_evidence():
    item = replace(_key("a", "11"), tags=["barter"])
    assert key_number_evidence(item, "RoomI") is None
    assert key_number_evidence(item, "Room11") is None


def test_numeric_confirmation_corrects_identity_through_real_ctc_and_fusion(tmp_path):
    rig = _rig(tmp_path)
    result, attempted = _confirm(rig)
    assert attempted and result.item.uid == rig.correct.uid
    assert result.item.uid != rig.current.item.uid
    assert result.matched_via == "icon+ocr" and not result.is_low_confidence
    assert result.ocr_text == "RoomI1" and result.ocr_conf == .97
    assert result.confidence >= rig.current.confidence
    assert len(rig.ocr.calls) == 1
    call = rig.ocr.calls[0]
    assert call["crop"] is rig.crop
    assert call["allow_det_fallback"] is False and call["allow_inv_pass"] is False
    assert rig.current.item.uid == rig.wrong.uid and rig.current.ocr_text == "RoomI"


def test_shared_last_digit_does_not_identify_an_ambiguous_first_digit(tmp_path):
    rig = _rig(tmp_path, initial_number="21")
    # Re-reading RoomI1 confirms the final 1 shared by 11 and 21. It cannot
    # independently resolve the first character, even if CTC favors 11.
    result, attempted = _confirm(rig)
    assert attempted and len(rig.ocr.calls) == 1
    assert result is rig.current and result.item.uid == rig.wrong.uid


def test_rotated_barter_key_and_folder_require_original_frame_and_complete_title_agreement(tmp_path):
    rig = _rig(tmp_path, rotated=True)
    raw = rig.index.match_batch([(rig.crop, 1, 2)], top_k=2, multi_shift=False)[0]
    assert raw[0].uid == rig.correct.uid
    assert raw[0].score >= .72 and raw[0].score - raw[1].score >= .08
    result, attempted = _confirm(rig)
    assert attempted and result.item.uid == rig.correct.uid
    assert result.item.tags == ["barter"]
    assert result.matched_via == "icon+ocr" and result.ocr_text == rig.correct.short_name
    assert not result.is_low_confidence and len(rig.ocr.calls) == 1


@pytest.mark.parametrize("old_text", ["Room11", "RoomI1", "Room12", "Room2I", "Room1", "OtherI"])
def test_existing_explicit_number_or_unrelated_title_does_not_schedule_another_read(tmp_path, old_text):
    rig = _rig(tmp_path)
    rig.current.ocr_text = old_text
    result, attempted = _confirm(rig)
    assert result is rig.current and not attempted
    assert rig.ocr.calls == []


@pytest.mark.parametrize("reason", ["low", "override", "stack", "searching", "disabled", "empty_candidates", "plain_supply", "protected"])
def test_unrelated_or_protected_paths_do_not_invoke_confirmation_ocr(tmp_path, reason):
    rig = _rig(tmp_path)
    if reason == "low":
        rig.current.is_low_confidence = True
    elif reason == "override":
        rig.current.override_price = 99
    elif reason == "stack":
        rig.current.stack_count = 2
    elif reason == "searching":
        rig.current.cell.is_searching = True
    elif reason == "disabled":
        rig.ocr.enabled = False
    elif reason == "empty_candidates":
        rig.candidates = []
    elif reason == "plain_supply":
        rig.current.item = replace(rig.current.item, tags=["barter"])
    else:
        rig.current = replace(rig.current, item=None, matched_via="ctc_ambiguous", is_low_confidence=True)
    result, attempted = _confirm(rig)
    assert result is rig.current and not attempted
    assert rig.ocr.calls == []


@pytest.mark.parametrize("text,conf,missing_probs", [("", .99, False), ("Room11", .84, False), ("Room11", float("nan"), False), ("Room11", 1.01, False), ("Room11", .99, True)])
def test_bad_first_reread_preserves_result_without_retrying_until_success(tmp_path, text, conf, missing_probs):
    rig = _rig(tmp_path)
    rig.ocr.replies = [(text, conf, None if missing_probs else rig.probs), ("Room11", .99, rig.probs)]
    result, attempted = _confirm(rig)
    assert attempted and result is rig.current
    assert len(rig.ocr.calls) == 1 and len(rig.ocr.replies) == 1


@pytest.mark.parametrize("new_text", ["RoomI", "RoomII", "Room1", "Room2", "Room2I", "Room12", "Room21"])
def test_incomplete_or_conflicting_second_title_cannot_correct_identity(tmp_path, new_text):
    rig = _rig(tmp_path)
    rig.ocr.replies = [(new_text, .99, _posterior(new_text, rig.ocr.vocab, lookalike=True))]
    result, attempted = _confirm(rig)
    # Room2I 可以补强现项 22，不能据此把它改成另一项 11。12、21 与两项均冲突。
    assert attempted and result.item.uid == rig.current.item.uid
    assert not result.is_low_confidence and result.item.best_price == rig.current.item.best_price
    if new_text != "Room2I":
        assert result.ocr_text == rig.current.ocr_text
    assert len(rig.ocr.calls) == 1


def test_weaker_confirmation_does_not_replace_an_already_confident_result(tmp_path):
    rig = _rig(tmp_path)
    rig.current.confidence = 1.0
    result, attempted = _confirm(rig)
    assert attempted and result is rig.current
    assert len(rig.ocr.calls) == 1


@pytest.mark.parametrize("reason", ["weak_alternative", "visual_twin", "no_original_disagreement", "partial_title", "opposite_title"])
def test_visual_confirmation_needs_two_supported_candidates_and_exact_independent_title(tmp_path, reason):
    rig = _rig(tmp_path, rotated=True)
    no_read = reason in {"weak_alternative", "visual_twin", "no_original_disagreement"}
    if reason == "weak_alternative":
        rig.candidates[1] = replace(rig.candidates[1], score=.71)
    elif reason == "visual_twin":
        rig.candidates[1] = replace(rig.candidates[1], has_visual_twin=True)
    elif reason == "no_original_disagreement":
        rig.crop = _crop(_sprite(2, 1, folder=True), rotate=True)
    else:
        text = "旅行" if reason == "partial_title" else rig.wrong.short_name
        rig.ocr.replies = [(text, .99, _posterior(text, rig.ocr.vocab))]
    result, attempted = _confirm(rig)
    assert result is rig.current
    assert attempted is (not no_read)
    assert len(rig.ocr.calls) == (0 if no_read else 1)


def test_snapshot_budget_stops_confirmation_before_external_ocr(tmp_path, monkeypatch):
    rig = _rig(tmp_path)
    # A real first-pass read consumes the remaining time. The observer only
    # records entries and delegates; neither confirmation implementation is mocked.
    now = [10.0]
    monkeypatch.setattr("tkf_price.vision.pipeline.time", SimpleNamespace(perf_counter=lambda: now[0]))
    rig.ocr.replies = [("RoomI", .99, _posterior("RoomI", rig.ocr.vocab, lookalike=True))]
    rig.ocr.on_read = lambda: now.__setitem__(0, now[0] + .85)
    rig.pipe.grid_detector.detect = lambda _image: GridDetectionOutput(63.0, [], [rig.current.cell])
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    x, y = rig.current.cell.x, rig.current.cell.y
    frame[y:y+64, x:x+64] = rig.crop
    out = rig.pipe.scan_snapshot_high_precision(frame, max_budget_sec=1.0)
    assert len(out.results) == 1
    assert len(rig.ocr.calls) == 1
    assert rig.pipe.confirmation_entries == []
    assert out.elapsed_ms == pytest.approx(850.0)


@pytest.mark.parametrize(("elapsed", "expected_calls"), [(0.86, 2), (1.09, 1)])
def test_finished_title_is_fused_again_without_starting_another_model(tmp_path, monkeypatch, elapsed, expected_calls):
    """A completed first read is available even after there is too little time for another model."""
    rig = _rig(tmp_path, rotated=True)
    now = [5.0]
    monkeypatch.setattr("tkf_price.vision.pipeline.time", SimpleNamespace(perf_counter=lambda: now[0]))
    cell = rig.current.cell
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[cell.y:cell.y + cell.h, cell.x:cell.x + cell.w] = rig.crop
    rig.pipe.grid_detector.detect = lambda image: GridDetectionOutput(63.0, [], [cell])
    # Fixed detector scores provide two plausible candidates. Both fusion passes run normally.
    candidates = [replace(vc, score=.56 - .03 * i) for i, vc in enumerate(reversed(rig.candidates))]
    monkeypatch.setattr(rig.index, "match_batch", lambda *args, **kwargs: [candidates])
    title = rig.correct.short_name
    scorer = rig.pipe._get_ctc_scorer()
    assert scorer is not None
    score = Mock(wraps=scorer.score_cell)
    monkeypatch.setattr(scorer, "score_cell", score)
    rig.probs.setflags(write=False)
    rig.ocr.replies = [(title, .81, rig.probs)]
    rig.ocr.on_read = lambda: now.__setitem__(0, now[0] + elapsed)

    def forbidden(*args, **kwargs):
        pytest.fail("extra inference after the model deadline")

    rig.pipe.deep_index = SimpleNamespace(enabled=True, match_batch_with_embeddings=forbidden)
    rig.ocr.read_short_names_batch_precise = forbidden
    seen = []
    fuse = rig.pipe._fuse_visual_and_shortname

    def observe(**kwargs):
        seen.append((kwargs["ocr_text"], kwargs["rec_probs"] is rig.probs))
        return fuse(**kwargs)

    monkeypatch.setattr(rig.pipe, "_fuse_visual_and_shortname", observe)
    out = rig.pipe.scan_snapshot_high_precision(frame, max_budget_sec=1.25)
    assert out.circuit_breakers["deep_budget_skip"] == 1
    assert out.circuit_breakers.get("post_deep_cut", 0) == 2 - expected_calls
    assert len(rig.ocr.calls) == 1 and seen == [(title, True)] * expected_calls
    assert score.call_count == 1
    assert rig.pipe._active_ctc_scores is None
    assert len(out.tags) == 1 and out.results[0].item.uid == rig.correct.uid


def test_batch_ocr_keeps_each_title_read_only_without_copying(monkeypatch):
    ocr = OcrEngine(enabled=True)
    ocr._is_v3_api = True
    pred = np.zeros((2, 8, 4), dtype=np.float32)
    pred[0, :, 1], pred[1, :, 2] = 1, 1
    rec = SimpleNamespace(
        session=lambda batch: pred,
        resize_norm_img=lambda image, wh: np.zeros((3, 48, 120), dtype=np.float32),
        postprocess_op=lambda *args, **kwargs: ([("果汁", .98), ("牛奶", .99)], []),
    )
    monkeypatch.setattr(ocr, "_ensure_loaded", lambda: SimpleNamespace(text_rec=rec))
    frame = np.full((100, 180, 3), 18, dtype=np.uint8)
    frame[30:40, 40:80] = frame[30:40, 105:145] = 210
    out = ocr.read_short_names_from_boxes_batch_with_probs(frame, [(40, 30, 40, 10), (105, 30, 40, 10)])
    assert [r[0] for r in out] == ["果汁", "牛奶"]
    for i, (_, _, probs) in enumerate(out):
        assert probs is not None and not probs.flags.writeable
        assert np.shares_memory(pred[i], probs)
        np.testing.assert_array_equal(probs, pred[i])


def test_ctc_reuse_requires_identical_read_only_inputs_in_one_snapshot(tmp_path, monkeypatch):
    rig = _rig(tmp_path)
    first = rig.pipe._get_ctc_scorer()
    assert first is not None
    second = HybridCtcScorer(rig.pipe.db, rig.ocr.vocab)
    spy = Mock(wraps=first.score_cell)
    other = Mock(wraps=second.score_cell)
    monkeypatch.setattr(first, "score_cell", spy)
    monkeypatch.setattr(second, "score_cell", other)
    read = rig.pipe._score_title_ctc
    probs, cell = rig.probs, rig.current.cell
    params = [first, probs, cell, rig.candidates, "RoomI1", "RoomI1"]
    rig.pipe._active_ctc_scores = {}
    # Writable outputs can come from a backend that reuses its buffer.
    read(*params)
    read(*params)
    assert spy.call_count == 2
    probs.setflags(write=False)
    result = read(*params)
    assert result is not None and result == read(*params)
    assert spy.call_count == 3
    for i, value in enumerate((probs.view(), replace(cell, rows=2), rig.candidates[::-1], "Room22", "Room11"), 1):
        changed = params.copy()
        changed[i] = value
        read(*changed)
        assert spy.call_count == 3 + i
    read(second, *params[1:])
    assert other.call_count == 1
    rig.pipe._clear_active_frame_state()
    assert rig.pipe._active_ctc_scores is None
    assert read(*params) == result and spy.call_count == 9


def test_failed_snapshot_releases_ctc_state(tmp_path, monkeypatch):
    rig = _rig(tmp_path)
    rig.pipe.grid_detector.detect = lambda image: GridDetectionOutput(63.0, [], [rig.current.cell])

    def fail(**kwargs):
        assert rig.pipe._active_ctc_scores is not None
        raise RuntimeError("unavailable")

    monkeypatch.setattr(rig.pipe, "_finalize_cell_recognition", fail)
    with pytest.raises(RuntimeError, match="unavailable"):
        rig.pipe.scan_snapshot_high_precision(np.zeros((360, 640, 3), dtype=np.uint8))
    assert rig.pipe._active_ctc_scores is None
